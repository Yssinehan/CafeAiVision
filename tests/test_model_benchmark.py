import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from cafevision.model_benchmark import (
    BenchmarkDetection,
    RFDETRNanoAdapter,
    RTMDetTinyAdapter,
    YOLO26nAdapter,
    _track_and_count,
    _track_and_count_with_metrics,
    run_benchmark,
)


class _Array:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def int(self):
        return self

    def tolist(self):
        return self.values


class ModelAdapterTests(unittest.TestCase):
    def test_rtmdet_loads_official_alias_and_normalizes_coco_detections(self):
        state = {}
        class_names = [''] * 42
        class_names[39] = 'bottle'
        class_names[40] = 'wine glass'
        class_names[41] = 'cup'

        class TensorArray:
            def __init__(self, values):
                self.values = np.asarray(values)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.values

        class FakeInferencer:
            model = SimpleNamespace(dataset_meta={'classes': class_names})

            def __call__(self, frame, **kwargs):
                state['frame'] = frame
                state['kwargs'] = kwargs
                return {'predictions': [SimpleNamespace(
                    pred_instances=SimpleNamespace(
                        bboxes=TensorArray([
                            [1, 2, 30, 40],
                            [5, 6, 20, 25],
                            [7, 8, 24, 30],
                            [9, 10, 25, 30],
                        ]),
                        scores=TensorArray([.8, .7, .6, .2]),
                        labels=TensorArray([41, 39, 40, 41]),
                    )
                )]}

        api = ModuleType('mmdet.apis')
        api.DetInferencer = lambda **kwargs: (
            state.update({'init': kwargs}) or FakeInferencer()
        )
        package = ModuleType('mmdet')
        package.__path__ = []
        package.apis = api

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / 'rtmdet.pth'
            checkpoint.write_bytes(b'weights')
            with patch.dict(
                'sys.modules', {'mmdet': package, 'mmdet.apis': api}
            ):
                adapter = RTMDetTinyAdapter(checkpoint, device='cpu')
                frame = np.zeros((50, 50, 3), dtype=np.uint8)
                detections, timings = adapter.predict(frame, threshold=.25)

        self.assertEqual(state['init']['model'], 'rtmdet_tiny_8xb32-300e_coco')
        self.assertEqual(state['init']['device'], 'cpu')
        self.assertIs(state['frame'], frame)
        self.assertEqual(state['kwargs'], {
            'pred_score_thr': .25,
            'return_datasamples': True,
        })
        self.assertEqual(
            [item.class_name for item in detections],
            ['cup', 'bottle', 'wine glass'],
        )
        self.assertEqual(
            [item.model_class_id for item in detections],
            [41, 39, 40],
        )
        self.assertEqual(
            [item.class_id for item in detections],
            [1, 0, 2],
        )
        self.assertEqual(detections[0].x2, 30)
        self.assertEqual(detections[0].confidence, .8)
        self.assertEqual(timings, {})

    def test_rtmdet_rejects_missing_weights_and_dependencies(self):
        with self.assertRaises(FileNotFoundError):
            RTMDetTinyAdapter('missing-rtmdet.pth')

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / 'rtmdet.pth'
            checkpoint.write_bytes(b'weights')
            with patch.dict('sys.modules', {'mmdet': None, 'mmdet.apis': None}):
                with self.assertRaisesRegex(RuntimeError, 'MMDetection'):
                    RTMDetTinyAdapter(checkpoint)

    def test_rtmdet_requires_coco_class_metadata(self):
        api = ModuleType('mmdet.apis')
        api.DetInferencer = lambda **kwargs: SimpleNamespace(
            model=SimpleNamespace(dataset_meta={})
        )
        package = ModuleType('mmdet')
        package.__path__ = []
        package.apis = api
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / 'rtmdet.pth'
            checkpoint.write_bytes(b'weights')
            with patch.dict(
                'sys.modules', {'mmdet': package, 'mmdet.apis': api}
            ):
                with self.assertRaisesRegex(RuntimeError, 'Métadonnées COCO'):
                    RTMDetTinyAdapter(checkpoint)

    def test_rfdetr_adapter_forces_the_requested_torch_device(self):
        state = {}

        class FakeTorchModel:
            def to(self, device):
                state['device'] = str(device)
                return self

        class FakeContext:
            model = FakeTorchModel()
            device = 'cuda'

        module = ModuleType('rfdetr')
        module.RFDETRNano = lambda: SimpleNamespace(model=FakeContext())
        with patch.dict('sys.modules', {'rfdetr': module}):
            adapter = RFDETRNanoAdapter(device='cpu')
        self.assertEqual(state['device'], 'cpu')
        self.assertEqual(str(adapter.model.model.device), 'cpu')

    def test_yolo_normalizes_relevant_classes_and_empty_results(self):
        adapter = object.__new__(YOLO26nAdapter)
        adapter.device = 'cpu'
        adapter.model = SimpleNamespace(
            names={39: 'bottle', 41: 'cup'},
            predict=lambda **kwargs: [SimpleNamespace(
                names={39: 'bottle', 41: 'cup'},
                boxes=SimpleNamespace(
                    xyxy=_Array([[1, 2, 30, 40], [5, 6, 20, 25]]),
                    cls=SimpleNamespace(
                        int=lambda: _Array([41, 39])
                    ),
                    conf=_Array([.8, .9]),
                ),
                speed={'inference': 4.0},
            )],
        )
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        detections, timings = adapter.predict(frame, threshold=.3)
        self.assertEqual([item.class_name for item in detections], ['cup', 'bottle'])
        self.assertEqual(detections[0].class_id, 1)
        self.assertEqual(detections[0].model_class_id, 41)
        self.assertEqual(detections[0].x2, 30)
        self.assertEqual(timings['inference'], 4.0)

        adapter.model.predict = lambda **kwargs: [
            SimpleNamespace(boxes=None, speed={})
        ]
        empty, _ = adapter.predict(frame, threshold=.3)
        self.assertEqual(empty, [])

    def test_rfdetr_converts_bgr_to_rgb_and_uses_per_detection_names(self):
        adapter = object.__new__(RFDETRNanoAdapter)
        observed = {}

        class FakeModel:
            def predict(self, image, *, threshold):
                observed['pixel'] = image.getpixel((0, 0))
                observed['threshold'] = threshold
                return SimpleNamespace(
                    xyxy=np.array([[1, 2, 30, 40], [5, 6, 20, 25]]),
                    confidence=np.array([.8, .9]),
                    class_id=np.array([41, 39]),
                    data={
                        'class_name': np.array(['cup', 'bottle']),
                    },
                )

        adapter.model = FakeModel()
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        frame[0, 0] = [10, 20, 30]
        detections, _ = adapter.predict(frame, threshold=.4)
        self.assertEqual(observed['pixel'], (30, 20, 10))
        self.assertEqual(observed['threshold'], .4)
        self.assertEqual([item.class_name for item in detections], ['cup', 'bottle'])
        self.assertEqual([item.model_class_id for item in detections], [41, 39])

    def test_rfdetr_rejects_missing_class_metadata(self):
        adapter = object.__new__(RFDETRNanoAdapter)
        adapter.model = SimpleNamespace(predict=lambda *args, **kwargs: SimpleNamespace(
            xyxy=np.array([[1, 2, 3, 4]]),
            confidence=np.array([.9]),
            class_id=np.array([41]),
        ))
        with self.assertRaisesRegex(RuntimeError, 'RF-DETR indisponibles'):
            adapter.predict(np.zeros((10, 10, 3), dtype=np.uint8), threshold=.2)

    def test_rfdetr_uses_official_sparse_coco_category_ids(self):
        adapter = object.__new__(RFDETRNanoAdapter)
        adapter.model = SimpleNamespace(predict=lambda *args, **kwargs: SimpleNamespace(
            xyxy=np.array([[1, 2, 3, 4]]),
            confidence=np.array([.9]),
            class_id=np.array([41]),
        ))
        with patch.object(
            RFDETRNanoAdapter,
            '_prediction_class_names',
            return_value={41: 'cup'},
        ):
            result, _ = adapter.predict(
                np.zeros((10, 10, 3), dtype=np.uint8), threshold=.2
            )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].class_name, 'cup')
        self.assertEqual(result[0].class_id, 1)
        self.assertEqual(result[0].model_class_id, 41)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_models_use_identical_sampled_frames_and_export_reports(self):
        frames = [
            (i, i / 30, np.zeros((24, 32, 3), dtype=np.uint8))
            for i in range(3)
        ]

        class FakeAdapter:
            initialization_s = .01

            def __init__(self):
                self.indices = []

            def predict(self, frame, *, threshold):
                self.indices.append(id(frame))
                return [BenchmarkDetection(
                    class_id=1,
                    model_class_id=41,
                    class_name='cup',
                    confidence=.8,
                    x1=2,
                    y1=3,
                    x2=12,
                    y2=14,
                )], {}

        first = FakeAdapter()
        second = FakeAdapter()
        progress = []
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            'cafevision.model_benchmark.sample_video_frames',
            return_value=(frames, {
                'file_name': 'sample.mp4',
                'fps': 30.0,
                'frame_indices': [0, 1, 2],
                'full_interval_sampled': True,
            }),
        ):
            report = run_benchmark(
                'sample.mp4',
                adapters={'A': first, 'B': second},
                thresholds={'A': .3, 'B': .4},
                warmup_frames=1,
                progress_callback=lambda model, current, total: progress.append(
                    (model, current, total)
                ),
                output_dir=temp_dir,
            )
            self.assertEqual(
                report['models']['A']['frame_count'],
                report['models']['B']['frame_count'],
            )
            self.assertEqual(
                report['models']['A']['detections'],
                report['models']['B']['detections'],
            )
            self.assertIsNotNone(report['models']['A']['latency_ms_mean'])
            self.assertEqual(len(progress), 6)
            self.assertTrue((Path(temp_dir) / 'report.json').is_file())
            self.assertTrue((Path(temp_dir) / 'report.csv').is_file())
            self.assertTrue((Path(temp_dir) / 'report.md').is_file())
            self.assertEqual(report['ground_truth']['detection_status'], 'unavailable')

    def test_inference_failure_is_reported_without_fake_success(self):
        frames = [(0, 0.0, np.zeros((8, 8, 3), dtype=np.uint8))]

        class BrokenAdapter:
            initialization_s = .01

            def predict(self, frame, *, threshold):
                raise RuntimeError('inference failed')

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            'cafevision.model_benchmark.sample_video_frames',
            return_value=(frames, {
                'file_name': 'sample.mp4',
                'fps': 30.0,
                'frame_indices': [0],
                'full_interval_sampled': False,
            }),
        ):
            report = run_benchmark(
                'sample.mp4',
                adapters={'broken': BrokenAdapter()},
                thresholds={'broken': .3},
                output_dir=temp_dir,
            )
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['models']['broken']['status'], 'error')
        self.assertIn('inference failed', report['models']['broken']['error'])

    def test_each_model_gets_a_new_tracker_instance(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frames = [(0, 0.0, frame)]

        class EmptyTracker:
            def update(self, boxes, *, img):
                return np.empty((0, 8))

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            'cafevision.model_benchmark.sample_video_frames',
            return_value=(frames, {
                'file_name': 'sample.mp4',
                'fps': 30.0,
                'frame_indices': [0],
                'full_interval_sampled': True,
            }),
        ), patch(
            'cafevision.model_benchmark._new_byte_tracker',
            side_effect=[EmptyTracker(), EmptyTracker()],
        ) as tracker_factory:
            report = run_benchmark(
                'sample.mp4',
                adapters={
                    'A': _ConstantAdapter(),
                    'B': _ConstantAdapter(),
                },
                thresholds={'A': .3, 'B': .3},
                calibration={
                    'line_start': [.1, .5],
                    'line_end': [.9, .5],
                    'service_side': 'positive',
                    'hysteresis': .01,
                },
                ground_truth_events=[],
                annotated_intervals=[(0, 1)],
                output_dir=temp_dir,
            )
        self.assertEqual(tracker_factory.call_count, 2)
        self.assertEqual(report['ground_truth']['counting_status'], 'evaluated')
        self.assertEqual(report['models']['A']['counting_events'], [])
        self.assertEqual(
            report['models']['A']['tracking_metrics']['unique_track_ids'], 0
        )

    def test_tracking_metrics_report_observations_without_claiming_identity_accuracy(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        frames = [(0, 0.0, frame)]
        predictions = [[BenchmarkDetection(
            class_id=1,
            model_class_id=41,
            class_name='cup',
            confidence=.8,
            x1=2,
            y1=3,
            x2=12,
            y2=14,
        )]]

        class FakeTracker:
            def update(self, boxes, *, img):
                return np.array([[2, 3, 12, 14, 17, .8, 1, 0]])

        calibration = {
            'line_start': [.1, .5],
            'line_end': [.9, .5],
            'service_side': 'positive',
            'hysteresis': .01,
        }
        with patch(
            'cafevision.model_benchmark._new_byte_tracker',
            return_value=FakeTracker(),
        ):
            _, metrics = _track_and_count_with_metrics(
                frames, predictions, calibration=calibration
            )

        self.assertEqual(metrics['input_detections'], 1)
        self.assertEqual(metrics['tracked_observations'], 1)
        self.assertEqual(metrics['unique_track_ids'], 1)
        self.assertEqual(metrics['frames_with_tracks'], 1)
        self.assertEqual(metrics['detection_assignment_rate'], 1.0)
        self.assertEqual(
            metrics['identity_stability_status'],
            'not_evaluated_without_identity_ground_truth',
        )

    def test_incomplete_frame_coverage_does_not_claim_counting_metrics(self):
        frames = [(0, 0.0, np.zeros((8, 8, 3), dtype=np.uint8))]
        calibration = {
            'line_start': [.1, .5],
            'line_end': [.9, .5],
            'service_side': 'positive',
            'hysteresis': .01,
        }
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            'cafevision.model_benchmark.sample_video_frames',
            return_value=(frames, {
                'file_name': 'sample.mp4',
                'fps': 30.0,
                'frame_indices': [0],
                'full_interval_sampled': False,
            }),
        ), patch(
            'cafevision.model_benchmark._new_byte_tracker'
        ) as tracker_factory:
            report = run_benchmark(
                'sample.mp4',
                adapters={'A': _ConstantAdapter()},
                thresholds={'A': .3},
                calibration=calibration,
                ground_truth_events=[],
                annotated_intervals=[(0, 1)],
                output_dir=temp_dir,
            )
        self.assertEqual(tracker_factory.call_count, 0)
        self.assertEqual(report['ground_truth']['counting_status'], 'unavailable')
        self.assertIsNone(report['models']['A']['counting_evaluation'])


class _ConstantAdapter:
    initialization_s = .01

    def predict(self, frame, *, threshold):
        return [], {}

    def test_tracker_and_counter_are_isolated_and_accept_normalized_boxes(self):
        ys = [20, 22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
        frames = [
            (index, index / 30, np.zeros((100, 100, 3), dtype=np.uint8))
            for index in range(len(ys))
        ]
        predictions = [
            [BenchmarkDetection(
                class_id=1,
                model_class_id=41,
                class_name='cup',
                confidence=.9,
                x1=45,
                y1=y - 5,
                x2=55,
                y2=y + 5,
            )]
            for y in ys
        ]
        calibration = {
            'line_start': [.1, .5],
            'line_end': [.9, .5],
            'service_side': 'positive',
            'hysteresis': .01,
        }
        events = _track_and_count(frames, predictions, calibration=calibration)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['object_type'], 'cup')
        self.assertEqual(events[0]['direction'], 'positive')


if __name__ == '__main__':
    unittest.main()
