import tempfile
import unittest
import io
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from cafevision.counting import LineCounter, Observation
from cafevision.detection import decode_detections
from cafevision.calibration import (
    load_calibration,
    normalized_line_from_canvas,
    save_calibration,
)
from cafevision.annotation import (
    load_video_annotations,
    save_video_annotations,
    serialize_video_annotations,
    video_artifact_paths,
)
from cafevision.demo import run_demo
from cafevision.evaluation import (
    evaluate_events,
    ground_truth_for_video,
    load_ground_truth_csv,
)
from cafevision.reconcile import reconcile
from cafevision.tracking import TrackHistory
from cafevision.video import (
    _track_rtmdet_detections,
    analyze_video,
    default_yolo_model_path,
    resolve_detector,
)
from cafevision.diagnostic import diagnose_error
from cafevision.model_benchmark import BenchmarkDetection

class DetectionTests(unittest.TestCase):
    class Tensor:
        def __init__(self, values):
            self.values = values

        def cpu(self):
            return self

        def int(self):
            return self

        def tolist(self):
            return self.values

    def test_decodes_relevant_objects_and_ignores_unrelated_classes(self):
        boxes = SimpleNamespace(
            xyxy=self.Tensor([
                [10.8, 20.2, 60.9, 80.1],
                [1, 2, 3, 4],
                [5, 6, 7, 8],
                [8, 9, 10, 11],
            ]),
            cls=self.Tensor([39, 0, 41, 2]),
            conf=self.Tensor([.91, .99, .75, .88]),
            id=self.Tensor([12, 4, 13, 14]),
        )
        result = SimpleNamespace(boxes=boxes)

        detections = decode_detections(
            result, {39: 'bottle', 0: 'person', 41: 'cup', 2: 'glass'}
        )

        self.assertEqual(
            [(d.visual_category, d.beverage_type, d.track_id) for d in detections],
            [
                ('bottle', 'unknown', 12),
                ('cup', 'unknown', 13),
                ('glass', 'unknown', 14),
            ],
        )
        self.assertEqual(
            (detections[0].x1, detections[0].y1, detections[0].x2, detections[0].y2),
            (10, 20, 60, 80),
        )
        self.assertEqual(detections[0].confidence, .91)

    def test_keeps_detection_without_tracker_id(self):
        boxes = SimpleNamespace(
            xyxy=self.Tensor([[1, 2, 3, 4]]),
            cls=self.Tensor([0]),
            conf=self.Tensor([.88]),
            id=None,
        )

        detections = decode_detections(
            SimpleNamespace(boxes=boxes), ['cup']
        )

        self.assertEqual(len(detections), 1)
        self.assertIsNone(detections[0].track_id)
        self.assertEqual(detections[0].beverage_type, 'unknown')

class VideoInputTests(unittest.TestCase):
    def setUp(self):
        cv2 = ModuleType('cv2')
        ultralytics = ModuleType('ultralytics')
        ultralytics.YOLO = lambda model_path: model_path
        self.modules = {'cv2': cv2, 'ultralytics': ultralytics}

    def test_default_model_path_uses_environment_override(self):
        with patch.dict(
            'os.environ',
            {'CAFEVISION_MODEL_PATH': 'models/beverage_v1/best.pt'},
        ):
            self.assertEqual(
                default_yolo_model_path(),
                'models/beverage_v1/best.pt',
            )

    def test_missing_video_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'missing.mp4'
            with patch.dict('sys.modules', self.modules):
                with self.assertRaises(FileNotFoundError):
                    analyze_video(str(path), output=str(Path(tmp) / 'out'))

    def test_unreadable_video_raises_runtime_error_and_releases_capture(self):
        class UnopenableCapture:
            released = False

            def isOpened(self):
                return False

            def release(self):
                self.released = True

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'corrupt.mp4'
            path.write_bytes(b'not a video')
            capture = UnopenableCapture()
            def open_video(video_path):
                self.assertEqual(Path(video_path), path)
                return capture
            self.modules['cv2'].VideoCapture = open_video
            with patch.dict('sys.modules', self.modules):
                with self.assertRaisesRegex(RuntimeError, 'Lecture vidéo impossible'):
                    analyze_video(str(path), output=str(Path(tmp) / 'out'))
            self.assertTrue(capture.released)


class DetectorSelectionTests(unittest.TestCase):
    def test_detector_selection_uses_config_and_cli_override(self):
        self.assertEqual(
            resolve_detector(None, {'detector': 'rtmdet_tiny'}),
            'rtmdet_tiny',
        )
        self.assertEqual(
            resolve_detector('yolo', {'detector': 'rtmdet_tiny'}),
            'yolo',
        )
        self.assertEqual(resolve_detector(None, {}), 'yolo')
        with self.assertRaises(ValueError):
            resolve_detector(None, {'detector': 'unknown'})
        with self.assertRaises(ValueError):
            resolve_detector(None, {'detector': 42})

    def test_cli_uses_configured_detector_and_supports_override(self):
        from contextlib import redirect_stdout
        import json
        import sys
        from cafevision.__main__ import main

        config = {
            'detector': 'rtmdet_tiny',
            'line_start': [.1, .5],
            'line_end': [.9, .5],
            'service_side': 'positive',
            'hysteresis': .01,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'calibration.json'
            config_path.write_text(json.dumps(config), encoding='utf-8')
            for extra_args, expected in (
                ([], 'rtmdet_tiny'),
                (['--detector', 'yolo'], 'yolo'),
            ):
                argv = [
                    'cafevision', 'analyze', '--video', 'video.mp4',
                    '--config', str(config_path),
                    *extra_args,
                ]
                with patch.object(sys, 'argv', argv), \
                        patch(
                            'cafevision.video.analyze_video',
                            return_value={},
                        ) as analyze, \
                        redirect_stdout(io.StringIO()):
                    main()
                self.assertEqual(
                    analyze.call_args.kwargs['detector'], expected
                )

    def test_rtmdet_detections_use_bytetrack_xyxy_confidence_and_shared_class(self):
        import numpy as np

        class FakeTracker:
            def update(self, boxes, img):
                self.boxes = boxes
                self.frame = img
                return np.array([[10, 20, 50, 70, 8, .91, 1, 0]])

        detection = BenchmarkDetection(
            class_id=1,
            model_class_id=41,
            class_name='cup',
            confidence=.87,
            x1=10,
            y1=20,
            x2=50,
            y2=70,
        )
        tracker = FakeTracker()
        frame = np.zeros((100, 120, 3), dtype=np.uint8)

        result = _track_rtmdet_detections(tracker, [detection], frame)

        self.assertEqual(tuple(tracker.boxes.data.shape), (1, 6))
        np.testing.assert_allclose(
            tracker.boxes.data[0], [10, 20, 50, 70, .87, 1]
        )
        self.assertIs(tracker.frame, frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].track_id, 8)
        self.assertEqual(result[0].visual_category, 'cup')
        self.assertEqual(result[0].confidence, .91)

    def test_rtmdet_empty_detections_and_tracking_reset_per_analysis(self):
        import cv2
        import numpy as np
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from cafevision import model_benchmark

        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, property_id):
                return {
                    cv2.CAP_PROP_FPS: 10,
                    cv2.CAP_PROP_FRAME_WIDTH: 120,
                    cv2.CAP_PROP_FRAME_HEIGHT: 100,
                    cv2.CAP_PROP_FRAME_COUNT: 2,
                }.get(property_id, 0)

            def read(self):
                if self.index >= 2:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 120, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeAdapter:
            def __init__(self, **kwargs):
                pass

            def predict(self, frame, *, threshold):
                return [], {}

        class FakeTracker:
            def __init__(self):
                self.inputs = []

            def update(self, boxes, img):
                self.inputs.append(boxes)
                return np.empty((0, 8))

        with tempfile.TemporaryDirectory() as temp_dir:
            video = Path(temp_dir) / 'video.mp4'
            video.write_bytes(b'fake')
            trackers = []

            def make_tracker():
                tracker = FakeTracker()
                trackers.append(tracker)
                return tracker

            with patch(
                'cv2.VideoCapture', side_effect=lambda _: FakeCapture()
            ), \
                    patch.object(
                        model_benchmark, 'RTMDetTinyAdapter', FakeAdapter
                    ), \
                    patch.object(
                        model_benchmark, '_new_byte_tracker', make_tracker
                    ), \
                    redirect_stdout(io.StringIO()):
                for run in ('first', 'second'):
                    result = analyze_video(
                        str(video),
                        output=str(Path(temp_dir) / run),
                        detector='rtmdet_tiny',
                        save_video=False,
                        max_frames=2,
                    )
                    self.assertEqual(result['images_traitees'], 2)

        self.assertEqual(len(trackers), 2)
        self.assertIsNot(trackers[0], trackers[1])
        self.assertEqual(len(trackers[0].inputs), 2)
        self.assertEqual(
            tuple(trackers[0].inputs[0].data.shape), (0, 6)
        )


class LineCounterTests(unittest.TestCase):
    def obs(self, x, tid=1, typ='espresso'):
        return Observation(tid, x, .5, 'cup', typ, .9)

    def test_positive_crossing_counts_once(self):
        c = LineCounter(margin=.02)
        self.assertEqual(c.update([self.obs(.2)], frame_index=0, timestamp_s=0), [])
        self.assertEqual(c.update([self.obs(.51)], frame_index=1, timestamp_s=1), [])
        result = c.update([self.obs(.7)], frame_index=2, timestamp_s=2)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].direction, 'positive')
        c.update([self.obs(.3)], frame_index=3, timestamp_s=3)
        self.assertEqual(c.update([self.obs(.8)], frame_index=4, timestamp_s=4), [])
        self.assertEqual(c.count, 1)

    def test_reverse_direction_not_counted(self):
        c = LineCounter(direction='positive')
        c.update([self.obs(.8)], frame_index=0, timestamp_s=0)
        self.assertEqual(c.update([self.obs(.2)], frame_index=1, timestamp_s=1), [])

    def test_negative_direction(self):
        c = LineCounter(direction='negative')
        c.update([self.obs(.8)], frame_index=0, timestamp_s=0)
        self.assertEqual(len(c.update([self.obs(.2)], frame_index=1, timestamp_s=1)), 1)

    def test_three_simultaneous_objects_cross_once_each(self):
        c = LineCounter(margin=.02)
        c.update([self.obs(.2, tid) for tid in (1, 2, 3)],
                 frame_index=0, timestamp_s=0)
        events = c.update([self.obs(.8, tid) for tid in (1, 2, 3)],
                          frame_index=1, timestamp_s=1)
        self.assertEqual({event.track_id for event in events}, {1, 2, 3})
        self.assertEqual(c.count, 3)
        self.assertEqual(c.update([self.obs(.9, tid) for tid in (1, 2, 3)],
                                  frame_index=2, timestamp_s=2), [])

    def test_three_objects_cross_successively(self):
        c = LineCounter(margin=.02)
        events = []
        for track_id, frame in ((11, 0), (12, 2), (13, 4)):
            c.update([self.obs(.2, track_id)], frame_index=frame,
                     timestamp_s=frame)
            events.extend(c.update(
                [self.obs(.8, track_id)],
                frame_index=frame + 1,
                timestamp_s=frame + 1,
            ))
        self.assertEqual([event.track_id for event in events], [11, 12, 13])
        self.assertEqual(c.count, 3)

    def test_crossed_object_staying_still_is_counted_once(self):
        c = LineCounter(margin=.02)
        c.update([self.obs(.2)], frame_index=0, timestamp_s=0)
        events = c.update([self.obs(.8)], frame_index=1, timestamp_s=1)
        for frame in (2, 3, 4):
            events.extend(c.update(
                [self.obs(.8)], frame_index=frame, timestamp_s=frame
            ))
        self.assertEqual(len(events), 1)

    def test_object_manipulated_without_crossing_is_not_counted(self):
        c = LineCounter(
            line_start=(.2, .5), line_end=(.8, .5), service_side='positive'
        )
        events = []
        for frame, y in enumerate((.2, .35, .25, .4, .3)):
            events.extend(c.update(
                [Observation(1, .5, y, 'cup', 'unknown', .9)],
                frame_index=frame,
                timestamp_s=frame,
            ))
        self.assertEqual(events, [])
        self.assertEqual(c.count, 0)

    def test_stationary_object_near_line_does_not_count(self):
        c = LineCounter(margin=.02)
        for frame, x in enumerate([.49, .505, .495, .51, .5, .49]):
            events = c.update([self.obs(x)], frame_index=frame, timestamp_s=frame)
            self.assertEqual(events, [])
        self.assertEqual(c.count, 0)

    def test_occlusion_within_tracker_buffer_preserves_crossing(self):
        c = LineCounter(max_missing_frames=30)
        c.update([self.obs(.2)], frame_index=0, timestamp_s=0)
        c.update([], frame_index=1, timestamp_s=1)
        events = c.update([self.obs(.8)], frame_index=2, timestamp_s=2)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].track_id, 1)

    def test_expired_id_reappearance_is_uncertain_not_double_counted(self):
        c = LineCounter(max_missing_frames=2)
        c.update([self.obs(.2)], frame_index=0, timestamp_s=0)
        c.update([self.obs(.8)], frame_index=1, timestamp_s=1)
        c.update([], frame_index=10, timestamp_s=10)
        self.assertEqual(c.update([self.obs(.2)], frame_index=11, timestamp_s=11), [])
        self.assertEqual(c.update([self.obs(.8)], frame_index=12, timestamp_s=12), [])
        self.assertEqual(c.count, 1)
        self.assertEqual(c.retired_id_observations, 2)

    def test_observation_without_id_is_counted_as_uncertain(self):
        c = LineCounter()
        self.assertEqual(c.update([self.obs(.2, tid=None)],
                                  frame_index=0, timestamp_s=0), [])
        self.assertEqual(c.uncertain_observations, 1)

    def test_horizontal_segment_counts_downward_service(self):
        c = LineCounter(line_start=(.2, .5), line_end=(.8, .5), service_side='positive')
        c.update([Observation(1, .5, .3, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        events = c.update([Observation(1, .5, .7, 'cup', 'unknown', .9)],
                          frame_index=1, timestamp_s=1)
        self.assertEqual(len(events), 1)

    def test_vertical_segment_counts_toward_positive_side(self):
        c = LineCounter(line_start=(.5, .2), line_end=(.5, .8), service_side='positive')
        c.update([Observation(1, .7, .5, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        events = c.update([Observation(1, .3, .5, 'cup', 'unknown', .9)],
                          frame_index=1, timestamp_s=1)
        self.assertEqual(len(events), 1)

    def test_diagonal_segment_counts_crossing(self):
        c = LineCounter(line_start=(.2, .2), line_end=(.8, .8), service_side='positive')
        c.update([Observation(1, .8, .2, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        events = c.update([Observation(1, .2, .8, 'cup', 'unknown', .9)],
                          frame_index=1, timestamp_s=1)
        self.assertEqual(len(events), 1)

    def test_crossing_outside_finite_segment_is_not_counted(self):
        c = LineCounter(line_start=(.2, .5), line_end=(.8, .5), service_side='positive')
        c.update([Observation(1, .9, .3, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        events = c.update([Observation(1, .9, .7, 'cup', 'unknown', .9)],
                          frame_index=1, timestamp_s=1)
        self.assertEqual(events, [])

    def test_horizontal_service_direction_reverse_is_not_counted(self):
        c = LineCounter(line_start=(.2, .5), line_end=(.8, .5), service_side='positive')
        c.update([Observation(1, .5, .7, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        self.assertEqual(c.update(
            [Observation(1, .5, .3, 'cup', 'unknown', .9)],
            frame_index=1, timestamp_s=1,
        ), [])

    def test_horizontal_oscillation_inside_hysteresis_does_not_count(self):
        c = LineCounter(line_start=(.2, .5), line_end=(.8, .5),
                        service_side='positive', margin=.02)
        for frame, y in enumerate([.49, .505, .495, .51, .5, .49]):
            events = c.update(
                [Observation(1, .5, y, 'cup', 'unknown', .9)],
                frame_index=frame, timestamp_s=frame,
            )
            self.assertEqual(events, [])

    def test_long_tracking_gap_does_not_create_crossing(self):
        c = LineCounter(line_start=(.2, .5), line_end=(.8, .5),
                        service_side='positive', max_missing_frames=3)
        c.update([Observation(1, .5, .3, 'cup', 'unknown', .9)],
                 frame_index=0, timestamp_s=0)
        events = c.update([Observation(1, .5, .7, 'cup', 'unknown', .9)],
                          frame_index=10, timestamp_s=10)
        self.assertEqual(events, [])

class TrackHistoryTests(unittest.TestCase):
    def detection(self, track_id, x):
        from cafevision.detection import Detection
        return Detection(x, 10, x + 10, 20, 'cup', 'unknown', .9, track_id)

    def test_history_keeps_id_through_occlusion_then_expires(self):
        history = TrackHistory(max_missing_frames=2)
        current = history.update([self.detection(7, 10)], frame_index=0)
        self.assertEqual(current[0].state, 'tracking')
        self.assertEqual(history.update([], frame_index=1)[0].state, 'lost')
        current = history.update([self.detection(7, 20)], frame_index=2)
        self.assertEqual(current[0].state, 'tracking')
        self.assertEqual(len(current[0].history), 2)
        self.assertEqual(history.update([], frame_index=5), ())

    def test_three_objects_keep_independent_tracker_ids(self):
        history = TrackHistory()
        history.update([self.detection(track_id, track_id * 10)
                        for track_id in (1, 2, 3)], frame_index=0)
        current = history.update([self.detection(track_id, track_id * 20)
                                  for track_id in (1, 2, 3)], frame_index=1)
        self.assertEqual({track.track_id for track in current}, {1, 2, 3})
        self.assertTrue(all(track.state == 'tracking' for track in current))
        self.assertTrue(all(len(track.history) == 2 for track in current))

class TrackDiagnosticsTests(unittest.TestCase):
    def detection(self, track_id, x, confidence=.9):
        from cafevision.detection import Detection
        return Detection(x, 40, x + 20, 60, 'cup', 'unknown',
                         confidence, track_id)

    def test_reports_duration_gaps_confidence_crossings_and_state(self):
        from cafevision.tracking import TrackDiagnostics
        diagnostics = TrackDiagnostics(fps=10, width=100, height=100,
                                       max_missing_frames=3)
        diagnostics.update([self.detection(4, 10, .8)], frame_index=0)
        diagnostics.update([], frame_index=1)
        diagnostics.update([self.detection(4, 20, 1.0)], frame_index=2)
        diagnostics.record_crossing(4)
        report = diagnostics.report(last_frame=3)
        track = report['tracks'][0]
        self.assertEqual(track['tracked_frames'], 2)
        self.assertEqual(track['interruptions'], 1)
        self.assertEqual(track['missing_frames'], 1)
        self.assertEqual(track['duration_s'], .2)
        self.assertEqual(track['mean_confidence'], .9)
        self.assertEqual(track['crossings'], 1)
        self.assertEqual(track['state'], 'lost')

    def test_flags_nearby_new_id_as_unconfirmed_suspected_switch(self):
        from cafevision.tracking import TrackDiagnostics
        diagnostics = TrackDiagnostics(fps=10, width=100, height=100)
        diagnostics.update([self.detection(4, 40)], frame_index=0)
        diagnostics.update([self.detection(9, 42)], frame_index=2)
        report = diagnostics.report(last_frame=2)
        self.assertEqual(report['suspected_id_switch_count'], 1)
        self.assertEqual(report['suspected_id_switches'][0]['status'],
                         'suspect_non_confirme')

class CalibrationTests(unittest.TestCase):
    def test_calibration_round_trip_and_canvas_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'calibration.json'
            saved = save_calibration(path, {
                'line_start': (.25, .75),
                'line_end': (.8, .75),
                'service_side': 'positive',
                'hysteresis': .015,
                'detector': 'rtmdet_tiny',
            })
            self.assertEqual(load_calibration(path), saved)
            self.assertEqual(saved['detector'], 'rtmdet_tiny')
        start, end = normalized_line_from_canvas(
            {'type': 'line', 'left': 50, 'top': 50, 'x1': -40, 'y1': -30,
             'x2': 40, 'y2': 30},
            canvas_width=100, canvas_height=100,
        )
        self.assertEqual(start, (.1, .2))
        self.assertEqual(end, (.9, .8))

    def test_canvas_line_scale_and_rotation_are_applied(self):
        start, end = normalized_line_from_canvas(
            {
                'left': 50,
                'top': 50,
                'x1': -10,
                'y1': 0,
                'x2': 10,
                'y2': 0,
                'scaleX': 2,
                'angle': 90,
            },
            canvas_width=100,
            canvas_height=100,
        )
        self.assertAlmostEqual(start[0], .5)
        self.assertAlmostEqual(start[1], .3)
        self.assertAlmostEqual(end[0], .5)
        self.assertAlmostEqual(end[1], .7)

    def test_invalid_calibration_is_rejected(self):
        with self.assertRaises(ValueError):
            save_calibration('unused.json', {
                'line_start': (.5, .5),
                'line_end': (.5, .5),
                'service_side': 'positive',
            })
        with self.assertRaisesRegex(ValueError, 'detector'):
            save_calibration('unused.json', {
                'line_start': (.1, .5),
                'line_end': (.9, .5),
                'service_side': 'positive',
                'detector': 'invalid',
            })

class MatchingTests(unittest.TestCase):
    def test_matching_does_not_count_unknown_as_fraud(self):
        events = [{'event_id': 'a', 'timestamp_s': 10, 'beverage_type': 'espresso'},
                  {'event_id': 'b', 'timestamp_s': 13, 'beverage_type': 'espresso'},
                  {'event_id': 'c', 'timestamp_s': 14, 'beverage_type': 'indetermine'}]
        pos = [{'timestamp_s': 10, 'product': 'espresso', 'quantity': 1, 'status': 'paid'}]
        rows, report = reconcile(events, pos, window_s=5)
        self.assertEqual([r['status'] for r in rows], ['rapproche', 'a_verifier', 'inconcluant'])
        self.assertEqual(report['ecarts_a_verifier'], 1)

    def test_demo_generates_real_csv_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_demo(tmp)
            self.assertEqual(result['boissons_observees'], 7)
            self.assertEqual(result['ecarts_a_verifier'], 1)
            self.assertEqual(result['observations_inconclusives'], 1)
            for filename in ('events.csv','pos.csv','rapprochement.csv','rapport.json'):
                self.assertTrue((Path(tmp)/filename).exists())

class EvaluationTests(unittest.TestCase):
    def event(self, timestamp, *, track_id=1, object_type='cup',
              direction='positive'):
        return {
            'event_id': str(track_id),
            'track_id': track_id,
            'timestamp_s': timestamp,
            'object_type': object_type,
            'direction': direction,
        }

    def reference(self, timestamp, *, object_type='cup',
                  direction='positive', counted=True):
        return {
            'video': 'video-surv02.mp4',
            'timestamp': timestamp,
            'object_type': object_type,
            'direction': direction,
            'counted': counted,
        }

    def test_one_to_one_matching_counts_extra_detection_as_duplicate(self):
        result = evaluate_events(
            [self.event(1.0), self.event(1.1, track_id=2)],
            [self.reference(1.05)],
            tolerance_s=.2,
        )
        self.assertEqual(result['metrics']['true_positives'], 1)
        self.assertEqual(result['metrics']['false_positives'], 1)
        self.assertEqual(result['metrics']['false_negatives'], 0)
        self.assertEqual(result['metrics']['duplicates'], 1)
        self.assertEqual(result['metrics']['mean_absolute_time_error_s'], .05)

    def test_matching_handles_crossing_time_order_for_different_object_types(self):
        events = [
            self.event(1.0, object_type='cup'),
            self.event(1.2, track_id=2, object_type='bottle'),
        ]
        references = [
            self.reference(1.01, object_type='bottle'),
            self.reference(1.19, object_type='cup'),
        ]
        result = evaluate_events(events, references, tolerance_s=.3)
        self.assertEqual(result['metrics']['true_positives'], 2)
        self.assertEqual(result['metrics']['false_positives'], 0)
        self.assertEqual(result['metrics']['false_negatives'], 0)

    def test_event_outside_time_tolerance_is_fp_and_fn(self):
        result = evaluate_events(
            [self.event(1.0)], [self.reference(2.0)], tolerance_s=.2
        )
        self.assertEqual(result['metrics']['true_positives'], 0)
        self.assertEqual(result['metrics']['false_positives'], 1)
        self.assertEqual(result['metrics']['false_negatives'], 1)
        self.assertEqual(result['metrics']['mean_absolute_time_error_s'], None)

    def test_object_type_and_direction_must_match_when_annotated(self):
        result = evaluate_events(
            [self.event(1.0, object_type='bottle', direction='negative')],
            [self.reference(1.0)],
            tolerance_s=0,
        )
        self.assertEqual(result['metrics']['true_positives'], 0)
        self.assertEqual(result['metrics']['false_positives'], 1)
        self.assertEqual(result['metrics']['false_negatives'], 1)

    def test_non_counted_reference_does_not_add_false_negative(self):
        result = evaluate_events(
            [self.event(1.0)], [self.reference(1.0, counted=False)],
            tolerance_s=0,
        )
        self.assertEqual(result['ground_truth_events'], 0)
        self.assertEqual(result['metrics']['false_positives'], 1)
        self.assertEqual(result['metrics']['false_negatives'], 0)

    def test_no_ground_truth_leaves_metrics_unavailable(self):
        result = evaluate_events([self.event(1.0)], None)
        self.assertEqual(result['status'], 'indisponible')
        self.assertTrue(all(value is None for value in result['metrics'].values()))

    def test_csv_rows_are_validated_and_filtered_by_video_basename(self):
        rows = load_ground_truth_csv(io.StringIO(
            'video,timestamp,object_type,direction,counted\n'
            'video\\video-surv02.mp4,1.25,cup,positive,true\n'
            'other.mp4,2,bottle,negative,false\n'
        ))
        selected = ground_truth_for_video(rows, 'video-surv02.mp4')
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['timestamp'], 1.25)
        self.assertTrue(selected[0]['counted'])

    def test_ground_truth_requires_all_documented_columns(self):
        with self.assertRaisesRegex(ValueError, 'Colonnes ground truth'):
            load_ground_truth_csv(io.StringIO('video,timestamp\\na,1\\n'))

    def test_invalid_direction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Direction invalide'):
            load_ground_truth_csv(io.StringIO(
                'video,timestamp,object_type,direction,counted\n'
                'video-surv02.mp4,1,cup,sideways,true\n'
            ))

    def test_duplicate_annotation_is_reported(self):
        with self.assertRaisesRegex(ValueError, 'Doublon potentiel'):
            load_ground_truth_csv(io.StringIO(
                'video,timestamp,object_type,direction,counted\n'
                'video-surv02.mp4,1,cup,positive,true\n'
                'video-surv02.mp4,1,cup,positive,true\n'
            ))

    def test_invalid_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_events([], [], tolerance_s=-1)

    def test_empty_fully_annotated_interval_with_no_events_is_valid(self):
        result = evaluate_events(
            [],
            [],
            tolerance_s=1.0,
            annotated_intervals=[(0.0, 10.0)],
        )
        self.assertEqual(result['status'], 'calcule')
        self.assertEqual(result['ground_truth_events'], 0)
        self.assertEqual(result['metrics']['true_positives'], 0)
        self.assertEqual(result['metrics']['false_positives'], 0)
        self.assertEqual(result['metrics']['false_negatives'], 0)
        self.assertEqual(result['metrics']['precision'], 1.0)
        self.assertEqual(result['metrics']['recall'], 1.0)

    def test_predictions_outside_annotated_intervals_are_not_false_positives(self):
        result = evaluate_events(
            [self.event(20.0)],
            [],
            tolerance_s=1.0,
            annotated_intervals=[(0.0, 10.0)],
        )
        self.assertEqual(result['evaluated_detected_events'], 0)
        self.assertEqual(result['metrics']['false_positives'], 0)

    def test_signed_error_and_max_time_error_are_reported(self):
        result = evaluate_events(
            [self.event(1.0), self.event(2.0)],
            [self.reference(1.1)],
            tolerance_s=1.0,
        )
        metrics = result['metrics']
        self.assertEqual(metrics['signed_count_error'], 1)
        self.assertEqual(metrics['absolute_count_error'], 1)
        self.assertIn('max_absolute_time_error_s', metrics)

    def test_draft_and_ambiguous_annotations_are_excluded(self):
        draft = self.reference(1.0)
        draft['status'] = 'draft'
        ambiguous = self.reference(2.0)
        ambiguous['ambiguous'] = True
        result = evaluate_events(
            [],
            [draft, ambiguous],
            tolerance_s=1.0,
        )
        self.assertEqual(result['ground_truth_events'], 0)
        self.assertEqual(result['draft_events'], 1)
        self.assertEqual(result['ambiguous_events'], 1)


class DiagnosticTests(unittest.TestCase):
    def test_false_negative_classifies_only_supported_hypotheses(self):
        result = diagnose_error(
            error_type='false_negative',
            detection_seen=False,
            track_episode={'interruptions': 2, 'missing_frames': 5},
        )
        self.assertIn('detection_error', result['hypotheses'])
        self.assertIn('tracking_loss', result['hypotheses'])

    def test_false_positive_reports_false_crossing(self):
        result = diagnose_error(
            error_type='false_positive',
            calibration_consistent=False,
        )
        self.assertIn('false_crossing', result['hypotheses'])
        self.assertIn('calibration_problem', result['hypotheses'])


class VideoAnnotationTests(unittest.TestCase):
    def test_artifacts_are_separated_for_each_video(self):
        names = ('video-surv.mp4', 'video-surv01.mp4', 'video-surv02.mp4')
        paths = [video_artifact_paths(name) for name in names]
        self.assertEqual(len({path['calibration'] for path in paths}), 3)
        self.assertEqual(len({path['annotations'] for path in paths}), 3)
        self.assertEqual(len({path['evaluation'] for path in paths}), 3)

    def test_manual_annotations_round_trip_in_existing_ground_truth_schema(self):
        rows = [
            {
                'video': 'ignored-name.mp4',
                'timestamp': 2.125,
                'object_type': 'cup',
                'direction': 'positive',
                'counted': True,
            },
            {
                'timestamp': 4.5,
                'object_type': '',
                'direction': 'negative',
                'counted': False,
            },
        ]
        csv_text = serialize_video_annotations(
            r'C:\videos\video-surv02.mp4', rows
        )
        self.assertEqual(
            csv_text.splitlines()[0],
            'video,timestamp,object_type,direction,counted',
        )
        self.assertIn('video-surv02.mp4,2.125,cup,positive,True', csv_text)
        self.assertIn('video-surv02.mp4,4.5,,negative,False', csv_text)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'annotations' / 'ground_truth.csv'
            save_video_annotations(path, r'C:\videos\video-surv02.mp4', rows)
            loaded = load_video_annotations(path, 'video-surv02.mp4')
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]['timestamp'], 2.125)
        self.assertEqual(loaded[0]['object_type'], 'cup')
        self.assertTrue(loaded[0]['counted'])
        self.assertFalse(loaded[1]['counted'])
        self.assertTrue(all('row_number' not in row for row in loaded))

    def test_annotation_serialization_rejects_invalid_timestamp(self):
        with self.assertRaisesRegex(ValueError, 'Timestamp invalide'):
            serialize_video_annotations('video-surv.mp4', [{
                'timestamp': -1,
                'object_type': 'cup',
                'direction': 'positive',
                'counted': True,
            }])

if __name__ == '__main__':
    unittest.main()
