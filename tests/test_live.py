from __future__ import annotations

import numpy as np
import pytest

from cafevision.live import LiveDetectionFilter

torch = pytest.importorskip('torch')
Results = pytest.importorskip('ultralytics.engine.results').Results


def frame_with_boxes(*boxes):
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    return Results(
        frame,
        path='test',
        names={0: 'glass', 1: 'cup'},
        boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6),
    )


def test_isolated_detection_is_never_drawn():
    detection_filter = LiveDetectionFilter()
    false_positive = (40, 20, 110, 120, .99, 0)
    for frame in (frame_with_boxes(false_positive), frame_with_boxes(),
                  frame_with_boxes(false_positive)):
        assert np.array_equal(detection_filter.confirm(frame).plot(), frame.orig_img)


def test_only_current_overlapping_detection_of_same_class_is_drawn():
    detection_filter = LiveDetectionFilter()
    assert len(detection_filter.confirm(frame_with_boxes((20, 35, 60, 100, .8, 0)))) == 0

    result = detection_filter.confirm(frame_with_boxes(
        (22, 35, 62, 100, .8, 0),
        (32, 40, 64, 104, .8, 0),
        (19, 35, 60, 100, .8, 1),
        (155, 35, 205, 100, .8, 0),
    ))

    assert result.boxes.xyxy.tolist() == [[22, 35, 62, 100]]
    assert result.boxes.cls.tolist() == [0]
    assert not np.array_equal(result.plot(), result.orig_img)
