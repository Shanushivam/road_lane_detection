import numpy as np

from lane_detector import LaneDetector


def test_annotate_preserves_frame_shape_and_type():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[300:480, 120:130] = (255, 255, 255)
    frame[300:480, 510:520] = (0, 255, 255)

    result = LaneDetector().annotate(frame)

    assert result.shape == frame.shape
    assert result.dtype == np.uint8
