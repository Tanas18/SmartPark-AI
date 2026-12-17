"""Run with python -m unittest discover -s tests from the repository root."""
import unittest
from unittest.mock import Mock
import numpy as np
from src.space_detection import combine_views, detect_spaces


def boxes(xs, scores):
    points = np.array([[[x, 0], [x+8, 0], [x+8, 16], [x, 16]]
                       for x in xs], dtype=np.float32).reshape(-1, 4, 2)
    return points, np.array(scores, dtype=np.float32)


class SpaceDetectionTests(unittest.TestCase):
    def test_duplicate_is_removed_and_neighbor_kept(self):
        base = boxes([0, 10], [.8, .7])
        detail = boxes([1, 20], [.75, .6])
        p, _ = combine_views(base, detail, 10000)
        self.assertEqual(sorted(p[:, 0, 0]), [0, 10, 20])

    def test_empty_scene(self):
        empty = boxes([], [])
        self.assertEqual(len(combine_views(empty, empty, 10000)[0]), 0)

    def test_strong_scene_uses_only_previous_high_confidence_boxes(self):
        model = Mock()
        p, s = boxes(range(0, 60, 10), [.95, .94, .91, .88, .55, .42])
        result = Mock()
        result.obb = unittest.mock.MagicMock()
        result.obb.__len__.return_value = len(p)
        result.obb.xyxyxyxy.cpu().numpy.return_value = p
        result.obb.conf.cpu().numpy.return_value = s
        model.predict.return_value = [result]
        specialist = Mock()
        actual, scores = detect_spaces(model, np.zeros((100, 100, 3)), specialist=specialist)
        specialist.predict.assert_not_called()
        np.testing.assert_array_equal(actual, p[:5])
        np.testing.assert_array_equal(scores, s[:5])
        model.predict.assert_called_once()
        self.assertEqual(model.predict.call_args.kwargs['imgsz'], 640)

    def test_weak_isolated_box_needs_support(self):
        p, _ = combine_views(boxes([], []), boxes([0], [.15]), 10000)
        self.assertEqual(len(p), 0)

    def test_specialist_does_not_count_duplicate_views(self):
        from src.specialist import refine
        base = boxes(range(0, 100, 10), [.65] * 10)
        p, scores = refine((base, base, base), base, 40000)
        self.assertEqual(len(p), 10)
        self.assertEqual(len(scores), 10)
