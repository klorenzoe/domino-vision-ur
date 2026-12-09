import importlib
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import numpy as np

original_roslibpy = sys.modules.get("roslibpy")
sys.modules["roslibpy"] = ModuleType("roslibpy")
try:
    domino_node = importlib.import_module("scripts.domino_node")
finally:
    if original_roslibpy is None:
        del sys.modules["roslibpy"]
    else:
        sys.modules["roslibpy"] = original_roslibpy


class DominoNodeTests(unittest.TestCase):
    def test_marker_centers_are_sorted_and_reported_in_original_pixels(self):
        corners = {
            0: np.array([[1.0, 2.0], [5.0, 2.0], [5.0, 6.0], [1.0, 6.0]]),
            1: np.array([[3.0, 4.0], [7.0, 4.0], [7.0, 8.0], [3.0, 8.0]]),
            2: np.array([[10.0, 10.0], [14.0, 10.0], [14.0, 14.0], [10.0, 14.0]]),
            3: np.array([[12.0, 14.0], [16.0, 14.0], [16.0, 18.0], [12.0, 18.0]]),
        }

        with (
            patch.object(domino_node.calibration, "detect_markers", return_value=corners) as detect_markers,
            patch.object(
                domino_node.calibration,
                "distort_points",
                side_effect=lambda points: points + np.array([100.0, 200.0]),
            ),
        ):
            frame = np.zeros((1, 1, 3), dtype=np.uint8)
            centers = domino_node.calibration.marker_centers_px(frame)
            detect_markers.assert_called_once_with(frame, marker_ids=(0, 1, 2, 3))

        self.assertEqual(centers, [
            {"id": 0, "center_px": [103.0, 204.0]},
            {"id": 1, "center_px": [105.0, 206.0]},
            {"id": 2, "center_px": [112.0, 212.0]},
            {"id": 3, "center_px": [114.0, 216.0]},
        ])

    def test_error_report_includes_empty_aruco_list(self):
        self.assertEqual(domino_node.reporte_de_error(3, "error")["arucos"], [])


if __name__ == "__main__":
    unittest.main()
