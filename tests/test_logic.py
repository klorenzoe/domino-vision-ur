import unittest
from unittest.mock import patch

import numpy as np

from src import calibration, config, logic, tiles


def make_tile(center, angle, values, reliable=True):
    halves = tuple(np.full((4, 4, 3), value, dtype=np.uint8) for value in values)
    return tiles.Tile(
        contour=np.empty((0, 1, 2), dtype=np.int32),
        center_px=center,
        angle_deg=angle,
        size_px=(20.0, 40.0),
        crop=np.zeros((4, 8, 3), dtype=np.uint8),
        halves=halves,
        reliable=reliable,
    )


class LogicTests(unittest.TestCase):
    def test_fixed_game_side_selection_is_configurable(self):
        left_tile = make_tile((300.0, 50.0), 0.0, (1, 2))
        right_tile = make_tile((900.0, 50.0), 0.0, (3, 4))
        left = logic._DetectedTile(left_tile, (300.0, 50.0))
        right = logic._DetectedTile(right_tile, (900.0, 50.0))

        with patch.object(config, "GAME_SIDE_SELECTION", "right"):
            self.assertEqual(logic._choose_side(left, right), "right")

    def test_optional_detector_receives_original_and_rectified_frames(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        rectified = np.full_like(frame, 1)
        homography = np.eye(3)
        calls = []

        def detector(source, warped, H):
            calls.append((source, warped, H))
            return []

        with (
            patch.object(calibration, "rectify", return_value=(rectified, homography)),
            patch.object(tiles, "detect_tiles", side_effect=AssertionError("classic detector used")),
        ):
            report = logic.run(frame, 4, tile_detector=detector)

        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], frame)
        self.assertIs(calls[0][1], rectified)
        self.assertIs(calls[0][2], homography)
        self.assertEqual(report["game"]["found"], False)
        self.assertEqual(report["message"]["origin"], "game")

    def test_selects_game_side_with_more_clearance_when_both_match(self):
        left = make_tile((300.0, 50.0), 0.0, (4, 1))
        right = make_tile((900.0, 50.0), 0.0, (2, 4))
        pool = make_tile((700.0, 150.0), 92.07, (4, 2))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        with (
            patch.object(calibration, "rectify", return_value=(frame, np.eye(3))),
            patch.object(calibration, "table_mm_to_px", side_effect=lambda point, _: point),
            patch.object(calibration, "table_to_robot", side_effect=lambda point: (point[0] - 500, point[1], 0)),
            patch.object(calibration, "table_angle_to_robot_deg", side_effect=lambda angle: angle),
            patch.object(tiles, "detect_tiles", return_value=[left, right, pool]),
            patch.object(config, "WARP_PX_PER_MM", 1.0),
            patch.object(config, "GAME_ZONE_MM", (0.0, 0.0, 1000.0, 100.0)),
            patch.object(config, "POOL_ZONE_MM", (0.0, 100.0, 1000.0, 200.0)),
            patch.object(config, "GAME_SIDE_SELECTION", "most_space"),
            patch.object(logic.pips, "read_half", side_effect=lambda half: (int(half[0, 0, 0]), 0.99)),
        ):
            report = logic.run(frame, 4)

        self.assertEqual(report["game"]["side"], "left")
        self.assertEqual(report["game"]["values"], [4, 1])
        self.assertTrue(report["pool"]["found"])
        self.assertEqual(report["pool"]["n_position"], "up")
        self.assertAlmostEqual(report["pool"]["gripper_yaw_deg"], 2.07)

    def test_pool_n_position_uses_requested_half(self):
        left = make_tile((300.0, 50.0), 0.0, (2, 1))
        right = make_tile((900.0, 50.0), 0.0, (3, 4))
        pool = make_tile((700.0, 150.0), 92.07, (3, 2))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        with (
            patch.object(calibration, "rectify", return_value=(frame, np.eye(3))),
            patch.object(calibration, "table_mm_to_px", side_effect=lambda point, _: point),
            patch.object(calibration, "table_to_robot", side_effect=lambda point: (point[0] - 500, point[1], 0)),
            patch.object(calibration, "table_angle_to_robot_deg", side_effect=lambda angle: angle),
            patch.object(tiles, "detect_tiles", return_value=[left, right, pool]),
            patch.object(config, "WARP_PX_PER_MM", 1.0),
            patch.object(config, "GAME_ZONE_MM", (0.0, 0.0, 1000.0, 100.0)),
            patch.object(config, "POOL_ZONE_MM", (0.0, 100.0, 1000.0, 200.0)),
            patch.object(config, "GAME_SIDE_SELECTION", "most_space"),
            patch.object(logic.pips, "read_half", side_effect=lambda half: (int(half[0, 0, 0]), 0.99)),
        ):
            report = logic.run(frame, 2)

        self.assertTrue(report["pool"]["found"])
        self.assertEqual(report["pool"]["values"], [3, 2])
        self.assertEqual(report["pool"]["n_position"], "down")

    def test_pool_n_position_rejects_nearly_horizontal_tile(self):
        left = make_tile((300.0, 50.0), 0.0, (2, 1))
        right = make_tile((900.0, 50.0), 0.0, (3, 4))
        pool = make_tile((700.0, 150.0), 10.0, (3, 2))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        with (
            patch.object(calibration, "rectify", return_value=(frame, np.eye(3))),
            patch.object(tiles, "detect_tiles", return_value=[left, right, pool]),
            patch.object(config, "WARP_PX_PER_MM", 1.0),
            patch.object(config, "GAME_ZONE_MM", (0.0, 0.0, 1000.0, 100.0)),
            patch.object(config, "POOL_ZONE_MM", (0.0, 100.0, 1000.0, 200.0)),
            patch.object(config, "GAME_SIDE_SELECTION", "most_space"),
            patch.object(logic.pips, "read_half", side_effect=lambda half: (int(half[0, 0, 0]), 0.99)),
        ):
            with self.assertRaisesRegex(ValueError, "demasiado horizontal"):
                logic.run(frame, 2)

    def test_searches_pool_even_when_number_is_absent_from_game_ends(self):
        left = make_tile((300.0, 50.0), 0.0, (1, 2))
        right = make_tile((900.0, 50.0), 0.0, (3, 1))
        pool = make_tile((700.0, 150.0), 90.0, (4, 2))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        read_half = lambda half: (int(half[0, 0, 0]), 0.99)

        with (
            patch.object(calibration, "rectify", return_value=(frame, np.eye(3))),
            patch.object(tiles, "detect_tiles", return_value=[left, right, pool]),
            patch.object(config, "WARP_PX_PER_MM", 1.0),
            patch.object(config, "GAME_ZONE_MM", (0.0, 0.0, 1000.0, 100.0)),
            patch.object(config, "POOL_ZONE_MM", (0.0, 100.0, 1000.0, 200.0)),
            patch.object(logic.pips, "read_half", side_effect=read_half) as reader,
        ):
            report = logic.run(frame, 4)

        self.assertEqual(report["game"]["found"], False)
        self.assertEqual(report["pool"]["found"], True)
        self.assertEqual(report["pool"]["values"], [4, 2])
        self.assertEqual(report["message"]["origin"], "game")
        self.assertEqual(reader.call_count, 6)

    def test_calibration_error_returns_null_findings(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch.object(
            calibration,
            "rectify",
            side_effect=calibration.CalibrationError("markers missing"),
        ):
            report = logic.run(frame, 3)

        self.assertIsNone(report["game"]["found"])
        self.assertIsNone(report["pool"]["found"])
        self.assertEqual(report["message"]["origin"], "calibration")

    def test_rejects_number_outside_supported_range(self):
        with self.assertRaises(ValueError):
            logic.run(np.zeros((1, 1, 3), dtype=np.uint8), 7)


if __name__ == "__main__":
    unittest.main()
