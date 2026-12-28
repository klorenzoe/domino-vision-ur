"""logic.run sobre fotos reales del lab (assets/): lecturas de fichas y respuestas del contrato."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import calibration, config, logic, tiles

ASSETS = Path(__file__).resolve().parents[1] / "assets"
CONTRACT_KEYS = {"number", "found", "tile", "side", "pick", "place", "aruco_error_mm", "message"}


def read(name: str) -> np.ndarray:
    frame = cv2.imread(str(ASSETS / name))
    assert frame is not None, name
    return frame


def read_zone(frame, zone, hint):
    """Valores (A, B) de las fichas de una zona, de izquierda a derecha en la imagen."""
    view = calibration.locate_table(frame)
    found = [t for t in tiles.detect(calibration.warp_zone(frame, view, zone), hint) if t.ok]
    return [t.values for t in sorted(found, key=lambda t: t.center_px[0])]


class ReadTilesTests(unittest.TestCase):
    def test_game_row_and_pool_of_testlab1(self):
        frame = read("testlab1.jpg")
        self.assertEqual(
            read_zone(frame, config.GAME_ZONE_ROBOT_MM, tiles.RIGHT),
            [(3, 3), (6, 2), (3, 5), (1, 2), (1, 3), (4, 3), (5, 4)],
        )
        self.assertEqual(
            read_zone(frame, config.POOL_ZONE_ROBOT_MM, tiles.DOWN),
            [(6, 5), (5, 5), (1, 4)],
        )

    def test_pool_of_20261211(self):
        frame = read("20261211-171954-n5.jpg")
        self.assertEqual(
            read_zone(frame, config.POOL_ZONE_ROBOT_MM, tiles.DOWN),
            [(5, 4), (5, 5), (5, 6), (4, 6)],
        )

    def test_touching_tiles_in_l_shape_are_separated(self):
        frame = read("lab-2026-12-10.jpg")
        self.assertEqual(
            sorted(read_zone(frame, config.POOL_ZONE_ROBOT_MM, tiles.DOWN)),
            [(3, 4), (4, 2)],
        )


class RunTests(unittest.TestCase):
    def test_empty_game_answers_with_start_pose_and_closest_tile_in_reach(self):
        answer = logic.run(read("20261211-171954-n5.jpg"), 5)
        self.assertEqual(set(answer), CONTRACT_KEYS)
        self.assertTrue(answer["found"])
        self.assertEqual(answer["tile"], [5, 5])
        self.assertEqual(answer["side"], "center")
        self.assertIsNone(answer["message"])
        self.assertLess(answer["aruco_error_mm"], 5)
        self.assertEqual(set(answer["pick"]), {"x", "y", "yaw", "grasp", "open_mm"})
        self.assertEqual(set(answer["place"]), {"x", "y", "yaw", "release_mm"})

    def test_tile_out_of_reach_is_skipped_for_the_next_one(self):
        answer = logic.run(read("20261211-171954-n5.jpg"), 4)
        self.assertEqual(answer["tile"], [4, 6])   # la 5|4 también tiene 4 pero queda más cerca de la base que REACH_MIN_MM

    def test_number_missing_from_the_ends_of_the_game(self):
        answer = logic.run(read("testlab1.jpg"), 5)
        self.assertFalse(answer["found"])
        self.assertEqual(answer["message"], "Number 5 not found at the ends of the game")

    def test_game_end_out_of_reach(self):
        answer = logic.run(read("testlab1.jpg"), 4)
        self.assertEqual(answer["message"], "Number 4 is at an end of the game the robot cannot reach")

    def test_number_not_in_pool(self):
        answer = logic.run(read("lab-2026-12-10.jpg"), 5)
        self.assertEqual(answer["message"], "No tile with number 5 in the pool")
        self.assertEqual(answer["side"], "center")

    def test_game_end_with_number_but_no_tile_in_pool_still_reports_the_place(self):
        answer = logic.run(read("testlab1.jpg"), 3)
        self.assertFalse(answer["found"])
        self.assertEqual(answer["message"], "No tile with number 3 in the pool")
        self.assertEqual(answer["side"], "left")
        self.assertEqual(set(answer["place"]), {"x", "y", "yaw"})


if __name__ == "__main__":
    unittest.main()
