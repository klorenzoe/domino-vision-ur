import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src import calibration, config, logic, neural_tiles, tiles

ASSETS = Path(__file__).resolve().parents[1] / "assets"


class FakeModel:
    names = {0: "domino"}

    def __init__(self, masks, confidences=None):
        self.masks = np.float32(masks)
        self.confidences = np.float32([0.9] * len(masks) if confidences is None else confidences)
        self.calls = 0

    def predict(self, source, *, conf, imgsz, verbose, retina_masks):
        self.calls += 1
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=np.zeros(len(self.masks)), conf=self.confidences),
            masks=SimpleNamespace(data=self.masks),
        )
        return [result]


def classic_masks(frame, view):
    """Máscaras de las fichas que lee la visión clásica, proyectadas de vuelta a la foto."""
    masks = []
    for zone, hint in ((config.POOL_ZONE_ROBOT_MM, tiles.DOWN), (config.GAME_ZONE_ROBOT_MM, tiles.RIGHT)):
        x0, y0, _, _ = calibration.zone_table(zone)
        img = calibration.warp_zone(frame, view, zone)
        for tile in tiles.detect(img, hint):
            table = tile.box / config.WARP_PX_PER_MM + [x0, y0]
            polygon = np.int32(calibration.table_to_px(table, view))
            mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(mask, [polygon], 1)
            masks.append(mask)
    return masks


class YoloTileDetectorTests(unittest.TestCase):
    def test_same_answer_as_classic_vision_from_instance_masks(self):
        frame = cv2.imread(str(ASSETS / "20261211-171954-n5.jpg"))
        model = FakeModel(classic_masks(frame, calibration.locate_table(frame)))
        detector = neural_tiles.YoloTileDetector("unused.pt", model=model)

        answer = logic.run(frame, 5, tile_detector=detector)

        classic = logic.run(frame, 5)
        self.assertTrue(answer["found"])
        self.assertEqual((answer["tile"], answer["side"]), (classic["tile"], classic["side"]))
        self.assertEqual(answer["pick"]["grasp"], classic["pick"]["grasp"])
        for axis in ("x", "y"):  # la caja sale de la máscara: ±0.5 mm
            self.assertAlmostEqual(answer["pick"][axis], classic["pick"][axis], delta=0.0005)
        self.assertEqual(model.calls, 1)  # una sola inferencia para las dos zonas

    def test_ignores_masks_that_are_not_tile_sized(self):
        frame = cv2.imread(str(ASSETS / "testlab1.jpg"))
        view = calibration.locate_table(frame)
        blob = np.zeros(frame.shape[:2], np.uint8)
        blob[100:400, 100:400] = 1
        detector = neural_tiles.YoloTileDetector("unused.pt", model=FakeModel([blob]))
        pool = config.POOL_ZONE_ROBOT_MM

        found = detector(frame, view, pool, calibration.warp_zone(frame, view, pool), tiles.DOWN)

        self.assertEqual(found, [])

    def test_low_confidence_masks_are_dropped(self):
        frame = cv2.imread(str(ASSETS / "20261211-171954-n5.jpg"))
        masks = classic_masks(frame, calibration.locate_table(frame))
        model = FakeModel(masks, confidences=[0.1] * len(masks))
        detector = neural_tiles.YoloTileDetector("unused.pt", conf=0.5, model=model)

        self.assertEqual(detector.masks(frame), [])

    def test_checkpoint_must_be_a_single_domino_class(self):
        model = FakeModel([])
        model.names = {0: "domino", 1: "other"}
        with self.assertRaises(ValueError):
            neural_tiles.YoloTileDetector("unused.pt", model=model)

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            neural_tiles.YoloTileDetector("does-not-exist.pt")


if __name__ == "__main__":
    unittest.main()
