import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src import neural_tiles


class FakeModel:
    names = {0: "domino"}

    def __init__(self, result):
        self.result = result

    def predict(self, source, *, conf, imgsz, verbose, retina_masks):
        self.last_call = (source, conf, imgsz, verbose, retina_masks)
        return [self.result]


def identity_maps(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return x, y


class NeuralTileDetectorTests(unittest.TestCase):
    def test_converts_raw_mask_to_rectified_tile(self):
        mask = np.zeros((1, 100, 100), dtype=np.float32)
        mask[0, 32:67, 15:85] = 1.0
        result = SimpleNamespace(
            boxes=SimpleNamespace(
                cls=np.array([0.0]),
                conf=np.array([0.91]),
            ),
            masks=SimpleNamespace(data=mask),
        )
        detector = neural_tiles.YoloTileDetector("unused.pt", model=FakeModel(result))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(
            neural_tiles.calibration,
            "rectify_maps",
            side_effect=lambda _: identity_maps(frame.shape[:2]),
        ):
            found = detector(frame, frame, np.eye(3))

        self.assertEqual(len(found), 1)
        tile = found[0]
        self.assertTrue(tile.reliable)
        self.assertAlmostEqual(tile.center_px[0], 49.5, delta=1.0)
        self.assertAlmostEqual(tile.center_px[1], 49.0, delta=1.0)
        self.assertEqual(tile.crop.shape, (40, 80, 3))
        self.assertEqual([half.shape[0] for half in tile.halves], [40, 40])
        self.assertEqual(sum(half.shape[1] for half in tile.halves), 80)

    def test_removes_neighbor_pixels_outside_instance_mask_before_cropping(self):
        mask = np.zeros((1, 100, 100), dtype=np.float32)
        mask[0, 32:67, 15:85] = 1.0
        mask[0, 48, 20] = 0.0
        frame = np.full((100, 100, 3), 60, dtype=np.uint8)
        frame[32:67, 15:85] = 220
        frame[48, 20] = 0
        result = SimpleNamespace(
            boxes=SimpleNamespace(
                cls=np.array([0.0]),
                conf=np.array([0.91]),
            ),
            masks=SimpleNamespace(data=mask),
        )
        detector = neural_tiles.YoloTileDetector("unused.pt", model=FakeModel(result))
        captured_frames = []
        original_tile_from_contour = neural_tiles.tiles.tile_from_contour

        def capture_isolated_frame(image, contour, reliable=True):
            captured_frames.append(image.copy())
            return original_tile_from_contour(image, contour, reliable)

        with (
            patch.object(
                neural_tiles.calibration,
                "rectify_maps",
                side_effect=lambda _: identity_maps(frame.shape[:2]),
            ),
            patch.object(
                neural_tiles.tiles,
                "tile_from_contour",
                side_effect=capture_isolated_frame,
            ),
        ):
            found = detector(frame, frame, np.eye(3))

        self.assertEqual(len(found), 1)
        self.assertEqual(len(captured_frames), 1)
        self.assertGreater(int(captured_frames[0][48, 20, 0]), 150)
        self.assertEqual(int(captured_frames[0][50, 50, 0]), 220)

    def test_returns_no_tiles_when_yolo_has_no_detections(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        empty_results = (
            SimpleNamespace(boxes=None, masks=None),
            SimpleNamespace(
                boxes=SimpleNamespace(cls=np.array([]), conf=np.array([])),
                masks=None,
            ),
        )
        for result in empty_results:
            with self.subTest(result=result):
                detector = neural_tiles.YoloTileDetector(
                    "unused.pt",
                    model=FakeModel(result),
                )
                self.assertEqual(detector(frame, frame, np.eye(3)), [])

    def test_rejects_checkpoint_with_wrong_class_names(self):
        model = FakeModel(SimpleNamespace(boxes=None, masks=None))
        model.names = {0: "person"}

        with self.assertRaisesRegex(ValueError, "una sola clase llamada 'domino'"):
            neural_tiles.YoloTileDetector("unused.pt", model=model)

    def test_rejects_mismatched_mask_and_box_counts(self):
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=np.array([0.0]), conf=np.array([0.9])),
            masks=SimpleNamespace(data=np.zeros((2, 100, 100), dtype=np.float32)),
        )
        detector = neural_tiles.YoloTileDetector("unused.pt", model=FakeModel(result))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with self.assertRaisesRegex(RuntimeError, "cantidades distintas"):
            detector(frame, frame, np.eye(3))


if __name__ == "__main__":
    unittest.main()
