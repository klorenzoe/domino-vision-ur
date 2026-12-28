import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from src import main


class MainTests(unittest.TestCase):
    def _run_cli(self, vision_args):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        report = {"number": 1, "found": False, "message": "ejemplo"}
        output = io.StringIO()
        args = ["src.main", "--image", "frame.jpg", "--number", "1", *vision_args]

        with (
            patch.object(sys, "argv", args),
            patch.object(main.cv2, "imread", return_value=frame),
            patch.object(main, "run", return_value=report) as run,
            contextlib.redirect_stdout(output),
        ):
            main.main()

        return json.loads(output.getvalue()), run, frame

    def test_classic_cli_prints_the_contract_report_as_is(self):
        result, run, frame = self._run_cli(["--vision", "classic"])

        self.assertEqual(result, {"number": 1, "found": False, "message": "ejemplo"})
        run.assert_called_once_with(frame, 1, debug=None)

    def test_yolo_cli_passes_the_detector_to_run(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as weights:
            detector = object()
            detector_class = Mock(return_value=detector)
            fake_neural_tiles = ModuleType("src.neural_tiles")
            fake_neural_tiles.YoloTileDetector = detector_class

            with patch.dict(sys.modules, {"src.neural_tiles": fake_neural_tiles}):
                result, run, frame = self._run_cli([
                    "--vision", "nn",
                    "--weights", weights.name,
                    "--conf", "0.70",
                    "--imgsz", "640",
                ])

        self.assertEqual(result["number"], 1)
        detector_class.assert_called_once_with(Path(weights.name), conf=0.70, imgsz=640)
        run.assert_called_once_with(frame, 1, tile_detector=detector, debug=None)


if __name__ == "__main__":
    unittest.main()
