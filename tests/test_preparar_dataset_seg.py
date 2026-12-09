import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "poc_nn" / "yolo" / "preparar_dataset_seg.py"


class PrepareYoloDatasetTests(unittest.TestCase):
    def test_exact_video_frames_can_be_selected_for_validation_and_test(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            labels = root / "annotations"
            output = root / "dataset"
            images.mkdir()
            labels.mkdir()

            stems = [
                "01_VIDEO_frame000000",
                "01_VIDEO_frame000030",
                "01_VIDEO_frame000060",
                "01_VIDEO_frame000090",
            ]
            for stem in stems:
                (images / f"{stem}.png").write_bytes(b"image")
                (labels / f"{stem}.txt").write_text(
                    "0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8"
                )

            command = [
                sys.executable,
                str(SCRIPT),
                str(images),
                str(labels),
                "--val",
                "01_VIDEO_frame000030",
                "--test",
                "01_VIDEO_frame000060",
                "--out",
                str(output),
            ]
            result = subprocess.run(
                command + ["--check-only"],
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("train=2, val=1, test=1", result.stdout)
            self.assertFalse(output.exists())

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output / "images" / "val" / "01_VIDEO_frame000030.png").is_file())
            self.assertTrue((output / "labels" / "test" / "01_VIDEO_frame000060.txt").is_file())
            self.assertTrue((output / "data.yaml").is_file())
            self.assertTrue((images / "01_VIDEO_frame000030.png").is_file())


if __name__ == "__main__":
    unittest.main()
