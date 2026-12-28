import importlib
import sys
import unittest
from types import ModuleType

original_roslibpy = sys.modules.get("roslibpy")
sys.modules["roslibpy"] = ModuleType("roslibpy")
try:
    domino_node = importlib.import_module("scripts.domino_node")
finally:
    if original_roslibpy is None:
        del sys.modules["roslibpy"]
    else:
        sys.modules["roslibpy"] = original_roslibpy

CONTRACT_KEYS = {"number", "found", "tile", "side", "pick", "place", "aruco_error_mm", "message"}


class DominoNodeTests(unittest.TestCase):
    def test_error_report_keeps_the_contract_format(self):
        report = domino_node.reporte_de_error(3, "Table camera not available")

        self.assertEqual(set(report), CONTRACT_KEYS)
        self.assertEqual(report["number"], 3)
        self.assertFalse(report["found"])
        self.assertEqual(report["message"], "Table camera not available")

    def test_example_report_is_a_real_answer_with_the_contract_fields(self):
        self.assertEqual(set(domino_node.EJEMPLO_REPORTE), CONTRACT_KEYS)
        self.assertEqual(set(domino_node.EJEMPLO_REPORTE["pick"]), {"x", "y", "yaw", "grasp", "open_mm"})
        self.assertEqual(set(domino_node.EJEMPLO_REPORTE["place"]), {"x", "y", "yaw", "release_mm"})

    def test_test_mode_cases_use_the_contract_messages(self):
        expected = {
            "game": "Number 4 not found at the ends of the game",
            "pool": "No tile with number 4 in the pool",
            "calibration": "Only ArUco [0] visible, need 2 of [0, 1, 2]",
        }
        for case, message in expected.items():
            with self.subTest(case=case):
                report = domino_node.reporte_de_prueba(4, case)
                self.assertEqual(set(report), CONTRACT_KEYS)
                self.assertFalse(report["found"])
                self.assertEqual(report["message"], message)

        ok = domino_node.reporte_de_prueba(4, "ok")
        self.assertTrue(ok["found"])
        self.assertEqual((ok["number"], ok["tile"][0]), (4, 4))
        self.assertIsNone(ok["message"])


if __name__ == "__main__":
    unittest.main()
