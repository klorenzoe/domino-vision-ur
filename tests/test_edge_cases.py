"""Casos límite de la detección de fichas: que no se pierdan en silencio y que se avise cuando se descartan."""

import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src import config, logic, neural_tiles, tiles


def imagen_con_bloque(ancho, alto, cx=300, cy=250):
    """Imagen oscura con un bloque claro: sirve de 'ficha' con la relación largo/corto que se quiera."""
    img = np.full((500, 600, 3), 30, np.uint8)
    cv2.rectangle(img, (cx - ancho // 2, cy - alto // 2), (cx + ancho // 2, cy + alto // 2), (225, 235, 235), -1)
    return img


class ClasicoTests(unittest.TestCase):
    def test_ficha_suelta_tumbada_con_relacion_baja_no_se_pierde(self):
        # 101x75 (relación 1.35): lo que sale una ficha tumbada cuando se le ve el costado
        self.assertEqual(len(tiles.detect_tiles(imagen_con_bloque(101, 75), use_calibration_zones=False)), 1)

    def test_el_respaldo_salva_la_ficha_aunque_el_limite_sea_el_antiguo(self):
        with patch.object(tiles, "_ASPECT_MIN", 1.4):
            self.assertEqual(len(tiles.detect_tiles(imagen_con_bloque(101, 75), use_calibration_zones=False)), 1)

    def test_bloque_cuadrado_que_no_se_separa_se_anota_como_descartado(self):
        rechazados = []
        encontradas = tiles.detect_tiles(imagen_con_bloque(75, 75), use_calibration_zones=False, rejected=rechazados)
        self.assertEqual(encontradas, [])
        self.assertEqual([r["reason"] for r in rechazados], ["touching tiles could not be separated"])

    def test_objeto_grande_e_irregular_se_anota_como_descartado(self):
        img = np.full((500, 600, 3), 30, np.uint8)
        mano = np.array([[200, 150], [420, 140], [460, 230], [400, 330], [300, 320], [240, 260], [180, 240]], np.int32)
        cv2.fillPoly(img, [mano], (170, 200, 230))
        rechazados = []
        self.assertEqual(tiles.detect_tiles(img, use_calibration_zones=False, rejected=rechazados), [])
        self.assertEqual(len(rechazados), 1)
        self.assertIn("too large", rechazados[0]["reason"])


class FakeModel:
    names = {0: "domino"}

    def __init__(self, result):
        self.result = result

    def predict(self, source, *, conf, imgsz, verbose, retina_masks):
        return [self.result]


class YoloTests(unittest.TestCase):
    def detectar(self, alto, ancho):
        mascara = np.zeros((1, 100, 100), dtype=np.float32)
        mascara[0, 20:20 + alto, 10:10 + ancho] = 1.0
        resultado = SimpleNamespace(
            boxes=SimpleNamespace(cls=np.array([0.0]), conf=np.array([0.9])),
            masks=SimpleNamespace(data=mascara),
        )
        detector = neural_tiles.YoloTileDetector("unused.pt", model=FakeModel(resultado))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        y, x = np.indices(frame.shape[:2], dtype=np.float32)
        with patch.object(neural_tiles.calibration, "rectify_maps", return_value=(x, y)):
            return detector, detector(frame, frame, np.eye(3))

    def test_ficha_tumbada_con_relacion_baja_se_acepta(self):
        _, encontradas = self.detectar(alto=50, ancho=60)  # relación 1.2
        self.assertEqual(len(encontradas), 1)

    def test_mascara_cuadrada_se_descarta_y_se_anota(self):
        detector, encontradas = self.detectar(alto=60, ancho=60)  # relación 1.0
        self.assertEqual(encontradas, [])
        self.assertEqual([r["reason"] for r in detector.rejected], ["aspect ratio out of range"])


class AvisosTests(unittest.TestCase):
    def descartado_en_juego(self):
        x, y = 300.0, 270.0  # mm de mesa, dentro de GAME_ZONE_MM
        return {"reason": "too large (hand, glare or several tiles?)", "area": 9000.0, "aspect": 1.3,
                "center_px": (x * config.WARP_PX_PER_MM, y * config.WARP_PX_PER_MM)}

    def test_avisa_si_se_descarto_algo_y_el_juego_quedo_vacio(self):
        with self.assertWarnsRegex(UserWarning, "Object discarded in the game zone"):
            logic._warn_discarded_in_game_zone([self.descartado_en_juego()], [])

    def test_no_avisa_si_el_juego_ya_tiene_fichas(self):
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            logic._warn_discarded_in_game_zone([self.descartado_en_juego()], [object()])
        self.assertEqual(avisos, [])

    def test_avisa_de_ficha_del_juego_casi_vertical(self):
        ficha = tiles.Tile(
            contour=np.empty((0, 1, 2), dtype=np.int32), center_px=(640.0, 600.0), angle_deg=85.0,
            size_px=(50.0, 100.0), crop=np.zeros((4, 8, 3), np.uint8),
            halves=(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)),
        )
        detectada = logic._DetectedTile(ficha, (300.0, 280.0))
        with self.assertWarnsRegex(UserWarning, "nearly vertical"):
            logic._warn_if_nearly_vertical(detectada, detectada)


if __name__ == "__main__":
    unittest.main()
