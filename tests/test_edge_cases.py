"""Casos límite: números inválidos, falta de ArUco, bloques que no son fichas y juego no reconocido."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src import config, logic, tiles

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIZE_PX = [round(v * config.WARP_PX_PER_MM) for v in config.DOMINO_SIZE_MM]   # (corto, largo) de una ficha


def vista_con_bloque(ancho, alto, cx=300, cy=250):
    """Vista oscura con un bloque claro: sirve de 'ficha' con la relación largo/corto que se quiera."""
    img = np.full((500, 600, 3), 30, np.uint8)
    cv2.rectangle(img, (cx - ancho // 2, cy - alto // 2), (cx + ancho // 2, cy + alto // 2), (225, 235, 235), -1)
    return img


class DeteccionTests(unittest.TestCase):
    def test_bloque_del_tamano_de_una_ficha_se_detecta(self):
        corto, largo = SIZE_PX
        self.assertEqual(len(tiles.detect(vista_con_bloque(corto, largo))), 1)

    def test_bloque_con_costado_visible_sigue_siendo_ficha(self):
        # una ficha tumbada se ve más ancha (se le ve el costado): relación ~1.5
        corto, largo = SIZE_PX
        self.assertEqual(len(tiles.detect(vista_con_bloque(round(corto * 1.3), largo))), 1)

    def test_cuadrado_como_un_aruco_no_es_ficha(self):
        self.assertEqual(tiles.detect(vista_con_bloque(150, 150)), [])

    def test_objeto_grande_e_irregular_no_es_ficha(self):
        img = np.full((500, 600, 3), 30, np.uint8)
        mano = np.array([[200, 150], [420, 140], [460, 230], [400, 330], [300, 320], [240, 260], [180, 240]], np.int32)
        cv2.fillPoly(img, [mano], (170, 200, 230))
        self.assertEqual(tiles.detect(img), [])

    def test_mesa_vacia_no_da_fichas(self):
        self.assertEqual(tiles.detect(np.full((500, 600, 3), 30, np.uint8)), [])
        self.assertEqual(tiles.bright_blobs(np.full((500, 600, 3), 30, np.uint8)), 0)


class RunTests(unittest.TestCase):
    def test_numero_invalido_responde_con_el_motivo(self):
        for n in (-1, 7, "3", None, True):
            with self.subTest(n=n):
                respuesta = logic.run(np.zeros((2, 2, 3), np.uint8), n)
                self.assertFalse(respuesta["found"])
                self.assertEqual(respuesta["message"], f"Invalid number {n} (must be 0-6)")

    def test_foto_de_otro_tamano_o_sin_aruco_responde_con_el_motivo(self):
        respuesta = logic.run(np.zeros((1080, 1920, 3), np.uint8), 3)
        self.assertEqual(respuesta["message"], "Only ArUco [] visible, need 2 of [0, 1, 2]")
        self.assertIsNone(respuesta["aruco_error_mm"])

        respuesta = logic.run(np.zeros((480, 640, 3), np.uint8), 3)
        self.assertTrue(respuesta["message"].startswith("Frame is 640x480"))

    def test_fila_de_juego_que_no_se_reconoce_avisa_en_vez_de_suponer_juego_vacio(self):
        frame = cv2.imread(str(ASSETS / "testlab1.jpg"))
        with patch.object(tiles, "detect", return_value=[]), patch.object(tiles, "bright_blobs", return_value=2):
            respuesta = logic.run(frame, 3)
        self.assertFalse(respuesta["found"])
        self.assertEqual(respuesta["message"], "Game row not recognized (tiles touching or out of the zone?)")
        self.assertIsNone(respuesta["place"])


if __name__ == "__main__":
    unittest.main()
