"""Lado del juego donde está el número N y dónde colocar la ficha nueva (P3).

El juego es una fila de fichas. Solo importan sus DOS EXTREMOS: la mitad exterior de la ficha
más a la izquierda y la mitad exterior de la ficha más a la derecha. Las fichas del medio ya
están jugadas y no se leen.

Quién llama a este módulo (P4, logic.py) pasa solo las fichas de la zona de juego, leídas con
tiles.RIGHT: en cada una, la mitad A (values[0]) es la izquierda y la B (values[1]) la derecha,
y `axis` va de izquierda a derecha.
"""
import math
from dataclasses import dataclass

import numpy as np

from src import calibration, config


@dataclass
class Placement:
    side: str                  # "left" | "right" (visto desde la cámara)
    place_table: np.ndarray    # centro del hueco de la ficha nueva (mm de mesa)
    n_dir: np.ndarray          # dirección (mesa) que debe tener la mitad con N al soltar la ficha
    end: np.ndarray            # centro de la ficha del extremo (mm de mesa)
    distance_mm: float         # del hueco al eje de la base del robot


def place_gap_mm(x_robot_mm: float) -> float:
    """Separación con la ficha del extremo: mayor a la derecha de la cámara."""
    beyond = max(0.0, config.PLACE_GAP_FROM_X_MM - x_robot_mm)
    return config.PLACE_GAP_MM + config.PLACE_GAP_GROWTH_MM * beyond / 100.0


def place_next_to(end: np.ndarray, outward: np.ndarray, min_gap_mm: float) -> np.ndarray:
    """Centro de la ficha nueva junto a `end` (mm de mesa), hacia `outward`."""
    gap = max(place_gap_mm(calibration.table_to_robot(end)[0]), min_gap_mm)
    return end + outward * (config.DOMINO_SIZE_MM[1] + gap)


def lado_del_juego(
    fichas_juego: list,
    n: int,
    view: calibration.TableView,
) -> tuple[Placement | None, str | None]:
    """Dice dónde colocar la ficha nueva si `n` está en un extremo del juego.

    - fichas_juego: las fichas (tiles.Tile) de la zona de juego.
    - n: el número buscado (0 a 6).
    - view: la mesa de calibration.locate_table, para pasar las fichas a mm.

    Si `n` está en los dos extremos gana el lugar más cercano al robot. Devuelve
    (Placement, None) o (None, motivo en inglés) si `n` no está en un extremo o el lugar no se alcanza.
    """
    def center(tile):
        return calibration.zone_px_to_table(tile.center_px, view, config.GAME_ZONE_ROBOT_MM)

    left = min(fichas_juego, key=lambda t: center(t)[0])
    right = max(fichas_juego, key=lambda t: center(t)[0])
    options = []
    for side, tile, outer_value, sign in (("left", left, left.values[0], -1),
                                          ("right", right, right.values[1], +1)):
        if outer_value != n:
            continue
        axis = np.float64(tile.axis)                   # izquierda → derecha
        end = np.float64(center(tile))
        place_table = place_next_to(end, sign * axis, 0.0)
        x, y = calibration.table_to_robot(place_table)
        options.append(Placement(side, place_table, -sign * axis, end, math.hypot(x, y)))
    if not options:
        return None, f"Number {n} not found at the ends of the game"
    options = [o for o in options if calibration.reachable(o.distance_mm)]
    if not options:
        return None, f"Number {n} is at an end of the game the robot cannot reach"
    return min(options, key=lambda o: o.distance_mm), None
