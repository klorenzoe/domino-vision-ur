"""[D] Lógica de negocio (P4).

Contrato de salida: ver PLAN.md §3.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import warnings

import numpy as np

from src import calibration, config, pips, tiles

TileDetector = Callable[
    [np.ndarray, np.ndarray, np.ndarray],
    list[tiles.Tile],
]


@dataclass(frozen=True)
class _DetectedTile:
    tile: tiles.Tile
    center_table_mm: tuple[float, float]


def _empty_game(found: bool | None) -> dict:
    return {
        "found": found,
        "side": None,
        "robot_side": None,
        "values": None,
        "location": None,
    }


def _empty_pool(found: bool | None) -> dict:
    return {
        "found": found,
        "n_position": None,
        "gripper_yaw_deg": None,
        "values": None,
        "location": None,
    }


def _inside_zone(
    point: tuple[float, float],
    zone: tuple[float, float, float, float],
) -> bool:
    x, y = point
    x0, y0, x1, y1 = zone
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


def _read_values(tile: tiles.Tile) -> tuple[int, int]:
    values = []
    for half in tile.halves:
        result = pips.read_half(half)
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise TypeError("pips.read_half debe devolver (valor, confianza)")
        value, confidence = result
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"pips.read_half devolvió un valor no entero: {value!r}")
        if not 0 <= int(value) <= 6:
            raise ValueError(f"pips.read_half devolvió un valor fuera de 0..6: {value!r}")
        try:
            confidence = float(confidence)
        except (TypeError, ValueError) as exc:
            raise TypeError("La confianza de pips.read_half debe ser numérica") from exc
        if not math.isfinite(confidence):
            raise ValueError("La confianza de pips.read_half debe ser finita")
        values.append(int(value))
    return values[0], values[1]


def _exterior_value(
    tile: tiles.Tile,
    values: tuple[int, int],
    side: str,
) -> int:
    # P2 define A→B en el sentido del eje largo con ángulo [0, 180).
    a_to_b_x = math.cos(math.radians(tile.angle_deg))
    a_is_left = a_to_b_x >= 0
    half_index = (0 if a_is_left else 1) if side == "left" else (1 if a_is_left else 0)
    return values[half_index]


def _space_at_end(
    detected: _DetectedTile,
    side: str,
) -> float:
    x, _ = detected.center_table_mm
    short_px, long_px = detected.tile.size_px
    angle = math.radians(detected.tile.angle_deg)
    half_extent_x_mm = (
        long_px * abs(math.cos(angle)) + short_px * abs(math.sin(angle))
    ) / (2 * config.WARP_PX_PER_MM)
    x_min, _, x_max, _ = config.GAME_ZONE_MM
    if side == "left":
        return max(0.0, x - half_extent_x_mm - min(x_min, x_max))
    return max(0.0, max(x_min, x_max) - x - half_extent_x_mm)


def _choose_side(left: _DetectedTile, right: _DetectedTile) -> str:
    selection = config.GAME_SIDE_SELECTION
    if selection in ("left", "right"):
        return selection
    if selection == "most_space":
        # En un empate se conserva una elección determinista: izquierda desde cámara.
        return (
            "left"
            if _space_at_end(left, "left") >= _space_at_end(right, "right")
            else "right"
        )
    raise ValueError(
        "config.GAME_SIDE_SELECTION debe ser 'left', 'right' o 'most_space', "
        f"no {selection!r}"
    )


def _location(
    detected: _DetectedTile,
    homography: np.ndarray,
) -> dict:
    center_px = calibration.table_mm_to_px(detected.center_table_mm, homography)
    center_robot_mm = calibration.table_to_robot(detected.center_table_mm)
    angle_deg = calibration.table_angle_to_robot_deg(detected.tile.angle_deg) % 360.0
    return {
        "center_px": [float(center_px[0]), float(center_px[1])],
        "center_table_mm": [
            float(detected.center_table_mm[0]),
            float(detected.center_table_mm[1]),
        ],
        "center_robot_mm": [float(value) for value in center_robot_mm],
        "angle_deg": float(angle_deg),
    }


def _calibration_failure(n: int, error: calibration.CalibrationError) -> dict:
    return {
        "number": n,
        "game": _empty_game(None),
        "pool": _empty_pool(None),
        "message": {"text": str(error), "origin": "calibration"},
    }


def _warn_discarded_in_game_zone(rejected: list[dict], game_tiles: list) -> None:
    """Avisa de objetos que se descartaron en la zona de juego cuando ahí no quedó ninguna ficha (máx. 3 avisos).

    Solo en ese caso: si ya hay fichas del juego, un objeto suelto (cinta, base de un ArUco) no cambia el
    resultado y avisar de cada uno llenaría el monitor de ruido.
    """
    if game_tiles:
        return
    avisados = 0
    for item in rejected:
        x = item["center_px"][0] / config.WARP_PX_PER_MM
        y = item["center_px"][1] / config.WARP_PX_PER_MM
        if not _inside_zone((x, y), config.GAME_ZONE_MM):
            continue
        warnings.warn(f"Object discarded in the game zone at ({x:.0f}, {y:.0f}) mm: {item['reason']}")
        avisados += 1
        if avisados == 3:
            break


COSENO_MIN_JUEGO = 0.5  # como game_side: una ficha del juego a menos de 30° de la vertical no define izquierda/derecha


def _warn_if_nearly_vertical(left: "_DetectedTile", right: "_DetectedTile") -> None:
    for detected in (left, right) if left is not right else (left,):
        if abs(math.cos(math.radians(detected.tile.angle_deg))) < COSENO_MIN_JUEGO:
            x, y = detected.center_table_mm
            warnings.warn(
                f"Game-zone tile at ({x:.0f}, {y:.0f}) mm is nearly vertical "
                f"({detected.tile.angle_deg:.0f} deg): its exterior half is uncertain"
            )


def run(
    frame: np.ndarray,
    n: int,
    *,
    tile_detector: TileDetector | None = None,
) -> dict:
    """Procesa una captura para el número `n` y devuelve el reporte (dict del §3).

    1. Rectifica y detecta fichas.
    2. Asigna juego/pool por regiones en coordenadas de mesa.
    3. Revisa los extremos de la fila; si `n` no está, game.found es False y message lo avisa.
    4. Busca en el pool la ficha con `n` más cercana al robot, esté o no en el juego.

    Si no se entrega ``tile_detector``, conserva el segmentador clásico P2.
    Un detector alternativo recibe (frame original, frame rectificado, H).
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= int(n) <= 6:
        raise ValueError("n debe ser un entero entre 0 y 6")
    n = int(n)
    if config.GAME_SIDE_SELECTION not in ("left", "right", "most_space"):
        raise ValueError(
            "config.GAME_SIDE_SELECTION debe ser 'left', 'right' o 'most_space', "
            f"no {config.GAME_SIDE_SELECTION!r}"
        )

    try:
        rectified, homography = calibration.rectify(frame)
        rejected: list[dict] = []
        if tile_detector is None:
            detected_tiles = tiles.detect_tiles(rectified, rejected=rejected)
        else:
            detected_tiles = tile_detector(frame, rectified, homography)
            rejected = list(getattr(tile_detector, "rejected", None) or [])
        game_tiles = []
        pool_tiles = []
        for tile in detected_tiles:
            center_table_mm = (
                float(tile.center_px[0] / config.WARP_PX_PER_MM),
                float(tile.center_px[1] / config.WARP_PX_PER_MM),
            )
            detected = _DetectedTile(tile, center_table_mm)
            if _inside_zone(center_table_mm, config.GAME_ZONE_MM):
                game_tiles.append(detected)
            elif _inside_zone(center_table_mm, config.POOL_ZONE_MM):
                pool_tiles.append(detected)

        game_tiles.sort(key=lambda item: item.center_table_mm[0])
        _warn_discarded_in_game_zone(rejected, game_tiles)

        game_report = _empty_game(False)
        message = {"text": f"Number {n} not found in the game", "origin": "game"}
        if game_tiles:
            left, right = game_tiles[0], game_tiles[-1]
            _warn_if_nearly_vertical(left, right)
            left_values = _read_values(left.tile)
            right_values = left_values if right is left else _read_values(right.tile)
            left_matches = _exterior_value(left.tile, left_values, "left") == n
            right_matches = _exterior_value(right.tile, right_values, "right") == n

            if left_matches or right_matches:
                if left_matches and right_matches:
                    side = _choose_side(left, right)
                else:
                    side = "left" if left_matches else "right"
                selected_game_tile = left if side == "left" else right
                selected_game_values = left_values if side == "left" else right_values
                game_report = {
                    "found": True,
                    "side": side,
                    "robot_side": "right" if side == "left" else "left",
                    "values": list(selected_game_values),
                    "location": _location(selected_game_tile, homography),
                }
                message = None

        # El pool se busca aunque n no esté en el juego
        matching_pool = []
        for detected in pool_tiles:
            values = _read_values(detected.tile)
            if n in values:
                robot_xyz = calibration.table_to_robot(detected.center_table_mm)
                distance = math.hypot(robot_xyz[0], robot_xyz[1])
                matching_pool.append((distance, detected, values))

        if not matching_pool:
            if message is None:
                message = {"text": f"No tile with number {n} found in the pool", "origin": "pool"}
            return {"number": n, "game": game_report, "pool": _empty_pool(False), "message": message}

        _, selected_pool_tile, pool_values = min(matching_pool, key=lambda item: item[0])
        n_position = pips.n_position(
            pool_values[0],
            pool_values[1],
            n,
            selected_pool_tile.tile.angle_deg,
        )
        if n_position is None:
            raise RuntimeError("La ficha seleccionada no contiene el número buscado")

        gripper_yaw = pips.gripper_yaw_deg(selected_pool_tile.tile.angle_deg)
        return {
            "number": n,
            "game": game_report,
            "pool": {
                "found": True,
                "n_position": n_position,
                "gripper_yaw_deg": float(gripper_yaw),
                "values": list(pool_values),
                "location": _location(selected_pool_tile, homography),
            },
            "message": message,
        }
    except calibration.CalibrationError as exc:
        return _calibration_failure(n, exc)
