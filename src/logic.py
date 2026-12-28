"""[D] Lógica de negocio (P4): qué ficha del pool agarrar para el número N y dónde dejarla.

Contrato de salida: contract/topics.md (el mismo que usa el robot). Unidades: m y rad en el marco
robot (world = base_link).
"""
from __future__ import annotations

from collections.abc import Callable
import math

import cv2
import numpy as np

from src import calibration, config, game_side, gripper, tiles

# detector(frame, view, zone_robot, view_img, hint) -> fichas de esa zona. None = visión clásica
TileDetector = Callable[
    [np.ndarray, calibration.TableView, tuple, np.ndarray, tuple],
    list[tiles.Tile],
]


def _answer(n: int, message: str | None, **fields) -> dict:
    base = {"number": n, "found": False, "tile": None, "side": None, "pick": None,
            "place": None, "aruco_error_mm": None, "message": message}
    base.update(fields)
    return base


def _robot_pose(center_table, direction_table) -> dict:
    """Punto y dirección de mesa → {"x", "y" (m), "yaw" (rad)} en el marco robot."""
    x, y = calibration.table_to_robot(center_table)
    yaw = calibration.table_angle_to_robot(math.atan2(direction_table[1], direction_table[0]))
    return {"x": round(x / 1000, 4), "y": round(y / 1000, 4), "yaw": round(yaw, 4)}


def run(
    frame: np.ndarray,
    n: int,
    *,
    tile_detector: TileDetector | None = None,
    debug: dict | None = None,
) -> dict:
    """Procesa una captura para el número `n` (0-6) y devuelve la respuesta del contrato.

    1. Calibra con los ArUco y arma la vista cenital del juego y la del pool.
    2. Juego: ¿n está en la mitad exterior de la ficha de un extremo? (game_side) Si en ambos, gana
       el lugar más cercano al robot. Juego vacío: GAME_START_ROBOT_MM (side "center").
    3. Pool: la ficha con n más cercana al robot, dentro de REACH_*_MM y con espacio para la pinza.
    yaw = dirección de la mitad con n (ahora y donde debe quedar).

    `tile_detector`: alternativa a la visión clásica para encontrar las fichas (p. ej. YOLO).
    `debug` (dict) recibe las vistas y las fichas para dibujar con `draw`.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= int(n) <= 6:
        return _answer(n, f"Invalid number {n} (must be 0-6)")
    n = int(n)
    try:
        view = calibration.locate_table(frame)
    except calibration.CalibrationError as e:
        return _answer(n, str(e))
    error = round(view.error_mm, 1)

    game_img = calibration.warp_zone(frame, view, config.GAME_ZONE_ROBOT_MM)
    pool_img = calibration.warp_zone(frame, view, config.POOL_ZONE_ROBOT_MM)

    def detect(zone, img, hint):
        if tile_detector is None:
            return tiles.detect(img, hint)
        return tile_detector(frame, view, zone, img, hint)

    game = [t for t in detect(config.GAME_ZONE_ROBOT_MM, game_img, tiles.RIGHT) if t.ok]
    pool = [t for t in detect(config.POOL_ZONE_ROBOT_MM, pool_img, tiles.DOWN) if t.ok]
    if debug is not None:
        debug.update(game_img=game_img, pool_img=pool_img, game=game, pool=pool)

    # --- 1. Extremos del juego (o juego vacío) ---
    start = not game
    if start:
        if tiles.bright_blobs(game_img):
            return _answer(n, "Game row not recognized (tiles touching or out of the zone?)",
                           aruco_error_mm=error)
        side = "center"
        place_table = np.float64(calibration.robot_to_table(config.GAME_START_ROBOT_MM))
    else:
        placement, message = game_side.lado_del_juego(game, n, view)
        if placement is None:
            return _answer(n, message, aruco_error_mm=error)
        side, place_table = placement.side, placement.place_table
        n_dir_place, end = placement.n_dir, placement.end
    if debug is not None:
        debug["place_table"] = place_table

    # --- 2. Pool ---
    candidates = []
    for tile in pool:
        if n in tile.values:
            center = calibration.zone_px_to_table(tile.center_px, view, config.POOL_ZONE_ROBOT_MM)
            x, y = calibration.table_to_robot(center)
            candidates.append((math.hypot(x, y), center, tile))
    if candidates and not any(calibration.reachable(c[0]) for c in candidates):
        return _answer(n, f"The tiles with number {n} in the pool are out of the robot's reach",
                       side=side, aruco_error_mm=error)
    candidates = [c for c in candidates if calibration.reachable(c[0])]
    if not candidates:
        place = None if start else _robot_pose(place_table, n_dir_place)
        return _answer(n, f"No tile with number {n} in the pool", side=side, place=place,
                       aruco_error_mm=error)
    # la más cercana con espacio para la pinza (across primero, si no along)
    room = gripper.Clearance(frame, view)
    chosen = None
    x0, y0, _, _ = calibration.zone_table(config.POOL_ZONE_ROBOT_MM)
    k = config.WARP_PX_PER_MM
    for _, center, tile in sorted(candidates, key=lambda c: c[0]):
        # en el plano de la mesa, como la vista de espacio (sin corrección de altura)
        box_table = np.float64(tile.box) / k + [x0, y0]
        flat_center = np.float64(tile.center_px) / k + [x0, y0]
        grasps = room.grasps(flat_center, np.float64(tile.axis), box_table)
        if grasps:
            chosen = (center, tile, grasps[0])
            break
    if chosen is None:
        return _answer(n, f"No tile with number {n} in the pool has room for the gripper",
                       side=side, aruco_error_mm=error)
    center, tile, grasp = chosen
    axis = np.float64(tile.axis)                           # arriba → abajo
    n_dir_pick = -axis if tile.values[0] == n else axis    # mitad A (arriba) con n → apunta arriba
    pick = {**_robot_pose(center, n_dir_pick), "grasp": grasp.kind, "open_mm": grasp.open_mm}
    if start:  # cualquier sentido sirve: el que menos gira la muñeca
        poses = [_robot_pose(place_table, d) for d in ((1.0, 0.0), (-1.0, 0.0))]
        place = min(poses, key=lambda p: abs(math.remainder(p["yaw"] - pick["yaw"], math.tau)))
    else:
        if grasp.kind == "along":  # un dedo entra entre la ficha nueva y el extremo
            place_table = game_side.place_next_to(end, -n_dir_place, config.FINGER_PAD_MM[0] + 3.0)
        place = _robot_pose(place_table, n_dir_place)
    short_mm, long_mm = config.DOMINO_SIZE_MM
    held = short_mm if grasp.kind == "across" else long_mm
    # across: los dedos abren lejos de la fila; along: abrir poco
    place["release_mm"] = float(round(min(grasp.open_mm, held + (16.0 if grasp.kind == "across" else 4.0)), 1))
    if debug is not None:
        debug["chosen"] = tile

    return _answer(n, None, found=True, tile=list(tile.values), side=side, pick=pick,
                   place=place, aruco_error_mm=error)


def draw(debug: dict) -> np.ndarray:
    """Vista del juego sobre la del pool con las fichas leídas (elegida y lugar en verde)."""
    def annotate(img, found):
        img = img.copy()
        for t in found:
            color = (0, 255, 0) if t is debug.get("chosen") else (0, 140, 255)
            cv2.polylines(img, [np.int32(t.box)], True, color, 2)
            x, y = np.int32(t.box.min(axis=0))
            cv2.putText(img, f"{t.values[0]}|{t.values[1]}", (x, max(y - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return img

    game = annotate(debug["game_img"], debug["game"])
    if "place_table" in debug:
        x0, y0, _, _ = calibration.zone_table(config.GAME_ZONE_ROBOT_MM)
        k = config.WARP_PX_PER_MM
        px = (int((debug["place_table"][0] - x0) * k), int((debug["place_table"][1] - y0) * k))
        cv2.drawMarker(game, px, (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
    pool = annotate(debug["pool_img"], debug["pool"])
    width = max(game.shape[1], pool.shape[1])
    padded = [cv2.copyMakeBorder(im, 0, 4, 0, width - im.shape[1], cv2.BORDER_CONSTANT)
              for im in (game, pool)]
    return np.vstack(padded)
