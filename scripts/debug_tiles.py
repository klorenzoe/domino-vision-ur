#!/usr/bin/env python3
"""Script de depuración para visualizar la segmentación de fichas (P2).

Uso:
    python scripts/debug_tiles.py [--image assets/scene.png]

Entrada: la foto de la cámara (1920x1080). El script la rectifica con
``calibration.rectify`` (P1: corrige la lente, detecta los 3 ArUco, aplica la
homografía al plano de la cara superior de las fichas y remapea a una vista
cenital de 1448x990 px, 2.13 px/mm) y ejecuta ``tiles.detect_tiles`` sobre ella.

Genera:
    output/debug_contours.png   – contornos y centros sobre imagen rectificada
    output/debug_crops/         – recortes individuales de cada ficha
    output/debug_mask.png       – máscara binaria tras morfología
    output/debug_binary.png     – máscara binaria antes de morfología
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

# Añadir raíz del proyecto al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import calibration
from src.calibration import rectify
from src.tiles import detect_tiles, _preprocess, _clean_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug de segmentación de fichas")
    parser.add_argument(
        "--image",
        default="assets/scene.png",
        help="Ruta a la imagen de escena (default: assets/scene.png)",
    )
    args = parser.parse_args()

    # --- Cargar y rectificar ---
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: No se pudo cargar '{args.image}'")
        sys.exit(1)

    print(f"[1/6] Imagen cargada: {frame.shape[1]}x{frame.shape[0]}")

    warped, H = rectify(frame)
    print(f"[2/6] Imagen rectificada: {warped.shape[1]}x{warped.shape[0]}")

    # --- Guardar máscaras de depuración ---
    os.makedirs("output/debug_crops", exist_ok=True)

    binary = _preprocess(warped)
    cv2.imwrite("output/debug_binary.png", binary)
    print("[3/6] Binaria (pre-morfología) → output/debug_binary.png")

    mask = _clean_mask(binary)
    cv2.imwrite("output/debug_mask.png", mask)
    print("[4/6] Máscara (post-morfología) → output/debug_mask.png")

    # --- Detectar fichas ---
    tiles = detect_tiles(warped)
    print(f"[5/6] Fichas detectadas: {len(tiles)}")

    # --- Dibujar zonas ---
    vis = warped.copy()
    try:
        zones = calibration.zones_px()
        for name, zcolor in [("safe", (255, 255, 0)), ("game", (0, 200, 0)), ("pool", (0, 140, 255))]:
            x0, y0, x1, y1 = zones[name]
            cv2.rectangle(vis, (x0, y0), (x1, y1), zcolor, 2)
            cv2.putText(vis, name, (x0 + 5, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, zcolor, 2)
    except Exception:
        pass

    # --- Dibujar contornos y centros ---
    colors = [
        (0, 255, 0),    # verde
        (255, 100, 0),  # azul claro
        (0, 200, 255),  # naranja
        (255, 0, 255),  # magenta
    ]

    for i, tile in enumerate(tiles):
        color = colors[i % len(colors)]

        # Contorno
        cv2.drawContours(vis, [tile.contour], -1, color, 2)

        # Centro
        cx, cy = int(tile.center_px[0]), int(tile.center_px[1])
        cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)

        # Etiqueta
        rel = "✓" if tile.reliable else "?"
        label = f"#{i}{rel} {tile.size_px[0]:.0f}x{tile.size_px[1]:.0f}"
        cv2.putText(
            vis, label, (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1,
        )

        # Guardar recorte y mitades
        cv2.imwrite(f"output/debug_crops/tile_{i:02d}.png", tile.crop)
        cv2.imwrite(f"output/debug_crops/tile_{i:02d}_halfA.png", tile.halves[0])
        cv2.imwrite(f"output/debug_crops/tile_{i:02d}_halfB.png", tile.halves[1])

    cv2.imwrite("output/debug_contours.png", vis)
    print("[6/6] Visualización → output/debug_contours.png")

    # --- Resumen ---
    print(f"\n{'=' * 55}")
    print(f"  RESUMEN: {len(tiles)} fichas detectadas")
    print(f"{'=' * 55}")
    for i, t in enumerate(tiles):
        rel = "OK" if t.reliable else "??"
        print(
            f"  #{i:2d} [{rel}]  centro=({t.center_px[0]:6.1f},{t.center_px[1]:6.1f})  "
            f"ang={t.angle_deg:5.1f}°  "
            f"tam={t.size_px[0]:.0f}x{t.size_px[1]:.0f}  "
            f"crop={t.crop.shape[1]}x{t.crop.shape[0]}"
        )
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
