"""Script de depuración para visualizar la segmentación de fichas (P2).

Uso:
    python -m scripts.debug_tiles [--image assets/testlab1.jpg]

Entrada: la foto de la cámara (1920x1080). El script calibra con los ArUco (P1), arma la vista
cenital de la zona de juego y la del pool (``calibration.warp_zone``, 3 px/mm) y ejecuta
``tiles.detect`` sobre cada una.

Genera, para cada zona (``game`` y ``pool``):
    output/debug_<zona>_contours.png   – cajas y valores leídos sobre la vista cenital
    output/debug_<zona>_binary.png     – máscara binaria antes de morfología
    output/debug_<zona>_mask.png       – máscara binaria tras morfología
    output/debug_crops/<zona>_NN_halfA.png y _halfB.png – las dos mitades de cada ficha
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src import calibration, config, tiles

ZONAS = {  # nombre -> (zona en el marco robot, pista de orientación A → B)
    "game": (config.GAME_ZONE_ROBOT_MM, tiles.RIGHT),
    "pool": (config.POOL_ZONE_ROBOT_MM, tiles.DOWN),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug de segmentación de fichas")
    parser.add_argument("--image", default="assets/testlab1.jpg",
                        help="Ruta a la imagen de escena (default: assets/testlab1.jpg)")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"ERROR: No se pudo cargar '{args.image}'")
        sys.exit(1)
    print(f"Imagen cargada: {frame.shape[1]}x{frame.shape[0]}")

    tabla = calibration.locate_table(frame)
    print(f"ArUco usados: {tabla.markers} (error {tabla.error_mm:.1f} mm)")

    Path("output/debug_crops").mkdir(parents=True, exist_ok=True)
    for nombre, (zona, pista) in ZONAS.items():
        vista = calibration.warp_zone(frame, tabla, zona)
        raw, mask = tiles.masks(vista)
        cv2.imwrite(f"output/debug_{nombre}_binary.png", raw)
        cv2.imwrite(f"output/debug_{nombre}_mask.png", mask)

        fichas = tiles.detect(vista, pista)
        vis = vista.copy()
        print(f"\n{nombre}: {len(fichas)} fichas")
        for i, ficha in enumerate(fichas):
            color = (0, 255, 0) if ficha.ok else (0, 0, 255)
            cv2.polylines(vis, [np.int32(ficha.box)], True, color, 2)
            x, y = np.int32(ficha.box.min(axis=0))
            cv2.putText(vis, f"{ficha.values[0]}|{ficha.values[1]}", (x, max(y - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for mitad, imagen in zip("AB", tiles.tile_halves(vista, ficha.box, pista)):
                cv2.imwrite(f"output/debug_crops/{nombre}_{i:02d}_half{mitad}.png", imagen)
            print(f"  #{i:2d} {'OK' if ficha.ok else '??'}  centro=({ficha.center_px[0]:6.1f},"
                  f"{ficha.center_px[1]:6.1f}) px  valores={ficha.values}")
        cv2.imwrite(f"output/debug_{nombre}_contours.png", vis)
        print(f"  → output/debug_{nombre}_contours.png")


if __name__ == "__main__":
    main()
