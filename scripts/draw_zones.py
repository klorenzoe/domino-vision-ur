"""Dibuja las zonas de juego y pool. Uso: python -m scripts.draw_zones [imagen]  (por defecto assets/testlab1.jpg)"""

import sys
from pathlib import Path

import cv2
import numpy as np

from src import calibration, config

ZONES = {
    "GAME": (config.GAME_ZONE_ROBOT_MM, (0, 200, 0)),
    "POOL": (config.POOL_ZONE_ROBOT_MM, (0, 140, 255)),
}


def zone_outline_mm(zone_robot, n=50):
    """Contorno de la zona en mm de mesa, muestreado: con distorsión los lados salen curvos."""
    x0, y0, x1, y1 = calibration.zone_table(zone_robot)
    corners = np.float64([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return np.vstack([a + t * (b - a) for a, b in zip(corners[:-1], corners[1:])])


def draw(img, to_px, thickness, font_scale=0.9):
    """Zonas sobre img; to_px pasa mm de mesa a px de img."""
    overlay = img.copy()
    for name, (zone, color) in ZONES.items():
        pts = np.int32(to_px(zone_outline_mm(zone)))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, color, thickness)
        x, y = pts[0]
        cv2.putText(img, name, (int(x) + 8, int(y) + round(33 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.25, img, 0.75, 0)


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "assets/testlab1.jpg"
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read {path}")

    view = calibration.locate_table(img)
    out = draw(img.copy(), lambda p: calibration.table_to_px(p, view), 3)

    # las dos vistas cenitales con las que trabaja tiles.detect: juego arriba, pool abajo
    views = [calibration.warp_zone(img, view, zone) for zone in (config.GAME_ZONE_ROBOT_MM, config.POOL_ZONE_ROBOT_MM)]
    width = max(v.shape[1] for v in views)
    stacked = np.vstack([cv2.copyMakeBorder(v, 0, 4, 0, width - v.shape[1], cv2.BORDER_CONSTANT) for v in views])

    Path("output").mkdir(exist_ok=True)
    cv2.imwrite("output/zones.png", out)
    cv2.imwrite("output/zones_warped.png", stacked)
    print("Saved output/zones.png and output/zones_warped.png")


if __name__ == "__main__":
    main()
