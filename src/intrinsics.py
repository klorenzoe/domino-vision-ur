"""Intrínsecos de la cámara (K, D) en el formato ost.yaml de ROS camera_calibration."""

import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # las rutas relativas son desde aquí


def load(path: str | Path) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    """(width, height), K (3, 3) y D (5,): (k1, k2, p1, p2, k3)."""
    text = (ROOT / path).read_text(encoding="utf-8")

    def matrix(name: str) -> np.ndarray:
        m = re.search(rf"^{name}:.*?data:\s*\[(.*?)\]", text, re.S | re.M)
        return np.float64([v for v in re.split(r"[,\s]+", m.group(1)) if v])

    size = tuple(
        int(re.search(rf"^{k}:\s*(\d+)", text, re.M).group(1))
        for k in ("image_width", "image_height")
    )
    return size, matrix("camera_matrix").reshape(3, 3), matrix("distortion_coefficients")


def _block(name: str, m: np.ndarray) -> str:
    rows, cols = m.shape
    values = ", ".join(f"{v:.6f}" for v in m.ravel())
    return f"{name}:\n  rows: {rows}\n  cols: {cols}\n  data: [{values}]\n"


def save(
    path: str | Path, size: tuple[int, int], K: np.ndarray, D: np.ndarray, camera_name: str
) -> Path:
    """Como ost.yaml: K, D, R (identidad, solo importa en estéreo) y P (K sin distorsión, alpha=1)."""
    P, _ = cv2.getOptimalNewCameraMatrix(K, D, size, 1)
    text = (
        f"image_width: {size[0]}\nimage_height: {size[1]}\ncamera_name: {camera_name}\n"
        + _block("camera_matrix", np.float64(K))
        + "distortion_model: plumb_bob\n"
        + _block("distortion_coefficients", np.float64(D).reshape(1, -1))
        + _block("rectification_matrix", np.eye(3))
        + _block("projection_matrix", np.c_[P, np.zeros(3)])
    )
    out = ROOT / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
