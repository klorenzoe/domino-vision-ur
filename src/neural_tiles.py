"""Adaptador opcional YOLO-seg al formato ``Tile`` de P2.

Este módulo no se importa en la ruta clásica. Instalar ``poc_nn/requirements.txt``
para habilitar el backend neuronal.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src import calibration, tiles


class _SegmentationModel(Protocol):
    names: dict[int, str] | list[str]

    def predict(
        self,
        source: np.ndarray,
        *,
        conf: float,
        imgsz: int,
        verbose: bool,
        retina_masks: bool,
    ) -> Sequence[object]: ...


def _to_numpy(value: object) -> np.ndarray:
    """Convierte un tensor de Ultralytics (CPU/GPU) o un array a NumPy."""
    if isinstance(value, np.ndarray):
        return value

    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    to_array = getattr(value, "numpy", None)
    if callable(to_array):
        value = to_array()
    return np.asarray(value)


def _isolate_instance(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reemplaza píxeles ajenos a la máscara para que no contaminen el recorte."""
    inside = mask > 0
    if inside.shape != frame.shape[:2]:
        raise ValueError("La máscara de instancia y el frame deben tener el mismo tamaño")
    if not np.any(inside):
        raise ValueError("La máscara de instancia está vacía")

    fill_color = np.percentile(frame[inside], 90, axis=0).astype(np.uint8)
    isolated = np.empty_like(frame)
    isolated[:] = fill_color
    isolated[inside] = frame[inside]
    return isolated


class YoloTileDetector:
    """Detecta instancias domino y las convierte a ``tiles.Tile`` rectificadas."""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        imgsz: int = 960,
        *,
        model: _SegmentationModel | None = None,
    ) -> None:
        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf debe estar entre 0 y 1")
        if imgsz < 1:
            raise ValueError("imgsz debe ser mayor que cero")

        if model is None:
            checkpoint = Path(weights)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"No existe el checkpoint YOLO: {checkpoint}")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "El backend YOLO requiere ultralytics. Instálalo con "
                    "`python -m pip install -r poc_nn/requirements.txt`."
                ) from exc
            model = YOLO(str(checkpoint))

        self._model = model
        self.conf = conf
        self.imgsz = imgsz
        self._validate_class_names(model.names)

    @staticmethod
    def _validate_class_names(names: dict[int, str] | list[str]) -> None:
        if isinstance(names, dict):
            if set(names) != {0}:
                raise ValueError(
                    "El checkpoint debe asignar 'domino' a la clase 0"
                )
            ordered_names = [names[key] for key in sorted(names)]
        else:
            ordered_names = names
        if ordered_names != ["domino"]:
            raise ValueError(
                "El checkpoint debe ser un modelo de segmentación de una sola "
                f"clase llamada 'domino'; clases recibidas: {ordered_names!r}"
            )

    def __call__(
        self,
        source_frame: np.ndarray,
        rectified_frame: np.ndarray,
        homography: np.ndarray,
    ) -> list[tiles.Tile]:
        results = self._model.predict(
            source=source_frame,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
            retina_masks=True,
        )
        if len(results) != 1:
            raise RuntimeError(
                f"Se esperaba un resultado YOLO para un frame; se recibieron {len(results)}"
            )

        result = results[0]
        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        if boxes is None and masks is None:
            return []
        if boxes is None:
            raise RuntimeError("YOLO devolvió máscaras sin sus cajas")

        classes = _to_numpy(getattr(boxes, "cls")).reshape(-1)
        confidences = _to_numpy(getattr(boxes, "conf")).reshape(-1)
        if masks is None:
            if len(classes) == 0 and len(confidences) == 0:
                return []
            raise RuntimeError("YOLO devolvió cajas sin máscaras")
        mask_data = _to_numpy(getattr(masks, "data"))
        if mask_data.ndim == 2 and len(classes) == 1:
            mask_data = mask_data[np.newaxis, ...]
        if mask_data.ndim != 3:
            raise RuntimeError(
                f"Las máscaras YOLO deben tener forma (N, alto, ancho), no {mask_data.shape}"
            )
        if len(classes) != len(confidences) or len(classes) != len(mask_data):
            raise RuntimeError(
                "YOLO devolvió cantidades distintas de clases, confianzas y máscaras"
            )
        if not np.isfinite(confidences).all():
            raise RuntimeError("YOLO devolvió una confianza no finita")
        if np.any(classes != 0):
            raise RuntimeError("El checkpoint de una sola clase produjo una clase inesperada")

        if not len(mask_data):
            return []

        map_x, map_y = calibration.rectify_maps(homography)
        if map_x.shape != rectified_frame.shape[:2] or map_y.shape != rectified_frame.shape[:2]:
            raise ValueError(
                "Los mapas de rectificación no coinciden con el tamaño del frame rectificado"
            )

        detected: list[tiles.Tile] = []
        for mask, confidence in zip(mask_data, confidences):
            if confidence < self.conf:
                continue

            binary_mask = (mask > 0.5).astype(np.uint8) * 255
            if binary_mask.shape != source_frame.shape[:2]:
                binary_mask = cv2.resize(
                    binary_mask,
                    (source_frame.shape[1], source_frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            rectified_mask = cv2.remap(
                binary_mask,
                map_x,
                map_y,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
            )
            contours, _ = cv2.findContours(
                rectified_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) < 600:
                continue
            rect = cv2.minAreaRect(contour)
            side_a, side_b = rect[1]
            short_side, long_side = sorted((side_a, side_b))
            if short_side <= 0 or not 1.4 <= long_side / short_side <= 3.2:
                continue

            isolated_frame = _isolate_instance(rectified_frame, rectified_mask)
            detected.append(
                tiles.tile_from_contour(
                    isolated_frame,
                    contour,
                    reliable=True,
                )
            )
        return detected
