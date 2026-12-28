"""Detector alternativo YOLO-seg: aporta las cajas de las fichas; los puntos los lee tiles.py.

Este módulo no se importa en la ruta clásica. Instalar ``poc_nn/requirements.txt``
para habilitar el backend neuronal. Se pasa a ``logic.run(..., tile_detector=...)``.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src import calibration, config, tiles

MASK_THRESHOLD = 0.5
MIN_MASK_AREA_PX = 600     # en el frame original; descarta restos de máscara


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


class YoloTileDetector:
    """Segmenta las fichas con YOLO y las pasa a las vistas cenitales de cada zona.

    Se llama como ``detector(frame, view, zone_robot, view_img, hint)``, una vez por zona del
    mismo frame; YOLO solo corre la primera vez.
    """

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
        self._cached_frame: np.ndarray | None = None
        self._cached_masks: list[np.ndarray] = []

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

    def masks(self, frame: np.ndarray) -> list[np.ndarray]:
        """Máscaras binarias (uint8, 0/255, tamaño del frame) de las fichas del frame."""
        if frame is self._cached_frame:
            return self._cached_masks
        self._cached_frame, self._cached_masks = frame, self._predict(frame)
        return self._cached_masks

    def _predict(self, frame: np.ndarray) -> list[np.ndarray]:
        results = self._model.predict(
            source=frame,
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

        found = []
        for mask, confidence in zip(mask_data, confidences):
            if confidence < self.conf:
                continue
            binary = (mask > MASK_THRESHOLD).astype(np.uint8) * 255
            if binary.shape != frame.shape[:2]:
                binary = cv2.resize(binary, (frame.shape[1], frame.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
            if cv2.countNonZero(binary) >= MIN_MASK_AREA_PX:
                found.append(binary)
        return found

    def __call__(
        self,
        frame: np.ndarray,
        view: calibration.TableView,
        zone_robot: tuple,
        view_img: np.ndarray,
        hint: tuple[float, float],
    ) -> list[tiles.Tile]:
        found = []
        for mask in self.masks(frame):
            # la máscara se proyecta con el mismo mapa que la foto; el borde se recorta a la zona
            zone_mask = calibration.warp_zone(mask, view, zone_robot) > 127
            contours, _ = cv2.findContours(zone_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            short, long = sorted(v / config.WARP_PX_PER_MM for v in rect[1])
            if tiles._tile_sized(short, long):
                found.append(tiles.tile_from_box(view_img, cv2.boxPoints(rect), hint))
        return found
