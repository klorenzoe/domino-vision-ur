"""Genera una vista previa de segmentación YOLO para una imagen."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="checkpoint YOLO-seg")
    parser.add_argument("--source", type=Path, required=True, help="imagen de entrada")
    parser.add_argument("--output", type=Path, required=True, help="ruta de la imagen anotada")
    parser.add_argument("--conf", type=float, default=0.25, help="umbral de confianza")
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"No existe el checkpoint: {args.weights}")
    if not args.source.is_file():
        parser.error(f"No existe la imagen: {args.source}")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf debe estar entre 0 y 1")
    if args.imgsz < 1:
        parser.error("--imgsz debe ser mayor que cero")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    result = model.predict(
        source=str(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        verbose=False,
    )[0]
    preview = result.plot()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), preview):
        raise OSError(f"No se pudo guardar la vista previa: {args.output}")

    count = 0 if result.boxes is None else len(result.boxes)
    print(f"Instancias detectadas: {count}")
    print(f"Vista previa guardada en: {args.output}")


if __name__ == "__main__":
    main()
