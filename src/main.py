"""CLI: procesa una imagen con visión clásica o YOLO e incluye los centros ArUco."""
import argparse
import json
from pathlib import Path

import cv2

from src import calibration
from src.logic import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca un número de dominó en juego y pool.")
    parser.add_argument("--image", required=True, help="imagen de la captura")
    parser.add_argument("--number", type=int, required=True, choices=range(7), help="número N (0-6)")
    vision_group = parser.add_mutually_exclusive_group()
    vision_group.add_argument(
        "--vision",
        choices=("classic", "nn"),
        help="backend de visión; por defecto classic",
    )
    vision_group.add_argument(
        "--detector",
        choices=("classical", "yolo"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="checkpoint YOLO-seg de una clase 'domino' (obligatorio con --vision nn)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="confianza mínima YOLO")
    parser.add_argument("--imgsz", type=int, default=960, help="tamaño de inferencia YOLO")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"No se pudo leer la imagen: {args.image}")

    if args.vision is not None:
        vision = args.vision
    elif args.detector is not None:
        vision = "classic" if args.detector == "classical" else "nn"
    else:
        vision = "classic"

    if vision == "classic":
        if args.weights is not None:
            parser.error("--weights solo se usa con --vision nn")
        report = run(frame, args.number)
    else:
        if args.weights is None:
            parser.error("--weights es obligatorio con --vision nn")
        if not args.weights.is_file():
            parser.error(f"No existe el checkpoint: {args.weights}")
        from src.neural_tiles import YoloTileDetector

        detector = YoloTileDetector(args.weights, conf=args.conf, imgsz=args.imgsz)
        report = run(frame, args.number, tile_detector=detector)

    report["arucos"] = calibration.marker_centers_px(frame)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
