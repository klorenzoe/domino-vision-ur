"""Entrena un modelo YOLO de segmentación de instancias para fichas."""
from __future__ import annotations

import argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="YAML del dataset YOLO-seg")
    parser.add_argument(
        "--model",
        default=str(SCRIPT_DIR / "weights" / "yolo11n-seg.pt"),
        help="pesos iniciales o checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=100, help="número máximo de épocas")
    parser.add_argument("--imgsz", type=int, default=960, help="lado de entrada en píxeles")
    parser.add_argument("--batch", type=int, default=-1, help="-1 selecciona el batch automáticamente")
    parser.add_argument("--device", help="por ejemplo: cpu, 0; por defecto, selección automática")
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "runs" / "segment",
        help="carpeta base para resultados de entrenamiento",
    )
    parser.add_argument("--name", default="domino-seg")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"No existe el YAML del dataset: {args.data}")
    if args.epochs < 1:
        parser.error("--epochs debe ser mayor que cero")
    if args.imgsz < 1:
        parser.error("--imgsz debe ser mayor que cero")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        task="segment",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(args.project),
        name=args.name,
    )


if __name__ == "__main__":
    main()
