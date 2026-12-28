"""Nodo del dominó: conecta run(frame, N) con ROS 2 por WebSocket (roslibpy + rosbridge).

    controller_node ── /domino/request (Int8)  ──► este script
                                                   foto → run(frame, N)
    controller_node ◄── /domino/report (String) ── JSON del contrato (contract/topics.md)

Toda petición recibe un reporte; si algo falla, `message` dice el motivo (en inglés).

Uso:
    python -m scripts.domino_node                         # rosbridge en esta máquina
    python -m scripts.domino_node --host 192.168.1.50     # laptop de robótica
    python -m scripts.domino_node --cam 1                 # otra cámara
    python -m scripts.domino_node --image assets/testlab1.jpg   # sin cámara: responde desde una foto
    python -m scripts.domino_node --classic               # detector clásico (predeterminado)
    python -m scripts.domino_node --yolo                  # YOLO con el checkpoint predeterminado
    python -m scripts.domino_node --save-trial            # guarda foto + reporte en output/trials/
    python -m scripts.domino_node --test                  # sin cámara ni mesa: responde un JSON de ejemplo
    python -m scripts.domino_node --test pool             # sin cámara ni mesa: "no hay ficha en el pool"

Modo de prueba (--test): no abre la cámara ni llama a run(). Responde con un reporte de
ejemplo con el mismo formato que run(), para probar el controlador sin la mesa.
Casos: ok (ficha encontrada), game (N no está en un extremo del juego), pool (no hay ficha en el
pool) y calibration (faltan ArUco).
"""
import argparse
import copy
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import src  # noqa: F401  # antes que cv2 (ver src/__init__.py)
import cv2
import roslibpy

from contract import topics
from src import config
from src.camera import open_camera
from src.logic import TileDetector, run

TRIALS_DIR = Path("output/trials")  # carpeta de --save-trial (ignorada por git)
DEFAULT_YOLO_WEIGHTS = (
    Path("poc_nn") / "yolo" / "runs" / "segment" / "domino-seg-3" / "weights" / "best.pt"
)
CASOS_DE_PRUEBA = ("ok", "game", "pool", "calibration")  # opciones de --test

# Respuesta real de run() con assets/20261211-171954-n5.jpg y N = 5. La usa --test.
# Unidades: m y rad en el marco robot (world = base_link). Campos: contract/topics.md.
EJEMPLO_REPORTE = {
    "number": 5,
    "found": True,
    "tile": [5, 5],           # ficha del pool que hay que recoger
    "side": "center",         # dónde se coloca, visto desde la cámara; "center" = juego vacío
    "pick": {"x": -0.1831, "y": 0.1806, "yaw": -1.5958, "grasp": "across", "open_mm": 44.1},
    "place": {"x": -0.16, "y": 0.32, "yaw": 3.1416, "release_mm": 40.1},
    "aruco_error_mm": 1.8,
    "message": None,
}


def indice_camara_mesa() -> int:
    """Índice de la cámara config.CAMERA_NAME; 0 si no se encuentra (fuera de Windows)."""
    from scripts.camera_preview import default_camera, list_cameras

    try:
        return default_camera(list_cameras())
    except (SystemExit, NotImplementedError):  # NotImplementedError: Mac y Linux no tienen MSMF
        return 0


def abrir_camara(index: int) -> cv2.VideoCapture:
    """Abre la cámara con la configuración del proyecto; si falla, con la de OpenCV."""
    cap = open_camera(index) or cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {index}")
    return cap


def foto_fresca(cap: cv2.VideoCapture):
    """Foto actual; None si la cámara no responde."""
    for _ in range(config.STALE_FRAMES):
        cap.grab()
    ok, frame = cap.read()
    return frame if ok else None


def guardar_trial(frame, n: int, resp: dict) -> Path:
    """Guarda la foto usada y su reporte con el mismo nombre: <fecha>_n<N>.jpg / .json."""
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    base = TRIALS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_n{n}"
    cv2.imwrite(str(base.with_suffix(".jpg")), frame)
    base.with_suffix(".json").write_text(json.dumps(resp, indent=2, ensure_ascii=False))
    return base.with_suffix(".jpg")


def reporte_de_prueba(n: int, caso: str) -> dict:
    """Reporte de ejemplo para N (modo --test), con los mismos campos y textos que run()."""
    if caso == "calibration":
        return reporte_de_error(n, "Only ArUco [0] visible, need 2 of [0, 1, 2]")

    # ok, game y pool parten del ejemplo real, cambiando el 5 por N en la ficha
    resp = copy.deepcopy(EJEMPLO_REPORTE)
    resp["number"] = n
    resp["tile"] = [n, 5]

    if caso == "game":  # N no está en un extremo del juego: no hay movimiento
        resp.update(found=False, tile=None, side=None, pick=None, place=None,
                    message=f"Number {n} not found at the ends of the game")

    if caso == "pool":  # no hay ficha con N en el pool: no hay qué recoger
        resp.update(found=False, tile=None, pick=None,
                    message=f"No tile with number {n} in the pool")
    return resp


def reporte_de_error(n: int, texto: str) -> dict:
    """Reporte sin movimiento con el formato del contrato y el motivo en message."""
    return {"number": n, "found": False, "tile": None, "side": None, "pick": None,
            "place": None, "aruco_error_mm": None, "message": texto}


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodo del dominó (vía rosbridge)")
    parser.add_argument("--host", default="localhost", help="IP de la máquina con rosbridge")
    parser.add_argument("--cam", type=int, default=None,
                        help="índice de la cámara de la mesa (por defecto se busca por nombre)")
    parser.add_argument("--save-trial", action="store_true",
                        help=f"guarda cada foto usada y su reporte en {TRIALS_DIR}/")
    vision_group = parser.add_mutually_exclusive_group()
    vision_group.add_argument("--yolo", action="store_true", help="usa el detector YOLO")
    vision_group.add_argument("--classic", action="store_true", help="usa el detector clásico (predeterminado)")
    parser.add_argument(
        "--weights",
        type=Path,
        help=f"checkpoint YOLO (predeterminado: {DEFAULT_YOLO_WEIGHTS})",
    )
    parser.add_argument("--conf", type=float, default=0.70, help="confianza mínima YOLO")
    parser.add_argument("--imgsz", type=int, default=960, help="tamaño de inferencia YOLO")
    parser.add_argument("--test", nargs="?", const="ok", choices=CASOS_DE_PRUEBA,
                        help="sin cámara: responde un reporte de ejemplo (por defecto: ok)")
    parser.add_argument("--image", help="sin cámara: responde siempre desde esta foto")
    args = parser.parse_args()

    if not args.yolo and args.weights is not None:
        parser.error("--weights solo se usa con --yolo")
    if args.yolo and not args.test:
        weights = args.weights or DEFAULT_YOLO_WEIGHTS
        if not weights.is_file():
            parser.error(f"No existe el checkpoint YOLO: {weights}")
        from src.neural_tiles import YoloTileDetector

        tile_detector: TileDetector | None = YoloTileDetector(
            weights,
            conf=args.conf,
            imgsz=args.imgsz,
        )
    else:
        tile_detector = None

    # En modo de prueba no se abre la cámara; con --image se responde siempre desde esa foto
    cap = None
    still = None
    if args.test:
        print(f"MODO DE PRUEBA ({args.test}): sin cámara, se responde un reporte de ejemplo")
    elif args.image:
        still = cv2.imread(args.image)
        if still is None:
            raise SystemExit(f"No se pudo leer la imagen: {args.image}")
        print(f"Sin cámara: se responde desde {args.image}")
    else:
        cam = args.cam if args.cam is not None else indice_camara_mesa()
        cap = abrir_camara(cam)
        print(f"Cámara {cam} abierta")

    # 1. Conexión con rosbridge (roslibpy se reconecta solo)
    ros = roslibpy.Ros(host=args.host, port=topics.ROSBRIDGE_PORT)
    ros.run()

    # 2. Topics. Se anuncian al inicio para no perder el primer mensaje
    report = roslibpy.Topic(ros, topics.DOMINO_REPORT, topics.STRING)
    request = roslibpy.Topic(ros, topics.DOMINO_REQUEST, topics.INT8)
    report.advertise()

    def publicar_reporte(resp: dict) -> None:
        report.publish({"data": json.dumps(resp)})
        print(f"← Reporte publicado para {resp['number']}: {resp['message'] or 'OK'}")

    # Una petición a la vez
    ocupado = threading.Lock()

    # 3. Foto + run(), en un hilo aparte para no bloquear la comunicación
    def atender(n: int) -> None:
        try:
            # Modo de prueba: reporte de ejemplo en lugar de foto + run()
            if args.test:
                return publicar_reporte(reporte_de_prueba(n, args.test))

            frame = still if still is not None else foto_fresca(cap)
            if frame is None:
                return publicar_reporte(reporte_de_error(n, "Table camera not available"))

            try:
                resp = run(frame, n, tile_detector=tile_detector)
            except Exception as e:  # el robot siempre recibe una respuesta
                resp = reporte_de_error(n, f"Vision error: {e!r}")
            publicar_reporte(resp)

            if args.save_trial:
                print(f"Trial guardado: {guardar_trial(frame, n, resp)}")
        finally:
            ocupado.release()

    # 4. Petición del controlador: una a la vez (la que llega con el nodo ocupado se ignora)
    def on_request(msg: dict) -> None:
        n = int(msg["data"])
        print(f"→ Petición: número {n}")

        if not ocupado.acquire(blocking=False):
            print("   ignorada: todavía se procesa la anterior")
            return

        threading.Thread(target=atender, args=(n,), daemon=True).start()

    request.subscribe(on_request)
    print(f"Conectado a {args.host}:{topics.ROSBRIDGE_PORT}, esperando {topics.DOMINO_REQUEST} (Ctrl+C para salir)")

    # 5. Esperar hasta Ctrl+C
    conectado = True
    try:
        while True:
            time.sleep(1)
            if ros.is_connected != conectado:
                conectado = ros.is_connected
                print("Reconectado a rosbridge" if conectado else "Se perdió rosbridge, reintentando...")
    except KeyboardInterrupt:
        pass
    finally:
        request.unsubscribe()
        ros.terminate()
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
