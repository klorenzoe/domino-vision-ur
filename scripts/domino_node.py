"""Nodo del dominó: conecta run(frame, N) con ROS 2 por WebSocket (roslibpy + rosbridge).

    controller_node ── /domino/request (Int8)  ──► este script
                                                   foto → run(frame, N)
    controller_node ◄── /domino/report (String) ── JSON del contrato
    monitor_node    ◄── /system/status (String) ── avisos {node, level, text}

Toda petición recibe un reporte. Los errores del nodo llevan message.origin = "node".

Uso:
    python -m scripts.domino_node                         # rosbridge en esta máquina
    python -m scripts.domino_node --host 192.168.1.50     # laptop de robótica
    python -m scripts.domino_node --cam 1                 # otra cámara
    python -m scripts.domino_node --classic               # detector clásico (predeterminado)
    python -m scripts.domino_node --yolo                  # YOLO con el checkpoint predeterminado
    python -m scripts.domino_node --save-trial            # guarda foto + reporte en output/trials/
    python -m scripts.domino_node --test                  # sin cámara: responde un JSON de ejemplo
    python -m scripts.domino_node --test pool             # sin cámara: simula "no hay ficha en el pool"

Modo de prueba (--test): no abre la cámara ni llama a run(). Responde con un reporte de
ejemplo con el mismo formato que run(), para probar el controlador sin la mesa.
Casos: ok (ficha encontrada), game (N no está en el juego), pool (no hay ficha en el
pool) y calibration (faltan ArUco).
"""
import argparse
import copy
import json
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import src  # noqa: F401  # antes que cv2 (ver src/__init__.py)
import cv2
import roslibpy

from src import calibration
from src.camera import open_camera
from src.logic import TileDetector, run

ROSBRIDGE_PORT = 9090
STALE_FRAMES = 5  # frames del buffer que se descartan antes de la foto
TRIALS_DIR = Path("output/trials")  # carpeta de --save-trial (ignorada por git)
DEFAULT_YOLO_WEIGHTS = (
    Path("poc_nn") / "yolo" / "runs" / "segment" / "domino-seg-3" / "weights" / "best.pt"
)
CASOS_DE_PRUEBA = ("ok", "game", "pool", "calibration")  # opciones de --test

# Respuesta real de run() con assets/scene.png y N = 3 (redondeada). La usa --test.
# Unidades: mm y grados. center_robot_mm es [x, y, z] en el marco base del robot.
EJEMPLO_REPORTE = {
    "number": 3,
    "arucos": [],
    "game": {
        "found": True,
        "side": "right",          # lado del juego visto desde la cámara
        "robot_side": "left",     # el mismo lado visto desde el robot
        "values": [3, 4],         # ficha del extremo donde se coloca la nueva
        "location": {
            "center_px": [1386.0, 471.4],
            "center_table_mm": [496.7, 241.9],
            "center_robot_mm": [-379.9, 348.8, -169.6],
            "angle_deg": 2.8,
        },
    },
    "pool": {
        "found": True,
        "n_position": "up",       # mitad con N: "up" = la más cercana al robot
        "gripper_yaw_deg": 0.0,   # giro de la pinza para agarrar la ficha
        "values": [3, 2],         # ficha del pool que hay que recoger
        "location": {
            "center_px": [1006.8, 264.0],
            "center_table_mm": [350.5, 135.0],
            "center_robot_mm": [-234.2, 241.3, -169.6],
            "angle_deg": 89.8,
        },
    },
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
    for _ in range(STALE_FRAMES):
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
        resp = reporte_de_error(n, "Only ArUco [0] visible, need 2 of [0, 1, 2]")
        resp["message"]["origin"] = "calibration"
        return resp

    # ok, game y pool parten del ejemplo real, cambiando el 3 por N en las fichas
    resp = copy.deepcopy(EJEMPLO_REPORTE)
    resp["number"] = n
    resp["game"]["values"] = [n, 4]
    resp["pool"]["values"] = [n, 2]

    if caso == "game":  # N no está en el juego, pero el pool se busca igual
        resp["game"] = {"found": False, "side": None, "robot_side": None, "values": None,
                        "location": None}
        resp["message"] = {"text": f"Number {n} not found in the game", "origin": "game"}

    if caso == "pool":
        resp["pool"] = {"found": False, "n_position": None, "gripper_yaw_deg": None,
                        "values": None, "location": None}
        resp["message"] = {"text": f"No tile with number {n} found in the pool", "origin": "pool"}
    return resp


def reporte_de_error(n: int, texto: str) -> dict:
    """Reporte vacío con el formato del contrato y el error en message."""
    return {
        "number": n,
        "arucos": [],
        "game": {"found": None, "side": None, "robot_side": None, "values": None, "location": None},
        "pool": {"found": None, "n_position": None, "gripper_yaw_deg": None, "values": None,
                 "location": None},
        "message": {"text": texto, "origin": "node"},
    }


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
    parser.add_argument("--imgsz", type=int, default=640, help="tamaño de inferencia YOLO")
    parser.add_argument("--test", nargs="?", const="ok", choices=CASOS_DE_PRUEBA,
                        help="sin cámara: responde un reporte de ejemplo (por defecto: ok)")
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

    # En modo de prueba no se abre la cámara
    cap = None
    if args.test:
        print(f"MODO DE PRUEBA ({args.test}): sin cámara, se responde un reporte de ejemplo")
    else:
        cam = args.cam if args.cam is not None else indice_camara_mesa()
        cap = abrir_camara(cam)
        print(f"Cámara {cam} abierta")

    # 1. Conexión con rosbridge (roslibpy se reconecta solo)
    ros = roslibpy.Ros(host=args.host, port=ROSBRIDGE_PORT)
    ros.run()

    # 2. Topics. Se anuncian al inicio para no perder el primer mensaje
    report = roslibpy.Topic(ros, "/domino/report", "std_msgs/String")
    status = roslibpy.Topic(ros, "/system/status", "std_msgs/String")
    request = roslibpy.Topic(ros, "/domino/request", "std_msgs/Int8")
    report.advertise()
    status.advertise()

    def aviso(level: str, text: str) -> None:
        """Publica un aviso para el monitor web. level: INFO | WARN | ERROR."""
        print(f"[{level}] {text}")
        status.publish({"data": json.dumps({"node": "domino", "level": level, "text": text})})

    def publicar_reporte(resp: dict) -> None:
        report.publish({"data": json.dumps(resp)})
        print(f"← Reporte publicado para {resp['number']}")

    def avisar_mensaje(resp: dict) -> None:
        """Copia message del reporte al monitor: ERROR si falta calibración, WARN si no."""
        message = resp.get("message")
        if message:
            level = "ERROR" if message["origin"] == "calibration" else "WARN"
            aviso(level, message["text"])

    # Una petición a la vez
    ocupado = threading.Lock()

    # 3. Foto + run(), en un hilo aparte para no bloquear la comunicación
    def atender(n: int) -> None:
        try:
            # Modo de prueba: reporte de ejemplo en lugar de foto + run()
            if args.test:
                resp = reporte_de_prueba(n, args.test)
                publicar_reporte(resp)
                avisar_mensaje(resp)
                return

            frame = foto_fresca(cap)
            if frame is None:
                aviso("ERROR", "Cámara de la mesa no disponible")
                return publicar_reporte(reporte_de_error(n, "Cámara de la mesa no disponible"))

            # Las advertencias de run() se envían al monitor
            with warnings.catch_warnings(record=True) as advertencias:
                warnings.simplefilter("always")
                try:
                    if tile_detector is None:
                        resp = run(frame, n)
                    else:
                        resp = run(frame, n, tile_detector=tile_detector)
                    resp["arucos"] = calibration.marker_centers_px(frame)
                except Exception as e:
                    aviso("ERROR", f"Excepción en run(): {e!r}")
                    resp = reporte_de_error(n, f"Excepción en run(): {e!r}")
                    if args.save_trial:
                        print(f"Trial guardado: {guardar_trial(frame, n, resp)}")
                    return publicar_reporte(resp)

            publicar_reporte(resp)

            if args.save_trial:
                print(f"Trial guardado: {guardar_trial(frame, n, resp)}")

            for texto in sorted({str(w.message) for w in advertencias}):
                aviso("WARN", texto)

            avisar_mensaje(resp)
        finally:
            ocupado.release()

    # 4. Petición del controlador: validar y procesar en el hilo
    def on_request(msg: dict) -> None:
        n = msg["data"]
        print(f"→ Petición: número {n}")

        if not 0 <= n <= 6:
            aviso("ERROR", f"Número inválido: {n} (debe ser 0-6)")
            return publicar_reporte(reporte_de_error(n, f"Número inválido: {n} (debe ser 0-6)"))

        if not ocupado.acquire(blocking=False):
            aviso("WARN", f"Petición {n} ignorada: todavía se procesa la anterior")
            return publicar_reporte(reporte_de_error(n, "Ocupado con la petición anterior"))

        threading.Thread(target=atender, args=(n,), daemon=True).start()

    request.subscribe(on_request)
    aviso("INFO", "Nodo listo")
    print(f"Conectado a {args.host}:{ROSBRIDGE_PORT}, esperando /domino/request (Ctrl+C para salir)")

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
