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
"""
import argparse
import json
import threading
import time
import warnings

import src  # noqa: F401  # antes que cv2 (ver src/__init__.py)
import cv2
import roslibpy

from src import calibration
from src.camera import open_camera
from src.logic import run

ROSBRIDGE_PORT = 9090
STALE_FRAMES = 5  # frames del buffer que se descartan antes de la foto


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


<<<<<<< Updated upstream
=======
def centros_arucos(frame) -> list[dict]:
    """Centros de los ArUco detectados en píxeles de la captura original."""
    markers = calibration.detect_markers(frame, marker_ids=(0, 1, 2, 3))
    centers = []
    for marker_id, corners in sorted(markers.items()):
        center_undistorted = corners.mean(axis=0)
        center_px = calibration.distort_points(center_undistorted.reshape(1, 2))[0]
        centers.append({
            "id": int(marker_id),
            "center_px": [float(center_px[0]), float(center_px[1])],
        })
    return centers


def guardar_trial(frame, n: int, resp: dict) -> Path:
    """Guarda la foto usada y su reporte con el mismo nombre: <fecha>_n<N>.jpg / .json."""
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    base = TRIALS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_n{n}"
    cv2.imwrite(str(base.with_suffix(".jpg")), frame)
    base.with_suffix(".json").write_text(json.dumps(resp, indent=2, ensure_ascii=False))
    return base.with_suffix(".jpg")


>>>>>>> Stashed changes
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
    args = parser.parse_args()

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

    # Una petición a la vez
    ocupado = threading.Lock()

    # 3. Foto + run(), en un hilo aparte para no bloquear la comunicación
    def atender(n: int) -> None:
        try:
            frame = foto_fresca(cap)
            if frame is None:
                aviso("ERROR", "Cámara de la mesa no disponible")
                return publicar_reporte(reporte_de_error(n, "Cámara de la mesa no disponible"))

            # Las advertencias de run() se envían al monitor
            with warnings.catch_warnings(record=True) as advertencias:
                warnings.simplefilter("always")
                try:
                    resp = run(frame, n)
                    resp["arucos"] = centros_arucos(frame)
                except Exception as e:
<<<<<<< Updated upstream
                    aviso("ERROR", f"Excepción en run(): {e!r}")
                    return publicar_reporte(reporte_de_error(n, f"Excepción en run(): {e!r}"))
=======
                    aviso("ERROR", f"Excepción al procesar la captura: {e!r}")
                    resp = reporte_de_error(n, f"Excepción al procesar la captura: {e!r}")
                    if args.save_trial:
                        print(f"Trial guardado: {guardar_trial(frame, n, resp)}")
                    return publicar_reporte(resp)
>>>>>>> Stashed changes

            publicar_reporte(resp)

            for texto in sorted({str(w.message) for w in advertencias}):
                aviso("WARN", texto)

            message = resp.get("message")
            if message:
                level = "ERROR" if message["origin"] == "calibration" else "WARN"
                aviso(level, message["text"])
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
        cap.release()


if __name__ == "__main__":
    main()
