"""Calibración del lente como camera_calibration de ROS: captura sola, calibra y guarda el yaml.

Mover el tablero (CHESSBOARD_INNER, CHESSBOARD_SQUARE_MM) por toda la imagen: bordes y esquinas,
cerca, lejos e inclinado, parando un momento en cada pose. Solo se guardan las muestras quietas,
nítidas y distintas de las anteriores; las barras X, Y, Size y Skew miden cuánto se ha cubierto.
Al calibrar se descartan las fotos con error muy por encima del resto (movidas, mal detectadas).
Barras llenas -> calibra solo y muestra la imagen sin distorsión -> s guarda CAMERA_CALIBRATION_FILE.
Las muestras quedan en captures/chessboard/<fecha>/ para repetir sin cámara.

Uso:
  python -m scripts.calibrate_camera                                  # en vivo
  python -m scripts.calibrate_camera captures/chessboard/<fecha>      # con capturas guardadas
"""

import math
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import src  # noqa: F401  # antes que cv2 (ver src/__init__.py)
import cv2
import numpy as np

from scripts.camera_preview import default_camera, draw_rows, list_cameras, open_from, save_capture
from src import config, intrinsics

WINDOW = "Calibration"
SCALE = 0.5  # tamaño de la ventana respecto a la imagen
SIZE = config.CAMERA_RESOLUTION
PREVIEW_SIZE = (round(SIZE[0] * SCALE), round(SIZE[1] * SCALE))
CAPTURES = intrinsics.ROOT / "captures/chessboard"  # siempre en el proyecto, se corra desde donde se corra

# Criterios de camera_calibration (ROS)
MIN_DISTANCE = 0.2  # distancia L1 mínima entre (X, Y, Size, Skew) de dos muestras
PARAM_RANGES = np.float64([0.7, 0.7, 0.4, 0.5])  # rango a cubrir para llenar cada barra
ENOUGH_SAMPLES = 40  # con estas también vale aunque las barras no estén llenas
MIN_SAMPLES = 10  # mínimo de imágenes válidas al calibrar desde una carpeta
MAX_GOOD_RMS_PX = 1.0  # más: tablero doblado o fotos movidas, no guardar
MAX_SPEED_PX = 1.5  # movimiento medio de las esquinas entre detecciones; más = foto movida
STILL_DETECTIONS = 3  # detecciones quietas seguidas antes de guardar la muestra
MAX_EDGE_WIDTH_PX = 8.0  # ancho medio de los bordes del tablero (estimateChessboardSharpness); más = borrosa
OUTLIER_FACTOR = 2.0  # una foto con error > OUTLIER_FACTOR * RMS se descarta y se recalibra
MIN_OUTLIER_ERROR_PX = 0.5  # por debajo de esto no se descarta nada, aunque supere el factor

DETECT_WIDTH = 640  # el tablero se busca en una copia reducida (rápido) y se afina a tamaño real
SAVE_KEY = "s"
QUIT_KEYS = {"q", "\x1b"}
BAR_NAMES = ("X", "Y", "Size", "Skew")

COLS, ROWS = config.CHESSBOARD_INNER
BOARD = np.zeros((COLS * ROWS, 3), np.float32)
BOARD[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * config.CHESSBOARD_SQUARE_MM
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def find_corners(gray: np.ndarray) -> np.ndarray | None:
    """(N, 1, 2) esquinas internas en px de gray, con precisión subpíxel; None si no está."""
    scale = min(1.0, DETECT_WIDTH / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(small, (COLS, ROWS), flags=flags)
    if not found:
        return None

    corners = corners.reshape(-1, 2) / scale
    # ventana de cornerSubPix: media distancia entre esquinas vecinas (como ROS)
    grid = corners.reshape(ROWS, COLS, 2)
    min_dist = min(
        np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
        np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
    )
    r = max(2, math.ceil(min_dist / 2))
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (r, r), (-1, -1), SUBPIX_CRITERIA)
    return corners.reshape(-1, 1, 2)  # según la versión de OpenCV sale (N, 2) o (N, 1, 2)


def board_params(corners: np.ndarray) -> np.ndarray:
    """(X, Y, Size, Skew) en [0, 1]: dónde está, qué tan grande se ve y qué tan inclinado."""
    w, h = SIZE
    c = corners.reshape(-1, 2)
    ul, ur, dr, dl = c[0], c[COLS - 1], c[-1], c[-COLS]
    area = abs(cv2.contourArea(np.float32([ul, ur, dr, dl])))
    border = math.sqrt(area)
    mx, my = c.mean(axis=0)
    a, b = ul - ur, dr - ur
    angle = math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    return np.float64([
        np.clip((mx - border / 2) / (w - border), 0, 1),
        np.clip((my - border / 2) / (h - border), 0, 1),
        math.sqrt(area / (w * h)),
        min(1.0, 2 * abs(math.pi / 2 - angle)),  # 0 = de frente
    ])


class Samples:
    def __init__(self) -> None:
        self.params: list[np.ndarray] = []
        self.corners: list[np.ndarray] = []

    def add_if_new(self, corners: np.ndarray) -> bool:
        p = board_params(corners)
        if self.params and min(np.abs(p - q).sum() for q in self.params) <= MIN_DISTANCE:
            return False
        self.params.append(p)
        self.corners.append(corners)
        return True

    def progress(self) -> np.ndarray:
        """Llenado de cada barra: rango cubierto / rango objetivo."""
        if not self.params:
            return np.zeros(4)
        P = np.array(self.params)
        return np.minimum((P.max(axis=0) - P.min(axis=0)) / PARAM_RANGES, 1.0)

    def good_enough(self) -> bool:
        return len(self.params) >= ENOUGH_SAMPLES or bool(self.progress().min() >= 1)


def edge_width(gray: np.ndarray, corners: np.ndarray) -> float:
    """Ancho medio en px de los bordes blanco/negro del tablero: ~2-5 nítida, más = movida o desenfocada."""
    return cv2.estimateChessboardSharpness(gray, (COLS, ROWS), corners)[0][0]


def calibrate(corners: list[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray, list[int]]:
    """(rms, K, D, índices de las fotos usadas). Quita de una en una la peor foto mientras su error
    supere OUTLIER_FACTOR * rms (al quitar una, cambian los errores de las demás)."""
    kept = list(range(len(corners)))
    while True:
        rms, K, D, _, _, _, _, per_view = cv2.calibrateCameraExtended(
            [BOARD] * len(kept), [corners[i] for i in kept], SIZE, None, None
        )
        per_view = per_view.ravel()
        worst = int(per_view.argmax())
        if len(kept) <= MIN_SAMPLES or per_view[worst] <= max(OUTLIER_FACTOR * rms, MIN_OUTLIER_ERROR_PX):
            return rms, K, D.ravel(), kept
        print(f"  discarded #{kept[worst] + 1}: error {per_view[worst]:.2f} px (RMS {rms:.2f})")
        kept.pop(worst)


def report(rms: float, n: int, K: np.ndarray, D: np.ndarray) -> None:
    print(f"\nRMS: {rms:.2f} px with {n} images (< 0.5 is good)")
    if rms > MAX_GOOD_RMS_PX:
        print("WARNING: RMS too high. Is the board bent (glue it to something rigid) or blurred? Repeat.")
    print(f"fx, fy: {K[0, 0]:.1f}, {K[1, 1]:.1f}   cx, cy: {K[0, 2]:.1f}, {K[1, 2]:.1f}")
    print(f"D (k1, k2, p1, p2, k3): {', '.join(f'{v:.4f}' for v in D)}")

    # orientativo: otra resolución y, si cambia el aspect ratio, otro recorte del sensor
    if (intrinsics.ROOT / config.OST_CALIBRATION_FILE).exists():
        (w, h), K_ost, D_ost = intrinsics.load(config.OST_CALIBRATION_FILE)
        sx = SIZE[0] / w
        print(f"\nReference {config.OST_CALIBRATION_FILE} ({w}x{h}), f scaled x{sx:.2f}:")
        print(f"  fx, fy: {K_ost[0, 0] * sx:.1f}, {K_ost[1, 1] * sx:.1f}")
        print(f"  k1, k2: {D_ost[0]:.4f}, {D_ost[1]:.4f}")


def save(K: np.ndarray, D: np.ndarray) -> None:
    path = intrinsics.save(config.CAMERA_CALIBRATION_FILE, SIZE, K, D, config.CAMERA_NAME)
    print(f"\nSaved: {path}")


def draw_bars(img: np.ndarray, samples: Samples, status: str) -> None:
    x0, y0, label_w, bar_w, bar_h, gap = 10, 10, 45, 160, 14, 8
    box = img[: y0 + 4 * (bar_h + gap), : x0 + label_w + bar_w + 10]
    box[:] = (box * 0.4).astype(box.dtype)
    for i, (name, p) in enumerate(zip(BAR_NAMES, samples.progress())):
        y = y0 + i * (bar_h + gap)
        color = (0, 255, 0) if p >= 1 else (0, 200, 255) if p >= 0.5 else (0, 0, 255)
        x1 = x0 + label_w
        cv2.rectangle(img, (x1, y), (x1 + bar_w, y + bar_h), (80, 80, 80), -1)
        cv2.rectangle(img, (x1, y), (x1 + round(bar_w * p), y + bar_h), color, -1)
        cv2.putText(img, name, (x0, y + bar_h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    draw_rows(img, [["board:", status], ["samples:", str(len(samples.params))], ["q:", "quit"]], "bl")
    draw_rows(img, [["calibrates when bars are full"]], "br")


class Detector(threading.Thread):
    """Busca el tablero en el último frame y guarda las muestras, en paralelo al video.

    Así el video va a los fps de la cámara aunque la detección (o guardar un PNG) tarde más.
    """

    def __init__(self, samples: Samples, session: Path) -> None:
        super().__init__(daemon=True)
        self.samples, self.session = samples, session
        self.lock = threading.Lock()
        self.pending: np.ndarray | None = None  # último frame sin procesar; los viejos se descartan
        self.corners: np.ndarray | None = None  # última detección, en px del frame
        self.status = "not found"
        self.running = True

    def submit(self, frame: np.ndarray) -> None:
        with self.lock:
            self.pending = frame

    def latest(self) -> tuple[np.ndarray | None, str]:
        with self.lock:
            return self.corners, self.status

    def stop(self) -> None:
        self.running = False
        self.join()

    def run(self) -> None:
        prev, still_count = None, 0
        while self.running:
            with self.lock:
                frame, self.pending = self.pending, None
            if frame is None:
                time.sleep(0.005)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray)
            # quieto: las esquinas casi no se movieron en las últimas STILL_DETECTIONS detecciones
            moved = (
                corners is None
                or prev is None
                or np.linalg.norm((corners - prev).reshape(-1, 2), axis=1).mean() >= MAX_SPEED_PX
            )
            still_count = 0 if moved else still_count + 1
            prev = corners
            still = still_count >= STILL_DETECTIONS
            # quieto no basta: con poca luz la exposición es larga y la foto sale movida igual
            sharp = still and edge_width(gray, corners) <= MAX_EDGE_WIDTH_PX
            if sharp and self.samples.add_if_new(corners):
                save_capture(frame, self.session)

            with self.lock:
                self.corners = corners
                self.status = (
                    "not found" if corners is None
                    else "ok" if sharp
                    else "blurry: more light or hold still" if still
                    else "moving"
                )


def live() -> None:
    names = list_cameras()
    index, cap = open_from(names, default_camera(names))
    samples = Samples()
    detector = Detector(samples, CAPTURES / datetime.now().strftime("%Y%m%d-%H%M%S"))
    detector.start()
    result = None  # (rms, K, D, mapas de undistort) tras calibrar

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, *PREVIEW_SIZE)
    stamps = deque(maxlen=30)  # tiempos de los últimos 30 frames

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read camera frame")
            break

        if result is None:
            detector.submit(frame)
            corners, status = detector.latest()
            img = cv2.resize(frame, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            if corners is not None:  # se dibuja en la ventana reducida: más barato
                cv2.drawChessboardCorners(img, (COLS, ROWS), (corners * SCALE).astype(np.float32), True)
            draw_bars(img, samples, status)
        else:
            rms, _, _, maps = result
            undist = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
            img = cv2.resize(undist, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            rows = [["undistorted"], [f"RMS {rms:.2f} px"], ["s:", "save"], ["q:", "quit"]]
            if rms > MAX_GOOD_RMS_PX:
                rows.insert(2, ["RMS too high: board bent or blurred? q and repeat"])
            draw_rows(img, rows, "bl")

        # fps promediando los últimos 30 frames (si no, el número baila)
        stamps.append(time.perf_counter())
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
        draw_rows(img, [[f"{fps:.0f}", "fps"]], "tr", fixed={0: "888"})

        cv2.imshow(WINDOW, img)
        key = chr(cv2.waitKey(1) & 0xFF)

        if key in QUIT_KEYS or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if result is None and samples.good_enough():
            detector.stop()
            print("Calibrating...")
            rms, K, D, kept = calibrate(samples.corners)
            report(rms, len(kept), K, D)
            K_und, _ = cv2.getOptimalNewCameraMatrix(K, D, SIZE, 1)
            maps = cv2.initUndistortRectifyMap(K, D, None, K_und, SIZE, cv2.CV_16SC2)
            result = (rms, K, D, maps)
        elif key == SAVE_KEY and result is not None:
            save(result[1], result[2])
            break

    if detector.is_alive():
        detector.stop()
    cap.release()
    cv2.destroyAllWindows()


def from_folder(folder: Path) -> None:
    paths = sorted(folder.glob("*.png"))
    if not paths:
        sys.exit(f"No captures in {folder}")

    corners, names = [], []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if (gray.shape[1], gray.shape[0]) != SIZE:
            print(f"{path.name}: {gray.shape[1]}x{gray.shape[0]}, not CAMERA_RESOLUTION, skipped")
            continue
        found = find_corners(gray)
        print(f"{path.name}: {'ok' if found is not None else 'board not found'}")
        if found is not None:
            corners.append(found)
            names.append(path.name)

    if len(corners) < MIN_SAMPLES:
        sys.exit(f"Only {len(corners)} valid images, at least {MIN_SAMPLES} needed")
    rms, K, D, kept = calibrate(corners)
    discarded = sorted(set(range(len(corners))) - set(kept))
    if discarded:
        print(f"Discarded {len(discarded)}: {', '.join(names[i] for i in discarded)}")
    report(rms, len(kept), K, D)
    save(K, D)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        from_folder(Path(sys.argv[1]))
    else:
        live()
