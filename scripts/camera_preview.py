"""Vista en vivo de la cámara. Teclas en pantalla; al salir imprime exposición y ganancia.

z: zonas de juego y pool encima (con los ArUco) · u: imagen original / sin distorsión (yaml del lente)
t: vista cenital de la mesa (la de rectify()).

Uso: python -m scripts.camera_preview
"""

import threading
import time
from collections import deque
from pathlib import Path

import src  # noqa: F401  # antes que cv2 (ver src/__init__.py)
import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras

from src import config
from src.camera import apply_exposure, describe, open_camera

# Ventana
WINDOW = "Camera"
SCALE = 0.5  # tamaño de la ventana respecto a la imagen de la cámara
WIDTH = config.CAMERA_RESOLUTION[0]
HEIGHT = config.CAMERA_RESOLUTION[1]
PREVIEW_SIZE = (round(WIDTH * SCALE), round(HEIGHT * SCALE))

# Comandos
CAPTURE_KEYS = {
    "a": Path("captures/arucos"),  # escena con los ArUco: px <-> mm de mesa
}
EXPOSURE_KEYS = {"1": -1, "2": 1}  # paso de exposición
GAIN_KEYS = {"3": -16, "4": 16}  # paso de ganancia
SWITCH_KEY = "n"  # siguiente cámara detectada
ZONES_KEY = "z"  # mostrar / ocultar las zonas
UNDISTORT_KEY = "u"  # imagen original / sin distorsión
TOP_KEY = "t"  # vista cenital
TOP_MAP_STEP = 8  # mapas de la vista cenital cada 8 px e interpolados: ~50x más rápido, < 0.1 px de error
TOP_MOVE_PX = 0.5  # se rehacen los mapas solo si la mesa se movió más que esto en la imagen
ZONES_PERIOD_S = 0.2  # cada cuánto se recalcula la posición de la mesa con los ArUco
PRESET_KEY = "p"  # siguiente combinación de CAMERA_PRESETS
PRESETS = list(config.CAMERA_PRESETS)
LONGEST_PRESET = max([*PRESETS, "custom"], key=len)  # ancho fijo del nombre en pantalla
QUIT_KEYS = {"q", "\x1b"}  # q o ESC

# Texto en pantalla
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
TEXT_COLOR = (0, 255, 0)
LINE_H = 20
MARGIN = 8
COL_GAP = 12
BOX_SHADE = 0.4  # fondo de cada bloque: 0 = negro, 1 = sin oscurecer


def list_cameras() -> list[str]:
    """Nombres de las cámaras; la posición en la lista es su índice en OpenCV (MSMF)."""
    names = [cam.name for cam in enumerate_cameras(cv2.CAP_MSMF)]
    if not names:
        raise SystemExit("No cameras found")
    for i, name in enumerate(names):
        print(f"{i}: {name}")
    return names


def default_camera(names: list[str]) -> int:
    """La que contiene CAMERA_NAME, o la primera."""
    wanted = config.CAMERA_NAME.lower()
    return next((i for i, name in enumerate(names) if wanted in name.lower()), 0)


def open_from(names: list[str], start: int) -> tuple[int, cv2.VideoCapture]:
    """Abre la cámara start; si no abre, prueba las siguientes."""
    for step in range(len(names)):
        index = (start + step) % len(names)
        cap = open_camera(index)
        if cap is not None:
            print(f"Camera {index} ({names[index]}): {describe(cap)}")
            return index, cap
    raise SystemExit("Could not open any camera")


def save_capture(frame: np.ndarray, folder: Path) -> Path:
    """Guarda como NN.png, con NN = mayor número existente + 1."""
    folder.mkdir(parents=True, exist_ok=True)
    nums = [int(p.stem) for p in folder.glob("*.png") if p.stem.isdigit()]
    path = folder / f"{max(nums, default=0) + 1:02d}.png"
    cv2.imwrite(str(path), frame)
    return path


def text_width(text: str) -> int:
    return cv2.getTextSize(text, FONT, FONT_SCALE, 1)[0][0]


def draw_rows(
    img: np.ndarray, rows: list[list[str]], corner: str, fixed: dict[int, str] | None = None
) -> None:
    """Bloque de texto alineado por columnas en una esquina: "tl", "tr", "bl" o "br".

    fixed: {columna: texto más ancho posible}. Esas columnas tienen ancho fijo y se alinean
    a la derecha, para que el bloque no cambie de tamaño cuando cambia el valor.
    """
    fixed = fixed or {}
    n_cols = max(map(len, rows))
    widths = [
        max([text_width(r[c]) for r in rows if c < len(r)] + [text_width(fixed.get(c, ""))])
        for c in range(n_cols)
    ]

    h, w = img.shape[:2]
    box_w = sum(widths) + COL_GAP * (n_cols - 1) + 2 * MARGIN
    box_h = len(rows) * LINE_H + MARGIN
    x0 = w - box_w if corner[1] == "r" else 0
    y0 = h - box_h if corner[0] == "b" else 0

    box = img[y0 : y0 + box_h, x0 : x0 + box_w]
    box[:] = (box * BOX_SHADE).astype(box.dtype)

    for i, row in enumerate(rows):
        x, y = x0 + MARGIN, y0 + 16 + i * LINE_H
        for c, (cell, col_w) in enumerate(zip(row, widths)):
            dx = col_w - text_width(cell) if c in fixed else 0
            cv2.putText(img, cell, (x + dx, y), FONT, FONT_SCALE, TEXT_COLOR, 1, cv2.LINE_AA)
            x += col_w + COL_GAP


def preset_name(exposure: float, gain: float) -> str:
    """Nombre de la combinación actual, o "custom" si se cambió con las teclas."""
    for name, values in config.CAMERA_PRESETS.items():
        if values == (exposure, gain):
            return name
    return "custom"


def next_preset(exposure: float, gain: float) -> tuple[float, float]:
    name = preset_name(exposure, gain)
    i = PRESETS.index(name) + 1 if name in PRESETS else 0
    return config.CAMERA_PRESETS[PRESETS[i % len(PRESETS)]]


def reported(cap: cv2.VideoCapture) -> tuple[float, float]:
    """(exposición, ganancia) que la cámara dice tener: puede no aplicar lo que se le pide."""
    return cap.get(cv2.CAP_PROP_EXPOSURE), cap.get(cv2.CAP_PROP_GAIN)


def render(
    img: np.ndarray,
    index: int,
    fps: float,
    exposure: float,
    gain: float,
    real: tuple[float, float],
    counts: dict,
    zones: str,
    lens: str,
) -> np.ndarray:
    """img: ya reducida a PREVIEW_SIZE. zones y lens: estado que se muestra en pantalla."""
    draw_rows(
        img,
        [
            ["a:", "save arucos", str(counts["a"])],
            ["n:", "next camera", str(index)],
            ["z:", "zones", zones],
            ["u:", "image", lens],
            ["t:", "top view", "on" if lens.startswith("top view") else "off"],
            ["q:", "quit"],
        ],
        "tl",
    )
    draw_rows(img, [[f"{fps:.0f}", "fps"]], "tr", fixed={0: "888"})
    draw_rows(
        img,
        [
            ["", "set", "cam", "", ""],
            ["exposure:", fmt(exposure), f"{real[0]:g}", "1: down", "2: up"],
            ["gain:", fmt(gain), f"{real[1]:g}", "3: down", "4: up"],
        ],
        "bl",
        fixed={1: "-888", 2: "-888"},
    )
    draw_rows(img, [["p:", "preset", preset_name(exposure, gain)]], "br", fixed={2: LONGEST_PRESET})
    return img


class ZoneTracker(threading.Thread):
    """Homografía mesa -> imagen con los ArUco, recalculada en paralelo al video.

    La mesa no se mueve: basta con recalcularla cada ZONES_PERIOD_S con el último frame.
    """

    def __init__(self, calibration) -> None:
        super().__init__(daemon=True)
        self.calibration = calibration
        self.lock = threading.Lock()
        self.pending: np.ndarray | None = None
        self.H: np.ndarray | None = None
        self.ok = False  # la última vez se vieron suficientes ArUco
        self.want_maps = False  # calcular también los mapas de la vista cenital
        self.maps: tuple[np.ndarray, np.ndarray] | None = None
        self._maps_corners: np.ndarray | None = None  # esquinas de la mesa en px con las que se hicieron

    def submit(self, frame: np.ndarray) -> None:
        with self.lock:
            self.pending = frame

    def latest(self) -> tuple[np.ndarray | None, bool]:
        with self.lock:
            return self.H, self.ok

    def latest_maps(self) -> tuple[np.ndarray, np.ndarray] | None:
        with self.lock:
            return self.maps

    def clear(self) -> None:
        with self.lock:
            self.pending, self.H, self.ok, self.maps = None, None, False, None
            self._maps_corners = None

    def _update_maps(self, H: np.ndarray) -> None:
        """Rehace los mapas de la vista cenital solo si la mesa se movió en la imagen."""
        w, h = config.TABLE_SIZE_MM
        corners = self.calibration.table_mm_to_undistorted_px_many([(0, 0), (w, 0), (w, h), (0, h)], H)
        if (
            self.maps is not None
            and self._maps_corners is not None
            and np.abs(corners - self._maps_corners).max() < TOP_MOVE_PX
        ):
            return
        maps = self.calibration.rectify_maps(H, TOP_MAP_STEP)
        with self.lock:
            self.maps, self._maps_corners = maps, corners

    def run(self) -> None:
        cal = self.calibration
        while True:
            with self.lock:
                frame, self.pending = self.pending, None
            if frame is None:
                time.sleep(0.02)
                continue
            try:
                H = cal.plane_homography(*cal.estimate_pose(frame), config.RECTIFY_HEIGHT_MM)
                with self.lock:
                    self.H, self.ok = H, True
                if self.want_maps:
                    self._update_maps(H)
            except cal.CalibrationError:  # pocos ArUco: se queda la última H, si había
                with self.lock:
                    self.ok = False
            time.sleep(ZONES_PERIOD_S)


def fit(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[int, int]]:
    """img escalada para caber en size, centrada sobre negro: (imagen, escala, (dx, dy))."""
    w, h = size
    k = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), img.dtype)
    dx, dy = (w - small.shape[1]) // 2, (h - small.shape[0]) // 2
    out[dy : dy + small.shape[0], dx : dx + small.shape[1]] = small
    return out, k, (dx, dy)


def fmt(value: float | None) -> str:
    return "auto" if value is None else f"{value:g}"


def window_closed() -> bool:
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def main() -> None:
    # aquí y no arriba: calibrate_camera importa este módulo y no necesita el yaml del lente
    from scripts.draw_zones import draw as draw_zones
    from src import calibration

    names = list_cameras()
    index, cap = open_from(names, default_camera(names))

    exposure, gain = config.CAMERA_EXPOSURE, config.CAMERA_GAIN
    # lo que reporta la cámara se pregunta solo al cambiarlo: cap.get en cada frame frena MSMF
    real = reported(cap)
    counts = {key: 0 for key in CAPTURE_KEYS}
    show_zones = show_undistorted = show_top = False
    tracker = ZoneTracker(calibration)
    tracker.start()
    stamps = deque(maxlen=30)  # tiempos de los últimos 30 frames
    # redimensionable a mano, conservando la relación de aspecto; arranca en PREVIEW_SIZE
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, *PREVIEW_SIZE)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read camera frame")
            break

        # fps en cada frame, promediando los últimos 30 (si no, el número baila)
        stamps.append(time.perf_counter())
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0

        if show_zones or show_top:
            tracker.submit(frame)
        H, seen = tracker.latest()
        maps = tracker.latest_maps() if show_top else None

        if maps is not None:  # cenital: 1 mm = WARP_PX_PER_MM px, ajustada a la ventana
            img, k, (dx, dy) = fit(cv2.remap(frame, *maps, cv2.INTER_LINEAR), PREVIEW_SIZE)
            to_px = lambda p: p * config.WARP_PX_PER_MM * k + (dx, dy)  # noqa: E731
        else:
            view = calibration.undistort(frame) if show_undistorted else frame
            img = cv2.resize(view, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            mm_to_px = (
                calibration.table_mm_to_undistorted_px_many
                if show_undistorted
                else calibration.table_mm_to_px_many
            )
            to_px = lambda p: mm_to_px(p, H) * SCALE  # noqa: E731

        arucos = "" if seen else " (arucos not found)" if H is None else " (arucos lost)"
        zones = "off"
        if show_zones:
            if H is not None:
                img = draw_zones(img, to_px, 2, 0.6)
            zones = "on" + arucos

        if show_top:
            lens = "top view" + ("" if maps is not None else arucos or " (computing)")
        elif not calibration.LENS_CALIBRATED:
            lens = "original (no lens yaml)"
        else:
            lens = "undistorted" if show_undistorted else "original"

        cv2.imshow(WINDOW, render(img, index, fps, exposure, gain, real, counts, zones, lens))
        key = chr(cv2.waitKey(1) & 0xFF)

        if key in QUIT_KEYS or window_closed():
            break
        if key in CAPTURE_KEYS:
            print(f"Saved: {save_capture(frame, CAPTURE_KEYS[key])}")
            counts[key] += 1
        elif key == ZONES_KEY:
            show_zones = not show_zones
        elif key == UNDISTORT_KEY and calibration.LENS_CALIBRATED:
            show_undistorted, show_top = not show_undistorted, False
        elif key == TOP_KEY:
            show_top = not show_top
            tracker.want_maps = show_top
        elif key == SWITCH_KEY:
            cap.release()  # MSMF no abre la misma cámara dos veces
            index, cap = open_from(names, index + 1)
            tracker.clear()
            exposure, gain = config.CAMERA_EXPOSURE, config.CAMERA_GAIN
            real = reported(cap)
        elif key == PRESET_KEY:
            exposure, gain = next_preset(exposure, gain)
            apply_exposure(cap, exposure, gain)
            real = reported(cap)
        elif key in EXPOSURE_KEYS:
            if exposure is None:  # desde automático: se parte de lo que tiene la cámara
                exposure, gain = real
            exposure += EXPOSURE_KEYS[key]
            apply_exposure(cap, exposure, gain)
            real = reported(cap)
        elif key in GAIN_KEYS:
            if exposure is None:
                exposure, gain = real
            gain = max(0, gain + GAIN_KEYS[key])
            apply_exposure(cap, exposure, gain)
            real = reported(cap)

    print(f"\nCamera: {describe(cap)}")
    if exposure is not None:
        print(f'Preset for CAMERA_PRESETS: "name": ({exposure:g}, {gain:g}),')
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
