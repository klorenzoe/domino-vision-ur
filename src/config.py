"""Constantes del proyecto. Cómo medir cada una: docs/config.md.

Marcos: imagen (px) · robot (mm, base UR3e: "world" = "base_link") · mesa (el robot reflejado en x,
(-x, y), para que se vea como la imagen; solo se usa dentro de calibration.py).
"""

ARUCO_DICT = "DICT_4X4_50"
ARUCO_SIZE_MM = 80.0

# Centros en robot (x, y), medidos con freedrive y corregidos por la inclinación de la herramienta
# (tile-vision, 2026-12-10). El z es de la medición anterior. El 3 no se alcanza y no se usa
ARUCO_ROBOT_MM: dict[int, tuple[float, float, float]] = {
    0: (33.1, 149.3, -173.45),
    1: (-501.8, 157.6, -174.00),
    2: (35.3, 444.1, -174.91),
}

MIN_ARUCO_VISIBLE = 2
STALE_FRAMES = 5  # cuadros viejos del buffer que se descartan antes de la foto

CAMERA_NAME = "HD USB Camera"  # nombre (o parte) de la cámara del lab; si no está, se abre la primera

CAMERA_RESOLUTION = (1920, 1080)  # (width, height)
CAMERA_FPS = 30

# (exposición, ganancia). None = automático: la imagen tal como la ajusta la cámara
CAMERA_PRESETS = {
    "auto": (None, None),  # exposición y ganancia automáticas, sin forzar nada
    "bright": (-3, 48),    # más luz, puede saturar o bajar fps
    "sweep": (-4, 128),    # mejor del lab
    "low_gain": (-4, 48),  # menos ruido, más oscura
    "no_gain": (-4, 0),    # sin ruido de ganancia
    "safe": (-5, 128),     # lejos de saturar si hay más luz
    "fast": (-6, 128),     # menos estela al mover cosas, oscura
}
CAMERA_PRESET = "bright"  # la que se usa por defecto
CAMERA_EXPOSURE, CAMERA_GAIN = CAMERA_PRESETS[CAMERA_PRESET]

# Tablero del lab: 9x7 cuadros = 8x6 esquinas internas (lo que pide OpenCV). docs/print/
CHESSBOARD_INNER = (8, 6)  # esquinas internas (columnas, filas)
CHESSBOARD_SQUARE_MM = 25.0

# K y D del lente a CAMERA_RESOLUTION (formato ost.yaml). Lo escribe: python -m scripts.calibrate_camera
CAMERA_CALIBRATION_FILE = f"config/camera-{CAMERA_RESOLUTION[0]}x{CAMERA_RESOLUTION[1]}.yaml"
OST_CALIBRATION_FILE = "config/ost.yaml"  # la de ROS a 640x480: solo referencia

WARP_PX_PER_MM = 3.0  # resolución de la vista cenital de cada zona
DOMINO_SIZE_MM = (24.1, 48.5)  # (corto, largo), ficha parada
DOMINO_THICKNESS_MM = 9.0

# Zonas en el marco robot (mm): (x_min, y_min, x_max, y_max). Solo se buscan fichas aquí
POOL_ZONE_ROBOT_MM = (-480.0, 90.0, -30.0, 290.0)   # fichas sueltas, verticales
GAME_ZONE_ROBOT_MM = (-550.0, 290.0, 100.0, 380.0)  # fila del juego, horizontales (y > 380 toca los papeles ArUco)

# Espacio entre la ficha del extremo del juego y la ficha nueva al colocarla.
# Se ajusta probando con el robot: si la ficha empuja la fila, subir; si queda hueco, bajar.
PLACE_GAP_MM = 10.0
# A la derecha de la cámara (x robot más negativo) el robot es menos preciso: desde
# PLACE_GAP_FROM_X_MM la separación crece PLACE_GAP_GROWTH_MM cada 100 mm.
PLACE_GAP_FROM_X_MM = -200.0
PLACE_GAP_GROWTH_MM = 0.0  # 0 desde la recalibración del 2026-12-10
GAME_START_ROBOT_MM = (-160.0, 320.0)  # primera ficha con el juego vacío

# Distancia al eje de la base (mm) donde el robot puede agarrar y colocar con la herramienta hacia abajo.
# Fichas o lugares fuera de este rango se descartan.
REACH_MIN_MM = 220.0
REACH_MAX_MM = 520.0

# Pinza RG2: cuánto puede abrir sin tocar a las vecinas
GRIPPER_OPEN_MM = 100.0       # máximo de la RG2
FINGER_PAD_MM = (10.0, 25.0)  # huella de una punta: (en la dirección de cierre, transversal). Estimada
OPEN_MARGIN_MM = 10.0         # apertura = ficha + esto a cada lado; más abierto solo mueve los dedos de más
GRIP_MARGIN_MM = 2.0          # espacio libre extra alrededor de la ficha y de cada punta
CLEARANCE_PX_PER_MM = 1.5     # resolución de la vista para buscar vecinas
