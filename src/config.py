"""Constantes del proyecto. Cómo medir cada una: docs/config.md.

Marcos: imagen (px) · mesa (mm, origen arriba-izq, x der, y abajo; arriba = robot) · robot (mm, base UR).
"""

ARUCO_DICT = "DICT_4X4_50"
ARUCO_SIZE_MM = 80.0

# Centros en robot (ROS = pendant con x, y invertidos), con freedrive. El 3 no se alcanza y no se usa
ARUCO_ROBOT_MM: dict[int, tuple[float, float, float]] = {
    0: (75.95, 145.09, -173.45),
    1: (-499.65, 147.33, -174.00),
    2: (52.64, 529.62, -174.91),
}

# Centros en mesa, sacados de ARUCO_ROBOT_MM. ArUco pegados derechos (se usan sus esquinas)
ARUCO_TABLE_MM: dict[int, tuple[float, float]] = {
    0: (40.0, 40.0),
    1: (615.6, 40.0),
    2: (64.8, 424.4),
}

MIN_ARUCO_VISIBLE = 2
MAX_REPROJECTION_ERROR_PX = 3.0  # aviso si se supera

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

TABLE_SIZE_MM = (680.0, 465.0)  # (width, height) de la imagen rectificada
WARP_PX_PER_MM = 2.13
DOMINO_SIZE_MM = (24.1, 48.5)  # (width, height), ficha parada
DOMINO_THICKNESS_MM = 9.0

# rectify() endereza la cara de arriba de las fichas
RECTIFY_HEIGHT_MM = (
    DOMINO_THICKNESS_MM
)

# agarre en z del robot: mesa + grosor / 2
DOMINO_GRIP_Z_MM = -169.6

# Espacio entre la ficha del extremo del juego y la ficha nueva al colocarla (place_robot_mm).
# PROVISIONAL: se ajusta probando con el robot (empezar en 5 mm y bajar mientras no choque).
PLACE_GAP_MM = 5.0

# (x_min, y_min, x_max, y_max) en mm de mesa. El robot alcanza ~530 mm desde la base
GAME_ZONE_MM = (35.0, 195.0, 635.0, 340.0)
POOL_ZONE_MM = (135.0, 30.0, 540.0, 190.0)

# Extremo de juego a priorizar si N aparece en ambos: "left", "right" o "most_space".
GAME_SIDE_SELECTION = "most_space"
