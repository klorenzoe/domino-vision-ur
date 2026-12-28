# Medidas del laboratorio

Qué es cada valor de `src/config.py` que se mide en el laboratorio y cómo se obtiene. El orden de los pasos está en [calibration.md](calibration.md).

![Cómo ve la mesa el sistema](overview.svg)

| Constante | Cómo se obtiene | Estado |
|---|---|---|
| `CAMERA_NAME` | Parte del nombre de la cámara del lab, tal como sale en la lista del preview: `HD USB Camera` | Hecho |
| `CAMERA_PRESET` | Preview, tecla `p`: la combinación con la que la ficha blanca-blanca no se quema | Pendiente |
| `CAMERA_CALIBRATION_FILE` | `python -m scripts.calibrate_camera` lo escribe (K y D en formato ost.yaml); `calibration.py` lo lee | Pendiente |
| `CHESSBOARD_INNER` / `CHESSBOARD_SQUARE_MM` | Tablero del lab: 9x7 cuadros = (8, 6) esquinas internas, 25 mm por cuadro | Hecho |
| `ARUCO_SIZE_MM` | Regla: lado del cuadrado negro de un ArUco | Hecho |
| `ARUCO_ROBOT_MM` | Puntas de los dedos sobre el centro de los ArUco 0, 1 y 2 (`robot/moves/where.py`), corregido por la inclinación de la herramienta. Medido el 2026-12-10 | Hecho |
| `DOMINO_SIZE_MM` / `DOMINO_THICKNESS_MM` | Regla: ancho, largo y grosor de la ficha | Hecho |
| `POOL_ZONE_ROBOT_MM` / `GAME_ZONE_ROBOT_MM` | Zonas en el marco robot donde se buscan fichas; `python -m scripts.draw_zones`. El juego no debe llegar a los papeles de los ArUco | Hecho |
| `PLACE_GAP_MM` | Separación al colocar: si la ficha empuja la fila, subir; si queda hueco, bajar | Hecho |
| `PLACE_GAP_FROM_X_MM` / `PLACE_GAP_GROWTH_MM` | Separación extra a la derecha de la cámara, donde el robot es menos preciso (hoy 0) | Hecho |
| `GAME_START_ROBOT_MM` | Dónde va la primera ficha con el juego vacío | Hecho |
| `REACH_MIN_MM` / `REACH_MAX_MM` | Distancia a la base donde el robot agarra y coloca con la herramienta hacia abajo | Hecho |
| `GRIPPER_OPEN_MM` / `FINGER_PAD_MM` | Apertura máxima de la RG2 y huella de una punta (`FINGER_PAD_MM` está estimada: medir la punta) | Pendiente |
| `WARP_PX_PER_MM` | `python -m scripts.suggest_warp_scale` | Repetir tras calibrar el lente |

El marco robot es la base del UR3e (`world` = `base_link`). El marco mesa es el robot reflejado en x, `(-x, y)`, y solo se usa dentro de `calibration.py`.
