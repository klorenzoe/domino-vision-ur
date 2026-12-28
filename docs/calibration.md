# Calibración

![Cómo ve la mesa el sistema](overview.svg)

Dos calibraciones distintas:

- **Lente**: quita el efecto ojo de pez (las rectas salen curvas). Se hace una vez con un tablero de ajedrez.
- **Mesa**: con los ArUco se pasa de píxeles a mm de la mesa y de ahí a coordenadas del robot (`calibration.locate_table`). Se recalcula sola en cada foto. Los ArUco se detectan en la foto original y solo se corrigen los puntos con la lente: la imagen entera nunca se corrige (estira los bordes y ahí los ArUco dejan de detectarse).

## TL;DR

```bash
# 1. preview: p = elegir luz · a = foto de la escena · z = zonas · u = original / sin distorsión · t = vista cenital
python -m scripts.camera_preview

# 2. lente: mover el tablero hasta llenar las barras (calibra solo) · s = guardar el yaml
python -m scripts.calibrate_camera

# 3. revisar: zonas y WARP_PX_PER_MM recomendado
python -m scripts.draw_zones captures/arucos/01.png
python -m scripts.suggest_warp_scale captures/arucos/01.png
```

## Pasos

1. **Fijar la cámara.** Que se vean los ArUco 0, 1 y 2. Ajustar zoom y foco en el lente y apretar los tornillos.
2. **Luz.** En el preview, `p` hasta que la ficha blanca-blanca no se queme → `CAMERA_PRESET`.
3. **Lente.** Imprimir [el tablero](print/chessboard-8x6-25mm-a4.pdf) al 100 % (9x7 cuadros = 8x6 esquinas internas, cuadros de 25 mm) y pegarlo plano en algo rígido. `python -m scripts.calibrate_camera`, como el `camera_calibration` de ROS: mover el tablero por toda la imagen (bordes, cerca, lejos, inclinado) hasta llenar las barras X, Y, Size y Skew; ahí calibra solo y muestra la imagen sin distorsión, `s` guarda `config/camera-1920x1080.yaml`. Las muestras quedan en `captures/chessboard/<fecha>/` para recalibrar sin cámara pasando esa carpeta al script.
4. **Escena.** En el preview, `a` con las fichas puestas.
5. **Revisar.** `draw_zones`: las zonas caen donde van las fichas. `suggest_warp_scale` → `WARP_PX_PER_MM`.
6. **Robot.** Puntas de los dedos sobre el centro de cada ArUco (`robot/moves/where.py`), corrigiendo la inclinación de la herramienta → `ARUCO_ROBOT_MM` (medido el 2026-12-10, 206). Si el error ArUco (`aruco_error_mm` en la respuesta) pasa de ~5 mm, repetir con el tablero también en las esquinas.

## Cuándo repetir

- Se mueve la cámara o se tocan los anillos del lente: pasos 1, 3, 4 y 5.
- Se mueven los ArUco: paso 6 también.
- Cambia la luz: solo el paso 2.

## Para imprimir

En [`print/`](print/), siempre a tamaño real (100 %) y verificando con la regla de 100 mm de la hoja:

- `chessboard-8x6-25mm-a4.pdf`: tablero para calibrar el lente (9x7 cuadros = 8x6 esquinas internas, cuadros de 25 mm). A4 horizontal, al 100 % o "tamaño real"; verificar con regla que 4 cuadros midan 100 mm.
- `aruco-markers-a4.pdf`: los 4 ArUco de 80 mm (`aruco-markers-a4.json`: posición de cada uno en la hoja).
