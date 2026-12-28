# Segmentación de fichas (P2)

Encuentra las fichas en la vista cenital de una zona (juego o pool), separa las que están pegadas y las endereza para que P3 ([pips.md](pips.md)) cuente los puntos de cada mitad. Código: [`src/tiles.py`](../src/tiles.py).

## TL;DR

```bash
# desde la raíz del repo
python -m scripts.debug_tiles --image assets/testlab1.jpg
# → output/debug_game_contours.png y output/debug_pool_contours.png (cajas y valores leídos)
# → output/debug_<zona>_binary.png y _mask.png (máscara antes y después de la morfología)
# → output/debug_crops/<zona>_NN_halfA.png y _halfB.png
```

```python
import cv2
from src import calibration, config, tiles

frame = cv2.imread("assets/testlab1.jpg")
view = calibration.locate_table(frame)                                    # P1: ArUco → mesa
img = calibration.warp_zone(frame, view, config.GAME_ZONE_ROBOT_MM)       # vista cenital, 3 px/mm
for t in tiles.detect(img, tiles.RIGHT):                                  # list[Tile]
    print(t.values, t.center_px, t.ok)
```

## La imagen que usa `tiles.py`

`tiles.py` no trabaja sobre la foto de la cámara ni sobre una vista de toda la mesa, sino sobre la vista cenital de **una zona** (`calibration.warp_zone`, ver [calibración](calibration.md)): 1 mm = `WARP_PX_PER_MM` px (3). La zona solo tiene mesa oscura y fichas, así que Otsu separa bien; con toda la mesa, los papeles blancos de los ArUco entraban al umbral y salían falsos positivos. Una ficha mide ~72x145 px y las dos zonas se leen por separado: `tiles.RIGHT` en el juego (A = mitad izquierda) y `tiles.DOWN` en el pool (A = mitad de arriba, la más cercana al robot).

## Qué devuelve

`detect(view_img, hint) -> list[Tile]`

| Campo de `Tile` | Contenido |
|---|---|
| `center_px` | centro de la cara superior (en la barra central), px de la vista |
| `axis` | eje largo unitario, de A a B (sigue la pista `hint`) |
| `box` | 4 esquinas, px de la vista |
| `values` | `(A, B)`: puntos de cada mitad |
| `ok` | `False` si una mitad muestra más de 6 puntos (lectura dudosa: logic.py la descarta) |

Otras funciones: `tile_from_box(view_img, box, hint)` lee una ficha a partir de su caja (lo usa el detector YOLO, que solo aporta cajas), `tile_halves(...)` devuelve las dos mitades enderezadas, `masks(view_img)` las máscaras de depuración y `bright_blobs(view_img)` cuenta manchas claras (para distinguir "juego vacío" de "fila no reconocida").

## Cómo funciona

1. **Máscara**: gris, desenfoque y Otsu (fichas marfil sobre mesa oscura). La máscara cruda conserva la costura oscura entre fichas.
2. **Morfología**: cierre (rellena la línea del centro y los puntos) y apertura (quita ruido) → contornos.
3. **Una ficha o una fila**: `minAreaRect` del contorno; si mide una ficha, o `n` fichas punta con punta (cada parte se reajusta sobre la máscara), se aceptan. Se toleran lados cortos hasta 40 % más anchos: la cara lateral de una ficha tumbada se ve.
4. **Fichas pegadas** (no es una ficha ni una fila), en cascada:
   - **costura**: en la máscara cruda (antes del cierre) cada ficha es su propia componente;
   - **esquina interior**: dos fichas en L o T se cortan desde la esquina cóncava siguiendo uno de sus bordes;
   - **watershed**: desde el núcleo de cada ficha (transformada de distancia).
5. **Lectura**: cada caja se endereza, se ubica la barra central (fila más oscura) y se entregan las dos mitades a P3.

## Pruebas

`tests/test_logic.py` lee las fichas de las fotos de `assets/` (`testlab1.jpg`: fila de 7 y pool de 3; `20261211-171954-n5.jpg`: pool de 4; `lab-2026-12-10.jpg`: dos fichas en L pegadas) y `tests/test_edge_cases.py` cubre bloques que no son fichas.

## Límites conocidos

- Una fila de juego con un giro de 90° (dos tramos) no está cubierta.
- Las fotos de prueba son pocas; faltan otras luces y otros acomodos.
- Los resultados de la versión anterior (cadena por perfil de brillo, 66/66 casos de recuento) se midieron sobre `scene.png`, una escena de otro montaje que ya no está en el repo; no son comparables con los de ahora.
