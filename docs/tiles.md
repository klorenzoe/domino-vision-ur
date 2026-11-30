# Segmentación de fichas (P2)

Encuentra las fichas en la vista cenital de la mesa y entrega, de cada una, un recorte enderezado y sus dos mitades para que P3 cuente los puntos. Código: [`src/tiles.py`](../src/tiles.py).

## TL;DR

```bash
# desde la raíz del repo (necesita opencv-python y numpy)
python scripts/debug_tiles.py
# → output/debug_contours.png (contornos sobre la rectificada)
# → output/debug_crops/tile_NN.png, tile_NN_halfA.png, tile_NN_halfB.png
```

```python
import cv2
from src import calibration, tiles

rect  = calibration.rectify(cv2.imread("assets/scene.png"))[0]   # devuelve (imagen, H): usar [0]
found = tiles.detect_tiles(rect)                                  # list[Tile]
for t in found:
    t.crop, t.halves        # recorte 80x40 y (mitad A, mitad B)
```

Si Python no encuentra el paquete `src`, ejecutar con `PYTHONPATH=.`.

## De `scene.png` a la imagen que usa `tiles.py`

`assets/scene.png` es la foto de la cámara (1920x1080). `tiles.py` no trabaja sobre ella, sino sobre la vista cenital que devuelve `calibration.rectify()` (ver [calibración](calibration.md)):

1. Corrige la distorsión de la lente con `config/camera-1920x1080.yaml`.
2. Detecta los 3 ArUco (`DICT_4X4_50`, ids 0-2) y calcula la pose de la mesa. De ahí sale la homografía `H` al plano de la cara superior de las fichas (`RECTIFY_HEIGHT_MM`, el grosor de la ficha: 9 mm), para que las fichas midan igual en toda la imagen.
3. Remapea a 1448x990 px (mesa de 680x465 mm a 2.13 px/mm).

En esa imagen una ficha mide unos 51x103 px (24.1x48.5 mm), y `x_mm = x_px / 2.13`.

## Qué devuelve

`detect_tiles(img, safe_zone=None, use_calibration_zones=True) -> list[Tile]`. Sin `safe_zone` usa `calibration.zones_px()["safe"]`.

| Campo de `Tile` | Contenido |
|---|---|
| `contour` | contorno detectado (en una cadena, el de la cadena entera) |
| `center_px` | centro en la imagen rectificada |
| `angle_deg` | ángulo del eje largo, [0, 180) |
| `size_px` | `(lado_corto, lado_largo)` |
| `crop` | ficha enderezada, 80x40 px, largo en horizontal |
| `halves` | `(mitad_A, mitad_B)`, cortadas por la línea divisoria |
| `reliable` | `True` en el pool; `False` en la cadena (pendiente de validar, que P4 la trate con cautela) |

Mitad A/B depende del sentido del recorte, no del orden de la ficha. En la cadena el recorte puede salir girado 180° (el ángulo del eje es ~177°).

## Cómo funciona

1. **Preprocesado**: gris, CLAHE y Otsu (fichas marfil sobre mesa oscura).
2. **Morfología**: cierre (rellena la línea del centro y los puntos) y apertura (quita ruido).
3. **Contornos**: se filtran por área, solidez y proporción; se descartan los ArUco y lo que cae fuera de la zona segura.
4. **Clasificación por proporción largo/corto**:

| Caso | Condición | Cómo se separa |
|---|---|---|
| Ficha suelta | 1.4 a 3.2 | directa |
| Par pegado | 3.2 a 4.5 | reparto uniforme |
| Cadena | mayor de 4.5 | por las juntas (abajo) |
| Dos del pool que se tocan | proporción baja y área de ~2 fichas | erosión progresiva; si no las separa, no inventa fichas |

5. **Recorte y mitades**: cada ficha se endereza a 80x40 px y se parte por la línea divisoria, la columna oscura y uniforme en la franja 40-60 % del ancho.

### Cadena

Las juntas entre fichas y la línea del centro de cada ficha se parecen mucho en el perfil de brillo, y por eso fallaron los métodos que partían la cadena en trozos iguales o buscaban todos los valles. Ahora:

1. Se endereza la cadena como una tira horizontal.
2. Se calcula el perfil de brillo por columna (percentil 85). Las juntas son sus mínimos: ahí se ve el fondo oscuro entre fichas.
3. Se estima el largo de ficha en esa imagen por autocorrelación del perfil (nominal: 103 px), así que tolera que la escala de la rectificada no sea exacta.
4. Se recorre de izquierda a derecha: cada junta se busca un largo de ficha después de la anterior, lo que sigue la curvatura y la perspectiva de la cadena y evita la línea del centro. Se para cuando queda menos de 1.4 largos de ficha.
5. El número de fichas sale de ese recorrido: no está fijo en 10.

## Resultados

Sobre `assets/scene.png`: 20 fichas, 10 en el pool y 10 en la cadena.

| Zona | Línea divisoria (% del ancho del recorte, ideal ~50) |
|---|---|
| Cadena | 49-51 % |
| Pool | 40-46 %: las mitades salen completas, pero la línea queda algo a la izquierda del centro |

Prueba de recuento, borrando fichas de la imagen real: cadena de 1 a 10 fichas (desde la derecha, desde la izquierda y dejando las del centro), escala x0.85 a x1.15 y giro de -12° a 20°. El número de fichas fue correcto en 66 de 66 casos y las divisiones quedaron entre 46 y 54 %.

## Límites conocidos

- Solo se probaron cadenas únicas, rectas o ligeramente curvas. Una cadena con un giro de 90° (dos tramos) no está cubierta.
- Las pruebas borran fichas de una misma imagen; no son fotos con menos fichas reales.
- `calibration.rectify()` sobre esta escena avisa de un error de reproyección ArUco de 18.6 px (máximo 3.0). Es de calibración (P1) y la segmentación no depende de ello para esta imagen, pero conviene revisar `ARUCO_TABLE_MM` y `ARUCO_SIZE_MM`.
- En el pool la línea divisoria queda al 40-46 % en vez de al 50 %.
