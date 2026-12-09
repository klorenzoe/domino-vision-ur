# Proyecto Final de Visión – Buscador de números en dominó

> Restricción: el sistema final usa **solo visión clásica** (OpenCV, NumPy, scikit-image, etc.). **Sin redes neuronales.** MediaPipe/YOLO/etc. solo se permiten en pruebas de concepto o como línea base de comparación.

---

## 1. Qué hay en la escena (observado en la imagen)

![Escena de referencia: mesa con 4 ArUco, fila de juego, pool de fichas y brazo UR](assets/escena.png)

*Figura 1. Escena de referencia vista por la cámara.*

- Mesa oscura (fondo negro mate) → las fichas (marfil/blancas) tienen **contraste muy alto**. Esto facilita mucho la segmentación.
- **4 marcadores ArUco** en las esquinas de la mesa. Sirven para:
  - rectificar la perspectiva (homografía) a una vista cenital,
  - dar coordenadas métricas en el plano de la mesa,
  - pasar esas coordenadas al marco del robot UR (calibración automática, ver §6b).
- **Zona de juego**: una fila de 10 fichas horizontales (centro-izquierda de la imagen).
- **Zona de pool**: 10 fichas verticales en 2 filas de 5 (parte superior).
- Una ficha de la fila es **blanca (0|0)** y las fichas tienen sombras/brillos leves.
- La cámara no es perfectamente cenital: hay perspectiva visible → la homografía es obligatoria para medir bien.

## 2. Definición del problema

**Entrada:** un número `N` (0–6).

**Aplicación:** el resultado lo consume un **robot UR**, que usará la ubicación para actuar (ver "Contexto robot" abajo).

| Paso | Descripción | Salida |
|------|-------------|--------|
| 1 | Detectar fichas y leer sus dos mitades (valor 0–6 de cada una) | lista de fichas `(a, b, posición, orientación, zona)` |
| 2 | En la **zona de juego**, revisar si `N` está en alguno de los **extremos** de la fila | sí/no |
| 3 | Si sí → reportar **en qué lado** de la zona de juego está (`left` / `right`) y su ubicación exacta (px, mesa y **marco del robot**) | `side`, `robot_side`, coordenadas, `place_robot_mm` (dónde dejar la ficha nueva), `confidence` (ver §3) |
| 4 | Si no → avisar *"el número N no se encuentra en la partida"* (`game.found = false`) y **seguir** con el pool | mensaje |
| 5 | En el **pool**, buscar fichas que contengan `N` en cualquiera de sus mitades; si hay varias, quedarse con **la más cercana al robot** | una ficha o *"no se encuentra"* |
| 6 | Para esa ficha, reportar su ubicación exacta (incluida en el marco del robot) y **si el `N` está arriba o abajo**, más su ángulo, para que el robot sepa **cuánto girar la pinza** (para agarrar) y **cuánto girar la ficha** (para colocarla en el juego con el `N` hacia la cadena) | `pool.n_position` (`up`/`down`), `pool.gripper_yaw_deg`, `pool.place_rotation_deg`, `pool.location` (incluye `angle_deg`), `pool.confidence` |

### Contexto robot (UR)

El sistema alimenta a un **brazo UR** montado en el borde superior de la mesa (se ve arriba en la imagen). Por eso, además de detectar, el sistema debe entregar lo que el robot necesita para actuar:

- **Zona de juego:** en qué **lado** (`left` / `right`) está el número `N`, su posición y **dónde dejar la ficha nueva** (`place_robot_mm`). Solo importan las fichas de los dos extremos: las del medio ya están jugadas y se ignoran.
- **Pool:** para la ficha elegida, si el `N` está **arriba** o **abajo**, el **ángulo de la ficha**, cuánto girar la pinza para agarrarla (`gripper_yaw_deg`) y cuánto girar la ficha para colocarla (`place_rotation_deg`, cerca de +90° o −90°).
- **Coordenadas en el marco base del robot** (`center_robot_mm`), no solo de cámara.
- **Alcance:** por ahora el proyecto es **solo de visión**. La comunicación con el UR (más adelante, un *topic* de ROS) queda fuera; visión solo produce el JSON del §3.

> ⚠️ **Convención de ejes (crítico):** el robot está arriba de la imagen mirando hacia la mesa, así que su izquierda/derecha está **invertida** respecto a la de la cámara. Se define una sola convención y se documenta:
> - `left/right` = **vista de la cámara** (como se ve en la imagen) por defecto; se reporta también `robot_side` con la convención del robot, para evitar errores.
> - `up/down` (pool) = **arriba = lado más cercano al robot** (parte superior de la imagen rectificada), **abajo = lado más lejano**. Si la ficha está girada, se calcula con el vector del eje largo de la ficha, no con el eje de píxeles.

### Decisiones tomadas por el equipo

| # | Tema | Decisión |
|---|------|----------|
| 1 | Extremos | Solo los 2 extremos de la fila: mitad izquierda de la ficha más a la izquierda y mitad derecha de la ficha más a la derecha. |
| 2 | Coincidencia en pool | Una ficha coincide si **cualquiera** de sus dos mitades vale `N`. |
| 3 | Fichas dobles (ej. 4\|4) | Se reporta siempre `n_position = "up"` (respuesta binaria). |
| 4 | Varias coincidencias en pool | Se reporta **solo una**: la más cercana al robot. |
| 5 | `N` no está en el juego | `game.found = false` y `message` lo avisa, pero el pool se busca igual. |
| 6 | Izquierda/derecha | Se reportan ambas convenciones: `side` (cámara) y `robot_side`. |
| 7 | Arriba/abajo (pool) | Arriba = lado más cercano al robot; abajo = más lejano. |
| 8 | Giro de pinza | `gripper_yaw_deg` normalizado a [-90°, 90°]. |
| 9 | Ubicación exacta | Píxeles, mm en el plano de la mesa y XYZ en el marco del robot. **No** se entrega XYZ en marco de cámara. |
| 10 | Altura Z | Constante medida a mano (altura de mesa + mitad del grosor de la ficha). |
| 11 | Calibración mesa→robot | **Automática**: al inicio y de forma continua, usando los ArUco; se reajusta sola si la cámara se mueve. |
| 12 | Captura | Robot en pose "home" fuera de vista; solo se procesa con el robot quieto. |
| 13 | Comunicación con UR | Fuera del alcance por ahora; más adelante, un topic (ROS). |
| 14 | Zonas juego/pool | Dos regiones fijas en coordenadas de la mesa; cada ficha se asigna por su centro. |
| 15 | "Tiempo real" | **Una captura por consulta**: llega `N`, se toma un frame y se responde en ≲ 2 s. No hay video continuo. |
| 16 | `N` en los dos extremos del juego | Se reporta `left` (izquierda por defecto). |
| 17 | Solo importan los extremos del juego | Las demás fichas de la cadena se ignoran: ya están jugadas y no afectan la respuesta. |
| 18 | Giro de colocación | `pool.place_rotation_deg`: **valor real** (cerca de ±90°, incluye la inclinación de la ficha y de la cadena), en [−180°, 180°). Positivo = sentido horario visto desde la cámara. Fórmula en §3. |
| 19 | Lugar de colocación | `game.place_robot_mm`: centro del hueco donde va la ficha nueva = centro de la ficha del extremo + (largo de ficha + holgura) hacia afuera, siguiendo el eje de la cadena. La holgura (`PLACE_GAP_MM` en `src/config.py`) es **provisional (5 mm)**: se ajusta probando con el robot. Lo calcula **P4**. |
| 20 | Confianza | `confidence` (0 a 1) en cada bloque: el mínimo de las confianzas de lectura de las mitades de la ficha reportada. |
| 21 | Marco de los ángulos | `gripper_yaw_deg` y `place_rotation_deg` van en el marco de la **mesa**. La conversión al robot es `calibration.table_angle_to_robot_deg` (la mesa es un espejo del robot: el signo puede invertirse). Falta verificarlo con el robot. |

## 3. Formato de salida (contrato)

```json
{
  "number": 4,
  "arucos": [
    {"id": 0, "center_px": [412.5, 308.2]},
    {"id": 1, "center_px": [1502.1, 290.7]}
  ],
  "game": {
    "found": true,
    "side": "right",
    "robot_side": "left",
    "values": [6, 4],
    "place_robot_mm": [-349.3, 294.8, -169.6],
    "confidence": 0.98,
    "location": {
      "center_px": [1010, 830],
      "center_table_mm": [412.3, 188.0],
      "center_robot_mm": [-295.8, 294.5, -169.6],
      "angle_deg": 0.8
    }
  },
  "pool": {
    "found": true,
    "n_position": "up",
    "gripper_yaw_deg": 2.0,
    "place_rotation_deg": -91.2,
    "values": [4, 2],
    "confidence": 0.95,
    "location": {
      "center_px": [1190, 450],
      "center_table_mm": [305.0, 90.5],
      "center_robot_mm": [-188.9, 196.6, -169.6],
      "angle_deg": 92.0
    }
  },
  "message": null
}
```

`arucos` contiene los centros de los marcadores detectados en la captura original,
ordenados por ID. Incluye los IDs 0, 1, 2 y 3 que estén visibles; cada elemento
contiene `id` y `center_px`. Si no se detecta ninguno, se envía una lista vacía.

Cuando hay algo que avisar, `message` es un objeto en lugar de `null`:

```json
"message": {
  "text": "Number 4 not found in the game",
  "origin": "game"
}
```

- `text`: descripción legible del aviso.
- `origin` ∈ `game | pool | calibration | node`: de dónde viene el aviso. `calibration` cubre el caso de menos de 3 ArUco visibles (la consulta falla con error en vez de dar coordenadas dudosas). `node` no lo genera `run()`: lo pone `scripts/domino_node.py` cuando falla antes o durante la consulta (cámara, excepción en `run()`, número fuera de 0–6, nodo ocupado).

Estructura: dos bloques **simétricos**, `game` y `pool`. Cada uno tiene el mismo esqueleto:
- `found` (booleano): ¿se halló `N` en esa zona?
- campos propios de la zona **adentro del bloque**: `side`/`robot_side`/`place_robot_mm` en `game`; `n_position`/`gripper_yaw_deg`/`place_rotation_deg` en `pool`.
- `values`: la ficha encontrada (`[a, b]`).
- `confidence`: de 0 a 1, el mínimo de las confianzas de lectura de las dos mitades.
- `location`: mismo formato en ambos bloques (px, mesa, robot y ángulo de la ficha).

Notas:
- **Orden de `values` y sentido de `angle_deg`.** `angle_deg` (marco de la mesa: x a la derecha, y hacia abajo, positivo = horario; rango [0°, 360°)) es la dirección del vector que va del primer valor de `values` al segundo. En `game`, `values` va de izquierda a derecha (`[6, 4]` con `side: right`: el 4 está en la mitad derecha). En `pool`, va de arriba a abajo (`[4, 2]`: el 4 está arriba).
- `n_position` ∈ `up | down`. En una ficha doble (ej. 4|4) siempre es `up`.
- `gripper_yaw_deg` = giro de la pinza para **agarrar**: alinearse con el eje largo de la ficha. Es `angle_deg − 90°`, llevado a [-90°, 90°) por simetría de la pinza (0° con la ficha vertical).
- `place_rotation_deg` = giro de la ficha para **colocarla**: dejarla alineada con la cadena y con su `N` hacia ella. Cálculo:
  1. dirección hacia la mitad con `N` = `pool.location.angle_deg` si `n_position` es `down`, o ese ángulo + 180° si es `up`;
  2. dirección objetivo = `game.location.angle_deg` si `game.side` es `left` (la mitad con `N` debe quedar a la derecha, hacia la cadena), o ese ángulo + 180° si es `right`;
  3. `place_rotation_deg` = objetivo − dirección actual, llevado a [−180°, 180°).
  Con la ficha vertical y la cadena horizontal da exactamente ±90° (`up` + `left` = +90°; `up` + `right` = −90°; `down` + `left` = −90°; `down` + `right` = +90°).
- `place_robot_mm`: XYZ en el marco del robot del centro del hueco donde va la ficha nueva (ver decisión #19).
- Si hay varias fichas del pool con `N`, solo se reporta la **más cercana al robot**.

Casos sin resultado (los campos de la zona van en `null`):

| Caso | `game.found` | `pool.found` | `message` |
|------|--------------|--------------|-----------|
| `N` no está en los extremos del juego, pero sí en el pool (el pool se busca igual) | `false` | `true` | `{"text": "Number 4 not found in the game", "origin": "game"}` |
| `N` no está en los extremos del juego ni en el pool | `false` | `false` | `{"text": "Number 4 not found in the game", "origin": "game"}` |
| `N` en un extremo, pero no hay ficha con `N` en el pool | `true` | `false` | `{"text": "No tile with number 4 found in the pool", "origin": "pool"}` |
| Menos de 3 ArUco visibles (falla la calibración) | `null` | `null` | `{"text": "Fewer than 3 ArUco markers visible", "origin": "calibration"}` |
| Error del nodo (cámara, excepción en `run()`, N inválido, ocupado). Solo `domino_node` | `null` | `null` | `{"text": "Cámara de la mesa no disponible", "origin": "node"}` |
| Encontrado en ambas zonas | `true` | `true` | `null` |

Cuando `N` está en el juego pero no en el pool, el bloque `game` queda completo (incluido `place_robot_mm`) y todos los campos de `pool` van en `null`.

## 4. Pipeline técnico (todo clásico)

```
Captura (1 frame por consulta de N, robot en "home")
 └─► [A] Detección ArUco → homografía H (recalculada en cada captura) → imagen rectificada (cenital) + transformación mesa→robot
      └─► [B] Segmentación de fichas (implementado en `src/tiles.py`, ver §6c y `docs/tiles.md`)
            · gris + CLAHE + Otsu (fichas claras sobre fondo oscuro)
            · morfología: cierre (rellena la barra central y los puntos) + apertura (ruido) → contornos
            · filtro por área, solidez y relación de aspecto; se descartan los ArUco y lo que cae fuera de la zona segura
            · cv2.minAreaRect → centro, ángulo, tamaño; clasificación por proporción largo/corto:
              ficha suelta (1.4–3.2), par pegado (3.2–4.5), cadena (> 4.5), dos del pool pegadas (proporción baja y área de ~2 fichas)
            · cadena: se endereza como tira, se detectan las juntas entre fichas (mínimos del perfil de brillo) avanzando de izquierda a derecha; el nº de fichas se calcula en cada imagen
            · enderezar cada ficha (warpAffine) a un recorte canónico 2:1 (80×40 px)
            · dividir por la línea central real (columna oscura y uniforme en la franja 40–60 %) → mitad A / mitad B
      └─► [C] Conteo de puntos por mitad
            · dentro del recorte: umbral inverso (puntos negros sobre marfil)
            · SimpleBlobDetector o contornos + circularidad/área
            · quitar la barra central (no es punto: es alargada)
            · contar → 0..6
            · validar con patrón geométrico (rejilla 3×3 de posiciones válidas)
      └─► [D] Lógica de negocio
            · clasificar fichas en zona juego vs pool (dos regiones en coordenadas de mesa, por centro de la ficha)
            · ordenar fila de juego por eje X, identificar extremos
            · si N no está en un extremo → reportar y terminar
            · si está → lado, coordenadas; buscar en pool la ficha más cercana al robot con N
            · generar JSON + imagen con overlay de resultados (para depuración y demo)
```

### Herramientas permitidas (sugeridas)
`opencv-python` (incl. `cv2.aruco`, que es detección clásica, no una red), `numpy`, `scikit-image`, `scipy`, `matplotlib` para análisis.

## 5. División del trabajo

### Equipo de 4 personas

| Rol | Módulo | Entregables | Dificultad |
|-----|--------|-------------|-----------|
| **P1 – Geometría y calibración** | [A] | Detección ArUco, homografía, rectificación y funciones `px→mesa_mm` y **`mesa→robot`** con **calibración automática continua** (ver §6b). Calibración de la cámara (tablero de ajedrez) solo si se necesita quitar distorsión. Validación de error en mm contra medidas reales. | Alta |
| **P2 – Segmentación de fichas** | [B] | Detector de fichas robusto a iluminación/sombras. Salida: recorte enderezado + mitades + orientación. Asignar juego/pool por las regiones en coordenadas de mesa. | Media |
| **P3 – Lectura de puntos** | [C] | Contador de puntos 0–6 por mitad, manejo de ficha blanca, validación por patrón, rotación de 180° (¿cuál mitad es cuál?). Matriz de confusión. **Además:** determinar `up/down` del `N` y el ángulo/yaw de la ficha del pool (usa el eje largo de la ficha de P2), y **en qué extremo del juego está el `N`** (`left`/`right`, `src/game_side.py`). | Media-alta (es el núcleo de precisión) |
| **P4 – Lógica, integración y evaluación** | [D] + infra | Repo, CLI (`N` → captura → JSON), overlay de resultados, formato JSON, lógica del pool y de `place_robot_mm` (el lado izq/der de los extremos del juego lo da P3, `src/game_side.py`), dataset etiquetado a mano, métricas, demo y reporte. (La integración con el UR queda para después, ver §6b.) **Además:** PoC con red neuronal (ver §7). | Media-alta |

> Los módulos A, B y C son independientes si se acuerdan las interfaces desde el día 1 (§6), así nadie bloquea a nadie.

## 6. Interfaces entre módulos (acordar ya)

```python
# A → todos
rectify(frame) -> (warped_img, H)                     # P1
px_to_table_mm(pt_px, H) -> (x_mm, y_mm)              # P1
table_to_robot(pt_mm) -> (x, y, z)                    # P1 (calibración automática)

# B
detect_tiles(img, safe_zone=None) -> list[Tile]       # P2
# Tile: contour, center_px, angle_deg, size_px=(corto, largo), crop (80x40, 2:1), halves=(crop_a, crop_b), reliable (False en la cadena)

# C
read_half(crop_half) -> int  # 0..6, con confianza     # P3

# D
run(frame, N) -> Report (JSON del §3)                 # P4
```

### 6b. Preparación para el robot UR

1. **Calibración mesa→robot, automática** (P1): los ArUco están fijos en la mesa, así que **una sola vez** se mide la posición de cada uno en el marco base del UR (con el TCP en freedrive, ≥ 3–4 marcadores) y se guarda en un archivo de configuración. Después, en **cada captura**, el sistema detecta los ArUco, recalcula la homografía imagen→mesa y la transformación mesa→robot (`cv2.findHomography` / Kabsch). Así, si la cámara se mueve, la calibración se corrige sola, sin intervención. Se reporta el error de reproyección de los marcadores y se avisa si supera un umbral.
2. **Altura Z**: constante medida a mano (altura de la mesa + mitad del grosor de la ficha), configurable.
3. **Orientación de pinza y de ficha** (P3): del ángulo de la ficha en el plano de la mesa se obtiene `gripper_yaw_deg` en [-90°, 90°) para agarrarla; con `n_position` (arriba/abajo), el lado del juego y el ángulo de la cadena se obtiene `place_rotation_deg` (cerca de ±90°) para colocarla con el `N` hacia la cadena (§3).
4. **Comunicación con el UR: fuera de alcance por ahora.** Visión solo entrega el JSON del §3. Más adelante se publicará en un topic (ROS); al integrarlo, acordar unidades (mm vs m, grados vs radianes) y convención de ejes.
5. **Captura segura**: el brazo puede tapar los ArUco y las fichas. El robot espera en una **pose "home"** fuera de la vista de la cámara, y solo se captura con el robot quieto. Si hay < 3 ArUco visibles, la consulta falla con un error claro (en lugar de dar coordenadas dudosas).

### 6c. Estado de P2 – segmentación de fichas

Detalle completo, con cómo probarlo, en [`docs/tiles.md`](docs/tiles.md). Código en `src/tiles.py`; depuración con `python scripts/debug_tiles.py` (recortes en `output/debug_crops/`).

**Entrada.** `detect_tiles` trabaja sobre la imagen que devuelve `calibration.rectify(scene)[0]` (P1), no sobre la foto de la cámara: se corrige la lente (`config/camera-1920x1080.yaml`), se detectan los 3 ArUco, se aplica la homografía al plano de la cara superior de las fichas (`RECTIFY_HEIGHT_MM`, 9 mm) y se remapea a 1448×990 px (mesa de 680×465 mm a 2.13 px/mm). En esa imagen una ficha mide ~51×103 px y `x_mm = x_px / 2.13`. Ojo: `rectify()` devuelve una tupla `(imagen, H)`.

**Qué entrega a P3 y P4.**
- `Tile.crop` (80×40, largo en horizontal) y `Tile.halves = (A, B)`, cortadas por la línea divisoria.
- A/B depende del sentido del recorte, no del orden de la ficha. En la cadena el recorte puede salir girado 180° (el ángulo del eje es ~177°); P3 no debe asumir que A es la izquierda.
- `Tile.reliable`: `True` en el pool, `False` en la cadena (segmentación pendiente de validar). P4 debe tratarla con cautela.
- `center_px`, `angle_deg` y `size_px` para localización y orientación de pinza (P3/P4).

**Cadena.** Las juntas entre fichas y la línea del centro de cada ficha se parecen mucho en el perfil de brillo, por eso fallaron los métodos que partían la cadena en trozos iguales o buscaban todos los valles. La solución: estimar el largo de ficha de la propia imagen (autocorrelación del perfil; nominal 103 px), y buscar cada junta un largo de ficha después de la anterior, empezando por un extremo. Así se sigue la curvatura y la perspectiva, no se confunde la línea del centro con una junta, y el número de fichas sale del recorrido (no está fijo en 10).

**Resultados** (sobre `assets/scene.png`): 20 fichas, 10 pool + 10 cadena. Línea divisoria al 49–51 % en la cadena y al 40–46 % en el pool (las mitades salen completas, pero la línea queda algo a la izquierda del centro). Prueba de recuento borrando fichas de la imagen real: de 1 a 10 fichas en la cadena (desde la derecha, desde la izquierda y dejando las del centro), escala ×0.85 a ×1.15 y giro de −12° a 20°: número correcto en 66 de 66 casos, con divisiones entre 46 y 54 %.

**Pendiente / límites.**
- Solo se probaron cadenas únicas, rectas o ligeramente curvas; una cadena con giro de 90° (dos tramos) no está cubierta.
- Las pruebas borran fichas de una misma imagen; faltan fotos reales con menos fichas.
- P1: `calibration.rectify()` sobre `assets/scene.png` avisa de un error de reproyección ArUco de 18.6 px (máximo 3.0). La segmentación no depende de ello para esta imagen, pero conviene revisar `ARUCO_TABLE_MM` y `ARUCO_SIZE_MM`.
- Ajustar la división del pool hacia el 50 %.

### 6d. Estado de P3 – lectura de puntos y orientación

Detalle completo, con cómo correrlo y qué le toca a P4, en [`docs/pips.md`](docs/pips.md). Código en `src/pips.py` y `src/game_side.py`; evaluación con `python -m scripts.eval_pips`.

**Hecho.**
- `read_half(mitad) -> (valor 0..6, confianza)`: umbral relativo al brillo del marfil de la mitad, contornos, y filtros por área (relativa al tamaño de la mitad), borde, alargamiento y llenado. **40 de 40 mitades correctas** en `assets/scene.png` (etiquetas en `data/labels.json`), aunque los parámetros se ajustaron sobre esas mismas mitades.
- Robustez medida con alteraciones sintéticas (`scripts/robust_pips.py`): aguanta brillo x0.3 a x1.5, ruido hasta sigma 40, desenfoque hasta 7, sombra hasta 0.5, tamaño x0.7 a x2.0 y giro hasta ±8°. La inclinación real de las filas de puntos en los recortes de la escena es de 1.3° (mediana) a 3.6° (máximo).
- Orientación del pool: `n_position`, `gripper_yaw_deg`, `place_rotation_deg` y `angulo_arriba_abajo`. En el pool, la mitad A es la de arriba (más cerca del robot).
- Lado del juego: `game_side.lado_del_juego` mira solo los dos extremos de la cadena. En la cadena, la mitad A es la derecha cuando `cos θ < 0`.
- Los ángulos van en el marco de la mesa (decisión #21).

**Pendiente / límites.**
- Validar la ficha blanca (0): hoy un recorte vacío también daría 0. Se deja para cuando las pruebas con fotos reales lo hagan necesario (P2 solo entrega fichas detectadas, no mesa vacía).
- Una sola escena: faltan fotos con otras fichas y otra luz. Las etiquetas dependen del orden de `detect_tiles`.
- Sombras fuertes (rampa hasta 0.3) y giros de 10° o más rompen la lectura.
- El signo de los ángulos para el robot y `PLACE_GAP_MM` (provisional, 5 mm) se verifican con el UR.

Estructura sugerida del repo:

```
proyecto/
├── PLAN.md
├── data/            # imágenes/videos + labels.json (ground truth)
├── src/
│   ├── calibration.py   # P1
│   ├── tiles.py         # P2
│   ├── pips.py          # P3
│   ├── game_side.py     # P3 (lado del juego donde está el N)
│   ├── logic.py         # P4
│   └── main.py          # P4
├── notebooks/       # experimentos
└── poc_nn/          # solo pruebas de concepto con redes
```

## 7. ¿Y si queremos hacerlo también con redes neuronales?

Sí hay espacio, pero **como comparación, no como entrega principal**. Propuesta (a cargo de P4, o de quien termine primero):

- Detector tipo YOLO (fichas + valor de cada mitad) con un dataset propio de ~100–200 imágenes.
- Comparar contra el método clásico: precisión por mitad, tiempo de respuesta, robustez a luz.
- Esto da una sección fuerte en el reporte ("clásico vs NN") sin romper la regla.

Las **pruebas de concepto rápidas** (ej. MediaPipe, YOLO preentrenado) también sirven para validar ideas antes de implementarlas a mano, y sirven como "ground truth auxiliar" para etiquetar datos.

## 8. Fases y checkpoints

| Fase | Objetivo | Hecho cuando… |
|------|----------|----------------|
| **0. Setup** | Repo, entorno, capturar dataset (fotos/video con distintas luces y posiciones de fichas) y etiquetarlo | Existe `data/labels.json` con ≥ 20 escenas |
| **1. Módulos aislados** | A, B y C funcionando por separado sobre imágenes estáticas | Cada módulo produce la salida esperada sobre las imágenes del dataset |
| **2. Integración** | `run(frame, N)` end-to-end sobre imágenes | Reporta correctamente en todo el dataset estático |
| **3. Captura por consulta** | Flujo completo: llega `N` → se captura un frame → JSON + overlay en ≲ 2 s, con calibración automática en cada captura | Demo estable (opcional: votación sobre 3–5 frames tomados en la misma consulta) |
| **4. Evaluación y reporte** | Métricas, errores en mm, comparación con NN (opcional), informe, demo | Entregables listos |

## 9. Métricas de evaluación

- **Detección de fichas**: recall/precisión (¿se detectaron las 20?).
- **Lectura de mitades**: accuracy y matriz de confusión 0–6.
- **Decisión** ("¿está N en el extremo?", "¿en el pool?"): accuracy sobre todas las N∈0..6 por escena.
- **Localización**: error medio en px y mm (medir con regla / posiciones conocidas respecto a los ArUco), incluido el error en el marco del robot (¿llega la pinza a la ficha?).
- **Lado y orientación**: accuracy de `left/right` y de `up/down`; error angular del yaw en grados.
- **Calibración automática**: error de reproyección de los ArUco y error del marco robot tras mover la cámara a propósito.
- **Prueba de punta a punta** con el UR (cuando se integre): % de fichas tomadas con éxito.
- **Rendimiento**: tiempo de respuesta por consulta (objetivo ≲ 2 s).

## 10. Riesgos y mitigaciones

| Riesgo | Mitigación |
|--------|-----------|
| Brillos/sombras sobre las fichas rompen el umbral | Umbral adaptativo, canal V/L, ecualización local (CLAHE); fijar exposición de la cámara |
| Confundir la barra central con un punto | Filtrar por circularidad/área; excluir banda central |
| Fichas muy juntas en la fila se fusionan en un solo contorno | Implementado en P2 (§6c): se endereza la cadena y se siguen las juntas entre fichas de izquierda a derecha, con el largo de ficha estimado de la propia imagen. Se probó la transformada de distancia y la partición en trozos iguales: no resolvían el corte de mitades |
| Ficha blanca (0) vs. ficha mal segmentada | Validar que el recorte tenga estructura de ficha antes de decir "0" |
| Ambigüedad 180° (¿cuál mitad es izquierda?) | Definir convención en la imagen rectificada (izq→der, arriba→abajo) |
| Izquierda/derecha invertida entre cámara y robot | Reportar `side` (cámara) y `robot_side`; probar con una ficha de referencia |
| Error de calibración cámara→robot hace que la pinza falle la ficha | Validar tocando puntos de prueba; tolerancia de la pinza vs error en mm; calibración automática en cada captura con umbral de error de reproyección |
| Ficha del pool girada (no perfectamente vertical) | Usar ángulo de `minAreaRect` y reportar `gripper_yaw_deg`; no asumir vertical |
| Error de ubicación en mm | Tamaño real de los ArUco medido con precisión; promediar varios frames de la misma consulta |
| ArUco ocluido por el brazo robótico | Robot en "home" al capturar; exigir ≥ 3 marcadores visibles, o fallar con un mensaje claro |
| Lectura inestable entre frames | Votación sobre 3–5 frames tomados en la misma consulta |

## 11. Entregables finales

1. Código funcional (CLI: `N` → captura → JSON + imagen con overlay) y demo.
2. Dataset etiquetado + script de evaluación.
3. Informe: método, resultados, errores, (opcional) comparación clásico vs NN.
4. Video de demostración.

## 12. Próximos pasos inmediatos

1. Asignar los 4 roles (P1–P4).
2. ~~Confirmar los supuestos~~ → ya resueltos en la §2 ("Decisiones tomadas").
3. Medir el tamaño real de los ArUco y de una ficha (mm), anotar los IDs de cada marcador y **medir la posición de cada ArUco en el marco del robot** (una sola vez, para la calibración automática).
4. Medir la altura Z de las fichas y definir las dos regiones (juego y pool) en coordenadas de mesa.
5. Capturar el dataset inicial con variaciones de luz y de acomodo de fichas.
6. P1–P3 arrancan en paralelo con las interfaces del §6; P4 monta el repo y el dataset.
