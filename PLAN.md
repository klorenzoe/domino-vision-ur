# Proyecto Final de Visión – Buscador de números en dominó

> Restricción: el sistema final usa **solo visión clásica** (OpenCV, NumPy). **Sin redes neuronales** en la ruta principal. YOLO solo existe como alternativa opcional de comparación (§7): `--vision nn` en el CLI y `--yolo` en el nodo, con el mismo contrato.
>
> El pipeline y el contrato son los de `tile-vision` de [domino-robot-system](https://github.com/JorgeAVargasC/domino-robot-system): un solo formato de respuesta para visión y robot ([contract/topics.md](contract/topics.md)).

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

**Entrada:** un número `N` (0–6), en `/domino/request` (`Int8`).

**Aplicación:** el resultado lo consume el controlador de un **robot UR** (`/domino/report`), que lo usa para recoger y colocar la ficha (ver "Contexto robot" abajo).

| Paso | Descripción | Salida |
|------|-------------|--------|
| 1 | Detectar fichas en las zonas de juego y pool y leer sus dos mitades (valor 0–6 de cada una) | fichas `(A, B, posición, eje)` por zona |
| 2 | **Juego vacío** → la ficha va a `GAME_START_ROBOT_MM` | `side: "center"` |
| 3 | **Juego con fichas** → revisar si `N` está en la mitad **exterior** de alguno de los dos **extremos** de la fila; si está en los dos, gana el lugar más cercano al robot | `side` (`left` / `right`), lugar de la ficha nueva (`place`) |
| 4 | Si no está (o el lugar queda fuera de alcance) → no hay movimiento: `found: false` y el motivo en `message`. El pool no se busca | mensaje |
| 5 | En el **pool**, buscar fichas con `N` en cualquiera de sus mitades; se elige **la más cercana al robot** que sea alcanzable y tenga espacio para la pinza | una ficha o *"no se encuentra"* |
| 6 | Para esa ficha, reportar dónde recogerla (`pick`: centro, `yaw` de la mitad con `N`, `grasp` `across`/`along`, apertura) y dónde dejarla (`place`: centro del hueco, `yaw` que debe tener la mitad con `N`, apertura al soltar) | `tile`, `pick`, `place` |

### Contexto robot (UR)

El sistema alimenta a un **brazo UR** montado en el borde superior de la mesa (se ve arriba en la imagen). Por eso, además de detectar, el sistema entrega lo que el robot necesita para actuar:

- **Zona de juego:** `side` (`left` / `right` / `center`) y **dónde dejar la ficha nueva** (`place`). Solo importan las fichas de los dos extremos: las del medio ya están jugadas y se ignoran.
- **Pool:** dónde recoger la ficha (`pick`) y con qué agarre y apertura de pinza, sin tocar a las vecinas (`src/gripper.py`).
- **Marco base del robot:** `pick` y `place` van en m y rad en el marco `world` (= `base_link`). `z` no viaja: la altura de agarre es una constante del robot.
- **Alcance:** la visión publica `/domino/report` por rosbridge (`scripts/domino_node.py`); mover el UR es del controlador del robot.

> ⚠️ **Convención de ejes (crítico):** el robot está arriba de la imagen mirando hacia la mesa, así que su izquierda/derecha está **invertida** respecto a la de la cámara. Se define una sola convención:
> - El marco **mesa** (interno de `calibration.py`) es el robot reflejado en x, `(-x, y)`, para que se vea como la imagen. `side` va **visto desde la cámara**.
> - `A` es la mitad de arriba en el pool (**arriba = lado más cercano al robot**) y la izquierda en el juego. Si la ficha está girada, se usa el eje largo de la ficha, no el eje de píxeles.

### Decisiones tomadas por el equipo

| # | Tema | Decisión |
|---|------|----------|
| 1 | Extremos | Solo los 2 extremos de la fila: mitad izquierda de la ficha más a la izquierda y mitad derecha de la ficha más a la derecha. |
| 2 | Coincidencia en pool | Una ficha coincide si **cualquiera** de sus dos mitades vale `N`. |
| 3 | Fichas dobles (ej. 4\|4) | Una doble con `N` cuenta como la mitad de arriba: `pick.yaw` apunta arriba. |
| 4 | Varias coincidencias en pool | Se reporta **solo una**: la más cercana al robot. |
| 5 | `N` no está en el juego | No hay movimiento: `found: false` y `message` lo avisa. El pool no se busca (como en el repo del robot; el contrato no tiene dónde dejar la ficha). |
| 6 | Izquierda/derecha | `side` va visto desde la cámara (`left`, `right` o `center` con el juego vacío). |
| 7 | Arriba/abajo (pool) | Arriba = lado más cercano al robot; abajo = más lejano. |
| 8 | Giro de pinza | `pick.yaw` = dirección de la mitad con `N`, rad en [−π, π) (la pinza es simétrica: se elige `across` o `along` según el espacio libre). |
| 9 | Ubicación exacta | `pick` y `place` en m, marco `world` del robot. **No** se entrega XYZ en marco de cámara ni píxeles. |
| 10 | Altura Z | No viaja en el contrato: la altura de agarre es una constante del robot (`robot/core/poses.py`). |
| 11 | Calibración mesa→robot | **Automática**: al inicio y de forma continua, usando los ArUco; se reajusta sola si la cámara se mueve. |
| 12 | Captura | Robot en pose "home" fuera de vista; solo se procesa con el robot quieto. |
| 13 | Comunicación con UR | `/domino/request` y `/domino/report` por rosbridge (`scripts/domino_node.py`); contrato en `contract/topics.md`. |
| 14 | Zonas juego/pool | Dos regiones fijas en coordenadas de la mesa; cada ficha se asigna por su centro. |
| 15 | "Tiempo real" | **Una captura por consulta**: llega `N`, se toma un frame y se responde en ≲ 2 s. No hay video continuo. |
| 16 | `N` en los dos extremos del juego | Gana el lugar más cercano al robot (antes: `left` por defecto). |
| 17 | Solo importan los extremos del juego | Las demás fichas de la cadena se ignoran: ya están jugadas y no afectan la respuesta. |
| 18 | Giro de colocación | `place.yaw`: dirección que debe tener la mitad con `N` al soltar la ficha (hacia la fila), rad en [−π, π), en el marco del robot. |
| 19 | Lugar de colocación | `place.x`, `place.y`: centro del hueco donde va la ficha nueva = centro de la ficha del extremo + (largo de ficha + holgura) hacia afuera, siguiendo el eje de la fila. La holgura (`PLACE_GAP_MM`, 10 mm; crece a la derecha de la cámara con `PLACE_GAP_GROWTH_MM`) se ajusta probando con el robot. Con el agarre `along`, la holgura sube para que entre un dedo. Lo calcula `game_side` (P3). |
| 20 | Alcance y pinza | Solo se eligen fichas y lugares entre `REACH_MIN_MM` y `REACH_MAX_MM` de la base, y con espacio libre para los dedos de la RG2 (`src/gripper.py`). |
| 21 | Marco de los ángulos | Los `yaw` van en rad en el marco del **robot** (`calibration.table_angle_to_robot`: la mesa es un espejo del robot en x). Falta verificarlos con el robot. |

## 3. Formato de salida (contrato)

El contrato es el de `/domino/report` del repo del robot; el detalle de cada campo y la lista de mensajes están en [contract/topics.md](contract/topics.md) (copia). Ejemplo (juego vacío, número 5, foto `assets/20261211-171954-n5.jpg`):

```json
{
  "number": 5,
  "found": true,
  "tile": [5, 5],
  "side": "center",
  "pick":  {"x": -0.1831, "y": 0.1806, "yaw": -1.5958, "grasp": "across", "open_mm": 44.1},
  "place": {"x": -0.16, "y": 0.32, "yaw": 3.1416, "release_mm": 40.1},
  "aruco_error_mm": 1.8,
  "message": null
}
```

- `found`: `true` si hay movimiento (`N` en un extremo del juego, o juego vacío, y una ficha con `N` alcanzable y con espacio para la pinza).
- `tile`: valores `[A, B]` de la ficha del pool; `A` es la mitad de arriba.
- `side`: dónde se coloca, visto desde la cámara: `left`, `right` o `center` (juego vacío).
- `pick.x`, `pick.y`: centro de la ficha a recoger, en m, marco `world` (= `base_link`). `pick.yaw`: dirección de la mitad con `N` ahora (rad en [−π, π)). `pick.grasp`: `across` (dedos en los lados largos) o `along` (en los extremos cortos). `pick.open_mm`: apertura de la pinza antes de bajar, sin tocar a las vecinas.
- `place.x`, `place.y`, `place.yaw`: centro del hueco y dirección que debe tener la mitad con `N` al soltarla. `place.release_mm`: apertura al soltar.
- `aruco_error_mm`: error RMS de los ArUco; por encima de ~5 mm hay que recalibrar.
- `message`: `null` si hay movimiento; si no, el motivo en inglés.

Casos sin movimiento (`found: false`, `pick` y `place` en `null`; `place` puede venir si el juego sí tiene el número pero el pool no):

| Caso | `message` |
|------|-----------|
| Faltan ArUco | `Only ArUco [...] visible, need 2 of [0, 1, 2]` |
| `N` fuera de 0–6 | `Invalid number N (must be 0-6)` |
| `N` no está en un extremo del juego | `Number N not found at the ends of the game` |
| El lugar de la ficha nueva queda fuera de alcance | `Number N is at an end of the game the robot cannot reach` |
| Hay manchas claras en la zona de juego pero no se leen fichas | `Game row not recognized (tiles touching or out of the zone?)` |
| `N` en un extremo, pero no hay ficha con `N` en el pool | `No tile with number N in the pool` |
| Las fichas con `N` del pool están fuera de alcance | `The tiles with number N in the pool are out of the robot's reach` |
| Ninguna ficha con `N` tiene espacio para la pinza | `No tile with number N in the pool has room for the gripper` |
| Foto no disponible (solo el nodo) | `Table camera not available` |

Notas:
- Si hay varias fichas del pool con `N`, solo se reporta la **más cercana al robot** (distancia al eje de la base) que sea alcanzable y quepa la pinza.
- `z` no viaja: la mesa es plana y la altura de agarre es una constante del robot.

## 4. Pipeline técnico (todo clásico)

```
Captura (1 frame por consulta de N, robot en "home")
 └─► [A] calibration.locate_table: ArUco en la foto original → homografía (px sin distorsión → mm de mesa) + pose de la cámara + error en mm
      └─► calibration.warp_zone: vista cenital del juego y del pool a 3 px/mm, punto a punto con el modelo de la lente
            └─► [B] Segmentación de fichas (`src/tiles.py`, ver `docs/tiles.md`)
                  · gris + Otsu por zona (solo mesa oscura y fichas marfil; sin CLAHE)
                  · morfología: cierre (rellena la barra central y los puntos) + apertura (ruido) → contornos
                  · contorno del tamaño de una ficha, o de n fichas punta con punta → cajas
                  · fichas pegadas (en L, T o de lado): costura en la máscara cruda → esquina interior → watershed
                  · enderezar cada ficha, ubicar la barra central (fila más oscura)
                  └─► [C] Conteo de puntos por mitad (`src/pips.py`)
                        · umbral relativo al brillo del marfil de la mitad, contornos redondos de tamaño de punto
                        · se descartan manchas que tocan el lado y alargadas (restos de la barra)
                        └─► [D] Lógica de negocio (`src/logic.py`, `src/game_side.py`, `src/gripper.py`)
                              · juego vacío → `GAME_START_ROBOT_MM`; con fichas → ¿N en la mitad exterior de un extremo? → lugar de la ficha nueva
                              · si no → `found: false` y `message` (no se busca en el pool)
                              · pool: ficha con N más cercana a la base, alcanzable y con espacio para la pinza
                              · generar el JSON del contrato (+ imagen de depuración con `--debug`)
```

### Herramientas permitidas (sugeridas)
`opencv-python` (incl. `cv2.aruco`, que es detección clásica, no una red) y `numpy`.

## 5. División del trabajo

### Equipo de 4 personas

| Rol | Módulo | Entregables | Dificultad |
|-----|--------|-------------|-----------|
| **P1 – Geometría y calibración** | [A] | `src/calibration.py`: detección de ArUco, homografía, vista cenital de cada zona y funciones mesa ↔ robot con **calibración automática en cada foto** (ver §6b). Calibración del lente con el tablero (`scripts/calibrate_camera.py`). Error en mm contra medidas reales (`aruco_error_mm`). | Alta |
| **P2 – Segmentación de fichas** | [B] | `src/tiles.py`: detector de fichas robusto a luz/sombras y a fichas pegadas. Salida: caja, eje y mitades enderezadas de cada ficha de una zona. | Media |
| **P3 – Lectura de puntos** | [C] | `src/pips.py`: contador de puntos 0–6 por mitad. `src/game_side.py`: extremos del juego, en qué lado está `N` y dónde colocar la ficha nueva. Matriz de confusión (`scripts/eval_pips.py`). | Media-alta (es el núcleo de precisión) |
| **P4 – Lógica, integración y evaluación** | [D] + infra | `src/logic.py` (`pick` y `place` del contrato, pool más cercano alcanzable), `src/gripper.py` (espacio de la pinza), CLI (`src/main.py`), nodo ROS (`scripts/domino_node.py`), imagen de depuración, dataset etiquetado a mano, métricas, demo y reporte. **Además:** PoC con red neuronal (ver §7). | Media-alta |

> Los módulos A, B y C son independientes si se acuerdan las interfaces desde el día 1 (§6), así nadie bloquea a nadie.

## 6. Interfaces entre módulos (acordar ya)

```python
# A → todos (P1, src/calibration.py)
locate_table(frame) -> TableView                      # homografía, pose de la cámara, error en mm; CalibrationError si faltan ArUco
warp_zone(frame, view, zone_robot) -> img             # vista cenital de una zona, 3 px/mm
zone_px_to_table(pt, view, zone_robot) -> (x, y)      # px de la vista → mm de mesa (corrige el paralaje de la altura de la ficha)
table_to_robot(pt_mm) -> (x, y)                       # mesa → marco robot (reflejo en x)

# B (P2, src/tiles.py)
detect(view_img, hint) -> list[Tile]                  # hint: tiles.RIGHT (juego) o tiles.DOWN (pool)
# Tile: center_px, axis (A → B), box (4 esquinas), values=(A, B), ok (False si una mitad tiene más de 6 puntos)

# C (P3, src/pips.py y src/game_side.py)
count_pips(half) -> int                               # 0..6 (más de 6 = lectura dudosa)
lado_del_juego(fichas_juego, N, view) -> (Placement | None, motivo | None)

# D (P4, src/logic.py)
run(frame, N, tile_detector=None, debug=None) -> dict # JSON del §3
```

### 6b. Preparación para el robot UR

1. **Calibración mesa→robot, automática** (P1): los ArUco están fijos en la mesa, así que **una sola vez** se mide la posición de cada uno en el marco base del UR (con el TCP en freedrive, corrigiendo la inclinación de la herramienta) y se guarda en `config.ARUCO_ROBOT_MM` (medido el 2026-12-10). Después, en **cada captura**, el sistema detecta los ArUco, recalcula la homografía imagen→mesa y la pose de la cámara. Así, si la cámara se mueve, la calibración se corrige sola. Se reporta el error de los marcadores en `aruco_error_mm`.
2. **Altura Z**: no viaja; es una constante del robot.
3. **Orientación de pinza y de ficha**: `pick.yaw` es la dirección de la mitad con `N` y `place.yaw` la que debe tener al soltarla; `grasp` (`across`/`along`) y las aperturas salen del espacio libre alrededor de la ficha (`src/gripper.py`).
4. **Comunicación con el UR**: `scripts/domino_node.py` escucha `/domino/request` y publica `/domino/report` por rosbridge (puerto 9090); formato en `contract/topics.md`.
5. **Captura segura**: el brazo puede tapar los ArUco y las fichas. El robot espera en una **pose "home"** fuera de la vista de la cámara, y solo se captura con el robot quieto. Si hay < 2 ArUco visibles, la consulta falla con un mensaje claro (en lugar de dar coordenadas dudosas).

### 6c. Estado de P2 – segmentación de fichas

Detalle completo, con cómo probarlo, en [`docs/tiles.md`](docs/tiles.md). Código en `src/tiles.py`; depuración con `python -m scripts.debug_tiles` (vistas, máscaras y mitades en `output/`).

**Entrada.** `tiles.detect(view_img, hint)` trabaja sobre la vista cenital de **una zona** (`calibration.warp_zone`, P1; 3 px/mm), no sobre la foto de la cámara ni sobre la mesa completa: con las zonas solo hay mesa oscura y fichas, y los papeles de los ArUco no entran al umbral de Otsu. `hint` dice hacia dónde apunta A → B: `tiles.RIGHT` en el juego, `tiles.DOWN` en el pool.

**Qué entrega a P3 y P4.**
- `Tile.center_px`, `axis` (A → B), `box` (4 esquinas) y `values = (A, B)`, ya leídos con `pips.count_pips`.
- `Tile.ok = False` si una mitad muestra más de 6 puntos: `logic.py` descarta esas fichas.
- `tile_from_box` / `tile_halves` permiten leer fichas a partir de cajas de otro detector (YOLO) y obtener las mitades para evaluar.

**Fichas pegadas.** Una mancha que no es una ficha ni una fila se separa en cascada: costura en la máscara cruda (antes del cierre), corte desde la esquina interior (L o T) y watershed desde el núcleo de cada ficha.

**Resultados.** `tests/test_logic.py` lee bien todas las fichas de `assets/testlab1.jpg` (fila de 7 y pool de 3), `assets/20261211-171954-n5.jpg` (pool de 4) y las dos fichas pegadas en L de `assets/lab-2026-12-10.jpg`. Los números de la versión anterior (cadena por perfil de brillo, 66/66 casos) se midieron sobre `scene.png`, una escena de otro montaje que ya no está en el repo.

**Pendiente / límites.**
- Una fila de juego con giro de 90° (dos tramos) no está cubierta.
- Faltan fotos con otra luz y otros acomodos.

### 6d. Estado de P3 – lectura de puntos y lado del juego

Detalle completo, con cómo correrlo, en [`docs/pips.md`](docs/pips.md). Código en `src/pips.py` y `src/game_side.py`; evaluación con `python -m scripts.eval_pips`.

**Hecho.**
- `pips.count_pips(mitad) -> int`: umbral relativo al brillo del marfil de la mitad, contornos, y filtros por área (relativa al ancho), lado y alargamiento. **28 de 28 mitades correctas** en `assets/testlab1.jpg` y `assets/20261211-171954-n5.jpg` (etiquetas en `data/labels.json`).
- Robustez medida con alteraciones sintéticas (`scripts/robust_pips.py`): sin errores con brillo x0.3 a x1.5, tamaño x0.5 a x2.0, ruido hasta sigma 30 y desenfoque hasta 9; falla con sombra fuerte, contraste muy bajo y giros de 10° o más.
- Lado del juego: `game_side.lado_del_juego` mira solo los dos extremos de la fila y calcula el lugar de la ficha nueva (`PLACE_GAP_MM`, alcance del robot).

**Pendiente / límites.**
- Validar la ficha blanca (0): hoy un recorte vacío también daría 0. Se deja para cuando las pruebas con fotos reales lo hagan necesario (P2 solo entrega fichas detectadas, no mesa vacía).
- Pocas fotos: faltan otras fichas, otra luz y otro acomodo. Las etiquetas van de izquierda a derecha en cada zona.
- El signo de los `yaw` para el robot y `PLACE_GAP_MM` se verifican con el UR.

Estructura del repo:

```
proyecto/
├── PLAN.md
├── contract/        # topics.md / topics.py: contrato con el robot (copia del repo del robot)
├── data/            # labels.json (ground truth)
├── src/
│   ├── calibration.py   # P1
│   ├── tiles.py         # P2
│   ├── pips.py          # P3
│   ├── game_side.py     # P3 (extremos del juego y lugar de la ficha nueva)
│   ├── gripper.py       # P4 (espacio para los dedos de la RG2)
│   ├── logic.py         # P4
│   ├── neural_tiles.py  # P4 (detector YOLO opcional)
│   └── main.py          # P4
├── scripts/         # nodo ROS, depuración, evaluación, cámara y calibración del lente
├── tests/
├── notebooks/       # experimentos
└── poc_nn/          # solo pruebas de concepto con redes
```

## 7. ¿Y si queremos hacerlo también con redes neuronales?

Sí hay espacio, pero **como comparación, no como entrega principal**. `poc_nn/` entrena YOLO-seg de una clase `domino`; `src/neural_tiles.py` proyecta sus máscaras a las vistas cenitales de cada zona y `tiles.py` lee los puntos, así que la respuesta tiene el mismo contrato: `python -m src.main --vision nn --weights ...` o `scripts/domino_node.py --yolo`. Propuesta (a cargo de P4, o de quien termine primero):

- Detector tipo YOLO con un dataset propio de ~100–200 imágenes.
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
| Fichas muy juntas en la fila (o en L/T) se fusionan en un solo contorno | Implementado en P2 (§6c): costura en la máscara cruda, corte desde la esquina interior y watershed, en cascada |
| Ficha blanca (0) vs. ficha mal segmentada | Validar que el recorte tenga estructura de ficha antes de decir "0" |
| Ambigüedad 180° (¿cuál mitad es izquierda?) | Definir convención en la imagen rectificada (izq→der, arriba→abajo) |
| Izquierda/derecha invertida entre cámara y robot | Reportar `side` (cámara) y `robot_side`; probar con una ficha de referencia |
| Error de calibración cámara→robot hace que la pinza falle la ficha | Validar tocando puntos de prueba; tolerancia de la pinza vs error en mm; calibración automática en cada captura con umbral de error de reproyección |
| Ficha del pool girada (no perfectamente vertical) | Se usa el eje de la ficha (`Tile.axis`) y `pick.yaw`; no se asume vertical |
| Error de ubicación en mm | Tamaño real de los ArUco medido con precisión; promediar varios frames de la misma consulta |
| ArUco ocluido por el brazo robótico | Robot en "home" al capturar; exigir ≥ 2 marcadores visibles (`MIN_ARUCO_VISIBLE`), o fallar con un mensaje claro |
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
