# Lectura de puntos y orientación (P3)

Cuenta los puntos de cada mitad de ficha (0 a 6) y calcula lo que el robot necesita saber de la orientación de las fichas. Solo visión clásica: umbral y contornos, sin redes neuronales. Código: [`src/pips.py`](../src/pips.py) y [`src/game_side.py`](../src/game_side.py).

## TL;DR

```bash
# desde la raíz del repo; necesita Python >= 3.10 (el código usa la sintaxis X | Y)
python -m scripts.eval_pips             # exactitud y matriz de confusión contra data/labels.json
python -m scripts.eval_pips --guardar   # además guarda evidencia en output/debug_pips/
python -m scripts.robust_pips           # robustez: aplica alteraciones y mide cuánto aguanta
python -m scripts.test_orientation      # pruebas de n_position, yaw y place_rotation_deg
python -m scripts.test_game_side        # pruebas del lado del juego
```

```python
import cv2
from src import calibration, tiles, pips

rect = calibration.rectify(cv2.imread("assets/scene.png"))[0]   # (imagen, H): usar [0]
for ficha in tiles.detect_tiles(rect):
    valor_a, confianza_a = pips.read_half(ficha.halves[0])
    valor_b, confianza_b = pips.read_half(ficha.halves[1])
```

## Qué hay en cada módulo

| Función | Para qué sirve |
|---|---|
| `pips.read_half(mitad)` | Cuenta los puntos de una mitad. Devuelve `(valor 0..6, confianza 0..1)` |
| `pips.n_position(a, b, n, angle_deg)` | Dice si el `N` está arriba (`"up"`) o abajo (`"down"`) de una ficha del pool, o `None` si no está |
| `pips.gripper_yaw_deg(angle_deg)` | Giro de la pinza para **agarrar** la ficha, en [-90°, 90°) |
| `pips.angulo_arriba_abajo(angle_deg)` | `angle_deg` del bloque `pool` del contrato (0 a 360°) |
| `pips.place_rotation_deg(...)` | Giro de la ficha para **colocarla** en el juego con el `N` hacia la cadena |
| `game_side.lado_del_juego(fichas, n)` | Dice si el `N` está en el extremo izquierdo o derecho del juego |
| `game_side.mitades_izq_der(ficha)` y `angulo_izq_der(ficha)` | Qué mitad de una ficha del juego es la izquierda, y el ángulo izquierda → derecha |

## Cómo cuenta los puntos

`read_half` recibe una mitad (unos 40x40 px, de `Tile.halves`) y sigue estos pasos:

1. **Gris.**
2. **Máscara de lo oscuro.** Un pixel es oscuro si su gris es menor que `FRACCION_OSCURO` (0.5) por el brillo del marfil de **esa misma mitad** (percentil 90). Al ser relativo, funciona con sombras y con distinta luz.
3. **Contornos** de las manchas oscuras.
4. **Filtros.** Una mancha es punto si cumple todo esto:

| Se descarta si... | Para qué | Parámetro |
|---|---|---|
| es muy chica o muy grande | ruido, o fondo de la mesa | `AREA_MIN_REL` = 0.006 y `AREA_MAX_REL` = 0.15 (del alto de la mitad al cuadrado) |
| toca el borde del recorte | es fondo o el borde de la ficha, no un punto | |
| es muy alargada | la barra central | `ALARGAMIENTO_MAX` = 3.0 |
| ocupa poco de su caja | astillas de sombra del borde de la ficha | `LLENADO_MIN` = 0.35 |

5. **El valor es cuántas manchas quedan.**

Los límites de área son relativos al tamaño de la mitad para que no dependan de cuántos pixeles mida el recorte. Con límites en pixeles absolutos, un recorte 20 % más chico fallaba en 29 de 40 mitades.

**Confianza.** Es 1.0 con 0 o 1 punto; con más, baja si los tamaños de los puntos son muy distintos (puede haber dos fusionados o ruido): `1 - desviación/media` de las áreas. Si salen más de 6 manchas, devuelve `(6, 0.0)`.

## Resultados

Sobre `assets/scene.png` (20 fichas = 40 mitades, etiquetadas a mano en [`data/labels.json`](../data/labels.json)): **40 de 40 correctas**, con la matriz de confusión diagonal. Todos los valores de 0 a 6 aparecen en la escena.

Ojo: los parámetros se ajustaron mirando esas mismas 40 mitades, así que **no es una medida independiente**. Con otras fotos puede haber fallos que aquí no aparecen.

### Robustez

[`scripts/robust_pips.py`](../scripts/robust_pips.py) aplica alteraciones a los recortes (no a la foto completa, para medir solo `read_half`) y cuenta aciertos sobre las 40 mitades:

| Alteración | Último nivel con 40/40 | Primer nivel que falla |
|---|---|---|
| Brillo | x0.3 y x1.5 | no se encontró |
| Contraste | x0.6 | x0.4: 2/40 |
| Ruido gaussiano | sigma 40 | sigma 60: 37/40 |
| Desenfoque | ventana 7 | ventana 9: 38/40 |
| Sombra (rampa de brillo) | hasta 0.5 | hasta 0.3: 12/40 |
| Tamaño | x0.7 y x2.0 | x0.6: 37/40; x0.5: 11/40 |
| Giro | ±8° | ±10°: 39/40; 20°: 32/40 |
| Recorte girado 180° | siempre | no falla |

Por qué fallan los casos extremos:

- **Sombra fuerte.** Hay un solo umbral por mitad. Si un lado queda muy oscuro, el marfil de ese lado baja del umbral y se une a los puntos en una mancha enorme, que se rechaza por "muy grande". Un umbral local lo arreglaría; se dejó como límite conocido.
- **Giro.** Con 10° un punto cercano al borde queda tocándolo y se descarta. Se midió la inclinación real de las filas de puntos en los recortes de la escena: mediana 1.3°, máximo 3.6°. Hay más del doble de margen, así que no se cambió la regla.
- **Contraste x0.4 y tamaño x0.5:** cambios muy fuertes, poco realistas.

`output/pips_robustez.png` (no versionado) muestra las alteraciones más duras que aún se leen bien.

## Orientación de la ficha

### Cómo salen las mitades A y B

El recorte de P2 va de la mitad A a la B en la dirección `angle_deg` de la ficha, en la imagen rectificada. Es el vector (cos θ, sin θ) con el eje y hacia **abajo**. Se comprobó sobre la imagen real:

- **Pool** (θ de 84° a 91°): A queda **arriba** (más cerca del robot) y B **abajo**. Como θ está siempre en [0°, 180°), A es siempre la de arriba.
- **Cadena** (θ ≈ 176.7°): la dirección apunta a la izquierda, así que A es la mitad **derecha** y B la **izquierda**. En general: si cos θ > 0, A es la izquierda; si cos θ < 0, A es la derecha.

### Pool: arriba/abajo, agarre y colocación

- **`n_position`**: con A arriba, si el `N` está en A es `"up"`; si solo está en B, `"down"`. Una ficha doble siempre da `"up"`. Si la ficha está a menos de 30° de la horizontal (`SENO_MIN`), lanza `ValueError` en vez de adivinar.
- **`gripper_yaw_deg`** es `angle_deg - 90°` llevado a [-90°, 90°): 0° con la ficha vertical. La pinza es simétrica (0° y 180° agarran igual), por eso el rango.
- **`place_rotation_deg`** es el giro para colocar la ficha. Se calcula con la dirección actual de la mitad que tiene el `N` y la dirección a la que debe apuntar (hacia la cadena); el giro es la diferencia por el camino corto. Con la ficha vertical y la cadena horizontal da exactamente ±90° (`up` + `left` = +90°, `up` + `right` = -90°, `down` + `left` = -90°, `down` + `right` = +90°); si hay inclinación, la corrige.

Todos los ángulos van en el **marco de la mesa**: x a la derecha, y hacia abajo, positivo en sentido horario visto desde la cámara.

### Juego: lado del `N`

`lado_del_juego(fichas_juego, n)` solo mira los dos extremos: la mitad exterior de la ficha más a la izquierda y la de la más a la derecha. Las fichas del medio ya están jugadas y no se leen. Si el `N` está en los dos extremos devuelve `left` (decisión #16 del PLAN). Devuelve un diccionario con `side`, `robot_side`, `tile` (la ficha del extremo), `values` (izquierda → derecha), `confidence`, `angle_deg` (izquierda → derecha, 0 a 360°) y `reliable` (el de P2).

Para esta escena, el extremo izquierdo tiene un 5 y el derecho un 3: `N=5` da `left`, `N=3` da `right` y `N=4` (que solo está en las mitades interiores) no se encuentra.

## Para P4 (lo que queda de su lado)

**Ya resuelto por P3:** leer las mitades, `n_position`, `gripper_yaw_deg`, `place_rotation_deg`, el lado del juego y la confianza de cada ficha. Ejemplo para armar los dos bloques del contrato:

```python
from src import pips, game_side

# juego: solo las fichas de la zona de juego (P4 las separa por zonas, decisión #14)
juego = game_side.lado_del_juego(fichas_juego, n)
# juego["side"], ["robot_side"], ["values"], ["angle_deg"], ["confidence"], ["tile"]

# pool: la ficha elegida (con el N, la más cercana al robot)
a, conf_a = pips.read_half(ficha.halves[0])      # mitad de arriba
b, conf_b = pips.read_half(ficha.halves[1])      # mitad de abajo
posicion = pips.n_position(a, b, n, ficha.angle_deg)
yaw = pips.gripper_yaw_deg(ficha.angle_deg)
angulo_pool = pips.angulo_arriba_abajo(ficha.angle_deg)
giro = pips.place_rotation_deg(angulo_pool, posicion, juego["angle_deg"], juego["side"])
confianza = min(conf_a, conf_b)
# pool["values"] = [a, b]  (arriba → abajo)
```

**Lo que le toca a P4:**

- Separar las fichas en juego y pool por zonas.
- Elegir la ficha del pool con el `N` más cercana al robot, y los mensajes y casos sin resultado.
- Calcular `game.place_robot_mm`. Una forma: partir del centro de la ficha del extremo en mm de mesa (`x_px / 2.13` en la imagen rectificada) y moverse `DOMINO_SIZE_MM[1] + PLACE_GAP_MM` hacia afuera, en la dirección del ángulo de la cadena (hacia la izquierda si `side` es `left`, hacia la derecha si es `right`). Después, `calibration.table_to_robot`.
- Convertir los ángulos del marco de la mesa al del robot con `calibration.table_angle_to_robot_deg`.
- Armar el JSON, el CLI y el overlay.

## Límites y pendientes

- **Ficha blanca (0): sin validar.** Hoy un recorte vacío o de fondo también daría 0 con confianza 1.0, y el PLAN pide no decir 0 si el recorte no tiene estructura de ficha. Se decidió **no implementarlo por ahora**: P2 solo entrega recortes de fichas detectadas por su brillo marfil, así que un recorte de mesa vacía no debería llegar. Si en las pruebas con fotos reales aparece un 0 falso (por ejemplo, una ficha mal cortada), se corrige entonces. Idea para ese caso: si el resultado es 0 y el recorte no es claro y amarillento, devolver `(0, 0.0)`.
- **Una sola escena.** Falta evaluar con fotos con otras fichas, otra luz y otro acomodo. Las etiquetas dependen del orden de `detect_tiles` (el número de ficha es su índice); si P2 cambia ese orden, hay que re-etiquetar.
- **Cadena con `reliable=False`.** Los extremos del juego vienen de una segmentación que P2 todavía no valida con fotos reales. La lectura de puntos de esas fichas es buena, pero que la ficha del extremo sea la correcta depende de P2.
- **Signo para el robot sin verificar.** `gripper_yaw_deg` y `place_rotation_deg` van en el marco de la mesa. La mesa es un espejo del robot, así que al pasarlos puede invertirse el signo. Probar con el UR.
- **`PLACE_GAP_MM` es provisional (5 mm),** en `src/config.py`. Se ajusta probando con el robot.
- **Error de calibración (P1).** `calibration.rectify()` sobre `scene.png` avisa de un error de reproyección de los ArUco de 18.6 px (máximo 3.0). Afecta a todo lo que se mida en mm.
- **Sombras fuertes.** El umbral es uno por mitad (ver Robustez). Un umbral local lo mejoraría.
- **Sin validación con patrón 3×3.** El PLAN la menciona como opcional; no se hizo, el conteo ya acierta en la escena.
