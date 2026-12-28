# Lectura de puntos y lado del juego (P3)

Cuenta los puntos de cada mitad de ficha y decide dónde colocar la ficha nueva según los extremos del juego. Código: [`src/pips.py`](../src/pips.py) y [`src/game_side.py`](../src/game_side.py).

## TL;DR

```bash
python -m scripts.eval_pips             # exactitud y matriz de confusión contra data/labels.json
python -m scripts.eval_pips --guardar   # además guarda imágenes de evidencia en output/debug_pips/
python -m scripts.robust_pips           # robustez: brillo, ruido, sombra, desenfoque, tamaño, giro
python -m scripts.test_game_side        # lado del juego sobre la fila de assets/testlab1.jpg
python -m scripts.test_orientation      # espejo mesa → robot y yaw de recoger sobre el pool real
```

## Lectura de puntos (`pips.py`)

`pips.count_pips(half)` recibe una mitad enderezada (la franja que arma `tiles.py`, sin la barra central) y devuelve cuántos puntos tiene. `tiles.detect` la llama para las dos mitades de cada ficha.

1. Se quita un borde lateral (4 %): sombra y canto de la ficha.
2. Es "oscuro" lo que es menos del 55 % del brillo del marfil (percentil 90 de la mitad): sirve con sombras.
3. Se buscan manchas oscuras (contornos) y se descartan las que no son puntos: área fuera de 1.2–15 % del ancho², las que tocan el lado y las alargadas (alargamiento > 2.5: restos de la barra).
4. El número de manchas que quedan es el valor. Más de 6 es imposible: la ficha se marca `ok = False`.

`pips.clasificar_manchas(half)` devuelve además la máscara y las manchas rechazadas con su motivo: sirve para las imágenes de evidencia.

## Lado del juego (`game_side.py`)

`game_side.lado_del_juego(fichas_juego, n, view)` mira solo los dos extremos de la fila (las demás fichas ya están jugadas):

- **Extremo con N**: la mitad exterior de la ficha más a la izquierda (A) o de la más a la derecha (B). Si N está en los dos, gana el lugar más cercano al robot.
- **Lugar de la ficha nueva**: junto a la ficha del extremo, a `DOMINO_SIZE_MM[1]` + `PLACE_GAP_MM` (que crece a la derecha de la cámara con `PLACE_GAP_GROWTH_MM`).
- **Alcance**: el lugar debe quedar entre `REACH_MIN_MM` y `REACH_MAX_MM` de la base.

Devuelve `(Placement, None)` o `(None, motivo)`; los motivos son los textos del contrato (`Number N not found at the ends of the game`, `Number N is at an end of the game the robot cannot reach`).

## Resultados

Sobre `assets/testlab1.jpg` y `assets/20261211-171954-n5.jpg` (14 fichas = 28 mitades, etiquetadas a mano en [`data/labels.json`](../data/labels.json)): **28 de 28 correctas**. Faltan mitades con 0 puntos y fotos con otra luz: son pocas fotos, no es una medida de robustez.

Robustez (`scripts.robust_pips`, sobre esas 28 mitades): sin errores con brillo ×0.3 a ×1.5, tamaño ×0.5 a ×2.0, ruido hasta sigma 30, desenfoque hasta 9 y sombra hasta 0.7. Empieza a fallar con sombra hasta 0.5 (23/28; 3/28 con 0.3), contraste ×0.4 (17/28), ruido sigma 60 (25/28) y giros (27/28 con 10°, 16/28 con 20°).

## Límites conocidos

- **Ficha blanca (0)**: hoy un recorte vacío también daría 0. Solo se leen fichas que `tiles.py` ya detectó, no mesa vacía.
- **Pocas fotos**: faltan otras fichas, otra luz y otro acomodo. Las etiquetas dependen del orden izquierda → derecha de cada zona; si cambia la detección, hay que re-etiquetar.
- **Sombras fuertes**, contraste muy bajo y giros de 10° o más rompen la lectura.
- Los resultados anteriores de P3 (40 de 40 mitades) se midieron sobre `scene.png`, un montaje distinto que ya no está en el repo.
