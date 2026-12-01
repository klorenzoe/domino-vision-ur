"""Lado del juego donde está el número N (P3).

El juego es una fila de fichas. Solo importan sus DOS EXTREMOS: la mitad exterior
de la ficha más a la izquierda y la mitad exterior de la ficha más a la derecha.
Las fichas del medio ya están jugadas y no se leen.

Quién llama a este módulo (P4) debe pasar solo las fichas de la zona de juego.

Cómo se sabe qué mitad es la izquierda (comprobado sobre assets/scene.png):
  el recorte de P2 va de la mitad A a la mitad B en la dirección `angle_deg` de la
  ficha, o sea el vector (cos θ, sin θ) con el eje y hacia abajo.
    - si cos θ > 0, la mitad A queda a la izquierda y la B a la derecha;
    - si cos θ < 0, es al revés (en la cadena de la escena θ ≈ 176.7°, así que
      A es la derecha).
"""
import numpy as np

from src import pips

# Para decir "izquierda" o "derecha" la ficha debe estar más bien horizontal.
# Si el coseno del ángulo es menor que esto (ficha a menos de 30° de la vertical)
# no se decide.
COSENO_MIN = 0.5


def _coseno(ficha) -> float:
    """Coseno del ángulo de la ficha; falla si está demasiado vertical para el juego."""
    coseno = float(np.cos(np.radians(ficha.angle_deg)))
    if abs(coseno) < COSENO_MIN:
        raise ValueError(f"Ficha demasiado vertical ({ficha.angle_deg:.1f}°) para ser del juego")
    return coseno


def mitades_izq_der(ficha) -> tuple:
    """Devuelve (mitad_izquierda, mitad_derecha) de una ficha del juego, como imágenes."""
    mitad_a, mitad_b = ficha.halves
    if _coseno(ficha) > 0:
        return mitad_a, mitad_b
    return mitad_b, mitad_a


def angulo_izq_der(ficha) -> float:
    """Ángulo (0 a 360°, marco de la mesa) del vector que va de la mitad izquierda a la derecha.

    Es el `angle_deg` que va en game.location del contrato.
    """
    angulo = ficha.angle_deg
    if _coseno(ficha) < 0:
        angulo = angulo + 180.0  # el vector A→B apunta a la izquierda: se invierte
    return float(angulo % 360.0)


def _leer_ficha(ficha) -> dict:
    """Lee las dos mitades de una ficha del juego, en orden izquierda → derecha."""
    mitad_izq, mitad_der = mitades_izq_der(ficha)
    valor_izq, confianza_izq = pips.read_half(mitad_izq)
    valor_der, confianza_der = pips.read_half(mitad_der)
    return {
        "values": [valor_izq, valor_der],
        "confidence": min(confianza_izq, confianza_der),
    }


def _ficha_mas_a_la_izquierda(fichas):
    """La ficha con el centro más a la izquierda (menor x)."""
    elegida = fichas[0]
    for ficha in fichas:
        if ficha.center_px[0] < elegida.center_px[0]:
            elegida = ficha
    return elegida


def _ficha_mas_a_la_derecha(fichas):
    """La ficha con el centro más a la derecha (mayor x)."""
    elegida = fichas[0]
    for ficha in fichas:
        if ficha.center_px[0] > elegida.center_px[0]:
            elegida = ficha
    return elegida


def lado_del_juego(fichas_juego: list, n: int) -> dict:
    """Dice si el número `n` está en el extremo izquierdo o derecho del juego.

    - fichas_juego: las fichas (Tile de P2) de la zona de juego.
    - n: el número buscado (0 a 6).

    Si `n` está en los dos extremos se reporta "left" (decisión #16 del PLAN).

    Devuelve un diccionario con:
      side:       "left", "right", o None si `n` no está en ningún extremo
      robot_side: el mismo lado visto desde el robot (izquierda y derecha invertidas)
      tile:       la ficha del extremo donde está `n` (o None)
      values:     sus dos valores, de izquierda a derecha (o None)
      confidence: la menor confianza de lectura de sus dos mitades (o None)
      angle_deg:  ángulo izquierda → derecha de esa ficha, 0 a 360° (o None)
      reliable:   el `reliable` de P2 para esa ficha (False en la cadena) (o None)
    """
    sin_resultado = {
        "side": None, "robot_side": None, "tile": None,
        "values": None, "confidence": None, "angle_deg": None, "reliable": None,
    }
    if not fichas_juego:
        return sin_resultado

    ficha_izq = _ficha_mas_a_la_izquierda(fichas_juego)
    ficha_der = _ficha_mas_a_la_derecha(fichas_juego)
    lectura_izq = _leer_ficha(ficha_izq)
    lectura_der = _leer_ficha(ficha_der)

    # Solo cuenta la mitad EXTERIOR: la izquierda de la ficha izquierda
    # y la derecha de la ficha derecha. Se mira primero la izquierda.
    if lectura_izq["values"][0] == n:
        lado, ficha, lectura = "left", ficha_izq, lectura_izq
    elif lectura_der["values"][1] == n:
        lado, ficha, lectura = "right", ficha_der, lectura_der
    else:
        return sin_resultado

    return {
        "side": lado,
        "robot_side": "right" if lado == "left" else "left",
        "tile": ficha,
        "values": lectura["values"],
        "confidence": lectura["confidence"],
        "angle_deg": angulo_izq_der(ficha),
        "reliable": ficha.reliable,
    }
