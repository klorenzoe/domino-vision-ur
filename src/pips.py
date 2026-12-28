"""[C] Lectura de puntos (P3).

Recibe una mitad de ficha ya enderezada (la franja que arma tiles.py, con el eje largo
vertical y sin la barra central) y cuenta cuántos puntos tiene (0 a 6). Solo visión clásica:
umbral + contornos.

Idea general:
  1. Pasar la mitad a gris y quitar un borde lateral (la sombra y el canto de la ficha).
  2. Marcar como "oscuro" lo que es mucho más oscuro que el marfil de la ficha
     (percentil 90 del gris de la mitad: sirve con sombras).
  3. Buscar manchas oscuras (contornos).
  4. Descartar las que no son puntos: las muy chicas o grandes, las que tocan el lado
     (borde de la ficha o sombra) y las alargadas (restos de la barra central).
  5. El número de manchas que quedan es el valor de la mitad.
"""
import cv2
import numpy as np

EDGE_MARGIN = 0.04              # borde lateral ignorado de cada mitad (fracción del ancho)
DARK_FRACTION = 0.55            # oscuro si gris < esto * brillo del marfil (pct. 90)
PIP_AREA_MIN, PIP_AREA_MAX = 0.012, 0.15   # área del punto relativa a (ancho)^2
PIP_ELONGATION_MAX = 2.5        # los puntos son redondos; la barra es alargada
MAX_PIPS = 6                    # máximo de una mitad de dominó


def clasificar_manchas(half: np.ndarray) -> tuple[np.ndarray, list, list]:
    """Busca las manchas oscuras de la mitad y decide cuáles son puntos.

    Devuelve tres cosas (sirven para contar y también para guardar evidencia, en px de `half`):
      - mascara: imagen blanca/negra con lo oscuro (sin los bordes laterales ignorados),
      - puntos: contornos aceptados como puntos de dominó,
      - rechazadas: lista de (contorno, motivo) de lo que se descartó.
    """
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    m = round(w * EDGE_MARGIN)
    inner = gray[:, m: w - m]
    dark = (inner < DARK_FRACTION * np.percentile(inner, 90)).astype(np.uint8)
    mascara = np.zeros((h, w), np.uint8)
    mascara[:, m: w - m] = dark * 255
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    puntos, rechazadas = [], []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        _, (a, b), _ = cv2.minAreaRect(c)
        c = c + np.int32([m, 0])
        if not PIP_AREA_MIN * w * w <= cv2.contourArea(c) <= PIP_AREA_MAX * w * w:
            rechazadas.append((c, "tamaño"))
        elif x == 0 or x + bw >= inner.shape[1]:     # toca el lado: borde de la ficha o sombra
            rechazadas.append((c, "toca el lado"))
        elif max(a, b) / max(min(a, b), 1.0) > PIP_ELONGATION_MAX:
            rechazadas.append((c, "alargada"))
        else:
            puntos.append(c)
    return mascara, puntos, rechazadas


def count_pips(half: np.ndarray) -> int:
    """Manchas oscuras redondas en una mitad (imagen BGR), sin el borde.

    Puede devolver más de MAX_PIPS si algo se leyó mal: quien llama decide qué hacer.
    """
    return len(clasificar_manchas(half)[1])
