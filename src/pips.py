"""[C] Lectura de puntos (P3).

Recibe el recorte de UNA mitad de ficha (lo que entrega Tile.halves, de P2) y
cuenta cuántos puntos tiene (0 a 6). Solo visión clásica: umbral + contornos.

Idea general:
  1. Pasar la mitad a gris.
  2. Marcar como "oscuro" lo que es mucho más oscuro que el marfil de la ficha.
  3. Buscar manchas oscuras (contornos).
  4. Descartar las que no son puntos: las que tocan el borde del recorte
     (son el fondo de la mesa o el borde de la ficha), las muy chicas o
     grandes, y las alargadas (la barra central).
  5. El número de manchas que quedan es el valor de la mitad.
"""
import cv2
import numpy as np

# --- Parámetros (se ajustan mirando los resultados de scripts/eval_pips.py) ---

# Un pixel es "oscuro" si su gris es menor que esta fracción del brillo del marfil.
# El marfil se mide con el percentil 90 del gris de la mitad (así sirve con sombras).
FRACCION_OSCURO = 0.5

# Área de un punto, como fracción del alto de la mitad al cuadrado.
# Así no depende de cuántos pixeles mida el recorte (si cambia la escala, se adapta).
# Referencia: en un recorte de 40 px de alto, un punto mide ~26 px de área (1.6 %),
# lo que sale con 0.006 son ~10 px y con 0.15 son ~240 px.
AREA_MIN_REL = 0.006
AREA_MAX_REL = 0.15

# Un punto es casi redondo; la barra central es muy alargada.
# Se compara el lado largo con el corto del rectángulo mínimo que rodea la mancha.
# Un punto visto con perspectiva (o cortado por el borde del recorte) puede llegar a ~2.7;
# la barra central da más de 5.
ALARGAMIENTO_MAX = 3.0

# Un punto es un óvalo "lleno": ocupa buena parte de la caja que lo rodea.
# Una astilla diagonal (por ejemplo, sombra del borde de la ficha) ocupa muy poco.
# Medido: los puntos reales llenan al menos 0.44 de su caja; las astillas, ~0.3.
LLENADO_MIN = 0.35

# Máximo de puntos que puede tener una mitad de dominó.
MAX_PUNTOS = 6


def _mascara_oscura(gris: np.ndarray) -> np.ndarray:
    """Devuelve una imagen blanca donde el gris es mucho más oscuro que el marfil."""
    brillo_marfil = np.percentile(gris, 90)
    umbral = FRACCION_OSCURO * brillo_marfil
    mascara = (gris < umbral).astype(np.uint8) * 255
    return mascara


def _toca_el_borde(contorno: np.ndarray, alto: int, ancho: int) -> bool:
    """True si la mancha toca el borde del recorte (no es un punto, es fondo o borde)."""
    x, y, w, h = cv2.boundingRect(contorno)
    return x <= 0 or y <= 0 or x + w >= ancho or y + h >= alto


def _alargamiento(contorno: np.ndarray) -> float:
    """Lado largo / lado corto de la mancha. Un círculo da ~1; la barra da mucho más."""
    (_, _), (lado1, lado2), _ = cv2.minAreaRect(contorno)
    lado_corto = max(min(lado1, lado2), 1.0)
    lado_largo = max(lado1, lado2)
    return lado_largo / lado_corto


def clasificar_manchas(crop_half: np.ndarray) -> tuple[np.ndarray, list, list]:
    """Busca las manchas oscuras de la mitad y decide cuáles son puntos.

    Devuelve tres cosas (sirven para contar y también para guardar evidencia):
      - mascara: imagen blanca/negra con lo oscuro (etapa 1),
      - puntos: contornos aceptados como puntos de dominó,
      - rechazadas: lista de (contorno, motivo) de lo que se descartó.
    """
    # Aceptamos recortes en color (BGR) o ya en gris.
    if crop_half.ndim == 3:
        gris = cv2.cvtColor(crop_half, cv2.COLOR_BGR2GRAY)
    else:
        gris = crop_half
    alto, ancho = gris.shape

    # Los límites de área se calculan según el tamaño de esta mitad.
    area_min = AREA_MIN_REL * alto * alto
    area_max = AREA_MAX_REL * alto * alto

    mascara = _mascara_oscura(gris)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    puntos = []
    rechazadas = []
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        if area < area_min:
            rechazadas.append((contorno, "muy chica"))
        elif area > area_max:
            rechazadas.append((contorno, "muy grande"))
        elif _toca_el_borde(contorno, alto, ancho):
            rechazadas.append((contorno, "toca el borde"))
        elif _alargamiento(contorno) > ALARGAMIENTO_MAX:
            rechazadas.append((contorno, "alargada"))
        elif _llenado(contorno) < LLENADO_MIN:
            rechazadas.append((contorno, "poco llena"))
        else:
            puntos.append(contorno)
    return mascara, puntos, rechazadas


def _llenado(contorno: np.ndarray) -> float:
    """Qué fracción de su caja (rectángulo recto que la rodea) ocupa la mancha."""
    _, _, ancho, alto = cv2.boundingRect(contorno)
    return cv2.contourArea(contorno) / (ancho * alto)


def encontrar_puntos(crop_half: np.ndarray) -> list:
    """Devuelve los contornos de las manchas que son puntos de dominó."""
    _, puntos, _ = clasificar_manchas(crop_half)
    return puntos


def read_half(crop_half: np.ndarray) -> tuple[int, float]:
    """Cuenta los puntos de una mitad de ficha. Devuelve (valor 0..6, confianza 0..1).

    La confianza es una primera versión: 1.0 si el conteo es posible (0 a 6)
    y los puntos tienen tamaños parecidos; baja si algo no cuadra.
    """
    puntos = encontrar_puntos(crop_half)
    valor = len(puntos)

    # Más de 6 manchas es imposible en una mitad: algo se leyó mal.
    if valor > MAX_PUNTOS:
        return MAX_PUNTOS, 0.0

    # Con 0 o 1 punto no hay con qué comparar tamaños.
    if valor <= 1:
        return valor, 1.0

    # Los puntos de una misma mitad miden casi lo mismo.
    # Si los tamaños varían mucho, puede haber dos puntos fusionados o ruido.
    areas = [cv2.contourArea(p) for p in puntos]
    variacion = np.std(areas) / np.mean(areas)
    confianza = float(np.clip(1.0 - variacion, 0.0, 1.0))
    return valor, confianza


# ---------------------------------------------------------------------------
# Orientación de una ficha del pool (para el robot)
#
# Cómo sale el recorte de P2 (src/tiles.py, comprobado sobre assets/scene.png):
#   el sentido de la mitad A hacia la mitad B es la dirección `angle_deg` de la
#   ficha en la imagen rectificada, es decir el vector (cos θ, sin θ) con el eje
#   y hacia ABAJO. En el pool θ ronda los 90°, así que A queda arriba (más cerca
#   del robot) y B queda abajo.
# ---------------------------------------------------------------------------

# Para decir "arriba" o "abajo" la ficha debe estar más bien vertical. Si el seno
# del ángulo es menor que esto (ficha a menos de 30° de la horizontal), no se decide.
SENO_MIN = 0.5


def n_position(valor_a: int, valor_b: int, n: int, angle_deg: float):
    """Dice si el número `n` está arriba ("up") o abajo ("down") de la ficha del pool.

    Arriba es el lado más cercano al robot (parte superior de la imagen rectificada).
      - valor_a, valor_b: puntos de la mitad A y de la mitad B (de read_half).
      - angle_deg: Tile.angle_deg, el ángulo del eje largo de la ficha.

    Devuelve "up", "down", o None si `n` no está en la ficha.
    Una ficha doble (n en las dos mitades) siempre da "up" (decisión #3 del PLAN).
    Lanza ValueError si la ficha está demasiado horizontal para decidir.
    """
    seno = np.sin(np.radians(angle_deg))
    if abs(seno) < SENO_MIN:
        raise ValueError(f"Ficha demasiado horizontal ({angle_deg:.1f}°) para decidir arriba/abajo")

    # Con seno positivo, la mitad A tiene menor y que la B, o sea que A está arriba.
    if seno > 0:
        valor_arriba, valor_abajo = valor_a, valor_b
    else:
        valor_arriba, valor_abajo = valor_b, valor_a

    # Se mira primero arriba: así una doble (n en ambas mitades) da "up".
    if n == valor_arriba:
        return "up"
    if n == valor_abajo:
        return "down"
    return None


def gripper_yaw_deg(angle_deg: float) -> float:
    """Cuánto debe girar la pinza para alinearse con el eje largo de la ficha.

    Se mide en el marco de la MESA (no del robot): 0° cuando la ficha está vertical
    en la imagen rectificada. Ejemplo del PLAN: angle_deg 92 → yaw 2.0.
    La pinza es simétrica (sirve igual a 0° que a 180°), así que el resultado se
    lleva al rango [-90°, 90°).

    Para pasarlo al marco del robot hay que usar calibration.table_angle_to_robot_deg
    (la mesa es un espejo del robot, así que el signo puede cambiar).
    """
    yaw = angle_deg - 90.0
    return float((yaw + 90.0) % 180.0 - 90.0)


def angulo_arriba_abajo(angle_deg: float) -> float:
    """Ángulo (0 a 360°, marco de la mesa) del vector que va de la mitad de arriba a la de abajo.

    Es el `angle_deg` que va en pool.location del contrato. Como Tile.angle_deg está en
    [0°, 180°), el seno es positivo y A siempre queda arriba: en el pool no cambia.
    Solo se invierte (+180°) si llegara un ángulo con A abajo.
    """
    seno = np.sin(np.radians(angle_deg))
    if seno < 0:
        angle_deg = angle_deg + 180.0
    return float(angle_deg % 360.0)


def place_rotation_deg(pool_angle_deg: float, n_position: str,
                       game_angle_deg: float, game_side: str) -> float:
    """Cuánto hay que girar la ficha del pool para colocarla en el juego con el N hacia la cadena.

    Se mide en el marco de la MESA; positivo = sentido horario visto desde la cámara.
      - pool_angle_deg: pool.location.angle_deg (dirección arriba → abajo de la ficha).
      - n_position: "up" o "down", dónde está el N en la ficha del pool.
      - game_angle_deg: game.location.angle_deg (dirección izquierda → derecha de la cadena).
      - game_side: "left" o "right", extremo del juego donde está el N.

    Con la ficha vertical y la cadena horizontal da exactamente ±90°:
      up + left = +90°, up + right = -90°, down + left = -90°, down + right = +90°.
    Si la ficha o la cadena están inclinadas, el valor se corrige con esa inclinación.
    El resultado queda en [-180°, 180°).
    """
    if n_position not in ("up", "down"):
        raise ValueError(f"n_position debe ser 'up' o 'down', no {n_position!r}")
    if game_side not in ("left", "right"):
        raise ValueError(f"game_side debe ser 'left' o 'right', no {game_side!r}")

    # 1. Hacia dónde apunta hoy la mitad con el N (desde el centro de la ficha).
    #    Si el N está abajo, es la dirección arriba → abajo. Si está arriba, la opuesta.
    if n_position == "down":
        direccion_actual = pool_angle_deg
    else:
        direccion_actual = pool_angle_deg + 180.0

    # 2. Hacia dónde debe apuntar al final: hacia la cadena.
    #    Si la ficha va a la izquierda del juego, la cadena queda a su derecha
    #    (dirección izquierda → derecha). Si va a la derecha, la cadena queda a su izquierda.
    if game_side == "left":
        direccion_objetivo = game_angle_deg
    else:
        direccion_objetivo = game_angle_deg + 180.0

    # 3. El giro es la diferencia, llevada a [-180°, 180°) para tomar el camino corto.
    giro = (direccion_objetivo - direccion_actual + 180.0) % 360.0 - 180.0
    return float(giro)
