"""[B] Segmentación de fichas – P2.

Detecta fichas de dominó en la imagen rectificada (cenital),
extrae recortes enderezados con relación 2:1 y los divide en dos mitades.

Imagen de entrada (de assets/scene.png a la imagen que usa este módulo):
    - assets/scene.png es la foto de la cámara (1920x1080).
    - ``calibration.rectify(scene)`` (P1) devuelve ``(imagen, H)``:
        1. corrige la distorsión de la lente con config/camera-1920x1080.yaml;
        2. detecta los 3 ArUco (DICT_4X4_50, ids 0-2) y calcula la pose de la
           mesa; de ahí sale la homografía H al plano de la cara superior de
           las fichas (``config.RECTIFY_HEIGHT_MM`` = grosor de la ficha, 9 mm),
           por lo que las fichas miden igual en toda la imagen;
        3. remapea a una vista cenital de 1448x990 px (mesa de 680x465 mm a
           2.13 px/mm).
    - ``detect_tiles`` recibe esa imagen: ``rect = calibration.rectify(scene)[0]``.
      Una ficha mide ~51x103 px (24.1x48.5 mm); x_mm = x_px / 2.13.

Pipeline de ``detect_tiles``:
    1. Preprocesamiento  → gris + CLAHE + Otsu
    2. Morfología         → cierre (rellena barra central) + apertura (ruido)
    3. Contornos          → externos, filtrados por área, solidez, aspecto
    4. Clasificación      → individual (~2:1), par fusionado (3.2–4.5:1),
                            cadena (>4.5:1), pool pegada (aspecto bajo, área alta)
    5. Separación         → pares: división uniforme; pool pegada: erosión;
                            cadena: recorrido de izquierda a derecha por las
                            juntas entre fichas (mínimos del perfil de brillo),
                            con el nº de fichas calculado en cada imagen
    6. Extracción         → recorte canónico 80x40 + mitades por línea divisoria

Notas:
    - En la cadena el recorte puede salir girado 180° (el ángulo del eje es
      ~177°): mitad A/B no indica el orden de la ficha.
    - Las fichas de la cadena llevan ``reliable=False`` (pendiente de validar).

Autor: Alberto Estrada
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constantes (mediciones con cámara calibrada: ficha ~51×103 px en rectificada,
#             k = 2.13 px/mm, ficha real 24.1×48.5 mm)
# ---------------------------------------------------------------------------
_TILE_AREA_MIN = 1500       # px² – área mínima para un contorno candidato
_TILE_AREA_MAX = 12000      # px² – área máxima para UNA ficha individual (margen si la vista sale estirada)
_ASPECT_MIN = 1.3           # relación largo/corto mínima (ficha ~2:1; 1.4 descartaba una ficha suelta cuya cara lateral se ve: 1.35)
_ASPECT_MAX = 3.2           # máxima para ficha individual
_PAIR_ASPECT_MAX = 4.5      # máxima para par fusionado (2 fichas pegadas)
_CHAIN_ASPECT_MIN = 4.5     # por encima → cadena (3+ fichas en zona de juego)
_BORDER_MARGIN = 3          # px – margen para detectar contornos en el borde
_SHORT_SIDE_MIN = 30        # px – lado corto mínimo de una ficha
_TILE_LONG_PX = 103         # px – largo de una ficha en la rectificada (48.5 mm * 2.13)
_CROP_W = 80                # px – ancho del recorte canónico (eje largo)
_CROP_H = 40                # px – alto del recorte canónico (eje corto)
_MORPH_CLOSE_K = 7          # kernel cierre (rellena barra central)
_MORPH_OPEN_K = 5           # kernel apertura (elimina ruido fino)
_SOLIDITY_MIN = 0.70        # solidez mínima (descartar formas irregulares)
_ASPECT_FALLBACK_MIN = 1.15  # si un bloque casi cuadrado no se separa en fichas, se acepta como UNA ficha desde esta relación...
_SINGLE_FALLBACK_AREA_MAX = 9000  # ...y hasta esta área (px²); más grande ya parece más de una ficha


# ---------------------------------------------------------------------------
# Dataclass pública
# ---------------------------------------------------------------------------
@dataclass
class Tile:
    """Ficha detectada con su geometría y recortes."""

    contour: np.ndarray
    center_px: tuple[float, float]
    angle_deg: float                        # ángulo del eje largo, [0, 180)
    size_px: tuple[float, float]            # (lado_corto, lado_largo)
    crop: np.ndarray                        # recorte enderezado 80×40 (2:1)
    halves: tuple[np.ndarray, np.ndarray]   # (mitad_A, mitad_B) cortadas por línea divisoria
    reliable: bool = True                   # False: segmentación dudosa (p. ej. cadena)


# ---------------------------------------------------------------------------
# Funciones internas del pipeline
# ---------------------------------------------------------------------------

def _preprocess(img: np.ndarray) -> np.ndarray:
    """Convierte a gris, ecualiza localmente (CLAHE) y binariza con Otsu."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, binary = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def _clean_mask(binary: np.ndarray) -> np.ndarray:
    """Cierre (rellena barra central y pips) + apertura (elimina ruido)."""
    k_close = cv2.getStructuringElement(
        cv2.MORPH_RECT, (_MORPH_CLOSE_K, _MORPH_CLOSE_K)
    )
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)

    k_open = cv2.getStructuringElement(
        cv2.MORPH_RECT, (_MORPH_OPEN_K, _MORPH_OPEN_K)
    )
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open)
    return opened


def _is_border_aruco(
    contour: np.ndarray, shape: tuple[int, ...], use_edge_margin: bool = True
) -> bool:
    """True si el contorno toca el borde Y es cuadrado (ArUco),
    o si su centro está demasiado cerca del borde de la imagen."""
    h, w = shape[:2]
    pts = contour.reshape(-1, 2)

    # Margen amplio para filtrar artefactos del borde y zonas ArUco
    edge_margin = 45
    at_border = bool(
        np.any(pts[:, 0] <= _BORDER_MARGIN)
        or np.any(pts[:, 0] >= w - _BORDER_MARGIN)
        or np.any(pts[:, 1] <= _BORDER_MARGIN)
        or np.any(pts[:, 1] >= h - _BORDER_MARGIN)
    )

    if at_border:
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            return True
        aspect = max(rw, rh) / min(rw, rh)
        if aspect < 1.4:  # cuadrado → ArUco
            return True

    # Respaldo cuando no hay zona segura: descartar centros muy cerca del borde
    if not use_edge_margin:
        return False
    M = cv2.moments(contour)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        if cx < edge_margin or cx > w - edge_margin or cy < edge_margin or cy > h - edge_margin:
            return True

    return False


def _normalize_rect(
    rect: tuple,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Normaliza ``minAreaRect`` → ``(center, (short, long), angle_long_axis)``."""
    center = rect[0]
    box = cv2.boxPoints(rect)

    edge1 = float(np.linalg.norm(box[1] - box[0]))
    edge2 = float(np.linalg.norm(box[2] - box[1]))

    if edge1 >= edge2:
        long_side, short_side = edge1, edge2
        dx, dy = box[1][0] - box[0][0], box[1][1] - box[0][1]
    else:
        long_side, short_side = edge2, edge1
        dx, dy = box[2][0] - box[1][0], box[2][1] - box[1][1]

    angle = float(np.degrees(np.arctan2(dy, dx))) % 180.0
    return center, (short_side, long_side), angle


def _extract_crop(
    img: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
) -> np.ndarray:
    """Recorte enderezado (eje largo → horizontal) ajustado a la ficha."""
    cx, cy = center
    short, long = size

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    sx = _CROP_W / max(long, 1)
    sy = _CROP_H / max(short, 1)
    M[0, 2] += -(cx - long / 2.0)
    M[1, 2] += -(cy - short / 2.0)
    M[0, :] *= sx
    M[1, :] *= sy

    return cv2.warpAffine(
        img, M, (_CROP_W, _CROP_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _split_halves(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divide el recorte detectando la línea divisoria real de la ficha.

    La ficha de dominó tiene una barra/surco físico que separa las dos
    mitades.  A diferencia de un pip (punto oscuro localizado), la línea
    divisoria cruza **todo el alto** de la ficha de forma continua.

    Estrategia:
        1. Convertir a gris.
        2. Para cada columna en la zona central (40%–60%), medir:
           - media de intensidad (queremos oscuro)
           - varianza a lo largo de la columna (queremos baja: línea uniforme)
        3. Combinar ambas métricas en un score: columnas oscuras Y uniformes
           ganan.
        4. La columna con mejor score es la línea divisoria.
    """
    h, w = crop.shape[:2]
    mid = w // 2

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    # Zona de búsqueda: 40%–60% del ancho (la línea está cerca del centro)
    search_lo = int(w * 0.40)
    search_hi = int(w * 0.60) + 1
    if search_hi <= search_lo:
        return crop[:, :mid].copy(), crop[:, mid:].copy()

    # Evaluar cada columna en la zona central
    best_col = mid
    best_score = float("inf")

    for col in range(search_lo, min(search_hi, w)):
        col_values = gray[:, col].astype(np.float64)
        col_mean = float(np.mean(col_values))
        col_std = float(np.std(col_values))
        # Score = media + peso_varianza * std
        # Queremos columnas oscuras (media baja) y uniformes (std baja)
        score = col_mean + 0.5 * col_std
        if score < best_score:
            best_score = score
            best_col = col

    return crop[:, :best_col].copy(), crop[:, best_col:].copy()


# ---------------------------------------------------------------------------
# Separación de fichas fusionadas
# ---------------------------------------------------------------------------

def _split_even(
    contour: np.ndarray,
    img: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
) -> list[Tile]:
    """Divide una fusión corta (2-3 fichas) uniformemente según aspecto 2:1."""
    short, long = size
    expected_tile_long = short * 2.0
    n = max(2, round(long / expected_tile_long))

    tile_long = long / n
    rad = np.radians(angle)
    dx, dy = np.cos(rad), np.sin(rad)

    cx, cy = center
    start_x = cx - (long / 2.0 - tile_long / 2.0) * dx
    start_y = cy - (long / 2.0 - tile_long / 2.0) * dy

    tiles: list[Tile] = []
    for i in range(n):
        sub_cx = start_x + i * tile_long * dx
        sub_cy = start_y + i * tile_long * dy

        crop = _extract_crop(img, (sub_cx, sub_cy), (short, tile_long), angle)
        half_a, half_b = _split_halves(crop)
        tiles.append(
            Tile(
                contour=contour,
                center_px=(float(sub_cx), float(sub_cy)),
                angle_deg=float(angle),
                size_px=(float(short), float(tile_long)),
                crop=crop,
                halves=(half_a, half_b),
            )
        )
    return tiles


def _estimate_pitch(prof: np.ndarray) -> float:
    """Largo de ficha en la tira (px) por autocorrelación del perfil de brillo.

    Las juntas se repiten cada «largo de ficha»; la autocorrelación en
    [0.8, 1.25]·``_TILE_LONG_PX`` da ese periodo aunque la escala de la
    rectificada no sea exacta.  Si la señal es débil (cadena de 1-2 fichas)
    se usa el valor nominal.
    """
    x = prof.astype(np.float64)
    x = x - cv2.GaussianBlur(x.reshape(1, -1), (0, 0), 40).ravel()
    lo, hi = int(0.8 * _TILE_LONG_PX), int(1.25 * _TILE_LONG_PX)
    if len(x) < hi + 20:
        return float(_TILE_LONG_PX)
    ac = np.array([np.dot(x[: len(x) - k], x[k:]) / (len(x) - k) for k in range(lo, hi + 1)])
    var = float(np.dot(x, x) / len(x))
    if var <= 0 or ac.max() < 0.15 * var:
        return float(_TILE_LONG_PX)
    return float(lo + int(np.argmax(ac)))


def _split_chain(
    contour: np.ndarray,
    img: np.ndarray,
    mask: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
) -> list[Tile]:
    """Separa una cadena en fichas, avanzando de izquierda a derecha.

    La cadena de dominó se coloca con las fichas a lo largo (eje largo de la
    ficha = eje de la cadena), así que cada ficha mide ~``_TILE_LONG_PX``
    (48.5 mm * k) y ``n = round(long / _TILE_LONG_PX)``.

    1. Enderezar la cadena como tira horizontal.
    2. Perfil de brillo por columna (percentil 85): las juntas entre fichas
       son los mínimos (se ve el fondo oscuro), no las líneas divisorias.
    3. Seguimiento secuencial: cada corte se busca ±15 px alrededor de
       ``corte_anterior + _TILE_LONG_PX``. Así se absorbe la curvatura y la
       perspectiva, y nunca se cae en la divisoria de media ficha.
    4. Cada segmento se recorta con ``_extract_crop`` y se divide en mitades.
    """
    cx, cy = center
    short, long = size

    pad = 10
    out_w = int(round(long)) + 2 * pad
    out_h = int(round(short)) + 2 * pad
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[0, 2] += out_w / 2.0 - cx
    M[1, 2] += out_h / 2.0 - cy
    chain_color = cv2.warpAffine(
        img, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    strip = cv2.cvtColor(chain_color, cv2.COLOR_BGR2GRAY).astype(np.float32)[
        :, pad : out_w - pad
    ]
    strip_len = strip.shape[1]
    if strip_len < _TILE_LONG_PX * 0.5:
        return _split_even(contour, img, center, size, angle)

    prof = cv2.GaussianBlur(
        np.percentile(strip, 85, axis=0).reshape(1, -1).astype(np.float32), (5, 1), 0
    ).ravel()

    # --- Tamaño de ficha estimado de la propia imagen (periodicidad de juntas) ---
    pitch = _estimate_pitch(prof)

    # --- Recorrido secuencial: se cuentan fichas hasta agotar la cadena ---
    cuts: list[int] = []
    prev = 0
    while strip_len - prev > 1.4 * pitch:        # queda más de una ficha → otra junta
        win = max(4, int(0.15 * pitch))
        expected = prev + pitch
        lo = max(prev + 1, int(expected - win))
        hi = min(strip_len - 1, int(expected + win + 1))
        if hi <= lo:
            break
        cut = lo + int(np.argmin(prof[lo:hi]))
        # el ancho medido refina la estimación (perspectiva), con límites
        pitch = float(np.clip(0.6 * pitch + 0.4 * (cut - prev),
                              0.8 * _TILE_LONG_PX, 1.25 * _TILE_LONG_PX))
        cuts.append(cut)
        prev = cut

    M_inv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
    bounds = [0] + cuts + [strip_len]
    tiles: list[Tile] = []
    for i in range(len(bounds) - 1):
        s0, s1 = bounds[i], bounds[i + 1]
        seg_w = s1 - s0
        if seg_w < pitch * 0.5:
            continue
        pt = M_inv @ [(s0 + s1) / 2.0 + pad, out_h / 2.0, 1.0]
        sub_cx, sub_cy = float(pt[0]), float(pt[1])
        crop = _extract_crop(img, (sub_cx, sub_cy), (short, float(seg_w)), angle)
        half_a, half_b = _split_halves(crop)
        tiles.append(
            Tile(
                contour=contour,
                center_px=(sub_cx, sub_cy),
                angle_deg=float(angle),
                size_px=(float(short), float(seg_w)),
                crop=crop,
                halves=(half_a, half_b),
            )
        )
    return tiles if tiles else _split_even(contour, img, center, size, angle)


def _split_touching_pool(
    contour: np.ndarray,
    img: np.ndarray,
    mask: np.ndarray,
    center: tuple[float, float],
    size: tuple[float, float],
    angle: float,
) -> list[Tile]:
    """Separa dos fichas de la pool que se tocan y forman un único contorno.

    La estrategia es aplicar erosión progresiva sobre la máscara local
    hasta separar los dos componentes.  Si la erosión los separa, se
    re-detectan los contornos hijos; si no, se cae a división uniforme.
    """
    # Recortar una región local alrededor del contorno fusionado
    x, y, w, h = cv2.boundingRect(contour)
    pad = 15
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(mask.shape[1], x + w + pad)
    y1 = min(mask.shape[0], y + h + pad)
    local_mask = mask[y0:y1, x0:x1].copy()

    # Erosión progresiva para romper la conexión entre fichas
    for k_size in (3, 5, 7):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        eroded = cv2.erode(local_mask, kernel, iterations=1)
        sub_contours, _ = cv2.findContours(
            eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Filtrar: solo contornos con área razonable (≥30% de una ficha)
        good = [c for c in sub_contours if cv2.contourArea(c) >= _TILE_AREA_MIN * 0.5]
        if len(good) >= 2:
            # Se separaron: extraer cada ficha
            tiles: list[Tile] = []
            for sc in good:
                # Reubicar el contorno en coordenadas globales
                sc_global = sc + np.array([x0, y0])
                sc_rect = cv2.minAreaRect(sc_global)
                sc_center, (sc_short, sc_long), sc_angle = _normalize_rect(sc_rect)
                sc_area = cv2.contourArea(sc_global)

                if sc_short < _SHORT_SIDE_MIN or sc_area < _TILE_AREA_MIN:
                    continue

                crop = _extract_crop(img, sc_center, (sc_short, sc_long), sc_angle)
                half_a, half_b = _split_halves(crop)
                tiles.append(
                    Tile(
                        contour=sc_global,
                        center_px=(float(sc_center[0]), float(sc_center[1])),
                        angle_deg=float(sc_angle),
                        size_px=(float(sc_short), float(sc_long)),
                        crop=crop,
                        halves=(half_a, half_b),
                        reliable=False,  # segmentación post-erosión
                    )
                )
            if tiles:
                return tiles

    # Respaldo: si la erosión no logró separar las fichas, no inventar.
    # Devolver vacío (el contorno se descarta) es más seguro que crear
    # sub-fichas falsas con geometría invertida.
    return []


def _single_tile(img, cnt, center, short, long, angle) -> "Tile":
    """Ficha individual a partir de su contorno (recorte enderezado y mitades)."""
    crop = _extract_crop(img, center, (short, long), angle)
    half_a, half_b = _split_halves(crop)
    return Tile(
        contour=cnt,
        center_px=(float(center[0]), float(center[1])),
        angle_deg=float(angle),
        size_px=(float(short), float(long)),
        crop=crop,
        halves=(half_a, half_b),
    )


def _reject(rejected, reason: str, cnt, area: float, aspect: float | None = None) -> None:
    """Anota un contorno descartado (si el llamador pidió la lista). Sirve para avisar en vez de perderlo en silencio."""
    if rejected is None:
        return
    m = cv2.moments(cnt)
    if m["m00"] <= 0:
        return
    rejected.append({
        "reason": reason,
        "center_px": (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"])),
        "area": float(area),
        "aspect": None if aspect is None else float(aspect),
    })


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def detect_tiles(
    img: np.ndarray,
    safe_zone: tuple[float, float, float, float] | None = None,
    use_calibration_zones: bool = True,
    rejected: list[dict] | None = None,
) -> list[Tile]:
    """Detecta todas las fichas en la imagen rectificada (cenital).

    Args:
        img: imagen rectificada BGR de la mesa (p. ej. 1448×990).
        safe_zone: zona útil ``(x0, y0, x1, y1)`` en px de la imagen rectificada.
            Si se pasa, se usa directamente.
        use_calibration_zones: si ``safe_zone`` es ``None`` y esto es ``True``,
            se obtiene la zona segura de ``calibration.zones_px()['safe']``.
            Si es ``False``, se usa el respaldo de margen fijo al borde.

        rejected: si se pasa una lista, se le añaden los contornos de tamaño de ficha
            que se descartaron por su forma: ``{"reason", "center_px", "area", "aspect"}``.

    Returns:
        Lista de ``Tile`` con contorno, centro, ángulo, tamaño,
        recorte enderezado (80×40) y mitades (40×40).
    """
    # --- Validación de entrada ---
    if img is None:
        raise ValueError("detect_tiles: img es None")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"detect_tiles: se espera imagen BGR (H,W,3), recibido shape={img.shape}"
        )
    if img.shape[0] < 50 or img.shape[1] < 50:
        raise ValueError(
            f"detect_tiles: imagen demasiado pequeña ({img.shape[1]}×{img.shape[0]})"
        )

    if safe_zone is None and use_calibration_zones:
        try:
            from src import calibration
            safe_zone = calibration.zones_px()["safe"]
        except Exception:
            pass  # respaldo: margen fijo al borde

    # Validar safe_zone si se proporcionó
    if safe_zone is not None:
        x0, y0, x1, y1 = safe_zone
        if x1 <= x0 or y1 <= y0:
            safe_zone = None  # zona inválida → ignorar

    binary = _preprocess(img)
    mask = _clean_mask(binary)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    tiles: list[Tile] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # --- Filtro 1: área mínima ---
        if area < _TILE_AREA_MIN:
            continue

        # --- Filtro 2: ArUcos en el borde (cuadrados tocando el margen) ---
        if _is_border_aruco(cnt, img.shape, use_edge_margin=safe_zone is None):
            continue

        # --- Filtro 2b: zona segura (centroide dentro) ---
        if safe_zone is not None:
            m = cv2.moments(cnt)
            if m["m00"] <= 0:
                continue
            mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
            x0, y0, x1, y1 = safe_zone
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue

        # --- Filtro 3: solidez ---
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area > 0 and (area / hull_area) < _SOLIDITY_MIN:
            _reject(rejected, "irregular shape (hand, shadow or glare?)", cnt, area)
            continue

        # --- Geometría ---
        rect = cv2.minAreaRect(cnt)
        center, (short, long), angle = _normalize_rect(rect)

        if short < 1:
            continue

        # --- Filtro 4: lado corto mínimo ---
        if short < _SHORT_SIDE_MIN:
            _reject(rejected, "too thin", cnt, area, long / short)
            continue

        aspect = long / short

        # --- Pool pegado: aspecto bajo pero área de ~2 fichas → pegadas ---
        if (aspect < _ASPECT_MIN
                and area > _TILE_AREA_MIN * 2
                and short >= _SHORT_SIDE_MIN):
            # Dos fichas en la pool pegadas forman un bloque casi cuadrado.
            # Intentar separar con erosión progresiva.
            pieces = _split_touching_pool(cnt, img, mask, center, (short, long), angle)
            if pieces:
                tiles.extend(pieces)
            elif area <= _SINGLE_FALLBACK_AREA_MAX and aspect >= _ASPECT_FALLBACK_MIN:
                # No se pudo separar: es una sola ficha cuya cara lateral la engorda
                # (típico de una ficha tumbada en la zona de juego), no la pierdas.
                tiles.append(_single_tile(img, cnt, center, short, long, angle))
            else:
                _reject(rejected, "touching tiles could not be separated", cnt, area, aspect)
            continue

        # --- Ficha individual: aspecto ∈ [1.5, 3.2] ---
        if _ASPECT_MIN <= aspect <= _ASPECT_MAX:
            if area > _TILE_AREA_MAX:
                _reject(rejected, "too large (hand, glare or several tiles?)", cnt, area, aspect)
                continue
            tiles.append(_single_tile(img, cnt, center, short, long, angle))

        # --- Par/trío fusionado: aspecto ∈ (3.2, 6.0] ---
        elif _ASPECT_MAX < aspect <= _PAIR_ASPECT_MAX:
            tiles.extend(_split_even(cnt, img, center, (short, long), angle))

        # --- Cadena larga: aspecto > 6.0 ---
        elif aspect > _CHAIN_ASPECT_MIN:
            chain = _split_chain(cnt, img, mask, center, (short, long), angle)
            # El split de cadena aún no está validado (pendiente de la corrección
            # de lente de P1): se marca como dudoso para que P4 lo trate con cautela.
            for t in chain:
                t.reliable = False
            tiles.extend(chain)

        else:
            _reject(rejected, "aspect ratio out of range", cnt, area, aspect)

    return tiles
