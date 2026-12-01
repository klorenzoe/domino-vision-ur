"""Pruebas de n_position y gripper_yaw_deg (P3).

Parte 1: casos sintéticos con la respuesta conocida (ángulos a mano).
Parte 2: las fichas del pool de assets/scene.png, usando las etiquetas de
         data/labels.json, para ver que los valores salen razonables.

Uso:
    python -m scripts.test_orientation
"""
import json

import cv2

from src import calibration, game_side, pips, tiles

ARCHIVO_ETIQUETAS = "data/labels.json"


def probar_yaw():
    """gripper_yaw_deg: 0° con la ficha vertical y siempre dentro de [-90, 90)."""
    casos = [
        # (angle_deg de la ficha, yaw esperado)
        (90.0, 0.0),     # vertical
        (92.0, 2.0),     # ejemplo del PLAN
        (88.0, -2.0),
        (84.0, -6.0),
        (91.3, 1.3),
        (0.0, -90.0),    # horizontal: -90 y +90 son la misma pose de la pinza
        (45.0, -45.0),
        (135.0, 45.0),
        (179.0, 89.0),
        (270.0, 0.0),    # una ficha vertical con A abajo: misma pinza que a 90°
    ]
    for angulo, esperado in casos:
        obtenido = pips.gripper_yaw_deg(angulo)
        assert abs(obtenido - esperado) < 1e-9, f"yaw({angulo}) = {obtenido}, se esperaba {esperado}"
        assert -90.0 <= obtenido < 90.0
    print(f"yaw: {len(casos)} casos OK")


def probar_n_position():
    """n_position con A arriba (ángulo ~90°) y con A abajo (ángulo ~270°)."""
    casos = [
        # (valor_a, valor_b, n, angle_deg, esperado)
        (4, 2, 4, 90.0, "up"),      # n está en A, y A está arriba
        (4, 2, 2, 90.0, "down"),    # n está en B, que está abajo
        (4, 4, 4, 90.0, "up"),      # ficha doble: siempre "up"
        (4, 2, 5, 90.0, None),      # n no está en la ficha
        (3, 0, 0, 86.0, "down"),    # ficha blanca abajo
        (0, 0, 0, 90.0, "up"),      # doble blanca
        (4, 2, 4, 270.0, "down"),   # ficha al revés: A abajo
        (4, 2, 2, 270.0, "up"),
    ]
    for a, b, n, angulo, esperado in casos:
        obtenido = pips.n_position(a, b, n, angulo)
        assert obtenido == esperado, f"n_position({a},{b},n={n},{angulo}) = {obtenido}, se esperaba {esperado}"

    # Una ficha casi horizontal no se puede decidir: debe avisar con un error.
    for angulo_horizontal in (0.0, 10.0, 170.0):
        try:
            pips.n_position(4, 2, 4, angulo_horizontal)
        except ValueError:
            continue
        raise AssertionError(f"n_position debió fallar con ángulo {angulo_horizontal}")
    print(f"n_position: {len(casos)} casos + 3 de ficha horizontal OK")


def probar_pool_real():
    """Muestra yaw y posición de cada número en las fichas del pool de la escena real."""
    with open(ARCHIVO_ETIQUETAS) as archivo:
        etiquetas = json.load(archivo)["assets/scene.png"]

    rectificada = calibration.rectify(cv2.imread("assets/scene.png"))[0]
    fichas = tiles.detect_tiles(rectificada)

    print("\nPool de assets/scene.png (valores de las etiquetas):")
    print("  ficha  angulo   yaw   A | B   arriba / abajo")
    for numero, valores in etiquetas.items():
        ficha = fichas[int(numero)]
        if not ficha.reliable:
            continue  # la cadena no es pool
        a, b = valores["a"], valores["b"]
        yaw = pips.gripper_yaw_deg(ficha.angle_deg)
        # Con los valores reales, "arriba" es A y "abajo" es B (se comprobó en la imagen).
        assert pips.n_position(a, b, a, ficha.angle_deg) == "up"
        assert pips.n_position(a, b, b, ficha.angle_deg) in ("up", "down")
        print(f"  #{int(numero):02d}   {ficha.angle_deg:6.1f}  {yaw:+5.1f}   {a} | {b}     {a} arriba / {b} abajo")


def probar_place_rotation():
    """place_rotation_deg: los cuatro casos de ±90°, inclinaciones y una propiedad general."""
    # Ficha vertical (90°) y cadena horizontal (0°): exactamente ±90°.
    casos_exactos = [
        # (n_position, lado del juego, giro esperado)
        ("up", "left", 90.0),
        ("up", "right", -90.0),
        ("down", "left", -90.0),
        ("down", "right", 90.0),
    ]
    for posicion, lado, esperado in casos_exactos:
        obtenido = pips.place_rotation_deg(90.0, posicion, 0.0, lado)
        assert abs(obtenido - esperado) < 1e-9, f"{posicion}+{lado}: {obtenido}, se esperaba {esperado}"

    # Ejemplo del PLAN: ficha a 92°, N arriba, juego a la derecha, cadena a 0.8° → -91.2°.
    assert abs(pips.place_rotation_deg(92.0, "up", 0.8, "right") - (-91.2)) < 1e-9
    # Ficha inclinada (84°), N abajo, juego a la izquierda: hay que girar -84°.
    assert abs(pips.place_rotation_deg(84.0, "down", 0.0, "left") - (-84.0)) < 1e-9
    # Cadena inclinada como la de la escena (356.7° = -3.3°), ficha vertical, N arriba, izquierda.
    assert abs(pips.place_rotation_deg(90.0, "up", 356.7, "left") - 86.7) < 1e-9

    # Propiedad general: tras girar la ficha, la mitad con el N debe apuntar a la cadena.
    for angulo_pool in range(0, 180, 7):
        for angulo_juego in range(0, 360, 11):
            for posicion in ("up", "down"):
                for lado in ("left", "right"):
                    giro = pips.place_rotation_deg(angulo_pool, posicion, angulo_juego, lado)
                    assert -180.0 <= giro < 180.0
                    actual = angulo_pool if posicion == "down" else angulo_pool + 180
                    objetivo = angulo_juego if lado == "left" else angulo_juego + 180
                    diferencia = (actual + giro - objetivo + 180) % 360 - 180
                    assert abs(diferencia) < 1e-9
    print("place_rotation_deg: 4 casos exactos, 3 con inclinación y la propiedad general OK")

    # Entradas inválidas deben avisar.
    for argumentos in [(90, "arriba", 0, "left"), (90, "up", 0, "izquierda")]:
        try:
            pips.place_rotation_deg(*argumentos)
        except ValueError:
            continue
        raise AssertionError(f"debió fallar con {argumentos}")
    print("place_rotation_deg: entradas inválidas OK")

    # angulo_arriba_abajo: en el pool no cambia el ángulo; con A abajo, se invierte.
    assert pips.angulo_arriba_abajo(92.0) == 92.0
    assert pips.angulo_arriba_abajo(270.0) == 90.0
    print("angulo_arriba_abajo OK")


def probar_place_rotation_real():
    """Junta el pool y el juego de la escena real: fichas del pool que tienen el N buscado."""
    with open(ARCHIVO_ETIQUETAS) as archivo:
        etiquetas = json.load(archivo)["assets/scene.png"]

    rectificada = calibration.rectify(cv2.imread("assets/scene.png"))[0]
    fichas = tiles.detect_tiles(rectificada)
    cadena = [ficha for ficha in fichas if not ficha.reliable]

    print("\nGiro de colocación con la escena real (N, lado del juego, ficha del pool):")
    for n in (5, 3):
        juego = game_side.lado_del_juego(cadena, n)
        for numero, valores in etiquetas.items():
            ficha = fichas[int(numero)]
            if ficha.reliable and n in (valores["a"], valores["b"]):
                posicion = pips.n_position(valores["a"], valores["b"], n, ficha.angle_deg)
                giro = pips.place_rotation_deg(
                    pips.angulo_arriba_abajo(ficha.angle_deg), posicion, juego["angle_deg"], juego["side"])
                assert 60 < abs(giro) < 120  # fichas casi rectas y cadena casi recta: cerca de ±90°
                print(f"  N={n} lado={juego['side']:5s} ficha #{int(numero)} "
                      f"(angulo {ficha.angle_deg:5.1f}, N {posicion:4s}) -> giro {giro:+6.1f}")


if __name__ == "__main__":
    probar_yaw()
    probar_n_position()
    probar_pool_real()
    probar_place_rotation()
    probar_place_rotation_real()
