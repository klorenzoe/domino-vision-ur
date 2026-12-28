"""Pruebas de orientación (P3/P4): ángulos mesa → robot y yaw de recoger y colocar.

Parte 1: casos sintéticos con la respuesta conocida (la mesa es un espejo del robot en x).
Parte 2: el pool real de assets/20261211-171954-n5.jpg: `pick.yaw` es la dirección de la mitad con N
         (arriba = hacia el robot = -π/2; abajo = +π/2), con la inclinación real de la ficha.

Uso:
    python -m scripts.test_orientation
"""
import math

import cv2

from src import calibration, logic


def probar_espejo():
    """table_angle_to_robot: el reflejo en x cambia el signo del coseno y deja igual el seno."""
    casos = [
        # (dirección en la mesa, dirección en el robot), rad
        (0.0, math.pi),              # derecha en la imagen = izquierda del robot (hacia -x)
        (math.pi / 2, math.pi / 2),  # abajo en la imagen (se aleja del robot): igual
        (-math.pi / 2, -math.pi / 2),
        (math.pi / 4, 3 * math.pi / 4),
    ]
    for mesa, esperado in casos:
        obtenido = calibration.table_angle_to_robot(mesa)
        diferencia = math.remainder(obtenido - esperado, math.tau)
        assert abs(diferencia) < 1e-9, f"{mesa} -> {obtenido}, se esperaba {esperado}"
    # El reflejo es su propia inversa: ir y volver deja la dirección como estaba.
    for grados in range(-180, 180, 15):
        a = math.radians(grados)
        assert abs(math.remainder(calibration.table_angle_to_robot(calibration.table_angle_to_robot(a)) - a, math.tau)) < 1e-9
    print(f"table_angle_to_robot: {len(casos)} casos y la inversa OK")


def probar_yaw_de_recoger():
    """pick.yaw apunta a la mitad con N: arriba (-π/2) si es la mitad A, abajo (+π/2) si es la B."""
    frame = cv2.imread("assets/20261211-171954-n5.jpg")
    print("\nPool de assets/20261211-171954-n5.jpg (ficha A | B, con A arriba):")
    for n in range(7):
        respuesta = logic.run(frame, n)
        if not respuesta["found"]:
            print(f"  N={n}: {respuesta['message']}")
            continue
        a, b = respuesta["tile"]
        esperado = -math.pi / 2 if a == n else math.pi / 2   # una doble (a == b == n) cuenta como arriba
        yaw = respuesta["pick"]["yaw"]
        assert abs(math.remainder(yaw - esperado, math.tau)) < 0.2, f"N={n} ficha {a}|{b}: yaw {yaw}"
        print(f"  N={n}: ficha {a}|{b} yaw={yaw:+.3f} rad ({'arriba' if a == n else 'abajo'})")


if __name__ == "__main__":
    probar_espejo()
    probar_yaw_de_recoger()
