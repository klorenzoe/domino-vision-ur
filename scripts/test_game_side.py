"""Pruebas del lado del juego (P3), sobre la fila real de assets/testlab1.jpg.

La fila de juego de esa escena, de izquierda a derecha (comprobado mirando la imagen):
  3|3  6|2  3|5  1|2  1|3  4|3  5|4
  - el extremo izquierdo es la doble 3|3 y su mitad exterior (izquierda) tiene 3,
  - el extremo derecho es 5|4 y su mitad exterior (derecha) tiene 4, pero el lugar donde iría la
    ficha nueva queda fuera del alcance del robot,
  - el 5 está en la mitad interior del extremo derecho: no cuenta.

Uso:
    python -m scripts.test_game_side
"""
import cv2

from src import calibration, config, game_side, tiles


def main():
    frame = cv2.imread("assets/testlab1.jpg")
    tabla = calibration.locate_table(frame)
    fila = tiles.detect(calibration.warp_zone(frame, tabla, config.GAME_ZONE_ROBOT_MM), tiles.RIGHT)
    assert len(fila) == 7

    # (n buscado, lado esperado, motivo esperado)
    casos = [
        (3, "left", None),
        (4, None, "Number 4 is at an end of the game the robot cannot reach"),
        (5, None, "Number 5 not found at the ends of the game"),   # solo está en el interior
        (0, None, "Number 0 not found at the ends of the game"),   # no está en la fila
        (6, None, "Number 6 not found at the ends of the game"),   # está en fichas del medio, que no cuentan
    ]
    for n, lado_esperado, motivo_esperado in casos:
        lugar, motivo = game_side.lado_del_juego(fila, n, tabla)
        assert (lugar.side if lugar else None) == lado_esperado, f"n={n}: lado {lugar and lugar.side}"
        assert motivo == motivo_esperado, f"n={n}: {motivo}"
        if lugar:
            assert calibration.reachable(lugar.distance_mm)
            print(f"n={n}: {lugar.side:5s} lugar={lugar.place_table.round(1)} a {lugar.distance_mm:.0f} mm de la base")
        else:
            print(f"n={n}: {motivo}")

    # Con una sola ficha en el juego, esa ficha es los dos extremos a la vez.
    # La última ficha de la fila vale 5 (izquierda) y 4 (derecha).
    sola = [max(fila, key=lambda t: t.center_px[0])]
    assert game_side.lado_del_juego(sola, 5, tabla)[0].side == "left"
    assert game_side.lado_del_juego(sola, 4, tabla)[1].endswith("cannot reach")
    print("ficha sola: OK")


if __name__ == "__main__":
    main()
