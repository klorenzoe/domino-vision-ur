"""Pruebas del lado del juego (P3), sobre la cadena real de assets/scene.png.

En esa escena (comprobado mirando la imagen):
  - el extremo izquierdo es la ficha #09 y su mitad exterior (izquierda) tiene 5,
  - el extremo derecho es la ficha #00 y su mitad exterior (derecha) tiene 3,
  - el 4 está en las mitades interiores de esos dos extremos: no cuenta.

Uso:
    python -m scripts.test_game_side
"""
import cv2

from src import calibration, game_side, tiles


def main():
    rectificada = calibration.rectify(cv2.imread("assets/scene.png"))[0]
    todas = tiles.detect_tiles(rectificada)
    # La cadena son las fichas con reliable=False (P4 usará las zonas para esto).
    cadena = [ficha for ficha in todas if not ficha.reliable]
    assert len(cadena) == 10

    # (n buscado, lado esperado, valores esperados izquierda → derecha)
    casos = [
        (5, "left", [5, 4]),
        (3, "right", [4, 3]),
        (4, None, None),   # solo está en el interior
        (0, None, None),   # no está en la cadena
        (6, None, None),   # está en fichas del medio, que no cuentan
    ]
    for n, lado_esperado, valores_esperados in casos:
        resultado = game_side.lado_del_juego(cadena, n)
        assert resultado["side"] == lado_esperado, f"n={n}: lado {resultado['side']}"
        assert resultado["values"] == valores_esperados, f"n={n}: valores {resultado['values']}"
        if lado_esperado is not None:
            assert resultado["robot_side"] != lado_esperado
            assert resultado["reliable"] is False
            assert 0.0 <= resultado["confidence"] <= 1.0
            print(f"n={n}: {resultado['side']:5s} valores={resultado['values']} "
                  f"angulo={resultado['angle_deg']:.1f} confianza={resultado['confidence']:.2f}")
        else:
            print(f"n={n}: no está en los extremos")

    # Con una sola ficha en el juego, esa ficha es los dos extremos a la vez.
    # La ficha #09 vale 5 (izquierda) y 4 (derecha).
    ficha_09 = [cadena[9]]
    assert game_side.lado_del_juego(ficha_09, 5)["side"] == "left"
    assert game_side.lado_del_juego(ficha_09, 4)["side"] == "right"
    print("ficha sola: OK")

    # Si el mismo número está en los dos extremos, gana la izquierda (decisión #16).
    # La ficha #08 es doble (3|3): el 3 está a la izquierda y a la derecha.
    ficha_08 = [cadena[8]]
    assert game_side.lado_del_juego(ficha_08, 3)["side"] == "left"
    print("mismo número en los dos extremos -> left: OK")

    # Lista vacía: no hay juego.
    assert game_side.lado_del_juego([], 4)["side"] is None
    print("lista vacía: OK")


if __name__ == "__main__":
    main()
