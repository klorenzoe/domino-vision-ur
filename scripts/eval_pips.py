"""Evalúa read_half contra las etiquetas hechas a mano (P3).

Compara lo que lee pips.read_half con data/labels.json y muestra:
  - la exactitud (% de mitades correctas),
  - la matriz de confusión 0..6 (filas = valor real, columnas = valor leído),
  - la lista de errores, con su confianza.

Uso:
    python -m scripts.eval_pips             # solo muestra resultados
    python -m scripts.eval_pips --guardar   # además guarda evidencia en output/debug_pips/

Con --guardar, por cada mitad se guarda una imagen con 3 paneles:
  1. la mitad original,
  2. la máscara de lo oscuro (primer filtro),
  3. el resultado: puntos aceptados en verde, manchas rechazadas en rojo.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src import calibration, pips, tiles

ARCHIVO_ETIQUETAS = "data/labels.json"
CARPETA_EVIDENCIA = Path("output/debug_pips")
AMPLIACION = 8  # se agranda cada panel para ver bien los puntos
VERDE = (0, 200, 0)
ROJO = (0, 0, 255)


def agrandar(imagen):
    """Agranda una imagen sin suavizarla, para ver los pixeles reales."""
    return cv2.resize(imagen, None, fx=AMPLIACION, fy=AMPLIACION, interpolation=cv2.INTER_NEAREST)


def dibujar_contornos(imagen, contornos, color):
    """Dibuja contornos sobre una imagen ya agrandada (los contornos están en escala 1)."""
    for contorno in contornos:
        cv2.drawContours(imagen, [contorno * AMPLIACION], -1, color, 2)


def guardar_evidencia(mitad, nombre_archivo, real, leido, carpeta=CARPETA_EVIDENCIA):
    """Guarda la imagen de 3 paneles de una mitad (original | máscara | resultado).

    `carpeta` es donde se guarda; por defecto output/debug_pips/.
    """
    mascara, puntos, rechazadas = pips.clasificar_manchas(mitad)

    panel_original = agrandar(mitad)
    panel_mascara = agrandar(cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR))
    panel_resultado = agrandar(mitad)
    dibujar_contornos(panel_resultado, puntos, VERDE)
    dibujar_contornos(panel_resultado, [contorno for contorno, _ in rechazadas], ROJO)

    imagen = cv2.hconcat([panel_original, panel_mascara, panel_resultado])

    # Franja de texto arriba: qué se esperaba y qué se leyó.
    estado = "OK" if leido == real else "ERROR"
    texto = f"real={real} leido={leido} {estado}  (verde=punto, rojo=rechazada)"
    franja = np.full((28, imagen.shape[1], 3), 40, dtype=np.uint8)
    cv2.putText(franja, texto, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(carpeta / nombre_archivo), cv2.vconcat([franja, imagen]))


def evaluar_imagen(ruta_imagen, fichas_etiquetadas, matriz, errores, guardar):
    """Lee todas las mitades etiquetadas de una imagen y anota los resultados.

    Suma cada resultado en `matriz` y agrega los fallos a la lista `errores`.
    Devuelve cuántas mitades evaluó.
    """
    # Mismo camino que el pipeline: rectificar (P1) y detectar fichas (P2).
    rectificada = calibration.rectify(cv2.imread(ruta_imagen))[0]
    fichas = tiles.detect_tiles(rectificada)

    evaluadas = 0
    for numero, valores_reales in fichas_etiquetadas.items():
        ficha = fichas[int(numero)]
        for nombre_mitad, mitad in zip("ab", ficha.halves):
            real = valores_reales[nombre_mitad]
            leido, confianza = pips.read_half(mitad)
            matriz[real][leido] += 1
            evaluadas += 1

            if leido != real:
                errores.append((ruta_imagen, numero, nombre_mitad, real, leido, confianza))
            if guardar:
                nombre_archivo = f"tile_{int(numero):02d}_half{nombre_mitad.upper()}.png"
                guardar_evidencia(mitad, nombre_archivo, real, leido)
    return evaluadas


def mostrar_resultados(matriz, errores, total):
    """Imprime la exactitud, la matriz de confusión y la lista de errores."""
    correctas = int(np.trace(matriz))
    print(f"Exactitud: {correctas}/{total} = {100 * correctas / total:.1f} %\n")

    print("Matriz de confusión (filas = real, columnas = leído):")
    print("       " + " ".join(f"{c:3d}" for c in range(7)))
    for real in range(7):
        print(f"real {real} " + " ".join(f"{matriz[real][c]:3d}" for c in range(7)))

    print(f"\nErrores ({len(errores)}):")
    for ruta_imagen, numero, nombre_mitad, real, leido, confianza in errores:
        print(f"  {ruta_imagen} ficha #{numero} mitad {nombre_mitad.upper()}: real={real} leído={leido} conf={confianza:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evalúa la lectura de puntos.")
    parser.add_argument("--guardar", action="store_true", help="guarda imágenes de evidencia en output/debug_pips/")
    args = parser.parse_args()

    with open(ARCHIVO_ETIQUETAS) as archivo:
        etiquetas = json.load(archivo)

    if args.guardar:
        CARPETA_EVIDENCIA.mkdir(parents=True, exist_ok=True)

    matriz = np.zeros((7, 7), dtype=int)  # [real][leido]
    errores = []
    total = 0

    for ruta_imagen, fichas_etiquetadas in etiquetas.items():
        if ruta_imagen.startswith("_"):
            continue  # es una nota, no una imagen
        total += evaluar_imagen(ruta_imagen, fichas_etiquetadas, matriz, errores, args.guardar)

    mostrar_resultados(matriz, errores, total)
    if args.guardar:
        print(f"\nEvidencia guardada en {CARPETA_EVIDENCIA}/")


if __name__ == "__main__":
    main()
