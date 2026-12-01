"""Prueba de robustez de read_half (P3).

Toma las mitades etiquetadas en data/labels.json, les aplica alteraciones que
podrían pasar en la realidad (más o menos luz, ruido, sombra, desenfoque, otro
tamaño, giro de 180°) y comprueba si read_half sigue contando bien.

Las alteraciones se hacen sobre cada recorte, no sobre la foto completa, para
medir SOLO la lectura de puntos y no el trabajo de las demás partes.

Uso:
    python -m scripts.robust_pips             # tabla con la exactitud por alteración
    python -m scripts.robust_pips --guardar   # además guarda evidencia de los fallos
                                              # en output/debug_pips_robust/
"""
import argparse
import json

import cv2
import numpy as np

from scripts.eval_pips import ARCHIVO_ETIQUETAS, guardar_evidencia
from src import calibration, pips, tiles

CARPETA_EVIDENCIA = "output/debug_pips_robust"

# Para que el ruido sea siempre el mismo y los resultados se puedan repetir.
SEMILLA = 0


# ---------------------------------------------------------------------------
# Alteraciones. Cada una recibe una mitad (imagen BGR) y devuelve otra del mismo tipo.
# ---------------------------------------------------------------------------

def cambiar_brillo(factor):
    """Multiplica el brillo: factor < 1 oscurece, factor > 1 aclara."""
    def alterar(mitad):
        resultado = mitad.astype(np.float32) * factor
        return np.clip(resultado, 0, 255).astype(np.uint8)
    return alterar


def cambiar_contraste(factor):
    """Acerca (factor < 1) o aleja (factor > 1) los grises del valor medio."""
    def alterar(mitad):
        resultado = (mitad.astype(np.float32) - 128) * factor + 128
        return np.clip(resultado, 0, 255).astype(np.uint8)
    return alterar


def agregar_ruido(sigma):
    """Suma ruido gaussiano; sigma es cuánto varía cada pixel."""
    def alterar(mitad):
        generador = np.random.default_rng(SEMILLA)
        ruido = generador.normal(0, sigma, mitad.shape)
        return np.clip(mitad.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
    return alterar


def desenfocar(tamano):
    """Desenfoque; tamano es el ancho (impar) de la ventana."""
    def alterar(mitad):
        return cv2.GaussianBlur(mitad, (tamano, tamano), 0)
    return alterar


def agregar_sombra(minimo):
    """Oscurece la mitad con una rampa: de brillo normal (1.0) a `minimo` en el otro lado."""
    def alterar(mitad):
        ancho = mitad.shape[1]
        rampa = np.linspace(1.0, minimo, ancho, dtype=np.float32)  # un valor por columna
        resultado = mitad.astype(np.float32) * rampa[None, :, None]
        return np.clip(resultado, 0, 255).astype(np.uint8)
    return alterar


def cambiar_tamano(factor):
    """Agranda o achica la mitad (cambia el tamaño en pixeles de los puntos)."""
    def alterar(mitad):
        return cv2.resize(mitad, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)
    return alterar


def girar_grados(grados):
    """Gira la mitad unos grados alrededor de su centro (los bordes se rellenan repitiendo el borde)."""
    def alterar(mitad):
        alto, ancho = mitad.shape[:2]
        matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), grados, 1.0)
        return cv2.warpAffine(mitad, matriz, (ancho, alto), borderMode=cv2.BORDER_REPLICATE)
    return alterar


def girar_180(mitad):
    """Gira la mitad 180°. Contar puntos no debe depender de cómo salga el recorte."""
    return cv2.rotate(mitad, cv2.ROTATE_180)


def sin_cambios(mitad):
    """Referencia: la mitad tal cual (debe dar lo mismo que eval_pips)."""
    return mitad


ALTERACIONES = [
    ("original", sin_cambios),
    ("brillo x0.6", cambiar_brillo(0.6)),
    ("brillo x0.8", cambiar_brillo(0.8)),
    ("brillo x1.2", cambiar_brillo(1.2)),
    ("contraste x0.6", cambiar_contraste(0.6)),
    ("contraste x1.4", cambiar_contraste(1.4)),
    ("ruido sigma 5", agregar_ruido(5)),
    ("ruido sigma 10", agregar_ruido(10)),
    ("ruido sigma 20", agregar_ruido(20)),
    ("desenfoque 3", desenfocar(3)),
    ("desenfoque 5", desenfocar(5)),
    ("sombra hasta 0.7", agregar_sombra(0.7)),
    ("sombra hasta 0.5", agregar_sombra(0.5)),
    ("tamano x0.8", cambiar_tamano(0.8)),
    ("tamano x1.2", cambiar_tamano(1.2)),
    ("giro 180", girar_180),
    # --- Giros ligeros ---
    ("giro -10 grados", girar_grados(-10)),
    ("giro 10 grados", girar_grados(10)),
    ("giro 20 grados", girar_grados(20)),
    # --- Niveles más duros: buscan dónde empieza a fallar ---
    ("brillo x0.5", cambiar_brillo(0.5)),
    ("brillo x0.4", cambiar_brillo(0.4)),
    ("brillo x0.3", cambiar_brillo(0.3)),
    ("brillo x1.5", cambiar_brillo(1.5)),
    ("contraste x0.4", cambiar_contraste(0.4)),
    ("contraste x0.3", cambiar_contraste(0.3)),
    ("ruido sigma 30", agregar_ruido(30)),
    ("ruido sigma 40", agregar_ruido(40)),
    ("ruido sigma 60", agregar_ruido(60)),
    ("desenfoque 7", desenfocar(7)),
    ("desenfoque 9", desenfocar(9)),
    ("sombra hasta 0.3", agregar_sombra(0.3)),
    ("sombra hasta 0.2", agregar_sombra(0.2)),
    ("tamano x0.7", cambiar_tamano(0.7)),
    ("tamano x0.6", cambiar_tamano(0.6)),
    ("tamano x0.5", cambiar_tamano(0.5)),
    ("tamano x1.5", cambiar_tamano(1.5)),
    ("tamano x2.0", cambiar_tamano(2.0)),
]


# ---------------------------------------------------------------------------
# Carga de datos y evaluación
# ---------------------------------------------------------------------------

def cargar_mitades_etiquetadas():
    """Devuelve una lista de (nombre, mitad, valor_real) con todas las mitades etiquetadas."""
    with open(ARCHIVO_ETIQUETAS) as archivo:
        etiquetas = json.load(archivo)

    mitades = []
    for ruta_imagen, fichas_etiquetadas in etiquetas.items():
        if ruta_imagen.startswith("_"):
            continue  # es una nota, no una imagen
        rectificada = calibration.rectify(cv2.imread(ruta_imagen))[0]
        fichas = tiles.detect_tiles(rectificada)
        for numero, valores_reales in fichas_etiquetadas.items():
            ficha = fichas[int(numero)]
            for nombre_mitad, mitad in zip("ab", ficha.halves):
                nombre = f"tile_{int(numero):02d}_half{nombre_mitad.upper()}"
                mitades.append((nombre, mitad, valores_reales[nombre_mitad]))
    return mitades


def probar_alteracion(nombre_alteracion, alterar, mitades, guardar):
    """Aplica una alteración a todas las mitades. Devuelve (correctas, lista de fallos)."""
    correctas = 0
    fallos = []
    for nombre, mitad, real in mitades:
        mitad_alterada = alterar(mitad)
        leido, _ = pips.read_half(mitad_alterada)
        if leido == real:
            correctas += 1
            continue
        fallos.append(f"{nombre} (real {real}, leído {leido})")
        if guardar:
            etiqueta = nombre_alteracion.replace(" ", "_").replace(".", "")
            guardar_evidencia(mitad_alterada, f"{etiqueta}__{nombre}.png", real, leido, CARPETA_EVIDENCIA)
    return correctas, fallos


def main():
    parser = argparse.ArgumentParser(description="Prueba de robustez de la lectura de puntos.")
    parser.add_argument("--guardar", action="store_true", help=f"guarda los fallos en {CARPETA_EVIDENCIA}/")
    args = parser.parse_args()

    mitades = cargar_mitades_etiquetadas()
    total = len(mitades)

    print(f"{'alteración':<20} {'aciertos':>10}   fallos")
    for nombre_alteracion, alterar in ALTERACIONES:
        correctas, fallos = probar_alteracion(nombre_alteracion, alterar, mitades, args.guardar)
        resumen = f"{correctas}/{total}"
        detalle = ", ".join(fallos[:4]) + (" ..." if len(fallos) > 4 else "")
        print(f"{nombre_alteracion:<20} {resumen:>10}   {detalle}")

    if args.guardar:
        print(f"\nEvidencia de los fallos en {CARPETA_EVIDENCIA}/")


if __name__ == "__main__":
    main()
