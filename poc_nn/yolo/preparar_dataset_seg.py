#!/usr/bin/env python3
"""Valida y organiza imágenes y polígonos para un dataset YOLO-seg."""
from __future__ import annotations

import argparse
import collections
import math
import shutil
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SCRIPT_DIR = Path(__file__).resolve().parent


def nombre_grupo(imagen: Path) -> str:
    """Agrupa fotogramas por vídeo o capturas por el prefijo anterior al guion bajo."""
    if "_frame" in imagen.stem:
        return imagen.stem.split("_frame", maxsplit=1)[0]
    return imagen.stem.split("_", maxsplit=1)[0]


def validar_etiqueta(ruta: Path, cantidad_clases: int) -> None:
    """Comprueba clase y coordenadas normalizadas de cada polígono YOLO-seg."""
    for numero_linea, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), start=1):
        valores = linea.split()
        if not valores:
            continue
        try:
            clase = int(valores[0])
            coordenadas = [float(valor) for valor in valores[1:]]
        except ValueError as error:
            raise ValueError(f"{ruta}:{numero_linea}: clase o coordenada no numérica") from error

        if not 0 <= clase < cantidad_clases:
            raise ValueError(
                f"{ruta}:{numero_linea}: clase {clase} fuera de rango "
                f"(0-{cantidad_clases - 1})"
            )
        if len(coordenadas) < 6 or len(coordenadas) % 2:
            raise ValueError(
                f"{ruta}:{numero_linea}: cada polígono requiere al menos 3 pares x,y"
            )
        if not all(math.isfinite(valor) and 0.0 <= valor <= 1.0 for valor in coordenadas):
            raise ValueError(f"{ruta}:{numero_linea}: coordenadas fuera del rango [0, 1]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valida anotaciones y crea la estructura de un dataset YOLO-seg."
    )
    parser.add_argument("fotos", nargs="?", default="fotos", help="carpeta con imágenes")
    parser.add_argument("etiquetas", nargs="?", default="etiquetas", help="carpeta con .txt YOLO-seg")
    parser.add_argument(
        "--val",
        nargs="+",
        default=[],
        metavar="GRUPO_O_IMAGEN",
        help="grupos completos o nombres base de imágenes para validación",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        default=[],
        metavar="GRUPO_O_IMAGEN",
        help="grupos completos o nombres base de imágenes para prueba",
    )
    parser.add_argument(
        "--out",
        default=str(SCRIPT_DIR / "data" / "domino"),
        help="directorio del dataset generado",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="reemplaza por completo el directorio de salida si ya contiene archivos",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="valida pares, polígonos y particiones sin escribir archivos",
    )
    args = parser.parse_args()

    fotos_dir = Path(args.fotos).resolve()
    etiquetas_dir = Path(args.etiquetas).resolve()
    salida_argumento = Path(args.out)
    if salida_argumento.is_symlink():
        parser.error(f"No se admite una ruta de salida que sea enlace simbólico: {salida_argumento}")
    salida_dir = salida_argumento.resolve()
    for ruta, nombre in ((fotos_dir, "fotos"), (etiquetas_dir, "etiquetas")):
        if not ruta.is_dir():
            parser.error(f"No existe la carpeta de {nombre}: {ruta}")
        if salida_dir == ruta or salida_dir in ruta.parents or ruta in salida_dir.parents:
            parser.error(f"La salida no debe coincidir ni estar dentro de {nombre}: {ruta}")

    fichero_clases = etiquetas_dir / "clases.txt"
    clases = (
        [linea.strip() for linea in fichero_clases.read_text(encoding="utf-8").splitlines() if linea.strip()]
        if fichero_clases.is_file()
        else ["domino"]
    )
    if not clases:
        parser.error(f"No hay nombres de clase en {fichero_clases}")

    imagenes = sorted(
        ruta
        for ruta in fotos_dir.iterdir()
        if ruta.is_file() and ruta.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not imagenes:
        parser.error(f"No hay imágenes en {fotos_dir}")

    nombres_imagenes = [imagen.stem for imagen in imagenes]
    if len(nombres_imagenes) != len(set(nombres_imagenes)):
        parser.error("Hay imágenes con el mismo nombre base y extensiones distintas.")

    etiquetas = {ruta.stem: ruta for ruta in etiquetas_dir.glob("*.txt") if ruta.name != "clases.txt"}
    faltantes = [imagen.name for imagen in imagenes if imagen.stem not in etiquetas]
    conjuntos_imagenes = set(nombres_imagenes)
    sobrantes = sorted(nombre for nombre in etiquetas if nombre not in conjuntos_imagenes)
    if faltantes or sobrantes:
        detalles = []
        if faltantes:
            detalles.append("imágenes sin etiqueta: " + ", ".join(faltantes))
        if sobrantes:
            detalles.append("etiquetas sin imagen: " + ", ".join(f"{nombre}.txt" for nombre in sobrantes))
        parser.error("; ".join(detalles))

    try:
        for etiqueta in etiquetas.values():
            validar_etiqueta(etiqueta, len(clases))
    except ValueError as error:
        parser.error(str(error))

    grupos = {nombre_grupo(imagen) for imagen in imagenes}
    nombres = {imagen.stem for imagen in imagenes}
    selectores_val = set(args.val)
    selectores_test = set(args.test)
    desconocidos = (selectores_val | selectores_test) - grupos - nombres
    if desconocidos:
        parser.error(
            "Grupos o imágenes sin coincidencias: " + ", ".join(sorted(desconocidos))
        )

    imagenes_val = {
        imagen
        for imagen in imagenes
        if imagen.stem in selectores_val or nombre_grupo(imagen) in selectores_val
    }
    imagenes_test = {
        imagen
        for imagen in imagenes
        if imagen.stem in selectores_test or nombre_grupo(imagen) in selectores_test
    }
    if imagenes_val & imagenes_test:
        parser.error("Una o más imágenes quedaron asignadas a validación y prueba.")

    particiones: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for indice, imagen in enumerate(imagenes):
        if imagen in imagenes_test:
            parte = "test"
        elif imagen in imagenes_val:
            parte = "val"
        elif selectores_val or selectores_test:
            parte = "train"
        elif len(imagenes) >= 3 and indice == len(imagenes) - 1:
            parte = "test"
        elif len(imagenes) >= 3 and indice == len(imagenes) - 2:
            parte = "val"
        else:
            parte = "train"
        particiones[parte].append(imagen)

    if not particiones["train"] or not particiones["val"]:
        parser.error("El dataset necesita al menos una imagen de entrenamiento y una de validación.")

    if salida_dir.exists() and not salida_dir.is_dir():
        parser.error(f"La ruta de salida no es una carpeta: {salida_dir}")
    tiene_contenido = salida_dir.is_dir() and any(salida_dir.iterdir())
    if tiene_contenido and not args.overwrite and not args.check_only:
        parser.error(
            f"La salida ya contiene archivos: {salida_dir}. "
            "Usa --overwrite para reemplazarla explícitamente."
        )

    cuenta = collections.Counter({parte: len(archivos) for parte, archivos in particiones.items()})
    print(
        f"Dataset validado: train={cuenta['train']}, val={cuenta['val']}, "
        f"test={cuenta['test']}; clases={len(clases)}"
    )
    if args.check_only:
        return

    if tiene_contenido:
        shutil.rmtree(salida_dir)
    for parte, archivos in particiones.items():
        imagenes_salida = salida_dir / "images" / parte
        etiquetas_salida = salida_dir / "labels" / parte
        imagenes_salida.mkdir(parents=True, exist_ok=True)
        etiquetas_salida.mkdir(parents=True, exist_ok=True)
        for imagen in archivos:
            shutil.copy2(imagen, imagenes_salida / imagen.name)
            shutil.copy2(etiquetas[imagen.stem], etiquetas_salida / etiquetas[imagen.stem].name)

    datos = {
        "path": str(salida_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(clases)),
    }
    (salida_dir / "data.yaml").write_text(
        yaml.safe_dump(datos, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Dataset escrito en: {salida_dir}")


if __name__ == "__main__":
    main()
