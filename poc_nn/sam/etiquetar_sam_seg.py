#!/usr/bin/env python3
"""Herramienta de etiquetado con SAM 2.1 -> Polígonos para YOLO Segmentation."""
import argparse
import glob
import os
import sys
import cv2
import numpy as np
from ultralytics import SAM

COLORES = [(170, 95, 0), (60, 170, 60), (40, 130, 230), (180, 60, 180), (30, 200, 220)]
EXTS = (".jpg", ".jpeg", ".png")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def es_video(ruta):
    return ruta.lower().endswith(VIDEO_EXTS)


def extraer_videos(videos, frame_out, cada, max_frames):
    """Extrae fotogramas espaciados de una lista de vídeos."""
    os.makedirs(frame_out, exist_ok=True)
    fotos_extraidas = []

    for video in videos:
        video = os.path.abspath(video)
        if not os.path.isfile(video):
            print(f"Vídeo no encontrado: {video}")
            continue

        stem = os.path.splitext(os.path.basename(video))[0]
        carpeta = os.path.join(frame_out, stem)
        os.makedirs(carpeta, exist_ok=True)

        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print(f"No se pudo abrir el vídeo: {video}")
            continue

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        indice, guardados = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if indice % cada == 0:
                ruta = os.path.join(carpeta, f"{stem}_frame{indice:06d}.png")
                if not os.path.exists(ruta):
                    cv2.imwrite(ruta, frame)
                fotos_extraidas.append(ruta)
                guardados += 1
                if max_frames and guardados >= max_frames:
                    break
            indice += 1
        cap.release()

        print(f"Vídeo {stem}: {guardados} fotogramas nuevos/guardados "
              f"(cada {cada} frames, {fps:.1f} fps, {total} frames)")

    return sorted(set(fotos_extraidas))


def leer_etiquetas_seg(ruta, w, h):
    """Lee un .txt YOLO-seg y devuelve [(clase, contorno_np_px)]."""
    piezas = []
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            for linea in f:
                p = linea.split()
                if len(p) >= 7:  # clase + al menos 3 puntos (6 coords)
                    c = int(p[0])
                    coords = np.array(list(map(float, p[1:])), dtype=np.float32).reshape(-1, 2)
                    coords[:, 0] *= w
                    coords[:, 1] *= h
                    piezas.append((c, coords.astype(np.int32)))
    return piezas


def escribir_etiquetas_seg(ruta, piezas, w, h):
    """Guarda los polígonos en formato YOLO-seg: clase x1 y1 x2 y2 ... normalizado [0, 1]."""
    with open(ruta, "w", encoding="utf-8") as f:
        for c, pol in piezas:
            # Simplificamos ligeramente el contorno para que el .txt no sea gigante pero mantenga la forma
            eps = 0.005 * cv2.arcLength(pol, True)
            approx = cv2.approxPolyDP(pol, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                approx = pol.reshape(-1, 2)
            coords_norm = []
            for x, y in approx:
                coords_norm.append(f"{min(max(x / w, 0.0), 1.0):.6f}")
                coords_norm.append(f"{min(max(y / h, 0.0), 1.0):.6f}")
            f.write(f"{c} " + " ".join(coords_norm) + "\n")


class EtiquetadorSeg:
    def __init__(self, fotos, salida, clases, modelo, ancho_max):
        self.fotos, self.salida, self.clases = fotos, salida, clases
        self.sam = SAM(modelo)
        self.ancho_max = ancho_max
        self.i, self.clase = 0, 0
        self.abrir(0)

    def abrir(self, i):
        self.i = i
        self.img = cv2.imread(self.fotos[i])
        self.h, self.w = self.img.shape[:2]
        self.escala, self.dx, self.dy = 1.0, 0, 0
        self.txt = os.path.join(self.salida, os.path.splitext(os.path.basename(self.fotos[i]))[0] + ".txt")
        self.piezas = leer_etiquetas_seg(self.txt, self.w, self.h)
        self.cancelar()

    def guardar(self):
        if self.piezas or os.path.exists(self.txt):
            escribir_etiquetas_seg(self.txt, self.piezas, self.w, self.h)

    def cancelar(self):
        self.puntos, self.signos, self.contorno = [], [], None
        self.caja_pista = None
        self.arrastre = None

    def anadir_punto(self, x, y, signo):
        self.puntos.append([int(x), int(y)])
        self.signos.append(signo)
        self.segmentar()

    def poner_caja(self, x1, y1, x2, y2):
        self.caja_pista = [int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2))]
        self.segmentar()

    def segmentar(self):
        if self.caja_pista is None and 1 not in self.signos:
            return
        pistas = {}
        if self.caja_pista is not None:
            pistas["bboxes"] = [self.caja_pista]
        if self.puntos:
            pistas["points"], pistas["labels"] = [self.puntos], [self.signos]
        try:
            r = self.sam(self.img, verbose=False, **pistas)[0]
        except Exception:
            r = self.sam(self.img, bboxes=[self.caja_pista], verbose=False)[0]

        if r.masks is None or len(r.masks.xy) == 0 or len(r.masks.xy[0]) < 3:
            self.contorno = None
            print("SAM no encontró contorno ahí; prueba otro clic.")
            return
        self.contorno = r.masks.xy[0].astype(np.int32)

    def aceptar(self):
        if self.contorno is not None and len(self.contorno) >= 3:
            self.piezas.append((self.clase, self.contorno))
            self.guardar()
        self.cancelar()

    def nombre(self, c):
        return self.clases[c] if c < len(self.clases) else f"clase {c}"

    def dibujar(self, ancho_v, alto_v):
        vis = self.img.copy()
        capa_guardadas = vis.copy()
        for c, pol in self.piezas:
            col = COLORES[c % len(COLORES)]
            cv2.fillPoly(capa_guardadas, [pol], col)
            cv2.polylines(vis, [pol], True, col, 2)
        vis = cv2.addWeighted(capa_guardadas, 0.35, vis, 0.65, 0)

        if self.contorno is not None:
            capa = vis.copy()
            cv2.fillPoly(capa, [self.contorno], (0, 255, 255))
            vis = cv2.addWeighted(capa, 0.45, vis, 0.55, 0)
            cv2.polylines(vis, [self.contorno], True, (255, 255, 255), 2)

        if self.caja_pista is not None:
            x1, y1, x2, y2 = self.caja_pista
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 2)
        for (x, y), s in zip(self.puntos, self.signos):
            cv2.circle(vis, (x, y), 5, (0, 200, 0) if s else (0, 0, 230), -1)

        cab = (f"{self.i + 1}/{len(self.fotos)} {os.path.basename(self.fotos[self.i])} | "
               f"clase {self.clase}: {self.nombre(self.clase)} | fichas: {len(self.piezas)}")
        self.escala = min(ancho_v / self.w, alto_v / self.h)
        nw, nh = max(1, round(self.w * self.escala)), max(1, round(self.h * self.escala))
        lienzo = np.full((alto_v, ancho_v, 3), 40, np.uint8)
        self.dx, self.dy = (ancho_v - nw) // 2, (alto_v - nh) // 2
        lienzo[self.dy:self.dy + nh, self.dx:self.dx + nw] = cv2.resize(vis, (nw, nh))
        if self.arrastre is not None:
            cv2.rectangle(lienzo, self.arrastre[:2], self.arrastre[2:], (0, 220, 255), 1)
        for grosor, color in ((4, (0, 0, 0)), (1, (255, 255, 255))):
            cv2.putText(lienzo, cab, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, grosor)
            cv2.putText(lienzo, "izq: si | der: no | arrastrar: caja | ESPACIO: guardar ficha | z: deshacer | a/d: foto | q: salir",
                        (10, alto_v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, grosor)
        return lienzo

    def a_foto(self, x, y):
        return (x - self.dx) / self.escala, (y - self.dy) / self.escala

    def dentro(self, x, y):
        fx, fy = self.a_foto(x, y)
        return 0 <= fx < self.w and 0 <= fy < self.h

    def raton(self, ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.inicio = (x, y) if self.dentro(x, y) else None
        elif ev == cv2.EVENT_MOUSEMOVE and getattr(self, "inicio", None) is not None:
            x0, y0 = self.inicio
            if abs(x - x0) > 8 or abs(y - y0) > 8:
                self.arrastre = (x0, y0, x, y)
        elif ev == cv2.EVENT_LBUTTONUP and getattr(self, "inicio", None) is not None:
            x0, y0 = self.inicio
            self.inicio = None
            fx0, fy0 = self.a_foto(x0, y0)
            fx, fy = self.a_foto(x, y)
            fx, fy = min(max(fx, 0), self.w - 1), min(max(fy, 0), self.h - 1)
            if self.arrastre is not None:
                self.arrastre = None
                self.poner_caja(fx0, fy0, fx, fy)
            else:
                self.anadir_punto(fx, fy, 1)
        elif ev == cv2.EVENT_RBUTTONDOWN and self.dentro(x, y):
            self.anadir_punto(*self.a_foto(x, y), 0)

    def tecla(self, k):
        if k in (ord("q"), 27):
            self.guardar()
            return False
        if ord("0") <= k <= ord("9"):
            self.clase = k - ord("0")
        elif k in (ord(" "), 13, 10):
            self.aceptar()
        elif k == ord("c"):
            self.cancelar()
        elif k == ord("z") and self.piezas:
            self.piezas.pop()
            self.guardar()
        elif k == ord("d") and self.i < len(self.fotos) - 1:
            self.guardar()
            self.abrir(self.i + 1)
        elif k == ord("a") and self.i > 0:
            self.guardar()
            self.abrir(self.i - 1)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("entrada", nargs="?", default="fotos",
                   help="Carpeta de imágenes, carpeta mixta, archivo de imagen o archivo de vídeo")
    p.add_argument("--out", default="etiquetas")
    p.add_argument("--clases", nargs="+", default=["domino"])
    p.add_argument("--modelo", default="sam2.1_t.pt", help="sam2.1_t.pt es rápido en CPU")
    p.add_argument("--ancho", type=int, default=1280)
    p.add_argument("--alto", type=int, default=760)
    p.add_argument("--video", nargs="+", default=[],
                   help="Uno o varios archivos de vídeo adicionales")
    p.add_argument("--frame-out", default=None,
                   help="Carpeta para guardar fotogramas extraídos (por defecto: frames junto a la entrada)")
    p.add_argument("--cada", type=int, default=30,
                   help="Extraer 1 fotograma cada N frames del vídeo")
    p.add_argument("--max-fotogramas", type=int, default=0,
                   help="Máximo de fotogramas a extraer por vídeo; 0 = sin límite")
    args = p.parse_args()

    entrada = os.path.abspath(args.entrada)
    fotos = []
    videos = list(args.video)

    if os.path.isfile(entrada):
        if entrada.lower().endswith(EXTS):
            fotos.append(entrada)
        elif es_video(entrada):
            videos.append(entrada)
    elif os.path.isdir(entrada):
        fotos.extend(
            f for f in glob.glob(os.path.join(entrada, "*"))
            if f.lower().endswith(EXTS)
        )
        videos.extend(
            f for f in glob.glob(os.path.join(entrada, "*"))
            if es_video(f)
        )

    if args.frame_out:
        frame_out = os.path.abspath(args.frame_out)
    elif os.path.isdir(entrada):
        frame_out = os.path.join(entrada, "frames")
    else:
        frame_out = os.path.join(os.path.dirname(entrada), "frames")

    if args.cada < 1:
        p.error("--cada debe ser mayor que cero")

    if videos:
        extraidas = extraer_videos(videos, frame_out, args.cada, args.max_fotogramas)
        fotos.extend(extraidas)

    fotos = sorted(set(f for f in fotos if os.path.isfile(f)))
    if not fotos:
        sys.exit(f"No hay imágenes ni vídeos utilizables en {args.entrada}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "clases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(args.clases) + "\n")

    et = EtiquetadorSeg(fotos, args.out, args.clases, args.modelo, args.ancho)
    cv2.namedWindow("Etiquetar", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Etiquetar", args.ancho, args.alto)
    cv2.setMouseCallback("Etiquetar", et.raton)
    while True:
        try:
            _, _, aw, ah = cv2.getWindowImageRect("Etiquetar")
            tam = (aw, ah) if aw > 0 and ah > 0 else (args.ancho, args.alto)
        except cv2.error:
            tam = (args.ancho, args.alto)
        cv2.imshow("Etiquetar", et.dibujar(*tam))
        k = cv2.waitKey(30) & 0xFF
        if k != 255 and not et.tecla(k):
            break
        if cv2.getWindowProperty("Etiquetar", cv2.WND_PROP_VISIBLE) < 1:
            et.guardar()
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()