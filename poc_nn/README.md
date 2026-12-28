# PoC de visión neuronal para dominó

Prueba de concepto para segmentar fichas individuales con YOLO-seg. SAM ayuda a
proponer polígonos, que deben revisarse antes del entrenamiento. YOLO detecta las
fichas, pero no lee sus puntos ni decide la acción del robot UR; el pipeline
clásico sigue siendo la referencia hasta validar la PoC.

La [guía del equipo](GUIA_ENTRENAMIENTO.md) contiene el procedimiento completo,
comandos, criterios de etiquetado y pasos de evaluación.

## Estructura

```text
poc_nn/
  README.md
  GUIA_ENTRENAMIENTO.md
  requirements.txt
  sam/                         # origen de imágenes, anotación asistida y pesos SAM
    etiquetar_sam_seg.py
    images/                    # imágenes fuente seleccionadas para anotación
    annotations/               # polígonos revisados y clases.txt
    weights/sam2.1_t.pt
  yolo/                        # todo lo específico de YOLO
    preparar_dataset_seg.py
    train_yolo_seg.py
    predict_yolo_seg.py
    data.yaml.example
    weights/yolo11n-seg.pt
    data/domino/               # dataset generado (images/, labels/, data.yaml)
    predictions/               # vistas previas
    runs/
      archive/                 # corrida anterior, conservada como referencia
      segment/                 # resultados de nuevas corridas
```

## Inicio rápido

Desde la raíz del repositorio, instala dependencias:

```powershell
.\.venv\Scripts\python.exe -m pip install -r poc_nn\requirements.txt
```

Anota imágenes con SAM:

```powershell
.\.venv\Scripts\python.exe poc_nn\sam\etiquetar_sam_seg.py `
  poc_nn\sam\images `
  --out poc_nn\sam\annotations `
  --modelo poc_nn\sam\weights\sam2.1_t.pt
```

También puedes etiquetar vídeos o mezclar imágenes y vídeos. Los fotogramas
extraídos se guardan en una subcarpeta `frames` y se añaden al etiquetador:

```powershell
# Un vídeo
.\.venv\Scripts\python.exe poc_nn\sam\etiquetar_sam_seg.py `
  poc_nn\sam\videos\sesion01.mp4 `
  --out poc_nn\sam\annotations `
  --modelo poc_nn\sam\weights\sam2.1_t.pt `
  --cada 30 `
  --frame-out poc_nn\sam\frames

# Carpeta con imágenes y vídeos
.\.venv\Scripts\python.exe poc_nn\sam\etiquetar_sam_seg.py `
  poc_nn\capturas `
  --out poc_nn\sam\annotations `
  --modelo poc_nn\sam\weights\sam2.1_t.pt `
  --cada 30
```

`--cada 30` significa aproximadamente 1 fotograma por segundo en un vídeo de
30 fps. Usa `--max-fotogramas` para limitar la cantidad por vídeo.

Valida las etiquetas y la división antes de generar el dataset. `sam\frames`
puede contener fotogramas todavía sin anotar; usa la carpeta seleccionada
`sam\images`, donde cada imagen debe tener un `.txt` correspondiente en
`sam\annotations`:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\preparar_dataset_seg.py `
  poc_nn\sam\images `
  poc_nn\sam\annotations `
  --val 01_VIDEO_frame003810 `
  --test 01_VIDEO_frame003660 `
  --out poc_nn\yolo\data\domino `
  --check-only
```

Si la comprobación es correcta, repite el comando con `--overwrite` en lugar de
`--check-only`; esto reemplaza todo `poc_nn\yolo\data\domino`. El generador copia
los pares al dataset organizado en `images` y `labels`; no mueve los archivos
fuente de `sam`.

Entrena y haz una comprobación visual con una imagen:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\train_yolo_seg.py `
  --data poc_nn\yolo\data\domino\data.yaml `
  --epochs 100 --imgsz 960

.\.venv\Scripts\python.exe poc_nn\yolo\predict_yolo_seg.py `
  --weights poc_nn\yolo\runs\segment\domino-seg\weights\best.pt `
  --source poc_nn\sam\images\01_VIDEO_frame004500.png `
  --output poc_nn\yolo\predictions\01_VIDEO_frame004500_yolo.png `
  --conf 0.25
```

## Estado y límites

Una predicción sobre una imagen y un split con una imagen de validación/prueba
sirven para comprobar el flujo, no para evaluar generalización. Para una
evaluación fiable, separa sesiones o vídeos completos y usa varios ejemplos en
cada conjunto.
El `data.yaml` generado incluye la ruta local de este equipo; cada compañero debe
generar su propio archivo con el script de preparación. Antes de integrar YOLO con
el robot, recopila más sesiones, revisa los falsos positivos y compara con el
pipeline clásico sobre un conjunto de prueba independiente.

## Comparar el backend YOLO sin reemplazar el clásico

El CLI usa la visión clásica por defecto. Para comparar YOLO-seg en una foto,
instala primero las dependencias opcionales indicadas arriba y especifica
`--vision nn` junto con un checkpoint entrenado con la única clase `domino`:

```powershell
.\.venv\Scripts\python.exe -m src.main `
  --image assets\20261211-171954-n5.jpg `
  --number 5 `
  --vision classic

.\.venv\Scripts\python.exe -m src.main `
  --image assets\20261211-171954-n5.jpg `
  --number 5 `
  --vision nn `
  --weights poc_nn\yolo\runs\segment\domino-seg\weights\best.pt `
  --conf 0.25 `
  --imgsz 960
```

La primera orden conserva el segmentador clásico; la segunda activa el adaptador
neuronal de [src/neural_tiles.py](../src/neural_tiles.py). YOLO solo aporta las cajas
de las fichas: el adaptador proyecta cada máscara a la vista cenital de la zona de
juego y de la del pool, y `src/tiles.py` lee los puntos igual que en la ruta clásica.
La respuesta tiene el mismo contrato (`contract/topics.md`) con cualquiera de los dos.
En el nodo de ROS se elige con `--yolo`:

```powershell
.\.venv\Scripts\python.exe -m scripts.domino_node --yolo --weights poc_nn\yolo\runs\segment\domino-seg\weights\best.pt
```

No se modifica el modelo clásico ni se instala Ultralytics como dependencia
obligatoria del proyecto: el peso se carga solo al elegir YOLO. El resultado actual
es experimental y no debe usarse para mover el robot sin evaluación independiente
y calibración válida.
