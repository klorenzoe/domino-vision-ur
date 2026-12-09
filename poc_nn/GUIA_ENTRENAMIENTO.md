# Guía de etiquetado y entrenamiento YOLO-seg

Guía reproducible para que cualquier integrante del equipo pueda preparar el
entorno, etiquetar fichas con ayuda de SAM, generar un dataset válido y entrenar
YOLO-seg. Los comandos de Windows están pensados para ejecutarse desde la raíz
del repositorio en PowerShell.

## Alcance y estado

El modelo detecta y separa fichas como instancias. Esta PoC todavía no lee los
puntos, no determina qué ficha jugar y no entrega una pose al robot. El flujo
clásico sigue siendo la referencia mientras se completa la evaluación.

El conjunto local contiene imágenes seleccionadas de un vídeo y sus anotaciones.
Sirve para comprobar el flujo técnico, no para medir el rendimiento en escenas
nuevas; las imágenes de un mismo vídeo son muy parecidas entre sí.

## 1. Preparar el equipo

Requisitos:

- Windows 10/11 y Python 3.10 o superior.
- El repositorio clonado y una terminal PowerShell abierta en su raíz.
- Espacio libre para dependencias, pesos y resultados.
- Una GPU NVIDIA es opcional; se puede entrenar en CPU, aunque será más lento.

Crear el entorno e instalar las dependencias del proyecto y de la PoC:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r poc_nn\requirements.txt
```

Si `.venv` ya existe, no hace falta volver a crearla. Comprueba que se está
usando el Python correcto:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import ultralytics, yaml; print('Dependencias OK')"
```

Comprueba también que estén disponibles los pesos indicados por los comandos:

- YOLO inicial: `poc_nn\yolo\weights\yolo11n-seg.pt`
- SAM para anotación: `poc_nn\sam\weights\sam2.1_t.pt`

Si el equipo no tiene uno de estos archivos, debe obtenerlo desde el recurso
compartido acordado o indicar su ubicación con `--model` / `--modelo`. No
reemplacen el peso inicial por `best.pt`: ese archivo es un resultado entrenado.

La estructura de carpetas está resumida en el [README de la PoC](README.md).

## 2. Organizar las capturas

Guarden en `poc_nn\sam\images` las imágenes que sí van a usar y anotar. Para cada
imagen de esa carpeta debe existir un archivo `.txt` con el mismo nombre base en
`poc_nn\sam\annotations`; por ejemplo:

```text
images\sesion01_0001.png
annotations\sesion01_0001.txt
```

El grupo se identifica por el prefijo del nombre: para fotogramas llamados
`01_VIDEO_frame000030.png`, el grupo es `01_VIDEO`; en otros nombres, se usa el
texto anterior al primer `_` (por ejemplo, `sesion01` en
`sesion01_0001.png`). Mantengan todas las imágenes de una misma sesión o vídeo
en el mismo grupo, así no se filtran fotogramas casi idénticos entre
entrenamiento y prueba. Usen varios grupos independientes, por ejemplo
`sesion01_0001.png`, `sesion02_0001.png` y `sesion03_0001.png`.

Al extraer un vídeo, `poc_nn\sam\frames\<video>` puede contener muchos
fotogramas que todavía no tienen anotación. No pasen esa carpeta directamente al
generador salvo que cada fotograma tenga su `.txt` correspondiente: el
generador exige parejas completas. En este repositorio, los 73 fotogramas
anotados ya están seleccionados en `poc_nn\sam\images`, con sus `.txt` en
`poc_nn\sam\annotations`.

Incluyan diversidad real: fichas sueltas y en cadena, diferentes orientaciones
y posiciones, oclusiones parciales, sombras e iluminación. Es preferible tener
imágenes distintas y bien anotadas que muchos fotogramas consecutivos casi
iguales. Como meta inicial, recopilen al menos un centenar de imágenes de varias
sesiones; la cantidad final dependerá de la variedad y los errores observados.

## 3. Etiquetar con el asistente SAM

Desde la raíz del repositorio:

```powershell
.\.venv\Scripts\python.exe poc_nn\sam\etiquetar_sam_seg.py `
  poc_nn\sam\images `
  --out poc_nn\sam\annotations `
  --modelo poc_nn\sam\weights\sam2.1_t.pt
```

El mismo programa admite un vídeo o una carpeta que contenga imágenes y
vídeos. Por ejemplo:

```powershell
.\.venv\Scripts\python.exe poc_nn\sam\etiquetar_sam_seg.py `
  poc_nn\sam\videos\sesion01.mp4 `
  --out poc_nn\sam\annotations `
  --modelo poc_nn\sam\weights\sam2.1_t.pt `
  --cada 30 `
  --frame-out poc_nn\sam\frames
```

Los fotogramas extraídos se convierten en PNG dentro de
`poc_nn\sam\frames\<nombre-del-video>\`. `--cada 30` toma un fotograma cada 30
frames; `--max-fotogramas 100` limita cuántos se extraen por vídeo.

El programa abre una ventana y recorre las imágenes. Si una imagen ya tiene una
etiqueta en la carpeta de salida, la carga: aceptar nuevas máscaras las agrega a
las existentes. Comprueben el contador de fichas para no etiquetar dos veces la
misma instancia. Al salir con `q` o `Esc`, los cambios se guardan.

| Acción | Resultado |
|---|---|
| Clic izquierdo sobre una ficha | Añade un punto positivo y solicita una máscara a SAM |
| Clic derecho sobre el fondo | Añade un punto negativo para refinar la propuesta |
| Arrastrar una caja alrededor de una ficha | Usa la caja como indicación para SAM |
| `Espacio` o `Enter` | Acepta el contorno mostrado como una instancia |
| `c` | Descarta la propuesta actual y sus puntos |
| `z` | Elimina la última instancia guardada en la imagen actual |
| `a` / `d` | Guarda y cambia a la imagen anterior / siguiente |
| `q` o `Esc` | Guarda y sale |

Para cada imagen:

1. Empiecen con un clic positivo dentro de una ficha o con una caja ajustada a
   ella. Si la máscara invade la mesa, añadan uno o más clics negativos en el
   fondo, o prueben otra caja.
2. Acepten una máscara solo cuando cubra una ficha y no incluya fichas vecinas.
   Las fichas que se tocan siguen siendo instancias separadas.
3. Revisen la imagen completa y el número de fichas guardadas antes de avanzar.
   Si la propuesta es incorrecta, descártenla; no confíen en SAM sin revisión.
4. Si el asistente no logra un contorno adecuado, anoten o corrijan esa imagen
   manualmente en una herramienta como CVAT y exporten en formato Ultralytics
   YOLO Segmentation.

El asistente guarda polígonos, no las mitades del dominó. No etiqueten la cadena
completa como una sola instancia ni incluyan las marcas ArUco como dominós.

## 4. Entender y revisar las etiquetas

Cada `.txt` contiene una línea por ficha:

```text
id_clase x1 y1 x2 y2 x3 y3 ...
```

Para esta PoC hay una sola clase: `domino`, con id `0`. Los pares `x,y` son
coordenadas normalizadas entre `0` y `1`, relativas al ancho y alto de la imagen.
Cada línea requiere al menos tres pares para formar el polígono. Una imagen
revisada que no contenga fichas debe tener un `.txt` vacío.

Revisen a simple vista que:

- cada ficha visible tenga exactamente una instancia;
- cada máscara siga el contorno de una sola ficha;
- no haya máscaras de mesa, sombras, reflejos ni marcadores;
- las coordenadas estén dentro de la imagen y la clase sea `0`;
- los archivos `.png`/`.jpg` y `.txt` tengan el mismo nombre base.

El validador automático comprueba emparejamiento, formato y rango numérico; no
puede decidir si el polígono sigue correctamente el objeto.

## 5. Validar y construir el dataset

Para una evaluación real, elijan grupos completos (sesiones o vídeos) para
validación y prueba. No mezclen fotogramas de una misma sesión entre
entrenamiento y prueba. `--val` y `--test` aceptan nombres de grupo o nombres
base exactos de imágenes, sin extensión. Seleccionar imágenes exactas sirve
para una comprobación técnica, pero puede filtrar fotogramas casi idénticos entre
conjuntos.

Primero hagan una comprobación que no escribe ni modifica archivos:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\preparar_dataset_seg.py `
  poc_nn\sam\images `
  poc_nn\sam\annotations `
  --val 01_VIDEO_frame003810 `
  --test 01_VIDEO_frame003660 `
  --out poc_nn\yolo\data\domino `
  --check-only
```

La salida debe confirmar que hay imágenes de entrenamiento y validación y
mostrar la cantidad asignada a cada conjunto (con las 73 parejas actuales:
71 train, 1 val y 1 test). Si informa imágenes sin etiqueta, etiquetas sin
imagen, clases o polígonos inválidos, corrijan el origen antes de continuar.
Los selectores deben coincidir con imágenes de `sam\images`, no solo con
fotogramas existentes en `sam\frames`.

Cuando la comprobación sea correcta, generen la estructura que leerá Ultralytics:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\preparar_dataset_seg.py `
  poc_nn\sam\images `
  poc_nn\sam\annotations `
  --val 01_VIDEO_frame003810 `
  --test 01_VIDEO_frame003660 `
  --out poc_nn\yolo\data\domino `
  --overwrite
```

`--overwrite` reemplaza todo el contenido de `poc_nn\yolo\data\domino`.
Úsenlo solo después de comprobar las rutas y las etiquetas fuente. La estructura
resultante debe tener imágenes y etiquetas con nombres coincidentes en
`train`, `val` y `test`, además de `data.yaml`.

El generador copia los pares a `images\train|val|test` y
`labels\train|val|test`; los originales de `sam\images` y las anotaciones fuente
no se mueven. Escribe en `data.yaml` la ruta absoluta local, así que cada
integrante debe generar su propio archivo. En PowerShell, el carácter de
continuación `` ` `` debe ser el último carácter de cada línea.

Con una imagen en `val` y otra en `test` se puede verificar que el generador y
YOLO leen los datos, pero no evaluar precisión ni generalización. Además, al
proceder ambas del mismo vídeo, son una comprobación con posible fuga temporal.
Para métricas útiles, anoten varias sesiones/vídeos y reserven vídeos completos
para `val` y `test`; mantengan `test` apartado hasta la evaluación final.

## 6. Entrenar YOLO-seg

Comando recomendado desde la raíz:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\train_yolo_seg.py `
  --data poc_nn\yolo\data\domino\data.yaml `
  --epochs 100 `
  --imgsz 960
```

El script usa `poc_nn\yolo\weights\yolo11n-seg.pt` como peso inicial y guarda
resultados bajo `poc_nn\yolo\runs\segment\`. Si hay una GPU compatible disponible,
pueden indicar `--device 0`; para CPU usen `--device cpu`, sabiendo que tardará
más. Si falta memoria, prueben primero `--imgsz 640` y/o `--batch 4`.

Ultralytics imprime la ruta de salida al iniciar. Si ya existe un entrenamiento
con el mismo nombre, puede crear una carpeta con sufijo (`domino-seg2`, etc.).
Usen la ruta que imprimió el proceso para localizar `weights\best.pt`; no
asuman que siempre corresponde a la carpeta sin sufijo.

## 7. Validar el modelo y probar una imagen

La validación durante el entrenamiento usa el conjunto `val`. Para medir una vez
en el conjunto independiente `test`, adapten la ruta del checkpoint a la carpeta
real impresa por Ultralytics:

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; m=YOLO(r'poc_nn\yolo\runs\segment\domino-seg\weights\best.pt'); m.val(data=r'poc_nn\yolo\data\domino\data.yaml', split='test', imgsz=960)"
```

Revisen conjuntamente precisión, recall, mAP50-95, matriz de confusión y
predicciones visuales. Documenten el checkpoint, el tamaño del conjunto, la
división usada, el hardware y el umbral. Un mAP alto en pocas imágenes no
compensa falsos positivos evidentes ni máscaras incorrectas.

Para guardar una vista previa:

```powershell
.\.venv\Scripts\python.exe poc_nn\yolo\predict_yolo_seg.py `
  --weights poc_nn\yolo\runs\segment\domino-seg\weights\best.pt `
  --source poc_nn\sam\images\01_VIDEO_frame004500.png `
  --output poc_nn\yolo\predictions\01_VIDEO_frame004500_yolo.png `
  --conf 0.25
```

Cambien `--source` por una imagen y `--weights` por el `best.pt` de su
entrenamiento. Esta predicción puntual es una comprobación visual, no una
evaluación del modelo. Un umbral de confianza más alto puede quitar falsos positivos,
pero también ocultar fichas reales; ajústenlo con `val`, no con `test`.

## 8. Qué hacer al llegar nuevas imágenes

1. Copiar las capturas originales a `sam/images` y asignarles nombres por sesión.
2. Anotar y revisar las nuevas imágenes; conservar un `.txt` por cada imagen.
3. Ejecutar el validador; separar por sesión y reconstruir el dataset.
4. Entrenar un checkpoint nuevo y guardar la ruta y los parámetros utilizados.
5. Examinar fallos concretos (fichas fusionadas, omitidas o fondo detectado),
   corregir anotaciones o recopilar ejemplos que cubran esos casos y repetir.
6. Cuando el resultado sea estable en sesiones no vistas, comparar con visión
   clásica y empezar la integración de lectura de puntos, orientación y
   coordenadas del robot.
