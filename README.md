# Proyecto Final de Visión – Buscador de números en dominó

Dado un número `N` (0–6), el sistema revisa una foto de la mesa con **visión clásica** (sin redes neuronales), busca `N` en los extremos de la fila de juego y en el pool de fichas, y entrega qué ficha tomar, cómo agarrarla y dónde dejarla, en el marco del robot UR. Usa el mismo pipeline y el mismo contrato que `tile-vision` de [domino-robot-system](https://github.com/JorgeAVargasC/domino-robot-system); [`contract/`](contract/topics.md) es copia del contrato del robot.

El plan completo, el contrato de salida y las decisiones del equipo están en [PLAN.md](PLAN.md). El contrato (JSON de `/domino/report`) está en [contract/topics.md](contract/topics.md).

## Equipo

| Rol | Persona | Módulo |
|---|---|---|
| P1 | Jorge | Geometría y calibración (`src/calibration.py`) |
| P2 | Alberto | Segmentación de fichas (`src/tiles.py`) |
| P3 | Kathy | Lectura de puntos y lado del juego (`src/pips.py`, `src/game_side.py`) |
| P4 | Mauro | Lógica, pinza, integración, CLI y evaluación (`src/logic.py`, `src/gripper.py`, `src/main.py`) |

## Documentación por módulo

- Calibración: [docs/calibration.md](docs/calibration.md) y [docs/config.md](docs/config.md)
- Segmentación de fichas: [docs/tiles.md](docs/tiles.md)
- Lectura de puntos y lado del juego: [docs/pips.md](docs/pips.md)
- Lógica e integración: [docs/P4.md](docs/P4.md)

## Entorno

Se necesita **Python 3.10 o superior** (el código usa la sintaxis `X | Y` en los tipos).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Uso

Con una foto, sin cámara ni ROS (`--debug` guarda las vistas con las lecturas):

```bash
.venv/bin/python -m src.main --image assets/testlab1.jpg --number 4 --debug output/debug.png
```

Con YOLO (requiere `poc_nn/requirements.txt` y un checkpoint de una clase `domino`); la respuesta tiene el mismo formato:

```bash
.venv/bin/python -m src.main --image assets/testlab1.jpg --number 4 --vision nn --weights poc_nn/yolo/runs/segment/domino-seg/weights/best.pt
```

Nodo real (rosbridge corre en el contenedor del robot, puerto 9090). Escucha `/domino/request` y publica `/domino/report`:

```bash
.venv/bin/python -m scripts.domino_node --save-trial          # visión clásica
.venv/bin/python -m scripts.domino_node --yolo                # YOLO
.venv/bin/python -m scripts.domino_node --image assets/testlab1.jpg   # sin cámara, desde una foto
.venv/bin/python -m scripts.domino_node --test pool           # sin cámara ni mesa: JSON de ejemplo
```

Pruebas:

```bash
.venv/bin/python -m unittest tests.test_logic tests.test_edge_cases tests.test_neural_tiles tests.test_main tests.test_domino_node
.venv/bin/python -m scripts.eval_pips           # lectura de puntos contra data/labels.json
.venv/bin/python -m scripts.test_game_side
.venv/bin/python -m scripts.test_orientation
```
