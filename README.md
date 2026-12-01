# Proyecto Final de Visión – Buscador de números en dominó

Dado un número `N` (0–6), el sistema revisa una foto de la mesa con **visión clásica** (sin redes neuronales), busca `N` en los extremos de la fila de juego y en el pool de fichas, y entrega la ubicación y los ángulos que necesita un robot UR para tomar la ficha y colocarla.

El plan completo, el contrato de salida (JSON) y las decisiones del equipo están en [PLAN.md](PLAN.md).

## Equipo

| Rol | Persona | Módulo |
|---|---|---|
| P1 | Jorge | Geometría y calibración (`src/calibration.py`) |
| P2 | Alberto | Segmentación de fichas (`src/tiles.py`) |
| P3 | Kathy | Lectura de puntos y orientación (`src/pips.py`, `src/game_side.py`) |
| P4 | Mauro | Lógica, integración, CLI y evaluación (`src/logic.py`, `src/main.py`) |

## Documentación por módulo

- Calibración: [docs/calibration.md](docs/calibration.md) y [docs/config.md](docs/config.md)
- Segmentación de fichas: [docs/tiles.md](docs/tiles.md)
- Lectura de puntos y orientación: [docs/pips.md](docs/pips.md)

## Entorno

Se necesita **Python 3.10 o superior** (el código usa la sintaxis `X | Y` en los tipos).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
