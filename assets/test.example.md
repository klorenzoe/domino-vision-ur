## Classic
``` bash
.venv/bin/python -m src.main --image assets/20261210_162029_n3.jpg --number 3 --debug output/classic_162029.png

.venv/bin/python -m src.main --image assets/20261210_162122_n3.jpg --number 3 --debug output/classic_162122.png

```

## Yolo
``` bash
.venv/bin/python -m src.main --image assets/20261210_162029_n3.jpg --number 3 --vision nn --weights poc_nn/yolo/runs/segment/domino-seg-3/weights/best.pt --debug output/yolo_162029.png

.venv/bin/python -m src.main --image assets/20261210_162122_n3.jpg --number 3 --vision nn --weights poc_nn/yolo/runs/segment/domino-seg-3/weights/best.pt --debug output/yolo_162122.png

```
