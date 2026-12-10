from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

model = YOLO(str(ROOT / "runs" / "arrow_obb_v1" / "weights" / "best.pt"))
model.predict(
    source=str(ROOT / "dataset" / "yolo_dataset" / "images" / "val"),
    save=True,
    conf=0.25,
    project=str(ROOT / "runs"),
    name="predict_obb_v1",
)