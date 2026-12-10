from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

model = YOLO(str(ROOT / "weights" / "yolo11n-obb.pt"))
model.train(
    data=str(ROOT / "dataset" / "yolo_dataset" / "data.yaml"),
    epochs=100,
    imgsz=1280,
    batch=4,
    workers=0, # Windowsでのエラー回避
    project=str(ROOT / "runs"),
    name="arrow_obb_v1",
)