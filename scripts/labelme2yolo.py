import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "raw_images"
OUT = ROOT / "dataset" / "yolo_dataset"

CLASSES = ["target", "arrow_hit" ,"arrow_miss"] #番号は0,1,2
VAL_RATIO = 0.2
random.seed(0)

json_files = sorted(RAW.glob("*.json"))
random.shuffle(json_files)
n_val = max(1, int(len(json_files) * VAL_RATIO))

for d in ["images/train", "images/val", "labels/train", "labels/val"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)

for i, jf in enumerate(json_files):
    split = "val" if i < n_val else "train"
    data = json.loads(jf.read_text(encoding="utf-8"))
    w, h = data["imageWidth"], data["imageHeight"]

    lines = []
    for s in data["shapes"]:
        if s["label"] not in CLASSES:
            continue
        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        cx, cy = (x1 + x2) / 2 /w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLASSES.index(s['label'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    img = RAW / data["imagePath"]
    shutil.copy(img, OUT / "images" / split / img.name)
    (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

yaml = f"""path: {OUT.as_posix()}
train: images/train
val: images/val
names:
    0: target
    1: arrow_hit
    2: arrow_miss
"""
(OUT / "data.yaml").write_text(yaml, encoding="utf-8")

json_files = sorted(RAW.glob("*.json"))
print(f"検索先: {RAW}")
print(f"jsonファイル数: {len(json_files)}")
if not json_files:
    raise SystemExit("jsonが見つかりません。RAWのパスを確認してください。")
print(f"完了: train={len(json_files) - n_val}枚, val={n_val}枚")