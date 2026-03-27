"""
DroneEye — Model Training Script
Fine-tune YOLOv8 on drone dataset (e.g. DUT Anti-UAV or custom dataset)
"""

from ultralytics import YOLO
from pathlib import Path
import yaml, shutil, argparse


# ─── Dataset config ──────────────────────────────────────────────────────────
DATASET_YAML = """
path: ./data/drones          # root dir
train: images/train
val:   images/val
test:  images/test

nc: 3                        # number of classes
names:
  0: drone
  1: bird                    # hard-negative to reduce false positives
  2: airplane                # hard-negative
"""

# ─── Training ────────────────────────────────────────────────────────────────
def train(args):
    # Write dataset config
    data_path = Path("data/dataset.yaml")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(DATASET_YAML)

    # Start from YOLOv8n (fastest) or YOLOv8s for better accuracy
    model = YOLO(args.base_model)

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device=args.device,       # 0 for GPU, 'cpu' for CPU
        workers=4,
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        mosaic=1.0,               # augmentation
        flipud=0.3,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project="runs/train",
        name="droneeye",
        save=True,
        patience=20,              # early stopping
    )

    # Copy best weights to backend
    best_pt = Path("runs/train/droneeye/weights/best.pt")
    if best_pt.exists():
        dest = Path("backend/models/drone_yolo.pt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_pt, dest)
        print(f"✅ Best model saved → {dest}")
    return results


# ─── Export to TFLite (for on-device inference) ──────────────────────────────
def export_tflite(model_path: str = "backend/models/drone_yolo.pt"):
    model = YOLO(model_path)
    model.export(format="tflite", imgsz=320, int8=True)   # quantized for mobile
    print("✅ TFLite model exported → backend/models/drone_yolo_int8.tflite")


# ─── Benchmark ───────────────────────────────────────────────────────────────
def benchmark(model_path: str = "backend/models/drone_yolo.pt"):
    from ultralytics.utils.benchmarks import benchmark as _bench
    _bench(model=model_path, data="data/dataset.yaml", imgsz=640, half=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "export", "benchmark"], default="train")
    parser.add_argument("--base-model", default="yolov8n.pt",
                        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch",  type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "export":
        export_tflite()
    elif args.mode == "benchmark":
        benchmark()
