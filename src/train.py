import argparse
from pathlib import Path
from ultralytics import YOLO
from config import ROOT, DATASET_DIR, RUNS_DIR, write_portable_data_yaml

def main():
    parser = argparse.ArgumentParser(description="Train a YOLO vehicle detector.")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained model checkpoint; default is lightweight YOLOv8n.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="", help="Examples: 0 for CUDA GPU, cpu for CPU, or leave blank for auto.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        if not (DATASET_DIR / "images" / split).exists():
            raise FileNotFoundError(f"Missing {split} images at {DATASET_DIR / 'images' / split}")
    yaml_path = write_portable_data_yaml()
    model = YOLO(args.model)
    kwargs = dict(
        data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, workers=args.workers, project=str(RUNS_DIR),
        name="vehicle_detector", exist_ok=True, patience=15,
        plots=True, save=True, pretrained=True, verbose=True
    )
    if args.device.strip():
        kwargs["device"] = args.device.strip()
    results = model.train(**kwargs)
    print("\nTraining finished.")
    print(f"Run directory: {results.save_dir}")
    print(f"Best weights: {Path(results.save_dir) / 'weights' / 'best.pt'}")

if __name__ == "__main__":
    main()
