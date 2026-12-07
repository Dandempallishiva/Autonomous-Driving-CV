import argparse
from pathlib import Path
from ultralytics import YOLO
from config import ROOT, RUNS_DIR

def main():
    p = argparse.ArgumentParser(description="Run vehicle detection on an image, folder, or video.")
    p.add_argument("--source", required=True, help="Image/video path or folder path.")
    p.add_argument("--weights", default=str(RUNS_DIR / "vehicle_detector" / "weights" / "best.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="")
    args = p.parse_args()
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}. Train first or pass --weights.")
    if not Path(args.source).exists():
        raise FileNotFoundError(f"Input source not found: {args.source}")
    model = YOLO(args.weights)
    kw = dict(source=args.source, conf=args.conf, imgsz=args.imgsz,
              save=True, project=str(RUNS_DIR), name="predictions", exist_ok=True)
    if args.device.strip():
        kw["device"] = args.device.strip()
    results = model.predict(**kw)
    print(f"Processed {len(results)} result item(s).")
    print(f"Saved predictions under: {RUNS_DIR / 'predictions'}")

if __name__ == "__main__":
    main()
