import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from config import DATASET_DIR, RUNS_DIR, write_portable_data_yaml

def main():
    p = argparse.ArgumentParser(description="Evaluate the trained detector on the held-out test split.")
    p.add_argument("--weights", default=str(RUNS_DIR / "vehicle_detector" / "weights" / "best.pt"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="")
    args = p.parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}. Train the model first.")
    yaml_path = write_portable_data_yaml()
    model = YOLO(str(weights))
    kw = dict(data=str(yaml_path), split="test", imgsz=args.imgsz, plots=True,
              project=str(RUNS_DIR), name="test_evaluation", exist_ok=True)
    if args.device.strip():
        kw["device"] = args.device.strip()
    metrics = model.val(**kw)
    summary = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class_map50": [float(x) for x in metrics.box.maps],
        "weights": str(weights.resolve()),
    }
    out = Path(metrics.save_dir) / "evaluation_metrics.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Metrics saved to: {out}")

if __name__ == "__main__":
    main()
