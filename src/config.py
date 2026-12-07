from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "processed" / "yolo"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
TESLA_CSV = ROOT / "data" / "tesla" / "Tesla - Deaths.csv"
CLASS_NAMES = [
    "articulated_truck", "bicycle", "bus", "car", "motorcycle",
    "motorized_vehicle", "non-motorized_vehicle", "pedestrian",
    "pickup_truck", "single_unit_truck", "work_van"
]

def write_portable_data_yaml(path: Path = DATASET_DIR / "data.yaml") -> Path:
    """Write YOLO config using a path relative to this project, not a user's PC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path
