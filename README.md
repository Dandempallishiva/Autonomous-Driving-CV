# Autonomous Driving: Vehicle Detection and Tesla Fatal-Crash Analysis

This project implements the two assignment components:
1. CNN-based object detection for 11 road-user/vehicle classes using Ultralytics YOLO.
2. Exploratory analysis of the supplied Tesla fatal-crash CSV.

## Existing dataset work preserved

The original scripts supplied by the student are retained in `src/`:
- `data_inspection.py`
- `inspect_annotations.py`
- `validate_annotations.py`
- `convert_to_yolo.py`
- `prepare_dataset.py`
- `verify_dataset.py`
- `visualize_samples.py`

The original dataset remains local and is not bundled in this ZIP. Expected paths:
- `data/raw/Images/Images/`
- `data/annotations/labels.csv`
- `data/processed/yolo/images/{train,val,test}/`
- `data/processed/yolo/labels/{train,val,test}/`

The Tesla CSV provided for this project is included at `data/tesla/Tesla - Deaths.csv`.

## Windows setup (PowerShell)

Use a fresh terminal in the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Part 1: vehicle detection

If your YOLO split folders already exist, do not rerun preparation. Confirm:
`data/processed/yolo/images/train`, `val`, `test` and matching labels exist.

Generate a portable YOLO config and train:
```powershell
python src/train.py --epochs 50 --imgsz 640 --batch 8
```

For a low-memory CPU environment:
```powershell
python src/train.py --epochs 10 --imgsz 416 --batch 2 --device cpu
```
Training on CPU can be very slow. If you have an NVIDIA GPU, check that your PyTorch installation supports CUDA before choosing `--device 0`.

Evaluate on the held-out test split:
```powershell
python src/evaluate.py
```

Run prediction on an image, folder, or video:
```powershell
python src/predict.py --source "path\\to\\road_image.jpg"
python src/predict.py --source "path\\to\\video.mp4"
```

Launch the image demo:
```powershell
streamlit run src/app.py
```

Default best weights path:
`runs/vehicle_detector/weights/best.pt`

The exact run folder may be created by Ultralytics. Check the printed training output if you change the run name.

## Part 2: Tesla fatal-crash analysis

Run:
```powershell
python src/tesla_analysis.py
```

Outputs are written to `reports/`:
- cleaned CSV
- column-level data-quality report
- cleaning summary
- descriptive findings
- plots for year, date, country, state, model and selected casualty fields

The script does not infer a replacement for the malformed year `202`; it marks invalid years missing for review. It also removes only exact duplicate rows from analysis and records the count. Interpretations must remain descriptive: this dataset alone does not establish Autopilot causation or comparative road-safety risk.

## Tests

```powershell
pytest -q
```

## Important notes

- No trained weights or performance metrics are fabricated or included. Train the model locally to create real weights and metrics.
- This ZIP does not contain the large road-image dataset or original annotation CSV. Keep those in the expected local paths.
- The Tesla CSV is included, but its source/coverage limitations should be described in the final report.
- Review the original CSV and `reports/tesla_data_quality.csv` before finalizing conclusions.
