
from pathlib import Path
import csv
import cv2
import yaml
import shutil
import random
from collections import defaultdict

# Configuration
random.seed(42)

IMAGE_DIR = Path("data/raw/Images/Images")
CSV_PATH = Path("data/annotations/labels.csv")
OUTPUT_DIR = Path("data/processed/yolo")

CLASSES = [
    "articulated_truck",
    "bicycle",
    "bus",
    "car",
    "motorcycle",
    "motorized_vehicle",
    "non-motorized_vehicle",
    "pedestrian",
    "pickup_truck",
    "single_unit_truck",
    "work_van"
]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASSES)
}

# Create output folders
for split in ["train", "val", "test"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# Read and group annotations by image
annotations = defaultdict(list)
dimensions = {}

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) != 6:
            continue

        image_id, class_name, x1, y1, x2, y2 = row

        image_id = image_id.strip()
        class_name = class_name.strip()

        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            continue

        if class_name not in CLASS_TO_ID:
            continue

        if image_id not in dimensions:
            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]
            dimensions[image_id] = (width, height)

        width, height = dimensions[image_id]

        x1, y1, x2, y2 = map(
            float, (x1, y1, x2, y2)
        )

        # Convert pixel coordinates to YOLO coordinates
        x_center = ((x1 + x2) / 2) / width
        y_center = ((y1 + y2) / 2) / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height

        class_id = CLASS_TO_ID[class_name]

        label = (
            f"{class_id} {x_center:.6f} "
            f"{y_center:.6f} {box_width:.6f} "
            f"{box_height:.6f}"
        )

        annotations[image_id].append(label)

# Keep only images with valid annotations
image_ids = sorted(annotations.keys())

# Shuffle images reproducibly
random.shuffle(image_ids)

# Split by image
total = len(image_ids)
train_end = int(total * 0.70)
val_end = int(total * 0.90)

splits = {
    "train": image_ids[:train_end],
    "val": image_ids[train_end:val_end],
    "test": image_ids[val_end:]
}

# Copy images and write corresponding labels
for split, ids in splits.items():
    for image_id in ids:
        source_image = IMAGE_DIR / f"{image_id}.jpg"

        destination_image = (
            OUTPUT_DIR / "images" / split / source_image.name
        )

        destination_label = (
            OUTPUT_DIR / "labels" / split / f"{image_id}.txt"
        )

        shutil.copy2(source_image, destination_image)

        with open(destination_label, "w") as file:
            file.write("\n".join(annotations[image_id]) + "\n")

# Generate YOLO dataset configuration
data_config = {
    "path": str(OUTPUT_DIR.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(CLASSES),
    "names": CLASSES
}

with open(OUTPUT_DIR / "data.yaml", "w") as file:
    yaml.safe_dump(data_config, file, sort_keys=False)

# Save class mapping
with open(OUTPUT_DIR / "classes.txt", "w") as file:
    file.write("\n".join(CLASSES))

print("\n========== DATASET PREPARATION REPORT ==========")

for split, ids in splits.items():
    print(f"{split}: {len(ids)} images")

print("Total images:", total)
print("Total bounding boxes:", sum(
    len(labels) for labels in annotations.values()
))
print("Total classes:", len(CLASSES))
print("Dataset location:", OUTPUT_DIR.resolve())

print("\nDataset preparation completed!")
