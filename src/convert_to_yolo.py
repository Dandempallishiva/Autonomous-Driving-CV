
from pathlib import Path
import csv
import cv2
import json
from collections import defaultdict

# Project paths
CSV_PATH = Path("data/annotations/labels.csv")
IMAGE_DIR = Path("data/raw/Images/Images")
OUTPUT_DIR = Path("data/processed/yolo")

LABEL_DIR = OUTPUT_DIR / "labels"
LABEL_DIR.mkdir(parents=True, exist_ok=True)

# Use the alphabetical class order established during validation
classes = [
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

class_to_id = {
    name: index for index, name in enumerate(classes)
}

# Store annotations grouped by image
image_annotations = defaultdict(list)
image_dimensions = {}

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) != 6:
            continue

        image_id, class_name, x1, y1, x2, y2 = row

        image_id = image_id.strip()
        class_name = class_name.strip()

        # Ignore annotations for images not available locally
        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            continue

        if class_name not in class_to_id:
            continue

        # Read image dimensions only once per image
        if image_id not in image_dimensions:
            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]
            image_dimensions[image_id] = (width, height)

        width, height = image_dimensions[image_id]

        x1, y1, x2, y2 = map(
            float, (x1, y1, x2, y2)
        )

        # Convert pixel coordinates to normalized YOLO format
        x_center = ((x1 + x2) / 2) / width
        y_center = ((y1 + y2) / 2) / height

        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height

        class_id = class_to_id[class_name]

        line = (
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

        image_annotations[image_id].append(line)

# Write one YOLO label file per annotated image
for image_id, lines in image_annotations.items():
    label_path = LABEL_DIR / f"{image_id}.txt"

    with open(label_path, "w") as file:
        file.write("\n".join(lines) + "\n")

# Save class mapping
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_DIR / "class_mapping.json", "w") as file:
    json.dump(class_to_id, file, indent=4)

with open(OUTPUT_DIR / "classes.txt", "w") as file:
    file.write("\n".join(classes))

# Final report
total_boxes = sum(
    len(lines) for lines in image_annotations.values()
)

print("\n========== YOLO CONVERSION REPORT ==========")
print("Images with labels:", len(image_annotations))
print("Total bounding boxes:", total_boxes)
print("Number of classes:", len(classes))
print("Output directory:", LABEL_DIR)
print("Class mapping:", class_to_id)
print("\nYOLO conversion completed!")
