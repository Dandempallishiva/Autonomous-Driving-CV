
from pathlib import Path
import csv
import cv2
from collections import Counter

CSV_PATH = Path("data/annotations/labels.csv")
IMAGE_DIR = Path("data/raw/Images/Images")

valid_classes = set()
class_counts = Counter()

total = 0
valid = 0
invalid = 0
missing = 0

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) != 6:
            invalid += 1
            continue

        image_id, class_name, x1, y1, x2, y2 = row

        image_path = IMAGE_DIR / f"{image_id}.jpg"

        if not image_path.exists():
            missing += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            invalid += 1
            continue

        height, width = image.shape[:2]

        try:
            x1, y1, x2, y2 = map(
                float, (x1, y1, x2, y2)
            )
        except ValueError:
            invalid += 1
            continue

        total += 1
        valid_classes.add(class_name)
        class_counts[class_name] += 1

        if (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            valid += 1
        else:
            invalid += 1

print("\n========== VALIDATION REPORT ==========")
print("Total checked annotations:", total)
print("Valid bounding boxes:", valid)
print("Invalid bounding boxes:", invalid)
print("Missing images:", missing)

print("\nClasses:")
for index, name in enumerate(sorted(valid_classes)):
    print(f"{index}: {name} ({class_counts[name]} boxes)")

print("\n========== VALIDATION COMPLETED ==========")
