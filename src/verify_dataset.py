
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("data/processed/yolo")

splits = ["train", "val", "test"]
class_counts = Counter()

total_images = 0
total_boxes = 0
errors = []

for split in splits:
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = list(image_dir.glob("*.jpg"))

    split_boxes = 0

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            errors.append(f"Missing label: {image_path.name}")
            continue

        with open(label_path, "r") as file:
            lines = file.readlines()

        if not lines:
            errors.append(f"Empty label: {label_path.name}")
            continue

        for line in lines:
            values = line.strip().split()

            if len(values) != 5:
                errors.append(f"Invalid format: {label_path.name}")
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                errors.append(f"Invalid values: {label_path.name}")
                continue

            if not (
                0 <= class_id < 11
                and 0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):
                errors.append(f"Invalid coordinates: {label_path.name}")
                continue

            class_counts[class_id] += 1
            split_boxes += 1

    label_count = len(list(label_dir.glob("*.txt")))

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Label files:", label_count)
    print("Bounding boxes:", split_boxes)

    if len(images) != label_count:
        errors.append(f"{split}: image/label count mismatch")

    total_images += len(images)
    total_boxes += split_boxes

print("\n========== FINAL VALIDATION ==========")
print("Total images:", total_images)
print("Total bounding boxes:", total_boxes)
print("Total classes represented:", len(class_counts))
print("Validation errors:", len(errors))

if errors:
    for error in errors[:20]:
        print(error)
else:
    print("All checks passed!")

print("\nClass ID distribution:")
for class_id, count in sorted(class_counts.items()):
    print(f"Class {class_id}: {count}")
