
from pathlib import Path
import csv
from collections import Counter

CSV_PATH = Path("data/annotations/labels.csv")
DATA_PATH = Path("data")

image_extensions = {".jpg", ".jpeg", ".png"}

# Collect image filenames and their IDs
image_files = [
    p for p in DATA_PATH.rglob("*")
    if p.suffix.lower() in image_extensions
]

image_map = {p.stem: p for p in image_files}

# Read annotations
annotations = []

with open(CSV_PATH, "r", newline="") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) != 6:
            continue

        image_id, class_name, x1, y1, x2, y2 = row

        annotations.append({
            "image_id": image_id.strip(),
            "class_name": class_name.strip()
        })

# Compare image IDs
annotated_ids = {
    item["image_id"] for item in annotations
}

matching_ids = annotated_ids.intersection(image_map)
missing_ids = annotated_ids - set(image_map)

matched_annotations = [
    item for item in annotations
    if item["image_id"] in matching_ids
]

matched_classes = Counter(
    item["class_name"] for item in matched_annotations
)

print("\n========== MATCHING REPORT ==========")
print("Local images:", len(image_files))
print("Unique annotation IDs:", len(annotated_ids))
print("Matching image IDs:", len(matching_ids))
print("Missing image IDs:", len(missing_ids))
print("Annotations belonging to local images:", len(matched_annotations))

print("\nSample local image filenames:")
for p in image_files[:10]:
    print(p.name)

print("\nSample matching IDs:")
print(sorted(matching_ids)[:10])

print("\nClass distribution for available images:")
for name, count in matched_classes.most_common():
    print(name, ":", count)

print("\n========== COMPLETED ==========")
