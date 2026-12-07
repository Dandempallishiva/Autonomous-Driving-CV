
from pathlib import Path
from collections import Counter

# Dataset location
DATASET_PATH = Path("data/raw")

# Supported file extensions
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
annotation_extensions = {".txt", ".xml", ".json"}

# Check whether the dataset folder exists
if not DATASET_PATH.exists():
    print("Dataset folder not found:", DATASET_PATH)
    raise SystemExit

# Collect all files
all_files = [
    file for file in DATASET_PATH.rglob("*")
    if file.is_file()
]

# Separate images and possible annotation files
images = [
    file for file in all_files
    if file.suffix.lower() in image_extensions
]

annotations = [
    file for file in all_files
    if file.suffix.lower() in annotation_extensions
]

archives = [
    file for file in all_files
    if file.suffix.lower() == ".zip"
]

print("\n========== DATASET REPORT ==========")

print("Total files:", len(all_files))
print("Total images:", len(images))
print("Possible annotation files:", len(annotations))
print("ZIP archives:", len(archives))

print("\nImage formats:")
print(Counter(file.suffix.lower() for file in images))

print("\nAnnotation formats:")
print(Counter(file.suffix.lower() for file in annotations))

print("\nZIP files:")
for file in archives:
    print(file)

print("\nSample image paths:")
for file in images[:15]:
    print(file)

print("\nSample annotation paths:")
for file in annotations[:15]:
    print(file)

print("\n========== INSPECTION COMPLETED ==========")
