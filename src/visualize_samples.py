
import cv2
import random
from pathlib import Path

# Dataset paths
IMAGE_DIR = Path("data/processed/yolo/images/train")
LABEL_DIR = Path("data/processed/yolo/labels/train")

# Class names (must match data.yaml)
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

# Select 5 random images
images = list(IMAGE_DIR.glob("*.jpg"))
selected_images = random.sample(images, min(5, len(images)))

for image_path in selected_images:

    image = cv2.imread(str(image_path))

    height, width = image.shape[:2]

    label_path = LABEL_DIR / (image_path.stem + ".txt")

    if not label_path.exists():
        print("Label missing:", image_path.name)
        continue

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:
        values = line.strip().split()

        class_id = int(values[0])
        x_center, y_center, box_width, box_height = map(float, values[1:])

        # Convert normalized coordinates to pixels
        x_center *= width
        y_center *= height
        box_width *= width
        box_height *= height

        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw class name
        cv2.putText(
            image,
            CLASSES[class_id],
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # Display image
    cv2.imshow("YOLO Annotation Verification", image)
    cv2.waitKey(0)

cv2.destroyAllWindows()
