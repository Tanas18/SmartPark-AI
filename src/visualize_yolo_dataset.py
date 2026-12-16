import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset/yolo"

random.seed(42)


# ==========================================
# DRAW YOLO ANNOTATIONS
# ==========================================

def visualize_annotation(image_path, label_path):

    # Load the photograph
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Cannot load image")

    height, width = image.shape[:2]

    output = image.copy()

    count = 0

    # Read YOLO label file
    lines = label_path.read_text().splitlines()

    for line in lines:

        values = line.split()

        # OBB format requires 9 values
        if len(values) != 9:
            raise ValueError("Invalid OBB annotation")

        class_id = int(values[0])

        coordinates = np.array(
            values[1:],
            dtype=np.float32
        ).reshape(4, 2)

        if class_id != 0:
            raise ValueError("Unexpected class ID")

        if not np.isfinite(coordinates).all():
            raise ValueError("Invalid coordinates")

        if np.any(coordinates < 0) or np.any(coordinates > 1):
            raise ValueError("Coordinates outside normalized range")

        # Convert normalized coordinates
        # back into pixel coordinates
        coordinates[:, 0] *= width
        coordinates[:, 1] *= height

        points = coordinates.astype(np.int32)

        # Draw the oriented bounding box
        cv2.polylines(
            output,
            [points],
            True,
            (255, 180, 0),
            2
        )

        count += 1

        # Calculate the center
        x, y = points.mean(axis=0).astype(int)

        # Display parking space number
        cv2.putText(
            output,
            str(count),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 180, 0),
            1
        )

    return output, count


# ==========================================
# VISUALIZE DATASET SPLITS
# ==========================================

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 12)
)

for row, split in enumerate(
    ["train", "val", "test"]
):

    image_folder = DATASET / "images" / split

    label_folder = DATASET / "labels" / split

    images = sorted(image_folder.glob("*.jpg"))

    if len(images) < 2:
        raise ValueError(
            f"Not enough images in {split}"
        )

    # Select two random images
    samples = random.sample(images, 2)

    for col, image_path in enumerate(samples):

        label_path = (
            label_folder /
            f"{image_path.stem}.txt"
        )

        output, count = visualize_annotation(
            image_path,
            label_path
        )

        print(
            f"{split.upper()}: "
            f"{count} parking spaces"
        )

        axes[row, col].imshow(
            cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )
        )

        axes[row, col].set_title(
            f"{split.upper()} - {count} spaces"
        )

        axes[row, col].axis("off")


plt.suptitle(
    "SmartPark-AI 2.0 - YOLO OBB Dataset",
    fontsize=18
)

plt.tight_layout()

# Save visualization
results_path = ROOT / "results"

results_path.mkdir(exist_ok=True)

plt.savefig(
    results_path / "yolo_dataset_samples.png",
    dpi=200
)

print("\nVisualization completed successfully!")

plt.show()