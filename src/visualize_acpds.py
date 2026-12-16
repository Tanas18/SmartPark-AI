
import random
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "yolo_acpds"

RESULTS_DIR = ROOT / "results"

OUTPUT_FILE = RESULTS_DIR / "acpds_dataset_samples.png"

SPLITS = ["train", "val", "test"]

SAMPLES_PER_SPLIT = 2

random.seed(42)


# ==========================================
# DRAW PARKING SPACE ANNOTATIONS
# ==========================================

def draw_annotations(image_path, label_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    height, width = image.shape[:2]

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    count = 0

    thickness = max(
        2, int(max(width, height) / 650)
    )

    for line in lines:

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 9:
            raise ValueError(
                f"Invalid YOLO-OBB label: {label_path}"
            )

        coordinates = np.array(
            values[1:],
            dtype=np.float32
        ).reshape(4, 2)

        # Convert normalized coordinates to pixels
        coordinates[:, 0] *= width
        coordinates[:, 1] *= height

        coordinates = np.round(
            coordinates
        ).astype(np.int32)

        coordinates[:, 0] = np.clip(
            coordinates[:, 0], 0, width - 1
        )

        coordinates[:, 1] = np.clip(
            coordinates[:, 1], 0, height - 1
        )

        cv2.polylines(
            image,
            [coordinates],
            isClosed=True,
            color=(0, 255, 0),
            thickness=thickness,
            lineType=cv2.LINE_AA
        )

        count += 1

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image_rgb, count


# ==========================================
# VISUALIZE DATASET SAMPLES
# ==========================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 55)
    print("SMARTPARK-AI - ACPDS VISUAL VERIFICATION")
    print("=" * 55)

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(18, 16)
    )

    fig.suptitle(
        "ACPDS - Parking Space Annotation Verification",
        fontsize=20,
        fontweight="bold"
    )

    for row, split in enumerate(SPLITS):

        images_dir = (
            DATASET_DIR / "images" / split
        )

        labels_dir = (
            DATASET_DIR / "labels" / split
        )

        images = sorted([
            path
            for path in images_dir.iterdir()
            if path.suffix.lower()
            in [".jpg", ".jpeg", ".png"]
        ])

        if len(images) < SAMPLES_PER_SPLIT:
            raise ValueError(
                f"Not enough images in {split}"
            )

        selected_images = random.sample(
            images,
            SAMPLES_PER_SPLIT
        )

        for column, image_path in enumerate(
            selected_images
        ):

            label_path = (
                labels_dir
                / f"{image_path.stem}.txt"
            )

            image, count = draw_annotations(
                image_path,
                label_path
            )

            ax = axes[row, column]

            ax.imshow(image)

            ax.set_title(
                f"{split.upper()} | "
                f"{image_path.name}\n"
                f"Parking spaces: {count}",
                fontsize=12
            )

            ax.axis("off")

            print(
                f"{split.upper()} | "
                f"{image_path.name} | "
                f"Spaces: {count}"
            )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        OUTPUT_FILE,
        dpi=160,
        bbox_inches="tight"
    )

    print("\nVisualization saved to:")
    print(OUTPUT_FILE)

    print("\nVISUALIZATION COMPLETED SUCCESSFULLY")

    plt.show()


if __name__ == "__main__":
    main()
