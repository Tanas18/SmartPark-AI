
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from automatic_inference import extract_detected_space


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "dataset" / "ACPDS"

IMAGES_DIR = SOURCE_DIR / "images"

ANNOTATIONS_PATH = SOURCE_DIR / "annotations.json"

OUTPUT_DIR = ROOT / "dataset" / "cnn_acpds"

IMAGE_SIZE = (64, 64)

SPLITS = {
    "train": "train",
    "valid": "val"
}

EXPECTED_COUNTS = {
    "train": {
        "available": 3902,
        "occupied": 3940
    },
    "val": {
        "available": 1073,
        "occupied": 831
    }
}


# ==========================================
# EXTRACT AND PREPROCESS PARKING SPACE
# ==========================================

def prepare_crop(image, roi):

    height, width = image.shape[:2]

    points = np.asarray(
        roi,
        dtype=np.float32
    ).reshape(4, 2)

    if not np.isfinite(points).all():
        raise ValueError("Invalid ROI coordinates")

    points[:, 0] *= width
    points[:, 1] *= height

    points[:, 0] = np.clip(
        points[:, 0], 0, width - 1
    )

    points[:, 1] = np.clip(
        points[:, 1], 0, height - 1
    )

    crop = extract_detected_space(
        image,
        points
    )

    if crop is None or crop.size == 0:
        raise ValueError("Empty parking space crop")

    crop_rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    resized = tf.image.resize(
        crop_rgb,
        IMAGE_SIZE
    ).numpy()

    resized = np.clip(
        np.round(resized), 0, 255
    ).astype(np.uint8)

    return cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2BGR
    )


# ==========================================
# MAIN DATASET PREPARATION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - ACPDS CNN PREPARATION")
    print("=" * 60)

    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(ANNOTATIONS_PATH)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    with open(
        ANNOTATIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    statistics = {}

    seen_images = set()

    # Check that official splits do not overlap
    for split in ["train", "valid", "test"]:

        for file_name in data[split]["file_names"]:

            key = file_name.lower()

            if key in seen_images:
                raise ValueError(
                    f"Duplicate image: {file_name}"
                )

            seen_images.add(key)

    # Create training and validation folders
    for target_split in SPLITS.values():

        for status in ["available", "occupied"]:

            folder = (
                OUTPUT_DIR
                / target_split
                / status
            )

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

    # Extract parking spaces
    for source_split, target_split in SPLITS.items():

        split_data = data[source_split]

        file_names = split_data["file_names"]
        rois_list = split_data["rois_list"]
        occupancy_list = split_data["occupancy_list"]

        if not (
            len(file_names)
            == len(rois_list)
            == len(occupancy_list)
        ):
            raise ValueError(
                f"Invalid split: {source_split}"
            )

        stats = {
            "images": 0,
            "available": 0,
            "occupied": 0
        }

        print(f"\nProcessing {target_split.upper()}...")

        for index, (file_name, rois, occupancy) in enumerate(
            zip(file_names, rois_list, occupancy_list),
            start=1
        ):

            image_path = IMAGES_DIR / file_name

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Cannot read image: {image_path}"
                )

            if len(rois) != len(occupancy):
                raise ValueError(
                    f"Annotation mismatch: {file_name}"
                )

            for roi_index, (roi, occupied) in enumerate(
                zip(rois, occupancy)
            ):

                if not isinstance(occupied, bool):
                    raise ValueError(
                        f"Invalid occupancy: {file_name}"
                    )

                status = (
                    "occupied" if occupied else "available"
                )

                crop = prepare_crop(image, roi)

                output_name = (
                    f"acpds_{image_path.stem}"
                    f"_{roi_index:03d}.png"
                )

                output_path = (
                    OUTPUT_DIR
                    / target_split
                    / status
                    / output_name
                )

                success = cv2.imwrite(
                    str(output_path),
                    crop
                )

                if not success:
                    raise IOError(
                        f"Cannot save: {output_path}"
                    )

                stats[status] += 1

            stats["images"] += 1

            if index % 10 == 0 or index == len(file_names):

                print(
                    f"[{index}/{len(file_names)}] "
                    f"{target_split.upper()} | "
                    f"Available: {stats['available']} | "
                    f"Occupied: {stats['occupied']}"
                )

        # Verify all expected samples were extracted
        for status in ["available", "occupied"]:

            expected = EXPECTED_COUNTS[target_split][status]

            if stats[status] != expected:
                raise ValueError(
                    f"Unexpected {target_split} "
                    f"{status} count: {stats[status]}"
                )

        stats["total"] = (
            stats["available"] + stats["occupied"]
        )

        statistics[target_split] = stats

    # ======================================
    # SAVE STATISTICS
    # ======================================

    statistics_path = (
        OUTPUT_DIR / "statistics.json"
    )

    with open(
        statistics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(statistics, file, indent=4)

    # ======================================
    # DISPLAY FINAL RESULTS
    # ======================================

    total_samples = 0

    for split, stats in statistics.items():

        print(f"\n{split.upper()} SPLIT")
        print("-" * 40)

        for key, value in stats.items():
            print(f"{key}: {value}")

        total_samples += stats["total"]

    print("\n" + "=" * 60)
    print("CNN DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print(f"Total extracted samples: {total_samples}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Dataset saved to: {OUTPUT_DIR}")

    print("\nACPDS test split preserved.")
    print("Original CNN model preserved.")


if __name__ == "__main__":
    main()
