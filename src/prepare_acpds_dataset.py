
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "dataset" / "ACPDS"
IMAGES_DIR = SOURCE_DIR / "images"
ANNOTATIONS_FILE = SOURCE_DIR / "annotations.json"

OUTPUT_DIR = ROOT / "dataset" / "yolo_acpds"

SPLIT_MAPPING = {
    "train": "train",
    "valid": "val",
    "test": "test"
}


# ==========================================
# VALIDATE AND CONVERT PARKING COORDINATES
# ==========================================

def convert_roi(roi):

    points = np.asarray(roi, dtype=np.float64)

    if points.shape != (4, 2):
        return None

    if not np.isfinite(points).all():
        return None

    # Reject coordinates significantly outside the image
    if np.any(points < -1e-6) or np.any(points > 1 + 1e-6):
        return None

    # Correct tiny floating-point errors
    points = np.clip(points, 0.0, 1.0)

    # Ensure the corners follow the polygon boundary
    hull = cv2.convexHull(
        points.astype(np.float32)
    ).reshape(-1, 2)

    if len(hull) != 4:
        return None

    if cv2.contourArea(hull) <= 1e-10:
        return None

    # Coordinates are already normalized
    coordinates = hull.flatten()

    # Class 0 = parking_space
    label = "0 " + " ".join(
        f"{value:.8f}" for value in coordinates
    )

    return label


# ==========================================
# MAIN DATASET CONVERSION
# ==========================================

def main():

    print("=" * 55)
    print("SMARTPARK-AI - ACPDS DATASET CONVERSION")
    print("=" * 55)

    if not ANNOTATIONS_FILE.exists():
        raise FileNotFoundError(ANNOTATIONS_FILE)

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(IMAGES_DIR)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}. "
            "Rename it before running again."
        )

    with open(
        ANNOTATIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    statistics = {}
    conversion_jobs = []
    seen_images = set()
    invalid_examples = []

    # Validate all annotations before copying files
    for source_split, target_split in SPLIT_MAPPING.items():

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
                f"Inconsistent annotation lengths: {source_split}"
            )

        stats = {
            "images": 0,
            "parking_spaces": 0,
            "available": 0,
            "occupied": 0,
            "invalid_annotations": 0
        }

        for file_name, rois, occupancy in zip(
            file_names,
            rois_list,
            occupancy_list
        ):

            image_key = file_name.lower()

            if image_key in seen_images:
                raise ValueError(
                    f"Duplicate image detected: {file_name}"
                )

            seen_images.add(image_key)

            source_image = IMAGES_DIR / file_name

            if not source_image.exists():
                raise FileNotFoundError(source_image)

            if len(rois) != len(occupancy):
                raise ValueError(
                    f"ROI and occupancy mismatch: {file_name}"
                )

            labels = []

            for index, (roi, occupied) in enumerate(
                zip(rois, occupancy)
            ):

                if not isinstance(occupied, bool):
                    raise ValueError(
                        f"Invalid occupancy value: {file_name}"
                    )

                label = convert_roi(roi)

                if label is None:
                    stats["invalid_annotations"] += 1

                    invalid_examples.append({
                        "split": source_split,
                        "image": file_name,
                        "roi_index": index
                    })

                    continue

                labels.append(label)

                stats["parking_spaces"] += 1

                if occupied:
                    stats["occupied"] += 1
                else:
                    stats["available"] += 1

            stats["images"] += 1

            conversion_jobs.append(
                (source_image, target_split, labels)
            )

        statistics[target_split] = stats

    # Avoid silently discarding invalid annotations
    if invalid_examples:
        print("\nInvalid annotation examples:")

        for example in invalid_examples[:10]:
            print(example)

        print(
            "\nTotal invalid annotations:",
            len(invalid_examples)
        )

        raise ValueError(
            "Conversion stopped. Invalid annotations "
            "must be reviewed before training."
        )

    # Create YOLO directory structure
    for split in SPLIT_MAPPING.values():

        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )

    # Copy images and save YOLO annotations
    for source_image, split, labels in conversion_jobs:

        output_name = f"acpds_{source_image.stem}"

        destination_image = (
            OUTPUT_DIR
            / "images"
            / split
            / f"{output_name}{source_image.suffix.lower()}"
        )

        destination_label = (
            OUTPUT_DIR
            / "labels"
            / split
            / f"{output_name}.txt"
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        destination_label.write_text(
            "\n".join(labels),
            encoding="utf-8"
        )

    # ======================================
    # CREATE YOLO CONFIGURATION
    # ======================================

    yaml_content = (
        f'path: "{OUTPUT_DIR.as_posix()}"\n'
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 1\n\n"
        "names:\n"
        "  0: parking_space\n"
    )

    yaml_path = OUTPUT_DIR / "data.yaml"

    yaml_path.write_text(
        yaml_content,
        encoding="utf-8"
    )

    # Save conversion statistics
    statistics_path = OUTPUT_DIR / "statistics.json"

    with open(
        statistics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(statistics, file, indent=4)

    # ======================================
    # DISPLAY FINAL RESULTS
    # ======================================

    total_images = 0
    total_spaces = 0
    total_available = 0
    total_occupied = 0

    for split, stats in statistics.items():

        print(f"\n{split.upper()} SPLIT")
        print("-" * 35)

        for key, value in stats.items():
            print(f"{key}: {value}")

        total_images += stats["images"]
        total_spaces += stats["parking_spaces"]
        total_available += stats["available"]
        total_occupied += stats["occupied"]

    print("\n" + "=" * 55)
    print("FINAL DATASET STATISTICS")
    print("=" * 55)

    print(f"Total images: {total_images}")
    print(f"Total parking spaces: {total_spaces}")
    print(f"Available spaces: {total_available}")
    print(f"Occupied spaces: {total_occupied}")

    print(f"\nDataset saved to: {OUTPUT_DIR}")
    print(f"Configuration saved to: {yaml_path}")

    print("\nACPDS CONVERSION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
