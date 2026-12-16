
import json
import shutil
from pathlib import Path

import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PKLOT_DIR = ROOT / "dataset" / "yolo"

ACPDS_DIR = ROOT / "dataset" / "yolo_acpds"

OUTPUT_DIR = ROOT / "dataset" / "yolo_v3"

SPLITS = ["train", "val", "test"]

SOURCES = {
    "pklot": PKLOT_DIR,
    "acpds": ACPDS_DIR
}

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
]

EXPECTED_IMAGES = {
    "train": 731,
    "val": 135,
    "test": 127
}

EXPECTED_ANNOTATIONS = {
    "train": 35510,
    "val": 7788,
    "test": 7374
}


# ==========================================
# VALIDATE YOLO-OBB LABELS
# ==========================================

def validate_label(label_path):

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    count = 0

    for line_number, line in enumerate(lines, 1):

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 9:
            raise ValueError(
                f"Invalid label format: "
                f"{label_path}, line {line_number}"
            )

        if values[0] != "0":
            raise ValueError(
                f"Unexpected class: {label_path}"
            )

        coordinates = np.array(
            values[1:],
            dtype=np.float64
        )

        if not np.isfinite(coordinates).all():
            raise ValueError(
                f"Non-finite coordinates: {label_path}"
            )

        if np.any(coordinates < 0) or np.any(
            coordinates > 1
        ):
            raise ValueError(
                f"Invalid coordinate range: {label_path}"
            )

        count += 1

    return count


# ==========================================
# INSPECT SOURCE DATASETS
# ==========================================

def inspect_datasets():

    jobs = []

    statistics = {}

    seen_images = set()

    for split in SPLITS:

        statistics[split] = {
            "images": 0,
            "annotations": 0,
            "sources": {}
        }

        for source_name, source_dir in SOURCES.items():

            images_dir = (
                source_dir / "images" / split
            )

            labels_dir = (
                source_dir / "labels" / split
            )

            if not images_dir.exists():
                raise FileNotFoundError(images_dir)

            if not labels_dir.exists():
                raise FileNotFoundError(labels_dir)

            images = sorted([
                path
                for path in images_dir.iterdir()
                if path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            ])

            source_stats = {
                "images": 0,
                "annotations": 0
            }

            for image_path in images:

                image_key = (
                    source_name,
                    image_path.stem.lower()
                )

                if image_key in seen_images:
                    raise ValueError(
                        f"Duplicate image: {image_path}"
                    )

                seen_images.add(image_key)

                label_path = (
                    labels_dir
                    / f"{image_path.stem}.txt"
                )

                if not label_path.exists():
                    raise FileNotFoundError(label_path)

                annotation_count = validate_label(
                    label_path
                )

                output_name = (
                    f"{source_name}_{image_path.stem}"
                )

                jobs.append({
                    "image_path": image_path,
                    "label_path": label_path,
                    "split": split,
                    "output_name": output_name
                })

                source_stats["images"] += 1

                source_stats["annotations"] += (
                    annotation_count
                )

            statistics[split]["sources"][
                source_name
            ] = source_stats

            statistics[split]["images"] += (
                source_stats["images"]
            )

            statistics[split]["annotations"] += (
                source_stats["annotations"]
            )

        # Check expected dataset totals
        if (
            statistics[split]["images"]
            != EXPECTED_IMAGES[split]
        ):
            raise ValueError(
                f"Unexpected image count in {split}: "
                f"{statistics[split]['images']}"
            )

        if (
            statistics[split]["annotations"]
            != EXPECTED_ANNOTATIONS[split]
        ):
            raise ValueError(
                f"Unexpected annotation count in {split}: "
                f"{statistics[split]['annotations']}"
            )

    return jobs, statistics


# ==========================================
# COMBINE THE DATASETS
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - YOLO V3 DATASET PREPARATION")
    print("=" * 60)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}. "
            "Rename it before running again."
        )

    print("\nValidating source datasets...")

    jobs, statistics = inspect_datasets()

    print("Source dataset validation successful.")

    # Create output directories
    for split in SPLITS:

        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )

    # Copy all validated images and labels
    print("\nCombining images and annotations...")

    for job in jobs:

        image_path = job["image_path"]

        label_path = job["label_path"]

        split = job["split"]

        output_name = job["output_name"]

        destination_image = (
            OUTPUT_DIR
            / "images"
            / split
            / f"{output_name}{image_path.suffix.lower()}"
        )

        destination_label = (
            OUTPUT_DIR
            / "labels"
            / split
            / f"{output_name}.txt"
        )

        shutil.copy2(
            image_path,
            destination_image
        )

        shutil.copy2(
            label_path,
            destination_label
        )

    # ======================================
    # CREATE DATA.YAML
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

    # ======================================
    # SAVE DATASET STATISTICS
    # ======================================

    statistics_path = (
        OUTPUT_DIR / "statistics.json"
    )

    with open(
        statistics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    # ======================================
    # DISPLAY FINAL RESULTS
    # ======================================

    total_images = 0

    total_annotations = 0

    for split, stats in statistics.items():

        print(f"\n{split.upper()} SPLIT")
        print("-" * 40)

        for source, source_stats in (
            stats["sources"].items()
        ):

            print(
                f"{source.upper()}: "
                f"{source_stats['images']} images, "
                f"{source_stats['annotations']} annotations"
            )

        print(f"Total images: {stats['images']}")

        print(
            f"Total annotations: "
            f"{stats['annotations']}"
        )

        total_images += stats["images"]

        total_annotations += stats["annotations"]

    print("\n" + "=" * 60)
    print("FINAL COMBINED DATASET")
    print("=" * 60)

    print(f"Total images: {total_images}")

    print(
        f"Total annotations: {total_annotations}"
    )

    print("Number of classes: 1")

    print("Class name: parking_space")

    print(f"\nDataset saved to: {OUTPUT_DIR}")

    print(f"Configuration saved to: {yaml_path}")

    print("\nYOLO V3 DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
