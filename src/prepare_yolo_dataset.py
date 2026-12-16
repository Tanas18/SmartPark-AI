import cv2
import numpy as np
import pandas as pd
import shutil
import random
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "dataset/PKLot/PKLot"
DESTINATION = ROOT / "dataset/yolo"

random.seed(42)

LIMITS = {
    "train": 500,
    "val": 100,
    "test": 100
}


# ==========================================
# LOAD EXISTING DATASET SPLITS
# ==========================================

group_to_split = {}

csv_files = {
    "train": "train.csv",
    "val": "validation.csv",
    "test": "test.csv"
}

for split, filename in csv_files.items():

    df = pd.read_csv(
        ROOT / "dataset" / filename
    )

    for row in df.itertuples():

        group = (row.location, row.date)

        if group in group_to_split:
            assert group_to_split[group] == split

        group_to_split[group] = split


# ==========================================
# FIND MATCHING IMAGES AND XML FILES
# ==========================================

samples = defaultdict(list)

missing_images = 0
unknown_groups = 0

for xml_path in sorted(SOURCE.rglob("*.xml")):

    image_path = xml_path.with_suffix(".jpg")

    if not image_path.exists():

        missing_images += 1
        continue

    parts = xml_path.relative_to(SOURCE).parts

    if len(parts) != 4:
        continue

    location, weather, date, filename = parts

    # Match naming conventions
    if location == "PUCPR":
        location = "PUC"

    group = (location, date)

    split = group_to_split.get(group)

    if split is None:

        unknown_groups += 1
        continue

    samples[split].append(
        (image_path, xml_path)
    )


# ==========================================
# CONVERT XML TO YOLO OBB
# ==========================================

def convert_annotation(xml_path, width, height):

    root = ET.parse(xml_path).getroot()

    annotations = []

    for space in root.findall("space"):

        points = []

        for point in space.findall(
            "contour/point"
        ):

            x = float(point.get("x"))
            y = float(point.get("y"))

            points.append([x, y])

        if len(points) != 4:
            continue

        points = np.array(
            points, dtype=np.float32
        )

        # Reject invalid coordinates
        if not np.isfinite(points).all():
            continue

        if (
            np.any(points[:, 0] < 0)
            or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] < 0)
            or np.any(points[:, 1] >= height)
        ):
            continue

        # Order corners around their center
        center = points.mean(axis=0)

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        points = points[np.argsort(angles)]

        if cv2.contourArea(points) <= 1:
            continue

        # Normalize coordinates
        points[:, 0] /= width
        points[:, 1] /= height

        coordinates = points.flatten()

        # Class 0 = parking_space
        line = "0 " + " ".join(
            f"{value:.6f}"
            for value in coordinates
        )

        annotations.append(line)

    return annotations


# ==========================================
# PREPARE DATASET
# ==========================================

print("===== PREPARING YOLO DATASET =====")

print("XML files without JPG:", missing_images)
print("Unknown groups:", unknown_groups)

total_images = 0
total_boxes = 0

for split, limit in LIMITS.items():

    candidates = samples[split]

    random.shuffle(candidates)

    image_folder = (
        DESTINATION / "images" / split
    )

    label_folder = (
        DESTINATION / "labels" / split
    )

    image_folder.mkdir(
        parents=True, exist_ok=True
    )

    label_folder.mkdir(
        parents=True, exist_ok=True
    )

    image_count = 0
    box_count = 0

    for image_path, xml_path in candidates:

        if image_count >= limit:
            break

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]

        try:

            annotations = convert_annotation(
                xml_path,
                width,
                height
            )

        except (ET.ParseError, ValueError, TypeError):
            continue

        if not annotations:
            continue

        # Create unique filenames
        parts = image_path.relative_to(
            SOURCE
        ).parts

        name = "_".join(
            list(parts[:-1]) + [image_path.stem]
        )

        # Copy the photograph
        shutil.copy2(
            image_path,
            image_folder / f"{name}.jpg"
        )

        # Save YOLO annotation
        label_path = (
            label_folder / f"{name}.txt"
        )

        label_path.write_text(
            "\n".join(annotations),
            encoding="utf-8"
        )

        image_count += 1
        box_count += len(annotations)

    total_images += image_count
    total_boxes += box_count

    print(f"\n{split.upper()}:")
    print("Available candidates:", len(candidates))
    print("Prepared images:", image_count)
    print("Parking space annotations:", box_count)


# ==========================================
# CREATE YOLO CONFIGURATION FILE
# ==========================================

yaml_content = f"""
path: "{DESTINATION.as_posix()}"

train: images/train
val: images/val
test: images/test

names:
  0: parking_space
"""

yaml_path = DESTINATION / "data.yaml"

yaml_path.write_text(
    yaml_content.strip() + "\n",
    encoding="utf-8"
)

print("\n===== DATASET PREPARATION COMPLETED =====")

print("Total images:", total_images)
print("Total parking spaces:", total_boxes)
print("Configuration file:", yaml_path)