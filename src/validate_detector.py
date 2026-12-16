import cv2
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import classification_report
from parking_detector import (
    extract_space,
    classify_space
)

# Dataset location
dataset_path = Path("dataset/PKLot/PKLot")

# Load held-out test groups
test_df = pd.read_csv("dataset/test.csv")

test_groups = set(zip(
    test_df["location"],
    test_df["date"]
))

selected_image = None
selected_xml = None

# Find an image with both parking classes
for xml_path in sorted(dataset_path.rglob("*.xml")):

    parts = xml_path.relative_to(dataset_path).parts

    if len(parts) != 4:
        continue

    location, weather, date, filename = parts

    # PUC is named PUCPR in the full-image dataset
    group_location = (
        "PUC" if location == "PUCPR" else location
    )

    if (group_location, date) not in test_groups:
        continue

    root = ET.parse(xml_path).getroot()

    labels = [
        space.get("occupied")
        for space in root.findall("space")
    ]

    empty = labels.count("0")
    occupied = labels.count("1")

    image_path = xml_path.with_suffix(".jpg")

    # Require at least 20 spaces of each class
    if empty >= 20 and occupied >= 20:

        if image_path.exists():

            selected_image = image_path
            selected_xml = xml_path
            break

if selected_image is None:
    raise ValueError(
        "No suitable mixed parking image found."
    )

print("Selected image:", selected_image)

# Load image and annotations
image = cv2.imread(str(selected_image))

if image is None:
    raise ValueError("Cannot load selected image")

output = image.copy()

root = ET.parse(selected_xml).getroot()

y_true = []
y_pred = []

# Evaluate every labeled parking space
for space in root.findall("space"):

    if space.get("occupied") not in ["0", "1"]:
        continue

    actual = int(space.get("occupied"))

    # Extract parking space
    crop = extract_space(image, space)

    # CNN prediction
    predicted = int(classify_space(crop))

    y_true.append(actual)
    y_pred.append(predicted)

    # Prediction color
    color = (
        (0, 0, 255) if predicted == 1
        else (0, 255, 0)
    )

    # Read parking boundary
    points = np.array([
        [
            int(point.get("x")),
            int(point.get("y"))
        ]
        for point in space.findall("contour/point")
    ], dtype=np.int32)

    # Draw prediction
    cv2.polylines(
        output, [points], True, color, 2
    )

    # Highlight incorrect predictions in yellow
    if actual != predicted:

        cv2.polylines(
            output,
            [points],
            True,
            (0, 255, 255),
            3
        )

# Calculate evaluation results
y_true = np.array(y_true)
y_pred = np.array(y_pred)

total = len(y_true)
correct = int(np.sum(y_true == y_pred))
incorrect = total - correct

accuracy = correct / total

print("\n===== MIXED PARKING VALIDATION =====")

print("Total spaces:", total)

print("Actual empty:", np.sum(y_true == 0))
print("Actual occupied:", np.sum(y_true == 1))

print("Predicted empty:", np.sum(y_pred == 0))
print("Predicted occupied:", np.sum(y_pred == 1))

print("Correct predictions:", correct)
print("Incorrect predictions:", incorrect)

print(f"Detection accuracy: {accuracy:.2%}")

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Empty", "Occupied"],
    digits=4,
    zero_division=0
))

# Save result
cv2.imwrite(
    "results/mixed_parking_detection.jpg",
    output
)

# Display result
plt.figure(figsize=(15, 9))

plt.imshow(
    cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
)

plt.title(
    f"SmartPark-AI | Accuracy: {accuracy:.2%}"
)

plt.axis("off")
plt.tight_layout()
plt.show()