import cv2
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

from pathlib import Path
from parking_detector import (
    extract_space,
    classify_space
)

# Parking image location
image_path = Path(
    "dataset/PKLot/PKLot/PUCPR/Cloudy/"
    "2012-09-12/2012-09-12_06_31_24.jpg"
)

xml_path = image_path.with_suffix(".xml")

# Load image and annotations
image = cv2.imread(str(image_path))
root = ET.parse(xml_path).getroot()

correct = 0
incorrect = 0
actual_empty = 0
actual_occupied = 0

errors = []

# Compare CNN predictions with actual labels
for space in root.findall("space"):

    if space.get("occupied") not in ["0", "1"]:
        continue

    actual = int(space.get("occupied"))

    crop = extract_space(image, space)
    predicted = int(classify_space(crop))

    if actual == 0:
        actual_empty += 1
    else:
        actual_occupied += 1

    if actual == predicted:
        correct += 1
    else:
        incorrect += 1

        errors.append((
            crop,
            space.get("id"),
            actual,
            predicted
        ))

# Display evaluation results
total = correct + incorrect

print("===== DETECTOR DEBUGGING =====")
print("Actual empty spaces:", actual_empty)
print("Actual occupied spaces:", actual_occupied)
print("Correct predictions:", correct)
print("Incorrect predictions:", incorrect)

if total > 0:
    print(f"Detection accuracy: {correct / total:.2%}")

# Visualize incorrect predictions
if errors:

    samples = errors[:10]

    fig, axes = plt.subplots(
        2, 5, figsize=(15, 7)
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, sample in zip(axes.flat, samples):

        crop, space_id, actual, predicted = sample

        ax.imshow(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        )

        ax.set_title(
            f"Space {space_id}\n"
            f"Actual: {actual} | Pred: {predicted}",
            color="red"
        )

    plt.suptitle("Incorrect CNN Predictions")
    plt.tight_layout()
    plt.savefig("results/detection_errors.png")
    plt.show()
    