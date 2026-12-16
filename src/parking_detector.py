import cv2
import numpy as np
import tensorflow as tf
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMG_SIZE = 64
THRESHOLD = 0.5

MODEL_PATH = ROOT / "models/smartpark_cnn.keras"

# Lazy loading: do not load model immediately
model = None


# ==========================================
# LOAD CNN MODEL
# ==========================================

def get_model():

    global model

    if model is None:

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

    return model


# ==========================================
# EXTRACT PARKING SPACE
# ==========================================

def extract_space(image, space):

    # Read contour coordinates
    points = []

    for point in space.findall("contour/point"):

        x = float(point.get("x"))
        y = float(point.get("y"))

        points.append([x, y])

    points = np.array(points, dtype=np.float32)

    if len(points) != 4:
        raise ValueError(
            "Expected four parking space coordinates"
        )

    # Order the four corners
    rect = np.zeros((4, 2), dtype=np.float32)

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()

    # Top-left
    rect[0] = points[np.argmin(s)]

    # Top-right
    rect[1] = points[np.argmin(diff)]

    # Bottom-right
    rect[2] = points[np.argmax(s)]

    # Bottom-left
    rect[3] = points[np.argmax(diff)]

    # Fallback if corner ordering repeats a point
    if len(np.unique(rect, axis=0)) != 4:

        center = points.mean(axis=0)

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        rect = points[np.argsort(angles)]

        start = np.argmin(rect.sum(axis=1))

        rect = np.roll(
            rect, -start, axis=0
        )

    tl, tr, br, bl = rect

    # Calculate crop width
    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl)
    ))

    # Calculate crop height
    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl)
    ))

    width = max(width, 2)
    height = max(height, 2)

    # Destination rectangle
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Calculate perspective transformation
    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

    # Extract and straighten parking space
    crop = cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

    # Maintain vertical orientation
    if crop.shape[1] > crop.shape[0]:

        crop = cv2.rotate(
            crop,
            cv2.ROTATE_90_CLOCKWISE
        )

    return crop


# ==========================================
# CLASSIFY PARKING SPACE
# ==========================================

def classify_space(crop):

    # Load CNN only when needed
    cnn = get_model()

    # Convert BGR into RGB
    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    # Resize image
    image = tf.image.resize(
        rgb,
        [IMG_SIZE, IMG_SIZE]
    )

    # Normalize pixel values
    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    # Add batch dimension
    image = tf.expand_dims(
        image,
        axis=0
    )

    # CNN prediction
    probability = float(
        cnn(image, training=False).numpy()[0][0]
    )

    # Return True if occupied
    return probability >= THRESHOLD


# ==========================================
# DETECT ALL PARKING SPACES
# ==========================================

def detect_parking(image_path, xml_path):

    # Load parking lot image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            "Cannot load parking image"
        )

    # Create copy for visualization
    output = image.copy()

    # Read XML annotations
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Initialize counters
    empty_count = 0
    occupied_count = 0

    # Process each parking space
    for space in root.findall("space"):

        # Get parking space ID
        space_id = space.get("id", "?")

        # Extract parking space
        crop = extract_space(image, space)

        # Classify using CNN
        occupied = classify_space(crop)

        # Assign color and update counters
        if occupied:

            color = (0, 0, 255)
            occupied_count += 1

        else:

            color = (0, 255, 0)
            empty_count += 1

        # Read contour coordinates
        points = []

        for point in space.findall("contour/point"):

            x = int(point.get("x"))
            y = int(point.get("y"))

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        # Draw parking space boundary
        cv2.polylines(
            output,
            [points],
            True,
            color,
            2
        )

        # Calculate text position
        x, y = points.mean(axis=0).astype(int)

        # Display parking space ID
        cv2.putText(
            output,
            space_id,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

    # Calculate parking statistics
    total = empty_count + occupied_count

    rate = (
        occupied_count / total * 100
        if total > 0 else 0
    )

    # Display results
    print("\n===== SMARTPARK-AI =====")
    print("Total spaces:", total)
    print("Available spaces:", empty_count)
    print("Occupied spaces:", occupied_count)
    print(f"Occupancy rate: {rate:.2f}%")

    # Create results directory
    results_path = ROOT / "results"
    results_path.mkdir(exist_ok=True)

    # Save annotated image
    cv2.imwrite(
        str(results_path / "parking_detection.jpg"),
        output
    )

    # Display parking detection results
    plt.figure(figsize=(15, 9))

    plt.imshow(
        cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title(
        f"SmartPark-AI | Total: {total}"
        f" | Available: {empty_count}"
        f" | Occupied: {occupied_count}"
        f" | Occupancy: {rate:.1f}%"
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    image_path = ROOT / (
        "dataset/PKLot/PKLot/PUCPR/Cloudy/"
        "2012-09-12/2012-09-12_06_31_24.jpg"
    )

    xml_path = image_path.with_suffix(".xml")

    detect_parking(image_path, xml_path)