import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from ultralytics import YOLO
from pathlib import Path
from time import perf_counter


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

YOLO_PATH = ROOT / "models/smartpark_yolo_v3.pt"
CNN_PATH = ROOT / "models/smartpark_cnn_v3.keras"

IMG_SIZE = 64

DETECTION_THRESHOLD = 0.25
TRAINING_SIZE = 640
DETAIL_SIZE = 960
STRONG_SCENE_MEDIAN = 0.80
STRONG_SCENE_FLOOR = 0.55
CLASSIFICATION_THRESHOLD = 0.5


# ==========================================
# LOAD BOTH MODELS
# ==========================================

def load_models():

    print("Loading YOLO model...")

    yolo_model = YOLO(str(YOLO_PATH))

    print("Loading CNN model...")

    cnn_model = tf.keras.models.load_model(
        CNN_PATH,
        compile=False
    )

    print("Both models loaded successfully!")

    return yolo_model, cnn_model


# ==========================================
# EXTRACT DETECTED PARKING SPACE
# ==========================================

def extract_detected_space(image, points):

    points = np.array(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    # Order the corners
    rect = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    s = points.sum(axis=1)

    diff = np.diff(
        points,
        axis=1
    ).ravel()

    rect[0] = points[np.argmin(s)]
    rect[1] = points[np.argmin(diff)]
    rect[2] = points[np.argmax(s)]
    rect[3] = points[np.argmax(diff)]

    # Handle repeated corner assignments
    if len(np.unique(rect, axis=0)) != 4:

        center = points.mean(axis=0)

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        rect = points[np.argsort(angles)]

        start = np.argmin(
            rect.sum(axis=1)
        )

        rect = np.roll(
            rect,
            -start,
            axis=0
        )

    tl, tr, br, bl = rect

    # Calculate dimensions
    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl)
    ))

    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl)
    ))

    width = max(width, 2)
    height = max(height, 2)

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Perspective transformation
    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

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
# AUTOMATIC PARKING ANALYSIS
# ==========================================

def analyze_automatic(
    image,
    yolo_model,
    cnn_model,
    detection_threshold=DETECTION_THRESHOLD
):

    start_time = perf_counter()

    if image is None:
        raise ValueError("Invalid parking image")

    output = image.copy()

    # --------------------------------------
    # STEP 1: AUTOMATIC YOLO DETECTION
    # --------------------------------------

    def detect(size):
        return yolo_model.predict(
            source=image, imgsz=size, conf=detection_threshold,
            iou=0.30, max_det=1000, device="cpu", verbose=False
        )[0]

    # Upscaling well-resolved lots can introduce spurious peripheral spaces.
    # Only trim the low-confidence tail when the scene has strong evidence.
    result = detect(TRAINING_SIZE)
    boxes = result.obb
    confidence_floor = detection_threshold
    if (boxes is not None and len(boxes) >= 5
            and np.median(boxes.conf.cpu().numpy()) >= STRONG_SCENE_MEDIAN):
        confidence_floor = max(detection_threshold, STRONG_SCENE_FLOOR)
    else:
        # Retain the original high-resolution pass for hard or distant views.
        result = detect(DETAIL_SIZE)

    crops = []
    detected_spaces = []

    # --------------------------------------
    # STEP 2: EXTRACT PARKING SPACES
    # --------------------------------------

    if result.obb is not None:

        polygons = (
            result.obb.xyxyxyxy
            .cpu()
            .numpy()
        )

        confidences = (
            result.obb.conf
            .cpu()
            .numpy()
        )

        for points, confidence in zip(
            polygons,
            confidences
        ):
            if confidence < confidence_floor:
                continue

            if not np.isfinite(points).all():
                continue

            if cv2.contourArea(
                points.astype(np.float32)
            ) <= 1:
                continue

            crop = extract_detected_space(
                image,
                points
            )

            # Convert BGR to RGB
            rgb = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB
            )

            # Resize
            processed = tf.image.resize(
                rgb,
                [IMG_SIZE, IMG_SIZE]
            )

            # Normalize
            processed = tf.cast(
                processed,
                tf.float32
            ) / 255.0

            crops.append(processed)

            detected_spaces.append({
                "points": points,
                "confidence": float(confidence)
            })

    # --------------------------------------
    # HANDLE NO DETECTIONS
    # --------------------------------------

    if not crops:

        statistics = {
            "total": 0,
            "available": 0,
            "occupied": 0,
            "occupancy_rate": None,
            "processing_time": round(
                perf_counter() - start_time,
                3
            )
        }

        return output, statistics, []

    # --------------------------------------
    # STEP 3: CNN BATCH CLASSIFICATION
    # --------------------------------------

    batch = tf.stack(crops)

    predictions = cnn_model.predict(
        batch,
        verbose=0
    ).ravel()

    available_count = 0
    occupied_count = 0

    details = []

    # --------------------------------------
    # STEP 4: VISUALIZE RESULTS
    # --------------------------------------

    for index, (space, probability) in enumerate(
        zip(detected_spaces, predictions),
        start=1
    ):

        occupied = (
            probability >= CLASSIFICATION_THRESHOLD
        )

        if occupied:

            status = "Occupied"

            color = (0, 0, 255)

            occupied_count += 1

            classification_confidence = float(
                probability
            )

        else:

            status = "Available"

            color = (0, 255, 0)

            available_count += 1

            classification_confidence = float(
                1 - probability
            )

        points = np.round(
            space["points"]
        ).astype(np.int32)

        # Draw parking space boundary
        cv2.polylines(
            output,
            [points],
            True,
            color,
            2
        )

        # Calculate center position
        x, y = points.mean(
            axis=0
        ).astype(int)

        # Draw parking space identifier
        cv2.putText(
            output,
            str(index),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

        # Store detailed results
        details.append({

            "Space ID": index,

            "Status": status,

            "Detection Confidence": round(
                space["confidence"] * 100,
                2
            ),

            "Classification Confidence": round(
                classification_confidence * 100,
                2
            )

        })

    # --------------------------------------
    # STEP 5: CALCULATE STATISTICS
    # --------------------------------------

    total = (
        available_count + occupied_count
    )

    occupancy_rate = (
        occupied_count / total * 100
    )

    statistics = {

        "total": total,

        "available": available_count,

        "occupied": occupied_count,

        "occupancy_rate": occupancy_rate,

        "processing_time": round(
            perf_counter() - start_time,
            3
        )

    }

    return output, statistics, details


# ==========================================
# TEST AUTOMATIC INFERENCE
# ==========================================

if __name__ == "__main__":

    print("\n===== SMARTPARK-AI 3.0 =====")

    yolo_model, cnn_model = load_models()

    # Test parking photograph
    image_path = ROOT / (
        "dataset/PKLot/PKLot/PUCPR/Cloudy/"
        "2012-09-28/2012-09-28_07_56_02.jpg"
    )

    image = cv2.imread(str(image_path))

    if image is None:

        raise FileNotFoundError(
            f"Cannot load image: {image_path}"
        )

    print("\nAnalyzing parking photograph...")

    output, stats, details = analyze_automatic(
        image,
        yolo_model,
        cnn_model
    )

    # Display results
    print("\n===== AUTOMATIC DETECTION RESULTS =====")

    print("Total detected spaces:", stats["total"])

    print("Available spaces:", stats["available"])

    print("Occupied spaces:", stats["occupied"])

    if stats["occupancy_rate"] is not None:

        print(
            f'Occupancy rate: '
            f'{stats["occupancy_rate"]:.2f}%'
        )

    else:

        print("Occupancy rate: N/A")
        print("No parking spaces detected.")

    print(
        f'Processing time: '
        f'{stats["processing_time"]:.3f} seconds'
    )

    print("XML file required: No")

    # Save result
    results_path = ROOT / "results"

    results_path.mkdir(exist_ok=True)

    output_path = (
        results_path / "automatic_detection.jpg"
    )

    cv2.imwrite(
        str(output_path),
        output
    )

    print("Result saved to:", output_path)

    # Display original and processed images
    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 8)
    )

    axes[0].imshow(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[0].set_title("Original Parking Image")
    axes[0].axis("off")

    axes[1].imshow(
        cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB
        )
    )

    axes[1].set_title(
        f'Detected: {stats["total"]}'
        f' | Available: {stats["available"]}'
        f' | Occupied: {stats["occupied"]}'
    )

    axes[1].axis("off")

    plt.suptitle(
        "SmartPark-AI 3.0 - Automatic Detection",
        fontsize=18
    )

    plt.tight_layout()

    plt.show()
