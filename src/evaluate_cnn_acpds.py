
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from automatic_inference import extract_detected_space


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "smartpark_cnn.keras"

DATASET_DIR = ROOT / "dataset" / "ACPDS"

IMAGES_DIR = DATASET_DIR / "images"

ANNOTATIONS_PATH = DATASET_DIR / "annotations.json"

RESULTS_DIR = ROOT / "results"

IMAGE_SIZE = (64, 64)

THRESHOLD = 0.5

CLASS_NAMES = ["Available", "Occupied"]


# ==========================================
# PREPROCESS PARKING SPACE
# ==========================================

def preprocess_space(image, roi):

    height, width = image.shape[:2]

    points = np.asarray(
        roi,
        dtype=np.float32
    ).reshape(4, 2)

    points[:, 0] *= width
    points[:, 1] *= height

    points[:, 0] = np.clip(
        points[:, 0], 0, width - 1
    )

    points[:, 1] = np.clip(
        points[:, 1], 0, height - 1
    )

    # Use the same extraction function as the app
    crop = extract_detected_space(
        image,
        points
    )

    if crop is None or crop.size == 0:
        raise ValueError("Empty parking space crop")

    crop = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    crop = tf.image.resize(
        crop,
        IMAGE_SIZE
    )

    crop = tf.cast(
        crop,
        tf.float32
    ) / 255.0

    return crop.numpy()


# ==========================================
# MAIN EVALUATION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - CNN ACPDS EVALUATION")
    print("=" * 60)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(ANNOTATIONS_PATH)

    print("\nLoading custom CNN model...")

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    print("CNN loaded successfully.")

    with open(
        ANNOTATIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    test_data = data["test"]

    file_names = test_data["file_names"]
    rois_list = test_data["rois_list"]
    occupancy_list = test_data["occupancy_list"]

    if not (
        len(file_names)
        == len(rois_list)
        == len(occupancy_list)
    ):
        raise ValueError("Inconsistent test annotations")

    y_true = []
    y_pred = []

    start_time = time.perf_counter()

    print("\nEvaluating ACPDS test parking spaces...\n")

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

        crops = []

        for roi in rois:

            crop = preprocess_space(
                image,
                roi
            )

            crops.append(crop)

        if not crops:
            continue

        batch = np.asarray(
            crops,
            dtype=np.float32
        )

        probabilities = model.predict(
            batch,
            batch_size=32,
            verbose=0
        ).reshape(-1)

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        true_labels = [
            int(value)
            for value in occupancy
        ]

        y_true.extend(true_labels)

        y_pred.extend(
            predictions.tolist()
        )

        correct = int(
            np.sum(
                predictions == np.asarray(true_labels)
            )
        )

        print(
            f"[{index}/{len(file_names)}] "
            f"{file_name} | "
            f"Spaces: {len(rois)} | "
            f"Correct: {correct}"
        )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    if len(y_true) != 1490:
        raise ValueError(
            f"Expected 1490 test samples, "
            f"received {len(y_true)}"
        )

    # ======================================
    # CALCULATE METRICS
    # ======================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    # ======================================
    # SAVE METRICS
    # ======================================

    results = {
        "model": "SmartPark Custom CNN",
        "training_dataset": "PKLot",
        "evaluation_dataset": "ACPDS",
        "split": "test",
        "evaluation_type": "ground_truth_roi_classification",
        "test_images": len(file_names),
        "test_spaces": len(y_true),
        "available_samples": y_true.count(0),
        "occupied_samples": y_true.count(1),
        "classification_threshold": THRESHOLD,
        "accuracy": round(float(accuracy), 6),
        "precision_occupied": round(float(precision), 6),
        "recall_occupied": round(float(recall), 6),
        "f1_score_occupied": round(float(f1), 6),
        "confusion_matrix": matrix.tolist(),
        "evaluation_time_seconds": round(
            elapsed_time, 3
        )
    }

    metrics_path = (
        RESULTS_DIR / "cnn_acpds_test_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    report_path = (
        RESULTS_DIR / "cnn_acpds_classification_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    # ======================================
    # SAVE CONFUSION MATRIX
    # ======================================

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        "Custom CNN - ACPDS Test Set"
    )

    plt.tight_layout()

    matrix_path = (
        RESULTS_DIR / "cnn_acpds_confusion_matrix.png"
    )

    plt.savefig(
        matrix_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ======================================
    # FINAL RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("CNN ACPDS EVALUATION RESULTS")
    print("=" * 60)

    print(f"Test spaces: {len(y_true)}")
    print(f"Accuracy:    {accuracy * 100:.2f}%")
    print(f"Precision:   {precision * 100:.2f}%")
    print(f"Recall:      {recall * 100:.2f}%")
    print(f"F1-score:    {f1 * 100:.2f}%")

    print("\nClassification report:\n")
    print(report)

    print("\nConfusion matrix:\n")
    print(matrix)

    print(
        f"\nEvaluation time: "
        f"{elapsed_time:.2f} seconds"
    )

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Report saved to: {report_path}")
    print(f"Confusion matrix saved to: {matrix_path}")

    print("\nCNN ACPDS EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
