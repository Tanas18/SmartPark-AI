
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from ultralytics import YOLO

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from automatic_inference import extract_detected_space
from optimize_detection import polygon_iou


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "ACPDS"

RESULTS_DIR = ROOT / "results" / "end_to_end"

YOLO_PATH = ROOT / "models" / "smartpark_yolo_v3.pt"

CNN_PATH = ROOT / "models" / "smartpark_cnn_v3.keras"

IMAGE_SIZE = 960
DETECTION_THRESHOLD = 0.25
NMS_IOU = 0.30
MATCH_IOU = 0.50
CLASSIFICATION_THRESHOLD = 0.50


# ==========================================
# DETECT AND CLASSIFY PARKING SPACES
# ==========================================

def predict_spaces(image, yolo_model, cnn_model):

    result = yolo_model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=DETECTION_THRESHOLD,
        iou=NMS_IOU,
        max_det=1000,
        device="cpu",
        verbose=False
    )[0]

    spaces = []
    crops = []

    if result.obb is None:
        return spaces

    polygons = result.obb.xyxyxyxy.cpu().numpy()
    confidences = result.obb.conf.cpu().numpy()

    for points, confidence in zip(
        polygons, confidences
    ):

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

        if crop is None or crop.size == 0:
            continue

        crop = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        )

        crop = tf.image.resize(
            crop,
            [64, 64]
        )

        crop = tf.cast(
            crop,
            tf.float32
        ) / 255.0

        crops.append(crop)

        spaces.append({
            "points": points,
            "confidence": float(confidence)
        })

    if not crops:
        return []

    probabilities = cnn_model.predict(
        tf.stack(crops),
        verbose=0
    ).reshape(-1)

    for space, probability in zip(
        spaces, probabilities
    ):

        space["occupied"] = int(
            probability >= CLASSIFICATION_THRESHOLD
        )

        space["probability"] = float(probability)

    return spaces


# ==========================================
# MATCH DETECTIONS TO GROUND TRUTH
# ==========================================

def match_spaces(predictions, ground_truth):

    matched_gt = set()
    matches = []

    order = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i]["confidence"],
        reverse=True
    )

    for pred_index in order:

        prediction = predictions[pred_index]

        best_index = -1
        best_iou = 0.0

        for gt_index, actual in enumerate(
            ground_truth
        ):

            if gt_index in matched_gt:
                continue

            overlap = polygon_iou(
                prediction["points"],
                actual
            )

            if overlap > best_iou:

                best_iou = overlap
                best_index = gt_index

        if (
            best_index >= 0
            and best_iou >= MATCH_IOU
        ):

            matched_gt.add(best_index)

            matches.append(
                (pred_index, best_index)
            )

    return matches


# ==========================================
# SAFE DIVISION
# ==========================================

def safe_divide(a, b):

    return a / b if b else 0.0


# ==========================================
# MAIN EVALUATION
# ==========================================

def main():

    print("=" * 65)
    print("SMARTPARK-AI - END-TO-END EVALUATION")
    print("=" * 65)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading YOLO V3 and CNN V3...")

    yolo_model = YOLO(str(YOLO_PATH))

    cnn_model = tf.keras.models.load_model(
        str(CNN_PATH),
        compile=False
    )

    with open(
        DATASET_DIR / "annotations.json",
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)["test"]

    file_names = data["file_names"]
    rois_list = data["rois_list"]
    occupancy_list = data["occupancy_list"]

    if not (
        len(file_names)
        == len(rois_list)
        == len(occupancy_list)
        == 27
    ):
        raise ValueError(
            "Unexpected test dataset structure"
        )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    correct_status = 0

    y_true = []
    y_pred = []

    rows = []

    print("\nEvaluating complete pipeline...\n")

    for index, (file_name, rois, occupancy) in enumerate(
        zip(file_names, rois_list, occupancy_list),
        start=1
    ):

        image = cv2.imread(
            str(DATASET_DIR / "images" / file_name)
        )

        if image is None:
            raise ValueError(
                f"Cannot read {file_name}"
            )

        if len(rois) != len(occupancy):
            raise ValueError(
                f"Annotation mismatch: {file_name}"
            )

        height, width = image.shape[:2]

        ground_truth = []

        for roi in rois:

            points = np.asarray(
                roi,
                dtype=np.float32
            ).reshape(4, 2)

            points[:, 0] *= width
            points[:, 1] *= height

            ground_truth.append(points)

        actual_labels = [
            int(value) for value in occupancy
        ]

        # Run complete prediction pipeline
        start_time = time.perf_counter()

        predictions = predict_spaces(
            image,
            yolo_model,
            cnn_model
        )

        processing_time = (
            time.perf_counter() - start_time
        )

        matches = match_spaces(
            predictions,
            ground_truth
        )

        tp = len(matches)
        fp = len(predictions) - tp
        fn = len(ground_truth) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        correct = 0

        for pred_index, gt_index in matches:

            actual = actual_labels[gt_index]

            predicted = predictions[
                pred_index
            ]["occupied"]

            y_true.append(actual)
            y_pred.append(predicted)

            if actual == predicted:
                correct += 1

        correct_status += correct

        # Actual statistics
        actual_total = len(actual_labels)
        actual_occupied = sum(actual_labels)

        actual_available = (
            actual_total - actual_occupied
        )

        # Predicted statistics
        predicted_total = len(predictions)

        predicted_occupied = sum(
            item["occupied"]
            for item in predictions
        )

        predicted_available = (
            predicted_total - predicted_occupied
        )

        actual_rate = (
            safe_divide(
                actual_occupied,
                actual_total
            ) * 100
        )

        predicted_rate = (
            predicted_occupied / predicted_total * 100
            if predicted_total
            else None
        )

        occupancy_error = (
            abs(predicted_rate - actual_rate)
            if predicted_rate is not None
            else None
        )

        rows.append({
            "image": file_name,

            "actual_total": actual_total,
            "predicted_total": predicted_total,

            "actual_available": actual_available,
            "predicted_available": predicted_available,

            "actual_occupied": actual_occupied,
            "predicted_occupied": predicted_occupied,

            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,

            "correct_status": correct,

            "total_count_error": abs(
                predicted_total - actual_total
            ),

            "available_count_error": abs(
                predicted_available - actual_available
            ),

            "occupied_count_error": abs(
                predicted_occupied - actual_occupied
            ),

            "actual_occupancy_rate": actual_rate,
            "predicted_occupancy_rate": predicted_rate,
            "occupancy_error_pp": occupancy_error,

            "processing_seconds": processing_time
        })

        print(
            f"[{index:02d}/27] {file_name} | "
            f"Actual: {actual_total:3d} | "
            f"Predicted: {predicted_total:3d} | "
            f"Matched: {tp:3d} | "
            f"Correct status: {correct:3d}"
        )

    # ======================================
    # FINAL METRICS
    # ======================================

    total_ground_truth = total_tp + total_fn
    total_predictions = total_tp + total_fp

    if total_ground_truth != 1490:
        raise ValueError(
            "Unexpected ground truth annotation count"
        )

    precision = safe_divide(
        total_tp,
        total_predictions
    )

    recall = safe_divide(
        total_tp,
        total_ground_truth
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    classification_accuracy = (
        accuracy_score(y_true, y_pred)
        if y_true else None
    )

    joint_precision = safe_divide(
        correct_status,
        total_predictions
    )

    joint_recall = safe_divide(
        correct_status,
        total_ground_truth
    )

    joint_f1 = safe_divide(
        2 * joint_precision * joint_recall,
        joint_precision + joint_recall
    )

    df = pd.DataFrame(rows)

    valid_rates = df["occupancy_error_pp"].dropna()

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    metrics = {
        "test_images": len(rows),
        "ground_truth_spaces": total_ground_truth,
        "predicted_spaces": total_predictions,

        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,

        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": f1,

        "matched_classification_accuracy": (
            float(classification_accuracy)
            if classification_accuracy is not None
            else None
        ),

        "correctly_detected_and_classified": (
            correct_status
        ),

        "end_to_end_precision": joint_precision,
        "end_to_end_recall": joint_recall,
        "end_to_end_f1": joint_f1,

        "total_count_mae": float(
            df["total_count_error"].mean()
        ),

        "available_count_mae": float(
            df["available_count_error"].mean()
        ),

        "occupied_count_mae": float(
            df["occupied_count_error"].mean()
        ),

        "occupancy_rate_mae_pp": (
            float(valid_rates.mean())
            if len(valid_rates)
            else None
        ),

        "images_with_occupancy_estimate": len(
            valid_rates
        ),

        "average_processing_seconds": float(
            df["processing_seconds"].mean()
        ),

        "confusion_matrix_matched_spaces": (
            matrix.tolist()
        ),

        "configuration": {
            "imgsz": IMAGE_SIZE,
            "detection_threshold": DETECTION_THRESHOLD,
            "nms_iou": NMS_IOU,
            "matching_polygon_iou": MATCH_IOU,
            "classification_threshold": (
                CLASSIFICATION_THRESHOLD
            )
        }
    }

    # ======================================
    # SAVE RESULTS
    # ======================================

    df.to_csv(
        RESULTS_DIR / "per_image_results.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "end_to_end_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    if y_true:

        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Available", "Occupied"],
            digits=4,
            zero_division=0
        )

        (
            RESULTS_DIR / "classification_report.txt"
        ).write_text(
            report,
            encoding="utf-8"
        )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 65)
    print("FINAL END-TO-END RESULTS")
    print("=" * 65)

    for key, value in metrics.items():

        if key == "configuration":
            continue

        if value is None:

            print(f"{key}: N/A")

        elif isinstance(value, float):

            if key in [
                "detection_precision",
                "detection_recall",
                "detection_f1",
                "matched_classification_accuracy",
                "end_to_end_precision",
                "end_to_end_recall",
                "end_to_end_f1"
            ]:

                print(
                    f"{key}: {value * 100:.2f}%"
                )

            else:

                print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print(f"\nResults saved to: {RESULTS_DIR}")

    print("\nEND-TO-END EVALUATION COMPLETED")
    print("No model weights modified.")


if __name__ == "__main__":
    main()
