
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from automatic_inference import extract_detected_space


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"

MODELS = {
    "V2": ROOT / "models" / "smartpark_cnn.keras",
    "V3": ROOT / "models" / "smartpark_cnn_v3.keras"
}

PKLOT_CSV = ROOT / "dataset" / "test_small.csv"

ACPDS_DIR = ROOT / "dataset" / "ACPDS"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
THRESHOLD = 0.5

CLASS_NAMES = ["Available", "Occupied"]


# ==========================================
# LOAD PKLOT TEST DATA
# ==========================================

def load_pklot_test():

    print("\nPreparing PKLot test samples...")

    df = pd.read_csv(PKLOT_CSV)

    images = []
    labels = []

    for path_value, label in zip(
        df["path"], df["label"]
    ):

        path = Path(str(path_value))

        if not path.is_absolute():
            path = ROOT / path

        image = tf.io.read_file(str(path))

        image = tf.image.decode_jpeg(
            image,
            channels=3
        )

        image = tf.image.resize(
            image,
            IMAGE_SIZE
        )

        image = tf.cast(
            image,
            tf.float32
        ) / 255.0

        images.append(image.numpy())
        labels.append(int(label))

    if len(images) != 1500:
        raise ValueError(
            f"Expected 1500 PKLot samples, "
            f"received {len(images)}"
        )

    print("PKLot samples:", len(images))

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32)
    )


# ==========================================
# LOAD ACPDS TEST DATA
# ==========================================

def load_acpds_test():

    print("\nPreparing ACPDS test samples...")

    annotations_path = (
        ACPDS_DIR / "annotations.json"
    )

    with open(
        annotations_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    test_data = data["test"]

    images = []
    labels = []

    for file_name, rois, occupancy in zip(
        test_data["file_names"],
        test_data["rois_list"],
        test_data["occupancy_list"]
    ):

        image_path = (
            ACPDS_DIR / "images" / file_name
        )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        height, width = image.shape[:2]

        if len(rois) != len(occupancy):
            raise ValueError(
                f"Annotation mismatch: {file_name}"
            )

        for roi, occupied in zip(
            rois, occupancy
        ):

            points = np.asarray(
                roi,
                dtype=np.float32
            ).reshape(4, 2)

            points[:, 0] *= width
            points[:, 1] *= height

            points[:, 0] = np.clip(
                points[:, 0],
                0,
                width - 1
            )

            points[:, 1] = np.clip(
                points[:, 1],
                0,
                height - 1
            )

            crop = extract_detected_space(
                image,
                points
            )

            if crop is None or crop.size == 0:
                raise ValueError(
                    f"Invalid crop: {file_name}"
                )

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

            images.append(crop.numpy())

            labels.append(int(occupied))

    if len(images) != 1490:
        raise ValueError(
            f"Expected 1490 ACPDS samples, "
            f"received {len(images)}"
        )

    print("ACPDS samples:", len(images))

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32)
    )


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(
    model,
    model_name,
    dataset_name,
    images,
    labels
):

    print("\n" + "=" * 60)

    print(
        f"EVALUATING CNN {model_name} "
        f"ON {dataset_name}"
    )

    print("=" * 60)

    start_time = time.perf_counter()

    probabilities = model.predict(
        images,
        batch_size=BATCH_SIZE,
        verbose=0
    ).reshape(-1)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    elapsed_time = (
        time.perf_counter() - start_time
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    results = {
        "samples": len(labels),

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision_occupied": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall_occupied": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1_score_occupied": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "correct_available": int(tn),

        "false_occupied": int(fp),

        "false_available": int(fn),

        "correct_occupied": int(tp),

        "confusion_matrix": matrix.tolist(),

        "prediction_time_seconds": round(
            elapsed_time, 3
        )
    }

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    report_path = (
        RESULTS_DIR
        / f"cnn_{model_name.lower()}_"
          f"{dataset_name.lower()}_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print(
        f"Accuracy:  "
        f"{results['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision: "
        f"{results['precision_occupied'] * 100:.2f}%"
    )

    print(
        f"Recall:    "
        f"{results['recall_occupied'] * 100:.2f}%"
    )

    print(
        f"F1-score:  "
        f"{results['f1_score_occupied'] * 100:.2f}%"
    )

    print("\nClassification report:\n")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    print(f"\nFalse available: {fn}")
    print(f"False occupied:  {fp}")

    return results


# ==========================================
# PRINT COMPARISON
# ==========================================

def print_comparison(dataset_name, results):

    old = results["V2"]
    new = results["V3"]

    print("\n" + "=" * 65)
    print(f"CNN COMPARISON - {dataset_name}")
    print("=" * 65)

    print(
        f"{'Metric':<20}"
        f"{'CNN V2':>12}"
        f"{'CNN V3':>12}"
        f"{'Change':>16}"
    )

    print("-" * 65)

    metrics = {
        "accuracy": "Accuracy",
        "precision_occupied": "Precision",
        "recall_occupied": "Recall",
        "f1_score_occupied": "F1-score"
    }

    for key, name in metrics.items():

        old_value = old[key] * 100
        new_value = new[key] * 100

        change = new_value - old_value

        print(
            f"{name:<20}"
            f"{old_value:>11.2f}%"
            f"{new_value:>11.2f}%"
            f"{change:>+12.2f} pp"
        )

    for key, name in [
        ("false_available", "False available"),
        ("false_occupied", "False occupied")
    ]:

        change = new[key] - old[key]

        print(
            f"{name:<20}"
            f"{old[key]:>12}"
            f"{new[key]:>12}"
            f"{change:>+16}"
        )


# ==========================================
# SAVE CONFUSION MATRIX COMPARISON
# ==========================================

def save_confusion_matrices(all_results):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    for row, dataset_name in enumerate(
        ["PKLot", "ACPDS"]
    ):

        for column, model_name in enumerate(
            ["V2", "V3"]
        ):

            results = (
                all_results[dataset_name][model_name]
            )

            matrix = np.asarray(
                results["confusion_matrix"]
            )

            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=CLASS_NAMES
            )

            display.plot(
                ax=axes[row, column],
                cmap="Blues",
                colorbar=False
            )

            accuracy = results["accuracy"] * 100

            axes[row, column].set_title(
                f"{dataset_name} - CNN {model_name}\n"
                f"Accuracy: {accuracy:.2f}%"
            )

    fig.suptitle(
        "SmartPark CNN - Performance Comparison",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_path = (
        RESULTS_DIR
        / "cnn_v3_confusion_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nConfusion matrices: {output_path}")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - FINAL CNN EVALUATION")
    print("=" * 60)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_path in MODELS.values():

        if not model_path.exists():
            raise FileNotFoundError(model_path)

    datasets = {
        "PKLot": load_pklot_test(),
        "ACPDS": load_acpds_test()
    }

    all_results = {
        "PKLot": {},
        "ACPDS": {}
    }

    for model_name, model_path in MODELS.items():

        print(f"\nLoading CNN {model_name}...")

        model = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )

        for dataset_name, dataset in datasets.items():

            images, labels = dataset

            results = evaluate_model(
                model,
                model_name,
                dataset_name,
                images,
                labels
            )

            all_results[dataset_name][model_name] = (
                results
            )

        del model

        tf.keras.backend.clear_session()

    for dataset_name, results in all_results.items():

        print_comparison(
            dataset_name,
            results
        )

    final_results = {
        "evaluation_type": "classification_only",
        "classification_threshold": THRESHOLD,
        "image_size": [64, 64, 3],
        "results": all_results
    }

    output_path = (
        RESULTS_DIR / "cnn_v3_test_metrics.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    save_confusion_matrices(all_results)

    print("\n" + "=" * 60)
    print("FINAL CNN EVALUATION COMPLETED")
    print("=" * 60)

    print(f"\nMetrics saved to: {output_path}")

    print("\nBoth CNN models preserved.")
    print("YOLO V3 model preserved.")


if __name__ == "__main__":
    main()
