
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/smartpark_yolo_v3.pt"

DATASET_DIR = ROOT / "dataset/ACPDS"

RESULTS_DIR = ROOT / "results"

OUTPUT_DIR = RESULTS_DIR / "detection_optimization"

MATCH_IOU = 0.50

CONFIGURATIONS = [
    {"name": "A", "imgsz": 1280, "conf": 0.15, "iou": 0.50},
    {"name": "B", "imgsz": 1280, "conf": 0.25, "iou": 0.50},
    {"name": "C", "imgsz": 1280, "conf": 0.25, "iou": 0.30},
    {"name": "D", "imgsz": 640, "conf": 0.25, "iou": 0.30},
    {"name": "E", "imgsz": 960, "conf": 0.25, "iou": 0.30},
    {"name": "F", "imgsz": 960, "conf": 0.35, "iou": 0.30}
]


# ==========================================
# POLYGON INTERSECTION OVER UNION
# ==========================================

def polygon_iou(poly1, poly2):

    poly1 = cv2.convexHull(
        np.asarray(poly1, dtype=np.float32)
    )

    poly2 = cv2.convexHull(
        np.asarray(poly2, dtype=np.float32)
    )

    area1 = cv2.contourArea(poly1)
    area2 = cv2.contourArea(poly2)

    if area1 <= 0 or area2 <= 0:
        return 0.0

    intersection, _ = cv2.intersectConvexConvex(
        poly1,
        poly2
    )

    intersection = max(
        0.0,
        min(float(intersection), area1, area2)
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==========================================
# MATCH PREDICTIONS TO ANNOTATIONS
# ==========================================

def match_predictions(
    predictions,
    confidences,
    ground_truth
):

    matched = set()

    tp = 0
    fp = 0

    # Match highest-confidence predictions first
    order = np.argsort(-confidences)

    for index in order:

        prediction = predictions[index]

        best_iou = 0.0
        best_index = -1

        for gt_index, actual in enumerate(
            ground_truth
        ):

            if gt_index in matched:
                continue

            overlap = polygon_iou(
                prediction,
                actual
            )

            if overlap > best_iou:

                best_iou = overlap
                best_index = gt_index

        if (
            best_index >= 0
            and best_iou >= MATCH_IOU
        ):

            matched.add(best_index)
            tp += 1

        else:

            fp += 1

    fn = len(ground_truth) - len(matched)

    return tp, fp, fn


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

def load_validation_data():

    annotations_path = (
        DATASET_DIR / "annotations.json"
    )

    with open(
        annotations_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    validation = data["valid"]

    samples = []

    if len(validation["file_names"]) != len(
        validation["rois_list"]
    ):
        raise ValueError("Invalid validation annotations")

    for file_name, rois in zip(
        validation["file_names"],
        validation["rois_list"]
    ):

        image_path = (
            DATASET_DIR / "images" / file_name
        )

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        samples.append({
            "path": image_path,
            "rois": rois
        })

    total_spaces = sum(
        len(sample["rois"])
        for sample in samples
    )

    if len(samples) != 35 or total_spaces != 1904:
        raise ValueError(
            "Unexpected validation dataset size"
        )

    return samples


# ==========================================
# DRAW PREDICTIONS
# ==========================================

def save_visualization(
    image,
    predictions,
    ground_truth,
    config_name,
    file_name
):

    actual_image = image.copy()
    predicted_image = image.copy()

    thickness = max(
        2,
        int(max(image.shape[:2]) / 600)
    )

    for points in ground_truth:

        cv2.polylines(
            actual_image,
            [np.round(points).astype(np.int32)],
            True,
            (0, 255, 0),
            thickness
        )

    for points in predictions:

        cv2.polylines(
            predicted_image,
            [np.round(points).astype(np.int32)],
            True,
            (255, 120, 0),
            thickness
        )

    height, width = image.shape[:2]

    scale = min(1.0, 1000 / width)

    size = (
        max(1, int(width * scale)),
        max(1, int(height * scale))
    )

    actual_image = cv2.resize(
        actual_image,
        size
    )

    predicted_image = cv2.resize(
        predicted_image,
        size
    )

    comparison = np.hstack([
        actual_image,
        predicted_image
    ])

    comparison = cv2.copyMakeBorder(
        comparison,
        40, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    cv2.putText(
        comparison,
        f"Ground truth: {len(ground_truth)}",
        (10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2
    )

    cv2.putText(
        comparison,
        f"Config {config_name}: {len(predictions)}",
        (size[0] + 10, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (30, 30, 30),
        2
    )

    output_path = (
        OUTPUT_DIR
        / f"config_{config_name}_{file_name}"
    )

    cv2.imwrite(
        str(output_path),
        comparison
    )


# ==========================================
# EVALUATE ONE CONFIGURATION
# ==========================================

def evaluate_configuration(
    model,
    samples,
    config
):

    print("\n" + "=" * 65)

    print(
        f"CONFIGURATION {config['name']} | "
        f"Resolution: {config['imgsz']} | "
        f"Confidence: {config['conf']} | "
        f"NMS IoU: {config['iou']}"
    )

    print("=" * 65)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    count_errors = []
    inference_times = []

    for index, sample in enumerate(
        samples,
        start=1
    ):

        image = cv2.imread(
            str(sample["path"])
        )

        if image is None:
            raise ValueError(
                f"Cannot read {sample['path']}"
            )

        height, width = image.shape[:2]

        ground_truth = []

        for roi in sample["rois"]:

            points = np.asarray(
                roi,
                dtype=np.float32
            ).reshape(4, 2)

            points[:, 0] *= width
            points[:, 1] *= height

            ground_truth.append(points)

        start_time = time.perf_counter()

        result = model.predict(
            source=image,
            imgsz=config["imgsz"],
            conf=config["conf"],
            iou=config["iou"],
            max_det=1000,
            device="cpu",
            verbose=False
        )[0]

        elapsed = (
            time.perf_counter() - start_time
        )

        inference_times.append(elapsed)

        if result.obb is not None:

            predictions = (
                result.obb.xyxyxyxy
                .cpu()
                .numpy()
            )

            confidences = (
                result.obb.conf
                .cpu()
                .numpy()
            )

        else:

            predictions = np.empty(
                (0, 4, 2),
                dtype=np.float32
            )

            confidences = np.empty(
                0,
                dtype=np.float32
            )

        tp, fp, fn = match_predictions(
            predictions,
            confidences,
            ground_truth
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        count_errors.append(
            abs(
                len(predictions)
                - len(ground_truth)
            )
        )

        # Save the same three validation examples
        if index in [1, 18, 35]:

            save_visualization(
                image,
                predictions,
                ground_truth,
                config["name"],
                sample["path"].name
            )

        print(
            f"[{index:02d}/{len(samples)}] "
            f"{sample['path'].name} | "
            f"Actual: {len(ground_truth):3d} | "
            f"Predicted: {len(predictions):3d} | "
            f"TP: {tp:3d} | "
            f"FP: {fp:3d} | "
            f"FN: {fn:3d}"
        )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    results = {
        **config,
        "precision": round(precision * 100, 4),
        "recall": round(recall * 100, 4),
        "f1": round(f1 * 100, 4),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "count_mae": round(
            float(np.mean(count_errors)), 4
        ),
        "average_inference_seconds": round(
            float(np.mean(inference_times)), 4
        )
    }

    print(
        f"\nPrecision: {precision * 100:.2f}%"
    )

    print(
        f"Recall:    {recall * 100:.2f}%"
    )

    print(
        f"F1-score:  {f1 * 100:.2f}%"
    )

    print(
        f"Count MAE: {results['count_mae']:.2f}"
    )

    return results


# ==========================================
# MAIN OPTIMIZATION EXPERIMENT
# ==========================================

def main():

    print("=" * 65)
    print("SMARTPARK-AI - DETECTION OPTIMIZATION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading YOLO V3...")

    model = YOLO(str(MODEL_PATH))

    samples = load_validation_data()

    print("Validation images:", len(samples))
    print("Ground truth spaces: 1904")
    print("Configurations:", len(CONFIGURATIONS))
    print("Matching polygon IoU: 0.50")

    all_results = []

    start_time = time.perf_counter()

    for config in CONFIGURATIONS:

        results = evaluate_configuration(
            model,
            samples,
            config
        )

        all_results.append(results)

    df = pd.DataFrame(all_results)

    df = df.sort_values(
        by=["f1", "count_mae"],
        ascending=[False, True]
    ).reset_index(drop=True)

    csv_path = (
        OUTPUT_DIR / "optimization_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    best_config = df.iloc[0].to_dict()

    json_path = (
        OUTPUT_DIR / "best_configuration.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_config,
            file,
            indent=4
        )

    print("\n" + "=" * 80)
    print("FINAL CONFIGURATION COMPARISON")
    print("=" * 80)

    columns = [
        "name",
        "imgsz",
        "conf",
        "iou",
        "precision",
        "recall",
        "f1",
        "count_mae",
        "average_inference_seconds"
    ]

    print(
        df[columns].to_string(index=False)
    )

    print("\nBEST CONFIGURATION BY F1-SCORE")
    print("-" * 40)

    for key, value in best_config.items():

        print(f"{key}: {value}")

    elapsed = (
        time.perf_counter() - start_time
    )

    print(
        f"\nTotal experiment time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")

    print("\nDETECTION OPTIMIZATION COMPLETED")

    print("No model weights modified.")


if __name__ == "__main__":
    main()
