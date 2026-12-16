
import json
import time
from pathlib import Path

from ultralytics import YOLO


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "smartpark_yolo_v3.pt"

RESULTS_DIR = ROOT / "results"

DATASETS = {
    "ACPDS": {
        "path": ROOT / "dataset" / "yolo_acpds" / "data.yaml",
        "images": 27,
        "annotations": 1490
    },
    "PKLot": {
        "path": ROOT / "dataset" / "yolo" / "data.yaml",
        "images": 100,
        "annotations": 5884
    }
}


# ==========================================
# BASELINE RESULTS
# ==========================================

BASELINE = {
    "ACPDS": {
        "precision": 0.1504,
        "recall": 0.0604,
        "f1_score": 0.0862,
        "mAP50": 0.0295,
        "mAP75": 0.0,
        "mAP50_95": 0.0054
    },
    "PKLot": {
        "precision": 0.9830,
        "recall": 0.9784,
        "f1_score": 0.9807,
        "mAP50": 0.9894,
        "mAP75": 0.7145,
        "mAP50_95": 0.6081
    }
}


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_dataset(model, name, config):

    print("\n" + "=" * 60)
    print(f"EVALUATING YOLO V3 ON {name}")
    print("=" * 60)

    start_time = time.perf_counter()

    metrics = model.val(
        data=str(config["path"]),
        split="test",
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        conf=0.001,
        iou=0.7,
        max_det=1000,
        plots=True,
        project=str(RESULTS_DIR / "yolo"),
        name=f"v3_test_{name.lower()}",
        exist_ok=False
    )

    elapsed_time = time.perf_counter() - start_time

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    results = {
        "test_images": config["images"],
        "ground_truth_spaces": config["annotations"],
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1_score, 6),
        "mAP50": round(float(metrics.box.map50), 6),
        "mAP75": round(float(metrics.box.map75), 6),
        "mAP50_95": round(float(metrics.box.map), 6),
        "evaluation_time_seconds": round(elapsed_time, 3)
    }

    return results


# ==========================================
# DISPLAY MODEL COMPARISON
# ==========================================

def print_comparison(name, results):

    print("\n" + "=" * 65)
    print(f"MODEL COMPARISON - {name}")
    print("=" * 65)

    print(
        f"{'Metric':<18}"
        f"{'YOLO V2':>12}"
        f"{'YOLO V3':>12}"
        f"{'Change':>15}"
    )

    print("-" * 65)

    metrics = {
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
        "mAP50": "mAP50",
        "mAP75": "mAP75",
        "mAP50_95": "mAP50-95"
    }

    for key, label in metrics.items():

        old = BASELINE[name][key] * 100
        new = results[key] * 100
        difference = new - old

        print(
            f"{label:<18}"
            f"{old:>11.2f}%"
            f"{new:>11.2f}%"
            f"{difference:>+12.2f} pp"
        )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - YOLO V3 FINAL EVALUATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    for config in DATASETS.values():

        if not config["path"].exists():
            raise FileNotFoundError(config["path"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading trained YOLO V3 model...")

    model = YOLO(str(MODEL_PATH))

    all_results = {}

    for name, config in DATASETS.items():

        results = evaluate_dataset(
            model,
            name,
            config
        )

        comparison = {
            key: round(
                (results[key] - value) * 100,
                4
            )
            for key, value in BASELINE[name].items()
        }

        all_results[name] = {
            "baseline_v2": BASELINE[name],
            "improved_v3": results,
            "change_percentage_points": comparison
        }

    for name in DATASETS:

        print_comparison(
            name,
            all_results[name]["improved_v3"]
        )

    output_file = (
        RESULTS_DIR / "yolo_v3_test_metrics.json"
    )

    final_results = {
        "model": "SmartPark YOLO v3",
        "architecture": "YOLO11n-OBB",
        "training_dataset": "PKLot + ACPDS",
        "image_size": 640,
        "confidence_threshold": 0.001,
        "nms_iou": 0.7,
        "max_det": 1000,
        "results": all_results
    }

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("YOLO V3 EVALUATION COMPLETED")
    print("=" * 60)

    print(f"\nResults saved to: {output_file}")

    print("\nOriginal YOLO model preserved.")
    print("Original CNN model preserved.")
    print("YOLO V3 model preserved.")


if __name__ == "__main__":
    main()
