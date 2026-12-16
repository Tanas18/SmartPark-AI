
import json
import time
from pathlib import Path

from ultralytics import YOLO


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "smartpark_yolo.pt"

DATA_PATH = (
    ROOT / "dataset" / "yolo_acpds" / "data.yaml"
)

RESULTS_DIR = ROOT / "results"

OUTPUT_FILE = (
    RESULTS_DIR / "acpds_baseline_metrics.json"
)


# ==========================================
# EVALUATE ORIGINAL YOLO MODEL
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - ACPDS BASELINE EVALUATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading original YOLO model...")

    model = YOLO(str(MODEL_PATH))

    print("Model loaded successfully.")

    print("\nEvaluating on ACPDS test dataset...")
    print("Images: 27")
    print("Parking space annotations: 1490")
    print("Device: CPU")

    start_time = time.perf_counter()

    metrics = model.val(
        data=str(DATA_PATH),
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
        name="acpds_baseline",
        exist_ok=False
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # ======================================
    # EXTRACT EVALUATION METRICS
    # ======================================

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    map50 = float(metrics.box.map50)
    map75 = float(metrics.box.map75)
    map5095 = float(metrics.box.map)

    if precision + recall > 0:

        f1_score = (
            2 * precision * recall
            / (precision + recall)
        )

    else:

        f1_score = 0.0

    results = {
        "model": "SmartPark YOLO v2",
        "training_dataset": "PKLot",
        "evaluation_dataset": "ACPDS",
        "split": "test",
        "test_images": 27,
        "ground_truth_spaces": 1490,
        "image_size": 640,
        "confidence_threshold": 0.001,
        "nms_iou": 0.7,
        "max_det": 1000,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1_score, 6),
        "mAP50": round(map50, 6),
        "mAP75": round(map75, 6),
        "mAP50_95": round(map5095, 6),
        "evaluation_time_seconds": round(
            elapsed_time, 3
        )
    }

    # ======================================
    # SAVE RESULTS
    # ======================================

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("ACPDS BASELINE EVALUATION RESULTS")
    print("=" * 60)

    print(f"Precision:    {precision * 100:.2f}%")
    print(f"Recall:       {recall * 100:.2f}%")
    print(f"F1-score:     {f1_score * 100:.2f}%")
    print(f"mAP50:        {map50 * 100:.2f}%")
    print(f"mAP75:        {map75 * 100:.2f}%")
    print(f"mAP50-95:     {map5095 * 100:.2f}%")

    print(
        f"\nEvaluation time: "
        f"{elapsed_time:.2f} seconds"
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\nBASELINE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
