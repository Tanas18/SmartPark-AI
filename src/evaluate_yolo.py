from ultralytics import YOLO
from pathlib import Path
import json


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/smartpark_yolo.pt"

DATA_PATH = ROOT / "dataset/yolo/data.yaml"

RESULTS_PATH = ROOT / "results/yolo"


# ==========================================
# EVALUATE YOLO
# ==========================================

def evaluate_yolo():

    print("\n===== SMARTPARK-AI YOLO EVALUATION =====")

    # Load trained model
    model = YOLO(str(MODEL_PATH))

    # Evaluate on the test dataset
    metrics = model.val(

        data=str(DATA_PATH),

        split="test",

        imgsz=640,

        batch=4,

        device="cpu",

        workers=0,

        plots=True,

        project=str(RESULTS_PATH),

        name="test_evaluation"
    )

    # Extract evaluation metrics
    precision = float(metrics.box.mp)

    recall = float(metrics.box.mr)

    map50 = float(metrics.box.map50)

    map75 = float(metrics.box.map75)

    map5095 = float(metrics.box.map)

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0
    )

    # Store results
    results = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mAP50": map50,
        "mAP75": map75,
        "mAP50-95": map5095
    }

    # Display evaluation results
    print("\n===== YOLO TEST RESULTS =====")

    for name, value in results.items():

        print(f"{name}: {value * 100:.2f}%")

    # Save results for dashboard
    report_path = (
        ROOT / "results/yolo_test_metrics.json"
    )

    with open(report_path, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nEvaluation completed successfully!")

    print("Metrics saved to:", report_path)


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    evaluate_yolo()