
import time
import json
import shutil
from pathlib import Path

from ultralytics import YOLO


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "smartpark_yolo.pt"

DATA_PATH = ROOT / "dataset" / "yolo_v3" / "data.yaml"

RESULTS_DIR = ROOT / "results" / "yolo"

RUN_NAME = "parking_space_detector_v3"

OUTPUT_MODEL = (
    ROOT / "models" / "smartpark_yolo_v3.pt"
)


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

TRAINING_CONFIG = {
    "epochs": 30,
    "imgsz": 640,
    "batch": 4,
    "device": "cpu",
    "workers": 0,

    # Optimization
    "optimizer": "AdamW",
    "lr0": 0.0005,
    "lrf": 0.01,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "warmup_epochs": 2,
    "warmup_bias_lr": 0.001,
    "cos_lr": True,

    # Training control
    "patience": 8,
    "seed": 42,
    "deterministic": True,
    "amp": False,
    "cache": False,
    "resume": False,
    "freeze": 0,

    # Data augmentation
    "degrees": 15.0,
    "translate": 0.05,
    "scale": 0.3,
    "shear": 0.0,
    "perspective": 0.0,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "mosaic": 0.0,
    "mixup": 0.0,
    "copy_paste": 0.0,

    # Saving and validation
    "save": True,
    "save_period": 5,
    "plots": True,
    "val": True,
    "max_det": 1000,
    "verbose": True,
    "exist_ok": False
}


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - YOLO V3 FINE-TUNING")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if OUTPUT_MODEL.exists():
        raise FileExistsError(
            f"Model already exists: {OUTPUT_MODEL}"
        )

    if (RESULTS_DIR / RUN_NAME).exists():
        raise FileExistsError(
            "Training directory already exists. "
            "Rename it or resume the previous run."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nStarting model:", MODEL_PATH)
    print("Combined dataset:", DATA_PATH)
    print("Training images: 731")
    print("Validation images: 135")
    print("Training annotations: 35510")
    print("Device: CPU")

    # Load our existing trained model
    model = YOLO(str(MODEL_PATH))

    print("\nOriginal YOLO model loaded.")
    print("Starting fine-tuning...\n")

    start_time = time.perf_counter()

    # Train using PKLot + ACPDS
    model.train(
        data=str(DATA_PATH),
        project=str(RESULTS_DIR),
        name=RUN_NAME,
        **TRAINING_CONFIG
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # ======================================
    # SAVE BEST MODEL
    # ======================================

    run_dir = Path(model.trainer.save_dir)

    best_weights = (
        run_dir / "weights" / "best.pt"
    )

    last_weights = (
        run_dir / "weights" / "last.pt"
    )

    if not best_weights.exists():
        raise FileNotFoundError(
            f"Best weights not found: {best_weights}"
        )

    shutil.copy2(
        best_weights,
        OUTPUT_MODEL
    )

    # ======================================
    # SAVE TRAINING SUMMARY
    # ======================================

    summary = {
        "model": "SmartPark YOLO v3",
        "architecture": "YOLO11n-OBB",
        "starting_weights": str(MODEL_PATH),
        "training_dataset": "PKLot + ACPDS",
        "training_images": 731,
        "validation_images": 135,
        "test_images": 127,
        "training_annotations": 35510,
        "total_annotations": 50672,
        "training_configuration": TRAINING_CONFIG,
        "training_time_seconds": round(
            elapsed_time, 2
        ),
        "training_time_hours": round(
            elapsed_time / 3600, 4
        ),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "exported_model": str(OUTPUT_MODEL)
    }

    summary_path = (
        ROOT / "results"
        / "yolo_v3_training_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ======================================
    # FINAL OUTPUT
    # ======================================

    print("\n" + "=" * 60)
    print("YOLO V3 TRAINING COMPLETED")
    print("=" * 60)

    print(
        f"Training duration: "
        f"{elapsed_time / 3600:.2f} hours"
    )

    print(f"\nBest model: {best_weights}")

    print(f"Final model: {OUTPUT_MODEL}")

    print(f"Training results: {run_dir}")

    print(f"Training summary: {summary_path}")

    print("\nOriginal YOLO model preserved.")
    print("Original CNN model preserved.")


if __name__ == "__main__":
    main()
