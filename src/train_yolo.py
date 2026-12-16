from ultralytics import YOLO
from pathlib import Path
import torch
import shutil


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset/yolo/data.yaml"

MODELS_PATH = ROOT / "models"

RESULTS_PATH = ROOT / "results/yolo"

EPOCHS = 20
IMG_SIZE = 640
BATCH_SIZE = 4


# ==========================================
# TRAIN YOLO MODEL
# ==========================================

def train_yolo():

    print("\n===== SMARTPARK-AI 2.0 =====")

    # Select training device
    device = 0 if torch.cuda.is_available() else "cpu"

    print("Training device:", device)
    print("Epochs:", EPOCHS)
    print("Image size:", IMG_SIZE)
    print("Batch size:", BATCH_SIZE)

    # Verify dataset configuration
    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_PATH}"
        )

    # Load pretrained YOLO model
    model = YOLO("yolo11n-obb.pt")

    print("\nYOLO model loaded successfully!")

    # Train on parking spaces
    results = model.train(

        data=str(DATA_PATH),

        epochs=EPOCHS,

        imgsz=IMG_SIZE,

        batch=BATCH_SIZE,

        device=device,

        workers=0,

        patience=5,

        optimizer="AdamW",

        lr0=0.001,

        pretrained=True,

        seed=42,

        cache=False,

        amp=False,

        mosaic=0.0,

        degrees=15.0,

        fliplr=0.5,

        flipud=0.0,

        project=str(RESULTS_PATH),

        name="parking_space_detector",

        plots=True,

        save=True,

        verbose=True
    )

    # Locate best trained weights
    best_model = (
        Path(model.trainer.save_dir)
        / "weights"
        / "best.pt"
    )

    # Save trained model
    MODELS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = (
        MODELS_PATH / "smartpark_yolo.pt"
    )

    if best_model.exists():

        shutil.copy2(
            best_model,
            destination
        )

        print("\n===== TRAINING COMPLETED =====")
        print("Best model saved to:", destination)

    else:

        print("Best model file not found.")

    print(
        "Training results:",
        model.trainer.save_dir
    )

    return results


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_yolo()