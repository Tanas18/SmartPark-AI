
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset"

ACPDS_DIR = DATASET_DIR / "cnn_acpds"

MODELS_DIR = ROOT / "models"

RESULTS_DIR = ROOT / "results"

ORIGINAL_MODEL = MODELS_DIR / "smartpark_cnn.keras"

OUTPUT_MODEL = MODELS_DIR / "smartpark_cnn_v3.keras"

HISTORY_PATH = RESULTS_DIR / "cnn_v3_training_history.csv"

SUMMARY_PATH = RESULTS_DIR / "cnn_v3_training_summary.json"

PLOT_PATH = RESULTS_DIR / "cnn_v3_training_curves.png"


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.0001
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# LOAD ORIGINAL PKLOT SPLITS
# ==========================================

def load_pklot(csv_name, expected_count):

    csv_path = DATASET_DIR / csv_name

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    if not {"path", "label"}.issubset(df.columns):
        raise ValueError(
            f"Invalid CSV columns: {csv_path}"
        )

    if len(df) != expected_count:
        raise ValueError(
            f"Unexpected sample count: {csv_path}"
        )

    paths = []
    labels = []

    for path_value, label in zip(
        df["path"], df["label"]
    ):

        path = Path(str(path_value))

        if not path.is_absolute():
            path = ROOT / path

        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(path)

        if label not in [0, 1]:
            raise ValueError(
                f"Invalid label: {label}"
            )

        paths.append(str(path))
        labels.append(int(label))

    return paths, labels


# ==========================================
# LOAD ACPDS SAMPLES
# ==========================================

def load_acpds(split):

    paths = []
    labels = []

    classes = {
        "available": 0,
        "occupied": 1
    }

    expected_counts = {
        "train": {
            "available": 3902,
            "occupied": 3940
        },
        "val": {
            "available": 1073,
            "occupied": 831
        }
    }

    for status, label in classes.items():

        folder = ACPDS_DIR / split / status

        if not folder.exists():
            raise FileNotFoundError(folder)

        images = sorted(folder.glob("*.png"))

        expected = expected_counts[split][status]

        if len(images) != expected:
            raise ValueError(
                f"Unexpected count in {folder}: "
                f"{len(images)} instead of {expected}"
            )

        for image_path in images:

            paths.append(
                str(image_path.resolve())
            )

            labels.append(label)

    return paths, labels


# ==========================================
# CHECK DATA LEAKAGE
# ==========================================

def verify_splits(
    train_paths,
    val_paths,
    test_paths
):

    train_set = set(train_paths)
    val_set = set(val_paths)
    test_set = set(test_paths)

    if len(train_set) != len(train_paths):
        raise ValueError(
            "Duplicate training paths detected"
        )

    if len(val_set) != len(val_paths):
        raise ValueError(
            "Duplicate validation paths detected"
        )

    if len(test_set) != len(test_paths):
        raise ValueError(
            "Duplicate testing paths detected"
        )

    if train_set.intersection(val_set):
        raise ValueError(
            "Training-validation overlap detected"
        )

    if train_set.intersection(test_set):
        raise ValueError(
            "Training-test overlap detected"
        )

    if val_set.intersection(test_set):
        raise ValueError(
            "Validation-test overlap detected"
        )

    print("\nDataset path-overlap checks passed.")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(path, label):

    image = tf.io.read_file(path)

    # Supports JPEG and PNG
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    label = tf.cast(
        label,
        tf.float32
    )

    return image, label


# ==========================================
# CREATE TENSORFLOW DATASET
# ==========================================

def create_dataset(
    paths,
    labels,
    training=False
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# PRINT DATASET STATISTICS
# ==========================================

def print_statistics(name, labels):

    labels = np.asarray(labels)

    available = int(
        np.sum(labels == 0)
    )

    occupied = int(
        np.sum(labels == 1)
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"Available: {available}")
    print(f"Occupied:  {occupied}")
    print(f"Total:     {len(labels)}")


# ==========================================
# SAVE TRAINING CURVES
# ==========================================

def save_training_curves(history):

    values = history.history

    epochs = range(
        1, len(values["loss"]) + 1
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    # Accuracy
    axes[0].plot(
        epochs,
        values["accuracy"],
        label="Training",
        color="#254B68",
        linewidth=2
    )

    axes[0].plot(
        epochs,
        values["val_accuracy"],
        label="Validation",
        color="#6598B7",
        linewidth=2
    )

    axes[0].set_title(
        "Classification Accuracy"
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Loss
    axes[1].plot(
        epochs,
        values["loss"],
        label="Training",
        color="#254B68",
        linewidth=2
    )

    axes[1].plot(
        epochs,
        values["val_loss"],
        label="Validation",
        color="#6598B7",
        linewidth=2
    )

    axes[1].set_title("Binary Cross-Entropy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(
        "SmartPark CNN V3 - Fine-Tuning Results",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("SMARTPARK-AI - CNN V3 FINE-TUNING")
    print("=" * 60)

    if not ORIGINAL_MODEL.exists():
        raise FileNotFoundError(ORIGINAL_MODEL)

    for output in [
        OUTPUT_MODEL,
        HISTORY_PATH,
        SUMMARY_PATH,
        PLOT_PATH
    ]:

        if output.exists():
            raise FileExistsError(
                f"Output already exists: {output}"
            )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ======================================
    # LOAD PKLOT
    # ======================================

    print("\nLoading original PKLot splits...")

    pklot_train_paths, pklot_train_labels = load_pklot(
        "train_small.csv",
        7000
    )

    pklot_val_paths, pklot_val_labels = load_pklot(
        "validation_small.csv",
        1500
    )

    pklot_test_paths, pklot_test_labels = load_pklot(
        "test_small.csv",
        1500
    )

    # ======================================
    # LOAD ACPDS
    # ======================================

    print("Loading ACPDS samples...")

    acpds_train_paths, acpds_train_labels = load_acpds(
        "train"
    )

    acpds_val_paths, acpds_val_labels = load_acpds(
        "val"
    )

    # ======================================
    # COMBINE DATASETS
    # ======================================

    train_paths = (
        pklot_train_paths
        + acpds_train_paths
    )

    train_labels = (
        pklot_train_labels
        + acpds_train_labels
    )

    val_paths = (
        pklot_val_paths
        + acpds_val_paths
    )

    val_labels = (
        pklot_val_labels
        + acpds_val_labels
    )

    verify_splits(
        train_paths,
        val_paths,
        pklot_test_paths
    )

    if len(train_paths) != 14842:
        raise ValueError(
            "Unexpected training count"
        )

    if len(val_paths) != 3404:
        raise ValueError(
            "Unexpected validation count"
        )

    print_statistics(
        "COMBINED TRAINING DATASET",
        train_labels
    )

    print_statistics(
        "COMBINED VALIDATION DATASET",
        val_labels
    )

    print("\nReserved test samples:")
    print("PKLot: 1500")
    print("ACPDS: 1490")

    # ======================================
    # BUILD DATA PIPELINE
    # ======================================

    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_dataset(
        val_paths,
        val_labels
    )

    print("\nTraining batches:", len(train_ds))
    print("Validation batches:", len(val_ds))

    # ======================================
    # LOAD ORIGINAL CNN
    # ======================================

    print("\nLoading original CNN model...")

    model = tf.keras.models.load_model(
        str(ORIGINAL_MODEL),
        compile=False
    )

    # Fine-tune all layers
    model.trainable = True

    for layer in model.layers:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            )
        ]
    )

    model.summary()

    # ======================================
    # TRAINING CALLBACKS
    # ======================================

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ModelCheckpoint(
            str(OUTPUT_MODEL),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(HISTORY_PATH)
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]

    # ======================================
    # START FINE-TUNING
    # ======================================

    print("\n" + "=" * 60)
    print("CNN V3 TRAINING STARTED")
    print("=" * 60)

    start_time = time.perf_counter()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    # ======================================
    # IDENTIFY BEST EPOCH
    # ======================================

    val_losses = np.asarray(
        history.history["val_loss"]
    )

    if not np.isfinite(val_losses).all():
        raise ValueError(
            "Non-finite validation loss detected"
        )

    best_index = int(
        np.argmin(val_losses)
    )

    best_epoch = best_index + 1

    best_accuracy = float(
        history.history["val_accuracy"][best_index]
    )

    best_loss = float(
        val_losses[best_index]
    )

    if not OUTPUT_MODEL.exists():
        raise FileNotFoundError(OUTPUT_MODEL)

    # ======================================
    # SAVE TRAINING SUMMARY
    # ======================================

    summary = {
        "model": "SmartPark Custom CNN V3",
        "starting_model": str(ORIGINAL_MODEL),
        "training_dataset": "PKLot + ACPDS",
        "image_size": [64, 64, 3],
        "training_samples": len(train_paths),
        "validation_samples": len(val_paths),
        "reserved_test_samples": 2990,
        "batch_size": BATCH_SIZE,
        "initial_learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "binary_crossentropy",
        "maximum_epochs": EPOCHS,
        "completed_epochs": len(
            history.history["loss"]
        ),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss,
        "parameters": model.count_params(),
        "training_time_seconds": round(
            elapsed_time, 2
        ),
        "training_time_minutes": round(
            elapsed_time / 60, 2
        ),
        "output_model": str(OUTPUT_MODEL)
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    save_training_curves(history)

    # ======================================
    # FINAL RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("CNN V3 FINE-TUNING COMPLETED")
    print("=" * 60)

    print(
        f"Completed epochs: "
        f"{summary['completed_epochs']}"
    )

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        f"Best validation loss: "
        f"{best_loss:.6f}"
    )

    print(
        f"Training duration: "
        f"{elapsed_time / 60:.2f} minutes"
    )

    print(f"\nNew CNN model: {OUTPUT_MODEL}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Training summary: {SUMMARY_PATH}")
    print(f"Training curves: {PLOT_PATH}")

    print("\nOriginal CNN model preserved.")
    print("YOLO V3 model preserved.")


if __name__ == "__main__":
    main()
