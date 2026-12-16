import tensorflow as tf

from model import build_model
from data_loader import create_dataset

# Reproducibility
tf.keras.utils.set_random_seed(42)

# Training configuration
EPOCHS = 15
LEARNING_RATE = 0.001

# Load datasets
train_ds = create_dataset(
    "dataset/train_small.csv",
    training=True
)

val_ds = create_dataset(
    "dataset/validation_small.csv"
)

# Build the CNN
model = build_model()

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# Training callbacks
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/smartpark_cnn.keras",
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
        "results/training_history.csv"
    )
]

# Start training
print("\n===== TRAINING STARTED =====\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\n===== TRAINING COMPLETED =====")
print("Best model saved in models/smartpark_cnn.keras")
print("Training history saved successfully!")