import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader import create_dataset

# Load the best trained model
model = tf.keras.models.load_model(
    "models/smartpark_cnn.keras"
)

# Load test dataset
test_ds = create_dataset(
    "dataset/test_small.csv"
)

# Load actual labels
test_df = pd.read_csv(
    "dataset/test_small.csv"
)

y_true = test_df["label"].to_numpy()

# Generate predictions
probabilities = model.predict(test_ds)

# Convert probabilities into classes
y_pred = (
    probabilities.ravel() >= 0.5
).astype(int)

# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n===== SMARTPARK-AI EVALUATION =====")

print(f"Test accuracy: {accuracy * 100:.2f}%")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=["Empty", "Occupied"],
    digits=4
)

print("\nClassification Report:")
print(report)

# Save classification report
with open(
    "results/classification_report.txt", "w"
) as file:
    file.write(
        f"Test accuracy: {accuracy * 100:.2f}%\n\n"
    )
    file.write(report)

# Calculate confusion matrix
cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Empty", "Occupied"]
)

display.plot(cmap="Blues")

plt.title("SmartPark-AI - Confusion Matrix")
plt.tight_layout()

# Save figure
plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.show()