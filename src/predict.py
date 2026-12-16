import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from data_loader import preprocess_image

# Load trained CNN
model = tf.keras.models.load_model(
    "models/smartpark_cnn.keras"
)


# Predict a single parking space
def predict_space(image_path):

    # Apply the same preprocessing used in training
    image, _ = preprocess_image(
        str(image_path), 0
    )

    # Add batch dimension
    image = tf.expand_dims(image, axis=0)

    # Generate prediction
    probability = float(
        model.predict(image, verbose=0)[0][0]
    )

    # Determine parking status
    if probability >= 0.5:
        status = "Occupied"
        confidence = probability

    else:
        status = "Empty"
        confidence = 1 - probability

    return status, confidence


if __name__ == "__main__":

    # Load test image paths
    df = pd.read_csv("dataset/test_small.csv")

    # Select a random test image
    sample = df.sample(1).iloc[0]

    image_path = Path(sample["path"])

    actual = (
        "Occupied" if sample["label"] == 1
        else "Empty"
    )

    # Predict parking status
    status, confidence = predict_space(image_path)

    print("===== SMARTPARK-AI PREDICTION =====")
    print("Actual status:", actual)
    print("Predicted status:", status)
    print(f"Confidence score: {confidence * 100:.2f}%")

    # Display the image
    plt.imshow(Image.open(image_path))

    color = "green" if status == "Empty" else "red"

    plt.title(
        f"{status} - {confidence * 100:.2f}%",
        color=color
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()