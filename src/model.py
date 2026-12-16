import tensorflow as tf
from tensorflow.keras import layers, models


def build_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(64, 64, 3)),

        # First convolution block
        layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Third convolution block
        layers.Conv2D(
            128, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Classification layers
        layers.Flatten(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.5),

        # Output layer
        layers.Dense(1, activation="sigmoid")

    ])

    return model


# Test the architecture
if __name__ == "__main__":

    model = build_model()

    model.summary()