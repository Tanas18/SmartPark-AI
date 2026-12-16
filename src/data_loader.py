import tensorflow as tf
import pandas as pd

# Configuration
IMG_SIZE = 64
BATCH_SIZE = 32


# Function to preprocess an image
def preprocess_image(path, label):

    # Read the image file
    image = tf.io.read_file(path)

    # Decode JPEG into an RGB tensor
    image = tf.image.decode_jpeg(
        image, channels=3
    )

    # Resize the image
    image = tf.image.resize(
        image, [IMG_SIZE, IMG_SIZE]
    )

    # Normalize pixel values
    image = tf.cast(image, tf.float32) / 255.0

    # Convert label to float
    label = tf.cast(label, tf.float32)

    return image, label


# Function to create a TensorFlow dataset
def create_dataset(csv_path, training=False):

    # Read CSV file
    df = pd.read_csv(csv_path)

    paths = df["path"].tolist()
    labels = df["label"].tolist()

    # Create TensorFlow dataset
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    # Shuffle training data only
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=42
        )

    # Apply preprocessing
    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Create batches
    dataset = dataset.batch(BATCH_SIZE)

    # Optimize data loading
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# Test our data pipeline
if __name__ == "__main__":

    train_ds = create_dataset(
        "dataset/train_small.csv",
        training=True
    )

    val_ds = create_dataset(
        "dataset/validation_small.csv"
    )

    test_ds = create_dataset(
        "dataset/test_small.csv"
    )

    print("===== SMARTPARK-AI DATA PIPELINE =====")

    print("Training batches:", len(train_ds))
    print("Validation batches:", len(val_ds))
    print("Testing batches:", len(test_ds))

    # Inspect one training batch
    for images, labels in train_ds.take(1):

        print("\nImage batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Image data type:", images.dtype)
        print("Minimum pixel:", tf.reduce_min(images).numpy())
        print("Maximum pixel:", tf.reduce_max(images).numpy())

    print("\nData pipeline created successfully!")