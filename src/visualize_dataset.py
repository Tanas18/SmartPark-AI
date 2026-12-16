
from pathlib import Path
import matplotlib.pyplot as plt
import random
from PIL import Image

# Dataset location
dataset_path = Path("dataset/PKLot/PKLotSegmented")

# Store image paths
empty_images = []
occupied_images = []

# Collect images
for image_path in dataset_path.rglob("*.jpg"):

    if image_path.parent.name.lower() == "empty":
        empty_images.append(image_path)

    elif image_path.parent.name.lower() == "occupied":
        occupied_images.append(image_path)

# Select 5 random images from each class
samples_empty = random.sample(empty_images, 5)
samples_occupied = random.sample(occupied_images, 5)

# Create a figure with 2 rows and 5 columns
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

# Display empty parking spaces
for i, path in enumerate(samples_empty):
    axes[0, i].imshow(Image.open(path))
    axes[0, i].set_title("Empty", color="green")
    axes[0, i].axis("off")

# Display occupied parking spaces
for i, path in enumerate(samples_occupied):
    axes[1, i].imshow(Image.open(path))
    axes[1, i].set_title("Occupied", color="red")
    axes[1, i].axis("off")

plt.suptitle("SmartPark-AI - Dataset Samples")
plt.tight_layout()

# Save the figure
plt.savefig("results/dataset_samples.png")

# Display the figure
plt.show()