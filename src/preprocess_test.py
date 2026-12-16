from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Dataset location
dataset_path = Path("dataset/PKLot/PKLotSegmented")

# Select one image
image_path = next(dataset_path.rglob("*.jpg"))

# Load the original image
image = Image.open(image_path).convert("RGB")

# Display original dimensions
print("Original size:", image.size)

# Resize the image
resized_image = image.resize((64, 64))

# Convert image into a numerical array
image_array = np.array(resized_image)

# Normalize pixel values
normalized_image = image_array.astype("float32") / 255.0

# Display information
print("Resized shape:", image_array.shape)
print("Data type:", normalized_image.dtype)
print("Minimum pixel value:", normalized_image.min())
print("Maximum pixel value:", normalized_image.max())

# Compare both images
fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(image)
axes[0].set_title("Original image")
axes[0].axis("off")

axes[1].imshow(normalized_image)
axes[1].set_title("Preprocessed image")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("results/preprocessing_test.png")
plt.show()