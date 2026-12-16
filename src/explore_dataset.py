from pathlib import Path

# Dataset location
dataset_path = Path("dataset/PKLot/PKLotSegmented")

# Initialize counters
empty_count = 0
occupied_count = 0

# Explore all JPG images
for image_path in dataset_path.rglob("*.jpg"):

    if image_path.parent.name.lower() == "empty":
        empty_count += 1

    elif image_path.parent.name.lower() == "occupied":
        occupied_count += 1

# Display results
print("===== SmartPark-AI Dataset =====")
print("Empty spaces:", empty_count)
print("Occupied spaces:", occupied_count)
print("Total images:", empty_count + occupied_count)