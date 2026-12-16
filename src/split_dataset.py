from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Dataset location
dataset_path = Path("dataset/PKLot/PKLotSegmented")

# Store image information
data = []

# Explore the dataset
for image_path in dataset_path.rglob("*.jpg"):

    parts = image_path.relative_to(dataset_path).parts

    if len(parts) != 5:
        continue

    location = parts[0]
    weather = parts[1]
    date = parts[2]
    category = parts[3].lower()

    if category not in ["empty", "occupied"]:
        continue

    # Convert category into numerical label
    label = 0 if category == "empty" else 1

    # Group related images
    group = location + "_" + date

    data.append({
        "path": image_path.as_posix(),
        "label": label,
        "location": location,
        "weather": weather,
        "date": date,
        "group": group
    })

# Create a DataFrame
df = pd.DataFrame(data)

print("Total images:", len(df))
print("Total groups:", df["group"].nunique())

# Split into training and temporary datasets
splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.70,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(df, groups=df["group"])
)

train_df = df.iloc[train_idx]
temp_df = df.iloc[temp_idx]

# Split temporary data into validation and testing
splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    splitter.split(
        temp_df,
        groups=temp_df["group"]
    )
)

val_df = temp_df.iloc[val_idx]
test_df = temp_df.iloc[test_idx]

# Verify that groups do not overlap
assert set(train_df["group"]).isdisjoint(val_df["group"])
assert set(train_df["group"]).isdisjoint(test_df["group"])
assert set(val_df["group"]).isdisjoint(test_df["group"])

# Display results
print("\n===== DATASET SPLIT =====")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nNo overlapping groups detected.")

# Save dataset information
train_df.to_csv("dataset/train.csv", index=False)
val_df.to_csv("dataset/validation.csv", index=False)
test_df.to_csv("dataset/test.csv", index=False)

print("CSV files saved successfully!")