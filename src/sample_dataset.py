import pandas as pd

# Load the original datasets
train_df = pd.read_csv("dataset/train.csv")
val_df = pd.read_csv("dataset/validation.csv")
test_df = pd.read_csv("dataset/test.csv")


# Function to balance a dataset
def balance_dataset(df, samples_per_class):

    empty = df[df["label"] == 0]
    occupied = df[df["label"] == 1]

    # Check that enough images are available
    if min(len(empty), len(occupied)) < samples_per_class:
        raise ValueError("Not enough images in one class")

    # Randomly select images
    empty_sample = empty.sample(
        n=samples_per_class,
        random_state=42
    )

    occupied_sample = occupied.sample(
        n=samples_per_class,
        random_state=42
    )

    # Combine both classes
    balanced_df = pd.concat([
        empty_sample,
        occupied_sample
    ])

    # Shuffle the dataset
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return balanced_df


# Create smaller balanced datasets
train_small = balance_dataset(train_df, 3500)
val_small = balance_dataset(val_df, 750)
test_small = balance_dataset(test_df, 750)

# Save the new datasets
train_small.to_csv(
    "dataset/train_small.csv", index=False
)

val_small.to_csv(
    "dataset/validation_small.csv", index=False
)

test_small.to_csv(
    "dataset/test_small.csv", index=False
)

# Display results
print("===== BALANCED DATASET =====")

for name, df in [
    ("Training", train_small),
    ("Validation", val_small),
    ("Testing", test_small)
]:
    print(f"\n{name}:")
    print("Empty:", (df["label"] == 0).sum())
    print("Occupied:", (df["label"] == 1).sum())
    print("Total:", len(df))

print("\nDataset sampling completed!")