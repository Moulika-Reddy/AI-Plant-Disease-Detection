
# Import required libraries
from pathlib import Path
import hashlib
import pandas as pd
import matplotlib.pyplot as plt

# Locate the project directory
project_folder = Path(__file__).resolve().parent.parent

# Define CSV file paths
final_path = project_folder / "data" / "final_splits.csv"
provisional_path = project_folder / "data" / "provisional_splits.csv"
pairs_path = project_folder / "data" / "similar_image_pairs.csv"

# Load the datasets
df = pd.read_csv(final_path)
original_df = pd.read_csv(provisional_path)
pairs = pd.read_csv(pairs_path)

# Use the same ordering as finalize_splits.py
pairs = pairs.sort_values(
    "hamming_distance"
).reset_index(drop=True)

pairs["pair_number"] = pairs.index + 1

# Pairs selected during manual visual inspection
selected_pairs = [
    1, 2, 4, 5, 6, 11,
    13, 15, 17, 18, 20, 21
]

# Check dataset integrity
assert len(df) == 20624
assert df["label"].nunique() == 15
assert df["image_path"].is_unique

assert set(df["split"]) == {
    "train", "validation", "test"
}

# Verify that image paths and labels are unchanged
pd.testing.assert_series_equal(
    df.set_index("image_path")["label"].sort_index(),
    original_df.set_index("image_path")["label"].sort_index()
)

# Check that all image files exist
missing_images = []

# Store exact image hashes
hash_records = []

print("Verifying image files and exact duplicates...")

for index, row in df.iterrows():

    image_path = project_folder / row["image_path"]

    if not image_path.is_file():
        missing_images.append(row["image_path"])
        continue

    # Generate a SHA-256 hash for the image
    image_hash = hashlib.sha256(
        image_path.read_bytes()
    ).hexdigest()

    hash_records.append({
        "image_path": row["image_path"],
        "split": row["split"],
        "hash": image_hash
    })

    # Display progress
    if (index + 1) % 5000 == 0:
        print(f"Verified {index + 1}/{len(df)} images")

# Check for exact duplicates across partitions
hash_df = pd.DataFrame(hash_records)

hash_groups = hash_df.groupby("hash")["split"].nunique()

cross_split_duplicates = (hash_groups > 1).sum()

# Create a lookup for final split assignments
split_lookup = df.set_index("image_path")["split"]

# Verify the manually selected pairs
remaining_conflicts = 0

for _, pair in pairs.iterrows():

    if pair["pair_number"] in selected_pairs:

        split_1 = split_lookup.loc[pair["image_1"]]
        split_2 = split_lookup.loc[pair["image_2"]]

        if split_1 != split_2:
            remaining_conflicts += 1

# Calculate class distribution
class_distribution = pd.crosstab(
    df["label"], df["split"]
)

class_distribution = class_distribution[
    ["train", "validation", "test"]
]

# Check for missing classes in each partition
missing_classes = (class_distribution == 0).sum().sum()

# Display verification results
print("\nFinal Dataset Verification Summary")
print("-" * 55)

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())
print("Missing image files:", len(missing_images))
print("Repeated image paths:", df["image_path"].duplicated().sum())
print("Cross-split exact duplicate groups:", cross_split_duplicates)
print("Remaining selected-pair conflicts:", remaining_conflicts)
print("Missing class assignments:", missing_classes)

# Verify all conditions
assert len(missing_images) == 0
assert cross_split_duplicates == 0
assert remaining_conflicts == 0
assert missing_classes == 0

print("\nDataset integrity verification passed!")

# Create the results directory if necessary
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

# Plot the final class distribution
class_distribution.plot(
    kind="barh",
    stacked=True,
    figsize=(13, 9),
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Final Dataset Distribution Across Splits")
plt.xlabel("Number of Images")
plt.ylabel("Plant Disease Category")
plt.legend(title="Dataset Split")
plt.tight_layout()

# Save the visualization
graph_path = results_folder / "final_split_distribution.png"

plt.savefig(graph_path, dpi=300)
plt.close()

print("\nFinal distribution graph saved to:")
print(graph_path)
