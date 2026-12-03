
# Import required libraries
from pathlib import Path
import pandas as pd

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define input and output CSV paths
split_path = project_folder / "data" / "provisional_splits.csv"
pairs_path = project_folder / "data" / "similar_image_pairs.csv"
output_path = project_folder / "data" / "final_splits.csv"

# Load the provisional dataset splits
df = pd.read_csv(split_path)

# Load and sort the similar image pairs
# Use the same sorting method as the visualization script
pairs = pd.read_csv(pairs_path)
pairs = pairs.sort_values("hamming_distance").reset_index(drop=True)

# Assign pair numbers matching the visualization
pairs["pair_number"] = pairs.index + 1

# Pairs selected after manual visual inspection
selected_pairs = [1, 2, 4, 5, 6, 11, 13, 15, 17, 18, 20, 21]

# Verify that the expected dataset is being used
assert len(df) == 20624
assert len(pairs) == 26
assert df["image_path"].is_unique

# Save original dataset information for comparison
original_df = df.copy()
original_counts = df["split"].value_counts()

# Select only the pairs that need grouping
related_pairs = pairs[
    pairs["pair_number"].isin(selected_pairs)
].copy()

# Define split priority
split_priority = {
    "train": 0,
    "validation": 1,
    "test": 2
}

# Use image paths as the index for easier updates
df = df.set_index("image_path")

# Repeat grouping until no more changes are needed
# This also handles overlapping pairs
changed = True

while changed:

    changed = False

    for _, pair in related_pairs.iterrows():

        image_1 = pair["image_1"]
        image_2 = pair["image_2"]

        # Get current split assignments
        split_1 = df.loc[image_1, "split"]
        split_2 = df.loc[image_2, "split"]

        # Group images if they belong to different splits
        if split_1 != split_2:

            # Select the partition with higher priority
            target_split = min(
                [split_1, split_2],
                key=lambda split: split_priority[split]
            )

            # Assign both images to the same partition
            df.loc[image_1, "split"] = target_split
            df.loc[image_2, "split"] = target_split

            changed = True

# Verify that all selected pairs are grouped correctly
remaining_conflicts = 0

for _, pair in related_pairs.iterrows():

    split_1 = df.loc[pair["image_1"], "split"]
    split_2 = df.loc[pair["image_2"], "split"]

    if split_1 != split_2:
        remaining_conflicts += 1

# Restore image_path as a normal column
df = df.reset_index()

# Count the number of images whose splits changed
moved_images = (
    df["split"] != original_df["split"]
).sum()

# Verify dataset integrity
assert len(df) == len(original_df)
assert df["image_path"].is_unique
assert df["label"].equals(original_df["label"])
assert remaining_conflicts == 0

# Save the finalized dataset splits
df.to_csv(output_path, index=False)

# Calculate final split counts
final_counts = df["split"].value_counts()

# Display the final summary
print("\nFinal Dataset Split Summary")
print("-" * 55)

print("Total images:", len(df))
print("Total classes:", df["label"].nunique())
print("Candidate pairs reviewed:", len(pairs))
print("Pairs selected for grouping:", len(related_pairs))
print("Images reassigned:", moved_images)
print("Remaining selected-pair conflicts:", remaining_conflicts)

# Compare original and final split counts
comparison = pd.DataFrame({
    "Original": original_counts,
    "Final": final_counts
})

comparison["Difference"] = (
    comparison["Final"] - comparison["Original"]
)

comparison["Percentage"] = (
    comparison["Final"] / len(df) * 100
).round(2)

print("\nBefore and After Comparison:")
print(comparison)

# Display final class distribution
print("\nFinal Class Distribution:")

print(pd.crosstab(df["label"], df["split"]))

print("\nFinal dataset splits saved to:")
print(output_path)
