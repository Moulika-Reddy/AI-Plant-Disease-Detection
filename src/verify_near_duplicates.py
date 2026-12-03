
# Import required libraries
from pathlib import Path
import pandas as pd

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define input CSV file paths
hash_path = project_folder / "data" / "image_hashes.csv"
final_path = project_folder / "data" / "final_splits.csv"
original_pairs_path = project_folder / "data" / "similar_image_pairs.csv"

# Load previously calculated perceptual hashes
hash_df = pd.read_csv(hash_path, dtype={"phash": str})

# Load finalized dataset split assignments
final_df = pd.read_csv(final_path)

# Verify that both files contain unique image paths
assert hash_df["image_path"].is_unique
assert final_df["image_path"].is_unique

# Verify that both files contain the same images
assert set(hash_df["image_path"]) == set(final_df["image_path"])

# Retain only image paths and perceptual hashes
# This discards the old provisional split assignments
hash_df = hash_df[["image_path", "phash"]]

# Merge existing hashes with finalized split assignments
df = final_df.merge(
    hash_df,
    on="image_path",
    how="left",
    validate="one_to_one"
)

# Verify that no images or hashes are missing
assert len(df) == 20624
assert df["phash"].notna().all()

print("Final split assignments loaded successfully!")

# Display updated split distribution
print("\nFinal split distribution:")
print(df["split"].value_counts())

# Maximum Hamming distance for similarity screening
threshold = 5

# Convert hexadecimal hashes into integers
hash_values = [int(value, 16) for value in df["phash"]]

# Store image paths, labels and final split information
image_paths = df["image_path"].tolist()
labels = df["label"].tolist()
splits = df["split"].tolist()

# Store potentially similar image pairs
similar_pairs = []

total_images = len(df)

print("\nStarting final near-duplicate screening...")
print("Total images:", total_images)

# Compare each image with the remaining images
for i in range(total_images):

    for j in range(i + 1, total_images):

        # Only compare images from different final splits
        if splits[i] == splits[j]:
            continue

        # Calculate Hamming distance using XOR
        distance = (
            hash_values[i] ^ hash_values[j]
        ).bit_count()

        # Record potentially similar images
        if distance <= threshold:

            similar_pairs.append({
                "image_1": image_paths[i],
                "label_1": labels[i],
                "split_1": splits[i],
                "image_2": image_paths[j],
                "label_2": labels[j],
                "split_2": splits[j],
                "hamming_distance": distance
            })

    # Display progress every 1000 images
    if (i + 1) % 1000 == 0:
        print(f"Processed {i + 1}/{total_images} images")

# Convert the results into a DataFrame
columns = [
    "image_1", "label_1", "split_1",
    "image_2", "label_2", "split_2",
    "hamming_distance"
]

results_df = pd.DataFrame(similar_pairs, columns=columns)

# Sort by similarity
results_df = results_df.sort_values("hamming_distance")

# Save the final screening results
output_path = (
    project_folder / "data" / "final_similar_image_pairs.csv"
)

results_df.to_csv(output_path, index=False)

# Load previously identified candidate pairs
original_pairs = pd.read_csv(original_pairs_path)

# Create order-independent identifiers for image pairs
# This treats (image A, image B) and (image B, image A)
# as the same pair
original_pair_keys = {
    tuple(sorted([row["image_1"], row["image_2"]]))
    for _, row in original_pairs.iterrows()
}

final_pair_keys = {
    tuple(sorted([row["image_1"], row["image_2"]]))
    for _, row in results_df.iterrows()
}

# Identify newly introduced cross-split candidate pairs
new_pair_keys = final_pair_keys - original_pair_keys

# Identify previously detected pairs no longer across splits
resolved_pair_keys = original_pair_keys - final_pair_keys

# Extract newly introduced candidate pairs
new_pairs_df = results_df[
    [
        tuple(sorted([row["image_1"], row["image_2"]]))
        in new_pair_keys
        for _, row in results_df.iterrows()
    ]
].copy() if not results_df.empty else results_df.copy()

# Save newly introduced pairs separately for manual review
new_pairs_path = (
    project_folder / "data" / "new_similar_image_pairs.csv"
)

new_pairs_df.to_csv(new_pairs_path, index=False)

# Display the final screening summary
print("\nFinal Near-Duplicate Screening Summary")
print("-" * 55)

print("Total images:", total_images)
print("Hamming distance threshold:", threshold)
print("Original candidate pairs:", len(original_pair_keys))
print("Final candidate pairs:", len(final_pair_keys))
print("Resolved candidate pairs:", len(resolved_pair_keys))
print("Newly introduced candidate pairs:", len(new_pair_keys))

# Display the number of pairs at each distance
if not results_df.empty:
    print("\nHamming distance distribution:")
    print(
        results_df["hamming_distance"]
        .value_counts()
        .sort_index()
    )

# Display verification status
if len(new_pair_keys) == 0:
    print("\nNo newly introduced candidate pairs detected.")
else:
    print("\nNew candidate pairs require manual inspection.")

print("\nFinal results saved to:", output_path)
print("New candidate pairs saved to:", new_pairs_path)
