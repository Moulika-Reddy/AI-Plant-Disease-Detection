
# Import required libraries
from pathlib import Path
import pandas as pd

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Load previously calculated perceptual hashes
csv_path = project_folder / "data" / "image_hashes.csv"

df = pd.read_csv(csv_path, dtype={"phash": str})

# Maximum Hamming distance for similarity screening
threshold = 5

# Convert hexadecimal hashes into integers
hash_values = [int(value, 16) for value in df["phash"]]

# Store image paths, labels and split information
image_paths = df["image_path"].tolist()
labels = df["label"].tolist()
splits = df["split"].tolist()

# Store potentially similar image pairs
similar_pairs = []

total_images = len(df)

print("Starting near-duplicate screening...")
print("Total images:", total_images)

# Compare each image with the remaining images
for i in range(total_images):

    for j in range(i + 1, total_images):

        # Only compare images from different splits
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

# Save the results
output_path = project_folder / "data" / "similar_image_pairs.csv"

results_df.to_csv(output_path, index=False)

# Display the summary
print("\nNear-Duplicate Screening Summary")
print("-" * 45)
print("Hamming distance threshold:", threshold)
print("Potentially similar pairs:", len(results_df))

# Display the number of pairs at each distance
if not results_df.empty:
    print("\nHamming distance distribution:")
    print(
        results_df["hamming_distance"]
        .value_counts()
        .sort_index()
    )

print("\nResults saved to:", output_path)
