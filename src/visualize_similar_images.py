
# Import required libraries
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Load the potentially similar image pairs
csv_path = project_folder / "data" / "similar_image_pairs.csv"
df = pd.read_csv(csv_path)

# Sort pairs by Hamming distance
df = df.sort_values("hamming_distance").reset_index(drop=True)

# Create a folder to save comparison images
results_path = project_folder / "results" / "similar_images"
results_path.mkdir(parents=True, exist_ok=True)

# Display 5 pairs in each figure
pairs_per_figure = 5

# Process the image pairs in batches
for start in range(0, len(df), pairs_per_figure):

    batch = df.iloc[start:start + pairs_per_figure]

    # Create two columns for side-by-side comparison
    fig, axes = plt.subplots(
        len(batch), 2,
        figsize=(12, 3.5 * len(batch)),
        squeeze=False
    )

    for row, (index, pair) in enumerate(batch.iterrows()):

        # Load the first image
        with Image.open(project_folder / pair["image_1"]) as img:
            image_1 = img.convert("RGB")

        # Load the second image
        with Image.open(project_folder / pair["image_2"]) as img:
            image_2 = img.convert("RGB")

        # Display the first image
        axes[row, 0].imshow(image_1)
        axes[row, 0].set_title(
            f"Pair {index + 1} | Distance: "
            f"{pair['hamming_distance']}\n"
            f"{pair['label_1']}\n"
            f"Split: {pair['split_1']}",
            fontsize=9
        )
        axes[row, 0].axis("off")

        # Display the second image
        axes[row, 1].imshow(image_2)
        axes[row, 1].set_title(
            f"Pair {index + 1} | Distance: "
            f"{pair['hamming_distance']}\n"
            f"{pair['label_2']}\n"
            f"Split: {pair['split_2']}",
            fontsize=9
        )
        axes[row, 1].axis("off")

    # Adjust spacing
    plt.tight_layout()

    # Save the comparison figure
    figure_number = start // pairs_per_figure + 1

    output_file = (
        results_path / f"similar_pairs_{figure_number}.png"
    )

    plt.savefig(output_file, dpi=200)
    plt.close(fig)

    print("Saved:", output_file.name)

print("\nTotal image pairs visualized:", len(df))
print("Comparison images saved successfully!")
