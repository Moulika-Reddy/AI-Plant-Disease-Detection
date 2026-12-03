
# Import required libraries
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

# Import the existing data pipeline
from data_pipeline import (
    train_dataset,
    train_df,
    class_names,
    class_to_index,
    SEED
)

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Create the results folder if it does not exist
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(SEED)

# Define data augmentation layers
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip(
        "horizontal_and_vertical",
        seed=SEED
    ),
    tf.keras.layers.RandomRotation(
        0.05,
        seed=SEED
    ),
    tf.keras.layers.RandomZoom(
        0.1,
        seed=SEED
    ),
    tf.keras.layers.RandomContrast(
        0.1,
        seed=SEED
    )
], name="data_augmentation")

# Calculate balanced class weights
# Use only the training dataset
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_df["label_index"].to_numpy()
)

# Convert weights into a dictionary
class_weights = {
    index: float(weight)
    for index, weight in enumerate(weights)
}

# Save class weights for future model training
weights_path = project_folder / "data" / "class_weights.json"

with open(weights_path, "w") as file:
    json.dump(class_weights, file, indent=4)


# Function to visualize augmented images
def visualize_augmentation():

    # Retrieve one batch of training images
    images, labels = next(iter(train_dataset))

    # Select the first image
    original_image = images[0]
    label_index = int(labels[0].numpy())

    # Create a figure with six images
    plt.figure(figsize=(12, 8))

    # Display the original image
    plt.subplot(2, 3, 1)

    plt.imshow(
        tf.cast(
            tf.clip_by_value(original_image, 0, 255),
            tf.uint8
        ).numpy()
    )

    plt.title("Original Image")
    plt.axis("off")

    # Generate five augmented versions
    for i in range(5):

        augmented_image = data_augmentation(
            tf.expand_dims(original_image, 0),
            training=True
        )[0]

        augmented_image = tf.clip_by_value(
            augmented_image, 0, 255
        )

        plt.subplot(2, 3, i + 2)

        plt.imshow(
            tf.cast(augmented_image, tf.uint8).numpy()
        )

        plt.title(f"Augmented Image {i + 1}")
        plt.axis("off")

    # Display the class name
    plt.suptitle(
        "Data Augmentation: " + class_names[label_index]
    )

    plt.tight_layout()

    # Save the visualization
    output_path = results_folder / "data_augmentation.png"

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("\nAugmentation visualization saved to:")
    print(output_path)


# Function to visualize class weights
def visualize_class_weights():

    plt.figure(figsize=(12, 8))

    plt.barh(
        class_names,
        [class_weights[i] for i in range(len(class_names))],
        color="steelblue"
    )

    plt.xlabel("Class Weight")
    plt.ylabel("Plant Disease Category")
    plt.title("Balanced Class Weights for Training Dataset")

    plt.tight_layout()

    output_path = results_folder / "class_weights.png"

    plt.savefig(output_path, dpi=200)
    plt.close()

    print("\nClass weight visualization saved to:")
    print(output_path)


# Execute verification when running this file directly
if __name__ == "__main__":

    print("\nPreprocessing Summary")
    print("-" * 65)

    print("Training images:", len(train_df))
    print("Total classes:", len(class_names))

    print("\nClass Weights:")
    print("-" * 65)

    for name in class_names:

        index = class_to_index[name]

        count = len(
            train_df[train_df["label_index"] == index]
        )

        print(
            f"{name}: "
            f"Images = {count}, "
            f"Weight = {class_weights[index]:.4f}"
        )

    print("\nClass weights saved to:")
    print(weights_path)

    # Generate visualizations
    visualize_augmentation()
    visualize_class_weights()

    print("\nPreprocessing completed successfully!")
