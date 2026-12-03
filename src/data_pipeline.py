
# Import required libraries
from pathlib import Path
import json
import pandas as pd
import tensorflow as tf

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define dataset configuration
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Load the final dataset split assignments
csv_path = project_folder / "data" / "final_splits.csv"
df = pd.read_csv(csv_path)

# Create a consistent mapping between class names and integers
class_names = sorted(df["label"].unique())

class_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

# Convert class labels into integer values
df["label_index"] = df["label"].map(class_to_index)

# Separate training, validation and testing data
train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()


# Function to load and resize an image
def load_image(image_path, label):

    # Read image from disk
    image = tf.io.read_file(image_path)

    # Decode JPEG and PNG images into RGB format
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    # Specify the image shape
    image.set_shape([None, None, 3])

    # Resize the image
    image = tf.image.resize(image, IMAGE_SIZE)

    # Convert image to float32
    image = tf.cast(image, tf.float32)

    return image, label


# Function to create a TensorFlow dataset
def create_dataset(dataframe, training=False):

    # Convert relative paths into absolute paths
    image_paths = [
        str(project_folder / path)
        for path in dataframe["image_path"]
    ]

    labels = dataframe["label_index"].astype("int32").tolist()

    # Create dataset from image paths and labels
    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    # Shuffle only the training dataset
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    # Load and resize images
    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Group images into batches
    dataset = dataset.batch(BATCH_SIZE)

    # Improve data loading performance
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# Create all three datasets
train_dataset = create_dataset(train_df, training=True)
val_dataset = create_dataset(val_df)
test_dataset = create_dataset(test_df)

# Save class mapping for future model predictions
mapping_path = project_folder / "data" / "class_mapping.json"

with open(mapping_path, "w") as file:
    json.dump(class_to_index, file, indent=4)


# Display verification results when executed directly
if __name__ == "__main__":

    print("\nTensorFlow Data Pipeline Summary")
    print("-" * 50)

    print("Total classes:", len(class_names))
    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Testing images:", len(test_df))

    print("\nClass Mapping:")

    for name, index in class_to_index.items():
        print(f"{index}: {name}")

    print("\nNumber of batches:")
    print("Training batches:", len(train_dataset))
    print("Validation batches:", len(val_dataset))
    print("Testing batches:", len(test_dataset))

    # Verify one training batch
    for images, labels in train_dataset.take(1):

        print("\nSample Batch Verification")
        print("-" * 50)

        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Image data type:", images.dtype)
        print("Label data type:", labels.dtype)
        print("Minimum pixel value:", tf.reduce_min(images).numpy())
        print("Maximum pixel value:", tf.reduce_max(images).numpy())

    print("\nClass mapping saved to:", mapping_path)
    print("Data pipeline sample verification completed!")
