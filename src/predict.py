# Import required libraries
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf


# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define required folders
models_folder = project_folder / "models"
results_folder = project_folder / "results" / "predictions"

results_folder.mkdir(parents=True, exist_ok=True)

# Define prediction configuration
IMAGE_SIZE = (128, 128)
CONFIDENCE_THRESHOLD = 0.70
TOP_K = 3
SEED = 42


# Load the saved class mapping
mapping_path = project_folder / "data" / "class_mapping.json"

with open(mapping_path, "r") as file:
    class_to_index = json.load(file)

# Reverse the mapping to convert integers into class names
index_to_class = {
    index: name
    for name, index in class_to_index.items()
}


# Function to make class names readable
def format_class_name(class_name):

    return re.sub(r"_+", " ", class_name).strip()


# Function to extract plant and disease information
def get_plant_details(class_name):

    readable_name = format_class_name(class_name)

    if readable_name.startswith("Pepper bell"):

        plant = "Bell Pepper"
        disease = readable_name[len("Pepper bell"):].strip()

    elif readable_name.startswith("Potato"):

        plant = "Potato"
        disease = readable_name[len("Potato"):].strip()

    elif readable_name.startswith("Tomato"):

        plant = "Tomato"
        disease = readable_name[len("Tomato"):].strip()

    else:

        plant = "Unknown"
        disease = readable_name

    # Remove repeated plant name in some dataset labels
    if disease.startswith("Tomato "):
        disease = disease[len("Tomato "):]

    # Identify healthy or diseased status
    if disease.lower() == "healthy":

        status = "Healthy"
        disease = "None"

    else:

        status = "Diseased"

    return plant, disease, status


# Function to load and preprocess a single image
def load_image(image_path):

    # Read image from disk
    image = tf.io.read_file(str(image_path))

    # Decode image into RGB format
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Resize image to match the training configuration
    image = tf.image.resize(image, IMAGE_SIZE)

    # Convert image to float32
    image = tf.cast(image, tf.float32)

    # Add batch dimension
    image_batch = tf.expand_dims(image, axis=0)

    return image, image_batch


# Function to generate predictions
def predict_image(model, image_batch, model_name):

    # Generate class probabilities in inference mode
    probabilities = model(
        image_batch,
        training=False
    ).numpy()[0]

    # Verify that the model matches the class mapping
    if len(probabilities) != len(index_to_class):
        raise ValueError("Model and class mapping mismatch!")

    # Identify the predicted class
    predicted_index = int(np.argmax(probabilities))

    predicted_class = index_to_class[predicted_index]

    confidence = float(probabilities[predicted_index])

    # Extract plant and disease information
    plant, disease, status = get_plant_details(
        predicted_class
    )

    # Identify the top three predictions
    top_indices = np.argsort(probabilities)[::-1][:TOP_K]

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "class": format_class_name(
                index_to_class[int(index)]
            ),
            "confidence": float(probabilities[index])
        })

    # Store prediction results
    result = {
        "model": model_name,
        "predicted_class": predicted_class,
        "plant": plant,
        "disease": disease,
        "status": status,
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "top_predictions": top_predictions
    }

    return result


# Function to display prediction results
def display_prediction(result):

    print("\n" + "=" * 60)
    print("Model:", result["model"])
    print("=" * 60)

    print("Plant species:", result["plant"])
    print("Health status:", result["status"])
    print("Disease:", result["disease"])

    print(
        f"Prediction confidence: "
        f"{result['confidence'] * 100:.2f}%"
    )

    print("\nTop 3 Predictions:")

    for rank, prediction in enumerate(
        result["top_predictions"],
        start=1
    ):

        print(
            f"{rank}. {prediction['class']} - "
            f"{prediction['confidence'] * 100:.2f}%"
        )

    # Display warning for uncertain predictions
    if result["low_confidence"]:

        print("\nWARNING: Low-confidence prediction.")
        print("Further verification is recommended.")


# Function to visualize predictions from both models
def plot_predictions(
    image,
    cnn_result,
    mobilenet_result,
    image_path,
    true_label=None
):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    # Display original leaf image
    axes[0].imshow(
        image.numpy().astype("uint8")
    )

    original_title = "Input Leaf Image"

    if true_label is not None:

        original_title += (
            "\nTrue: " + format_class_name(true_label)
        )

    axes[0].set_title(original_title)
    axes[0].axis("off")

    # Display probability distributions
    for ax, result in zip(
        axes[1:],
        [cnn_result, mobilenet_result]
    ):

        labels = [
            item["class"]
            for item in result["top_predictions"]
        ]

        scores = [
            item["confidence"] * 100
            for item in result["top_predictions"]
        ]

        bars = ax.barh(labels, scores)

        ax.invert_yaxis()
        ax.set_xlim(0, 110)

        ax.set_xlabel("Confidence (%)")

        ax.set_title(
            result["model"] +
            "\n" +
            result["plant"] +
            " - " +
            result["disease"]
        )

        # Display confidence values on bars
        for bar, score in zip(bars, scores):

            ax.text(
                score + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{score:.2f}%",
                va="center"
            )

        # Display the low-confidence threshold
        ax.axvline(
            CONFIDENCE_THRESHOLD * 100,
            linestyle="--",
            color="gray",
            alpha=0.7
        )

    plt.suptitle(
        "Plant Disease Prediction Comparison",
        fontsize=16
    )

    plt.tight_layout()

    output_path = (
        results_folder /
        f"{image_path.stem}_prediction.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# Execute individual image prediction
if __name__ == "__main__":

    # Accept an optional image path from the terminal
    parser = argparse.ArgumentParser(
        description="AI-Based Plant Disease Detection"
    )

    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a leaf image"
    )

    args = parser.parse_args()

    true_label = None

    # Use the provided image if available
    if args.image:

        image_path = Path(args.image).expanduser()

        if not image_path.is_absolute():
            image_path = project_folder / image_path

    else:

        # Select a reproducible sample from the test dataset
        df = pd.read_csv(
            project_folder / "data" / "final_splits.csv"
        )

        test_df = df[df["split"] == "test"]

        sample = test_df.sample(
            n=1,
            random_state=SEED
        ).iloc[0]

        image_path = project_folder / sample["image_path"]

        true_label = sample["label"]

    # Verify that the input image exists
    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    print("\nIndividual Leaf Image Prediction")
    print("-" * 60)

    print("Input image:", image_path.name)

    if true_label is not None:

        print(
            "True class:",
            format_class_name(true_label)
        )

    print(
        "Available GPUs:",
        tf.config.list_physical_devices("GPU")
    )

    # Load the trained Custom CNN
    cnn_model = tf.keras.models.load_model(
        models_folder / "best_cnn.keras",
        compile=False
    )

    # Load the trained MobileNetV2
    mobilenet_model = tf.keras.models.load_model(
        models_folder / "best_mobilenet.keras",
        compile=False
    )

    # Load and preprocess the input image
    image, image_batch = load_image(image_path)

    # Generate predictions using both models
    cnn_result = predict_image(
        cnn_model,
        image_batch,
        "Custom CNN"
    )

    mobilenet_result = predict_image(
        mobilenet_model,
        image_batch,
        "MobileNetV2"
    )

    # Display individual model predictions
    display_prediction(cnn_result)
    display_prediction(mobilenet_result)

    # Compare the predictions
    print("\nPrediction Comparison")
    print("-" * 60)

    agreement = (
        cnn_result["predicted_class"] ==
        mobilenet_result["predicted_class"]
    )

    if agreement:

        print("Both models agree on the prediction.")

    else:

        print("The models disagree on the prediction.")
        print("Further verification is recommended.")

    # Verify correctness when the true label is available
    if true_label is not None:

        cnn_result["correct"] = (
            cnn_result["predicted_class"] == true_label
        )

        mobilenet_result["correct"] = (
            mobilenet_result["predicted_class"] == true_label
        )

        print(
            "Custom CNN correct:",
            cnn_result["correct"]
        )

        print(
            "MobileNetV2 correct:",
            mobilenet_result["correct"]
        )

    # Save prediction results
    summary = {
        "image": image_path.name,
        "true_class": true_label,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "models_agree": agreement,
        "custom_cnn": cnn_result,
        "mobilenetv2": mobilenet_result
    }

    summary_path = (
        results_folder /
        f"{image_path.stem}_prediction.json"
    )

    with open(summary_path, "w") as file:

        json.dump(summary, file, indent=4)

    # Generate prediction comparison visualization
    plot_path = plot_predictions(
        image,
        cnn_result,
        mobilenet_result,
        image_path,
        true_label
    )

    print("\nPrediction Results Saved")
    print("-" * 60)

    print("Summary:", summary_path)
    print("Visualization:", plot_path)

    print(
        "\nNote: Predictions are limited to the "
        "15 supported dataset classes."
    )

    print(
        "Model confidence does not guarantee "
        "prediction correctness."
    )

    print("\nImage prediction completed successfully!")