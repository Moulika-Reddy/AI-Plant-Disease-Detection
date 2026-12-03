# Import required libraries
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# Use CPU for reliable Grad-CAM gradient computation
tf.config.set_visible_devices([], "GPU")

# Import existing dataset configuration
from data_pipeline import (
    test_dataset,
    class_names,
    IMAGE_SIZE,
    SEED
)

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Create output folder
gradcam_folder = project_folder / "results" / "gradcam"
gradcam_folder.mkdir(parents=True, exist_ok=True)

# Set random seed
tf.keras.utils.set_random_seed(SEED)

# Define model paths
cnn_path = project_folder / "models" / "best_cnn.keras"

mobilenet_path = (
    project_folder / "models" / "best_mobilenet.keras"
)

# Load trained models
cnn_model = tf.keras.models.load_model(
    cnn_path,
    compile=False
)

mobilenet_model = tf.keras.models.load_model(
    mobilenet_path,
    compile=False
)

# Define target layers for Grad-CAM
CNN_TARGET_LAYER = "conv2d_2"

MOBILENET_TARGET_LAYER = "mobilenetv2_1.00_128"


# Function to make class names easier to read
def format_label(label):

    return " ".join(
        label.replace("_", " ").split()
    )


# Function to generate a Grad-CAM heatmap
def generate_gradcam(model, image, target_layer):

    # Add batch dimension
    image_batch = tf.expand_dims(image, axis=0)

    # Convert image to float32
    image_batch = tf.cast(image_batch, tf.float32)

    feature_maps = None

    # Record operations for gradient calculation
    with tf.GradientTape() as tape:

        tape.watch(image_batch)

        x = image_batch

        # Pass the image through each model layer
        for layer in model.layers:

            # Skip the input layer
            if isinstance(
                layer,
                tf.keras.layers.InputLayer
            ):
                continue

            # Disable augmentation and dropout
            x = layer(x, training=False)

            # Capture target spatial feature maps
            if layer.name == target_layer:

                feature_maps = x
                tape.watch(feature_maps)

        # Obtain final model predictions
        predictions = x

        # Identify predicted class
        predicted_index = tf.argmax(
            predictions[0]
        )

        # Obtain score for predicted class
        class_score = predictions[
            0, predicted_index
        ]

    # Verify target layer was found
    if feature_maps is None:

        raise ValueError(
            f"Target layer not found: {target_layer}"
        )

    # Calculate gradients of the predicted class
    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    # Verify gradients are available
    if gradients is None:

        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    # Verify spatial feature maps
    if len(feature_maps.shape) != 4:

        raise ValueError(
            "Grad-CAM requires spatial feature maps."
        )

    # Calculate average gradient for each channel
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    # Remove batch dimension
    feature_maps = feature_maps[0]

    # Combine feature maps using gradient weights
    heatmap = tf.reduce_sum(
        feature_maps * pooled_gradients,
        axis=-1
    )

    # Retain positive contributions
    heatmap = tf.nn.relu(heatmap)

    # Normalize heatmap to range 0-1
    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    # Resize heatmap to original input dimensions
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        IMAGE_SIZE
    )

    heatmap = tf.squeeze(heatmap).numpy()

    # Convert prediction results
    predicted_index = int(predicted_index.numpy())

    confidence = float(
        predictions[0, predicted_index].numpy()
    )

    # Verify predictions against original model
    reference_predictions = model(
        image_batch,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        predictions.numpy(),
        reference_predictions,
        rtol=1e-4,
        atol=1e-5,
        err_msg="Grad-CAM prediction mismatch!"
    )

    # Verify heatmap contains valid values
    if not np.all(np.isfinite(heatmap)):

        raise ValueError(
            "Invalid values detected in Grad-CAM heatmap."
        )

    return heatmap, predicted_index, confidence


# Function to select representative test images
def select_test_images():

    # Define classes for visualization
    target_classes = {
        "pepper_bacterial_spot":
            "Pepper__bell___Bacterial_spot",

        "healthy_potato":
            "Potato___healthy",

        "healthy_tomato":
            "Tomato_healthy",

        "tomato_early_blight":
            "Tomato_Early_blight",

        "tomato_late_blight":
            "Tomato_Late_blight",

        "tomato_spider_mites":
            "Tomato_Spider_mites_Two_spotted_spider_mite"
    }

    # Convert class names to integer labels
    target_indices = {
        class_names.index(label): case
        for case, label in target_classes.items()
    }

    selected_images = {}

    print("\nSelecting representative test images...")

    # Search through the independent test dataset
    for images, labels in test_dataset:

        # Predict using the MobileNetV2 model
        predictions = mobilenet_model(
            images,
            training=False
        )

        predicted_labels = tf.argmax(
            predictions,
            axis=1
        ).numpy()

        labels = labels.numpy()

        for index, true_label in enumerate(labels):

            true_label = int(true_label)

            predicted_label = int(
                predicted_labels[index]
            )

            # Select one correctly classified image
            # for each requested class
            if true_label in target_indices:

                case = target_indices[true_label]

                if (
                    case not in selected_images
                    and predicted_label == true_label
                ):

                    selected_images[case] = (
                        images[index],
                        true_label
                    )

            # Select one incorrectly classified image
            if (
                "misclassified" not in selected_images
                and predicted_label != true_label
            ):

                selected_images["misclassified"] = (
                    images[index],
                    true_label
                )

        # Stop when all requested images are selected
        if len(selected_images) == len(target_classes) + 1:
            break

    # Report selected images
    print("Selected test images:", len(selected_images))

    for case, (_, label) in selected_images.items():

        print(f"{case}: {class_names[label]}")

    # Report any missing cases
    expected_cases = set(target_classes.keys())
    expected_cases.add("misclassified")

    missing_cases = (
        expected_cases - set(selected_images.keys())
    )

    if missing_cases:

        print("Missing cases:", sorted(missing_cases))

    return selected_images


# Function to create a Grad-CAM comparison figure
def save_comparison(case, image, true_index):

    # Generate Custom CNN Grad-CAM
    cnn_heatmap, cnn_prediction, cnn_confidence = (
        generate_gradcam(
            cnn_model,
            image,
            CNN_TARGET_LAYER
        )
    )

    # Generate MobileNetV2 Grad-CAM
    mobile_heatmap, mobile_prediction, mobile_confidence = (
        generate_gradcam(
            mobilenet_model,
            image,
            MOBILENET_TARGET_LAYER
        )
    )

    # Convert image for visualization
    original_image = np.clip(
        image.numpy() / 255.0,
        0,
        1
    )

    # Obtain readable class labels
    true_label = format_label(
        class_names[true_index]
    )

    cnn_label = format_label(
        class_names[cnn_prediction]
    )

    mobile_label = format_label(
        class_names[mobile_prediction]
    )

    # Create side-by-side visualization
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    # Display original image
    axes[0].imshow(original_image)

    axes[0].set_title(
        f"Original Image\nTrue: {true_label}",
        fontsize=10
    )

    # Display Custom CNN heatmap
    axes[1].imshow(original_image)

    axes[1].imshow(
        cnn_heatmap,
        cmap="jet",
        alpha=0.4 * cnn_heatmap,
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        f"Custom CNN\n"
        f"{cnn_label}\n"
        f"Confidence: {cnn_confidence * 100:.2f}%",
        fontsize=10,
        color=(
            "green"
            if cnn_prediction == true_index
            else "red"
        )
    )

    # Display MobileNetV2 heatmap
    axes[2].imshow(original_image)

    axes[2].imshow(
        mobile_heatmap,
        cmap="jet",
        alpha=0.4 * mobile_heatmap,
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        f"MobileNetV2\n"
        f"{mobile_label}\n"
        f"Confidence: {mobile_confidence * 100:.2f}%",
        fontsize=10,
        color=(
            "green"
            if mobile_prediction == true_index
            else "red"
        )
    )

    # Remove image axes
    for ax in axes:

        ax.axis("off")

    # Add overall figure title
    fig.suptitle(
        f"Grad-CAM Comparison: {true_label}",
        fontsize=14
    )

    plt.tight_layout()

    # Save comparison figure
    output_path = (
        gradcam_folder / f"{case}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # Check for empty heatmaps
    cnn_heatmap_valid = bool(
        np.max(cnn_heatmap) > 0
    )

    mobile_heatmap_valid = bool(
        np.max(mobile_heatmap) > 0
    )

    if not cnn_heatmap_valid:
        print("Warning: Custom CNN heatmap is empty.")

    if not mobile_heatmap_valid:
        print("Warning: MobileNetV2 heatmap is empty.")

    # Display comparison results
    print("\nCase:", case)
    print("True class:", true_label)

    print(
        f"Custom CNN: {cnn_label} "
        f"({cnn_confidence * 100:.2f}%)"
    )

    print(
        f"MobileNetV2: {mobile_label} "
        f"({mobile_confidence * 100:.2f}%)"
    )

    print("Prediction consistency: Passed")
    print("Saved:", output_path.name)

    # Return results for CSV file
    return {
        "case": case,
        "true_label": class_names[true_index],

        "cnn_prediction":
            class_names[cnn_prediction],

        "cnn_confidence": cnn_confidence,

        "cnn_correct":
            cnn_prediction == true_index,

        "cnn_heatmap_valid": cnn_heatmap_valid,

        "mobilenet_prediction":
            class_names[mobile_prediction],

        "mobilenet_confidence": mobile_confidence,

        "mobilenet_correct":
            mobile_prediction == true_index,

        "mobilenet_heatmap_valid":
            mobile_heatmap_valid,

        "figure": output_path.name
    }


# Execute Grad-CAM analysis
if __name__ == "__main__":

    print("\nGrad-CAM Explainable AI Analysis")
    print("=" * 60)

    print("Custom CNN target:", CNN_TARGET_LAYER)

    print(
        "MobileNetV2 target:",
        MOBILENET_TARGET_LAYER
    )

    print(
        "Available GPUs:",
        tf.config.list_physical_devices("GPU")
    )

    # Select representative test images
    selected_images = select_test_images()

    # Store comparison results
    results = []

    # Generate Grad-CAM for selected images
    for case, (image, true_index) in selected_images.items():

        result = save_comparison(
            case,
            image,
            true_index
        )

        results.append(result)

    # Convert results into a DataFrame
    results_df = pd.DataFrame(results)

    # Save Grad-CAM summary
    summary_path = (
        gradcam_folder / "gradcam_summary.csv"
    )

    results_df.to_csv(
        summary_path,
        index=False
    )

    # Display final summary
    print("\nGrad-CAM Analysis Summary")
    print("=" * 60)

    print("Images analyzed:", len(results_df))

    print(
        "Total heatmaps generated:",
        len(results_df) * 2
    )

    print("Summary saved to:", summary_path)

    print("Results folder:", gradcam_folder)

    print("\nGrad-CAM analysis completed successfully!")