# Import required libraries
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Import the existing test dataset
from data_pipeline import (
    test_dataset,
    test_df,
    class_names,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED
)

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define model and result folders
models_folder = project_folder / "models"
results_folder = project_folder / "results"

results_folder.mkdir(exist_ok=True)

# Set random seed
tf.keras.utils.set_random_seed(SEED)

# Number of classes and test images
NUM_CLASSES = len(class_names)
NUM_TEST_IMAGES = len(test_df)

# Define the trained models
model_configs = [
    {
        "name": "Custom CNN",
        "filename": "best_cnn.keras",
        "prefix": "cnn"
    },
    {
        "name": "MobileNetV2",
        "filename": "best_mobilenet.keras",
        "prefix": "mobilenet"
    }
]


# Function to generate confusion matrices
def plot_confusion_matrix(y_true, y_pred, model_name, prefix):

    # Generate the confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES)
    )

    # Save the numerical confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_df.to_csv(
        results_folder / f"{prefix}_confusion_matrix.csv"
    )

    # Create the confusion matrix visualization
    fig, ax = plt.subplots(figsize=(15, 12))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d",
        colorbar=True
    )

    plt.title(f"{model_name} - Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        results_folder / f"{prefix}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # Generate a normalized confusion matrix
    normalized_cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES),
        normalize="true"
    )

    fig, ax = plt.subplots(figsize=(15, 12))

    display = ConfusionMatrixDisplay(
        confusion_matrix=normalized_cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        values_format=".2f",
        colorbar=True
    )

    plt.title(
        f"{model_name} - Normalized Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        results_folder /
        f"{prefix}_normalized_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# Function to evaluate a trained model
def evaluate_model(config):

    model_name = config["name"]
    prefix = config["prefix"]

    model_path = models_folder / config["filename"]

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    # Verify that the trained model exists
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    # Load the saved model
    model = tf.keras.models.load_model(model_path)

    # Create a compiled inference function
    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[None, *IMAGE_SIZE, 3],
                dtype=tf.float32
            )
        ]
    )
    def inference_step(images):
        return model(images, training=False)

    # Evaluate test loss and accuracy
    test_metrics = model.evaluate(
        test_dataset,
        verbose=1,
        return_dict=True
    )

    test_loss = test_metrics["loss"]
    test_accuracy = test_metrics["accuracy"]

    # Warm up the compiled model before measuring inference time
    for images, labels in test_dataset.take(1):

        warmup_predictions = inference_step(images)

        warmup_predictions.numpy()



    # Store actual and predicted labels
    true_labels = []
    predicted_labels = []

    # Store model inference time
    total_inference_time = 0.0

    print("\nGenerating test predictions...")

    # Generate predictions for every test batch
    for images, labels in test_dataset:

        # Start inference timer
        start_time = time.perf_counter()

        # Generate predictions using compiled inference
        probabilities = inference_step(images)

        # Convert to NumPy to ensure execution is complete
        probabilities = probabilities.numpy()

        # Stop inference timer
        total_inference_time += (
            time.perf_counter() - start_time
        )

        # Convert probabilities into class predictions
        predictions = np.argmax(
            probabilities,
            axis=1
        )

        true_labels.extend(labels.numpy())
        predicted_labels.extend(predictions)

    # Convert lists into NumPy arrays
    y_true = np.array(true_labels)
    y_pred = np.array(predicted_labels)

    # Verify that every test image was evaluated
    assert len(y_true) == NUM_TEST_IMAGES
    assert len(y_pred) == NUM_TEST_IMAGES

    # Verify prediction order against the test dataframe
    assert np.array_equal(
        y_true,
        test_df["label_index"].to_numpy()
    ), "Test label order mismatch!"

    # Independently calculate accuracy
    calculated_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # Verify consistency with TensorFlow evaluation
    # Compare TensorFlow and independently calculated accuracy
    print("\nAccuracy Consistency Verification")
    print("-" * 50)

    print(f"TensorFlow accuracy: {test_accuracy:.8f}")
    print(f"Calculated accuracy: {calculated_accuracy:.8f}")

    # Calculate the absolute accuracy difference
    accuracy_difference = abs(
        test_accuracy - calculated_accuracy
    )

    print(f"Accuracy difference: {accuracy_difference:.8f}")

    # Estimate the difference in correct prediction counts
    prediction_difference = (
        accuracy_difference * NUM_TEST_IMAGES
    )

    print(
        f"Equivalent prediction count difference: "
        f"{prediction_difference:.2f}"
    )

    # Verify accuracy consistency
    if np.isclose(
        test_accuracy,
        calculated_accuracy,
        atol=1e-5
    ):
        print("Accuracy consistency verification passed!")

    else:
        raise AssertionError(
            "Accuracy mismatch detected. "
            "Further investigation required."
        )

    # Calculate macro-averaged metrics
    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    # Calculate weighted metrics
    weighted_precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Calculate average inference time per image
    inference_time_ms = (
        total_inference_time / NUM_TEST_IMAGES
    ) * 1000

    # Calculate saved model file size in MB
    model_size_mb = (
        model_path.stat().st_size / (1024 ** 2)
    )

    # Count correct and incorrect predictions
    correct_predictions = int(
        np.sum(y_true == y_pred)
    )

    incorrect_predictions = int(
        np.sum(y_true != y_pred)
    )

    # Generate detailed classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # Save classification report as CSV
    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        results_folder /
        f"{prefix}_classification_report.csv"
    )

    # Save classification report as text
    text_report = classification_report(
        y_true,
        y_pred,
        labels=range(NUM_CLASSES),
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    with open(
        results_folder /
        f"{prefix}_classification_report.txt",
        "w"
    ) as file:

        file.write(text_report)

    # Save individual test predictions
    predictions_df = pd.DataFrame({
        "image_path": test_df["image_path"].tolist(),
        "actual_label": [
            class_names[index] for index in y_true
        ],
        "predicted_label": [
            class_names[index] for index in y_pred
        ],
        "correct": y_true == y_pred
    })

    predictions_df.to_csv(
        results_folder /
        f"{prefix}_test_predictions.csv",
        index=False
    )

    # Generate confusion matrices
    plot_confusion_matrix(
        y_true,
        y_pred,
        model_name,
        prefix
    )

    # Store evaluation results
    summary = {
        "model": model_name,
        "test_images": NUM_TEST_IMAGES,
        "total_parameters": model.count_params(),
        "test_loss": float(test_loss),
        "test_accuracy": float(calculated_accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "correct_predictions": correct_predictions,
        "incorrect_predictions": incorrect_predictions,
        "inference_time_ms": float(inference_time_ms),
        "model_size_mb": float(model_size_mb)
    }

    # Save individual model evaluation summary
    with open(
        results_folder /
        f"{prefix}_evaluation_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    # Display model evaluation results
    print("\nModel Evaluation Summary")
    print("-" * 50)

    print("Model:", model_name)
    print("Test images:", NUM_TEST_IMAGES)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {calculated_accuracy:.2%}")

    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall: {macro_recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print(f"Weighted precision: {weighted_precision:.4f}")
    print(f"Weighted recall: {weighted_recall:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("Correct predictions:", correct_predictions)
    print("Incorrect predictions:", incorrect_predictions)

    print(
        f"Inference time per image: "
        f"{inference_time_ms:.4f} ms"
    )

    print(f"Model size: {model_size_mb:.2f} MB")

    print("\nClassification Report:")
    print(text_report)

    return summary


# Function to compare both models
def plot_model_comparison(comparison_df):

    # Define classification metrics
    metrics = [
        "test_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    metric_names = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1"
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    # Plot each model's evaluation metrics
    for index, row in comparison_df.iterrows():

        values = [
            row[metric] * 100
            for metric in metrics
        ]

        positions = x + (index - 0.5) * width

        bars = ax.bar(
            positions,
            values,
            width,
            label=row["model"]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)

    ax.set_ylabel("Performance (%)")
    ax.set_title("Custom CNN vs MobileNetV2 - Test Performance")

    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        results_folder / "model_performance_comparison.png",
        dpi=200
    )

    plt.close()


# Function to compare per-class F1-scores
def plot_per_class_comparison():

    # Load classification reports
    cnn_report = pd.read_csv(
        results_folder / "cnn_classification_report.csv",
        index_col=0
    )

    mobilenet_report = pd.read_csv(
        results_folder /
        "mobilenet_classification_report.csv",
        index_col=0
    )

    # Extract F1-score for every class
    cnn_f1 = cnn_report.loc[
        class_names, "f1-score"
    ].to_numpy()

    mobilenet_f1 = mobilenet_report.loc[
        class_names, "f1-score"
    ].to_numpy()

    y = np.arange(NUM_CLASSES)
    height = 0.35

    fig, ax = plt.subplots(figsize=(12, 9))

    ax.barh(
        y - height / 2,
        cnn_f1,
        height,
        label="Custom CNN"
    )

    ax.barh(
        y + height / 2,
        mobilenet_f1,
        height,
        label="MobileNetV2"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(class_names)

    ax.set_xlabel("F1-score")
    ax.set_title("Per-Class F1-score Comparison")

    ax.set_xlim(0, 1.05)
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        results_folder / "per_class_f1_comparison.png",
        dpi=200
    )

    plt.close()


# Execute evaluation
if __name__ == "__main__":

    print("\nIndependent Test Dataset Evaluation")
    print("-" * 60)

    print("Test images:", NUM_TEST_IMAGES)
    print("Number of classes:", NUM_CLASSES)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    print("\nAvailable GPUs:")
    print(tf.config.list_physical_devices("GPU"))

    # Store results from both models
    evaluation_results = []

    for config in model_configs:

        summary = evaluate_model(config)

        evaluation_results.append(summary)

        # Release resources before loading the next model
        tf.keras.backend.clear_session()

    # Create the final comparison table
    comparison_df = pd.DataFrame(
        evaluation_results
    )

    # Save model comparison as CSV
    comparison_df.to_csv(
        results_folder / "model_comparison.csv",
        index=False
    )

    # Save model comparison as JSON
    with open(
        results_folder / "model_comparison.json",
        "w"
    ) as file:

        json.dump(
            evaluation_results,
            file,
            indent=4
        )

    # Generate comparison visualizations
    plot_model_comparison(comparison_df)

    plot_per_class_comparison()

    # Display final comparison
    print("\n" + "=" * 60)
    print("Final Model Performance Comparison")
    print("=" * 60)

    comparison_columns = [
        "model",
        "test_accuracy",
        "test_loss",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "inference_time_ms",
        "model_size_mb"
    ]

    print(
        comparison_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAll evaluation results saved to:")
    print(results_folder)

    print("\nModel evaluation completed successfully!")