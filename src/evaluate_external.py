
"""
External Image Evaluation

Compare Custom CNN and MobileNetV2 on original and
cropped external plant images.

Calculate classification accuracy, Top-K accuracy,
plant species accuracy, health status accuracy,
prediction confidence, and model agreement.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Configure project paths
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

prediction_folders = {
    "Original": project_folder / "results" / "predictions_original",
    "Cropped": project_folder / "results" / "predictions_cropped"
}

output_folder = (
    project_folder / "results" / "external_evaluation"
)

output_folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Define expected external image labels
# --------------------------------------------------

# Evaluate only the six selected external images.
# Labels are based on the expected image classes.

ground_truth = {
    "pepper_bacterial_spot": (
        "Pepper bell Bacterial spot"
    ),
    "pepper_healthy": (
        "Pepper bell healthy"
    ),
    "potato_early_blight": (
        "Potato Early blight"
    ),
    "tomato_early_blight": (
        "Tomato Early blight"
    ),
    "tomato_healthy": (
        "Tomato healthy"
    ),
    "tomato_late_blight": (
        "Tomato Late blight"
    )
}

model_names = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2"
}


# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------

def normalize_class(class_name):
    """Standardize class names for reliable comparison."""

    class_name = re.sub(r"_+", " ", class_name)

    return " ".join(class_name.lower().split())


def get_plant(class_name):
    """Extract the plant species from a class name."""

    class_name = normalize_class(class_name)

    if class_name.startswith("pepper bell"):
        return "Bell Pepper"

    if class_name.startswith("potato"):
        return "Potato"

    if class_name.startswith("tomato"):
        return "Tomato"

    raise ValueError(f"Unknown plant class: {class_name}")


def get_status(class_name):
    """Identify whether the expected plant is healthy."""

    if normalize_class(class_name).endswith("healthy"):
        return "Healthy"

    return "Diseased"


# --------------------------------------------------
# 4. Read saved prediction results
# --------------------------------------------------

def collect_predictions():

    records = []

    for image_type, folder in prediction_folders.items():

        for image_name, expected_class in ground_truth.items():

            prediction_path = (
                folder / f"{image_name}_prediction.json"
            )

            # Stop if any required prediction is missing
            if not prediction_path.exists():
                raise FileNotFoundError(prediction_path)

            with open(prediction_path, "r") as file:
                result = json.load(file)

            expected_normalized = normalize_class(
                expected_class
            )

            expected_plant = get_plant(expected_class)
            expected_status = get_status(expected_class)

            threshold = float(
                result["confidence_threshold"]
            )

            # Compare the predictions of both models
            models_agree = (
                normalize_class(
                    result["custom_cnn"]["predicted_class"]
                )
                ==
                normalize_class(
                    result["mobilenetv2"]["predicted_class"]
                )
            )

            for model_key, model_name in model_names.items():

                prediction = result[model_key]

                predicted_class = prediction[
                    "predicted_class"
                ]

                predicted_normalized = normalize_class(
                    predicted_class
                )

                top_predictions = prediction[
                    "top_predictions"
                ]

                if len(top_predictions) < 3:
                    raise ValueError(
                        f"Missing Top-3 results: {prediction_path}"
                    )

                top_classes = [
                    normalize_class(item["class"])
                    for item in top_predictions[:3]
                ]

                confidence = float(
                    prediction["confidence"]
                )

                # Check exact class correctness
                top1_correct = (
                    predicted_normalized
                    == expected_normalized
                )

                top2_correct = (
                    expected_normalized in top_classes[:2]
                )

                top3_correct = (
                    expected_normalized in top_classes[:3]
                )

                # Determine the rank of the expected class
                true_rank = (
                    top_classes.index(expected_normalized) + 1
                    if expected_normalized in top_classes
                    else None
                )

                # Confidence assigned to the expected class
                # is available only when it is in the Top-3
                true_class_confidence = (
                    float(
                        top_predictions[true_rank - 1]["confidence"]
                    ) * 100
                    if true_rank is not None
                    else None
                )

                records.append({
                    "image": f"{image_name}.jpg",
                    "image_type": image_type,
                    "model": model_name,
                    "expected_class": expected_class,
                    "predicted_class": predicted_class,
                    "expected_plant": expected_plant,
                    "predicted_plant": prediction["plant"],
                    "expected_status": expected_status,
                    "predicted_status": prediction["status"],
                    "confidence_pct": confidence * 100,
                    "confidence_threshold_pct": threshold * 100,
                    "top1_prediction": top_predictions[0]["class"],
                    "top2_prediction": top_predictions[1]["class"],
                    "top3_prediction": top_predictions[2]["class"],
                    "top1_correct": top1_correct,
                    "top2_correct": top2_correct,
                    "top3_correct": top3_correct,
                    "true_class_rank": true_rank,
                    "true_class_confidence_pct": true_class_confidence,
                    "plant_correct": (
                        prediction["plant"] == expected_plant
                    ),
                    "status_correct": (
                        prediction["status"] == expected_status
                    ),
                    "low_confidence": confidence < threshold,
                    "high_confidence_error": (
                        not top1_correct
                        and confidence >= threshold
                    ),
                    "models_agree": models_agree
                })

    return pd.DataFrame(records)


# --------------------------------------------------
# 5. Calculate external evaluation metrics
# --------------------------------------------------

def calculate_metrics(predictions_df):

    metrics = []

    for (image_type, model), group in predictions_df.groupby(
        ["image_type", "model"], sort=False
    ):

        incorrect = group[~group["top1_correct"]]

        metrics.append({
            "image_type": image_type,
            "model": model,
            "total_images": len(group),

            "top1_correct_count": int(
                group["top1_correct"].sum()
            ),

            "top1_accuracy_pct": (
                group["top1_correct"].mean() * 100
            ),

            "top2_accuracy_pct": (
                group["top2_correct"].mean() * 100
            ),

            "top3_accuracy_pct": (
                group["top3_correct"].mean() * 100
            ),

            "plant_accuracy_pct": (
                group["plant_correct"].mean() * 100
            ),

            "health_status_accuracy_pct": (
                group["status_correct"].mean() * 100
            ),

            "mean_confidence_pct": (
                group["confidence_pct"].mean()
            ),

            "mean_incorrect_confidence_pct": (
                incorrect["confidence_pct"].mean()
                if not incorrect.empty
                else np.nan
            ),

            "low_confidence_count": int(
                group["low_confidence"].sum()
            ),

            "high_confidence_error_count": int(
                group["high_confidence_error"].sum()
            ),

            "model_agreement_pct": (
                group["models_agree"].mean() * 100
            )
        })

    return pd.DataFrame(metrics)


# --------------------------------------------------
# 6. Calculate the effect of cropping
# --------------------------------------------------

def calculate_cropping_effect(metrics_df):

    comparison = []

    metric_columns = [
        "top1_accuracy_pct",
        "top2_accuracy_pct",
        "top3_accuracy_pct",
        "plant_accuracy_pct",
        "health_status_accuracy_pct",
        "mean_confidence_pct",
        "mean_incorrect_confidence_pct"
    ]

    for model in model_names.values():

        original = metrics_df[
            (metrics_df["model"] == model)
            & (metrics_df["image_type"] == "Original")
        ].iloc[0]

        cropped = metrics_df[
            (metrics_df["model"] == model)
            & (metrics_df["image_type"] == "Cropped")
        ].iloc[0]

        for metric in metric_columns:

            comparison.append({
                "model": model,
                "metric": metric,
                "original_pct": original[metric],
                "cropped_pct": cropped[metric],
                "change_percentage_points": (
                    cropped[metric] - original[metric]
                )
            })

    return pd.DataFrame(comparison)


# --------------------------------------------------
# 7. Generate accuracy comparison graph
# --------------------------------------------------

def plot_accuracy(metrics_df):

    columns = [
        "top1_accuracy_pct",
        "top2_accuracy_pct",
        "top3_accuracy_pct",
        "plant_accuracy_pct",
        "health_status_accuracy_pct"
    ]

    labels = [
        "Top-1",
        "Top-2",
        "Top-3",
        "Plant Species",
        "Health Status"
    ]

    x = np.arange(len(labels))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (_, row) in enumerate(metrics_df.iterrows()):

        values = [row[column] for column in columns]

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=f"{row['model']} - {row['image_type']}"
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            padding=3
        )

    ax.set_title("External Image Accuracy Comparison")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper center", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        output_folder / "external_accuracy_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 8. Generate confidence comparison graph
# --------------------------------------------------

def plot_confidence(metrics_df):

    labels = [
        f"{row['model']}\n{row['image_type']}"
        for _, row in metrics_df.iterrows()
    ]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        metrics_df["mean_confidence_pct"],
        width,
        label="Mean Prediction Confidence"
    )

    bars2 = ax.bar(
        x + width / 2,
        metrics_df["mean_incorrect_confidence_pct"],
        width,
        label="Mean Incorrect Prediction Confidence"
    )

    ax.bar_label(bars1, fmt="%.1f", padding=3)
    ax.bar_label(bars2, fmt="%.1f", padding=3)

    ax.set_title("External Image Confidence Comparison")
    ax.set_ylabel("Confidence (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        output_folder / "external_confidence_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 9. Main external evaluation workflow
# --------------------------------------------------

def main():

    print("=" * 65)
    print("EXTERNAL IMAGE EVALUATION")
    print("=" * 65)

    # Collect predictions from both image conditions
    predictions_df = collect_predictions()

    # Calculate evaluation metrics
    metrics_df = calculate_metrics(predictions_df)

    # Measure the effect of cropping
    cropping_df = calculate_cropping_effect(metrics_df)

    # Save detailed predictions
    predictions_df.round(4).to_csv(
        output_folder / "external_predictions.csv",
        index=False
    )

    # Save aggregated evaluation metrics
    metrics_df.round(4).to_csv(
        output_folder / "external_metrics.csv",
        index=False
    )

    # Save cropping comparison
    cropping_df.round(4).to_csv(
        output_folder / "cropping_effect.csv",
        index=False
    )

    # Generate comparison graphs
    plot_accuracy(metrics_df)
    plot_confidence(metrics_df)

    # Save structured evaluation summary
    summary = {
        "unique_external_images": len(ground_truth),
        "image_conditions": list(prediction_folders),
        "total_model_predictions": len(predictions_df),
        "expected_labels": ground_truth,
        "label_note": (
            "Expected labels require verification "
            "against original image sources."
        ),
        "metrics": json.loads(
            metrics_df.round(4).to_json(orient="records")
        ),
        "cropping_effect": json.loads(
            cropping_df.round(4).to_json(orient="records")
        ),
        "limitation": (
            "Six external images provide an exploratory "
            "evaluation and do not establish general "
            "real-world model performance."
        )
    }

    with open(
        output_folder / "external_evaluation_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4, allow_nan=False)

    # Display the evaluation summary
    print(f"\nUnique external images: {len(ground_truth)}")
    print(f"Total model predictions: {len(predictions_df)}")

    print("\nAccuracy Comparison")
    print("-" * 65)

    accuracy_columns = [
        "image_type",
        "model",
        "top1_accuracy_pct",
        "top2_accuracy_pct",
        "top3_accuracy_pct",
        "plant_accuracy_pct",
        "health_status_accuracy_pct"
    ]

    print(
        metrics_df[accuracy_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nConfidence Analysis")
    print("-" * 65)

    confidence_columns = [
        "image_type",
        "model",
        "mean_confidence_pct",
        "mean_incorrect_confidence_pct",
        "low_confidence_count",
        "high_confidence_error_count",
        "model_agreement_pct"
    ]

    print(
        metrics_df[confidence_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nCropping Effect (Percentage Points)")
    print("-" * 65)

    print(cropping_df.round(2).to_string(index=False))

    print(f"\nResults saved to: {output_folder}")

    print("\nExternal evaluation completed successfully!")


if __name__ == "__main__":
    main()
