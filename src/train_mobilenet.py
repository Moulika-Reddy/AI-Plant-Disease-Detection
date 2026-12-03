
# Import required libraries
from pathlib import Path
import time
import json
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# Import the existing data pipeline
from data_pipeline import (
    train_dataset,
    val_dataset,
    class_names,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED
)

# Import existing augmentation and class weights
from preprocessing import (
    data_augmentation,
    class_weights
)

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Create output folders
models_folder = project_folder / "models"
results_folder = project_folder / "results"

models_folder.mkdir(exist_ok=True)
results_folder.mkdir(exist_ok=True)

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(SEED)

# Define training configuration
FEATURE_EPOCHS = 10
FINE_TUNE_EPOCHS = 10

FEATURE_LR = 0.001
FINE_TUNE_LR = 0.00001

FINE_TUNE_LAYERS = 30
NUM_CLASSES = len(class_names)

# Display available GPU devices
print("\nAvailable GPUs:")
print(tf.config.list_physical_devices("GPU"))


# Function to build the MobileNetV2 model
def build_mobilenet():

    # Load pretrained MobileNetV2 without its classifier
    base_model = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    # Define input layer
    inputs = layers.Input(
        shape=(*IMAGE_SIZE, 3)
    )

    # Apply augmentation during training only
    x = data_augmentation(inputs)

    # Normalize pixels from 0-255 to -1 to 1
    x = layers.Rescaling(
        1.0 / 127.5,
        offset=-1
    )(x)

    # Extract pretrained features
    # Keep Batch Normalization in inference mode
    x = base_model(x, training=False)

    # Reduce spatial dimensions
    x = layers.GlobalAveragePooling2D()(x)

    # Fully connected classification layer
    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    # Reduce overfitting
    x = layers.Dropout(0.3)(x)

    # Output probabilities for all 15 classes
    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    # Create the complete model
    model = models.Model(
        inputs,
        outputs,
        name="MobileNetV2_Transfer_Learning"
    )

    return model, base_model


# Function to compile the model
def compile_model(model, learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )


# Function to create training callbacks
def create_callbacks(phase, patience, min_lr):

    # Stop training when validation loss stops improving
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True
    )

    # Save the best model for the current phase
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            models_folder / f"mobilenet_{phase}.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    # Reduce learning rate when improvement slows down
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=min_lr,
        verbose=1
    )

    # Save training metrics after every epoch
    csv_logger = tf.keras.callbacks.CSVLogger(
        str(
            results_folder /
            f"mobilenet_{phase}_history.csv"
        )
    )

    return [
        early_stopping,
        checkpoint,
        reduce_lr,
        csv_logger
    ]


# Function to visualize both training phases
def plot_training_history(feature_history, fine_history):

    # Combine training histories
    feature_df = pd.DataFrame(
        feature_history.history
    )

    fine_df = pd.DataFrame(
        fine_history.history
    )

    feature_df["phase"] = "Feature Extraction"
    fine_df["phase"] = "Fine-Tuning"

    history_df = pd.concat(
        [feature_df, fine_df],
        ignore_index=True
    )

    history_df["epoch"] = range(
        1, len(history_df) + 1
    )

    # Save combined training history
    history_df.to_csv(
        results_folder / "mobilenet_training_history.csv",
        index=False
    )

    # Identify the boundary between training phases
    phase_boundary = len(feature_df) + 0.5

    # Plot training and validation accuracy
    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.axvline(
        x=phase_boundary,
        color="gray",
        linestyle="--",
        label="Fine-Tuning Begins"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(
        "MobileNetV2 - Training and Validation Accuracy"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_folder / "mobilenet_accuracy.png",
        dpi=200
    )

    plt.close()

    # Plot training and validation loss
    plt.figure(figsize=(9, 5))

    plt.plot(
        history_df["epoch"],
        history_df["loss"],
        label="Training Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    plt.axvline(
        x=phase_boundary,
        color="gray",
        linestyle="--",
        label="Fine-Tuning Begins"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(
        "MobileNetV2 - Training and Validation Loss"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_folder / "mobilenet_loss.png",
        dpi=200
    )

    plt.close()

    return history_df


# Execute model training
if __name__ == "__main__":

    # Build the MobileNetV2 model
    model, base_model = build_mobilenet()

    # Compile the feature extraction model
    compile_model(model, FEATURE_LR)

    # Display model architecture
    model.summary()

    # Save initial model architecture
    with open(
        results_folder / "mobilenet_model_summary.txt",
        "w"
    ) as file:

        model.summary(
            print_fn=lambda line: file.write(line + "\n")
        )

    # Count trainable parameters during feature extraction
    feature_trainable_params = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    # Display training configuration
    print("\nMobileNetV2 Training Configuration")
    print("-" * 50)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Number of classes:", NUM_CLASSES)
    print("Feature extraction epochs:", FEATURE_EPOCHS)
    print("Fine-tuning epochs:", FINE_TUNE_EPOCHS)
    print("Total parameters:", model.count_params())

    # -----------------------------------------------
    # Phase 1: Feature Extraction
    # -----------------------------------------------

    print("\nPhase 1: Feature Extraction")
    print("-" * 50)
    print("Trainable parameters:", feature_trainable_params)

    start_time = time.perf_counter()

    feature_start = time.perf_counter()

    feature_history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=FEATURE_EPOCHS,
        class_weight=class_weights,
        shuffle=False,
        callbacks=create_callbacks(
            "feature",
            patience=4,
            min_lr=1e-6
        )
    )

    feature_time = time.perf_counter() - feature_start

    # Restore the best feature extraction checkpoint
    feature_model = tf.keras.models.load_model(
        models_folder / "mobilenet_feature.keras"
    )

    model.set_weights(feature_model.get_weights())

    del feature_model

    # -----------------------------------------------
    # Phase 2: Fine-Tuning
    # -----------------------------------------------

    print("\nPhase 2: Fine-Tuning")
    print("-" * 50)

    # Enable training for the pretrained model
    base_model.trainable = True

    # Freeze all layers except the last 30
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False

    # Keep Batch Normalization layers frozen
    for layer in base_model.layers:

        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    # Recompile using a smaller learning rate
    compile_model(model, FINE_TUNE_LR)

    # Count trainable parameters during fine-tuning
    fine_trainable_params = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    print("Trainable parameters:", fine_trainable_params)

    # Save fine-tuning model architecture
    with open(
        results_folder / "mobilenet_finetune_summary.txt",
        "w"
    ) as file:

        model.summary(
            print_fn=lambda line: file.write(line + "\n")
        )

    fine_start = time.perf_counter()

    fine_history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        shuffle=False,
        callbacks=create_callbacks(
            "finetune",
            patience=5,
            min_lr=1e-7
        )
    )

    fine_time = time.perf_counter() - fine_start

    # Calculate total training duration
    training_time = time.perf_counter() - start_time

    # -----------------------------------------------
    # Select the Best Overall Model
    # -----------------------------------------------

    # Load the best checkpoint from both phases
    feature_model = tf.keras.models.load_model(
        models_folder / "mobilenet_feature.keras"
    )

    fine_model = tf.keras.models.load_model(
        models_folder / "mobilenet_finetune.keras"
    )

    # Evaluate both models using validation data
    feature_loss, feature_accuracy = feature_model.evaluate(
        val_dataset,
        verbose=1
    )

    fine_loss, fine_accuracy = fine_model.evaluate(
        val_dataset,
        verbose=1
    )

    # Select the model with the lowest validation loss
    if fine_loss < feature_loss:

        best_model = fine_model
        best_phase = "Fine-Tuning"
        val_loss = fine_loss
        val_accuracy = fine_accuracy

        best_epoch = (
            len(feature_history.history["loss"])
            + int(
                pd.Series(
                    fine_history.history["val_loss"]
                ).idxmin()
            )
            + 1
        )

    else:

        best_model = feature_model
        best_phase = "Feature Extraction"
        val_loss = feature_loss
        val_accuracy = feature_accuracy

        best_epoch = int(
            pd.Series(
                feature_history.history["val_loss"]
            ).idxmin()
        ) + 1

    # Save the best overall MobileNetV2 model
    best_model.save(
        models_folder / "best_mobilenet.keras"
    )

    # Generate combined training graphs
    history_df = plot_training_history(
        feature_history,
        fine_history
    )

    # Save training summary
    summary = {
        "model": "MobileNetV2",
        "pretrained_weights": "ImageNet",
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "total_classes": NUM_CLASSES,

        "feature_epochs_completed": len(
            feature_history.history["loss"]
        ),

        "finetune_epochs_completed": len(
            fine_history.history["loss"]
        ),

        "epochs_completed": len(history_df),
        "best_epoch": best_epoch,
        "best_phase": best_phase,

        "total_parameters": best_model.count_params(),

        "feature_trainable_parameters": int(
            feature_trainable_params
        ),

        "finetune_trainable_parameters": int(
            fine_trainable_params
        ),

        "feature_training_time_seconds": float(
            feature_time
        ),

        "finetune_training_time_seconds": float(
            fine_time
        ),

        "training_time_seconds": float(training_time),

        "training_time_minutes": float(
            training_time / 60
        ),

        "feature_validation_loss": float(feature_loss),

        "feature_validation_accuracy": float(
            feature_accuracy
        ),

        "finetune_validation_loss": float(fine_loss),

        "finetune_validation_accuracy": float(
            fine_accuracy
        ),

        "validation_loss": float(val_loss),

        "validation_accuracy": float(val_accuracy)
    }

    with open(
        results_folder / "mobilenet_training_summary.json",
        "w"
    ) as file:

        json.dump(summary, file, indent=4)

    # Display final training results
    print("\nMobileNetV2 Training Summary")
    print("-" * 50)

    print(
        "Feature extraction epochs:",
        summary["feature_epochs_completed"]
    )

    print(
        "Fine-tuning epochs:",
        summary["finetune_epochs_completed"]
    )

    print("Total epochs:", summary["epochs_completed"])
    print("Best epoch:", best_epoch)
    print("Best phase:", best_phase)
    print("Total parameters:", best_model.count_params())

    print(
        f"Feature extraction accuracy: "
        f"{feature_accuracy * 100:.2f}%"
    )

    print(
        f"Fine-tuning accuracy: "
        f"{fine_accuracy * 100:.2f}%"
    )

    print(
        f"Training time: {training_time / 60:.2f} minutes"
    )

    print(f"Validation loss: {val_loss:.4f}")

    print(
        f"Validation accuracy: {val_accuracy * 100:.2f}%"
    )

    print("\nBest model saved to:")
    print(models_folder / "best_mobilenet.keras")

    print("\nMobileNetV2 training completed successfully!")
