
# Import required libraries
from pathlib import Path
import time
import json
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models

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
EPOCHS = 20
LEARNING_RATE = 0.001
NUM_CLASSES = len(class_names)

# Display available GPU devices
print("\nAvailable GPUs:")
print(tf.config.list_physical_devices("GPU"))


# Function to build the custom CNN model
def build_cnn():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(*IMAGE_SIZE, 3)),

        # Apply augmentation during training only
        data_augmentation,

        # Normalize pixel values from 0-255 to 0-1
        layers.Rescaling(1.0 / 255),

        # First convolutional block
        layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Second convolutional block
        layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Third convolutional block
        layers.Conv2D(
            128, (3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D((2, 2)),

        # Reduce spatial dimensions
        layers.GlobalAveragePooling2D(),

        # Fully connected classification layer
        layers.Dense(128, activation="relu"),

        # Reduce overfitting
        layers.Dropout(0.3),

        # Output probabilities for all 15 classes
        layers.Dense(NUM_CLASSES, activation="softmax")

    ], name="Custom_CNN")

    return model


# Function to visualize training performance
def plot_training_history(history):

    epochs = range(1, len(history.history["loss"]) + 1)

    # Plot training and validation accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Custom CNN - Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_folder / "cnn_accuracy.png",
        dpi=200
    )

    plt.close()

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Custom CNN - Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_folder / "cnn_loss.png",
        dpi=200
    )

    plt.close()


# Execute model training
if __name__ == "__main__":

    # Build the CNN model
    model = build_cnn()

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Display model architecture
    model.summary()

    # Save model architecture summary
    with open(
        results_folder / "cnn_model_summary.txt", "w"
    ) as file:

        model.summary(
            print_fn=lambda line: file.write(line + "\n")
        )

    # Stop training when validation loss stops improving
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Save the best-performing model
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(models_folder / "best_cnn.keras"),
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
        min_lr=1e-6,
        verbose=1
    )

    # Save training metrics after every epoch
    csv_logger = tf.keras.callbacks.CSVLogger(
        str(results_folder / "cnn_training_history.csv")
    )

    # Display training configuration
    print("\nCustom CNN Training Configuration")
    print("-" * 50)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Number of classes:", NUM_CLASSES)
    print("Learning rate:", LEARNING_RATE)

    # Record training start time
    start_time = time.perf_counter()

    # Train the model
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        class_weight=class_weights,
        shuffle=False,
        callbacks=[
            early_stopping,
            checkpoint,
            reduce_lr,
            csv_logger
        ]
    )

    # Calculate total training duration
    training_time = time.perf_counter() - start_time

    # Load the best model checkpoint
    best_model = tf.keras.models.load_model(
        models_folder / "best_cnn.keras"
    )

    # Evaluate the best model on validation data
    val_loss, val_accuracy = best_model.evaluate(
        val_dataset,
        verbose=1
    )

    # Identify the best epoch based on validation loss
    best_epoch = int(
        pd.Series(history.history["val_loss"]).idxmin()
    ) + 1

    # Save training summary
    summary = {
        "model": "Custom CNN",
        "image_size": list(IMAGE_SIZE),
        "batch_size": BATCH_SIZE,
        "total_classes": NUM_CLASSES,
        "epochs_completed": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "total_parameters": model.count_params(),
        "training_time_seconds": float(training_time),
        "training_time_minutes": float(training_time / 60),
        "validation_loss": float(val_loss),
        "validation_accuracy": float(val_accuracy)
    }

    with open(
        results_folder / "cnn_training_summary.json", "w"
    ) as file:

        json.dump(summary, file, indent=4)

    # Generate accuracy and loss graphs
    plot_training_history(history)

    # Display final training results
    print("\nCustom CNN Training Summary")
    print("-" * 50)

    print("Epochs completed:", summary["epochs_completed"])
    print("Best epoch:", best_epoch)
    print("Total parameters:", model.count_params())
    print(f"Training time: {training_time / 60:.2f} minutes")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")

    print("\nBest model saved to:")
    print(models_folder / "best_cnn.keras")

    print("\nCustom CNN training completed successfully!")
