# Import required libraries
from pathlib import Path
import tensorflow as tf

# Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# Define saved model paths
model_paths = {
    "Custom CNN": project_folder / "models" / "best_cnn.keras",
    "MobileNetV2": project_folder / "models" / "best_mobilenet.keras"
}


# Function to inspect model layers
def inspect_layers(model, indentation=0):

    for layer in model.layers:

        prefix = " " * indentation

        # Obtain the layer output shape
        try:
            output_shape = tuple(layer.output.shape)
        except (AttributeError, ValueError, TypeError):
            output_shape = "Unavailable"

        print(
            f"{prefix}{layer.name} | "
            f"{layer.__class__.__name__} | "
            f"Output: {output_shape}"
        )

        # Inspect nested models
        if isinstance(layer, tf.keras.Model):
            inspect_layers(layer, indentation + 4)


# Function to identify convolutional layers
def find_conv_layers(model, parent=""):

    conv_layers = []

    for layer in model.layers:

        layer_path = (
            f"{parent}/{layer.name}"
            if parent else layer.name
        )

        # Identify convolutional layers
        if isinstance(layer, tf.keras.layers.Conv2D):
            conv_layers.append(layer_path)

        # Search inside nested models
        if isinstance(layer, tf.keras.Model):

            conv_layers.extend(
                find_conv_layers(layer, layer_path)
            )

    return conv_layers


# Execute model inspection
if __name__ == "__main__":

    print("\nAvailable GPUs:")
    print(tf.config.list_physical_devices("GPU"))

    # Inspect both trained models
    for model_name, model_path in model_paths.items():

        print("\n" + "=" * 70)
        print("Inspecting:", model_name)
        print("=" * 70)

        # Load the saved model without recompiling
        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        print("\nModel name:", model.name)
        print("Total parameters:", model.count_params())

        print("\nModel Layers:")
        print("-" * 70)

        inspect_layers(model)

        # Identify convolutional layers
        conv_layers = find_conv_layers(model)

        print("\nConvolutional Layer Summary")
        print("-" * 70)

        print("Total Conv2D layers:", len(conv_layers))

        if conv_layers:
            print("Last Conv2D layer:", conv_layers[-1])

        print("\nTop-Level Layers:")

        for layer in model.layers:
            print(
                layer.name,
                "-",
                layer.__class__.__name__
            )

    print("\nModel inspection completed successfully!")