
# Import required libraries
import time
import tensorflow as tf
from tensorflow.keras import layers, models

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(42)

# Benchmark configuration
IMAGE_SIZE = 224
BATCH_SIZE = 32
STEPS = 30
NUM_CLASSES = 15

# Display available devices
print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

# Generate synthetic images and labels
with tf.device("/CPU:0"):
    images = tf.random.uniform(
        (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    labels = tf.random.uniform(
        (BATCH_SIZE,),
        maxval=NUM_CLASSES,
        dtype=tf.int32
    )


# Build a small CNN for benchmarking
def build_model():

    model = models.Sequential([
        layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),

        layers.Conv2D(32, 3, padding="same",
                      activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same",
                      activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding="same",
                      activation="relu"),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        jit_compile=False
    )

    return model


# Function to benchmark a device
def benchmark(device):

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    print("\nBenchmarking:", device)

    with tf.device(device):

        model = build_model()

        # Warm-up steps to exclude initialization time
        for _ in range(5):
            model.train_on_batch(images, labels)

        # Start timing
        start_time = time.perf_counter()

        # Perform training steps
        for _ in range(STEPS):
            model.train_on_batch(images, labels)

        elapsed_time = time.perf_counter() - start_time

    print(f"Total time: {elapsed_time:.2f} seconds")
    print(f"Time per step: {elapsed_time / STEPS:.4f} seconds")

    return elapsed_time


# Benchmark CPU
cpu_time = benchmark("/CPU:0")

# Benchmark GPU if available
if tf.config.list_physical_devices("GPU"):

    gpu_time = benchmark("/GPU:0")

    # Display comparison
    print("\nCPU vs GPU Benchmark Summary")
    print("-" * 50)

    print(f"CPU time: {cpu_time:.2f} seconds")
    print(f"GPU time: {gpu_time:.2f} seconds")
    print(f"GPU speedup: {cpu_time / gpu_time:.2f}x")

else:
    print("GPU is not available.")
