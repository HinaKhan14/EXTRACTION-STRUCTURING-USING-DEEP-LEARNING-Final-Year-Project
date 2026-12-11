
from pathlib import Path
import json

import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"

RESULT_DIR = BASE_DIR / "training_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)


# ==========================================
# LOAD MNIST DATASET
# ==========================================

print("\nLoading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = (
    mnist.load_data()
)

print("Training images:", x_train.shape)

print("Testing images:", x_test.shape)


# ==========================================
# PREPROCESS DATASET
# ==========================================

print("\nPreprocessing images...")

# Normalize pixel values from 0-255 to 0-1

x_train = x_train.astype("float32") / 255.0

x_test = x_test.astype("float32") / 255.0


# Add grayscale channel dimension

x_train = np.expand_dims(x_train, axis=-1)

x_test = np.expand_dims(x_test, axis=-1)

print("Processed training shape:", x_train.shape)

print("Processed testing shape:", x_test.shape)


# ==========================================
# BUILD CNN MODEL
# ==========================================

print("\nBuilding CNN model...")

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.3),

    layers.Dense(
        10,
        activation="softmax"
    )

])


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()


# ==========================================
# TRAINING CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=3,

        restore_best_weights=True

    )

]


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting CNN training...\n")

history = model.fit(

    x_train,

    y_train,

    epochs=10,

    batch_size=64,

    validation_split=0.1,

    callbacks=callbacks,

    verbose=1

)


# ==========================================
# EVALUATE MODEL
# ==========================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(

    x_test,

    y_test,

    verbose=1

)

print(
    f"\nTest Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Test Loss: {test_loss:.4f}"
)


# ==========================================
# SAVE KERAS MODEL
# ==========================================

model_path = MODEL_DIR / "mnist_cnn.keras"

model.save(str(model_path))

print("\nKeras model saved:", model_path)


# ==========================================
# CONVERT TO TFLITE
# ==========================================

print("\nConverting model to TFLite...")

converter = (
    tf.lite.TFLiteConverter.from_keras_model(
        model
    )
)

tflite_model = converter.convert()

tflite_path = MODEL_DIR / "mnist_cnn.tflite"

tflite_path.write_bytes(tflite_model)

print("TFLite model saved:", tflite_path)


# ==========================================
# SAVE TRAINING METRICS
# ==========================================

metrics = {

    "test_accuracy": float(test_accuracy),

    "test_loss": float(test_loss),

    "epochs_completed": len(
        history.history["accuracy"]
    ),

    "training_accuracy": [
        float(value)
        for value in history.history["accuracy"]
    ],

    "validation_accuracy": [
        float(value)
        for value in history.history["val_accuracy"]
    ],

    "training_loss": [
        float(value)
        for value in history.history["loss"]
    ],

    "validation_loss": [
        float(value)
        for value in history.history["val_loss"]
    ]

}

metrics_path = RESULT_DIR / "metrics.json"

with open(metrics_path, "w") as file:

    json.dump(metrics, file, indent=4)


# ==========================================
# SAVE ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy.png",
    dpi=150
)

plt.close()


# ==========================================
# SAVE LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "loss.png",
    dpi=150
)

plt.close()


# ==========================================
# SAVE SAMPLE PREDICTIONS
# ==========================================

predictions = model.predict(
    x_test[:20],
    verbose=0
)

plt.figure(figsize=(12, 7))

for index in range(20):

    predicted_digit = int(
        np.argmax(predictions[index])
    )

    actual_digit = int(y_test[index])

    confidence = float(
        np.max(predictions[index])
    )

    plt.subplot(4, 5, index + 1)

    plt.imshow(
        x_test[index].squeeze(),
        cmap="gray"
    )

    plt.title(
        f"Actual: {actual_digit}\n"
        f"Pred: {predicted_digit} "
        f"({confidence:.0%})"
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "predictions.png",
    dpi=150
)

plt.close()


# ==========================================
# TRAINING COMPLETED
# ==========================================

print("\n" + "=" * 50)

print("CNN TRAINING COMPLETED")

print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print("Models directory:", MODEL_DIR)

print("Results directory:", RESULT_DIR)

print("=" * 50)
