from pathlib import Path

import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "mnist_cnn.keras"

OUTPUT_PATH = BASE_DIR / "models" / "mnist_cnn.tflite"


def main():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("Loading trained CNN model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Converting model to TensorFlow Lite...")

    converter = (
        tf.lite.TFLiteConverter
        .from_keras_model(model)
    )

    tflite_model = converter.convert()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_bytes(
        tflite_model
    )

    print("\nConversion successful.")

    print("Model:", OUTPUT_PATH)

    print(
        "Size:",
        round(
            OUTPUT_PATH.stat().st_size / 1024,
            2
        ),
        "KB"
    )


if __name__ == "__main__":

    main()