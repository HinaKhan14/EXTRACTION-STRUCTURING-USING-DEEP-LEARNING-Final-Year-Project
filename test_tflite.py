from pathlib import Path

import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"


def main():

    keras_model = tf.keras.models.load_model(
        MODEL_DIR / "mnist_cnn.keras",
        compile=False
    )

    interpreter = tf.lite.Interpreter(
        model_path=str(
            MODEL_DIR / "mnist_cnn.tflite"
        )
    )

    interpreter.allocate_tensors()

    input_details = (
        interpreter.get_input_details()[0]
    )

    output_details = (
        interpreter.get_output_details()[0]
    )

    print("Input shape:", input_details["shape"])

    print("Input type:", input_details["dtype"])

    print("Output shape:", output_details["shape"])

    (_, _), (images, labels) = (
        tf.keras.datasets.mnist.load_data()
    )

    images = (
        images[:100]
        .astype(np.float32) / 255.0
    )

    images = np.expand_dims(
        images,
        axis=-1
    )

    keras_predictions = (
        keras_model.predict(
            images,
            verbose=0
        )
    )

    correct = 0

    matching = 0

    for index, image in enumerate(images):

        input_data = np.expand_dims(
            image,
            axis=0
        )

        interpreter.set_tensor(
            input_details["index"],
            input_data
        )

        interpreter.invoke()

        prediction = interpreter.get_tensor(
            output_details["index"]
        )[0]

        digit = int(
            np.argmax(prediction)
        )

        original_digit = int(
            np.argmax(
                keras_predictions[index]
            )
        )

        if digit == labels[index]:

            correct += 1

        if digit == original_digit:

            matching += 1

    print("\nSamples tested: 100")

    print(
        f"TFLite accuracy: {correct}%"
    )

    print(
        f"Agreement with Keras: {matching}%"
    )

    assert matching >= 99, (
        "Mobile model predictions differ "
        "from the original model."
    )

    print("\nTFLITE MODEL TEST PASSED")


if __name__ == "__main__":

    main()