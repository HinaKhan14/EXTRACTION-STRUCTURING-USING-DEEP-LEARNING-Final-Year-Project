
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[1]


class DigitRecognizer:

    def __init__(self, model_path=None):

        if model_path is None:

            model_path = (
                BASE_DIR
                / "models"
                / "mnist_cnn.keras"
            )

        self.model_path = Path(model_path)

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.model = tf.keras.models.load_model(
            str(self.model_path),
            compile=False
        )

        print(
            "[CNN] Digit recognition model loaded",
            flush=True
        )


    # ======================================
    # PREPROCESS HANDWRITTEN DIGIT
    # ======================================

    def preprocess_digit(self, image_path):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        # Convert to white digit on black background

        _, binary = cv2.threshold(

            image,

            0,

            255,

            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU

        )

        # Determine background polarity

        border_pixels = np.concatenate([

            binary[0, :],

            binary[-1, :],

            binary[:, 0],

            binary[:, -1]

        ])

        if np.mean(border_pixels) > 127:

            binary = cv2.bitwise_not(binary)


        # Find non-empty digit region

        coordinates = cv2.findNonZero(binary)

        if coordinates is None:

            raise ValueError(
                "No handwritten digit detected."
            )

        x, y, width, height = cv2.boundingRect(
            coordinates
        )

        cropped = binary[

            y:y + height,

            x:x + width

        ]


        # Resize while preserving aspect ratio

        scale = 20.0 / max(width, height)

        new_width = max(
            1,
            int(round(width * scale))
        )

        new_height = max(
            1,
            int(round(height * scale))
        )

        resized = cv2.resize(

            cropped,

            (new_width, new_height),

            interpolation=cv2.INTER_AREA

        )


        # Create MNIST-compatible image

        canvas = np.zeros(

            (28, 28),

            dtype=np.uint8

        )

        x_offset = (28 - new_width) // 2

        y_offset = (28 - new_height) // 2

        canvas[

            y_offset:y_offset + new_height,

            x_offset:x_offset + new_width

        ] = resized


        # Center digit using image moments

        moments = cv2.moments(canvas)

        if moments["m00"] != 0:

            center_x = (
                moments["m10"]
                / moments["m00"]
            )

            center_y = (
                moments["m01"]
                / moments["m00"]
            )

            transform = np.float32([

                [1, 0, 13.5 - center_x],

                [0, 1, 13.5 - center_y]

            ])

            canvas = cv2.warpAffine(

                canvas,

                transform,

                (28, 28)

            )


        # Normalize pixel values

        normalized = (
            canvas.astype("float32") / 255.0
        )


        # CNN input shape: (1, 28, 28, 1)

        model_input = normalized.reshape(

            1, 28, 28, 1

        )

        return model_input, canvas


    # ======================================
    # PREDICT HANDWRITTEN DIGIT
    # ======================================

    def predict_digit(self, image_path):

        model_input, processed_image = (
            self.preprocess_digit(image_path)
        )

        predictions = self.model.predict(

            model_input,

            verbose=0

        )[0]

        digit = int(
            np.argmax(predictions)
        )

        confidence = float(
            np.max(predictions)
        )

        return {

            "digit": digit,

            "confidence": confidence,

            "needs_review": confidence < 0.90,

            "processed_image": processed_image,

            "probabilities": predictions.tolist()

        }
