
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from kivy.utils import platform


BASE_DIR = Path(__file__).resolve().parents[1]


class AndroidCNNService:

    def __init__(self, model_path=None):

        if platform != "android":
            raise RuntimeError(
                "Android CNN requires an Android device."
            )

        from jnius import autoclass

        self.lock = RLock()

        self.model_path = Path(
            model_path or
            BASE_DIR / "models" / "mnist_cnn.tflite"
        ).resolve()

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.JavaFile = autoclass("java.io.File")

        self.ByteBuffer = autoclass(
            "java.nio.ByteBuffer"
        )

        self.ByteOrder = autoclass(
            "java.nio.ByteOrder"
        )

        self.Interpreter = autoclass(
            "org.tensorflow.lite.Interpreter"
        )

        self.Options = autoclass(
            "org.tensorflow.lite.Interpreter$Options"
        )

        self.interpreter = None

        options = self.Options()

        options.setNumThreads(2)

        self.interpreter = self.Interpreter(
            self.JavaFile(str(self.model_path)),
            options
        )

        try:

            self.interpreter.allocateTensors()

            self.validate_model()

            self.input_buffer = (
                self.ByteBuffer.allocateDirect(
                    28 * 28 * 4
                )
            )

            self.input_buffer.order(
                self.ByteOrder.nativeOrder()
            )

            self.output_buffer = (
                self.ByteBuffer.allocateDirect(
                    10 * 4
                )
            )

            self.output_buffer.order(
                self.ByteOrder.nativeOrder()
            )

        except Exception:

            self.close()
            raise


    def validate_model(self):

        input_tensor = (
            self.interpreter.getInputTensor(0)
        )

        output_tensor = (
            self.interpreter.getOutputTensor(0)
        )

        input_shape = list(input_tensor.shape())
        output_shape = list(output_tensor.shape())

        input_type = str(
            input_tensor.dataType().toString()
        )

        output_type = str(
            output_tensor.dataType().toString()
        )

        if input_shape != [1, 28, 28, 1]:

            raise ValueError(
                f"Unexpected input shape: {input_shape}"
            )

        if output_shape != [1, 10]:

            raise ValueError(
                f"Unexpected output shape: {output_shape}"
            )

        if input_type != "FLOAT32":

            raise ValueError(
                f"Unsupported input type: {input_type}"
            )

        if output_type != "FLOAT32":

            raise ValueError(
                f"Unsupported output type: {output_type}"
            )


    def preprocess_image(self, image_path):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        _, binary = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        border = np.concatenate([
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1]
        ])

        if np.mean(border) > 127:

            binary = cv2.bitwise_not(binary)

        points = cv2.findNonZero(binary)

        if points is None:

            raise ValueError(
                "No handwritten digit detected."
            )

        x, y, width, height = cv2.boundingRect(
            points
        )

        digit = binary[
            y:y + height,
            x:x + width
        ]

        scale = 20.0 / max(width, height)

        new_width = max(
            1,
            int(round(width * scale))
        )

        new_height = max(
            1,
            int(round(height * scale))
        )

        digit = cv2.resize(
            digit,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros(
            (28, 28),
            dtype=np.uint8
        )

        offset_x = (28 - new_width) // 2
        offset_y = (28 - new_height) // 2

        canvas[
            offset_y:offset_y + new_height,
            offset_x:offset_x + new_width
        ] = digit

        moments = cv2.moments(canvas)

        if moments["m00"] > 0:

            center_x = (
                moments["m10"] / moments["m00"]
            )

            center_y = (
                moments["m01"] / moments["m00"]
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

        return (
            canvas.astype(np.float32) / 255.0
        )


    def predict_array(self, image):

        image = np.asarray(
            image,
            dtype=np.float32
        )

        if image.size != 784:

            raise ValueError(
                "Expected 784 input pixels."
            )

        image = image.reshape(28, 28)

        if not np.all(np.isfinite(image)):

            raise ValueError(
                "Invalid pixel values."
            )

        if image.min() < 0 or image.max() > 1:

            raise ValueError(
                "Pixels must be normalized to 0–1."
            )

        with self.lock:

            if self.interpreter is None:

                raise RuntimeError(
                    "CNN interpreter is closed."
                )

            self.input_buffer.clear()
            self.output_buffer.clear()

            for pixel in image.flatten():

                self.input_buffer.putFloat(
                    float(pixel)
                )

            self.input_buffer.rewind()

            self.interpreter.run(
                self.input_buffer,
                self.output_buffer
            )

            self.output_buffer.rewind()

            probabilities = [
                float(self.output_buffer.getFloat())
                for _ in range(10)
            ]

        digit = int(np.argmax(probabilities))

        confidence = float(
            probabilities[digit]
        )

        return {
            "digit": digit,
            "confidence": confidence,
            "needs_review": confidence < 0.90,
            "probabilities": probabilities
        }


    def recognize_digit(
        self,
        image_path,
        preprocess=True
    ):

        if preprocess:

            image = self.preprocess_image(
                image_path
            )

        else:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:

                raise ValueError(
                    "Cannot read digit image."
                )

            if image.shape != (28, 28):

                raise ValueError(
                    "Expected a 28x28 MNIST image."
                )

            image = (
                image.astype(np.float32) / 255.0
            )

        return self.predict_array(image)


    def close(self):

        with self.lock:

            if self.interpreter is not None:

                self.interpreter.close()

                self.interpreter = None


    def __enter__(self):

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
