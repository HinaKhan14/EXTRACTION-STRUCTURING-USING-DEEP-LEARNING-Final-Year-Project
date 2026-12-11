
from services.platform_service import PlatformService


class PlatformCNNService:

    def __init__(self):

        self.engine = None

        PlatformService.validate_model()

        if PlatformService.is_android():

            from services.android_cnn import (
                AndroidCNNService
            )

            self.engine = AndroidCNNService()

        elif PlatformService.is_desktop():

            from services.digit_recognizer import (
                DigitRecognizer
            )

            self.engine = DigitRecognizer()

        else:

            raise NotImplementedError(
                "CNN is not supported on this platform."
            )

    def recognize_digit(self, image_path):

        if self.engine is None:

            raise RuntimeError(
                "CNN engine is closed."
            )

        if PlatformService.is_android():

            result = self.engine.recognize_digit(
                image_path,
                preprocess=True
            )

        else:

            result = self.engine.predict(
                image_path
            )

        digit = int(result["digit"])

        confidence = float(
            result["confidence"]
        )

        return {
            **result,
            "digit": digit,
            "confidence": confidence,
            "needs_review": confidence < 0.90
        }

    def predict(self, image_path):

        return self.recognize_digit(image_path)

    def close(self):

        if self.engine is not None:

            close_method = getattr(
                self.engine,
                "close",
                None
            )

            try:

                if callable(close_method):
                    close_method()

            finally:

                self.engine = None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
