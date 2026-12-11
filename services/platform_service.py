
from pathlib import Path

from kivy.utils import platform


BASE_DIR = Path(__file__).resolve().parents[1]


class PlatformService:

    @staticmethod
    def get_platform():

        return platform

    @staticmethod
    def is_android():

        return platform == "android"

    @staticmethod
    def is_ios():

        return platform == "ios"

    @staticmethod
    def is_desktop():

        return platform in (
            "win",
            "linux",
            "macosx"
        )

    @classmethod
    def get_ocr_engine(cls):

        if cls.is_android():
            return "Native Android Tesseract"

        if cls.is_ios():
            return "Not implemented"

        return "PyTesseract"

    @classmethod
    def get_cnn_engine(cls):

        if cls.is_android():
            return "Native Android LiteRT"

        if cls.is_ios():
            return "Not implemented"

        return "TensorFlow Keras"

    @classmethod
    def get_model_path(cls):

        if cls.is_android():

            return (
                BASE_DIR /
                "models" /
                "mnist_cnn.tflite"
            )

        if cls.is_ios():

            raise NotImplementedError(
                "iOS CNN integration is pending."
            )

        return (
            BASE_DIR /
            "models" /
            "mnist_cnn.keras"
        )

    @classmethod
    def validate_model(cls):

        model_path = cls.get_model_path()

        if not model_path.is_file():

            raise FileNotFoundError(
                f"CNN model not found: {model_path}"
            )

        return model_path

    @classmethod
    def get_information(cls):

        return {
            "platform": cls.get_platform(),
            "is_android": cls.is_android(),
            "is_ios": cls.is_ios(),
            "is_desktop": cls.is_desktop(),
            "ocr_engine": cls.get_ocr_engine(),
            "cnn_engine": cls.get_cnn_engine(),
            "model_path": (
                None if cls.is_ios()
                else str(cls.get_model_path())
            )
        }
