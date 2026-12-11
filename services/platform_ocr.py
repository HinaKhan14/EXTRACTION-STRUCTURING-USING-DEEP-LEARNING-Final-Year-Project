
from services.platform_service import PlatformService


class PlatformOCRService:

    def __init__(self, language="eng"):

        self.language = language
        self.engine = None

        if PlatformService.is_android():

            from services.android_ocr import (
                AndroidOCRService
            )

            self.engine = AndroidOCRService(
                language=language
            )

        elif PlatformService.is_desktop():

            from services.ocr_service import (
                OCRService
            )

            self.engine = OCRService(
                language=language
            )

        else:

            raise NotImplementedError(
                "OCR is not supported on this platform."
            )

    def recognize_cell(self, image_path):

        if self.engine is None:

            raise RuntimeError(
                "OCR engine is closed."
            )

        result = self.engine.recognize_cell(
            image_path
        )

        return " ".join(str(result).split())

    def extract_table_text(self, cells):

        structured_data = []

        for row in cells:

            row_data = []

            for cell in row:

                try:

                    text = self.recognize_cell(
                        cell["image_path"]
                    )

                    cell["text"] = text
                    cell["ocr_error"] = ""

                except Exception as error:

                    text = ""

                    cell["text"] = ""
                    cell["ocr_error"] = str(error)

                row_data.append(text)

            structured_data.append(row_data)

        return structured_data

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
