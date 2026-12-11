
from pathlib import Path

from services.platform_ocr import PlatformOCRService
from services.number_recognizer import NumberRecognizer

class HybridRecognizer:


    def __init__(
        self,
        handwritten_columns=None,
        header_rows=1,
        output_dir=None
    ):

        self.handwritten_columns = set(
            handwritten_columns or []
        )

        self.header_rows = header_rows

        self.output_dir = output_dir

        self.ocr = PlatformOCRService(language="eng")

        self.number_recognizer = None

        # Load CNN only when required

        if self.handwritten_columns:

            from services.number_recognizer import (
                NumberRecognizer
            )

            self.number_recognizer = (
                NumberRecognizer(
                    output_dir=output_dir
                )
            )

    def close(self):

        for value in vars(self).values():

            if isinstance(value, PlatformOCRService):

                value.close()

            elif isinstance(value, NumberRecognizer):

                value.close()

    def __enter__(self):

     return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()

    # ======================================
    # DETERMINE RECOGNITION ENGINE
    # ======================================

    def get_engine(self, row, column):

        # Headers always use Tesseract

        if row <= self.header_rows:

            return "ocr"

        if column in self.handwritten_columns:

            return "cnn"

        return "ocr"


    # ======================================
    # RECOGNIZE COMPLETE TABLE
    # ======================================

    def recognize_table(self, cells):

        structured_data = []

        review_cells = []

        error_count = 0

        ocr_count = 0

        cnn_count = 0

        for row_index, row in enumerate(
            cells,
            start=1
        ):

            extracted_row = []

            for col_index, cell in enumerate(
                row,
                start=1
            ):

                image_path = cell["image_path"]

                engine = self.get_engine(
                    row_index,
                    col_index
                )

                text = ""

                confidence = None

                needs_review = False

                error_message = None

                try:

                    if engine == "cnn":

                        cnn_count += 1

                        result = (
                            self.number_recognizer
                            .recognize_number(
                                image_path
                            )
                        )

                        text = result["number"]

                        confidence = result[
                            "confidence"
                        ]

                        needs_review = result[
                            "needs_review"
                        ]

                    else:

                        ocr_count += 1

                        text = (
                            self.ocr.recognize_cell(
                                image_path
                            )
                        )

                        if not text.strip():

                            needs_review = True

                except Exception as error:

                    error_count += 1

                    needs_review = True

                    error_message = str(error)

                    print(
                        f"[Hybrid] Error: "
                        f"{error_message}",
                        flush=True
                    )

                # Save recognition metadata

                cell["text"] = text

                cell["engine"] = engine

                cell["confidence"] = confidence

                cell["needs_review"] = (
                    needs_review
                )

                cell["recognition_error"] = (
                    error_message
                )

                if needs_review:

                    review_cells.append({

                        "row": row_index,

                        "column": col_index,

                        "text": text,

                        "engine": engine,

                        "confidence": confidence,

                        "error": error_message

                    })

                extracted_row.append(text)

                print(
                    f"[{engine.upper()}] "
                    f"Row {row_index}, "
                    f"Column {col_index}: "
                    f"{text}",
                    flush=True
                )

            structured_data.append(
                extracted_row
            )

        return {

            "structured_data": structured_data,

            "review_cells": review_cells,

            "review_count": len(review_cells),

            "error_count": error_count,

            "ocr_count": ocr_count,

            "cnn_count": cnn_count

        }
