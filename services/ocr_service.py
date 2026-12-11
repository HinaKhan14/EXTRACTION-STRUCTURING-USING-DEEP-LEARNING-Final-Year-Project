
from pathlib import Path

import cv2
import pytesseract


class OCRService:

    def __init__(self, language="eng"):

        self.language = language

    # ======================================
    # PREPROCESS CELL IMAGE
    # ======================================

    def preprocess_cell(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unable to read cell: {image_path}"
            )

        # Convert image to grayscale
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Enlarge small cell images
        if gray.shape[0] < 100:

            scale = 100 / gray.shape[0]

            gray = cv2.resize(
                gray,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        # Remove minor image noise
        gray = cv2.medianBlur(gray, 3)

        # Convert to black text on white background
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Add white padding around text
        binary = cv2.copyMakeBorder(
            binary,
            15,
            15,
            15,
            15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        return binary

    # ======================================
    # RECOGNIZE TEXT FROM ONE CELL
    # ======================================

    def recognize_cell(self, image_path):

        processed = self.preprocess_cell(
            image_path
        )

        config = "--oem 3 --psm 7"

        text = pytesseract.image_to_string(
            processed,
            lang=self.language,
            config=config,
            timeout=15
        )

        # Remove unnecessary spaces and line breaks
        text = " ".join(text.split())

        return text

    # ======================================
    # RECOGNIZE COMPLETE TABLE
    # ======================================

    def extract_table_text(self, cells):

        structured_data = []

        for row_index, row in enumerate(cells):

            extracted_row = []

            for col_index, cell in enumerate(row):

                image_path = cell["image_path"]

                try:

                    text = self.recognize_cell(
                        image_path
                    )

                    cell["text"] = text

                    print(
                        f"[OCR] Row {row_index + 1}, "
                        f"Column {col_index + 1}: "
                        f"{text}",
                        flush=True
                    )

                except Exception as error:

                    cell["text"] = ""
                    cell["ocr_error"] = str(error)

                    print(
                        f"[OCR] Error in row "
                        f"{row_index + 1}, "
                        f"column {col_index + 1}: "
                        f"{error}",
                        flush=True
                    )

                extracted_row.append(
                    cell["text"]
                )

            structured_data.append(
                extracted_row
            )

        return structured_data
