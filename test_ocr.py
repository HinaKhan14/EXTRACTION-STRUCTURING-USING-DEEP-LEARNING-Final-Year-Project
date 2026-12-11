
from pathlib import Path
import traceback

from services.table_detector import TableDetector
from services.ocr_service import OCRService


BASE_DIR = Path(__file__).resolve().parent

image_path = (
    BASE_DIR
    / "sample_images"
    / "table.png"
)

try:

    print("\nStarting table detection...\n")

    detector = TableDetector(
        output_dir=BASE_DIR / "processed_images"
    )

    result = detector.process(image_path)

    print("\nDetection Completed")

    print("Rows:", result["total_rows"])
    print("Columns:", result["total_columns"])
    print("Cells:", result["total_cells"])

    if result["total_cells"] == 0:
        raise ValueError("No table cells detected.")

    print("\nStarting OCR...\n")

    ocr = OCRService(language="eng")

    structured_data = ocr.extract_table_text(
        result["cells"]
    )

    print("\nOCR Completed")
    print("=" * 45)

    for row in structured_data:

        print(
            " | ".join(
                str(value).ljust(12)
                for value in row
            )
        )

    print("=" * 45)

    print("\nStructured Data:")

    print(structured_data)

except Exception as error:

    print("\nError:", error)

    traceback.print_exc()
