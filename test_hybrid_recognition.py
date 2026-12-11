
from pathlib import Path
import sys
import traceback

from services.table_detector import TableDetector
from services.hybrid_recognizer import HybridRecognizer


BASE_DIR = Path(__file__).resolve().parent


image_path = (
    BASE_DIR
    / "sample_images"
    / "handwritten_table.png"
)


try:

    print("\nStarting hybrid recognition...")

    # ======================================
    # DETECT TABLE
    # ======================================

    detector = TableDetector(
        output_dir=(
            BASE_DIR
            / "processed_images"
            / "hybrid_test"
        )
    )

    result = detector.process(
        image_path
    )

    print(
        "\nRows:",
        result["total_rows"]
    )

    print(
        "Columns:",
        result["total_columns"]
    )

    print(
        "Cells:",
        result["total_cells"]
    )

    if result["total_cells"] == 0:

        raise ValueError(
            "No table cells detected."
        )

    if result["total_columns"] < 3:

        raise ValueError(
            "Expected at least 3 columns."
        )

    # ======================================
    # INITIALIZE HYBRID RECOGNIZER
    # ======================================

    recognizer = HybridRecognizer(

        handwritten_columns=[3],

        header_rows=1,

        output_dir=(
            BASE_DIR
            / "digit_segments"
            / "hybrid_test"
        )

    )

    # ======================================
    # EXTRACT TABLE TEXT
    # ======================================

    recognition = recognizer.recognize_table(
        result["cells"]
    )

    data = recognition[
        "structured_data"
    ]

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 50)

    print("HYBRID RECOGNITION COMPLETED")

    print("=" * 50)

    for row in data:

        print(
            " | ".join(
                str(value).ljust(12)
                for value in row
            )
        )

    print("=" * 50)

    print(
        "Tesseract cells:",
        recognition["ocr_count"]
    )

    print(
        "CNN cells:",
        recognition["cnn_count"]
    )

    print(
        "Cells requiring review:",
        recognition["review_count"]
    )

    print(
        "Recognition errors:",
        recognition["error_count"]
    )

    if recognition["review_cells"]:

        print("\nReview these cells:")

        for cell in recognition[
            "review_cells"
        ]:

            print(cell)

    print("\nStructured Data:")

    print(data)

except Exception as error:

    print(
        "\nHybrid recognition failed:",
        error
    )

    traceback.print_exc()

    sys.exit(1)
