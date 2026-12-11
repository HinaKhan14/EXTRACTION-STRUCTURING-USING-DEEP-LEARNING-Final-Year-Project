
from pathlib import Path
import sys
import traceback

from services.image_preprocessor import (
    ImagePreprocessor
)

from services.table_detector import (
    TableDetector
)


BASE_DIR = Path(__file__).resolve().parent


if len(sys.argv) > 1:

    image_path = Path(
        sys.argv[1]
    )

else:

    image_path = (
        BASE_DIR
        / "sample_images"
        / "camera_table.jpg"
    )


try:

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    print("\n" + "=" * 50)
    print("ADVANCED IMAGE PREPROCESSING")
    print("=" * 50)

    preprocessor = ImagePreprocessor(
        output_dir=(
            BASE_DIR
            / "preprocessing_results"
        )
    )

    result = preprocessor.process(
        image_path=image_path,
        perspective=True,
        deskew=True,
        enhance=True
    )

    print("\nPreprocessing Results:")

    print(
        "Document detected:",
        result["document_detected"]
    )

    print(
        "Rotation angle:",
        result["rotation_angle"]
    )

    print(
        "Image width:",
        result["width"]
    )

    print(
        "Image height:",
        result["height"]
    )

    print(
        "Processed image:",
        result["processed_image"]
    )

    print("\n" + "=" * 50)
    print("TESTING TABLE DETECTION")
    print("=" * 50)

    detector = TableDetector(
        output_dir=(
            BASE_DIR
            / "preprocessing_results"
            / "table_detection"
        )
    )

    detection_result = detector.process(
        result["processed_image"]
    )

    print(
        "Detected rows:",
        detection_result["total_rows"]
    )

    print(
        "Detected columns:",
        detection_result["total_columns"]
    )

    print(
        "Detected cells:",
        detection_result["total_cells"]
    )

    print(
        "Detection image:",
        detection_result["result_image"]
    )

    if detection_result["total_cells"] == 0:

        raise ValueError(
            "No table cells detected."
        )

    print("\nTEST COMPLETED SUCCESSFULLY")

except Exception as error:

    print(
        "\nTest failed:",
        error
    )

    traceback.print_exc()

    sys.exit(1)
