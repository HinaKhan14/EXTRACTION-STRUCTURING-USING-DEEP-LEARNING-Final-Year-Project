
from pathlib import Path

import sys
import traceback

from services.table_detector import TableDetector

from services.image_preprocessor import ImagePreprocessor


BASE_DIR = Path(__file__).resolve().parent


def main():

    arguments = sys.argv[1:]

    use_preprocessing = "--preprocess" in arguments

    image_arguments = [

        argument

        for argument in arguments

        if not argument.startswith("--")

    ]

    if image_arguments:

        image_path = Path(
            image_arguments[0]
        ).resolve()

    else:

        image_path = (

            BASE_DIR

            / "sample_images"

            / "table.png"

        )

    if not image_path.is_file():

        raise FileNotFoundError(

            f"Image not found: {image_path}"

        )

    output_dir = (

        BASE_DIR

        / "processed_images"

        / image_path.stem

    )

    print("\n" + "=" * 55)

    print("TABLESCAN - IMPROVED TABLE DETECTION")

    print("=" * 55)

    print(
        "Input image:",
        image_path
    )

    print(
        "Advanced preprocessing:",
        use_preprocessing
    )

    working_image = image_path

    # ======================================
    # OPTIONAL ADVANCED PREPROCESSING
    # ======================================

    if use_preprocessing:

        preprocessor = ImagePreprocessor(

            output_dir=(
                output_dir / "preprocessing"
            )

        )

        preprocessing_result = (
            preprocessor.process(

                image_path=image_path,

                perspective=True,

                deskew=True,

                enhance=True

            )
        )

        working_image = Path(

            preprocessing_result["processed_image"]

        )

        print(

            "Enhanced image:",

            working_image

        )

    # ======================================
    # TABLE DETECTION
    # ======================================

    detector = TableDetector(

        output_dir=(
            output_dir / "table_detection"
        )

    )

    result = detector.process(
        working_image
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 55)

    print("DETECTION RESULTS")

    print("=" * 55)

    print(

        "Threshold method:",

        result["threshold_method"]

    )

    print(

        "Detected rows:",

        result["total_rows"]

    )

    print(

        "Detected columns:",

        result["total_columns"]

    )

    print(

        "Detected cells:",

        result["total_cells"]

    )

    print(

        "Grid intersection ratio:",

        f'{result["intersection_ratio"]:.2%}'

    )

    print(

        "Detection score:",

        round(result["detection_score"], 2)

    )

    print(

        "Result image:",

        result["result_image"]

    )

    print(

        "Intersection image:",

        result["intersections_image"]

    )

    print(

        "Table region image:",

        result["table_region_image"]

    )

    print("\nEXTRACTED CELLS")

    for row in result["cells"]:

        for cell in row:

            print(

                f'Row {cell["row"]}, '

                f'Column {cell["column"]}: '

                f'{Path(cell["image_path"]).name}'

            )

    # Validate rectangular table structure

    expected_cells = (

        result["total_rows"]

        * result["total_columns"]

    )

    if result["total_cells"] != expected_cells:

        raise ValueError(

            "Detected table structure is inconsistent."

        )

    # Known dimensions of the original sample

    if image_path.name == "table.png":

        assert result["total_rows"] == 5, (
            "Expected 5 rows."
        )

        assert result["total_columns"] == 3, (
            "Expected 3 columns."
        )

        assert result["total_cells"] == 15, (
            "Expected 15 cells."
        )

    print("\nTEST COMPLETED SUCCESSFULLY")

    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(

            "\nTEST FAILED:",

            error

        )

        traceback.print_exc()

        sys.exit(1)
