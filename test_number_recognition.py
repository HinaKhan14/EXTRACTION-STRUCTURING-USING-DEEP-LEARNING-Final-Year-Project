
from pathlib import Path
import sys
import traceback

from services.number_recognizer import (
    NumberRecognizer
)


BASE_DIR = Path(__file__).resolve().parent


if len(sys.argv) > 1:

    image_path = Path(sys.argv[1])

else:

    image_path = (
        BASE_DIR
        / "sample_images"
        / "number.png"
    )


try:

    print("\nStarting number recognition...")

    print("Image:", image_path)

    recognizer = NumberRecognizer()

    result = recognizer.recognize_number(
        image_path
    )

    print("\n" + "=" * 45)

    print("NUMBER RECOGNITION COMPLETED")

    print("=" * 45)

    print(
        "Recognized Number:",
        result["number"]
    )

    print(
        "Total Digits:",
        result["digit_count"]
    )

    print(
        f"Average Confidence: "
        f"{result['confidence']:.2%}"
    )

    print(
        f"Minimum Confidence: "
        f"{result['minimum_confidence']:.2%}"
    )

    print(
        "Needs Review:",
        result["needs_review"]
    )

    print("\nIndividual Predictions:")

    for index, prediction in enumerate(
        result["predictions"]
    ):

        print(
            f"Digit {index + 1}: "
            f"{prediction['digit']} | "
            f"{prediction['confidence']:.2%}"
        )

    print(
        "\nSegmented image:",
        result["debug_image"]
    )

    print(
        "Output folder:",
        result["output_dir"]
    )

except Exception as error:

    print(
        "\nRecognition failed:",
        error
    )

    traceback.print_exc()

    sys.exit(1)
