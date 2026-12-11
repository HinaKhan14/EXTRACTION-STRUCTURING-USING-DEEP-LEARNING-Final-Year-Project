
from pathlib import Path
import sys
import traceback

import cv2

from services.digit_recognizer import (
    DigitRecognizer
)


BASE_DIR = Path(__file__).resolve().parent

if len(sys.argv) > 1:

    image_path = Path(sys.argv[1])

else:

    image_path = (
        BASE_DIR
        / "sample_images"
        / "digit.png"
    )


try:

    print("\nLoading handwritten digit...")

    print("Image:", image_path)

    recognizer = DigitRecognizer()

    result = recognizer.predict_digit(
        image_path
    )

    print("\n" + "=" * 40)

    print(
        "Predicted Digit:",
        result["digit"]
    )

    print(
        f"Confidence: "
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        "Needs Review:",
        result["needs_review"]
    )

    print("=" * 40)

    output_dir = (
        BASE_DIR / "training_results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "processed_digit.png"
    )

    enlarged = cv2.resize(

        result["processed_image"],

        (280, 280),

        interpolation=cv2.INTER_NEAREST

    )

    cv2.imwrite(
        str(output_path),
        enlarged
    )

    print(
        "\nProcessed image saved:",
        output_path
    )

except Exception as error:

    print("\nRecognition failed:", error)

    traceback.print_exc()

    sys.exit(1)
