
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from services.platform_cnn import PlatformCNNService


BASE_DIR = Path(__file__).resolve().parents[1]


class NumberRecognizer:

    def __init__(self, output_dir=None):

        if output_dir is None:

            output_dir = BASE_DIR / "digit_segments"

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.recognizer = PlatformCNNService()

        print(
            "[CNN] Number recognizer initialized",
            flush=True
        )

    def close(self):

        self.recognizer.close()
    # ======================================
    # SAVE IMAGE
    # ======================================

    def save_image(self, path, image):

        if not cv2.imwrite(str(path), image):

            raise IOError(
                f"Unable to save image: {path}"
            )

        return str(path)


    # ======================================
    # PREPROCESS NUMBER IMAGE
    # ======================================

    def preprocess_number(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:

            raise ValueError(
                f"Unable to read image: {image_path}"
            )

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

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        # Convert to binary image

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

        # Determine background polarity

        border_pixels = np.concatenate([
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1]
        ])

        # White digits on black background

        if np.mean(border_pixels) > 127:

            binary = cv2.bitwise_not(binary)

        return binary


    # ======================================
    # SEGMENT INDIVIDUAL DIGITS
    # ======================================

    def segment_digits(self, image_path):

        binary = self.preprocess_number(
            image_path
        )

        run_dir = (
            self.output_dir / uuid4().hex
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.save_image(
            run_dir / "01_binary.png",
            binary
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        for contour in contours:

            x, y, width, height = (
                cv2.boundingRect(contour)
            )

            area = cv2.contourArea(contour)

            if area < 8:
                continue

            if width < 2 or height < 8:
                continue

            candidates.append(
                (x, y, width, height)
            )

        if not candidates:

            raise ValueError(
                "No digit regions detected."
            )

        # Remove small noise regions

        max_height = max(
            box[3] for box in candidates
        )

        bounding_boxes = [
            box
            for box in candidates
            if box[3] >= max_height * 0.35
        ]

        # Sort digits from left to right

        bounding_boxes.sort(
            key=lambda box: box[0]
        )

        debug_image = cv2.cvtColor(
            binary,
            cv2.COLOR_GRAY2BGR
        )

        digit_paths = []

        for index, box in enumerate(
            bounding_boxes
        ):

            x, y, width, height = box

            digit = binary[
                y:y + height,
                x:x + width
            ]

            # Add black padding

            digit = cv2.copyMakeBorder(
                digit,
                10,
                10,
                10,
                10,
                cv2.BORDER_CONSTANT,
                value=0
            )

            digit_path = (
                run_dir
                / f"digit_{index + 1}.png"
            )

            self.save_image(
                digit_path,
                digit
            )

            digit_paths.append(
                str(digit_path)
            )

            cv2.rectangle(
                debug_image,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2
            )

            cv2.putText(
                debug_image,
                str(index + 1),
                (x, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        debug_path = (
            run_dir / "02_segmented_digits.png"
        )

        self.save_image(
            debug_path,
            debug_image
        )

        print(
            f"[CNN] Detected "
            f"{len(digit_paths)} digit regions",
            flush=True
        )

        return {
            "digit_paths": digit_paths,
            "debug_image": str(debug_path),
            "output_dir": str(run_dir)
        }


    # ======================================
    # RECOGNIZE COMPLETE NUMBER
    # ======================================

    def recognize_number(self, image_path):

        segmentation = self.segment_digits(
            image_path
        )

        recognized_digits = []

        confidence_scores = []

        predictions = []

        for digit_path in segmentation[
            "digit_paths"
        ]:

            result = self.recognizer.predict_digit(
                digit_path
            )

            digit = str(result["digit"])

            confidence = float(
                result["confidence"]
            )

            recognized_digits.append(digit)

            confidence_scores.append(
                confidence
            )

            predictions.append({
                "digit": digit,
                "confidence": confidence,
                "image_path": digit_path
            })

            print(
                f"[CNN] Digit: {digit} | "
                f"Confidence: {confidence:.2%}",
                flush=True
            )

        if not recognized_digits:

            raise ValueError(
                "No digits could be recognized."
            )

        # Combine all digits

        number = "".join(
            recognized_digits
        )

        average_confidence = float(
            np.mean(confidence_scores)
        )

        minimum_confidence = float(
            np.min(confidence_scores)
        )

        return {

            "number": number,

            "digit_count": len(
                recognized_digits
            ),

            "confidence": average_confidence,

            "minimum_confidence": minimum_confidence,

            "needs_review": (
                minimum_confidence < 0.90
            ),

            "predictions": predictions,

            "debug_image": segmentation[
                "debug_image"
            ],

            "output_dir": segmentation[
                "output_dir"
            ]
        }
