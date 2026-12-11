
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]


class ImagePreprocessor:

    def __init__(self, output_dir=None):

        self.output_dir = Path(
            output_dir
            or BASE_DIR / "preprocessing_results"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ======================================
    # SAVE IMAGE
    # ======================================

    def save_image(self, filename, image):

        path = self.output_dir / filename

        success = cv2.imwrite(
            str(path),
            image
        )

        if not success:
            raise IOError(
                f"Unable to save image: {path}"
            )

        return str(path.resolve())

    # ======================================
    # LOAD IMAGE
    # ======================================

    def load_image(self, image_path):

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            raise ValueError(
                "Unable to read selected image."
            )

        return image

    # ======================================
    # RESIZE LARGE IMAGES
    # ======================================

    def resize_image(self, image, max_size=2200):

        height, width = image.shape[:2]

        largest_dimension = max(
            height,
            width
        )

        if largest_dimension <= max_size:
            return image.copy()

        scale = max_size / largest_dimension

        new_width = int(width * scale)
        new_height = int(height * scale)

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    # ======================================
    # ORDER DOCUMENT CORNERS
    # ======================================

    def order_points(self, points):

        points = np.asarray(
            points,
            dtype=np.float32
        ).reshape(4, 2)

        center = points.mean(axis=0)

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        ordered = points[
            np.argsort(angles)
        ]

        start = np.argmin(
            ordered.sum(axis=1)
        )

        return np.roll(
            ordered,
            -start,
            axis=0
        )

    # ======================================
    # DETECT DOCUMENT BOUNDARY
    # ======================================

    def detect_document(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        edges = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel
        )

        self.save_image(
            "03_document_edges.png",
            edges
        )

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        image_area = (
            image.shape[0]
            * image.shape[1]
        )

        for contour in contours[:15]:

            area = cv2.contourArea(
                contour
            )

            if area < image_area * 0.25:
                continue

            perimeter = cv2.arcLength(
                contour,
                True
            )

            approximation = cv2.approxPolyDP(
                contour,
                0.02 * perimeter,
                True
            )

            if (
                len(approximation) == 4
                and cv2.isContourConvex(
                    approximation
                )
            ):

                return approximation.reshape(
                    4, 2
                )

        return None

    # ======================================
    # PERSPECTIVE TRANSFORMATION
    # ======================================

    def correct_perspective(
        self,
        image,
        points
    ):

        rect = self.order_points(
            points
        )

        tl, tr, br, bl = rect

        width_a = np.linalg.norm(
            br - bl
        )

        width_b = np.linalg.norm(
            tr - tl
        )

        max_width = int(
            max(width_a, width_b)
        )

        height_a = np.linalg.norm(
            tr - br
        )

        height_b = np.linalg.norm(
            tl - bl
        )

        max_height = int(
            max(height_a, height_b)
        )

        if max_width < 50 or max_height < 50:
            return image.copy()

        destination = np.array(
            [
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1]
            ],
            dtype=np.float32
        )

        matrix = cv2.getPerspectiveTransform(
            rect,
            destination
        )

        corrected = cv2.warpPerspective(
            image,
            matrix,
            (max_width, max_height),
            borderMode=cv2.BORDER_REPLICATE
        )

        # Add margin to protect outer table lines

        corrected = cv2.copyMakeBorder(
            corrected,
            15,
            15,
            15,
            15,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255)
        )

        return corrected

    # ======================================
    # DESKEW IMAGE
    # ======================================

    
    # ======================================
    # DESKEW IMAGE
    # ======================================

    def deskew_image(self, image):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            50,
            150
        )

        height, width = gray.shape

        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=80,
            minLineLength=max(
                40,
                width // 5
            ),
            maxLineGap=20
        )

        # Check whether any lines were detected

        if lines is None or len(lines) == 0:

            print(
                "[Deskew] No lines detected",
                flush=True
            )

            return image.copy(), 0.0

        # Normalize OpenCV output shape

        lines = np.asarray(lines).reshape(-1, 4)

        print(
            "[Deskew] Detected lines:",
            len(lines),
            flush=True
        )

        angles = []

        for line in lines:

            x1, y1, x2, y2 = map(int, line)

            angle = np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1
                )
            )

            angle = (
                (angle + 90) % 180
            ) - 90

            # Use approximately horizontal lines

            if abs(angle) <= 20:

                angles.append(angle)

        # Ensure enough valid lines exist

        if len(angles) < 2:

            print(
                "[Deskew] Not enough horizontal lines",
                flush=True
            )

            return image.copy(), 0.0

        angle = float(
            np.median(angles)
        )

        print(
            "[Deskew] Estimated angle:",
            round(angle, 2),
            flush=True
        )

        # Skip unnecessary rotation

        if abs(angle) < 0.3:

            print(
                "[Deskew] Image is already straight",
                flush=True
            )

            return image.copy(), 0.0

        center = (
            width / 2,
            height / 2
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        cosine = abs(matrix[0, 0])
        sine = abs(matrix[0, 1])

        new_width = int(
            np.ceil(
                height * sine
                + width * cosine
            )
        )

        new_height = int(
            np.ceil(
                height * cosine
                + width * sine
            )
        )

        matrix[0, 2] += (
            new_width / 2 - center[0]
        )

        matrix[1, 2] += (
            new_height / 2 - center[1]
        )

        rotated = cv2.warpAffine(
            image,
            matrix,
            (new_width, new_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )

        print(
            "[Deskew] Rotation completed",
            flush=True
        )

        return rotated, angle

    # ======================================
    # REMOVE SHADOWS
    # ======================================

    def remove_shadows(self, gray):

        kernel_size = max(
            15,
            min(gray.shape) // 30
        )

        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel_size = min(
            kernel_size,
            101
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_size, kernel_size)
        )

        background = cv2.morphologyEx(
            gray,
            cv2.MORPH_CLOSE,
            kernel
        )

        background = cv2.GaussianBlur(
            background,
            (kernel_size, kernel_size),
            0
        )

        background = np.maximum(
            background,
            1
        )

        normalized = cv2.divide(
            gray,
            background,
            scale=255
        )

        return normalized

    # ======================================
    # ENHANCE CONTRAST
    # ======================================

    def enhance_contrast(self, gray):

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        return clahe.apply(gray)

    # ======================================
    # REMOVE NOISE
    # ======================================

    def remove_noise(self, gray):

        return cv2.medianBlur(
            gray,
            3
        )

    # ======================================
    # ADAPTIVE THRESHOLDING
    # ======================================

    def adaptive_threshold(self, gray):

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            10
        )

        return binary

    # ======================================
    # COMPLETE PREPROCESSING PIPELINE
    # ======================================

    def process(
        self,
        image_path,
        perspective=True,
        deskew=True,
        enhance=True
    ):

        print(
            "[Preprocessing] Started",
            flush=True
        )

        # Load original image

        original = self.load_image(
            image_path
        )

        original_path = self.save_image(
            "01_original.png",
            original
        )

        # Resize

        resized = self.resize_image(
            original
        )

        self.save_image(
            "02_resized.png",
            resized
        )

        working_image = resized.copy()

        document_detected = False
        rotation_angle = 0.0

        # Perspective correction

        if perspective:

            points = self.detect_document(
                working_image
            )

            if points is not None:

                document_detected = True

                boundary_image = (
                    working_image.copy()
                )

                cv2.polylines(
                    boundary_image,
                    [
                        points.astype(
                            np.int32
                        )
                    ],
                    True,
                    (0, 255, 0),
                    4
                )

                self.save_image(
                    "04_document_boundary.png",
                    boundary_image
                )

                working_image = (
                    self.correct_perspective(
                        working_image,
                        points
                    )
                )

        self.save_image(
            "05_perspective_corrected.png",
            working_image
        )

        # Rotation correction

        if deskew:

            working_image, rotation_angle = (
                self.deskew_image(
                    working_image
                )
            )

        corrected_path = self.save_image(
            "06_deskewed.png",
            working_image
        )

        # Grayscale

        gray = cv2.cvtColor(
            working_image,
            cv2.COLOR_BGR2GRAY
        )

        self.save_image(
            "07_grayscale.png",
            gray
        )

        # Shadow removal and contrast

        if enhance:

            shadow_free = (
                self.remove_shadows(gray)
            )

            contrast = (
                self.enhance_contrast(
                    shadow_free
                )
            )

        else:

            shadow_free = gray.copy()
            contrast = gray.copy()

        self.save_image(
            "08_shadow_removed.png",
            shadow_free
        )

        self.save_image(
            "09_contrast_enhanced.png",
            contrast
        )

        # Noise reduction

        filtered = self.remove_noise(
            contrast
        )

        enhanced_path = self.save_image(
            "10_noise_removed.png",
            filtered
        )

        # Binary image

        binary = self.adaptive_threshold(
            filtered
        )

        binary_path = self.save_image(
            "11_binary.png",
            binary
        )

        # Enhanced grayscale image for detector

        final_image = cv2.cvtColor(
            filtered,
            cv2.COLOR_GRAY2BGR
        )

        final_path = self.save_image(
            "12_final_processed.png",
            final_image
        )

        print(
            "[Preprocessing] Document detected:",
            document_detected,
            flush=True
        )

        print(
            "[Preprocessing] Rotation angle:",
            round(rotation_angle, 2),
            flush=True
        )

        print(
            "[Preprocessing] Completed",
            flush=True
        )

        return {
            "original_image": original_path,
            "corrected_image": corrected_path,
            "enhanced_image": enhanced_path,
            "binary_image": binary_path,
            "processed_image": final_path,
            "document_detected": document_detected,
            "rotation_angle": rotation_angle,
            "width": final_image.shape[1],
            "height": final_image.shape[0],
            "output_dir": str(
                self.output_dir.resolve()
            )
        }
