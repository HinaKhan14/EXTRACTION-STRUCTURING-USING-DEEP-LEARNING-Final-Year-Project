
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]


class TableDetector:

    def __init__(self, output_dir=None):

        self.output_dir = Path(
            output_dir or BASE_DIR / "processed_images"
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

        if not cv2.imwrite(str(path), image):

            raise IOError(
                f"Unable to save image: {path}"
            )

        return str(path.resolve())


    # ======================================
    # LOAD AND PREPROCESS IMAGE
    # ======================================

    def preprocess_image(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:

            raise ValueError(
                "Unable to read selected image."
            )

        height, width = image.shape[:2]

        if min(height, width) < 40:

            raise ValueError(
                "Image is too small for table detection."
            )

        # Limit very large images

        max_size = 2400

        if max(height, width) > max_size:

            scale = max_size / max(height, width)

            image = cv2.resize(

                image,

                (
                    max(1, int(width * scale)),
                    max(1, int(height * scale))
                ),

                interpolation=cv2.INTER_AREA

            )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        filtered = cv2.medianBlur(
            gray,
            3
        )

        self.save_image(
            "01_original.png",
            image
        )

        self.save_image(
            "02_grayscale.png",
            gray
        )

        self.save_image(
            "03_filtered.png",
            filtered
        )

        return image, filtered


    # ======================================
    # MULTIPLE THRESHOLDING METHODS
    # ======================================

    def create_binary_images(self, gray):

        # Method 1: Otsu thresholding

        _, otsu = cv2.threshold(

            gray,

            0,

            255,

            cv2.THRESH_BINARY_INV
            + cv2.THRESH_OTSU

        )

        # Method 2: Adaptive Gaussian

        gaussian = cv2.adaptiveThreshold(

            gray,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            cv2.THRESH_BINARY_INV,

            31,

            10

        )

        # Method 3: Adaptive Mean

        mean = cv2.adaptiveThreshold(

            gray,

            255,

            cv2.ADAPTIVE_THRESH_MEAN_C,

            cv2.THRESH_BINARY_INV,

            31,

            12

        )

        return {

            "otsu": otsu,

            "adaptive_gaussian": gaussian,

            "adaptive_mean": mean

        }


    # ======================================
    # DETECT HORIZONTAL AND VERTICAL LINES
    # ======================================

    def detect_table_lines(self, binary, divisor=30):

        height, width = binary.shape

        horizontal_length = max(
            15,
            width // divisor
        )

        vertical_length = max(
            15,
            height // divisor
        )

        # Repair small horizontal gaps

        horizontal_repaired = cv2.morphologyEx(

            binary,

            cv2.MORPH_CLOSE,

            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (7, 1)
            )

        )

        # Repair small vertical gaps

        vertical_repaired = cv2.morphologyEx(

            binary,

            cv2.MORPH_CLOSE,

            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (1, 7)
            )

        )

        horizontal_kernel = (
            cv2.getStructuringElement(

                cv2.MORPH_RECT,

                (horizontal_length, 1)

            )
        )

        vertical_kernel = (
            cv2.getStructuringElement(

                cv2.MORPH_RECT,

                (1, vertical_length)

            )
        )

        horizontal = cv2.morphologyEx(

            horizontal_repaired,

            cv2.MORPH_OPEN,

            horizontal_kernel

        )

        vertical = cv2.morphologyEx(

            vertical_repaired,

            cv2.MORPH_OPEN,

            vertical_kernel

        )

        horizontal = cv2.morphologyEx(

            horizontal,

            cv2.MORPH_CLOSE,

            np.ones((1, 15), np.uint8)

        )

        vertical = cv2.morphologyEx(

            vertical,

            cv2.MORPH_CLOSE,

            np.ones((15, 1), np.uint8)

        )

        grid = cv2.bitwise_or(
            horizontal,
            vertical
        )

        return horizontal, vertical, grid


    # ======================================
    # FIND POSSIBLE TABLE REGIONS
    # ======================================

    def find_table_regions(self, grid):

        height, width = grid.shape

        connected_grid = cv2.dilate(

            grid,

            np.ones((5, 5), np.uint8),

            iterations=1

        )

        contours, _ = cv2.findContours(

            connected_grid,

            cv2.RETR_EXTERNAL,

            cv2.CHAIN_APPROX_SIMPLE

        )

        regions = []

        for contour in contours:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if w < 60 or h < 40:

                continue

            if w * h < width * height * 0.005:

                continue

            padding = 5

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)

            x2 = min(
                width,
                x + w + padding
            )

            y2 = min(
                height,
                y + h + padding
            )

            regions.append(

                (
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1
                )

            )

        regions.sort(

            key=lambda region:
            region[2] * region[3],

            reverse=True

        )

        # Include the complete image as fallback

        full_region = (
            0,
            0,
            width,
            height
        )

        if full_region not in regions:

            regions.append(full_region)

        return regions[:10]


    # ======================================
    # GROUP NEARBY LINE POSITIONS
    # ======================================

    def group_line_positions(
        self,
        positions,
        projection,
        max_gap=3
    ):

        if len(positions) == 0:

            return []

        groups = np.split(

            positions,

            np.where(
                np.diff(positions) > max_gap
            )[0] + 1

        )

        centers = []

        for group in groups:

            if len(group) == 0:

                continue

            weights = projection[group]

            if weights.sum() > 0:

                center = int(

                    round(

                        np.average(
                            group,
                            weights=weights
                        )

                    )

                )

            else:

                center = int(
                    np.median(group)
                )

            centers.append(center)

        return sorted(centers)


    # ======================================
    # FIND LINE COORDINATES
    # ======================================

    def find_line_positions(
        self,
        mask,
        horizontal=True,
        coverage=0.45
    ):

        height, width = mask.shape

        if horizontal:

            projection = np.count_nonzero(

                mask,

                axis=1

            )

            threshold = max(
                10,
                width * coverage
            )

        else:

            projection = np.count_nonzero(

                mask,

                axis=0

            )

            threshold = max(
                10,
                height * coverage
            )

        positions = np.where(

            projection >= threshold

        )[0]

        return self.group_line_positions(

            positions,

            projection

        )


    # ======================================
    # REMOVE VERY CLOSE DUPLICATE LINES
    # ======================================

    def merge_close_lines(
        self,
        lines,
        minimum_distance=8
    ):

        if not lines:

            return []

        groups = [[lines[0]]]

        for position in lines[1:]:

            if (
                position - groups[-1][-1]
                < minimum_distance
            ):

                groups[-1].append(position)

            else:

                groups.append([position])

        return [

            int(np.median(group))

            for group in groups

        ]


    # ======================================
    # VALIDATE GRID INTERSECTIONS
    # ======================================

    def validate_intersections(

        self,
        horizontal,
        vertical,
        x_lines,
        y_lines

    ):

        height, width = horizontal.shape

        valid = 0

        total = len(x_lines) * len(y_lines)

        radius = 6

        if total == 0:

            return 0.0

        for y in y_lines:

            for x in x_lines:

                x1 = max(0, x - radius)
                y1 = max(0, y - radius)

                x2 = min(
                    width,
                    x + radius + 1
                )

                y2 = min(
                    height,
                    y + radius + 1
                )

                horizontal_patch = (
                    horizontal[y1:y2, x1:x2]
                )

                vertical_patch = (
                    vertical[y1:y2, x1:x2]
                )

                has_horizontal = (
                    np.count_nonzero(
                        horizontal_patch
                    ) > 0
                )

                has_vertical = (
                    np.count_nonzero(
                        vertical_patch
                    ) > 0
                )

                if has_horizontal and has_vertical:

                    valid += 1

        return valid / total


    # ======================================
    # CHECK CELL DIMENSIONS
    # ======================================

    def validate_cell_sizes(
        self,
        x_lines,
        y_lines
    ):

        if len(x_lines) < 2:

            return False

        if len(y_lines) < 2:

            return False

        widths = np.diff(x_lines)

        heights = np.diff(y_lines)

        if np.any(widths < 15):

            return False

        if np.any(heights < 12):

            return False

        total_cells = (

            (len(x_lines) - 1)

            * (len(y_lines) - 1)

        )

        # Prevent excessive false detections

        if total_cells > 2500:

            return False

        return True


    # ======================================
    # EVALUATE TABLE REGION
    # ======================================

    def evaluate_region(

        self,
        horizontal,
        vertical,
        region

    ):

        x, y, w, h = region

        horizontal_roi = (
            horizontal[y:y+h, x:x+w]
        )

        vertical_roi = (
            vertical[y:y+h, x:x+w]
        )

        best_candidate = None

        # Try multiple line coverage thresholds

        for coverage in (0.65, 0.45, 0.30):

            y_lines = self.find_line_positions(

                horizontal_roi,

                horizontal=True,

                coverage=coverage

            )

            x_lines = self.find_line_positions(

                vertical_roi,

                horizontal=False,

                coverage=coverage

            )

            x_lines = self.merge_close_lines(
                x_lines
            )

            y_lines = self.merge_close_lines(
                y_lines
            )

            if not self.validate_cell_sizes(

                x_lines,

                y_lines

            ):

                continue

            rows = len(y_lines) - 1

            columns = len(x_lines) - 1

            cells = rows * columns

            # Ignore isolated rectangular boxes

            if cells < 2:

                continue

            intersection_ratio = (
                self.validate_intersections(

                    horizontal_roi,

                    vertical_roi,

                    x_lines,

                    y_lines

                )
            )

            if intersection_ratio < 0.65:

                continue

            table_width = (
                x_lines[-1] - x_lines[0]
            )

            table_height = (
                y_lines[-1] - y_lines[0]
            )

            area_ratio = (

                table_width * table_height

                / max(1, w * h)

            )

            score = (

                intersection_ratio * 60

                + np.log1p(cells) * 10

                + area_ratio * 15

            )

            candidate = {

                "x_lines": [
                    value + x
                    for value in x_lines
                ],

                "y_lines": [
                    value + y
                    for value in y_lines
                ],

                "rows": rows,

                "columns": columns,

                "cells": cells,

                "intersection_ratio": (
                    intersection_ratio
                ),

                "score": float(score),

                "region": region

            }

            if (

                best_candidate is None

                or candidate["score"]
                > best_candidate["score"]

            ):

                best_candidate = candidate

        return best_candidate


    # ======================================
    # SELECT BEST TABLE DETECTION METHOD
    # ======================================

    def find_best_table(self, gray):

        binary_images = (
            self.create_binary_images(gray)
        )

        best = None

        for method, binary in binary_images.items():

            print(

                f"[DETECTION] Trying {method}",

                flush=True

            )

            # Multiple kernel sizes

            for divisor in (30, 50):

                horizontal, vertical, grid = (

                    self.detect_table_lines(

                        binary,

                        divisor=divisor

                    )

                )

                regions = self.find_table_regions(
                    grid
                )

                for region in regions:

                    candidate = self.evaluate_region(

                        horizontal,

                        vertical,

                        region

                    )

                    if candidate is None:

                        continue

                    candidate.update({

                        "method": method,

                        "kernel_divisor": divisor,

                        "binary": binary,

                        "horizontal": horizontal,

                        "vertical": vertical,

                        "grid": grid

                    })

                    if (

                        best is None

                        or candidate["score"]
                        > best["score"]

                    ):

                        best = candidate

        if best is None:

            raise ValueError(

                "No valid table grid detected. "
                "Use an image with visible table borders "
                "or enable advanced preprocessing."

            )

        print(

            "[DETECTION] Selected method:",

            best["method"],

            flush=True

        )

        print(

            "[DETECTION] Grid intersection ratio:",

            round(best["intersection_ratio"], 3),

            flush=True

        )

        return best


    # ======================================
    # SAVE DETECTION DEBUG IMAGES
    # ======================================

    def save_detection_images(self, candidate):

        self.save_image(

            "04_binary.png",

            candidate["binary"]

        )

        self.save_image(

            "05_horizontal.png",

            candidate["horizontal"]

        )

        self.save_image(

            "06_vertical.png",

            candidate["vertical"]

        )

        self.save_image(

            "07_table_grid.png",

            candidate["grid"]

        )


    # ======================================
    # DETECT AND EXTRACT CELLS
    # ======================================

    def extract_cells(self, image, candidate):

        x_lines = candidate["x_lines"]

        y_lines = candidate["y_lines"]

        horizontal = candidate["horizontal"]

        vertical = candidate["vertical"]

        print(

            "Horizontal lines:",

            y_lines,

            flush=True

        )

        print(

            "Vertical lines:",

            x_lines,

            flush=True

        )

        result_image = image.copy()

        extracted = []

        cell_number = 1

        for row_index in range(
            len(y_lines) - 1
        ):

            extracted_row = []

            for col_index in range(
                len(x_lines) - 1
            ):

                x1 = x_lines[col_index]

                x2 = x_lines[col_index + 1]

                y1 = y_lines[row_index]

                y2 = y_lines[row_index + 1]

                width = x2 - x1

                height = y2 - y1

                padding = max(

                    2,

                    min(
                        8,
                        int(min(width, height) * 0.04)
                    )

                )

                # Estimate actual border thickness

                mid_x = (x1 + x2) // 2

                mid_y = (y1 + y2) // 2

                left = x1 + padding
                right = x2 - padding

                top = y1 + padding
                bottom = y2 - padding

                while (

                    left < x1 + width // 4

                    and vertical[mid_y, left] > 0

                ):

                    left += 1

                while (

                    right > x2 - width // 4

                    and vertical[mid_y, right] > 0

                ):

                    right -= 1

                while (

                    top < y1 + height // 4

                    and horizontal[top, mid_x] > 0

                ):

                    top += 1

                while (

                    bottom > y2 - height // 4

                    and horizontal[bottom, mid_x] > 0

                ):

                    bottom -= 1

                cell_image = image[

                    top:bottom,

                    left:right

                ]

                if cell_image.size == 0:

                    raise ValueError(

                        f"Invalid cell crop at row "
                        f"{row_index + 1}, "
                        f"column {col_index + 1}."

                    )

                filename = (

                    f"cell_{row_index + 1}_"

                    f"{col_index + 1}.png"

                )

                image_path = self.save_image(

                    filename,

                    cell_image

                )

                extracted_row.append({

                    "row": row_index + 1,

                    "column": col_index + 1,

                    "image_path": image_path,

                    "text": "",

                    "bounding_box": {

                        "x": int(x1),

                        "y": int(y1),

                        "width": int(width),

                        "height": int(height)

                    }

                })

                # Draw green cell boundary

                cv2.rectangle(

                    result_image,

                    (left, top),

                    (right - 1, bottom - 1),

                    (0, 255, 0),

                    2

                )

                # Draw cell number

                cv2.putText(

                    result_image,

                    str(cell_number),

                    (
                        x1 + 5,
                        y1 + min(20, height - 3)
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.45,

                    (0, 128, 0),

                    1,

                    cv2.LINE_AA

                )

                cell_number += 1

            extracted.append(extracted_row)

        result_path = self.save_image(

            "08_detected_cells.png",

            result_image

        )

        return extracted, result_path


    # ======================================
    # SAVE INTERSECTION VISUALIZATION
    # ======================================

    def save_intersections(
        self,
        image,
        candidate
    ):

        visualization = image.copy()

        for y in candidate["y_lines"]:

            for x in candidate["x_lines"]:

                cv2.circle(

                    visualization,

                    (x, y),

                    4,

                    (0, 0, 255),

                    -1

                )

        return self.save_image(

            "09_grid_intersections.png",

            visualization

        )


    # ======================================
    # SAVE DETECTED TABLE REGION
    # ======================================

    def save_table_region(
        self,
        image,
        candidate
    ):

        x_lines = candidate["x_lines"]

        y_lines = candidate["y_lines"]

        visualization = image.copy()

        cv2.rectangle(

            visualization,

            (x_lines[0], y_lines[0]),

            (x_lines[-1], y_lines[-1]),

            (255, 0, 0),

            3

        )

        return self.save_image(

            "10_table_region.png",

            visualization

        )


    # ======================================
    # COMPLETE TABLE DETECTION PIPELINE
    # ======================================

    def process(self, image_path):

        print(

            "\n[DETECTION] Improved table detector started",

            flush=True

        )

        # Remove old extracted cells

        for old_cell in self.output_dir.glob(
            "cell_*.png"
        ):

            old_cell.unlink()

        image, gray = self.preprocess_image(
            image_path
        )

        candidate = self.find_best_table(
            gray
        )

        self.save_detection_images(
            candidate
        )

        cells, result_path = self.extract_cells(

            image,

            candidate

        )

        intersections_path = (
            self.save_intersections(

                image,

                candidate

            )
        )

        region_path = self.save_table_region(

            image,

            candidate

        )

        total_rows = len(cells)

        total_columns = max(

            (len(row) for row in cells),

            default=0

        )

        total_cells = sum(

            len(row)

            for row in cells

        )

        if total_cells == 0:

            raise ValueError(
                "No table cells extracted."
            )

        print(

            "[DETECTION] Rows:",

            total_rows,

            flush=True

        )

        print(

            "[DETECTION] Columns:",

            total_columns,

            flush=True

        )

        print(

            "[DETECTION] Cells:",

            total_cells,

            flush=True

        )

        print(

            "[DETECTION] Completed",

            flush=True

        )

        return {

            # Existing application compatibility

            "total_rows": total_rows,

            "total_columns": total_columns,

            "total_cells": total_cells,

            "result_image": result_path,

            "cells": cells,

            # New detection information

            "threshold_method": candidate["method"],

            "kernel_divisor": (
                candidate["kernel_divisor"]
            ),

            "intersection_ratio": float(
                candidate["intersection_ratio"]
            ),

            "detection_score": float(
                candidate["score"]
            ),

            "horizontal_lines": candidate["y_lines"],

            "vertical_lines": candidate["x_lines"],

            "intersections_image": intersections_path,

            "table_region_image": region_path,

            "output_dir": str(
                self.output_dir.resolve()
            )

        }
