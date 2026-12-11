
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "sample_images"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


DATA = [

    ["ID", "Name", "Marks"],

    ["1", "Ali", "85"],

    ["2", "Sara", "92"],

    ["3", "Ahmed", "78"],

    ["4", "Ayesha", "95"]

]


def create_table(
    widths,
    heights,
    border_thickness=2
):

    margin = 25

    width = sum(widths) + margin * 2

    height = sum(heights) + margin * 2

    image = np.full(

        (height, width, 3),

        255,

        dtype=np.uint8

    )

    x_positions = [margin]

    y_positions = [margin]

    for value in widths:

        x_positions.append(

            x_positions[-1] + value

        )

    for value in heights:

        y_positions.append(

            y_positions[-1] + value

        )

    # Header background

    cv2.rectangle(

        image,

        (
            x_positions[0],
            y_positions[0]
        ),

        (
            x_positions[-1],
            y_positions[1]
        ),

        (225, 225, 225),

        -1

    )

    # Horizontal borders

    for y in y_positions:

        cv2.line(

            image,

            (x_positions[0], y),

            (x_positions[-1], y),

            (0, 0, 0),

            border_thickness

        )

    # Vertical borders

    for x in x_positions:

        cv2.line(

            image,

            (x, y_positions[0]),

            (x, y_positions[-1]),

            (0, 0, 0),

            border_thickness

        )

    # Insert text

    for row_index, row in enumerate(DATA):

        for col_index, value in enumerate(row):

            x1 = x_positions[col_index]

            x2 = x_positions[col_index + 1]

            y1 = y_positions[row_index]

            y2 = y_positions[row_index + 1]

            font = cv2.FONT_HERSHEY_SIMPLEX

            font_scale = 0.8

            thickness = 2

            text_size, _ = cv2.getTextSize(

                value,

                font,

                font_scale,

                thickness

            )

            text_x = (

                x1

                + (x2 - x1 - text_size[0]) // 2

            )

            text_y = (

                y1

                + (y2 - y1 + text_size[1]) // 2

            )

            cv2.putText(

                image,

                value,

                (text_x, text_y),

                font,

                font_scale,

                (0, 0, 0),

                thickness,

                cv2.LINE_AA

            )

    return image


def save(filename, image):

    path = OUTPUT_DIR / filename

    if not cv2.imwrite(str(path), image):

        raise IOError(
            f"Could not save {path}"
        )

    print("Created:", path)


# ==========================================
# TEST 1: UNEQUAL ROWS AND COLUMNS
# ==========================================

unequal = create_table(

    widths=[100, 280, 150],

    heights=[65, 45, 90, 55, 75],

    border_thickness=3

)

save(
    "unequal_table.png",
    unequal
)


# ==========================================
# TEST 2: THIN BORDERS
# ==========================================

thin = create_table(

    widths=[100, 220, 150],

    heights=[60, 60, 60, 60, 60],

    border_thickness=1

)

save(
    "thin_border_table.png",
    thin
)


# ==========================================
# TEST 3: THICK BORDERS
# ==========================================

thick = create_table(

    widths=[100, 220, 150],

    heights=[60, 60, 60, 60, 60],

    border_thickness=7

)

save(
    "thick_border_table.png",
    thick
)


# ==========================================
# TEST 4: SMALL TABLE IN LARGE DOCUMENT
# ==========================================

document = np.full(

    (1200, 1000, 3),

    255,

    dtype=np.uint8

)

cv2.putText(

    document,

    "STUDENT PERFORMANCE REPORT",

    (100, 100),

    cv2.FONT_HERSHEY_SIMPLEX,

    1.2,

    (0, 0, 0),

    2,

    cv2.LINE_AA

)

cv2.putText(

    document,

    "Academic Assessment",

    (100, 170),

    cv2.FONT_HERSHEY_SIMPLEX,

    0.8,

    (0, 0, 0),

    2,

    cv2.LINE_AA

)

small_table = create_table(

    widths=[80, 180, 100],

    heights=[50, 50, 50, 50, 50],

    border_thickness=2

)

h, w = small_table.shape[:2]

document[

    350:350+h,

    250:250+w

] = small_table

save(
    "small_table_document.png",
    document
)


# ==========================================
# TEST 5: BROKEN TABLE BORDERS
# ==========================================

broken = create_table(

    widths=[100, 220, 150],

    heights=[60, 60, 60, 60, 60],

    border_thickness=3

)

# Create small gaps away from intersections

for y in [85, 145, 205, 265]:

    cv2.rectangle(

        broken,

        (70, y - 3),

        (74, y + 3),

        (255, 255, 255),

        -1

    )

save(
    "broken_border_table.png",
    broken
)


# ==========================================
# TEST 6: UNEVEN LIGHTING
# ==========================================

shadow = create_table(

    widths=[100, 220, 150],

    heights=[60, 60, 60, 60, 60],

    border_thickness=3

)

height, width = shadow.shape[:2]

gradient = np.linspace(

    0.45,

    1.0,

    width,

    dtype=np.float32

)

gradient = gradient.reshape(
    1, width, 1
)

shadow = (

    shadow.astype(np.float32)

    * gradient

).clip(0, 255).astype(np.uint8)

save(
    "shadow_table.png",
    shadow
)


print("\nAll test images generated successfully.")
