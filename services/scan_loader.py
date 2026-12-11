
from pathlib import Path


class ScanLoader:

    def __init__(self, history):

        self.history = history


    # ======================================
    # CHECK SAVED FILE PATH
    # ======================================

    def existing_path(self, value):

        if not value:
            return ""

        path = Path(value)

        if path.is_file():

            return str(path.resolve())

        return ""


    # ======================================
    # LOAD SAVED SCAN
    # ======================================

    def load_scan(self, scan_id):

        scan = self.history.get_scan(scan_id)

        if scan is None:

            raise ValueError(
                "Saved scan was not found."
            )

        structured_data = scan.get(
            "structured_data", []
        )

        cells = scan.get("cells", [])

        if not structured_data or not cells:

            raise ValueError(
                "Saved scan contains no table data."
            )

        total_rows = len(structured_data)

        total_columns = len(
            structured_data[0]
        )

        if total_columns == 0:

            raise ValueError(
                "Saved table contains no columns."
            )

        if any(
            len(row) != total_columns
            for row in structured_data
        ):

            raise ValueError(
                "Saved table has invalid dimensions."
            )

        if len(cells) != total_rows or any(
            len(row) != total_columns
            for row in cells
        ):

            raise ValueError(
                "Saved cell metadata is incomplete."
            )

        # ==================================
        # RESTORE IMAGE PATHS
        # ==================================

        original_image = self.existing_path(
            scan.get("original_image_path")
        )

        enhanced_image = self.existing_path(
            scan.get("enhanced_image_path")
        )

        result_image = self.existing_path(
            scan.get("result_image_path")
        )

        export_path = self.existing_path(
            scan.get("export_path")
        )

        # ==================================
        # SELECT AVAILABLE PREVIEW
        # ==================================

        if result_image:

            preview_image = result_image
            preview_mode = "Detected"

        elif enhanced_image:

            preview_image = enhanced_image
            preview_mode = "Enhanced"

        elif original_image:

            preview_image = original_image
            preview_mode = "Original"

        else:

            preview_image = ""
            preview_mode = "Original"

        # ==================================
        # RESTORE REVIEW INFORMATION
        # ==================================

        review_cells = []

        for row_index, row in enumerate(
            cells, start=1
        ):

            for col_index, cell in enumerate(
                row, start=1
            ):

                if cell.get("needs_review"):

                    review_cells.append({

                        "row": row_index,

                        "column": col_index,

                        "text": cell.get(
                            "text", ""
                        ),

                        "engine": cell.get(
                            "engine", "ocr"
                        ),

                        "confidence": cell.get(
                            "confidence"
                        ),

                        "error": ""

                    })

        # ==================================
        # PREPARE RESULT
        # ==================================

        result = {

            "id": scan["id"],

            "title": scan.get(
                "title", "Untitled Scan"
            ),

            "created_at": scan.get(
                "created_at", ""
            ),

            "recognition_mode": scan.get(
                "recognition_mode",
                "Printed Text"
            ),

            "header_rows": int(
                scan.get("header_rows", 1)
            ),

            "total_rows": total_rows,

            "total_columns": total_columns,

            "total_cells": (
                total_rows * total_columns
            ),

            "structured_data": structured_data,

            "cells": cells,

            "ocr_count": scan.get(
                "ocr_count", 0
            ),

            "cnn_count": scan.get(
                "cnn_count", 0
            ),

            "review_count": len(review_cells),

            "review_cells": review_cells,

            "original_image_path": original_image,

            "enhanced_image_path": enhanced_image,

            "result_image_path": result_image,

            "preview_image": preview_image,

            "preview_mode": preview_mode,

            "preprocessing_enabled": bool(
                scan.get(
                    "preprocessing_enabled",
                    False
                )
            ),

            "rotation_angle": float(
                scan.get("rotation_angle", 0)
            ),

            "export_path": export_path,

            "export_filename": (
                Path(export_path).name
                if export_path
                else ""
            )

        }

        print(
            f"[SCAN LOADER] Loaded scan #{scan_id}",
            flush=True
        )

        return result
