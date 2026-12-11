
from pathlib import Path
from tempfile import TemporaryDirectory

import traceback
import sys

from services.scan_history import ScanHistory
from services.scan_loader import ScanLoader


def main():

    print("\n" + "=" * 55)
    print("TABLESCAN - SAVED SCAN LOADER TEST")
    print("=" * 55)

    with TemporaryDirectory() as temp_dir:

        folder = Path(temp_dir)

        history = ScanHistory(
            db_path=folder / "test_loader.db"
        )

        loader = ScanLoader(
            history=history
        )

        # ==================================
        # CREATE SAMPLE TABLE
        # ==================================

        sample_data = [

            ["ID", "Name", "Marks"],

            ["001", "Ali", "85"],

            ["002", "Sara", "92"],

            ["003", "Ahmed", "78"],

            ["004", "Ayesha", "95"]

        ]

        cells = []

        for row_index, row in enumerate(
            sample_data, start=1
        ):

            cells.append([

                {

                    "row": row_index,

                    "column": col_index,

                    "text": value,

                    "engine": "ocr",

                    "confidence": None,

                    "needs_review": (
                        row_index == 2
                        and col_index == 3
                    ),

                    "image_path": ""

                }

                for col_index, value in enumerate(
                    row, start=1
                )

            ])

        result = {

            "total_rows": 5,

            "total_columns": 3,

            "total_cells": 15,

            "recognition_mode": "Printed Text",

            "header_rows": 1,

            "result_image": "",

            "preprocessing": None,

            "cells": cells

        }

        scan_id = history.save_scan(

            result=result,

            original_image_path=str(
                folder / "missing_image.png"
            ),

            image_name="Student_Marks.png"

        )

        # ==================================
        # TEST 1: REOPEN SAVED SCAN
        # ==================================

        print("\nTEST 1: Reopen Saved Scan")

        scan = loader.load_scan(scan_id)

        assert scan["id"] == scan_id

        assert scan["structured_data"] == (
            sample_data
        )

        print("PASS")


        # ==================================
        # TEST 2: TABLE DIMENSIONS
        # ==================================

        print("\nTEST 2: Restore Dimensions")

        assert scan["total_rows"] == 5

        assert scan["total_columns"] == 3

        assert scan["total_cells"] == 15

        print("PASS")


        # ==================================
        # TEST 3: PRESERVE LEADING ZEROS
        # ==================================

        print("\nTEST 3: Preserve Leading Zeros")

        assert scan["structured_data"][1][0] == (
            "001"
        )

        print("PASS")


        # ==================================
        # TEST 4: MISSING IMAGE HANDLING
        # ==================================

        print("\nTEST 4: Missing Image Handling")

        assert scan["original_image_path"] == ""

        assert scan["preview_image"] == ""

        assert scan["structured_data"] == (
            sample_data
        )

        print("PASS")


        # ==================================
        # TEST 5: RESTORE REVIEW FLAGS
        # ==================================

        print("\nTEST 5: Restore Review Flags")

        assert scan["review_count"] == 1

        assert scan["review_cells"][0]["row"] == 2

        assert scan["review_cells"][0]["column"] == 3

        print("PASS")


        # ==================================
        # TEST 6: NO DUPLICATE SCANS
        # ==================================

        print("\nTEST 6: No Duplicate Scans")

        loader.load_scan(scan_id)

        loader.load_scan(scan_id)

        assert len(
            history.get_all_scans()
        ) == 1

        print("PASS")


        # ==================================
        # TEST 7: EDIT EXISTING SCAN
        # ==================================

        print("\nTEST 7: Edit Existing Scan")

        history.select_scan(scan_id)

        assert history.update_cell(
            1,
            2,
            "90"
        )

        scan = loader.load_scan(scan_id)

        assert scan["structured_data"][1][2] == (
            "90"
        )

        assert scan["cells"][1][2][
            "manually_edited"
        ]

        print("PASS")


        # ==================================
        # TEST 8: CONFIRM MANUAL REVIEW
        # ==================================

        print("\nTEST 8: Confirm Manual Review")

        assert history.mark_all_reviewed()

        scan = loader.load_scan(scan_id)

        assert scan["review_count"] == 0

        assert scan["review_cells"] == []

        print("PASS")


        # ==================================
        # TEST 9: RENAME AND REOPEN
        # ==================================

        print("\nTEST 9: Rename and Reopen")

        assert history.rename_scan(
            scan_id,
            "Final Student Results"
        )

        scan = loader.load_scan(scan_id)

        assert scan["title"] == (
            "Final Student Results"
        )

        print("PASS")


        # ==================================
        # TEST 10: EXPORT RESTORED TABLE
        # ==================================

        print("\nTEST 10: Export Restored Table")

        from services.excel_exporter import (
            ExcelExporter
        )

        from openpyxl import load_workbook

        exporter = ExcelExporter(
            output_dir=folder / "exports"
        )

        export_result = exporter.export_table(

            data=scan["structured_data"],

            filename="Restored_Student_Marks",

            header_rows=scan["header_rows"],

            convert_numbers=True

        )

        export_path = export_result[
            "file_path"
        ]

        assert Path(export_path).is_file()

        assert history.save_export_path(
            export_path
        )

        workbook = load_workbook(
            export_path
        )

        try:

            sheet = workbook.active

            assert sheet["A2"].value == "001"

            assert sheet["C2"].value == 90

        finally:

            workbook.close()

        scan = loader.load_scan(scan_id)

        assert scan["export_path"] == (
            str(Path(export_path).resolve())
        )

        print("PASS")


        # ==================================
        # TEST 11: INVALIDATE OLD EXPORT
        # ==================================

        print("\nTEST 11: Invalidate Old Export")

        assert history.update_cell(
            1,
            2,
            "95"
        )

        scan = loader.load_scan(scan_id)

        assert scan["export_path"] == ""

        assert scan["structured_data"][1][2] == (
            "95"
        )

        print("PASS")


        # ==================================
        # TEST 12: DATABASE RESTART
        # ==================================

        print("\nTEST 12: Database Restart")

        reopened_history = ScanHistory(

            db_path=folder / "test_loader.db"

        )

        reopened_loader = ScanLoader(

            history=reopened_history

        )

        reopened_scan = reopened_loader.load_scan(
            scan_id
        )

        assert reopened_scan[
            "structured_data"
        ][1][2] == "95"

        assert len(
            reopened_history.get_all_scans()
        ) == 1

        print("PASS")


        # ==================================
        # TEST 13: DELETED SCAN
        # ==================================

        print("\nTEST 13: Deleted Scan Handling")

        assert history.delete_scan(scan_id)

        try:

            loader.load_scan(scan_id)

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Deleted scan was incorrectly loaded."
            )


    print("\n" + "=" * 55)
    print("ALL 13 SCAN LOADER TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTEST FAILED:", error)

        traceback.print_exc()

        sys.exit(1)
