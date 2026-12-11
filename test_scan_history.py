
from pathlib import Path
from tempfile import TemporaryDirectory

import traceback
import sys

from services.scan_history import ScanHistory


def main():

    print("\n" + "=" * 55)
    print("TABLESCAN - SCAN HISTORY TEST")
    print("=" * 55)

    with TemporaryDirectory() as temp_dir:

        db_path = Path(temp_dir) / "test_history.db"

        history = ScanHistory(
            db_path=db_path
        )

        # ==================================
        # SAMPLE TABLE
        # ==================================

        data = [
            ["ID", "Name", "Marks"],
            ["1", "Ali", "85"],
            ["2", "Sara", "92"]
        ]

        cells = []

        for row_index, row in enumerate(
            data, start=1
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
            "total_rows": 3,
            "total_columns": 3,
            "total_cells": 9,
            "recognition_mode": "Printed Text",
            "result_image": "",
            "preprocessing": None,
            "cells": cells
        }


        # ==================================
        # TEST 1: AUTOMATIC SAVE
        # ==================================

        print("\nTEST 1: Automatic Scan Saving")

        scan_id = history.save_scan(
            result=result,
            original_image_path="sample_images/table.png",
            image_name="Student_Marks.png"
        )

        assert scan_id > 0

        assert history.current_scan_id == scan_id

        scan = history.get_scan(scan_id)

        assert scan["structured_data"] == data

        assert scan["total_cells"] == 9

        print("PASS: Automatic scan saving")


        # ==================================
        # TEST 2: UPDATE CELL
        # ==================================

        print("\nTEST 2: Cell Editing")

        assert history.update_cell(
            1,
            2,
            "90"
        )

        scan = history.get_scan(scan_id)

        assert scan["structured_data"][1][2] == "90"

        assert scan["cells"][1][2]["manually_edited"]

        print("PASS: Cell editing")


        # ==================================
        # TEST 3: MANUAL REVIEW
        # ==================================

        print("\nTEST 3: Manual Review")

        assert scan["review_count"] == 1

        assert history.mark_all_reviewed()

        scan = history.get_scan(scan_id)

        assert scan["review_count"] == 0

        assert not scan["cells"][1][2]["needs_review"]

        print("PASS: Manual review")


        # ==================================
        # TEST 4: EXPORT PATH
        # ==================================

        print("\nTEST 4: Excel Export Path")

        assert history.save_export_path(
            "exports/Student_Marks.xlsx"
        )

        scan = history.get_scan(scan_id)

        assert scan["export_path"] == (
            "exports/Student_Marks.xlsx"
        )

        print("PASS: Export path saving")


        # ==================================
        # TEST 5: DATABASE PERSISTENCE
        # ==================================

        print("\nTEST 5: Database Persistence")

        reopened_history = ScanHistory(
            db_path=db_path
        )

        reopened_scan = reopened_history.select_scan(
            scan_id
        )

        assert reopened_scan["structured_data"][1][2] == "90"

        assert reopened_scan["review_count"] == 0

        assert reopened_scan["export_path"] == (
            "exports/Student_Marks.xlsx"
        )

        print("PASS: Database persistence")


        # ==================================
        # TEST 6: RESET CURRENT SCAN
        # ==================================

        print("\nTEST 6: Reset Current Scan")

        reopened_history.reset_current_scan()

        assert reopened_history.current_scan_id is None

        assert len(
            reopened_history.get_all_scans()
        ) == 1

        print("PASS: Current scan reset")


        # ==================================
        # TEST 7: SEARCH
        # ==================================

        print("\nTEST 7: Search Scan")

        assert len(
            history.search_scans("Ali")
        ) == 1

        assert len(
            history.search_scans("Student_Marks")
        ) == 1

        assert len(
            history.search_scans("Unknown Student")
        ) == 0

        print("PASS: Scan search")


        # ==================================
        # TEST 8: STATISTICS
        # ==================================

        print("\nTEST 8: History Statistics")

        statistics = history.get_statistics()

        assert statistics["total_scans"] == 1

        assert statistics["total_cells"] == 9

        assert statistics["total_ocr_cells"] == 9

        assert statistics["exported_scans"] == 1

        assert statistics["pending_reviews"] == 0

        for key, value in statistics.items():

            print(f"{key}: {value}")

        print("PASS: History statistics")


        # ==================================
        # TEST 9: DELETE SCAN
        # ==================================

        print("\nTEST 9: Delete Scan")

        assert history.delete_scan(scan_id)

        assert history.get_scan(scan_id) is None

        assert history.current_scan_id is None

        assert len(history.get_all_scans()) == 0

        print("PASS: Delete scan")


    print("\n" + "=" * 55)
    print("ALL 9 SCAN HISTORY TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTEST FAILED:", error)

        traceback.print_exc()

        sys.exit(1)
