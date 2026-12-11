
from pathlib import Path
from tempfile import TemporaryDirectory

import traceback
import sys

from services.database_service import DatabaseService


def main():

    print("\n" + "=" * 55)

    print("TABLESCAN - SQLITE DATABASE TEST")

    print("=" * 55)

    with TemporaryDirectory() as temp_dir:

        database = DatabaseService(

            db_path=Path(temp_dir) / "test_tablescan.db"

        )

        # ==================================
        # SAMPLE TABLE
        # ==================================

        sample_data = [

            ["ID", "Name", "Marks"],

            ["1", "Ali", "85"],

            ["2", "Sara", "92"],

            ["3", "Ahmed", "78"],

            ["4", "Ayesha", "95"]

        ]

        cells = []

        for row_index, row in enumerate(
            sample_data, start=1
        ):

            cell_row = []

            for col_index, value in enumerate(
                row, start=1
            ):

                cell_row.append({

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

                })

            cells.append(cell_row)


        # ==================================
        # TEST 1: SAVE SCAN
        # ==================================

        print("\nTEST 1: Save Scan")

        scan_id = database.save_scan(

            scan_data={

                "title": "Student Marks",

                "recognition_mode": "Printed Text",

                "header_rows": 1,

                "preprocessing_enabled": False

            },

            cells=cells

        )

        assert scan_id > 0

        print("PASS - Scan ID:", scan_id)


        # ==================================
        # TEST 2: GET ALL SCANS
        # ==================================

        print("\nTEST 2: Get All Scans")

        scans = database.get_all_scans()

        assert len(scans) == 1

        for scan in scans:

            print(
                scan["id"],
                scan["title"],
                scan["total_cells"]
            )

        print("PASS")


        # ==================================
        # TEST 3: REOPEN SAVED SCAN
        # ==================================

        print("\nTEST 3: Reopen Scan")

        scan = database.get_scan(scan_id)

        assert scan is not None

        assert scan["total_rows"] == 5

        assert scan["total_columns"] == 3

        assert scan["total_cells"] == 15

        assert scan["structured_data"] == sample_data

        for row in scan["structured_data"]:

            print(" | ".join(row))

        print("PASS")


        # ==================================
        # TEST 4: SEARCH
        # ==================================

        print("\nTEST 4: Search Scan")

        results = database.search_scans(
            "Student"
        )

        assert len(results) == 1

        results = database.search_scans(
            "Ayesha"
        )

        assert len(results) == 1

        print("PASS")


        # ==================================
        # TEST 5: RENAME
        # ==================================

        print("\nTEST 5: Rename Scan")

        assert database.rename_scan(

            scan_id,

            "Updated Student Marks"

        )

        scan = database.get_scan(scan_id)

        assert scan["title"] == (
            "Updated Student Marks"
        )

        print("PASS")


        # ==================================
        # TEST 6: EDIT CELL
        # ==================================

        print("\nTEST 6: Update Cell")

        assert database.update_cell(

            scan_id=scan_id,

            row_number=2,

            column_number=3,

            text="90"

        )

        scan = database.get_scan(scan_id)

        assert scan["structured_data"][1][2] == "90"

        assert scan["cells"][1][2]["manually_edited"]

        print("Ali marks updated from 85 to 90")

        print("PASS")


        # ==================================
        # TEST 7: MANUAL REVIEW
        # ==================================

        print("\nTEST 7: Confirm Manual Review")

        assert scan["review_count"] == 1

        assert database.mark_all_reviewed(scan_id)

        scan = database.get_scan(scan_id)

        assert scan["review_count"] == 0

        assert not scan["cells"][1][2]["needs_review"]

        print("PASS")


        # ==================================
        # TEST 8: SAVE EXPORT PATH
        # ==================================

        print("\nTEST 8: Save Export Path")

        assert database.update_export_path(

            scan_id,

            "exports/Student_Marks.xlsx"

        )

        scan = database.get_scan(scan_id)

        assert scan["export_path"] == (
            "exports/Student_Marks.xlsx"
        )

        print("PASS")


        # ==================================
        # TEST 9: STATISTICS
        # ==================================

        print("\nTEST 9: Database Statistics")

        statistics = database.get_statistics()

        for key, value in statistics.items():

            print(f"{key}: {value}")

        assert statistics["total_scans"] == 1

        assert statistics["total_cells"] == 15

        assert statistics["total_ocr_cells"] == 15

        assert statistics["exported_scans"] == 1

        print("PASS")


        # ==================================
        # TEST 10: DELETE SCAN
        # ==================================

        print("\nTEST 10: Delete Scan")

        assert database.delete_scan(scan_id)

        assert database.get_scan(scan_id) is None

        assert len(database.get_all_scans()) == 0

        with database.connect() as connection:

            count = connection.execute(

                "SELECT COUNT(*) FROM scan_cells"

            ).fetchone()[0]

            assert count == 0

        print("PASS - Scan and associated cells deleted")


    print("\n" + "=" * 55)

    print("ALL 10 DATABASE TESTS PASSED")

    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTEST FAILED:", error)

        traceback.print_exc()

        sys.exit(1)
