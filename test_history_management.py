
from pathlib import Path
from tempfile import TemporaryDirectory

import traceback
import sys

from services.scan_history import ScanHistory


def create_result(data, mode="Printed Text"):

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
                "needs_review": False,
                "image_path": ""
            }

            for col_index, value in enumerate(
                row, start=1
            )

        ])

    return {
        "total_rows": len(data),
        "total_columns": len(data[0]),
        "total_cells": len(data) * len(data[0]),
        "recognition_mode": mode,
        "header_rows": 1,
        "result_image": "",
        "preprocessing": None,
        "cells": cells
    }


def main():

    print("\n" + "=" * 55)
    print("TABLESCAN - HISTORY MANAGEMENT TEST")
    print("=" * 55)

    with TemporaryDirectory() as temp_dir:

        db_path = (
            Path(temp_dir)
            / "test_history_management.db"
        )

        history = ScanHistory(
            db_path=db_path
        )

        # ==================================
        # CREATE SAMPLE SCANS
        # ==================================

        student_data = [
            ["ID", "Name", "Marks"],
            ["1", "Ali", "85"],
            ["2", "Sara", "92"]
        ]

        sales_data = [
            ["Product", "Quantity", "Price"],
            ["Laptop", "5", "100000"],
            ["Mouse", "10", "1500"]
        ]

        student_id = history.save_scan(
            result=create_result(student_data),
            original_image_path="student.png",
            image_name="Student_Marks.png"
        )

        sales_id = history.save_scan(
            result=create_result(sales_data),
            original_image_path="sales.png",
            image_name="Monthly_Sales.png"
        )

        history.rename_scan(
            student_id,
            "Student Marks"
        )

        history.rename_scan(
            sales_id,
            "Monthly Sales"
        )

        # ==================================
        # TEST 1: GET ALL SCANS
        # ==================================

        print("\nTEST 1: Get All Scans")

        scans = history.get_all_scans()

        assert len(scans) == 2

        print("PASS")


        # ==================================
        # TEST 2: SEARCH BY TITLE
        # ==================================

        print("\nTEST 2: Search by Title")

        results = history.search_scans(
            "Student"
        )

        assert len(results) == 1

        assert results[0]["id"] == student_id

        print("PASS")


        # ==================================
        # TEST 3: SEARCH BY CELL TEXT
        # ==================================

        print("\nTEST 3: Search by Cell Text")

        results = history.search_scans(
            "Laptop"
        )

        assert len(results) == 1

        assert results[0]["id"] == sales_id

        print("PASS")


        # ==================================
        # TEST 4: SEARCH BY RECOGNITION MODE
        # ==================================

        print("\nTEST 4: Recognition Mode Search")

        results = history.search_scans(
            "Printed Text"
        )

        assert len(results) == 2

        print("PASS")


        # ==================================
        # TEST 5: CASE INSENSITIVE SEARCH
        # ==================================

        print("\nTEST 5: Case Insensitive Search")

        results = history.search_scans(
            "student"
        )

        assert len(results) == 1

        print("PASS")


        # ==================================
        # TEST 6: EMPTY SEARCH
        # ==================================

        print("\nTEST 6: Empty Search")

        assert len(
            history.search_scans("")
        ) == 2

        print("PASS")


        # ==================================
        # TEST 7: NO MATCHING RECORDS
        # ==================================

        print("\nTEST 7: No Matching Records")

        results = history.search_scans(
            "UnknownRecord123"
        )

        assert len(results) == 0

        print("PASS")


        # ==================================
        # TEST 8: RENAME SCAN
        # ==================================

        print("\nTEST 8: Rename Scan")

        assert history.rename_scan(
            student_id,
            "Final Student Results"
        )

        scan = history.get_scan(student_id)

        assert scan["title"] == (
            "Final Student Results"
        )

        assert scan["structured_data"] == student_data

        assert len(
            history.search_scans("Final")
        ) == 1

        print("PASS")


        # ==================================
        # TEST 9: REJECT EMPTY TITLE
        # ==================================

        print("\nTEST 9: Reject Empty Title")

        try:

            history.rename_scan(
                student_id,
                "   "
            )

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Empty title was incorrectly accepted."
            )


        # ==================================
        # TEST 10: DELETE SCAN
        # ==================================

        print("\nTEST 10: Delete Scan")

        assert history.delete_scan(
            sales_id
        )

        assert history.get_scan(sales_id) is None

        assert len(
            history.get_all_scans()
        ) == 1

        print("PASS")


        # ==================================
        # TEST 11: CASCADE DELETE
        # ==================================

        print("\nTEST 11: Cascade Delete")

        with history.database.connect() as connection:

            count = connection.execute(

                """
                SELECT COUNT(*)
                FROM scan_cells
                WHERE scan_id = ?
                """,

                (sales_id,)

            ).fetchone()[0]

            assert count == 0

        print("PASS")


        # ==================================
        # TEST 12: UPDATE STATISTICS
        # ==================================

        print("\nTEST 12: Update Statistics")

        statistics = history.get_statistics()

        assert statistics["total_scans"] == 1

        assert statistics["total_cells"] == 9

        print("PASS")


        # ==================================
        # TEST 13: DATABASE PERSISTENCE
        # ==================================

        print("\nTEST 13: Database Persistence")

        reopened = ScanHistory(
            db_path=db_path
        )

        assert len(
            reopened.get_all_scans()
        ) == 1

        scan = reopened.get_scan(
            student_id
        )

        assert scan["title"] == (
            "Final Student Results"
        )

        assert reopened.get_scan(sales_id) is None

        print("PASS")


        # ==================================
        # TEST 14: DELETE NONEXISTENT SCAN
        # ==================================

        print("\nTEST 14: Delete Missing Scan")

        assert not history.delete_scan(
            sales_id
        )

        print("PASS")


    print("\n" + "=" * 55)
    print("ALL 14 HISTORY MANAGEMENT TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTEST FAILED:", error)

        traceback.print_exc()

        sys.exit(1)
