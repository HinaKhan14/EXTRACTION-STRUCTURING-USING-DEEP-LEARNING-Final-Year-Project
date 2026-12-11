
from pathlib import Path
from tempfile import TemporaryDirectory

import traceback
import sys

from services.scan_history import ScanHistory
from services.scan_loader import ScanLoader


def create_sample_result(data):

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

        "total_cells": (
            len(data) * len(data[0])
        ),

        "recognition_mode": "Printed Text",

        "header_rows": 1,

        "result_image": "",

        "preprocessing": None,

        "cells": cells

    }


def main():

    print("\n" + "=" * 55)

    print("TABLESCAN - DASHBOARD TEST")

    print("=" * 55)

    with TemporaryDirectory() as temp_dir:

        history = ScanHistory(
            db_path=(
                Path(temp_dir)
                / "dashboard_test.db"
            )
        )

        # ==================================
        # TEST 1: EMPTY DASHBOARD
        # ==================================

        print("\nTEST 1: Empty Dashboard")

        statistics = history.get_statistics()

        assert statistics["total_scans"] == 0

        assert statistics["exported_scans"] == 0

        assert history.get_all_scans() == []

        print("PASS")

        # ==================================
        # CREATE SAMPLE SCANS
        # ==================================

        data = [

            ["ID", "Name", "Marks"],

            ["1", "Ali", "85"],

            ["2", "Sara", "92"]

        ]

        scan_ids = []

        titles = [

            "Student Marks",

            "Monthly Sales",

            "Office Records",

            "Final Results"

        ]

        for title in titles:

            scan_id = history.save_scan(

                result=create_sample_result(data),

                original_image_path="sample.png",

                image_name=title + ".png"

            )

            history.rename_scan(
                scan_id,
                title
            )

            scan_ids.append(scan_id)

        # ==================================
        # TEST 2: SAVED SCANS COUNTER
        # ==================================

        print("\nTEST 2: Saved Scans Counter")

        statistics = history.get_statistics()

        assert statistics["total_scans"] == 4

        assert statistics["total_cells"] == 36

        print("PASS")

        # ==================================
        # TEST 3: RECENT SCANS
        # ==================================

        print("\nTEST 3: Recent Scans")

        recent_scans = (
            history.get_all_scans()[:3]
        )

        assert len(recent_scans) == 3

        assert recent_scans[0]["title"] == (
            "Final Results"
        )

        print("PASS")

        # ==================================
        # TEST 4: EXPORT COUNTER
        # ==================================

        print("\nTEST 4: Export Counter")

        history.select_scan(scan_ids[0])

        assert history.save_export_path(
            "exports/student_marks.xlsx"
        )

        history.select_scan(scan_ids[1])

        assert history.save_export_path(
            "exports/monthly_sales.xlsx"
        )

        statistics = history.get_statistics()

        assert statistics["exported_scans"] == 2

        print("PASS")

        # ==================================
        # TEST 5: OPEN RECENT SCAN
        # ==================================

        print("\nTEST 5: Open Recent Scan")

        loader = ScanLoader(
            history=history
        )

        result = loader.load_scan(
            recent_scans[0]["id"]
        )

        assert result["title"] == (
            "Final Results"
        )

        assert result["structured_data"] == data

        print("PASS")

        # ==================================
        # TEST 6: NO DUPLICATE RECORDS
        # ==================================

        print("\nTEST 6: No Duplicate Records")

        loader.load_scan(scan_ids[0])

        loader.load_scan(scan_ids[0])

        assert len(
            history.get_all_scans()
        ) == 4

        print("PASS")

        # ==================================
        # TEST 7: RENAME REFRESH
        # ==================================

        print("\nTEST 7: Rename Refresh")

        assert history.rename_scan(
            scan_ids[-1],
            "Updated Final Results"
        )

        recent_scans = (
            history.get_all_scans()[:3]
        )

        assert recent_scans[0]["title"] == (
            "Updated Final Results"
        )

        print("PASS")

        # ==================================
        # TEST 8: DELETE REFRESH
        # ==================================

        print("\nTEST 8: Delete Refresh")

        assert history.delete_scan(
            scan_ids[0]
        )

        statistics = history.get_statistics()

        assert statistics["total_scans"] == 3

        assert statistics["exported_scans"] == 1

        assert statistics["total_cells"] == 27

        print("PASS")

        # ==================================
        # TEST 9: RESTART PERSISTENCE
        # ==================================

        print("\nTEST 9: Restart Persistence")

        reopened = ScanHistory(

            db_path=(
                Path(temp_dir)
                / "dashboard_test.db"
            )

        )

        statistics = reopened.get_statistics()

        assert statistics["total_scans"] == 3

        assert statistics["exported_scans"] == 1

        print("PASS")

        # ==================================
        # TEST 10: RESET CURRENT SCAN
        # ==================================

        print("\nTEST 10: Reset Current Scan")

        reopened.select_scan(
            scan_ids[-1]
        )

        reopened.reset_current_scan()

        assert reopened.current_scan_id is None

        assert len(
            reopened.get_all_scans()
        ) == 3

        print("PASS")

    print("\n" + "=" * 55)

    print("ALL 10 DASHBOARD DATA TESTS PASSED")

    print("=" * 55)


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTEST FAILED:", error)

        traceback.print_exc()

        sys.exit(1)
