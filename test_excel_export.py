
from pathlib import Path
import sys
import traceback

from openpyxl import load_workbook

from services.excel_exporter import ExcelExporter


BASE_DIR = Path(__file__).resolve().parent


data = [
    ["ID", "Name", "Marks"],
    ["1", "Ali", "85"],
    ["2", "Sara", "92"],
    ["3", "Ahmed", "78"],
    ["4", "Ayesha", "95"]
]


try:

    print("\nStarting Excel export...")

    exporter = ExcelExporter(
        output_dir=BASE_DIR / "exports"
    )

    result = exporter.export_table(
        data=data,
        filename="Student_Marks",
        header_rows=1,
        convert_numbers=True
    )

    print("\n" + "=" * 50)

    print("EXCEL EXPORT COMPLETED")

    print("=" * 50)

    print("Filename:", result["filename"])

    print("File path:", result["file_path"])

    print("Rows:", result["total_rows"])

    print("Columns:", result["total_columns"])

    print(
        "File size:",
        result["file_size"],
        "bytes"
    )

    workbook = load_workbook(
        result["file_path"]
    )

    worksheet = workbook.active

    print("\nExcel file contents:\n")

    for row in worksheet.iter_rows(
        values_only=True
    ):

        print(row)

    assert worksheet.max_row == 5
    assert worksheet.max_column == 3
    assert worksheet["C2"].value == 85
    assert worksheet["B3"].value == "Sara"

    workbook.close()

    # Test preservation of identifiers and literal text

    safety_result = exporter.export_table(
        data=[
            ["Identifier", "Text"],
            ["00125", "=1+1"],
            ["1234567890123456", "Example"]
        ],
        filename="Export_Validation",
        header_rows=1
    )

    workbook = load_workbook(
        safety_result["file_path"]
    )

    worksheet = workbook.active

    assert worksheet["A2"].value == "00125"

    assert worksheet["A3"].value == (
        "1234567890123456"
    )

    assert worksheet["B2"].value == "=1+1"

    assert worksheet["B2"].data_type == "s"

    workbook.close()

    print("\nAll Excel verification tests passed.")

    print("=" * 50)

except Exception as error:

    print("\nExcel export failed:", error)

    traceback.print_exc()

    sys.exit(1)
