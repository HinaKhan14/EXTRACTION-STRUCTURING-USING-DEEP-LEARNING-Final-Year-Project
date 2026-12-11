
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import re

from openpyxl import Workbook
from openpyxl.styles import (
    Font,
    PatternFill,
    Border,
    Side,
    Alignment
)
from openpyxl.utils import get_column_letter


BASE_DIR = Path(__file__).resolve().parents[1]


class ExcelExporter:

    def __init__(self, output_dir=None):

        if output_dir is None:
            output_dir = BASE_DIR / "exports"

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )


    # ======================================
    # GENERATE SAFE FILE NAME
    # ======================================

    def generate_filename(self, filename=None):

        if not filename or not filename.strip():

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = f"TableScan_{timestamp}"

        filename = filename.strip()

        if filename.lower().endswith(".xlsx"):
            filename = filename[:-5]

        filename = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            filename
        )

        filename = filename[:100]

        if not filename:
            filename = "TableScan"

        path = self.output_dir / f"{filename}.xlsx"

        # Prevent overwriting existing files

        if path.exists():

            filename = (
                f"{filename}_{uuid4().hex[:6]}"
            )

        return f"{filename}.xlsx"


    # ======================================
    # CONVERT NUMERIC VALUES
    # ======================================

    def convert_value(self, value):

        if value is None:
            return ""

        text = str(value).strip()

        if not text:
            return ""

        # Preserve numbers with leading zeros

        if re.fullmatch(r"0\d+", text):
            return text

        # Preserve long identification numbers

        if re.fullmatch(r"\d{16,}", text):
            return text

        # Convert integers

        if re.fullmatch(r"-?\d+", text):

            if len(text.lstrip("-")) <= 15:
                return int(text)

        # Convert decimal numbers

        if re.fullmatch(r"-?\d+\.\d+", text):

            digits = text.replace(
                ".", ""
            ).lstrip("-")

            if len(digits) <= 15:
                return float(text)

        return text


    # ======================================
    # EXPORT TABLE TO EXCEL
    # ======================================

    def export_table(
        self,
        data,
        filename=None,
        header_rows=1,
        convert_numbers=True
    ):

        if not data or not any(data):

            raise ValueError(
                "No table data available for export."
            )

        total_rows = len(data)

        total_columns = max(
            len(row) for row in data
        )

        if total_columns == 0:

            raise ValueError(
                "The table contains no columns."
            )

        if not 0 <= header_rows <= total_rows:

            raise ValueError(
                "Invalid number of header rows."
            )

        filename = self.generate_filename(
            filename
        )

        file_path = self.output_dir / filename

        # Create Excel workbook

        workbook = Workbook()

        worksheet = workbook.active

        worksheet.title = "Extracted Table"


        # ==================================
        # EXCEL STYLING
        # ==================================

        header_fill = PatternFill(
            fill_type="solid",
            fgColor="217346"
        )

        alternate_fill = PatternFill(
            fill_type="solid",
            fgColor="EAF3ED"
        )

        white_fill = PatternFill(
            fill_type="solid",
            fgColor="FFFFFF"
        )

        header_font = Font(
            name="Calibri",
            size=12,
            bold=True,
            color="FFFFFF"
        )

        normal_font = Font(
            name="Calibri",
            size=11,
            color="222222"
        )

        border_side = Side(
            style="thin",
            color="C8D6CC"
        )

        cell_border = Border(
            left=border_side,
            right=border_side,
            top=border_side,
            bottom=border_side
        )


        # ==================================
        # WRITE TABLE DATA
        # ==================================

        for row_index, row in enumerate(
            data,
            start=1
        ):

            for col_index in range(
                1,
                total_columns + 1
            ):

                value = (

                    row[col_index - 1]

                    if col_index <= len(row)

                    else ""

                )

                if value is None:
                    value = ""

                if (
                    convert_numbers
                    and row_index > header_rows
                ):

                    value = self.convert_value(
                        value
                    )

                else:

                    value = str(value)

                cell = worksheet.cell(

                    row=row_index,

                    column=col_index,

                    value=value

                )

                # Store recognized text as literal text.
                # Prevent accidental Excel formulas.

                if isinstance(value, str):
                    cell.data_type = "s"

                cell.border = cell_border

                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                    wrap_text=True
                )

                if row_index <= header_rows:

                    cell.fill = header_fill

                    cell.font = header_font

                else:

                    cell.font = normal_font

                    cell.fill = (

                        alternate_fill

                        if (
                            row_index - header_rows
                        ) % 2 == 0

                        else white_fill

                    )


        # ==================================
        # AUTOMATIC COLUMN WIDTH
        # ==================================

        for column in worksheet.columns:

            max_length = 0

            column_letter = get_column_letter(
                column[0].column
            )

            for cell in column:

                if cell.value is not None:

                    length = max(
                        len(line)
                        for line in
                        str(cell.value).split("\n")
                    )

                    max_length = max(
                        max_length,
                        length
                    )

            adjusted_width = min(

                max(max_length + 5, 12),

                50

            )

            worksheet.column_dimensions[
                column_letter
            ].width = adjusted_width


        # ==================================
        # ROW HEIGHT
        # ==================================

        for row_index in range(
            1,
            total_rows + 1
        ):

            worksheet.row_dimensions[
                row_index
            ].height = (

                30

                if row_index <= header_rows

                else 24

            )


        # ==================================
        # FREEZE HEADER ROWS
        # ==================================

        if header_rows > 0:

            worksheet.freeze_panes = (
                f"A{header_rows + 1}"
            )


        # ==================================
        # ENABLE FILTERS
        # ==================================

        if (
            header_rows == 1
            and total_rows > 1
        ):

            last_column = get_column_letter(
                total_columns
            )

            worksheet.auto_filter.ref = (
                f"A1:{last_column}{total_rows}"
            )


        # ==================================
        # WORKBOOK INFORMATION
        # ==================================

        workbook.properties.creator = "TableScan"

        workbook.properties.title = (
            "TableScan Extracted Table"
        )

        workbook.properties.description = (
            "Table data extracted using "
            "OpenCV, OCR and CNN recognition."
        )

        worksheet.sheet_view.showGridLines = False


        # ==================================
        # SAVE EXCEL FILE
        # ==================================

        workbook.save(str(file_path))

        workbook.close()

        print(
            "[Excel] File exported:",
            file_path,
            flush=True
        )

        return {

            "filename": filename,

            "file_path": str(file_path.resolve()),

            "total_rows": total_rows,

            "total_columns": total_columns,

            "file_size": file_path.stat().st_size

        }
