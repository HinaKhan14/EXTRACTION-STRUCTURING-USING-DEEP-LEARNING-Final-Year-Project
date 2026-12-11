
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

import sqlite3


BASE_DIR = Path(__file__).resolve().parents[1]


class DatabaseService:

    def __init__(self, db_path=None):

        self.db_path = Path(
            db_path or BASE_DIR / "database" / "tablescan.db"
        )

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()


    # ======================================
    # DATABASE CONNECTION
    # ======================================

    @contextmanager
    def connect(self):

        connection = sqlite3.connect(
            str(self.db_path),
            timeout=15
        )

        connection.row_factory = sqlite3.Row

        try:

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()


    # ======================================
    # CURRENT TIMESTAMP
    # ======================================

    def current_time(self):

        return datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")


    # ======================================
    # CREATE DATABASE TABLES
    # ======================================

    def initialize_database(self):

        with self.connect() as connection:

            connection.executescript("""

                CREATE TABLE IF NOT EXISTS scans (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    title TEXT NOT NULL,

                    original_image_path TEXT,

                    enhanced_image_path TEXT,

                    result_image_path TEXT,

                    recognition_mode TEXT NOT NULL,

                    total_rows INTEGER NOT NULL,

                    total_columns INTEGER NOT NULL,

                    total_cells INTEGER NOT NULL,

                    header_rows INTEGER DEFAULT 1,

                    ocr_count INTEGER DEFAULT 0,

                    cnn_count INTEGER DEFAULT 0,

                    review_count INTEGER DEFAULT 0,

                    preprocessing_enabled INTEGER DEFAULT 0,

                    rotation_angle REAL DEFAULT 0,

                    export_path TEXT,

                    created_at TEXT NOT NULL,

                    updated_at TEXT NOT NULL

                );


                CREATE TABLE IF NOT EXISTS scan_cells (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    scan_id INTEGER NOT NULL,

                    row_number INTEGER NOT NULL,

                    column_number INTEGER NOT NULL,

                    text TEXT DEFAULT '',

                    engine TEXT DEFAULT 'ocr',

                    confidence REAL,

                    needs_review INTEGER DEFAULT 0,

                    manually_edited INTEGER DEFAULT 0,

                    image_path TEXT,

                    FOREIGN KEY (scan_id)

                        REFERENCES scans(id)

                        ON DELETE CASCADE,

                    UNIQUE (
                        scan_id,
                        row_number,
                        column_number
                    )

                );


                CREATE INDEX IF NOT EXISTS idx_scan_cells

                ON scan_cells(scan_id);


                CREATE INDEX IF NOT EXISTS idx_scans_created

                ON scans(created_at);

            """)

        print(
            "[DATABASE] Initialized:",
            self.db_path,
            flush=True
        )


    # ======================================
    # SAVE NEW SCAN
    # ======================================

    def save_scan(self, scan_data, cells):

        if not cells or not cells[0]:

            raise ValueError(
                "Cannot save an empty table."
            )

        total_rows = len(cells)

        total_columns = len(cells[0])

        if any(
            len(row) != total_columns
            for row in cells
        ):

            raise ValueError(
                "Table rows must have equal column counts."
            )

        total_cells = total_rows * total_columns

        review_count = sum(

            bool(cell.get("needs_review", False))

            for row in cells

            for cell in row

        )

        ocr_count = sum(

            cell.get("engine", "ocr") == "ocr"

            for row in cells

            for cell in row

        )

        cnn_count = sum(

            cell.get("engine") == "cnn"

            for row in cells

            for cell in row

        )

        header_rows = int(
            scan_data.get("header_rows", 1)
        )

        if not 0 <= header_rows <= total_rows:

            raise ValueError(
                "Invalid number of header rows."
            )

        timestamp = self.current_time()

        with self.connect() as connection:

            cursor = connection.execute("""

                INSERT INTO scans (

                    title,

                    original_image_path,

                    enhanced_image_path,

                    result_image_path,

                    recognition_mode,

                    total_rows,

                    total_columns,

                    total_cells,

                    header_rows,

                    ocr_count,

                    cnn_count,

                    review_count,

                    preprocessing_enabled,

                    rotation_angle,

                    export_path,

                    created_at,

                    updated_at

                )

                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?
                )

            """, (

                scan_data.get("title") or "Untitled Scan",

                scan_data.get("original_image_path", ""),

                scan_data.get("enhanced_image_path", ""),

                scan_data.get("result_image_path", ""),

                scan_data.get(
                    "recognition_mode",
                    "Printed Text"
                ),

                total_rows,

                total_columns,

                total_cells,

                header_rows,

                ocr_count,

                cnn_count,

                review_count,

                int(bool(scan_data.get(
                    "preprocessing_enabled", False
                ))),

                float(scan_data.get(
                    "rotation_angle", 0
                )),

                scan_data.get("export_path", ""),

                timestamp,

                timestamp

            ))

            scan_id = cursor.lastrowid

            cell_records = []

            for row_index, row in enumerate(
                cells, start=1
            ):

                for col_index, cell in enumerate(
                    row, start=1
                ):

                    confidence = cell.get("confidence")

                    if confidence is not None:

                        confidence = float(confidence)

                    cell_records.append((

                        scan_id,

                        row_index,

                        col_index,

                        str(cell.get("text") or ""),

                        cell.get("engine", "ocr"),

                        confidence,

                        int(bool(cell.get(
                            "needs_review", False
                        ))),

                        int(bool(cell.get(
                            "manually_edited", False
                        ))),

                        cell.get("image_path", "")

                    ))

            connection.executemany("""

                INSERT INTO scan_cells (

                    scan_id,

                    row_number,

                    column_number,

                    text,

                    engine,

                    confidence,

                    needs_review,

                    manually_edited,

                    image_path

                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

            """, cell_records)

        print(
            "[DATABASE] Scan saved:",
            scan_id,
            flush=True
        )

        return scan_id


    # ======================================
    # GET ALL SCANS
    # ======================================

    def get_all_scans(self):

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT *

                FROM scans

                ORDER BY created_at DESC, id DESC

            """).fetchall()

            return [
                dict(row)
                for row in rows
            ]


    # ======================================
    # GET SINGLE SCAN
    # ======================================

    def get_scan(self, scan_id):

        with self.connect() as connection:

            scan = connection.execute("""

                SELECT *

                FROM scans

                WHERE id = ?

            """, (scan_id,)).fetchone()

            if scan is None:

                return None

            cells = connection.execute("""

                SELECT *

                FROM scan_cells

                WHERE scan_id = ?

                ORDER BY row_number, column_number

            """, (scan_id,)).fetchall()

            result = dict(scan)

            structured_data = [

                [""] * result["total_columns"]

                for _ in range(result["total_rows"])

            ]

            detected_data = [

                [{} for _ in range(result["total_columns"])]

                for _ in range(result["total_rows"])

            ]

            for cell in cells:

                cell = dict(cell)

                row_index = cell["row_number"] - 1

                col_index = cell["column_number"] - 1

                structured_data[row_index][col_index] = (
                    cell["text"]
                )

                detected_data[row_index][col_index] = {

                    "row": cell["row_number"],

                    "column": cell["column_number"],

                    "text": cell["text"],

                    "engine": cell["engine"],

                    "confidence": cell["confidence"],

                    "needs_review": bool(
                        cell["needs_review"]
                    ),

                    "manually_edited": bool(
                        cell["manually_edited"]
                    ),

                    "image_path": cell["image_path"]

                }

            result["structured_data"] = structured_data

            result["cells"] = detected_data

            return result


    # ======================================
    # SEARCH SCANS
    # ======================================

    def search_scans(self, keyword):

        keyword = str(keyword).strip()

        if not keyword:

            return self.get_all_scans()

        search_value = f"%{keyword}%"

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT DISTINCT scans.*

                FROM scans

                LEFT JOIN scan_cells

                    ON scans.id = scan_cells.scan_id

                WHERE scans.title LIKE ?

                    OR scans.recognition_mode LIKE ?

                    OR scan_cells.text LIKE ?

                ORDER BY scans.created_at DESC,
                         scans.id DESC

            """, (

                search_value,

                search_value,

                search_value

            )).fetchall()

            return [
                dict(row)
                for row in rows
            ]


    # ======================================
    # RENAME SCAN
    # ======================================

    def rename_scan(self, scan_id, title):

        title = str(title).strip()

        if not title:

            raise ValueError(
                "Scan title cannot be empty."
            )

        with self.connect() as connection:

            cursor = connection.execute("""

                UPDATE scans

                SET title = ?,

                    updated_at = ?

                WHERE id = ?

            """, (

                title,

                self.current_time(),

                scan_id

            ))

            return cursor.rowcount > 0


    # ======================================
    # UPDATE CELL VALUE
    # ======================================

    def update_cell(
        self,
        scan_id,
        row_number,
        column_number,
        text
    ):

        with self.connect() as connection:

            cursor = connection.execute("""

                UPDATE scan_cells

                SET text = ?,

                    manually_edited = 1

                WHERE scan_id = ?

                    AND row_number = ?

                    AND column_number = ?

            """, (

                str(text),

                scan_id,

                row_number,

                column_number

            ))

            updated = cursor.rowcount > 0

            if updated:

                connection.execute("""

                    UPDATE scans

                    SET updated_at = ?,

                        export_path = ''

                    WHERE id = ?

                """, (

                    self.current_time(),

                    scan_id

                ))

            return updated


    # ======================================
    # CONFIRM MANUAL REVIEW
    # ======================================

    def mark_all_reviewed(self, scan_id):

        with self.connect() as connection:

            connection.execute("""

                UPDATE scan_cells

                SET needs_review = 0

                WHERE scan_id = ?

            """, (scan_id,))

            cursor = connection.execute("""

                UPDATE scans

                SET review_count = 0,

                    updated_at = ?

                WHERE id = ?

            """, (

                self.current_time(),

                scan_id

            ))

            return cursor.rowcount > 0


    # ======================================
    # UPDATE EXCEL EXPORT PATH
    # ======================================

    def update_export_path(
        self,
        scan_id,
        export_path
    ):

        with self.connect() as connection:

            cursor = connection.execute("""

                UPDATE scans

                SET export_path = ?,

                    updated_at = ?

                WHERE id = ?

            """, (

                str(export_path),

                self.current_time(),

                scan_id

            ))

            return cursor.rowcount > 0


    # ======================================
    # DELETE SCAN
    # ======================================

    def delete_scan(self, scan_id):

        with self.connect() as connection:

            cursor = connection.execute("""

                DELETE FROM scans

                WHERE id = ?

            """, (scan_id,))

            return cursor.rowcount > 0


    # ======================================
    # DATABASE STATISTICS
    # ======================================

    def get_statistics(self):

        with self.connect() as connection:

            result = connection.execute("""

                SELECT

                    COUNT(*) AS total_scans,

                    COALESCE(
                        SUM(total_cells), 0
                    ) AS total_cells,

                    COALESCE(
                        SUM(ocr_count), 0
                    ) AS total_ocr_cells,

                    COALESCE(
                        SUM(cnn_count), 0
                    ) AS total_cnn_cells,

                    COALESCE(
                        SUM(review_count), 0
                    ) AS pending_reviews,

                    COALESCE(

                        SUM(

                            CASE

                                WHEN export_path IS NOT NULL

                                AND export_path != ''

                                THEN 1

                                ELSE 0

                            END

                        ),

                        0

                    ) AS exported_scans

                FROM scans

            """).fetchone()

            return dict(result)
