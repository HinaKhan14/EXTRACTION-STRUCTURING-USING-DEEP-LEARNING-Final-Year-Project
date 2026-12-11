
from pathlib import Path
from datetime import datetime

from services.database_service import DatabaseService


class ScanHistory:

    def __init__(self, db_path):

        self.database = DatabaseService(
            db_path=db_path
        )

        self.current_scan_id = None


    # ======================================
    # GENERATE SCAN TITLE
    # ======================================

    def generate_title(self, image_name=None):

        timestamp = datetime.now().strftime(
            "%d %b %Y - %H:%M:%S"
        )

        if image_name:

            name = Path(image_name).stem

            return f"{name} - {timestamp}"

        return f"Scan - {timestamp}"


    # ======================================
    # SAVE NEW SCAN
    # ======================================

    def save_scan(
        self,
        result,
        original_image_path,
        image_name=None
    ):

        preprocessing = (
            result.get("preprocessing") or {}
        )

        recognition_mode = result.get(
            "recognition_mode",
            "Printed Text"
        )

        if recognition_mode == "Printed Text":

            header_rows = min(
                1,
                result["total_rows"]
            )

        else:

            header_rows = result.get(
                "header_rows",
                1
            )

        scan_data = {

            "title": self.generate_title(
                image_name
            ),

            "original_image_path": str(
                original_image_path
            ),

            "enhanced_image_path": preprocessing.get(
                "processed_image",
                ""
            ),

            "result_image_path": result.get(
                "result_image",
                ""
            ),

            "recognition_mode": recognition_mode,

            "header_rows": header_rows,

            "preprocessing_enabled": bool(
                preprocessing
            ),

            "rotation_angle": preprocessing.get(
                "rotation_angle",
                0.0
            ),

            "export_path": ""

        }

        scan_id = self.database.save_scan(

            scan_data=scan_data,

            cells=result["cells"]

        )

        self.current_scan_id = scan_id

        print(
            "[HISTORY] Scan saved:",
            scan_id,
            flush=True
        )

        return scan_id


    # ======================================
    # UPDATE EDITED CELL
    # ======================================

    def update_cell(
        self,
        row_index,
        col_index,
        text
    ):

        if self.current_scan_id is None:

            return False

        updated = self.database.update_cell(

            scan_id=self.current_scan_id,

            row_number=row_index + 1,

            column_number=col_index + 1,

            text=text

        )

        if updated:

            print(

                f"[HISTORY] Updated cell "
                f"{row_index + 1}, "
                f"{col_index + 1}",

                flush=True

            )

        return updated


    # ======================================
    # CONFIRM MANUAL REVIEW
    # ======================================

    def mark_all_reviewed(self):

        if self.current_scan_id is None:

            return False

        return self.database.mark_all_reviewed(
            self.current_scan_id
        )


    # ======================================
    # SAVE EXCEL EXPORT PATH
    # ======================================

    def save_export_path(self, export_path):

        if self.current_scan_id is None:

            return False

        updated = self.database.update_export_path(

            scan_id=self.current_scan_id,

            export_path=str(export_path)

        )

        if updated:

            print(

                "[HISTORY] Export path saved:",

                export_path,

                flush=True

            )

        return updated


    # ======================================
    # GET ALL SAVED SCANS
    # ======================================

    def get_all_scans(self):

        return self.database.get_all_scans()


    # ======================================
    # SEARCH SCANS
    # ======================================

    def search_scans(self, keyword):

        return self.database.search_scans(
            keyword
        )


    # ======================================
    # GET SAVED SCAN
    # ======================================

    def get_scan(self, scan_id):

        return self.database.get_scan(
            scan_id
        )


    # ======================================
    # SELECT EXISTING SCAN
    # ======================================

    def select_scan(self, scan_id):

        scan = self.database.get_scan(
            scan_id
        )

        if scan is None:

            raise ValueError(
                "Saved scan was not found."
            )

        self.current_scan_id = scan_id

        return scan


    # ======================================
    # RENAME SCAN
    # ======================================

    def rename_scan(self, scan_id, title):

        return self.database.rename_scan(

            scan_id,

            title

        )


    # ======================================
    # DELETE SCAN
    # ======================================

    def delete_scan(self, scan_id):

        deleted = self.database.delete_scan(
            scan_id
        )

        if deleted:

            if self.current_scan_id == scan_id:

                self.current_scan_id = None

        return deleted


    # ======================================
    # DATABASE STATISTICS
    # ======================================

    def get_statistics(self):

        return self.database.get_statistics()


    # ======================================
    # RESET CURRENT SCAN
    # ======================================

    def reset_current_scan(self):

        self.current_scan_id = None
