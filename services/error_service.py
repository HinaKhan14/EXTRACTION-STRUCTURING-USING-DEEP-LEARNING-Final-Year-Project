
import logging

from pathlib import Path
from logging.handlers import RotatingFileHandler


class ErrorService:

    def __init__(self, log_directory):

        self.log_directory = Path(log_directory)

        self.log_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.log_path = (
            self.log_directory
            / "tablescan_errors.log"
        )

        self.logger = logging.getLogger(
            f"tablescan.errors.{self.log_path.resolve()}"
        )

        self.logger.setLevel(logging.ERROR)

        self.logger.propagate = False

        if not self.logger.handlers:

            handler = RotatingFileHandler(
                self.log_path,
                maxBytes=1024 * 1024,
                backupCount=3,
                encoding="utf-8"
            )

            formatter = logging.Formatter(
                "%(asctime)s | "
                "%(levelname)s | "
                "%(message)s"
            )

            handler.setFormatter(formatter)

            self.logger.addHandler(handler)

    # ======================================
    # RECORD ERROR
    # ======================================

    def log_error(self, operation, error):

        self.logger.error(
            "%s | %s",
            operation,
            str(error)
        )

    # ======================================
    # FRIENDLY ERROR MESSAGES
    # ======================================

    def get_friendly_error(self, error):

        message = str(error)

        lower = message.lower()

        if any(value in lower for value in (
            "no table",
            "no valid table",
            "no cells",
            "table structure",
            "table was detected"
        )):

            return {
                "title": "Table Not Detected",
                "message": (
                    "TableScan could not identify "
                    "a valid table in your image."
                ),
                "suggestion": (
                    "Use a clearer image with visible "
                    "table borders. Try enabling "
                    "image enhancement."
                )
            }

        if any(value in lower for value in (
            "file not found",
            "no such file",
            "does not exist"
        )):

            return {
                "title": "File Not Found",
                "message": (
                    "The required image or file "
                    "is unavailable."
                ),
                "suggestion": (
                    "Select the image again "
                    "and retry."
                )
            }

        if any(value in lower for value in (
            "permission denied",
            "permissionerror",
            "read-only file system"
        )):

            return {
                "title": "Permission Error",
                "message": (
                    "TableScan could not access "
                    "the required file or folder."
                ),
                "suggestion": (
                    "Check file permissions and "
                    "available storage."
                )
            }

        if "tesseract" in lower:

            return {
                "title": "OCR Error",
                "message": (
                    "The text recognition engine "
                    "could not complete processing."
                ),
                "suggestion": (
                    "Check that Tesseract OCR "
                    "and its language data "
                    "are installed correctly."
                )
            }

        if any(value in lower for value in (
            "tensorflow",
            "mnist",
            "cnn model",
            "keras",
            "model file"
        )):

            return {
                "title": "Recognition Model Error",
                "message": (
                    "The handwritten digit "
                    "recognition model is unavailable "
                    "or could not be loaded."
                ),
                "suggestion": (
                    "Check the trained CNN model "
                    "or try Printed Text mode."
                )
            }

        if "header" in lower:

            return {
                "title": "Invalid Header Settings",
                "message": (
                    "The header row configuration "
                    "is not valid for this table."
                ),
                "suggestion": (
                    "Check the number of header rows "
                    "in Recognition Settings."
                )
            }

        if "column" in lower:

            return {
                "title": "Invalid Column Settings",
                "message": (
                    "The selected handwritten columns "
                    "do not match the detected table."
                ),
                "suggestion": (
                    "Check the column numbers "
                    "and try again."
                )
            }

        if any(value in lower for value in (
            "export",
            "xlsx",
            "openpyxl",
            "spreadsheet"
        )):

            return {
                "title": "Excel Export Failed",
                "message": (
                    "TableScan could not create "
                    "the Excel spreadsheet."
                ),
                "suggestion": (
                    "Check the filename, storage space "
                    "and file permissions."
                )
            }

        return {
            "title": "Operation Failed",
            "message": (
                "TableScan could not complete "
                "the requested operation."
            ),
            "suggestion": (
                "Check your image and settings, "
                "then try again. See the error log "
                "for technical details."
            )
        }
