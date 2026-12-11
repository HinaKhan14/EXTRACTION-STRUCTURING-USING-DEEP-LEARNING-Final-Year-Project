
import json
import os

from pathlib import Path
from copy import deepcopy
from uuid import uuid4


BASE_DIR = Path(__file__).resolve().parents[1]


class SettingsService:

    DEFAULT_SETTINGS = {

        "recognition_mode": "Printed Text",

        "handwritten_columns": "3",

        "header_rows": "1",

        "preprocessing_enabled": False,

        "perspective_enabled": True,

        "deskew_enabled": True,

        "enhancement_enabled": True,

        "export_filename": "TableScan_Export",

        "convert_numbers": True

    }

    VALID_MODES = (

        "Printed Text",

        "Handwritten Numbers",

        "Mixed Table"

    )

    def __init__(self, settings_path=None):

        self.settings_path = Path(
            settings_path
            or BASE_DIR / "config" / "settings.json"
        )

        self.settings_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.load_warning = ""

        self.settings = self.load_settings()

    # ======================================
    # DEFAULT SETTINGS
    # ======================================

    def get_defaults(self):

        return deepcopy(
            self.DEFAULT_SETTINGS
        )

    # ======================================
    # VALIDATE SETTINGS
    # ======================================

    def validate_settings(self, settings):

        if not isinstance(settings, dict):

            raise ValueError(
                "Settings must be a dictionary."
            )

        result = self.get_defaults()

        for key in result:

            if key in settings:

                result[key] = settings[key]

        if (
            result["recognition_mode"]
            not in self.VALID_MODES
        ):

            raise ValueError(
                "Invalid recognition mode."
            )

        # Validate header rows.

        try:

            header_rows = int(
                result["header_rows"]
            )

        except (TypeError, ValueError):

            raise ValueError(
                "Header rows must be an integer."
            )

        if header_rows < 0:

            raise ValueError(
                "Header rows cannot be negative."
            )

        result["header_rows"] = str(
            header_rows
        )

        # Validate handwritten columns.

        raw_columns = str(
            result["handwritten_columns"]
        ).strip()

        try:

            columns = [

                int(value.strip())

                for value in raw_columns.split(",")

            ]

        except ValueError:

            raise ValueError(
                "Enter valid column numbers, "
                "for example: 3, 4."
            )

        if not columns or any(
            value < 1 for value in columns
        ):

            raise ValueError(
                "Column numbers must be positive."
            )

        result["handwritten_columns"] = ", ".join(

            str(value)

            for value in sorted(set(columns))

        )

        # Validate Boolean preferences.

        boolean_keys = [

            "preprocessing_enabled",

            "perspective_enabled",

            "deskew_enabled",

            "enhancement_enabled",

            "convert_numbers"

        ]

        for key in boolean_keys:

            if not isinstance(
                result[key],
                bool
            ):

                raise ValueError(
                    f"{key} must be True or False."
                )

        # Validate export filename.

        filename = str(
            result["export_filename"]
        ).strip()

        if filename.lower().endswith(".xlsx"):

            filename = filename[:-5]

        if not filename:

            raise ValueError(
                "Export filename cannot be empty."
            )

        if len(filename) > 100:

            raise ValueError(
                "Filename is too long."
            )

        invalid_characters = '<>:"/\\|?*'

        if any(
            character in filename
            for character in invalid_characters
        ):

            raise ValueError(
                "Filename contains invalid characters."
            )

        if any(ord(c) < 32 for c in filename):

            raise ValueError(
                "Filename contains control characters."
            )

        if filename in (".", ".."):

            raise ValueError(
                "Invalid filename."
            )

        result["export_filename"] = filename

        return result

    # ======================================
    # LOAD SETTINGS
    # ======================================

    def load_settings(self):

        self.load_warning = ""

        if not self.settings_path.exists():

            return self.get_defaults()

        try:

            with self.settings_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                settings = json.load(file)

            return self.validate_settings(
                settings
            )

        except (
            OSError,
            ValueError,
            TypeError
        ) as error:

            self.load_warning = (
                "Unable to load settings. "
                "Using default preferences."
            )

            print(
                "[SETTINGS]",
                self.load_warning,
                error,
                flush=True
            )

            return self.get_defaults()

    # ======================================
    # SAVE SETTINGS
    # ======================================

    def save_settings(self, settings):

        validated = self.validate_settings(
            settings
        )

        temporary_path = (
            self.settings_path.parent
            / f".settings-{uuid4().hex}.tmp"
        )

        try:

            with temporary_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    validated,
                    file,
                    indent=4
                )

                file.flush()

                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                self.settings_path
            )

        finally:

            if temporary_path.exists():

                temporary_path.unlink()

        self.settings = validated

        self.load_warning = ""

        print(
            "[SETTINGS] Preferences saved:",
            self.settings_path,
            flush=True
        )

        return deepcopy(self.settings)

    # ======================================
    # GET SETTINGS
    # ======================================

    def get_all_settings(self):

        return deepcopy(self.settings)

    def get(self, key, default=None):

        return self.settings.get(
            key,
            default
        )

    # ======================================
    # UPDATE INDIVIDUAL SETTING
    # ======================================

    def update_setting(self, key, value):

        if key not in self.DEFAULT_SETTINGS:

            raise ValueError(
                f"Unknown setting: {key}"
            )

        settings = self.get_all_settings()

        settings[key] = value

        return self.save_settings(settings)

    # ======================================
    # RESET SETTINGS
    # ======================================

    def reset_settings(self):

        return self.save_settings(
            self.get_defaults()
        )

    # ======================================
    # APPLY SETTINGS TO SCANNER
    # ======================================

    def apply_to_scanner(self, scanner):

        if (
            scanner.is_processing
            or scanner.is_exporting
            or scanner.is_restored_scan
            or scanner.has_ocr_result
        ):

            return False

        scanner.recognition_mode = self.get(
            "recognition_mode"
        )

        scanner.handwritten_columns = self.get(
            "handwritten_columns"
        )

        scanner.header_rows = self.get(
            "header_rows"
        )

        scanner.preprocessing_enabled = self.get(
            "preprocessing_enabled"
        )

        scanner.perspective_enabled = self.get(
            "perspective_enabled"
        )

        scanner.deskew_enabled = self.get(
            "deskew_enabled"
        )

        scanner.enhancement_enabled = self.get(
            "enhancement_enabled"
        )

        return True

