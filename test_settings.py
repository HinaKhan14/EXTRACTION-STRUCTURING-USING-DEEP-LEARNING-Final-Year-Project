
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from services.settings_service import SettingsService


def main():

    print("\n" + "=" * 50)

    print("TABLESCAN SETTINGS TEST")

    print("=" * 50)

    with TemporaryDirectory() as temp_dir:

        path = (
            Path(temp_dir)
            / "settings.json"
        )

        service = SettingsService(
            settings_path=path
        )

        # TEST 1

        print("\nTEST 1: Default Settings")

        assert service.get(
            "recognition_mode"
        ) == "Printed Text"

        assert service.get(
            "convert_numbers"
        ) is True

        print("PASS")

        # TEST 2

        print("\nTEST 2: Save Settings")

        settings = service.get_all_settings()

        settings["recognition_mode"] = (
            "Mixed Table"
        )

        settings["handwritten_columns"] = "4, 3, 3"

        settings["preprocessing_enabled"] = True

        settings["export_filename"] = (
            "Student_Records"
        )

        settings["convert_numbers"] = False

        service.save_settings(settings)

        assert path.exists()

        print("PASS")

        # TEST 3

        print("\nTEST 3: Restart Persistence")

        reopened = SettingsService(
            settings_path=path
        )

        assert reopened.get(
            "recognition_mode"
        ) == "Mixed Table"

        assert reopened.get(
            "handwritten_columns"
        ) == "3, 4"

        assert reopened.get(
            "export_filename"
        ) == "Student_Records"

        assert reopened.get(
            "convert_numbers"
        ) is False

        print("PASS")

        # TEST 4

        print("\nTEST 4: Invalid Recognition Mode")

        invalid = reopened.get_all_settings()

        invalid["recognition_mode"] = "Invalid"

        try:

            reopened.save_settings(invalid)

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Invalid mode accepted."
            )

        # TEST 5

        print("\nTEST 5: Invalid Header Rows")

        invalid = reopened.get_all_settings()

        invalid["header_rows"] = "-1"

        try:

            reopened.save_settings(invalid)

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Invalid header rows accepted."
            )

        # TEST 6

        print("\nTEST 6: Invalid Columns")

        invalid = reopened.get_all_settings()

        invalid["handwritten_columns"] = "0, abc"

        try:

            reopened.save_settings(invalid)

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Invalid columns accepted."
            )

        # TEST 7

        print("\nTEST 7: Invalid Filename")

        invalid = reopened.get_all_settings()

        invalid["export_filename"] = "../test"

        try:

            reopened.save_settings(invalid)

        except ValueError:

            print("PASS")

        else:

            raise AssertionError(
                "Invalid filename accepted."
            )

        # TEST 8

        print("\nTEST 8: Apply Scanner Preferences")

        scanner = SimpleNamespace(

            is_processing=False,

            is_exporting=False,

            is_restored_scan=False,

            has_ocr_result=False

        )

        assert reopened.apply_to_scanner(
            scanner
        )

        assert scanner.recognition_mode == (
            "Mixed Table"
        )

        assert scanner.preprocessing_enabled

        print("PASS")

        # TEST 9

        print("\nTEST 9: Protect Restored Scan")

        scanner.is_restored_scan = True

        scanner.recognition_mode = "Printed Text"

        assert not reopened.apply_to_scanner(
            scanner
        )

        assert scanner.recognition_mode == (
            "Printed Text"
        )

        print("PASS")

        # TEST 10

        print("\nTEST 10: Reset Settings")

        reopened.reset_settings()

        assert reopened.get_all_settings() == (
            reopened.get_defaults()
        )

        print("PASS")

        # TEST 11

        print("\nTEST 11: Corrupted Settings File")

        path.write_text(
            "Invalid JSON",
            encoding="utf-8"
        )

        recovered = SettingsService(
            settings_path=path
        )

        assert recovered.get_all_settings() == (
            recovered.get_defaults()
        )

        assert recovered.load_warning

        print("PASS")

        # TEST 12

        print("\nTEST 12: Recover and Save")

        recovered.save_settings(
            recovered.get_defaults()
        )

        with path.open(
            encoding="utf-8"
        ) as file:

            saved = json.load(file)

        assert saved == recovered.get_defaults()

        print("PASS")

    print("\n" + "=" * 50)

    print("ALL 12 SETTINGS TESTS PASSED")

    print("=" * 50)


if __name__ == "__main__":

    main()
