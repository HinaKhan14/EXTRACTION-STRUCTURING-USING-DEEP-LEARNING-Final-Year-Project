
from tempfile import TemporaryDirectory

from services.error_service import ErrorService


def main():

    print("\n" + "=" * 50)

    print("TABLESCAN ERROR SERVICE TEST")

    print("=" * 50)

    with TemporaryDirectory() as directory:

        service = ErrorService(directory)

        tests = [

            (
                "No valid table detected",
                "Table Not Detected"
            ),

            (
                "File not found",
                "File Not Found"
            ),

            (
                "Permission denied",
                "Permission Error"
            ),

            (
                "Tesseract executable unavailable",
                "OCR Error"
            ),

            (
                "MNIST model could not be loaded",
                "Recognition Model Error"
            ),

            (
                "Invalid header rows",
                "Invalid Header Settings"
            ),

            (
                "Invalid handwritten column",
                "Invalid Column Settings"
            ),

            (
                "Excel export failed",
                "Excel Export Failed"
            ),

            (
                "Unexpected exception",
                "Operation Failed"
            )

        ]

        for index, (
            error,
            expected_title
        ) in enumerate(tests, start=1):

            result = (
                service.get_friendly_error(error)
            )

            assert result["title"] == (
                expected_title
            ), result

            assert result["message"]

            assert result["suggestion"]

            print(
                f"TEST {index}: "
                f"{expected_title} - PASS"
            )

        # Test error logging.

        service.log_error(
            "conversion",
            "Sample conversion failure"
        )

        assert service.log_path.exists()

        content = service.log_path.read_text(
            encoding="utf-8"
        )

        assert (
            "Sample conversion failure"
            in content
        )

        print("TEST 10: Error logging - PASS")

        # Close test log handlers.

        for handler in list(
            service.logger.handlers
        ):

            handler.close()

            service.logger.removeHandler(
                handler
            )

    print("\n" + "=" * 50)

    print("ALL 10 ERROR SERVICE TESTS PASSED")

    print("=" * 50)


if __name__ == "__main__":

    main()
