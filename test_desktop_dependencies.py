
import importlib
import sys
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

passed = 0
failed = 0


def test_module(name):

    global passed, failed

    try:

        module = importlib.import_module(name)

        version = getattr(
            module,
            "__version__",
            "Available"
        )

        print(f"PASS: {name} - {version}")

        passed += 1

    except Exception as error:

        print(f"FAIL: {name} - {error}")

        failed += 1


def test_file(relative_path):

    global passed, failed

    path = BASE_DIR / relative_path

    if path.is_file() and path.stat().st_size > 0:

        size = path.stat().st_size / 1024

        print(
            f"PASS: {relative_path} "
            f"({size:.2f} KB)"
        )

        passed += 1

    else:

        print(f"FAIL: {relative_path}")

        failed += 1


print("=" * 55)
print("TABLESCAN DESKTOP DEPENDENCY TEST")
print("=" * 55)

print("\nPython version:")
print(sys.version)

print("\nPython libraries:")

modules = [
    "kivy",
    "PIL",
    "numpy",
    "cv2",
    "pytesseract",
    "tensorflow",
    "sqlite3",
    "openpyxl",
    "et_xmlfile",
    "threading",
    "json",
    "pathlib"
]

for module in modules:

    test_module(module)


print("\nTesseract executable:")

tesseract = shutil.which("tesseract")

if tesseract:

    print(f"PASS: {tesseract}")

    passed += 1

else:

    print("FAIL: Tesseract not installed")

    failed += 1


print("\nRequired model and asset files:")

test_file("models/mnist_cnn.keras")
test_file("models/mnist_cnn.tflite")
test_file("assets/tessdata/eng.traineddata")


print("\n" + "=" * 55)

print(f"PASSED: {passed}")
print(f"FAILED: {failed}")

print("=" * 55)

if failed == 0:

    print("All desktop dependency checks passed.")

else:

    print("Some dependencies require attention.")
