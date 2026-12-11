
from pathlib import Path
from datetime import datetime

import ast
import re
import shutil


BASE_DIR = Path(__file__).resolve().parent
MAIN_FILE = BASE_DIR / "main.py"

MARKER = "# STAGE 10.5 PLATFORM INTEGRATION"


def main():

    print("=" * 60)
    print("TABLESCAN STAGE 10.5 - MAIN.PY UPDATE")
    print("=" * 60)

    if not MAIN_FILE.is_file():

        raise FileNotFoundError(
            f"main.py not found: {MAIN_FILE}"
        )

    source = MAIN_FILE.read_text(
        encoding="utf-8"
    )

    if MARKER in source:

        print("Stage 10.5 is already installed.")
        return

    ast.parse(source)

    updated = source

    # ==========================================
    # 1. ADD PLATFORM SERVICE IMPORT
    # ==========================================

    import_statement = (
        "from services.platform_service "
        "import PlatformService"
    )

    if import_statement not in updated:

        pattern = (
            r"(?m)^from services\.hybrid_recognizer "
            r"import HybridRecognizer[ \t]*$"
        )

        updated, count = re.subn(
            pattern,
            lambda match: (
                match.group(0)
                + "\n"
                + import_statement
            ),
            updated,
            count=1
        )

        if count != 1:

            raise RuntimeError(
                "Could not locate HybridRecognizer import."
            )

        print("PASS: PlatformService import added.")

    else:

        print("PASS: PlatformService already imported.")

    # ==========================================
    # 2. REPLACE HARDCODED KERAS MODEL PATH
    # ==========================================

    model_pattern = (
        r"""BASE_DIR\s*/\s*["']models["']"""
        r"""\s*/\s*["']mnist_cnn\.keras["']"""
    )

    updated, model_count = re.subn(
        model_pattern,
        "PlatformService.get_model_path()",
        updated
    )

    if model_count == 0:

        if "PlatformService.get_model_path()" not in updated:

            raise RuntimeError(
                "Could not locate the existing CNN model path."
            )

    print(
        "PASS: Platform-specific model path configured."
    )

    # ==========================================
    # 3. UPDATE HYBRID RECOGNITION EXECUTION
    # ==========================================

    tree = ast.parse(updated)

    process_method = None

    for node in ast.walk(tree):

        if isinstance(node, ast.FunctionDef):

            if node.name == "process_table":

                process_method = node
                break

    if process_method is None:

        raise RuntimeError(
            "process_table() method not found."
        )

    lines = updated.splitlines(
        keepends=True
    )

    recognition_found = False

    # Find consecutive statements:
    #
    # recognizer = HybridRecognizer(...)
    # recognition = recognizer.recognize_table(...)
    #
    # Convert them into a context manager.

    for parent in ast.walk(process_method):

        for field_name, statements in ast.iter_fields(parent):

            if not isinstance(statements, list):

                continue

            for index in range(len(statements) - 1):

                first = statements[index]
                second = statements[index + 1]

                if not isinstance(first, ast.Assign):

                    continue

                if len(first.targets) != 1:

                    continue

                target = first.targets[0]

                if not isinstance(target, ast.Name):

                    continue

                constructor = first.value

                if not isinstance(constructor, ast.Call):

                    continue

                if not isinstance(
                    constructor.func,
                    ast.Name
                ):

                    continue

                if constructor.func.id != "HybridRecognizer":

                    continue

                recognizer_name = target.id

                if not isinstance(second, ast.Assign):

                    continue

                recognition_call = second.value

                if not isinstance(
                    recognition_call,
                    ast.Call
                ):

                    continue

                function = recognition_call.func

                if not isinstance(
                    function,
                    ast.Attribute
                ):

                    continue

                if function.attr != "recognize_table":

                    continue

                if not isinstance(
                    function.value,
                    ast.Name
                ):

                    continue

                if function.value.id != recognizer_name:

                    continue

                indentation = " " * first.col_offset

                constructor_code = ast.get_source_segment(
                    updated,
                    constructor
                )

                recognition_code = ast.get_source_segment(
                    updated,
                    second
                )

                if not constructor_code or not recognition_code:

                    raise RuntimeError(
                        "Unable to extract recognition code."
                    )

                constructor_code = ast.unparse(
                    constructor
                )

                recognition_code = ast.unparse(
                    second
                )

                replacement = (
                    f"{indentation}with "
                    f"{constructor_code} "
                    f"as {recognizer_name}:\n"
                    f"{indentation}    "
                    f"{recognition_code}\n"
                )

                start_line = first.lineno - 1
                end_line = second.end_lineno

                lines[start_line:end_line] = [
                    replacement
                ]

                updated = "".join(lines)

                recognition_found = True

                break

            if recognition_found:

                break

        if recognition_found:

            break

    if not recognition_found:

        # Check whether a context manager already exists.

        for node in ast.walk(process_method):

            if not isinstance(node, ast.With):

                continue

            for item in node.items:

                expression = item.context_expr

                if isinstance(expression, ast.Call):

                    function = expression.func

                    if isinstance(function, ast.Name):

                        if function.id == "HybridRecognizer":

                            recognition_found = True

    if not recognition_found:

        raise RuntimeError(
            "Could not safely locate the existing "
            "HybridRecognizer execution block. "
            "main.py has not been changed."
        )

    print(
        "PASS: Hybrid recognition resource cleanup configured."
    )

    # ==========================================
    # 4. ADD INSTALLATION MARKER
    # ==========================================

    updated = (
        updated.rstrip()
        + "\n\n"
        + MARKER
        + "\n"
    )

    # ==========================================
    # 5. VALIDATE UPDATED PYTHON CODE
    # ==========================================

    ast.parse(updated)

    compile(
        updated,
        str(MAIN_FILE),
        "exec"
    )

    print("PASS: Python syntax validation.")

    # ==========================================
    # 6. CREATE BACKUP
    # ==========================================

    backup_directory = (
        Path.home()
        / "TableScan_backups"
        / "stage10_5_main"
    )

    backup_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_file = (
        backup_directory
        / f"main_{timestamp}.py"
    )

    shutil.copy2(
        MAIN_FILE,
        backup_file
    )

    print(f"PASS: Backup created: {backup_file}")

    # ==========================================
    # 7. SAVE UPDATED MAIN.PY
    # ==========================================

    temporary_file = MAIN_FILE.with_suffix(
        ".stage10_5.tmp"
    )

    temporary_file.write_text(
        updated,
        encoding="utf-8"
    )

    temporary_file.replace(
        MAIN_FILE
    )

    print("PASS: main.py updated successfully.")

    print("\n" + "=" * 60)

    print("STAGE 10.5 MAIN.PY UPDATE COMPLETED")

    print("=" * 60)

    print("\nYour existing application features are preserved.")

    print("\nNext commands:")

    print("python -m py_compile main.py")

    print("python test_platform_integration.py")

    print("python -u main.py")


if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nUPDATE FAILED")

        print(str(error))

        raise SystemExit(1)
