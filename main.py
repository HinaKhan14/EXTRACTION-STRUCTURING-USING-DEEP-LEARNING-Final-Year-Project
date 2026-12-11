
from pathlib import Path
from uuid import uuid4
from threading import Thread

import traceback
import subprocess
import os

from PIL import Image as PILImage
from PIL import ImageOps

from kivy.app import App
from kivy.core.window import Window
from kivy.utils import platform
from kivy.clock import Clock
from kivy.metrics import dp

from kivy.properties import (
    StringProperty,
    BooleanProperty,
    NumericProperty,
    ListProperty
)

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.popup import Popup
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.label import Label
from kivy.uix.checkbox import CheckBox

from kivy.core.clipboard import Clipboard
from services.platform_service import PlatformService
from services.android_media import AndroidMedia
from services.table_detector import TableDetector
from services.hybrid_recognizer import HybridRecognizer
from services.excel_exporter import ExcelExporter
from services.image_preprocessor import ImagePreprocessor
from services.scan_history import ScanHistory
from services.scan_loader import ScanLoader
from screens.navigation import TableScanNavigation
from screens.feedback_controller import FeedbackController



BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# WINDOW CONFIGURATION
# ==========================================

if platform not in ("android", "ios"):
    Window.size = (390, 760)

Window.clearcolor = (0.96, 0.98, 0.97, 1)

if platform == "linux":
    (Path.home() / ".config").mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# TOUCH SAFE LAYOUT
# ==========================================

class SafeBoxLayout(BoxLayout):

    def on_touch_down(self, touch):

        if self.disabled or self.opacity == 0 or self.height <= 0:
            return False

        if not self.collide_point(*touch.pos):
            return False

        return super().on_touch_down(touch)

    def on_touch_move(self, touch):

        if self.disabled or self.opacity == 0 or self.height <= 0:
            return False

        return super().on_touch_move(touch)

    def on_touch_up(self, touch):

        if self.disabled or self.opacity == 0 or self.height <= 0:
            return False

        return super().on_touch_up(touch)


# ==========================================
# HOME SCREEN
# ==========================================

class HomeScreen(BoxLayout):

    # Image properties

    image_path = StringProperty("")
    original_image_path = StringProperty("")
    result_image_path = StringProperty("")

    image_info = StringProperty("")

    status = StringProperty(
        "Select a table image to begin."
    )

    has_image = BooleanProperty(False)
    is_processing = BooleanProperty(False)
    has_result = BooleanProperty(False)
    has_ocr_result = BooleanProperty(False)

    # Detection statistics

    total_rows = NumericProperty(0)
    total_columns = NumericProperty(0)
    total_cells = NumericProperty(0)

    # Recognition settings

    recognition_mode = StringProperty("Printed Text")
    handwritten_columns = StringProperty("3")
    header_rows = StringProperty("1")

    # Recognition results

    ocr_count = NumericProperty(0)
    cnn_count = NumericProperty(0)
    review_count = NumericProperty(0)
    ocr_error_count = NumericProperty(0)

    structured_data = ListProperty([])
    review_cells = ListProperty([])

    # Advanced preprocessing

    preprocessing_enabled = BooleanProperty(False)

    perspective_enabled = BooleanProperty(True)
    deskew_enabled = BooleanProperty(True)
    enhancement_enabled = BooleanProperty(True)

    enhanced_image_path = StringProperty("")
    has_enhanced_image = BooleanProperty(False)

    document_detected = BooleanProperty(False)
    rotation_angle = NumericProperty(0.0)

    preview_mode = StringProperty("Original")

    # Excel export

    export_filename = StringProperty("")
    export_path = StringProperty("")

    has_export = BooleanProperty(False)
    is_exporting = BooleanProperty(False)

    exported_header_rows = NumericProperty(1)

    # STAGE 8.2 DATABASE INTEGRATION

    current_scan_id = NumericProperty(0)

    is_scan_saved = BooleanProperty(False)

    # STAGE 8.5 SCAN RESTORATION

    is_restored_scan = BooleanProperty(False)

    restored_scan_title = StringProperty("")


    saved_scan_count = NumericProperty(0)

    database_status = StringProperty(
        "Database initializing..."
    )



    # ======================================
    # INITIALIZATION
    # ======================================

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.scan_history = None

        self.android_media = None
        self.detected_data = []
        self.cell_widgets = {}

        if platform == "android":

            self.android_media = AndroidMedia(
                on_image=self.load_image,
                on_error=self.show_media_error
            )


    # ======================================
    # MEDIA ERROR
    # ======================================

    def initialize_history(self):

        try:

            if platform in ("android", "ios"):

                db_path = (
                    Path(App.get_running_app().user_data_dir)
                    / "database"
                    / "tablescan.db"
                )

            else:

                db_path = (
                    BASE_DIR
                    / "database"
                    / "tablescan.db"
                )

            self.scan_history = ScanHistory(
                db_path=db_path
            )

            self.refresh_history_statistics()

            self.database_status = "Local database ready."

        except Exception as error:

            traceback.print_exc()

            self.scan_history = None

            self.database_status = (
                f"Database initialization failed: {error}"
            )


    def refresh_history_statistics(self):

        if self.scan_history is None:
            return

        try:

            statistics = self.scan_history.get_statistics()

            self.saved_scan_count = statistics.get(
                "total_scans", 0
            )

        except Exception as error:

            self.database_status = str(error)


    def save_current_scan(self, result):

        if self.scan_history is None:

            self.database_status = "Database unavailable."

            return

        try:

            image_name = (
                self.image_info.splitlines()[0]
                if self.image_info
                else None
            )

            scan_id = self.scan_history.save_scan(

                result=result,

                original_image_path=self.original_image_path,

                image_name=image_name

            )

            self.current_scan_id = scan_id

            self.is_scan_saved = True

            self.database_status = (
                f"Scan #{scan_id} saved locally."
            )

            self.refresh_history_statistics()

        except Exception as error:

            traceback.print_exc()

            self.is_scan_saved = False

            self.database_status = (
                f"Scan saving failed: {error}"
            )


    def persist_cell_edit(self, row_index, col_index, text):

        if self.scan_history is None:
            return

        if not self.current_scan_id:
            return

        try:

            updated = self.scan_history.update_cell(

                row_index,

                col_index,

                text

            )

            if not updated:

                raise RuntimeError("Saved cell not found.")

            self.database_status = "Cell changes saved."

        except Exception as error:

            traceback.print_exc()

            self.database_status = (
                f"Cell saving failed: {error}"
            )


    def persist_manual_review(self):

        if self.scan_history is None:
            return

        if not self.current_scan_id:
            return

        try:

            if not self.scan_history.mark_all_reviewed():

                raise RuntimeError("Saved scan not found.")

            self.database_status = "Review status saved."

        except Exception as error:

            self.database_status = (
                f"Review saving failed: {error}"
            )


    def persist_export_path(self):

        if self.scan_history is None:
            return

        if not self.current_scan_id:
            return

        try:

            if not self.scan_history.save_export_path(
                self.export_path
            ):

                raise RuntimeError("Saved scan not found.")

            self.database_status = "Excel export linked to scan."

        except Exception as error:

            self.database_status = (
                f"Export path saving failed: {error}"
            )


    def reset_history_state(self):

        self.is_restored_scan = False

        self.restored_scan_title = ""


        self.current_scan_id = 0

        self.is_scan_saved = False

        if self.scan_history is not None:

            self.scan_history.reset_current_scan()

            self.database_status = "Local database ready."


    def load_saved_scan(self, scan_id):

        if self.is_processing or self.is_exporting:

            return False

        if self.scan_history is None:

            self.status = "Local database unavailable."

            return False

        try:

            loader = ScanLoader(
                history=self.scan_history
            )

            # Load and validate before clearing
            # the currently displayed table.

            result = loader.load_scan(scan_id)

            self.clear_results()

            # Restore recognition settings.

            self.recognition_mode = result[
                "recognition_mode"
            ]

            self.header_rows = str(
                result["header_rows"]
            )

            self.exported_header_rows = result[
                "header_rows"
            ]

            self.preprocessing_enabled = result[
                "preprocessing_enabled"
            ]

            # Restore image paths.

            self.original_image_path = result[
                "original_image_path"
            ]

            self.enhanced_image_path = result[
                "enhanced_image_path"
            ]

            self.result_image_path = result[
                "result_image_path"
            ]

            self.image_path = result[
                "preview_image"
            ]

            self.preview_mode = result[
                "preview_mode"
            ]

            self.has_image = bool(
                self.image_path
            )

            self.has_enhanced_image = bool(
                self.enhanced_image_path
            )

            self.rotation_angle = result[
                "rotation_angle"
            ]

            self.image_info = (
                result["title"]
                + " - Saved scan"
            )

            # Restore table dimensions.

            self.total_rows = result[
                "total_rows"
            ]

            self.total_columns = result[
                "total_columns"
            ]

            self.total_cells = result[
                "total_cells"
            ]

            # Restore extracted data.

            self.detected_data = result["cells"]

            self.structured_data = [
                list(row)
                for row in result["structured_data"]
            ]

            # Restore recognition statistics.

            self.ocr_count = result["ocr_count"]

            self.cnn_count = result["cnn_count"]

            self.review_count = result[
                "review_count"
            ]

            self.review_cells = result[
                "review_cells"
            ]

            # Original recognition error count
            # is not stored in the database.

            self.ocr_error_count = 0

            # Restore Excel export information.

            self.export_path = result[
                "export_path"
            ]

            self.export_filename = result[
                "export_filename"
            ]

            self.has_export = bool(
                self.export_path
            )

            # Enable table editing even when
            # the original image is missing.

            self.has_result = True

            self.has_ocr_result = True

            self.build_editable_table()

            # Select the existing database record.
            # Do not create another scan.

            self.scan_history.select_scan(
                scan_id
            )

            self.current_scan_id = scan_id

            self.is_scan_saved = True

            self.is_restored_scan = True

            self.restored_scan_title = result[
                "title"
            ]

            self.database_status = (
                f"Scan #{scan_id} loaded from database."
            )

            self.status = (
                f"Saved scan opened: "
                f"{result['title']}"
            )

            if not self.has_image:

                self.status += (
                    " - Image unavailable; "
                    "table data restored."
                )

            self.refresh_history_statistics()

            Clock.schedule_once(
                lambda dt: self.scroll_to_results(),
                0.3
            )

            print(
                f"[HISTORY] Reopened scan #{scan_id}",
                flush=True
            )

            return True

        except Exception as error:

            traceback.print_exc()

            self.status = (
                f"Unable to open saved scan: {error}"
            )

            return False


    def show_media_error(self, message):

        self.status = str(message)

        print(
            "[MEDIA ERROR]",
            message,
            flush=True
        )


    # ======================================
    # UPLOAD IMAGE
    # ======================================

    def upload_image(self):

        if self.is_processing or self.is_exporting:
            return

        if platform == "android":

            if self.android_media:

                try:
                    self.android_media.open_gallery()

                except Exception as error:
                    self.show_media_error(error)

            return

        if platform == "ios":

            self.status = (
                "Native iOS gallery integration is pending."
            )

            return

        content = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            padding=dp(10)
        )

        chooser = FileChooserIconView(

            path=str(Path.home()),

            filters=[
                "*.jpg",
                "*.jpeg",
                "*.png",
                "*.JPG",
                "*.JPEG",
                "*.PNG"
            ]

        )

        content.add_widget(chooser)

        buttons = BoxLayout(
            size_hint_y=None,
            height=dp(48),
            spacing=dp(10)
        )

        select_button = Button(
            text="Select Image"
        )

        cancel_button = Button(
            text="Cancel"
        )

        buttons.add_widget(select_button)
        buttons.add_widget(cancel_button)

        content.add_widget(buttons)

        popup = Popup(
            title="Choose Table Image",
            content=content,
            size_hint=(0.95, 0.90)
        )

        def select_image(*args):

            if not chooser.selection:

                self.status = "Please select an image."

                return

            selected_path = chooser.selection[0]

            popup.dismiss()

            self.load_image(selected_path)

        select_button.bind(
            on_release=select_image
        )

        cancel_button.bind(
            on_release=lambda *args: popup.dismiss()
        )

        popup.open()


    # ======================================
    # LOAD IMAGE
    # ======================================

    def load_image(self, selected_path):

        if self.is_processing or self.is_exporting:
            return

        try:

            selected_path = Path(selected_path)

            if not selected_path.is_file():

                raise FileNotFoundError(
                    "Selected image does not exist."
                )

            upload_dir = (

                Path(App.get_running_app().user_data_dir)

                / "uploads"

            )

            upload_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            saved_path = (
                upload_dir / f"{uuid4().hex}.png"
            )

            with PILImage.open(selected_path) as image:

                if image.format not in ("JPEG", "PNG"):

                    raise ValueError(
                        "Only JPEG and PNG images are supported."
                    )

                image = ImageOps.exif_transpose(image)

                image = image.convert("RGB")

                width, height = image.size

                image.save(saved_path, "PNG")

            self.reset_detection()

            self.original_image_path = str(
                saved_path.resolve()
            )

            self.image_path = self.original_image_path

            self.image_info = (
                f"{selected_path.name}\n"
                f"{width} x {height} pixels"
            )

            self.preview_mode = "Original"

            self.has_image = True

            self.status = (
                "Image uploaded successfully."
            )

            print(
                "[IMAGE]",
                self.original_image_path,
                flush=True
            )

        except Exception as error:

            traceback.print_exc()

            self.status = (
                f"Image loading failed: {error}"
            )


    # ======================================
    # REMOVE IMAGE
    # ======================================

    def remove_image(self):

        if self.is_processing or self.is_exporting:
            return

        self.reset_detection()

        self.image_path = ""
        self.image_info = ""
        self.has_image = False

        self.status = (
            "Image removed. Select another image."
        )

        self.apply_saved_preferences()


    # ======================================
    # OPEN CAMERA
    # ======================================

    def open_camera(self):

        if self.is_processing or self.is_exporting:
            return

        if platform == "android":

            if self.android_media:

                try:
                    self.android_media.open_camera()

                except Exception as error:
                    self.show_media_error(error)

        else:

            self.status = (
                "Native camera capture is available "
                "in the Android implementation. "
                "Use Upload from Gallery for desktop testing."
            )


    # ======================================
    # RECOGNITION SETTINGS
    # ======================================

    def get_recognition_settings(self):

        mode = self.recognition_mode

        if mode == "Printed Text":

            return mode, [], 0

        if mode not in (
            "Handwritten Numbers",
            "Mixed Table"
        ):

            raise ValueError(
                "Invalid recognition mode."
            )

        try:

            header_rows = int(
                self.header_rows.strip()
            )

        except ValueError:

            raise ValueError(
                "Header rows must be a whole number."
            )

        if header_rows < 0:

            raise ValueError(
                "Header rows cannot be negative."
            )

        columns = []

        if mode == "Mixed Table":

            try:

                columns = sorted(set(

                    int(value.strip())

                    for value in
                    self.handwritten_columns.split(",")

                    if value.strip()

                ))

            except ValueError:

                raise ValueError(
                    "Enter column numbers such as 1, 3."
                )

            if not columns:

                raise ValueError(
                    "Enter at least one handwritten column."
                )

            if any(column <= 0 for column in columns):

                raise ValueError(
                    "Column numbers must start from 1."
                )

        model_path = (

            PlatformService.get_model_path()

        )

        if not model_path.is_file():

            raise FileNotFoundError(
                "CNN model not found. Train the MNIST model first."
            )

        return mode, columns, header_rows


    # ======================================
    # EXTRACT TABLE BUTTON
    # ======================================

    def extract_table(self):

        print(
            "[DEBUG] Extract button clicked",
            flush=True
        )

        if self.is_processing or self.is_exporting:
            return

        if not self.has_image:

            self.status = (
                "Please select an image first."
            )

            return

        image_path = self.original_image_path

        if not image_path or not Path(image_path).is_file():

            self.status = (
                "Selected image could not be found."
            )

            return

        try:

            settings = self.get_recognition_settings()

            preprocessing_settings = {

                "enabled": self.preprocessing_enabled,

                "perspective": self.perspective_enabled,

                "deskew": self.deskew_enabled,

                "enhance": self.enhancement_enabled

            }

            output_dir = (

                Path(App.get_running_app().user_data_dir)

                / "processed_images"

                / uuid4().hex

            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            self.clear_results()

            self.image_path = image_path
            self.preview_mode = "Original"

            self.is_processing = True

            self.status = "Preparing selected image..."

            Thread(

                target=self.process_table,

                args=(
                    image_path,
                    output_dir,
                    settings,
                    preprocessing_settings
                ),

                daemon=True

            ).start()

        except Exception as error:

            traceback.print_exc()

            self.is_processing = False

            self.status = str(error)


    # ======================================
    # THREAD SAFE STATUS UPDATE
    # ======================================

    def update_status(self, message):

        Clock.schedule_once(

            lambda dt, msg=message:
            setattr(self, "status", msg),

            0

        )


    # ======================================
    # COMPLETE PROCESSING PIPELINE
    # ======================================

    def process_table(

        self,
        image_path,
        output_dir,
        settings,
        preprocessing_settings=None

    ):

        try:

            mode, columns, header_rows = settings

            preprocessing_settings = (
                preprocessing_settings or {}
            )

            working_image = image_path

            preprocessing_result = None

            # ------------------------------
            # ADVANCED PREPROCESSING
            # ------------------------------

            if preprocessing_settings.get(
                "enabled", False
            ):

                self.update_status(
                    "Enhancing image..."
                )

                print(
                    "[PROCESS] Advanced preprocessing",
                    flush=True
                )

                preprocessor = ImagePreprocessor(

                    output_dir=(
                        output_dir / "preprocessing"
                    )

                )

                preprocessing_result = (

                    preprocessor.process(

                        image_path=image_path,

                        perspective=preprocessing_settings.get(
                            "perspective", True
                        ),

                        deskew=preprocessing_settings.get(
                            "deskew", True
                        ),

                        enhance=preprocessing_settings.get(
                            "enhance", True
                        )

                    )

                )

                working_image = preprocessing_result[
                    "processed_image"
                ]

                if not Path(working_image).is_file():

                    raise FileNotFoundError(
                        "Enhanced image was not created."
                    )

                Clock.schedule_once(

                    lambda dt, data=preprocessing_result:
                    self.show_preprocessing_result(data),

                    0

                )

            # ------------------------------
            # TABLE DETECTION
            # ------------------------------

            self.update_status(
                "Detecting table structure..."
            )

            print(
                "[PROCESS] Detecting table",
                flush=True
            )

            detector = TableDetector(

                output_dir=(
                    output_dir / "table_detection"
                )

            )

            result = detector.process(
                working_image
            )

            total_columns = result["total_columns"]
            total_rows = result["total_rows"]

            if result["total_cells"] == 0:

                raise ValueError(
                    "No table cells detected."
                )

            if header_rows > total_rows:

                raise ValueError(
                    "Header rows exceed detected rows."
                )

            # ------------------------------
            # RECOGNITION MODE
            # ------------------------------

            if mode == "Handwritten Numbers":

                columns = list(

                    range(
                        1,
                        total_columns + 1
                    )

                )

            elif mode == "Printed Text":

                columns = []

            if any(
                column > total_columns
                for column in columns
            ):

                raise ValueError(

                    f"Detected {total_columns} columns. "
                    "Check handwritten column selection."

                )

            # ------------------------------
            # OCR AND CNN
            # ------------------------------

            self.update_status(
                "Recognizing table text..."
            )

            with HybridRecognizer(handwritten_columns=columns, header_rows=header_rows, output_dir=output_dir / 'digit_segments') as recognizer:
                recognition = recognizer.recognize_table(result['cells'])

            result.update(recognition)

            result["recognition_mode"] = mode
            result["header_rows"] = header_rows

            result["preprocessing"] = (
                preprocessing_result
            )

            # ------------------------------
            # DISPLAY RESULT
            # ------------------------------

            Clock.schedule_once(

                lambda dt, data=result:
                self.show_detection_result(data),

                0

            )

        except Exception as error:

            traceback.print_exc()

            message = str(error)

            Clock.schedule_once(

                lambda dt, msg=message:
                self.show_detection_error(msg),

                0

            )


    # ======================================
    # PREPROCESSING RESULT
    # ======================================

    def show_preprocessing_result(self, result):

        self.enhanced_image_path = result.get(
            "processed_image",
            ""
        )

        self.has_enhanced_image = bool(

            self.enhanced_image_path

            and Path(
                self.enhanced_image_path
            ).is_file()

        )

        self.document_detected = bool(

            result.get(
                "document_detected",
                False
            )

        )

        self.rotation_angle = float(

            result.get(
                "rotation_angle",
                0.0
            )

        )

        if self.has_enhanced_image:

            self.image_path = (
                self.enhanced_image_path
            )

            self.preview_mode = "Enhanced"

        print(
            "[UI] Preprocessing result received",
            flush=True
        )


    # ======================================
    # DETECTION RESULT
    # ======================================

    def show_detection_result(self, result):

        try:

            self.total_rows = result["total_rows"]

            self.total_columns = result[
                "total_columns"
            ]

            self.total_cells = result["total_cells"]

            self.result_image_path = result[
                "result_image"
            ]

            if not Path(
                self.result_image_path
            ).is_file():

                raise FileNotFoundError(
                    "Detected image was not created."
                )

            self.detected_data = result["cells"]

            self.structured_data = [

                list(row)

                for row in result["structured_data"]

            ]

            self.ocr_count = result.get(
                "ocr_count", 0
            )

            self.cnn_count = result.get(
                "cnn_count", 0
            )

            self.review_count = result.get(
                "review_count", 0
            )

            self.ocr_error_count = result.get(
                "error_count", 0
            )

            self.review_cells = result.get(
                "review_cells", []
            )

            if result["recognition_mode"] == "Printed Text":

                self.exported_header_rows = min(
                    1,
                    self.total_rows
                )

            else:

                self.exported_header_rows = result[
                    "header_rows"
                ]

            if result.get("preprocessing"):

                self.show_preprocessing_result(
                    result["preprocessing"]
                )

            self.image_path = self.result_image_path

            self.preview_mode = "Detected"

            self.has_result = True

            self.has_ocr_result = bool(
                self.structured_data
            )

            self.build_editable_table()

            self.save_current_scan(result)

            if self.review_count > 0:

                self.status = (

                    f"Extraction completed. "
                    f"{self.review_count} cells require review."

                )

            else:

                self.status = (

                    f"Extraction completed! "
                    f"{self.total_cells} cells detected."

                )

            print(
                "[RESULT]",
                self.structured_data,
                flush=True
            )

            Clock.schedule_once(
                self.scroll_to_results,
                0.3
            )

        except Exception as error:

            traceback.print_exc()

            self.show_detection_error(
                str(error)
            )

        finally:

            self.is_processing = False


    # ======================================
    # DETECTION ERROR
    # ======================================

    def show_detection_error(self, message):

        # Preserve enhanced image for inspection
        # if preprocessing succeeded.

        enhanced_path = self.enhanced_image_path
        enhanced_available = self.has_enhanced_image
        document_detected = self.document_detected
        rotation_angle = self.rotation_angle

        self.clear_results()

        self.enhanced_image_path = enhanced_path
        self.has_enhanced_image = enhanced_available
        self.document_detected = document_detected
        self.rotation_angle = rotation_angle

        self.is_processing = False

        self.image_path = self.original_image_path
        self.preview_mode = "Original"

        self.status = (
            f"Extraction failed: {message}"
        )

        print(
            "[ERROR]",
            message,
            flush=True
        )


    # ======================================
    # IMAGE PREVIEW
    # ======================================

    def show_image_preview(self, mode):

        if self.is_processing or self.is_exporting:
            return

        paths = {

            "Original": self.original_image_path,

            "Enhanced": self.enhanced_image_path,

            "Detected": self.result_image_path

        }

        path = paths.get(mode, "")

        if not path or not Path(path).is_file():

            self.status = (
                f"{mode} image is not available."
            )

            return

        self.image_path = path
        self.preview_mode = mode

        print(
            "[UI] Preview:",
            mode,
            flush=True
        )


    def toggle_preview(self):

        if self.preview_mode == "Detected":

            self.show_image_preview("Original")

        else:

            self.show_image_preview("Detected")


    # ======================================
    # CELL BACKGROUND COLOR
    # ======================================

    def get_cell_color(self, row_index, col_index):

        cell = {}

        if row_index < len(self.detected_data):

            row = self.detected_data[row_index]

            if col_index < len(row):

                cell = row[col_index]

        if cell.get("needs_review"):

            return (1, 0.87, 0.65, 1)

        if cell.get("engine") == "cnn":

            return (0.92, 0.86, 0.98, 1)

        if row_index < self.exported_header_rows:

            return (0.82, 0.92, 0.85, 1)

        return (1, 1, 1, 1)


    # ======================================
    # BUILD EDITABLE TABLE
    # ======================================

    def build_editable_table(self):

        grid = self.ids.editable_table

        grid.clear_widgets()

        self.cell_widgets = {}

        if not self.structured_data:
            return

        columns = max(

            len(row)

            for row in self.structured_data

        )

        grid.cols = max(1, columns)

        for row_index, row in enumerate(
            self.structured_data
        ):

            for col_index in range(columns):

                value = (

                    row[col_index]

                    if col_index < len(row)

                    else ""

                )

                cell_input = TextInput(

                    text=str(value),

                    multiline=False,

                    size_hint=(None, None),

                    width=dp(110),

                    height=dp(48),

                    font_size="15sp",

                    padding=[dp(8), dp(12)],

                    background_normal="",

                    background_active="",

                    background_color=self.get_cell_color(
                        row_index,
                        col_index
                    ),

                    foreground_color=(0.12, 0.20, 0.16, 1),

                    disabled=(
                        self.is_exporting
                    )

                )

                cell_input.bind(

                    text=lambda instance, text,
                    r=row_index, c=col_index:

                    self.update_cell(r, c, text)

                )

                grid.add_widget(cell_input)

                self.cell_widgets[
                    (row_index, col_index)
                ] = cell_input


    # ======================================
    # UPDATE EDITED CELL
    # ======================================

    def update_cell(self, row_index, col_index, text):

        if self.is_exporting:
            return

        if row_index >= len(self.structured_data):
            return

        data = [

            list(row)

            for row in self.structured_data

        ]

        while len(data[row_index]) <= col_index:

            data[row_index].append("")

        data[row_index][col_index] = text

        self.structured_data = data

        if self.has_export:

            self.clear_export_results()

        if row_index < len(self.detected_data):

            row = self.detected_data[row_index]

            if col_index < len(row):

                row[col_index]["text"] = text

                row[col_index]["manually_edited"] = True

        updated_reviews = []

        for cell in self.review_cells:

            item = dict(cell)

            if (

                item.get("row") == row_index + 1

                and item.get("column") == col_index + 1

            ):

                item["text"] = text

            updated_reviews.append(item)

        self.review_cells = updated_reviews

        self.persist_cell_edit(
            row_index,
            col_index,
            text
        )


    # ======================================
    # MANUAL REVIEW
    # ======================================

    def confirm_review(self):

        if self.is_processing or self.is_exporting:
            return

        if self.review_count == 0:

            self.status = (
                "No cells require manual review."
            )

            return

        content = BoxLayout(

            orientation="vertical",

            padding=dp(15),

            spacing=dp(12)

        )

        message = Label(

            text=(

                "Have you checked and corrected "
                "all highlighted cells?"

            ),

            halign="center",

            valign="middle"

        )

        message.bind(

            size=lambda instance, value:

            setattr(instance, "text_size", value)

        )

        content.add_widget(message)

        buttons = BoxLayout(

            size_hint_y=None,

            height=dp(48),

            spacing=dp(10)

        )

        confirm = Button(
            text="Confirm"
        )

        cancel = Button(
            text="Cancel"
        )

        buttons.add_widget(confirm)
        buttons.add_widget(cancel)

        content.add_widget(buttons)

        popup = Popup(

            title="Confirm Manual Review",

            content=content,

            size_hint=(0.90, None),

            height=dp(230)

        )

        def confirm_action(*args):

            popup.dismiss()

            self.mark_all_reviewed()

        confirm.bind(
            on_release=confirm_action
        )

        cancel.bind(

            on_release=lambda *args:
            popup.dismiss()

        )

        popup.open()


    def mark_all_reviewed(self):

        for row in self.detected_data:

            for cell in row:

                cell["needs_review"] = False

        self.review_cells = []
        self.review_count = 0

        for (row, col), widget in self.cell_widgets.items():

            widget.background_color = (
                self.get_cell_color(row, col)
            )

        self.persist_manual_review()

        self.status = (
            "Manual review completed."
        )


    # ======================================
    # COPY TABLE DATA
    # ======================================

    def copy_table_data(self):

        if not self.structured_data:

            self.status = "No table data available."

            return

        text = "\n".join(

            "\t".join(
                str(value) for value in row
            )

            for row in self.structured_data

        )

        Clipboard.copy(text)

        self.status = (
            "Table data copied to clipboard."
        )


    # ======================================
    # PRINT TABLE DATA
    # ======================================

    def print_table_data(self):

        print(
            "\n========== EXTRACTED TABLE =========="
        )

        for row in self.structured_data:

            print(
                " | ".join(
                    str(value) for value in row
                )
            )

        print(
            "=====================================\n",
            flush=True
        )

        self.status = (
            "Table data printed in terminal."
        )


    # ======================================
    # EXCEL EXPORT DIALOG
    # ======================================



    # STAGE 9.4 SETTINGS INTEGRATION

    def get_saved_setting(
        self,
        key,
        default=None
    ):

        service = getattr(
            self,
            "settings_service",
            None
        )

        if service is None:

            return default

        return service.get(
            key,
            default
        )

    def apply_saved_preferences(self):

        service = getattr(
            self,
            "settings_service",
            None
        )

        if service is None:

            return False

        return service.apply_to_scanner(
            self
        )


    def open_export_dialog(self):

        if self.is_processing or self.is_exporting:
            return

        if not self.structured_data:

            self.status = "No data to export."

            return

        content = BoxLayout(

            orientation="vertical",

            spacing=dp(10),

            padding=dp(15)

        )

        if self.review_count > 0:

            warning = Label(

                text=(

                    f"Warning: {self.review_count} cells "
                    "still require review."

                ),

                color=(1, 0.75, 0.35, 1),

                size_hint_y=None,

                height=dp(55)

            )

            warning.bind(

                size=lambda instance, value:

                setattr(instance, "text_size", value)

            )

            content.add_widget(warning)

        content.add_widget(

            Label(

                text="Excel File Name",

                size_hint_y=None,

                height=dp(30)

            )

        )

        filename_input = TextInput(

            text=self.get_saved_setting("export_filename", "TableScan_Export"),

            multiline=False,

            size_hint_y=None,

            height=dp(45)

        )

        content.add_widget(filename_input)

        content.add_widget(

            Label(

                text="Number of Header Rows",

                size_hint_y=None,

                height=dp(30)

            )

        )

        header_input = TextInput(

            text=str(
                int(self.exported_header_rows)
            ),

            multiline=False,

            input_filter="int",

            size_hint_y=None,

            height=dp(45)

        )

        content.add_widget(header_input)

        number_row = BoxLayout(

            size_hint_y=None,

            height=dp(45)

        )

        number_checkbox = CheckBox(

            active=self.get_saved_setting("convert_numbers", True),

            size_hint_x=None,

            width=dp(40)

        )

        number_row.add_widget(number_checkbox)

        number_row.add_widget(

            Label(
                text="Convert numeric cells"
            )

        )

        content.add_widget(number_row)

        buttons = BoxLayout(

            size_hint_y=None,

            height=dp(48),

            spacing=dp(10)

        )

        export_button = Button(
            text="Export"
        )

        cancel_button = Button(
            text="Cancel"
        )

        buttons.add_widget(export_button)
        buttons.add_widget(cancel_button)

        content.add_widget(buttons)

        popup = Popup(

            title="Export to Excel",

            content=content,

            size_hint=(0.92, None),

            height=dp(
                430 if self.review_count > 0 else 365
            ),

            auto_dismiss=False

        )

        def export_action(*args):

            try:

                header_rows = int(
                    header_input.text
                )

                if not (
                    0 <= header_rows <= len(
                        self.structured_data
                    )
                ):

                    raise ValueError(
                        "Invalid number of header rows."
                    )

                filename = filename_input.text.strip()

                convert_numbers = (
                    number_checkbox.active
                )

                popup.dismiss()

                self.export_excel(

                    filename,

                    header_rows,

                    convert_numbers

                )

            except Exception as error:

                self.status = str(error)

                Popup(

                    title="Invalid Export Settings",

                    content=Label(
                        text=str(error)
                    ),

                    size_hint=(0.85, None),

                    height=dp(160)

                ).open()

        export_button.bind(
            on_release=export_action
        )

        cancel_button.bind(

            on_release=lambda *args:
            popup.dismiss()

        )

        popup.open()


    # ======================================
    # EXPORT EXCEL
    # ======================================

    def export_excel(

        self,
        filename,
        header_rows,
        convert_numbers

    ):

        if self.is_processing or self.is_exporting:
            return

        if not self.structured_data:
            return

        data = [

            list(row)

            for row in self.structured_data

        ]

        self.clear_export_results()

        self.is_exporting = True

        self.status = (
            "Generating Excel spreadsheet..."
        )

        if platform in ("android", "ios"):

            output_dir = (

                Path(App.get_running_app().user_data_dir)

                / "exports"

            )

        else:

            output_dir = BASE_DIR / "exports"

        try:

            Thread(

                target=self.process_excel_export,

                args=(

                    data,

                    filename,

                    header_rows,

                    convert_numbers,

                    output_dir

                ),

                daemon=True

            ).start()

        except Exception as error:

            self.show_export_error(
                str(error)
            )


    # ======================================
    # BACKGROUND EXCEL EXPORT
    # ======================================

    def process_excel_export(

        self,
        data,
        filename,
        header_rows,
        convert_numbers,
        output_dir

    ):

        try:

            exporter = ExcelExporter(
                output_dir=output_dir
            )

            result = exporter.export_table(

                data=data,

                filename=filename,

                header_rows=header_rows,

                convert_numbers=convert_numbers

            )

            Clock.schedule_once(

                lambda dt, data=result:

                self.show_export_success(data),

                0

            )

        except Exception as error:

            traceback.print_exc()

            message = str(error)

            Clock.schedule_once(

                lambda dt, msg=message:

                self.show_export_error(msg),

                0

            )


    # ======================================
    # EXPORT SUCCESS
    # ======================================

    def show_export_success(self, result):

        self.is_exporting = False

        self.export_filename = result["filename"]

        self.export_path = result["file_path"]

        self.persist_export_path()

        self.has_export = True

        self.status = (
            "Excel file exported successfully!"
        )

        print(
            "[EXPORT]",
            self.export_path,
            flush=True
        )

        Clock.schedule_once(
            self.scroll_to_results,
            0.3
        )


    # ======================================
    # EXPORT ERROR
    # ======================================

    def show_export_error(self, message):

        self.is_exporting = False

        self.clear_export_results()

        self.status = (
            f"Excel export failed: {message}"
        )


    # ======================================
    # OPEN EXPORTED FILE OR FOLDER
    # ======================================

    def open_export_location(self, target):

        target = Path(target)

        if not target.exists():

            raise FileNotFoundError(
                "Exported file or folder does not exist."
            )

        if platform == "linux":

            proc_version = Path("/proc/version")

            is_wsl = (

                proc_version.exists()

                and "microsoft" in
                proc_version.read_text().lower()

            )

            if is_wsl:

                windows_path = subprocess.check_output(

                    [
                        "wslpath",
                        "-w",
                        str(target)
                    ],

                    text=True

                ).strip()

                subprocess.Popen(

                    [
                        "explorer.exe",
                        windows_path
                    ]

                )

            else:

                subprocess.Popen(

                    [
                        "xdg-open",
                        str(target)
                    ]

                )

        elif platform == "win":

            os.startfile(str(target))

        elif platform == "macosx":

            subprocess.Popen(

                [
                    "open",
                    str(target)
                ]

            )

        else:

            raise RuntimeError(
                "Mobile file sharing is pending."
            )


    def open_excel_file(self):

        if not self.has_export:
            return

        try:

            self.open_export_location(
                self.export_path
            )

            self.status = (
                "Requested opening Excel file."
            )

        except Exception as error:

            self.status = str(error)


    def open_export_folder(self):

        if not self.has_export:
            return

        try:

            self.open_export_location(

                Path(
                    self.export_path
                ).parent

            )

            self.status = (
                "Requested opening export folder."
            )

        except Exception as error:

            self.status = str(error)


    def copy_export_path(self):

        if not self.has_export:
            return

        Clipboard.copy(self.export_path)

        self.status = (
            "Excel file path copied."
        )


    # ======================================
    # RESET EXPORT
    # ======================================

    def clear_export_results(self):

        self.export_filename = ""
        self.export_path = ""
        self.has_export = False


    # ======================================
    # RESET PREPROCESSING
    # ======================================

    def reset_preprocessing(self):

        self.enhanced_image_path = ""

        self.has_enhanced_image = False

        self.document_detected = False

        self.rotation_angle = 0.0

        self.preview_mode = "Original"


    # ======================================
    # CLEAR RESULTS
    # ======================================

    def clear_results(self):

        self.reset_history_state()

        self.result_image_path = ""

        self.has_result = False
        self.has_ocr_result = False

        self.total_rows = 0
        self.total_columns = 0
        self.total_cells = 0

        self.ocr_count = 0
        self.cnn_count = 0
        self.review_count = 0
        self.ocr_error_count = 0

        self.structured_data = []
        self.review_cells = []

        self.detected_data = []
        self.cell_widgets = {}

        self.exported_header_rows = 1

        self.reset_preprocessing()

        self.clear_export_results()

        grid = self.ids.get("editable_table")

        if grid is not None:

            grid.clear_widgets()


    # ======================================
    # RESET DETECTION
    # ======================================

    def reset_detection(self):

        self.clear_results()

        self.original_image_path = ""

        self.is_processing = False


    # ======================================
    # SCROLL TO RESULTS
    # ======================================

    def scroll_to_results(self, dt=0):

        scroll = self.ids.get("main_scroll")

        if scroll is not None:

            scroll.scroll_y = 0


# ==========================================
# APPLICATION
# ==========================================

class TableScanApp(App):

    # ======================================
    # BUILD APPLICATION
    # STAGE 9.1 PROFESSIONAL DASHBOARD
    # ======================================

    def build(self):

        self.title = "TableScan"

        # Existing HomeScreen loaded from
        # tablescan.kv

        self.scanner = self.root

        if self.scanner is None:

            self.scanner = HomeScreen()

        # Create professional navigation.

        self.navigation = TableScanNavigation(
            scanner=self.scanner
        )

        return self.navigation


    # ======================================
    # APPLICATION STARTUP
    # ======================================

    def on_start(self):

        if self.navigation is not None:

            self.navigation.initialize_history()

        print(
            "[TABLESCAN] Application started",
            flush=True
        )

        print(
            "[TABLESCAN] Home dashboard ready",
            flush=True
        )


        # STAGE 9.5 FEEDBACK INTEGRATION

        self.feedback_controller = (
            FeedbackController(
                scanner=self.scanner
            )
        )



    # ======================================
    # APPLICATION PAUSE
    # ======================================

    def on_pause(self):

        return True


    # ======================================
    # APPLICATION RESUME
    # ======================================

    def on_resume(self):

        print(
            "[TABLESCAN] Application resumed",
            flush=True
        )


    def on_stop(self):

        controller = getattr(
            self,
            "feedback_controller",
            None
        )

        if controller is not None:

            controller.shutdown()




if __name__ == "__main__":

    TableScanApp().run()

# STAGE 10.5 PLATFORM INTEGRATION
