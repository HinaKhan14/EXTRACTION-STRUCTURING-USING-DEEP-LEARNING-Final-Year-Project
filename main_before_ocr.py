
from pathlib import Path
from uuid import uuid4
from threading import Thread
import traceback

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
    NumericProperty
)

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.popup import Popup
from kivy.uix.button import Button

from services.android_media import AndroidMedia
from services.table_detector import TableDetector


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

if platform not in ("android", "ios"):
    Window.size = (390, 760)

Window.clearcolor = (0.96, 0.98, 0.97, 1)

BASE_DIR = Path(__file__).resolve().parent

if platform == "linux":
    (Path.home() / ".config").mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# HOME SCREEN
# ==========================================

class HomeScreen(BoxLayout):

    # Image properties

    image_path = StringProperty("")
    image_info = StringProperty("No image selected")

    status = StringProperty(
        "Select a table image to begin."
    )

    has_image = BooleanProperty(False)

    # Detection properties

    total_rows = NumericProperty(0)
    total_columns = NumericProperty(0)
    total_cells = NumericProperty(0)

    is_processing = BooleanProperty(False)
    has_result = BooleanProperty(False)

    original_image_path = StringProperty("")
    result_image_path = StringProperty("")


    # ======================================
    # INITIALIZATION
    # ======================================

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.android_media = None
        self.detected_data = []

        if platform == "android":

            self.android_media = AndroidMedia(
                on_image=self.load_image,
                on_error=self.show_media_error
            )

        print(
            "[TableScan] HomeScreen initialized",
            flush=True
        )


    # ======================================
    # MEDIA ERROR HANDLING
    # ======================================

    def show_media_error(self, message):

        self.status = message

        print(
            "[TableScan] Media error:",
            message,
            flush=True
        )


    # ======================================
    # UPLOAD IMAGE
    # ======================================

    def upload_image(self):

        if self.is_processing:
            return

        if platform == "android":

            if self.android_media:
                self.android_media.open_gallery()

            return

        if platform == "ios":

            self.status = (
                "iOS gallery integration is pending."
            )

            return

        content = BoxLayout(
            orientation="vertical",
            padding=dp(10),
            spacing=dp(10)
        )

        chooser = FileChooserIconView(
            path=str(Path.home()),
            filters=[
                "*.jpg",
                "*.jpeg",
                "*.png"
            ]
        )

        content.add_widget(chooser)

        buttons = BoxLayout(
            size_hint_y=None,
            height=dp(48),
            spacing=dp(10)
        )

        select_button = Button(text="Select")
        cancel_button = Button(text="Cancel")

        buttons.add_widget(select_button)
        buttons.add_widget(cancel_button)

        content.add_widget(buttons)

        popup = Popup(
            title="Choose a table image",
            content=content,
            size_hint=(0.95, 0.85)
        )

        def select_file(instance):

            if chooser.selection:

                self.load_image(
                    chooser.selection[0]
                )

                popup.dismiss()

        select_button.bind(
            on_release=select_file
        )

        cancel_button.bind(
            on_release=popup.dismiss
        )

        popup.open()


    # ======================================
    # LOAD SELECTED IMAGE
    # ======================================

    def load_image(self, file_path):

        if self.is_processing:
            return

        try:

            source = Path(file_path)

            print(
                "[TableScan] Loading image:",
                source,
                flush=True
            )

            app = App.get_running_app()

            upload_dir = (
                Path(app.user_data_dir)
                / "uploads"
            )

            upload_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = (
                upload_dir
                / f"{uuid4().hex}.png"
            )

            with PILImage.open(source) as image:

                if image.format not in (
                    "JPEG",
                    "PNG"
                ):

                    raise ValueError(
                        "Only JPG, JPEG and PNG "
                        "images are supported."
                    )

                image = ImageOps.exif_transpose(
                    image
                )

                image = image.convert("RGB")

                width, height = image.size

                image.save(destination)

            # Reset previous detection only
            # after the new image saves successfully

            self.reset_detection()

            self.image_path = str(destination)

            self.original_image_path = str(
                destination
            )

            self.image_info = (
                f"{source.name}\n"
                f"{width} x {height} pixels"
            )

            self.has_image = True

            self.status = (
                "Image uploaded successfully. "
                "Press Extract Table to continue."
            )

            print(
                "[TableScan] Image uploaded:",
                self.image_path,
                flush=True
            )

            print(
                "[TableScan] has_image:",
                self.has_image,
                flush=True
            )

        except Exception as error:

            self.status = (
                f"Upload failed: {error}"
            )

            traceback.print_exc()


    # ======================================
    # REMOVE IMAGE
    # ======================================

    def remove_image(self):

        if self.is_processing:
            return

        self.image_path = ""
        self.image_info = "No image selected"

        self.has_image = False

        self.reset_detection()

        self.status = (
            "Select a table image to begin."
        )

        print(
            "[TableScan] Image removed",
            flush=True
        )


    # ======================================
    # OPEN CAMERA
    # ======================================

    def open_camera(self):

        if self.is_processing:
            return

        if platform == "android":

            if self.android_media:

                self.android_media.open_camera()

        elif platform == "ios":

            self.status = (
                "iOS camera integration is pending."
            )

        else:

            self.status = (
                "Camera capture is available "
                "on the Android application."
            )


    # ======================================
    # EXTRACT TABLE BUTTON
    # ======================================

    def extract_table(self):

        print(
            "\n[TableScan] Extract Table clicked",
            flush=True
        )

        print(
            "[TableScan] has_image:",
            self.has_image,
            flush=True
        )

        print(
            "[TableScan] is_processing:",
            self.is_processing,
            flush=True
        )

        if not self.has_image:

            self.status = (
                "Please select an image first."
            )

            return

        if self.is_processing:
            return

        image_path = (
            self.original_image_path
            or self.image_path
        )

        if not Path(image_path).is_file():

            self.status = (
                "Selected image could not be found."
            )

            print(
                "[TableScan] Image not found:",
                image_path,
                flush=True
            )

            return

        self.original_image_path = image_path

        self.is_processing = True
        self.has_result = False

        self.total_rows = 0
        self.total_columns = 0
        self.total_cells = 0

        self.result_image_path = ""
        self.detected_data = []

        self.image_path = image_path

        self.status = (
            "Processing image. Please wait..."
        )

        print(
            "[TableScan] Starting OpenCV thread",
            flush=True
        )

        try:

            output_dir = (
                Path(
                    App.get_running_app().user_data_dir
                )
                / "processed_images"
                / uuid4().hex
            )

            worker = Thread(
                target=self.process_table,
                args=(image_path, output_dir),
                daemon=True
            )

            worker.start()

        except Exception as error:

            traceback.print_exc()

            self.show_detection_error(str(error))


    # ======================================
    # BACKGROUND OPENCV PROCESSING
    # ======================================

    def process_table(self, image_path, output_dir):

        try:

            print(
                "[TableScan] Processing:",
                image_path,
                flush=True
            )

            print(
                "[TableScan] Output directory:",
                output_dir,
                flush=True
            )

            detector = TableDetector(
                output_dir=output_dir
            )

            result = detector.process(
                image_path
            )

            print(
                "[TableScan] Detection completed",
                flush=True
            )

            print(
                "[TableScan] Rows:",
                result["total_rows"],
                flush=True
            )

            print(
                "[TableScan] Columns:",
                result["total_columns"],
                flush=True
            )

            print(
                "[TableScan] Cells:",
                result["total_cells"],
                flush=True
            )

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
    # DISPLAY DETECTION RESULTS
    # ======================================

    def show_detection_result(self, result):

        try:

            self.total_rows = int(
                result["total_rows"]
            )

            self.total_columns = int(
                result["total_columns"]
            )

            self.total_cells = int(
                result["total_cells"]
            )

            if self.total_cells == 0:

                self.has_result = False

                self.status = (
                    "No table cells detected."
                )

                print(
                    "[TableScan] No cells detected",
                    flush=True
                )

                self.scroll_to_results()

                return

            self.result_image_path = str(
                result["result_image"]
            )

            if not Path(
                self.result_image_path
            ).is_file():

                raise FileNotFoundError(
                    "Detected image was not saved."
                )

            self.detected_data = result["cells"]

            self.image_path = (
                self.result_image_path
            )

            self.has_result = True

            self.status = (
                "Table detected successfully!\n"
                f"Rows: {self.total_rows} | "
                f"Columns: {self.total_columns} | "
                f"Cells: {self.total_cells}"
            )

            print(
                "[TableScan] UI updated successfully",
                flush=True
            )

            print(
                "[TableScan] Result image:",
                self.result_image_path,
                flush=True
            )

            # Scroll down after layout updates

            Clock.schedule_once(
                lambda dt: self.scroll_to_results(),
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
    # DETECTION ERROR HANDLING
    # ======================================

    def show_detection_error(self, message):

        self.is_processing = False
        self.has_result = False

        self.total_rows = 0
        self.total_columns = 0
        self.total_cells = 0

        self.detected_data = []

        self.result_image_path = ""

        if self.original_image_path:

            self.image_path = (
                self.original_image_path
            )

        self.status = (
            f"Detection failed: {message}"
        )

        print(
            "[TableScan] Detection failed:",
            message,
            flush=True
        )

        Clock.schedule_once(
            lambda dt: self.scroll_to_results(),
            0.3
        )


    # ======================================
    # RESET DETECTION
    # ======================================

    def reset_detection(self):

        self.total_rows = 0
        self.total_columns = 0
        self.total_cells = 0

        self.has_result = False
        self.is_processing = False

        self.original_image_path = ""
        self.result_image_path = ""

        self.detected_data = []


    # ======================================
    # SWITCH ORIGINAL / DETECTED IMAGE
    # ======================================

    def toggle_preview(self):

        if not self.has_result:
            return

        if self.is_processing:
            return

        if self.image_path == self.result_image_path:

            self.image_path = (
                self.original_image_path
            )

        else:

            self.image_path = (
                self.result_image_path
            )


    # ======================================
    # AUTOMATIC SCROLLING
    # ======================================

    def scroll_to_results(self):

        scroll_view = self.ids.get(
            "main_scroll"
        )

        if scroll_view is not None:

            scroll_view.scroll_y = 0


# ==========================================
# TABLESCAN APPLICATION
# ==========================================

class TableScanApp(App):

    def build(self):

        self.title = "TableScan"

        return self.root


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    TableScanApp().run()
