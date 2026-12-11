
from pathlib import Path
from uuid import uuid4
import traceback

from kivy.clock import Clock
from kivy.utils import platform
from kivy.logger import Logger


class AndroidMedia:

    GALLERY_REQUEST = 1001
    CAMERA_REQUEST = 1002

    def __init__(self, on_image, on_error):

        self.on_image = on_image
        self.on_error = on_error

        self.camera_uri = None
        self.camera_file = None
        self.camera_pending = False

        if platform != "android":
            return

        from jnius import autoclass
        from android import activity
        from android.runnable import run_on_ui_thread

        self.autoclass = autoclass
        self.activity_module = activity

        PythonActivity = autoclass(
            "org.kivy.android.PythonActivity"
        )

        self.activity = PythonActivity.mActivity

        self.launch_camera = run_on_ui_thread(
            self._launch_camera
        )

        self.activity_module.bind(
            on_activity_result=self.on_activity_result
        )

        Logger.info("TableScanMedia: Initialized")


    # ==========================================
    # ERROR HANDLING
    # ==========================================

    def report_error(self, message):

        message = str(message)

        Logger.error(
            f"TableScanMedia: {message}"
        )

        Clock.schedule_once(
            lambda dt, msg=message:
                self.on_error(msg),
            0
        )


    # ==========================================
    # NATIVE ANDROID GALLERY
    # ==========================================

    def open_gallery(self):

        if platform != "android":

            self.report_error(
                "Native gallery requires Android."
            )

            return

        try:

            Intent = self.autoclass(
                "android.content.Intent"
            )

            intent = Intent(
                Intent.ACTION_OPEN_DOCUMENT
            )

            intent.setType("image/*")

            intent.addCategory(
                Intent.CATEGORY_OPENABLE
            )

            intent.addFlags(
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )

            self.activity.startActivityForResult(
                intent,
                self.GALLERY_REQUEST
            )

        except Exception as error:

            self.report_error(
                f"Gallery error: {error}"
            )


    # ==========================================
    # NATIVE ANDROID CAMERA
    # ==========================================

    def open_camera(self):

        Logger.info(
            "TableScanMedia: Camera button pressed"
        )

        if platform != "android":

            self.report_error(
                "Native camera requires Android."
            )

            return

        if self.camera_pending:
            return

        self.camera_pending = True

        try:

            self.launch_camera()

        except Exception as error:

            self.camera_pending = False

            self.report_error(
                f"Camera launch error: {error}"
            )


    def _launch_camera(self):

        try:

            Logger.info(
                "TableScanMedia: Preparing camera"
            )

            Intent = self.autoclass(
                "android.content.Intent"
            )

            MediaStore = self.autoclass(
                "android.provider.MediaStore"
            )

            JavaFile = self.autoclass(
                "java.io.File"
            )

            ClipData = self.autoclass(
                "android.content.ClipData"
            )

            FileProvider = self.autoclass(
                "androidx.core.content.FileProvider"
            )

            cache_directory = Path(
                str(
                    self.activity
                    .getCacheDir()
                    .getAbsolutePath()
                )
            )

            camera_directory = (
                cache_directory / "camera_images"
            )

            camera_directory.mkdir(
                parents=True,
                exist_ok=True
            )

            self.camera_file = (
                camera_directory
                / f"tablescan_{uuid4().hex}.jpg"
            )

            self.camera_file.touch()

            authority = (
                str(self.activity.getPackageName())
                + ".files"
            )

            Logger.info(
                f"TableScanMedia: Authority {authority}"
            )

            self.camera_uri = (
                FileProvider.getUriForFile(
                    self.activity,
                    authority,
                    JavaFile(str(self.camera_file))
                )
            )

            if self.camera_uri is None:

                raise RuntimeError(
                    "Could not create camera URI."
                )

            intent = Intent(
                MediaStore.ACTION_IMAGE_CAPTURE
            )

            intent.putExtra(
                MediaStore.EXTRA_OUTPUT,
                self.camera_uri
            )

            intent.setClipData(
                ClipData.newRawUri(
                    "TableScan Camera",
                    self.camera_uri
                )
            )

            intent.addFlags(
                Intent.FLAG_GRANT_READ_URI_PERMISSION
                | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            )

            Logger.info(
                "TableScanMedia: Starting camera activity"
            )

            self.activity.startActivityForResult(
                intent,
                self.CAMERA_REQUEST
            )

            Logger.info(
                "TableScanMedia: Camera intent launched"
            )

        except Exception as error:

            traceback.print_exc()

            self.cleanup_camera()

            self.report_error(
                f"Unable to open camera: {error}"
            )


    # ==========================================
    # ACTIVITY RESULT
    # ==========================================

    def on_activity_result(
        self,
        request_code,
        result_code,
        data
    ):

        if request_code not in (
            self.GALLERY_REQUEST,
            self.CAMERA_REQUEST
        ):
            return

        Logger.info(
            f"TableScanMedia: Result "
            f"{request_code}, {result_code}"
        )

        Activity = self.autoclass(
            "android.app.Activity"
        )

        if result_code != Activity.RESULT_OK:

            if request_code == self.CAMERA_REQUEST:

                self.cleanup_camera()

            self.report_error(
                "Image selection cancelled."
            )

            return

        try:

            if request_code == self.GALLERY_REQUEST:

                if data is None:

                    raise ValueError(
                        "No gallery image returned."
                    )

                uri = data.getData()

                if uri is None:

                    raise ValueError(
                        "Invalid gallery image URI."
                    )

                image_path = self.copy_uri(uri)

            else:

                if self.camera_file is None:

                    raise RuntimeError(
                        "Camera file is missing."
                    )

                if not self.camera_file.is_file():

                    raise RuntimeError(
                        "Camera image was not saved."
                    )

                if self.camera_file.stat().st_size == 0:

                    raise RuntimeError(
                        "Camera returned an empty image."
                    )

                image_path = self.copy_uri(
                    self.camera_uri
                )

            Logger.info(
                f"TableScanMedia: Image ready {image_path}"
            )

            Clock.schedule_once(
                lambda dt, path=image_path:
                    self.on_image(path),
                0
            )

        except Exception as error:

            traceback.print_exc()

            self.report_error(
                f"Image processing error: {error}"
            )

        finally:

            if request_code == self.CAMERA_REQUEST:

                self.cleanup_camera()


    # ==========================================
    # COPY CONTENT URI
    # ==========================================

    def copy_uri(self, uri):

        FileOutputStream = self.autoclass(
            "java.io.FileOutputStream"
        )

        FileUtils = self.autoclass(
            "android.os.FileUtils"
        )

        resolver = (
            self.activity.getContentResolver()
        )

        cache_directory = Path(
            str(
                self.activity
                .getCacheDir()
                .getAbsolutePath()
            )
        )

        destination = (
            cache_directory
            / f"{uuid4().hex}.jpg"
        )

        input_stream = resolver.openInputStream(uri)

        if input_stream is None:

            raise IOError(
                "Could not open selected image."
            )

        output_stream = None

        try:

            output_stream = FileOutputStream(
                str(destination)
            )

            FileUtils.copy(
                input_stream,
                output_stream
            )

        finally:

            input_stream.close()

            if output_stream is not None:

                output_stream.close()

        if destination.stat().st_size == 0:

            destination.unlink(missing_ok=True)

            raise IOError(
                "Selected image is empty."
            )

        return str(destination)


    # ==========================================
    # CLEANUP TEMPORARY CAMERA FILE
    # ==========================================

    def cleanup_camera(self):

        if self.camera_uri is not None:

            try:

                Intent = self.autoclass(
                    "android.content.Intent"
                )

                self.activity.revokeUriPermission(
                    self.camera_uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                    | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )

            except Exception as error:

                Logger.warning(
                    f"TableScanMedia: URI cleanup: {error}"
                )

        if self.camera_file is not None:

            try:

                self.camera_file.unlink(
                    missing_ok=True
                )

            except Exception as error:

                Logger.warning(
                    f"TableScanMedia: File cleanup: {error}"
                )

        self.camera_uri = None
        self.camera_file = None
        self.camera_pending = False
