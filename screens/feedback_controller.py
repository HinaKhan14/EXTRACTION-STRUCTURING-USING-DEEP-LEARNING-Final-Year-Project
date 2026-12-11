
from pathlib import Path

from kivy.app import App
from kivy.clock import Clock

from screens.loading_dialog import LoadingDialog
from screens.error_dialog import ErrorDialog

from services.error_service import ErrorService


class FeedbackController:

    def __init__(self, scanner):

        self.scanner = scanner

        self.loading_dialog = None

        self.error_dialog = None

        self.operation = None

        self.finish_event = None

        app = App.get_running_app()

        log_directory = (
            Path(app.user_data_dir)
            / "logs"
        )

        self.error_service = ErrorService(
            log_directory
        )

        self.scanner.bind(
            is_processing=self.on_processing_changed,
            is_exporting=self.on_exporting_changed,
            status=self.on_status_changed
        )

        print(
            "[FEEDBACK] Controller initialized.",
            flush=True
        )

    # ======================================
    # SHOW LOADING
    # ======================================

    def show_loading(self, operation):

        self.dismiss_loading()

        self.dismiss_error()

        self.operation = operation

        self.loading_dialog = LoadingDialog(
            operation=operation
        )

        initial_message = (
            "Preparing Excel export..."
            if operation == "export"
            else "Preparing selected image..."
        )

        self.loading_dialog.update_message(
            initial_message
        )

        self.loading_dialog.open()

    # ======================================
    # DISMISS LOADING
    # ======================================

    def dismiss_loading(self):

        if self.loading_dialog is not None:

            self.loading_dialog.dismiss()

            self.loading_dialog = None

    def dismiss_error(self):

        if self.error_dialog is not None:

            self.error_dialog.dismiss()

            self.error_dialog = None

    # ======================================
    # PROCESSING STATE
    # ======================================

    def on_processing_changed(
        self,
        widget,
        busy
    ):

        if busy:

            self.cancel_pending_finish()

            self.show_loading(
                "conversion"
            )

        else:

            self.schedule_finish(
                "conversion"
            )

    # ======================================
    # EXPORT STATE
    # ======================================

    def on_exporting_changed(
        self,
        widget,
        busy
    ):

        if busy:

            self.cancel_pending_finish()

            self.show_loading(
                "export"
            )

        else:

            self.schedule_finish(
                "export"
            )

    # ======================================
    # LIVE STATUS
    # ======================================

    def on_status_changed(
        self,
        widget,
        status
    ):

        if self.loading_dialog is not None:

            self.loading_dialog.update_message(
                status
            )

    # ======================================
    # FINISH SCHEDULING
    # ======================================

    def cancel_pending_finish(self):

        if self.finish_event is not None:

            self.finish_event.cancel()

            self.finish_event = None

    def schedule_finish(self, operation):

        self.cancel_pending_finish()

        self.finish_event = Clock.schedule_once(
            lambda dt:
            self.finish_operation(operation),
            0
        )

    # ======================================
    # OPERATION COMPLETED
    # ======================================

    def finish_operation(self, operation):

        self.finish_event = None

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        if self.operation != operation:

            return

        self.dismiss_loading()

        status = str(
            self.scanner.status
        )

        self.operation = None

        if operation == "conversion":

            successful = (
                self.scanner.has_ocr_result
            )

        else:

            successful = (
                self.scanner.has_export
            )

        if successful:

            print(
                "[FEEDBACK] Operation completed:",
                operation,
                flush=True
            )

            return

        # If the operation did not produce
        # a result, show an error dialog.

        self.show_error(
            operation,
            status
        )

    # ======================================
    # ERROR HANDLING
    # ======================================

    def show_error(self, operation, error):

        self.dismiss_loading()

        self.dismiss_error()

        self.error_service.log_error(
            operation,
            error
        )

        details = (
            self.error_service
            .get_friendly_error(error)
        )

        retry_callback = None

        if operation == "conversion":

            image_path = (
                self.scanner.original_image_path
            )

            if (
                image_path
                and Path(image_path).is_file()
                and not self.scanner.is_restored_scan
            ):

                retry_callback = (
                    self.retry_conversion
                )

        elif operation == "export":

            if self.scanner.has_ocr_result:

                retry_callback = (
                    self.retry_export
                )

        self.error_dialog = ErrorDialog(
            error_details=details,
            retry_callback=retry_callback
        )

        self.error_dialog.open()

    # ======================================
    # RETRY CONVERSION
    # ======================================

    def retry_conversion(self):

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        if self.scanner.has_image:

            self.scanner.extract_table()

    # ======================================
    # RETRY EXPORT
    # ======================================

    def retry_export(self):

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        if self.scanner.has_ocr_result:

            self.scanner.open_export_dialog()

    # ======================================
    # CLEANUP
    # ======================================

    def shutdown(self):

        self.cancel_pending_finish()

        self.dismiss_loading()

        self.dismiss_error()

        self.scanner.unbind(
            is_processing=self.on_processing_changed,
            is_exporting=self.on_exporting_changed,
            status=self.on_status_changed
        )
