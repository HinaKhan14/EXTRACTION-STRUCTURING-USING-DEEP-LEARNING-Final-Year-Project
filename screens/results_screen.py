
from pathlib import Path

from kivy.clock import Clock
from kivy.metrics import dp

from kivy.uix.screenmanager import Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.image import Image
from kivy.uix.textinput import TextInput
from kivy.uix.popup import Popup

from screens.theme import (
    AppCard,
    AppButton,
    app_label,
    PRIMARY,
    PRIMARY_DARK,
    PRIMARY_LIGHT,
    BACKGROUND,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WHITE,
    WARNING
)


class ResultsScreen(Screen):

    def __init__(self, scanner=None, **kwargs):

        super().__init__(**kwargs)

        self.scanner = scanner

        self.cell_widgets = {}

        self.build_interface()

        self.refresh_trigger = Clock.create_trigger(
            self.refresh_results,
            0
        )

        self.scanner.bind(
            review_count=self.refresh_summary,
            has_export=self.refresh_export_status,
            export_filename=self.refresh_export_status,
            is_exporting=self.update_busy_state,
            database_status=self.refresh_summary,
            status=self.refresh_status
        )

    # ======================================
    # BUILD INTERFACE
    # ======================================

    def build_interface(self):

        background = AppCard(
            orientation="vertical",
            background_color=BACKGROUND
        )

        self.add_widget(background)

        scroll = ScrollView(
            do_scroll_x=False,
            do_scroll_y=True,
            bar_width=dp(5)
        )

        background.add_widget(scroll)

        self.container = BoxLayout(
            orientation="vertical",
            padding=dp(14),
            spacing=dp(12),
            size_hint_y=None
        )

        self.container.bind(
            minimum_height=
            self.container.setter("height")
        )

        scroll.add_widget(self.container)

        self.build_header()

        self.build_success_card()

        self.build_preview()

        self.build_statistics()

        self.build_recognition_summary()

        self.build_table_editor()

        self.build_export_status()

        self.build_footer(background)

    # ======================================
    # HEADER
    # ======================================

    def build_header(self):

        self.container.add_widget(
            app_label(
                "Scan Results",
                font_size=28,
                color=PRIMARY_DARK,
                bold=True,
                height=45
            )
        )

        self.container.add_widget(
            app_label(
                "Review and export your extracted table.",
                font_size=13,
                color=TEXT_SECONDARY,
                height=32,
                wrap=True
            )
        )

    # ======================================
    # SUCCESS CARD
    # ======================================

    def build_success_card(self):

        card = AppCard(
            orientation="vertical",
            background_color=PRIMARY_LIGHT,
            padding=dp(12),
            spacing=dp(4),
            size_hint_y=None,
            height=dp(105)
        )

        self.success_title = app_label(
            "Extraction Complete",
            font_size=20,
            color=PRIMARY_DARK,
            bold=True,
            height=35
        )

        self.saved_status = app_label(
            "",
            font_size=12,
            color=PRIMARY,
            height=40,
            wrap=True
        )

        card.add_widget(self.success_title)

        card.add_widget(self.saved_status)

        self.container.add_widget(card)

    # ======================================
    # IMAGE PREVIEW
    # ======================================

    def build_preview(self):

        card = AppCard(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(8),
            size_hint_y=None,
            height=dp(295)
        )

        card.add_widget(
            app_label(
                "Table Preview",
                font_size=18,
                bold=True,
                height=32
            )
        )

        self.preview = Image(
            fit_mode="contain",
            size_hint_y=None,
            height=dp(185)
        )

        card.add_widget(self.preview)

        buttons = BoxLayout(
            spacing=dp(5),
            size_hint_y=None,
            height=dp(38)
        )

        self.preview_buttons = {}

        for mode in (
            "Original",
            "Enhanced",
            "Detected"
        ):

            button = AppButton(
                text=mode,
                fill_color=PRIMARY_LIGHT,
                color=PRIMARY_DARK
            )

            button.height = dp(38)

            button.font_size = "12sp"

            button.bind(
                on_release=lambda widget,
                selected_mode=mode:
                self.show_preview(selected_mode)
            )

            self.preview_buttons[mode] = button

            buttons.add_widget(button)

        card.add_widget(buttons)

        self.container.add_widget(card)

    def show_preview(self, mode):

        paths = {

            "Original":
            self.scanner.original_image_path,

            "Enhanced":
            self.scanner.enhanced_image_path,

            "Detected":
            self.scanner.result_image_path

        }

        path = paths.get(mode, "")

        if path and Path(path).is_file():

            self.preview.source = path

        else:

            self.preview.source = ""

        for name, button in (
            self.preview_buttons.items()
        ):

            candidate = paths.get(name, "")

            button.disabled = not bool(
                candidate
                and Path(candidate).is_file()
            )

            button.fill_color = (
                PRIMARY
                if name == mode
                else PRIMARY_LIGHT
            )

            button.color = (
                WHITE
                if name == mode
                else PRIMARY_DARK
            )

    # ======================================
    # STATISTICS
    # ======================================

    def build_statistics(self):

        statistics = GridLayout(
            cols=3,
            spacing=dp(8),
            size_hint_y=None,
            height=dp(100)
        )

        self.stat_labels = {}

        for title in (
            "Rows",
            "Columns",
            "Cells"
        ):

            card = AppCard(
                orientation="vertical",
                background_color=PRIMARY_LIGHT,
                padding=dp(8)
            )

            value = app_label(
                "0",
                font_size=26,
                color=PRIMARY_DARK,
                bold=True,
                height=48,
                align="center"
            )

            card.add_widget(value)

            card.add_widget(
                app_label(
                    title,
                    font_size=12,
                    color=TEXT_SECONDARY,
                    height=25,
                    align="center"
                )
            )

            self.stat_labels[title] = value

            statistics.add_widget(card)

        self.container.add_widget(statistics)

    # ======================================
    # RECOGNITION SUMMARY
    # ======================================

    def build_recognition_summary(self):

        card = AppCard(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(4),
            size_hint_y=None,
            height=dp(180)
        )

        card.add_widget(
            app_label(
                "Recognition Summary",
                font_size=18,
                bold=True,
                height=32
            )
        )

        self.ocr_label = app_label(
            "OCR Cells: 0",
            height=30
        )

        self.cnn_label = app_label(
            "CNN Cells: 0",
            height=30
        )

        self.review_label = app_label(
            "Pending Reviews: 0",
            color=WARNING,
            bold=True,
            height=30
        )

        card.add_widget(self.ocr_label)

        card.add_widget(self.cnn_label)

        card.add_widget(self.review_label)

        self.container.add_widget(card)

    # ======================================
    # EDITABLE TABLE
    # ======================================

    def build_table_editor(self):

        card = AppCard(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(8),
            size_hint_y=None,
            height=dp(510)
        )

        card.add_widget(
            app_label(
                "Editable Table",
                font_size=19,
                bold=True,
                height=32
            )
        )

        card.add_widget(
            app_label(
                "Tap any cell to correct its value.",
                font_size=13,
                color=TEXT_SECONDARY,
                height=30
            )
        )

        card.add_widget(
            app_label(
                "Orange: Review required | Purple: CNN",
                font_size=11,
                color=TEXT_SECONDARY,
                height=25,
                wrap=True
            )
        )

        table_scroll = ScrollView(
            do_scroll_x=True,
            do_scroll_y=True,
            size_hint_y=None,
            height=dp(270),
            bar_width=dp(5),
            scroll_type=["bars", "content"]
        )

        self.table_grid = GridLayout(
            cols=1,
            size_hint=(None, None),
            spacing=dp(2),
            padding=dp(2)
        )

        self.table_grid.bind(
            minimum_width=
            self.table_grid.setter("width"),

            minimum_height=
            self.table_grid.setter("height")
        )

        table_scroll.add_widget(
            self.table_grid
        )

        card.add_widget(table_scroll)

        self.review_button = AppButton(
            text="Confirm Manual Review",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        self.review_button.bind(
            on_release=lambda button:
            self.confirm_review()
        )

        card.add_widget(self.review_button)

        self.copy_button = AppButton(
            text="Copy Table Data",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        self.copy_button.bind(
            on_release=lambda button:
            self.scanner.copy_table_data()
        )

        card.add_widget(self.copy_button)

        self.container.add_widget(card)

    # ======================================
    # CELL COLORS
    # ======================================

    def get_cell_color(self, row, column):

        try:

            cell = self.scanner.detected_data[
                row
            ][column]

        except (IndexError, TypeError):

            cell = {}

        if cell.get("needs_review"):

            return (1, 0.91, 0.72, 1)

        if cell.get("engine") == "cnn":

            return (0.91, 0.86, 0.98, 1)

        if row < self.scanner.exported_header_rows:

            return PRIMARY_LIGHT

        return WHITE

    # ======================================
    # POPULATE TABLE
    # ======================================

    def populate_table(self):

        self.table_grid.clear_widgets()

        self.cell_widgets.clear()

        data = self.scanner.structured_data

        if not data:

            self.table_grid.cols = 1

            return

        self.table_grid.cols = max(
            len(row) for row in data
        )

        for row_index, row in enumerate(data):

            for col_index, value in enumerate(row):

                cell = TextInput(
                    text=str(value),
                    multiline=False,
                    size_hint=(None, None),
                    width=dp(115),
                    height=dp(48),
                    font_size="14sp",
                    padding=[dp(8), dp(12)],
                    foreground_color=TEXT_PRIMARY,
                    background_normal="",
                    background_active="",
                    background_color=
                    self.get_cell_color(
                        row_index,
                        col_index
                    ),
                    disabled=self.scanner.is_exporting
                )

                cell.bind(
                    text=lambda widget, text,
                    r=row_index,
                    c=col_index:
                    self.update_cell(r, c, text)
                )

                self.cell_widgets[
                    (row_index, col_index)
                ] = cell

                self.table_grid.add_widget(cell)

    # ======================================
    # UPDATE CELL
    # ======================================

    def update_cell(self, row, column, text):

        if self.scanner.is_exporting:

            return

        # Use the existing scanner method.
        # This preserves SQLite auto-saving.

        self.scanner.update_cell(
            row,
            column,
            text
        )

        # Keep the original scanner editor in sync.

        original_widget = (
            self.scanner.cell_widgets.get(
                (row, column)
            )
        )

        if (
            original_widget is not None
            and original_widget.text != text
        ):

            original_widget.text = text

        self.refresh_summary()

    # ======================================
    # MANUAL REVIEW
    # ======================================

    def confirm_review(self):

        if not self.scanner.review_count:

            return

        content = BoxLayout(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(10)
        )

        content.add_widget(
            app_label(
                "Confirm that you have checked "
                "all extracted table values.",
                height=85,
                wrap=True,
                align="center"
            )
        )

        buttons = BoxLayout(
            spacing=dp(8),
            size_hint_y=None,
            height=dp(48)
        )

        cancel = AppButton(
            text="Cancel",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        confirm = AppButton(
            text="Confirm"
        )

        buttons.add_widget(cancel)

        buttons.add_widget(confirm)

        content.add_widget(buttons)

        popup = Popup(
            title="Confirm Manual Review",
            content=content,
            size_hint=(0.9, None),
            height=dp(245),
            auto_dismiss=False
        )

        cancel.bind(
            on_release=lambda button:
            popup.dismiss()
        )

        def complete_review(button):

            self.scanner.mark_all_reviewed()

            self.refresh_summary()

            popup.dismiss()

        confirm.bind(
            on_release=complete_review
        )

        popup.open()

    # ======================================
    # EXPORT STATUS
    # ======================================

    def build_export_status(self):

        card = AppCard(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(6),
            size_hint_y=None,
            height=dp(265)
        )

        card.add_widget(
            app_label(
                "Excel Export",
                font_size=18,
                bold=True,
                height=32
            )
        )

        self.export_status = app_label(
            "No Excel file exported yet.",
            font_size=13,
            color=TEXT_SECONDARY,
            height=45,
            wrap=True
        )

        card.add_widget(self.export_status)

        self.open_file_button = AppButton(
            text="Open Excel File",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK,
            disabled=True
        )

        self.open_file_button.bind(
            on_release=lambda button:
            self.scanner.open_excel_file()
        )

        card.add_widget(self.open_file_button)

        self.open_folder_button = AppButton(
            text="Open Export Folder",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK,
            disabled=True
        )

        self.open_folder_button.bind(
            on_release=lambda button:
            self.scanner.open_export_folder()
        )

        card.add_widget(self.open_folder_button)

        self.copy_path_button = AppButton(
            text="Copy File Path",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK,
            disabled=True
        )

        self.copy_path_button.bind(
            on_release=lambda button:
            self.scanner.copy_export_path()
        )

        card.add_widget(self.copy_path_button)

        self.container.add_widget(card)

    # ======================================
    # FIXED FOOTER
    # ======================================

    def build_footer(self, background):

        footer = AppCard(
            orientation="vertical",
            padding=dp(10),
            spacing=dp(5),
            size_hint_y=None,
            height=dp(155)
        )

        self.status_label = app_label(
            "",
            font_size=11,
            color=PRIMARY_DARK,
            height=35,
            align="center",
            wrap=True
        )

        footer.add_widget(self.status_label)

        self.export_button = AppButton(
            text="Export Excel"
        )

        self.export_button.bind(
            on_release=lambda button:
            self.scanner.open_export_dialog()
        )

        footer.add_widget(self.export_button)

        self.new_scan_button = AppButton(
            text="Start Another Scan",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        self.new_scan_button.height = dp(40)

        self.new_scan_button.bind(
            on_release=lambda button:
            self.start_new_scan()
        )

        footer.add_widget(self.new_scan_button)

        background.add_widget(footer)

    # ======================================
    # REFRESH SUMMARY
    # ======================================

    def refresh_summary(self, *args):

        self.stat_labels["Rows"].text = str(
            self.scanner.total_rows
        )

        self.stat_labels["Columns"].text = str(
            self.scanner.total_columns
        )

        self.stat_labels["Cells"].text = str(
            self.scanner.total_cells
        )

        self.ocr_label.text = (
            f"OCR Cells: {self.scanner.ocr_count}"
        )

        self.cnn_label.text = (
            f"CNN Cells: {self.scanner.cnn_count}"
        )

        self.review_label.text = (
            "Pending Reviews: "
            f"{self.scanner.review_count}"
        )

        self.review_label.color = (
            WARNING
            if self.scanner.review_count
            else PRIMARY
        )

        self.saved_status.text = (
            self.scanner.database_status
        )

        self.review_button.disabled = (
            not self.scanner.review_count
            or self.scanner.is_exporting
        )

        for position, widget in (
            self.cell_widgets.items()
        ):

            row, column = position

            widget.background_color = (
                self.get_cell_color(
                    row,
                    column
                )
            )

    # ======================================
    # REFRESH EXPORT INFORMATION
    # ======================================

    def refresh_export_status(self, *args):

        has_file = bool(
            self.scanner.has_export
            and self.scanner.export_path
            and Path(
                self.scanner.export_path
            ).is_file()
        )

        if has_file:

            self.export_status.text = (
                "Excel file ready:\n"
                + self.scanner.export_filename
            )

            self.export_status.color = PRIMARY

        else:

            self.export_status.text = (
                "No current Excel file exported."
            )

            self.export_status.color = (
                TEXT_SECONDARY
            )

        busy = self.scanner.is_exporting

        self.open_file_button.disabled = (
            not has_file or busy
        )

        self.open_folder_button.disabled = (
            not has_file or busy
        )

        self.copy_path_button.disabled = (
            not has_file or busy
        )

    # ======================================
    # BUSY STATE
    # ======================================

    def update_busy_state(self, *args):

        busy = bool(
            self.scanner.is_processing
            or self.scanner.is_exporting
        )

        self.export_button.disabled = (
            busy
            or not self.scanner.has_ocr_result
        )

        self.export_button.text = (
            "Exporting..."
            if self.scanner.is_exporting
            else "Export Excel"
        )

        self.new_scan_button.disabled = busy

        self.copy_button.disabled = (
            busy
            or not self.scanner.has_ocr_result
        )

        self.review_button.disabled = (
            busy
            or not self.scanner.review_count
        )

        for cell in self.cell_widgets.values():

            cell.disabled = busy

        self.refresh_export_status()

    def refresh_status(self, *args):

        self.status_label.text = (
            self.scanner.status
        )

    # ======================================
    # START NEW SCAN
    # ======================================

    def start_new_scan(self):

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        self.scanner.remove_image()

        self.manager.current = "scanner"

        if "main_scroll" in self.scanner.ids:

            self.scanner.ids.main_scroll.scroll_y = 1

    # ======================================
    # REFRESH COMPLETE RESULTS
    # ======================================

    def refresh_results(self, *args):

        self.success_title.text = (
            "Saved Scan"
            if self.scanner.is_restored_scan
            else "Extraction Complete"
        )

        self.populate_table()

        self.refresh_summary()

        self.refresh_export_status()

        self.refresh_status()

        self.update_busy_state()

        if self.scanner.result_image_path:

            self.show_preview("Detected")

        elif self.scanner.enhanced_image_path:

            self.show_preview("Enhanced")

        else:

            self.show_preview("Original")

    # ======================================
    # SCREEN LIFECYCLE
    # ======================================

    def on_pre_enter(self, *args):

        self.refresh_results()
