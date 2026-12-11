
from kivy.metrics import dp

from kivy.uix.screenmanager import Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.textinput import TextInput
from kivy.uix.switch import Switch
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

    DANGER,

    WHITE

)


class SettingsScreen(Screen):

    def __init__(
        self,
        scanner=None,
        settings_service=None,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.scanner = scanner

        self.settings_service = settings_service

        self.inputs = {}

        self.switches = {}

        self.build_interface()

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

        scroll.add_widget(
            self.container
        )

        self.build_header()

        self.build_recognition_settings()

        self.build_image_settings()

        self.build_export_settings()

        self.build_storage_information()

        self.build_about_section()

        self.build_footer(background)

    # ======================================
    # CREATE CARD
    # ======================================

    def create_card(self, title, height):

        card = AppCard(
            orientation="vertical",
            background_color=WHITE,
            padding=dp(12),
            spacing=dp(8),
            size_hint_y=None,
            height=dp(height)
        )

        card.add_widget(
            app_label(
                title,
                font_size=18,
                bold=True,
                height=32
            )
        )

        return card

    # ======================================
    # CREATE INPUT
    # ======================================

    def create_input(
        self,
        key,
        hint="",
        numeric=False
    ):

        field = TextInput(

            multiline=False,

            hint_text=hint,

            size_hint_y=None,

            height=dp(45),

            font_size="14sp",

            padding=[dp(10), dp(10)],

            background_normal="",

            background_active="",

            background_color=(
                0.94, 0.97, 0.95, 1
            ),

            foreground_color=TEXT_PRIMARY

        )

        if numeric:

            field.input_filter = "int"

        self.inputs[key] = field

        return field

    # ======================================
    # CREATE SWITCH ROW
    # ======================================

    def create_switch_row(
        self,
        key,
        title
    ):

        row = BoxLayout(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(48),
            spacing=dp(5)
        )

        row.add_widget(
            app_label(
                title,
                font_size=13,
                height=48,
                wrap=True
            )
        )

        switch = Switch(
            size_hint_x=None,
            width=dp(65)
        )

        self.switches[key] = switch

        row.add_widget(switch)

        return row

    # ======================================
    # HEADER
    # ======================================

    def build_header(self):

        self.container.add_widget(
            app_label(
                "Settings",
                font_size=28,
                color=PRIMARY_DARK,
                bold=True,
                height=45
            )
        )

        self.container.add_widget(
            app_label(
                "Customize your TableScan experience.",
                font_size=13,
                color=TEXT_SECONDARY,
                height=35,
                wrap=True
            )
        )

    # ======================================
    # RECOGNITION PREFERENCES
    # ======================================

    def build_recognition_settings(self):

        card = self.create_card(
            "Recognition Preferences",
            330
        )

        card.add_widget(
            app_label(
                "Default Recognition Mode",
                font_size=13,
                height=25
            )
        )

        self.mode_spinner = Spinner(

            text="Printed Text",

            values=(

                "Printed Text",

                "Handwritten Numbers",

                "Mixed Table"

            ),

            size_hint_y=None,

            height=dp(48),

            font_size="14sp",

            background_normal="",

            background_color=PRIMARY_LIGHT,

            color=PRIMARY_DARK

        )

        card.add_widget(
            self.mode_spinner
        )

        card.add_widget(
            app_label(
                "Default Handwritten Columns",
                font_size=13,
                height=25
            )
        )

        card.add_widget(
            self.create_input(
                "handwritten_columns",
                "Example: 3, 4"
            )
        )

        card.add_widget(
            app_label(
                "Default Header Rows",
                font_size=13,
                height=25
            )
        )

        card.add_widget(
            self.create_input(
                "header_rows",
                "1",
                numeric=True
            )
        )

        self.container.add_widget(card)

    # ======================================
    # IMAGE PROCESSING PREFERENCES
    # ======================================

    def build_image_settings(self):

        card = self.create_card(
            "Image Processing",
            295
        )

        options = [

            (
                "preprocessing_enabled",
                "Automatic Image Enhancement"
            ),

            (
                "perspective_enabled",
                "Perspective Correction"
            ),

            (
                "deskew_enabled",
                "Automatic Deskew"
            ),

            (
                "enhancement_enabled",
                "Contrast Enhancement"
            )

        ]

        for key, title in options:

            card.add_widget(
                self.create_switch_row(
                    key,
                    title
                )
            )

        self.container.add_widget(card)

    # ======================================
    # EXCEL EXPORT PREFERENCES
    # ======================================

    def build_export_settings(self):

        card = self.create_card(
            "Excel Export",
            205
        )

        card.add_widget(
            app_label(
                "Default Export Filename",
                font_size=13,
                height=25
            )
        )

        card.add_widget(
            self.create_input(
                "export_filename",
                "TableScan_Export"
            )
        )

        card.add_widget(
            self.create_switch_row(
                "convert_numbers",
                "Convert Numeric Values"
            )
        )

        self.container.add_widget(card)

    # ======================================
    # LOCAL STORAGE
    # ======================================

    def build_storage_information(self):

        card = self.create_card(
            "Local Storage",
            220
        )

        self.scans_label = app_label(
            "Saved Scans: 0",
            height=30
        )

        self.cells_label = app_label(
            "Saved Cells: 0",
            height=30
        )

        self.exports_label = app_label(
            "Exported Scans: 0",
            height=30
        )

        self.storage_label = app_label(
            "Database: SQLite",
            font_size=12,
            color=TEXT_SECONDARY,
            height=40,
            wrap=True
        )

        card.add_widget(
            self.scans_label
        )

        card.add_widget(
            self.cells_label
        )

        card.add_widget(
            self.exports_label
        )

        card.add_widget(
            self.storage_label
        )

        self.container.add_widget(card)

    # ======================================
    # ABOUT TABLESCAN
    # ======================================

    def build_about_section(self):

        card = self.create_card(
            "About TableScan",
            230
        )

        details = [

            "Version: 0.1.0",

            "AI Table Detection & Extraction",

            "OpenCV | Tesseract OCR | CNN",

            "Python | Kivy | SQLite",

            "Your preferences are stored locally."

        ]

        for text in details:

            card.add_widget(
                app_label(
                    text,
                    font_size=12,
                    color=TEXT_SECONDARY,
                    height=25
                )
            )

        self.container.add_widget(card)

    # ======================================
    # FIXED FOOTER
    # ======================================

    def build_footer(self, background):

        footer = AppCard(
            orientation="vertical",
            background_color=WHITE,
            padding=dp(10),
            spacing=dp(5),
            size_hint_y=None,
            height=dp(145)
        )

        self.status_label = app_label(
            "",
            font_size=12,
            color=PRIMARY_DARK,
            height=25,
            align="center",
            wrap=True
        )

        footer.add_widget(
            self.status_label
        )

        save_button = AppButton(
            text="Save Settings"
        )

        save_button.bind(
            on_release=lambda button:
            self.save_settings()
        )

        footer.add_widget(save_button)

        reset_button = AppButton(
            text="Reset to Defaults",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        reset_button.height = dp(40)

        reset_button.bind(
            on_release=lambda button:
            self.confirm_reset()
        )

        footer.add_widget(reset_button)

        background.add_widget(footer)

    # ======================================
    # LOAD SETTINGS INTO FORM
    # ======================================

    def load_form(self):

        settings = (
            self.settings_service
            .get_all_settings()
        )

        self.mode_spinner.text = settings[
            "recognition_mode"
        ]

        for key, field in self.inputs.items():

            field.text = str(
                settings[key]
            )

        for key, switch in self.switches.items():

            switch.active = settings[key]

        self.status_label.text = (
            self.settings_service.load_warning
        )

    # ======================================
    # COLLECT SETTINGS
    # ======================================

    def collect_settings(self):

        settings = {

            "recognition_mode":
            self.mode_spinner.text

        }

        for key, field in self.inputs.items():

            settings[key] = field.text

        for key, switch in self.switches.items():

            settings[key] = switch.active

        return settings

    # ======================================
    # SAVE SETTINGS
    # ======================================

    def save_settings(self):

        try:

            settings = self.collect_settings()

            self.settings_service.save_settings(
                settings
            )

            applied = (
                self.settings_service
                .apply_to_scanner(
                    self.scanner
                )
            )

            self.load_form()

            self.status_label.color = PRIMARY

            self.status_label.text = (
                "Settings saved successfully."
            )

            message = (
                "Your preferences have been saved."
            )

            if not applied:

                message += (
                    "\nRecognition defaults will "
                    "apply to your next new scan."
                )

            self.show_message(
                "Settings Saved",
                message
            )

        except Exception as error:

            self.status_label.color = DANGER

            self.status_label.text = (
                "Unable to save settings."
            )

            self.show_message(
                "Settings Error",
                str(error)
            )

    # ======================================
    # RESET CONFIRMATION
    # ======================================

    def confirm_reset(self):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(10)
        )

        content.add_widget(
            app_label(
                "Restore all default preferences? "
                "Your saved scans will not be deleted.",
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

        reset = AppButton(
            text="Reset",
            fill_color=DANGER
        )

        buttons.add_widget(cancel)

        buttons.add_widget(reset)

        content.add_widget(buttons)

        popup = Popup(
            title="Reset Settings",
            content=content,
            size_hint=(0.9, None),
            height=dp(245),
            auto_dismiss=False
        )

        cancel.bind(
            on_release=lambda button:
            popup.dismiss()
        )

        def perform_reset(button):

            popup.dismiss()

            self.reset_settings()

        reset.bind(
            on_release=perform_reset
        )

        popup.open()

    # ======================================
    # RESET SETTINGS
    # ======================================

    def reset_settings(self):

        try:

            self.settings_service.reset_settings()

            self.settings_service.apply_to_scanner(
                self.scanner
            )

            self.load_form()

            self.status_label.color = PRIMARY

            self.status_label.text = (
                "Default settings restored."
            )

        except Exception as error:

            self.show_message(
                "Reset Error",
                str(error)
            )

    # ======================================
    # STORAGE STATISTICS
    # ======================================

    def refresh_storage(self):

        history = getattr(
            self.scanner,
            "scan_history",
            None
        )

        if history is None:

            self.storage_label.text = (
                "Database unavailable."
            )

            return

        try:

            statistics = (
                history.get_statistics()
            )

            self.scans_label.text = (
                "Saved Scans: "
                + str(statistics["total_scans"])
            )

            self.cells_label.text = (
                "Saved Cells: "
                + str(statistics["total_cells"])
            )

            self.exports_label.text = (
                "Exported Scans: "
                + str(statistics["exported_scans"])
            )

            self.storage_label.text = (
                "Database: SQLite | Local storage"
            )

        except Exception as error:

            self.storage_label.text = (
                "Unable to read database statistics."
            )

            print(
                "[SETTINGS]",
                error,
                flush=True
            )

    # ======================================
    # MESSAGE POPUP
    # ======================================

    def show_message(self, title, message):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(12),
            spacing=dp(10)
        )

        content.add_widget(
            app_label(
                message,
                height=110,
                wrap=True,
                align="center"
            )
        )

        close_button = AppButton(
            text="OK"
        )

        content.add_widget(close_button)

        popup = Popup(
            title=title,
            content=content,
            size_hint=(0.9, None),
            height=dp(265)
        )

        close_button.bind(
            on_release=lambda button:
            popup.dismiss()
        )

        popup.open()

    # ======================================
    # SCREEN LIFECYCLE
    # ======================================

    def on_pre_enter(self, *args):

        self.load_form()

        self.refresh_storage()
