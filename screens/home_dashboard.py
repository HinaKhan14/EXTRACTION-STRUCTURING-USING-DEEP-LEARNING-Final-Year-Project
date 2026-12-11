
from pathlib import Path
import traceback

from kivy.clock import Clock
from kivy.metrics import dp
from kivy.uix.screenmanager import Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.image import Image

from screens.theme import (
    AppCard,
    AppButton,
    app_label,
    PRIMARY,
    PRIMARY_DARK,
    PRIMARY_LIGHT,
    BACKGROUND,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WHITE
)


class HomeDashboard(Screen):

    def __init__(self, scanner=None, **kwargs):

        super().__init__(**kwargs)

        self.scanner = scanner

        self.build_interface()


    # ======================================
    # BUILD DASHBOARD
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
            bar_width=dp(4)
        )

        background.add_widget(scroll)

        self.container = BoxLayout(
            orientation="vertical",
            padding=dp(16),
            spacing=dp(14),
            size_hint_y=None
        )

        self.container.bind(
            minimum_height=
            self.container.setter("height")
        )

        scroll.add_widget(self.container)

        self.build_header()

        self.build_hero_card()

        self.build_quick_actions()

        self.build_statistics()

        self.build_recent_scans()

        self.build_footer()


    # ======================================
    # APPLICATION HEADER
    # ======================================

    def build_header(self):

        header = BoxLayout(
            orientation="horizontal",
            spacing=dp(12),
            size_hint_y=None,
            height=dp(65)
        )

        logo = AppCard(
            orientation="vertical",
            background_color=PRIMARY_DARK,
            size_hint_x=None,
            width=dp(58)
        )

        logo.add_widget(
            app_label(
                "TS",
                font_size=23,
                color=WHITE,
                bold=True,
                height=58,
                align="center"
            )
        )

        header.add_widget(logo)

        titles = BoxLayout(
            orientation="vertical"
        )

        titles.add_widget(
            app_label(
                "TableScan",
                font_size=28,
                color=PRIMARY_DARK,
                bold=True,
                height=38
            )
        )

        titles.add_widget(
            app_label(
                "AI Table Extractor",
                font_size=13,
                color=TEXT_SECONDARY,
                height=22
            )
        )

        header.add_widget(titles)

        self.container.add_widget(header)


    # ======================================
    # HERO CARD
    # ======================================

    def build_hero_card(self):

        hero = AppCard(
            orientation="vertical",
            background_color=PRIMARY_DARK,
            padding=dp(16),
            spacing=dp(10),
            size_hint_y=None,
            height=dp(215)
        )

        hero.add_widget(
            app_label(
                "Your tables, digitized.",
                font_size=24,
                color=WHITE,
                bold=True,
                height=60,
                wrap=True
            )
        )

        hero.add_widget(
            app_label(
                "Transform printed and handwritten "
                "tables into editable Excel spreadsheets.",
                font_size=14,
                color=PRIMARY_LIGHT,
                height=60,
                wrap=True
            )
        )

        start_button = AppButton(
            text="Start New Scan",
            fill_color=WHITE,
            color=PRIMARY_DARK
        )

        start_button.bind(
            on_release=lambda button:
            self.start_new_scan()
        )

        hero.add_widget(start_button)

        self.container.add_widget(hero)


    # ======================================
    # QUICK ACTIONS
    # ======================================

    def build_quick_actions(self):

        actions = GridLayout(
            cols=2,
            spacing=dp(10),
            size_hint_y=None,
            height=dp(140)
        )

        camera_card = self.create_action_card(
            title="Camera",
            description="Capture a table",
            button_text="Open Camera",
            callback=self.open_camera
        )

        gallery_card = self.create_action_card(
            title="Gallery",
            description="Upload an image",
            button_text="Choose Image",
            callback=self.open_gallery
        )

        actions.add_widget(camera_card)

        actions.add_widget(gallery_card)

        self.container.add_widget(actions)


    def create_action_card(
        self,
        title,
        description,
        button_text,
        callback
    ):

        card = AppCard(
            orientation="vertical",
            padding=dp(10),
            spacing=dp(5)
        )

        card.add_widget(
            app_label(
                title,
                font_size=20,
                color=PRIMARY_DARK,
                bold=True,
                height=32,
                align="center"
            )
        )

        card.add_widget(
            app_label(
                description,
                font_size=12,
                color=TEXT_SECONDARY,
                height=25,
                align="center"
            )
        )

        button = AppButton(
            text=button_text,
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        button.font_size = "12sp"

        button.bind(
            on_release=lambda widget:
            callback()
        )

        card.add_widget(button)

        return card


    # ======================================
    # STATISTICS
    # ======================================

    def build_statistics(self):

        self.container.add_widget(
            app_label(
                "Your Workspace",
                font_size=19,
                bold=True,
                height=32
            )
        )

        statistics = GridLayout(
            cols=2,
            spacing=dp(10),
            size_hint_y=None,
            height=dp(110)
        )

        scans_card, self.scans_label = (
            self.create_stat_card("Saved Scans")
        )

        exports_card, self.exports_label = (
            self.create_stat_card("Exported Scans")
        )

        statistics.add_widget(scans_card)

        statistics.add_widget(exports_card)

        self.container.add_widget(statistics)


    def create_stat_card(self, title):

        card = AppCard(
            orientation="vertical",
            background_color=PRIMARY_LIGHT,
            padding=dp(12),
            spacing=dp(4)
        )

        value = app_label(
            "0",
            font_size=32,
            color=PRIMARY_DARK,
            bold=True,
            height=48
        )

        card.add_widget(value)

        card.add_widget(
            app_label(
                title,
                font_size=13,
                color=TEXT_SECONDARY,
                height=25
            )
        )

        return card, value


    # ======================================
    # RECENT SCANS
    # ======================================

    def build_recent_scans(self):

        header = BoxLayout(
            orientation="horizontal",
            spacing=dp(8),
            size_hint_y=None,
            height=dp(42)
        )

        header.add_widget(
            app_label(
                "Recent Scans",
                font_size=19,
                bold=True,
                height=42
            )
        )

        view_all = AppButton(
            text="View All",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK,
            size_hint_x=None,
            width=dp(95)
        )

        view_all.height = dp(38)

        view_all.bind(
            on_release=lambda button:
            self.open_history()
        )

        header.add_widget(view_all)

        self.container.add_widget(header)

        self.recent_layout = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            size_hint_y=None
        )

        self.recent_layout.bind(
            minimum_height=
            self.recent_layout.setter("height")
        )

        self.container.add_widget(
            self.recent_layout
        )


    # ======================================
    # RECENT SCAN CARD
    # ======================================

    def create_recent_card(self, scan):

        card = AppCard(
            orientation="horizontal",
            padding=dp(10),
            spacing=dp(10),
            size_hint_y=None,
            height=dp(100)
        )

        thumbnail = AppCard(
            orientation="vertical",
            background_color=PRIMARY_LIGHT,
            size_hint_x=None,
            width=dp(65),
            padding=dp(4)
        )

        image_path = ""

        for candidate in (
            scan.get("original_image_path"),
            scan.get("result_image_path"),
            scan.get("enhanced_image_path")
        ):

            if candidate and Path(candidate).is_file():

                image_path = candidate

                break

        if image_path:

            thumbnail.add_widget(
                Image(
                    source=image_path,
                    fit_mode="contain"
                )
            )

        else:

            thumbnail.add_widget(
                app_label(
                    "TABLE",
                    font_size=11,
                    color=PRIMARY,
                    bold=True,
                    height=65,
                    align="center"
                )
            )

        card.add_widget(thumbnail)

        details = BoxLayout(
            orientation="vertical",
            spacing=dp(2)
        )

        details.add_widget(
            app_label(
                scan.get("title") or "Untitled Scan",
                font_size=15,
                bold=True,
                height=28
            )
        )

        details.add_widget(
            app_label(
                f'{scan["total_rows"]} rows x '
                f'{scan["total_columns"]} columns',
                font_size=12,
                color=TEXT_SECONDARY,
                height=22
            )
        )

        details.add_widget(
            app_label(
                scan.get("recognition_mode", ""),
                font_size=11,
                color=PRIMARY,
                height=20
            )
        )

        card.add_widget(details)

        open_button = AppButton(
            text="Open",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK,
            size_hint_x=None,
            width=dp(58)
        )

        open_button.font_size = "12sp"

        open_button.bind(
            on_release=lambda button,
            scan_id=scan["id"]:
            self.open_saved_scan(scan_id)
        )

        card.add_widget(open_button)

        return card


    # ======================================
    # EMPTY STATE
    # ======================================

    def show_empty_state(
        self,
        title="No scans yet",
        message="Your recent scans will appear here."
    ):

        card = AppCard(
            orientation="vertical",
            padding=dp(15),
            spacing=dp(5),
            size_hint_y=None,
            height=dp(125)
        )

        card.add_widget(
            app_label(
                title,
                font_size=18,
                color=PRIMARY_DARK,
                bold=True,
                height=40,
                align="center"
            )
        )

        card.add_widget(
            app_label(
                message,
                font_size=13,
                color=TEXT_SECONDARY,
                height=45,
                align="center",
                wrap=True
            )
        )

        self.recent_layout.add_widget(card)


    # ======================================
    # FOOTER
    # ======================================

    def build_footer(self):

        self.dashboard_status = app_label(
            "Ready to scan",
            font_size=12,
            color=TEXT_SECONDARY,
            height=45,
            align="center",
            wrap=True
        )

        self.container.add_widget(
            self.dashboard_status
        )

        self.container.add_widget(
            app_label(
                "TableScan | Intelligent Document Processing",
                font_size=11,
                color=TEXT_SECONDARY,
                height=35,
                align="center",
                wrap=True
            )
        )


    # ======================================
    # REFRESH DASHBOARD DATA
    # ======================================

    def refresh_dashboard(self):

        self.recent_layout.clear_widgets()

        self.scans_label.text = "0"

        self.exports_label.text = "0"

        history = getattr(
            self.scanner,
            "scan_history",
            None
        )

        if history is None:

            self.show_empty_state(
                "Database unavailable",
                "Saved scans could not be loaded."
            )

            self.dashboard_status.text = (
                "Local database unavailable."
            )

            return

        try:

            statistics = history.get_statistics()

            self.scans_label.text = str(
                statistics.get("total_scans", 0)
            )

            self.exports_label.text = str(
                statistics.get("exported_scans", 0)
            )

            recent_scans = (
                history.get_all_scans()[:3]
            )

            if not recent_scans:

                self.show_empty_state()

            else:

                for scan in recent_scans:

                    self.recent_layout.add_widget(
                        self.create_recent_card(scan)
                    )

            self.dashboard_status.text = (
                "Your scans are stored locally."
            )

        except Exception as error:

            traceback.print_exc()

            self.recent_layout.clear_widgets()

            self.show_empty_state(
                "Unable to load scans",
                str(error)
            )

            self.dashboard_status.text = (
                "Dashboard loading failed."
            )


    # ======================================
    # BUSY STATE
    # ======================================

    def scanner_is_busy(self):

        if self.scanner is None:

            return True

        return bool(
            self.scanner.is_processing
            or self.scanner.is_exporting
        )


    # ======================================
    # START NEW SCAN
    # ======================================

    def start_new_scan(self):

        if self.scanner_is_busy():
            return

        if self.manager is None:
            return

        # Clear the previous scanner state.
        # Saved database records remain unchanged.

        self.scanner.remove_image()

        self.manager.current = "scanner"

        if "main_scroll" in self.scanner.ids:

            self.scanner.ids.main_scroll.scroll_y = 1


    # ======================================
    # OPEN CAMERA
    # ======================================

    def open_camera(self):

        if self.scanner_is_busy():
            return

        if self.manager is None:
            return

        self.manager.current = "scanner"

        Clock.schedule_once(
            lambda dt: self.scanner.open_camera(),
            0.1
        )


    # ======================================
    # OPEN GALLERY
    # ======================================

    def open_gallery(self):

        if self.scanner_is_busy():
            return

        if self.manager is None:
            return

        self.manager.current = "scanner"

        Clock.schedule_once(
            lambda dt: self.scanner.upload_image(),
            0.1
        )


    # ======================================
    # OPEN HISTORY
    # ======================================

    def open_history(self):

        if self.scanner_is_busy():
            return

        if self.manager is not None:

            self.manager.current = "history"


    # ======================================
    # OPEN RECENT SAVED SCAN
    # ======================================

    def open_saved_scan(self, scan_id):

        if self.scanner_is_busy():
            return

        if self.manager is None:
            return

        try:

            loaded = self.scanner.load_saved_scan(
                scan_id
            )

            if loaded:

                self.manager.current = "scanner"

            else:

                self.dashboard_status.text = (
                    self.scanner.status
                )

        except Exception as error:

            traceback.print_exc()

            self.dashboard_status.text = (
                f"Unable to open scan: {error}"
            )


    # ======================================
    # SCREEN LIFECYCLE
    # ======================================

    def on_pre_enter(self, *args):

        self.refresh_dashboard()
