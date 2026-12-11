
from pathlib import Path

from kivy.app import App
from kivy.clock import Clock
from kivy.metrics import dp
from kivy.utils import platform

from kivy.uix.boxlayout import BoxLayout

from kivy.uix.screenmanager import (

    ScreenManager,

    Screen,

    NoTransition

)

from screens.home_dashboard import HomeDashboard
from screens.history_screen import HistoryScreen
from screens.results_screen import ResultsScreen
from screens.settings_screen import SettingsScreen

from services.settings_service import SettingsService

from screens.theme import (

    AppCard,

    AppButton,

    PRIMARY,

    PRIMARY_DARK,

    PRIMARY_LIGHT,

    BACKGROUND,

    TEXT_SECONDARY,

    WHITE

)


BASE_DIR = Path(__file__).resolve().parents[1]


class TableScanNavigation(BoxLayout):

    def __init__(self, scanner, **kwargs):

        super().__init__(**kwargs)

        self.orientation = "vertical"

        self.scanner = scanner

        self.navigation_buttons = {}

        self.initialize_settings()

        self.build_navigation()

    # ======================================
    # INITIALIZE SETTINGS
    # ======================================

    def initialize_settings(self):

        if platform in ("android", "ios"):

            settings_path = (

                Path(
                    App.get_running_app().user_data_dir
                )

                / "config"

                / "settings.json"

            )

        else:

            settings_path = (

                BASE_DIR

                / "config"

                / "settings.json"

            )

        self.settings_service = SettingsService(
            settings_path=settings_path
        )

        self.scanner.settings_service = (
            self.settings_service
        )

        self.settings_service.apply_to_scanner(
            self.scanner
        )

    # ======================================
    # BUILD NAVIGATION
    # ======================================

    def build_navigation(self):

        self.screen_manager = ScreenManager(
            transition=NoTransition()
        )

        # HOME

        self.home_screen = HomeDashboard(
            name="home",
            scanner=self.scanner
        )

        self.screen_manager.add_widget(
            self.home_screen
        )

        # SCANNER

        self.scanner_screen = Screen(
            name="scanner"
        )

        self.scanner_screen.add_widget(
            self.scanner
        )

        self.screen_manager.add_widget(
            self.scanner_screen
        )

        # RESULTS

        self.results_screen = ResultsScreen(
            name="results",
            scanner=self.scanner
        )

        self.screen_manager.add_widget(
            self.results_screen
        )

        # HISTORY

        self.history_screen = HistoryScreen(
            name="history",
            scanner=self.scanner
        )

        self.screen_manager.add_widget(
            self.history_screen
        )

        # SETTINGS

        self.settings_screen = SettingsScreen(

            name="settings",

            scanner=self.scanner,

            settings_service=
            self.settings_service

        )

        self.screen_manager.add_widget(
            self.settings_screen
        )

        self.add_widget(
            self.screen_manager
        )

        self.build_bottom_navigation()

        self.screen_manager.bind(
            current=self.update_navigation
        )

        self.scanner.bind(

            is_processing=
            self.on_processing_changed,

            is_exporting=
            self.update_busy_state,

            has_ocr_result=
            self.on_results_changed

        )

        self.screen_manager.current = "home"

        self.update_navigation()

        self.update_busy_state()

    # ======================================
    # BOTTOM NAVIGATION
    # ======================================

    def build_bottom_navigation(self):

        navigation_bar = AppCard(

            orientation="horizontal",

            background_color=WHITE,

            size_hint_y=None,

            height=dp(68),

            padding=dp(5),

            spacing=dp(4)

        )

        tabs = [

            ("home", "Home"),

            ("scanner", "Scanner"),

            ("results", "Results"),

            ("history", "History"),

            ("settings", "Settings")

        ]

        for screen_name, title in tabs:

            button = AppButton(

                text=title,

                fill_color=BACKGROUND,

                color=TEXT_SECONDARY

            )

            button.height = dp(52)

            button.font_size = "11sp"

            button.bind(

                on_release=lambda widget,
                name=screen_name:
                self.switch_screen(name)

            )

            self.navigation_buttons[
                screen_name
            ] = button

            navigation_bar.add_widget(button)

        self.add_widget(navigation_bar)

    # ======================================
    # SWITCH SCREEN
    # ======================================

    def switch_screen(self, screen_name):

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        if not self.screen_manager.has_screen(
            screen_name
        ):

            return

        if (
            screen_name == "results"
            and not self.scanner.has_ocr_result
        ):

            return

        if (
            self.screen_manager.current
            == screen_name
        ):

            if screen_name == "home":

                self.home_screen.refresh_dashboard()

            elif screen_name == "history":

                self.history_screen.refresh_history()

            elif screen_name == "results":

                self.results_screen.refresh_results()

            elif screen_name == "settings":

                self.settings_screen.refresh_storage()

            return

        self.screen_manager.current = screen_name

    # ======================================
    # AUTOMATIC RESULTS NAVIGATION
    # ======================================

    def on_processing_changed(self, widget, busy):

        self.update_busy_state()

        if (
            not busy
            and self.scanner.has_ocr_result
        ):

            Clock.schedule_once(
                self.open_results,
                0
            )

    def on_results_changed(
        self,
        widget,
        available
    ):

        self.update_busy_state()

        if (
            available
            and not self.scanner.is_processing
        ):

            Clock.schedule_once(
                self.open_results,
                0
            )

    def open_results(self, *args):

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            return

        if not self.scanner.has_ocr_result:

            return

        self.switch_screen("results")

    # ======================================
    # NAVIGATION COLORS
    # ======================================

    def update_navigation(self, *args):

        current = self.screen_manager.current

        for name, button in (
            self.navigation_buttons.items()
        ):

            if name == current:

                button.fill_color = PRIMARY

                button.color = WHITE

            else:

                button.fill_color = PRIMARY_LIGHT

                button.color = PRIMARY_DARK

    # ======================================
    # BUSY STATE
    # ======================================

    def update_busy_state(self, *args):

        busy = bool(

            self.scanner.is_processing

            or self.scanner.is_exporting

        )

        for name, button in (
            self.navigation_buttons.items()
        ):

            button.disabled = (

                busy

                or (

                    name == "results"

                    and not self.scanner.has_ocr_result

                )

            )

    # ======================================
    # DATABASE INITIALIZATION
    # ======================================

    def initialize_history(self):

        self.scanner.initialize_history()

        self.home_screen.refresh_dashboard()

    def refresh_history(self):

        self.history_screen.refresh_history()

    def refresh_dashboard(self):

        self.home_screen.refresh_dashboard()
