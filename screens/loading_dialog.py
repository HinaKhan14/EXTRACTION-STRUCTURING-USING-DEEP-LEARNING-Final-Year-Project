
from time import monotonic

from kivy.clock import Clock
from kivy.metrics import dp

from kivy.graphics import (
    Color,
    Line
)

from kivy.uix.widget import Widget
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.popup import Popup

from screens.theme import (
    app_label,
    PRIMARY,
    PRIMARY_DARK,
    PRIMARY_LIGHT,
    TEXT_SECONDARY,
    WHITE
)


# ==========================================
# ANIMATED SPINNER
# ==========================================

class LoadingSpinner(Widget):

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.angle = 0

        self.animation_event = None

        with self.canvas:

            Color(*PRIMARY_LIGHT)

            self.background_ring = Line(
                circle=(0, 0, 1),
                width=dp(3)
            )

            Color(*PRIMARY)

            self.active_ring = Line(
                circle=(0, 0, 1, 0, 100),
                width=dp(3)
            )

        self.bind(
            pos=self.update_graphics,
            size=self.update_graphics
        )

    def update_graphics(self, *args):

        radius = max(
            dp(1),
            min(self.width, self.height) / 2
            - dp(8)
        )

        self.background_ring.circle = (
            self.center_x,
            self.center_y,
            radius
        )

        self.active_ring.circle = (
            self.center_x,
            self.center_y,
            radius,
            self.angle,
            self.angle + 100
        )

    def animate(self, dt):

        self.angle = (
            self.angle + 240 * dt
        ) % 360

        self.update_graphics()

    def start(self):

        if self.animation_event is None:

            self.animation_event = (
                Clock.schedule_interval(
                    self.animate,
                    1 / 30
                )
            )

    def stop(self):

        if self.animation_event is not None:

            self.animation_event.cancel()

            self.animation_event = None


# ==========================================
# LOADING DIALOG
# ==========================================

class LoadingDialog(Popup):

    def __init__(self, operation="conversion", **kwargs):

        super().__init__(**kwargs)

        self.operation = operation

        self.started_at = None

        self.timer_event = None

        self.title = (
            "Exporting Excel"
            if operation == "export"
            else "Processing Table"
        )

        self.size_hint = (0.9, None)

        self.height = dp(390)

        self.auto_dismiss = False

        self.separator_color = PRIMARY

        self.title_color = PRIMARY_DARK

        self.background = ""

        self.background_color = WHITE

        self.build_interface()

    def build_interface(self):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(16),
            spacing=dp(10)
        )

        spinner_container = BoxLayout(
            size_hint_y=None,
            height=dp(95)
        )

        spinner_container.add_widget(
            Widget()
        )

        self.spinner = LoadingSpinner(
            size_hint=(None, None),
            size=(dp(85), dp(85))
        )

        spinner_container.add_widget(
            self.spinner
        )

        spinner_container.add_widget(
            Widget()
        )

        content.add_widget(
            spinner_container
        )

        heading = (
            "Creating Your Spreadsheet"
            if self.operation == "export"
            else "Processing Your Table"
        )

        content.add_widget(
            app_label(
                heading,
                font_size=19,
                color=PRIMARY_DARK,
                bold=True,
                height=45,
                align="center",
                wrap=True
            )
        )

        self.message_label = app_label(
            "Preparing...",
            font_size=14,
            color=PRIMARY,
            height=75,
            align="center",
            wrap=True
        )

        content.add_widget(
            self.message_label
        )

        self.timer_label = app_label(
            "Elapsed time: 0 seconds",
            font_size=12,
            color=TEXT_SECONDARY,
            height=30,
            align="center"
        )

        content.add_widget(
            self.timer_label
        )

        content.add_widget(
            app_label(
                "Please wait while the operation "
                "finishes.",
                font_size=12,
                color=TEXT_SECONDARY,
                height=40,
                align="center",
                wrap=True
            )
        )

        self.content = content

    # ======================================
    # UPDATE LIVE MESSAGE
    # ======================================

    def update_message(self, message):

        if message:

            self.message_label.text = str(message)

    # ======================================
    # UPDATE TIMER
    # ======================================

    def update_timer(self, dt):

        if self.started_at is None:

            return

        seconds = int(
            monotonic() - self.started_at
        )

        minutes, seconds = divmod(
            seconds,
            60
        )

        if minutes:

            elapsed = (
                f"{minutes}m {seconds}s"
            )

        else:

            elapsed = f"{seconds}s"

        self.timer_label.text = (
            f"Elapsed time: {elapsed}"
        )

    # ======================================
    # POPUP LIFECYCLE
    # ======================================

    def on_open(self):

        self.started_at = monotonic()

        self.spinner.start()

        self.timer_event = (
            Clock.schedule_interval(
                self.update_timer,
                0.5
            )
        )

    def on_dismiss(self):

        self.spinner.stop()

        if self.timer_event is not None:

            self.timer_event.cancel()

            self.timer_event = None

        self.started_at = None
