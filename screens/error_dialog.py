
from kivy.metrics import dp

from kivy.uix.boxlayout import BoxLayout
from kivy.uix.popup import Popup

from screens.theme import (
    AppButton,
    app_label,
    PRIMARY,
    PRIMARY_DARK,
    PRIMARY_LIGHT,
    TEXT_SECONDARY,
    DANGER,
    WHITE
)


class ErrorDialog(Popup):

    def __init__(
        self,
        error_details,
        retry_callback=None,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.error_details = error_details

        self.retry_callback = retry_callback

        self.title = error_details.get(
            "title",
            "Operation Failed"
        )

        self.size_hint = (0.92, None)

        self.height = dp(400)

        self.auto_dismiss = False

        self.title_color = DANGER

        self.separator_color = DANGER

        self.background = ""

        self.background_color = WHITE

        self.build_interface()

    def build_interface(self):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(14),
            spacing=dp(10)
        )

        content.add_widget(
            app_label(
                "!",
                font_size=42,
                color=DANGER,
                bold=True,
                height=55,
                align="center"
            )
        )

        content.add_widget(
            app_label(
                self.error_details.get(
                    "message",
                    ""
                ),
                font_size=15,
                color=PRIMARY_DARK,
                height=70,
                align="center",
                wrap=True
            )
        )

        content.add_widget(
            app_label(
                self.error_details.get(
                    "suggestion",
                    ""
                ),
                font_size=13,
                color=TEXT_SECONDARY,
                height=90,
                align="center",
                wrap=True
            )
        )

        if self.retry_callback is not None:

            retry_button = AppButton(
                text="Retry"
            )

            retry_button.bind(
                on_release=self.retry
            )

            content.add_widget(
                retry_button
            )

        close_button = AppButton(
            text="Close",
            fill_color=PRIMARY_LIGHT,
            color=PRIMARY_DARK
        )

        close_button.bind(
            on_release=lambda button:
            self.dismiss()
        )

        content.add_widget(
            close_button
        )

        self.content = content

    def retry(self, *args):

        callback = self.retry_callback

        self.dismiss()

        if callback is not None:

            from kivy.clock import Clock

            Clock.schedule_once(
                lambda dt: callback(),
                0.2
            )
