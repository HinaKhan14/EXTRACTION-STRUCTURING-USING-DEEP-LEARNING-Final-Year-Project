
from kivy.metrics import dp
from kivy.graphics import Color, RoundedRectangle
from kivy.properties import ListProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label


# ==========================================
# APPLICATION COLORS
# ==========================================

PRIMARY = (0.09, 0.45, 0.32, 1)

PRIMARY_DARK = (0.08, 0.35, 0.25, 1)

PRIMARY_LIGHT = (0.88, 0.94, 0.90, 1)

BACKGROUND = (0.95, 0.97, 0.96, 1)

SURFACE = (1, 1, 1, 1)

TEXT_PRIMARY = (0.10, 0.22, 0.17, 1)

TEXT_SECONDARY = (0.35, 0.44, 0.39, 1)

BORDER = (0.84, 0.89, 0.86, 1)

SUCCESS = (0.09, 0.45, 0.32, 1)

WARNING = (0.75, 0.40, 0.10, 1)

DANGER = (0.75, 0.18, 0.18, 1)

WHITE = (1, 1, 1, 1)


# ==========================================
# ROUNDED CARD
# ==========================================

class AppCard(BoxLayout):

    background_color = ListProperty(SURFACE)

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        with self.canvas.before:

            self.card_color = Color(
                *self.background_color
            )

            self.card_background = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[dp(16)]
            )

        self.bind(
            pos=self.update_background,
            size=self.update_background,
            background_color=self.update_background
        )

    def update_background(self, *args):

        self.card_color.rgba = (
            self.background_color
        )

        self.card_background.pos = self.pos

        self.card_background.size = self.size


# ==========================================
# PROFESSIONAL BUTTON
# ==========================================

class AppButton(Button):

    fill_color = ListProperty(PRIMARY)

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.background_normal = ""

        self.background_down = ""

        self.background_disabled_normal = ""

        self.background_color = (0, 0, 0, 0)

        self.font_size = "15sp"

        self.bold = True

        self.size_hint_y = None

        self.height = dp(48)

        with self.canvas.before:

            self.button_color = Color(
                *self.fill_color
            )

            self.button_background = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[dp(12)]
            )

        self.bind(
            pos=self.update_background,
            size=self.update_background,
            fill_color=self.update_background,
            state=self.update_background,
            disabled=self.update_background
        )

        self.update_background()

    def update_background(self, *args):

        if self.disabled:

            color = (0.65, 0.73, 0.69, 1)

        elif self.state == "down":

            color = tuple(
                value * 0.85
                for value in self.fill_color[:3]
            ) + (1,)

        else:

            color = self.fill_color

        self.button_color.rgba = color

        self.button_background.pos = self.pos

        self.button_background.size = self.size


# ==========================================
# LABEL HELPER
# ==========================================

def app_label(
    text,
    font_size=14,
    color=TEXT_PRIMARY,
    bold=False,
    height=30,
    align="left",
    wrap=False
):

    label = Label(
        text=str(text),
        font_size=f"{font_size}sp",
        color=color,
        bold=bold,
        size_hint_y=None,
        height=dp(height),
        halign=align,
        valign="middle",
        shorten=not wrap,
        shorten_from="right"
    )

    label.bind(
        size=lambda widget, value:
        setattr(widget, "text_size", value)
    )

    return label
