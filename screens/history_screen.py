
from pathlib import Path
from datetime import datetime
import traceback

from kivy.clock import Clock
from kivy.graphics import Color, RoundedRectangle
from kivy.metrics import dp
from kivy.properties import ListProperty
from kivy.uix.screenmanager import Screen
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.textinput import TextInput
from kivy.uix.popup import Popup


GREEN = (0.09, 0.45, 0.32, 1)
DARK_GREEN = (0.08, 0.35, 0.25, 1)
LIGHT_GREEN = (0.88, 0.95, 0.90, 1)
BACKGROUND = (0.96, 0.98, 0.97, 1)
WHITE = (1, 1, 1, 1)
GRAY = (0.28, 0.40, 0.34, 1)
ORANGE = (0.75, 0.40, 0.10, 1)
RED = (0.75, 0.18, 0.18, 1)


# ==========================================
# ROUNDED CARD
# ==========================================

class HistoryCard(BoxLayout):

    background_color = ListProperty(WHITE)

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        with self.canvas.before:

            self.card_color = Color(
                *self.background_color
            )

            self.card_rectangle = RoundedRectangle(
                pos=self.pos,
                size=self.size,
                radius=[dp(14)]
            )

        self.bind(
            pos=self.update_canvas,
            size=self.update_canvas,
            background_color=self.update_canvas
        )

    def update_canvas(self, *args):

        self.card_color.rgba = (
            self.background_color
        )

        self.card_rectangle.pos = self.pos
        self.card_rectangle.size = self.size


# ==========================================
# HISTORY SCREEN
# ==========================================

class HistoryScreen(Screen):

    def __init__(self, scanner=None, **kwargs):

        super().__init__(**kwargs)

        self.scanner = scanner

        self.search_trigger = Clock.create_trigger(
            self.perform_search,
            0.35
        )

        self.build_interface()


    # ======================================
    # CREATE LABEL
    # ======================================

    def create_label(
        self,
        text,
        font_size=14,
        color=GRAY,
        bold=False,
        height=30,
        align="left"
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
            shorten=True,
            shorten_from="right"
        )

        label.bind(
            size=lambda widget, value:
            setattr(widget, "text_size", value)
        )

        return label


    # ======================================
    # CREATE BUTTON
    # ======================================

    def create_button(
        self,
        text,
        callback,
        height=45,
        background_color=GREEN,
        text_color=WHITE
    ):

        button = Button(
            text=text,
            font_size="14sp",
            bold=True,
            size_hint_y=None,
            height=dp(height),
            background_normal="",
            background_down="",
            background_color=background_color,
            color=text_color
        )

        button.bind(
            on_release=callback
        )

        return button


    # ======================================
    # GET HISTORY SERVICE
    # ======================================

    def get_history_service(self):

        return getattr(
            self.scanner,
            "scan_history",
            None
        )


    # ======================================
    # BUILD INTERFACE
    # ======================================

    def build_interface(self):

        container = HistoryCard(
            orientation="vertical",
            padding=dp(14),
            spacing=dp(10),
            background_color=BACKGROUND
        )

        self.add_widget(container)

        # Screen title

        container.add_widget(
            self.create_label(
                "Scan History",
                font_size=27,
                color=DARK_GREEN,
                bold=True,
                height=45,
                align="center"
            )
        )

        container.add_widget(
            self.create_label(
                "Manage your saved tables.",
                font_size=13,
                height=25,
                align="center"
            )
        )

        # Statistics

        statistics_layout = GridLayout(
            cols=2,
            spacing=dp(10),
            size_hint_y=None,
            height=dp(95)
        )

        scans_card, self.total_scans_label = (
            self.create_stat_card("Saved Scans")
        )

        cells_card, self.total_cells_label = (
            self.create_stat_card("Extracted Cells")
        )

        statistics_layout.add_widget(scans_card)
        statistics_layout.add_widget(cells_card)

        container.add_widget(statistics_layout)

        # ==================================
        # SEARCH BAR
        # ==================================

        search_layout = BoxLayout(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(48),
            spacing=dp(6)
        )

        self.search_input = TextInput(
            hint_text="Search saved scans...",
            multiline=False,
            font_size="15sp",
            padding=[dp(10), dp(12)],
            background_normal="",
            background_active="",
            background_color=WHITE,
            foreground_color=DARK_GREEN,
            cursor_color=GREEN
        )

        self.search_input.bind(
            text=self.on_search_changed
        )

        self.search_input.bind(
            on_text_validate=lambda widget:
            self.refresh_history()
        )

        search_layout.add_widget(
            self.search_input
        )

        clear_button = self.create_button(
            "Clear",
            lambda button: self.clear_search(),
            height=48,
            background_color=LIGHT_GREEN,
            text_color=GREEN
        )

        clear_button.size_hint_x = None
        clear_button.width = dp(65)

        search_layout.add_widget(
            clear_button
        )

        container.add_widget(
            search_layout
        )

        # Refresh button

        container.add_widget(
            self.create_button(
                "Refresh History",
                lambda button:
                self.refresh_history(),
                height=42
            )
        )

        # History status

        self.status_label = self.create_label(
            "Loading saved scans...",
            font_size=13,
            height=32,
            align="center"
        )

        container.add_widget(
            self.status_label
        )

        # Scrollable history

        self.scroll_view = ScrollView(
            do_scroll_x=False,
            do_scroll_y=True,
            bar_width=dp(5),
            scroll_type=["bars", "content"],
            scroll_timeout=250,
            scroll_distance=dp(20)
        )

        self.records_layout = BoxLayout(
            orientation="vertical",
            spacing=dp(10),
            padding=[0, dp(5), 0, dp(10)],
            size_hint_y=None
        )

        self.records_layout.bind(
            minimum_height=
            self.records_layout.setter("height")
        )

        self.scroll_view.add_widget(
            self.records_layout
        )

        container.add_widget(
            self.scroll_view
        )


    # ======================================
    # STATISTICS CARD
    # ======================================

    def create_stat_card(self, title):

        card = HistoryCard(
            orientation="vertical",
            padding=dp(8),
            spacing=dp(3),
            background_color=LIGHT_GREEN
        )

        value_label = self.create_label(
            "0",
            font_size=28,
            color=GREEN,
            bold=True,
            height=42,
            align="center"
        )

        card.add_widget(value_label)

        card.add_widget(
            self.create_label(
                title,
                font_size=13,
                height=30,
                align="center"
            )
        )

        return card, value_label


    # ======================================
    # FORMAT DATE
    # ======================================

    def format_date(self, value):

        if not value:
            return "Unknown date"

        try:

            date = datetime.fromisoformat(
                str(value)
            )

            if date.tzinfo is not None:
                date = date.astimezone()

            return date.strftime(
                "%d %b %Y, %I:%M %p"
            )

        except (ValueError, TypeError):

            return str(value)


    # ======================================
    # CREATE THUMBNAIL
    # ======================================

    def create_thumbnail(self, scan):

        thumbnail = HistoryCard(
            orientation="vertical",
            size_hint_x=None,
            width=dp(75),
            padding=dp(4),
            background_color=LIGHT_GREEN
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
                Label(
                    text="TABLE",
                    font_size="12sp",
                    bold=True,
                    color=GREEN
                )
            )

        return thumbnail


    # ======================================
    # CREATE SCAN CARD
    # ======================================

    def create_scan_card(self, scan):

        scan_id = scan["id"]

        card = HistoryCard(
            orientation="vertical",
            size_hint_y=None,
            height=dp(305),
            padding=dp(12),
            spacing=dp(5),
            background_color=WHITE
        )

        details_row = BoxLayout(
            orientation="horizontal",
            size_hint_y=None,
            height=dp(120),
            spacing=dp(10)
        )

        details_row.add_widget(
            self.create_thumbnail(scan)
        )

        details = BoxLayout(
            orientation="vertical",
            spacing=dp(1)
        )

        details.add_widget(
            self.create_label(
                scan.get("title") or "Untitled Scan",
                font_size=16,
                color=DARK_GREEN,
                bold=True,
                height=30
            )
        )

        details.add_widget(
            self.create_label(
                f"Scan #{scan_id}",
                font_size=12,
                height=20
            )
        )

        details.add_widget(
            self.create_label(
                self.format_date(
                    scan.get("created_at")
                ),
                font_size=12,
                height=20
            )
        )

        details.add_widget(
            self.create_label(
                f'{scan["total_rows"]} rows x '
                f'{scan["total_columns"]} columns',
                font_size=13,
                height=22
            )
        )

        details.add_widget(
            self.create_label(
                scan.get(
                    "recognition_mode",
                    "Printed Text"
                ),
                font_size=12,
                color=GREEN,
                height=22
            )
        )

        details_row.add_widget(details)
        card.add_widget(details_row)

        # Review status

        review_count = scan.get(
            "review_count", 0
        )

        if review_count > 0:

            review_text = (
                f"{review_count} cells require review"
            )

            review_color = ORANGE

        else:

            review_text = "No pending cell reviews"
            review_color = GREEN

        card.add_widget(
            self.create_label(
                review_text,
                font_size=12,
                color=review_color,
                height=23
            )
        )

        # Export status

        export_path = scan.get("export_path")

        if export_path:

            if Path(export_path).is_file():

                export_text = "Excel exported"
                export_color = GREEN

            else:

                export_text = "Excel file unavailable"
                export_color = ORANGE

        else:

            export_text = "Saved locally"
            export_color = GRAY

        card.add_widget(
            self.create_label(
                export_text,
                font_size=12,
                color=export_color,
                bold=True,
                height=23
            )
        )

        # ==================================
        # STAGE 8.5 OPEN SAVED SCAN

        open_button = self.create_button(
            "Open Saved Scan",
            lambda button, item=scan:
            self.open_saved_scan(item["id"]),
            height=45
        )

        card.add_widget(open_button)

        # RENAME AND DELETE BUTTONS
        # ==================================

        actions = BoxLayout(
            orientation="horizontal",
            spacing=dp(8),
            size_hint_y=None,
            height=dp(42)
        )

        rename_button = self.create_button(
            "Rename",
            lambda button, item=scan:
            self.open_rename_dialog(item),
            height=42,
            background_color=LIGHT_GREEN,
            text_color=GREEN
        )

        delete_button = self.create_button(
            "Delete",
            lambda button, item=scan:
            self.open_delete_dialog(item),
            height=42,
            background_color=RED,
            text_color=WHITE
        )

        actions.add_widget(rename_button)
        actions.add_widget(delete_button)

        card.add_widget(actions)

        return card


    # ======================================
    # LIVE SEARCH
    # ======================================

    def on_search_changed(self, widget, text):

        self.search_trigger()


    def perform_search(self, dt):

        self.refresh_history()


    def clear_search(self):

        self.search_trigger.cancel()

        self.search_input.text = ""

        self.search_trigger.cancel()

        self.refresh_history()


    # ======================================
    # EMPTY HISTORY
    # ======================================

    def show_empty_history(self, searching=False):

        card = HistoryCard(
            orientation="vertical",
            size_hint_y=None,
            height=dp(190),
            padding=dp(15),
            spacing=dp(8)
        )

        title = (
            "No matching scans"
            if searching
            else "No saved scans yet"
        )

        message_text = (
            "Try a different title, name or keyword."
            if searching
            else "Extract your first table using the Scanner screen."
        )

        card.add_widget(
            self.create_label(
                title,
                font_size=19,
                color=DARK_GREEN,
                bold=True,
                height=40,
                align="center"
            )
        )

        message = Label(
            text=message_text,
            font_size="14sp",
            color=GRAY,
            halign="center",
            valign="middle"
        )

        message.bind(
            size=lambda widget, value:
            setattr(widget, "text_size", value)
        )

        card.add_widget(message)

        if searching:

            card.add_widget(
                self.create_button(
                    "Clear Search",
                    lambda button:
                    self.clear_search()
                )
            )

        else:

            card.add_widget(
                self.create_button(
                    "Go to Scanner",
                    lambda button:
                    self.open_scanner()
                )
            )

        self.records_layout.add_widget(card)


    # ======================================
    # RENAME DIALOG
    # ======================================

    def open_rename_dialog(self, scan):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(15),
            spacing=dp(12)
        )

        content.add_widget(
            Label(
                text="Enter a new name for this scan.",
                font_size="14sp",
                size_hint_y=None,
                height=dp(35)
            )
        )

        title_input = TextInput(
            text=scan.get("title", ""),
            multiline=False,
            font_size="16sp",
            size_hint_y=None,
            height=dp(48),
            padding=[dp(10), dp(12)]
        )

        content.add_widget(title_input)

        error_label = Label(
            text="",
            font_size="12sp",
            color=(1, 0.4, 0.4, 1),
            size_hint_y=None,
            height=dp(35)
        )

        content.add_widget(error_label)

        actions = BoxLayout(
            orientation="horizontal",
            spacing=dp(10),
            size_hint_y=None,
            height=dp(45)
        )

        popup = Popup(
            title="Rename Scan",
            content=content,
            size_hint=(0.92, None),
            height=dp(285),
            auto_dismiss=False
        )

        def save_name(*args):

            new_title = title_input.text.strip()

            if not new_title:

                error_label.text = (
                    "Scan title cannot be empty."
                )

                return

            if len(new_title) > 150:

                error_label.text = (
                    "Maximum title length is 150 characters."
                )

                return

            if self.rename_scan(
                scan["id"],
                new_title
            ):

                popup.dismiss()

            else:

                error_label.text = (
                    "Unable to rename this scan."
                )

        actions.add_widget(
            self.create_button(
                "Cancel",
                lambda button: popup.dismiss(),
                background_color=GRAY
            )
        )

        actions.add_widget(
            self.create_button(
                "Save Name",
                save_name
            )
        )

        content.add_widget(actions)

        title_input.bind(
            on_text_validate=save_name
        )

        popup.open()


    # ======================================
    # RENAME SCAN IN DATABASE
    # ======================================

    def rename_scan(self, scan_id, new_title):

        history = self.get_history_service()

        if history is None:

            self.show_message(
                "Database Error",
                "Local database is unavailable."
            )

            return False

        try:

            updated = history.rename_scan(
                scan_id,
                new_title
            )

            if not updated:

                raise ValueError(
                    "Saved scan was not found."
                )

            self.refresh_history()

            if self.scanner.current_scan_id == scan_id:

                self.scanner.database_status = (
                    "Scan renamed successfully."
                )

            print(
                f"[HISTORY] Scan #{scan_id} renamed "
                f"to {new_title}",
                flush=True
            )

            return True

        except Exception as error:

            traceback.print_exc()

            self.show_message(
                "Rename Failed",
                str(error)
            )

            return False


    # ======================================
    # DELETE CONFIRMATION DIALOG
    # ======================================

    def open_delete_dialog(self, scan):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(15),
            spacing=dp(12)
        )

        title = scan.get(
            "title",
            "Untitled Scan"
        )

        message = Label(
            text=(
                f'Delete "{title}"?\n\n'
                "The saved scan and its extracted cells "
                "will be removed from history.\n\n"
                "Image and Excel files will remain "
                "on the device."
            ),
            font_size="14sp",
            halign="center",
            valign="middle"
        )

        message.bind(
            size=lambda widget, value:
            setattr(widget, "text_size", value)
        )

        content.add_widget(message)

        actions = BoxLayout(
            orientation="horizontal",
            spacing=dp(10),
            size_hint_y=None,
            height=dp(45)
        )

        popup = Popup(
            title="Delete Scan",
            content=content,
            size_hint=(0.92, None),
            height=dp(310),
            auto_dismiss=False
        )

        def confirm_delete(*args):

            popup.dismiss()

            self.delete_scan(scan["id"])

        actions.add_widget(
            self.create_button(
                "Cancel",
                lambda button: popup.dismiss(),
                background_color=GRAY
            )
        )

        actions.add_widget(
            self.create_button(
                "Delete",
                confirm_delete,
                background_color=RED
            )
        )

        content.add_widget(actions)

        popup.open()


    # ======================================
    # DELETE SCAN FROM DATABASE
    # ======================================

    def delete_scan(self, scan_id):

        history = self.get_history_service()

        if history is None:

            self.show_message(
                "Database Error",
                "Local database is unavailable."
            )

            return False

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            self.show_message(
                "Please Wait",
                "Another operation is in progress."
            )

            return False

        try:

            deleted = history.delete_scan(
                scan_id
            )

            if not deleted:

                raise ValueError(
                    "Saved scan was not found."
                )

            # Clear scanner state if the deleted
            # record is currently open.

            if self.scanner.current_scan_id == scan_id:

                self.scanner.remove_image()

                self.scanner.database_status = (
                    "Current saved scan was deleted."
                )

            # Update scanner statistics.

            self.scanner.refresh_history_statistics()

            # Update history statistics and cards.

            self.refresh_history()

            print(
                f"[HISTORY] Scan #{scan_id} deleted",
                flush=True
            )

            return True

        except Exception as error:

            traceback.print_exc()

            self.show_message(
                "Delete Failed",
                str(error)
            )

            return False


    # ======================================
    # GENERAL MESSAGE POPUP
    # ======================================

    def show_message(self, title, message):

        content = BoxLayout(
            orientation="vertical",
            padding=dp(15),
            spacing=dp(10)
        )

        label = Label(
            text=str(message),
            font_size="14sp",
            halign="center",
            valign="middle"
        )

        label.bind(
            size=lambda widget, value:
            setattr(widget, "text_size", value)
        )

        content.add_widget(label)

        popup = Popup(
            title=title,
            content=content,
            size_hint=(0.90, None),
            height=dp(240),
            auto_dismiss=False
        )

        content.add_widget(
            self.create_button(
                "OK",
                lambda button: popup.dismiss()
            )
        )

        popup.open()


    # ======================================
    # OPEN SCANNER
    # ======================================

    def open_saved_scan(self, scan_id):

        if self.scanner is None:

            self.show_message(
                "Scanner Error",
                "Scanner screen is unavailable."
            )

            return

        if (
            self.scanner.is_processing
            or self.scanner.is_exporting
        ):

            self.show_message(
                "Please Wait",
                "Another operation is in progress."
            )

            return

        if self.manager is None:

            self.show_message(
                "Navigation Error",
                "Screen manager is unavailable."
            )

            return

        try:

            loaded = self.scanner.load_saved_scan(
                scan_id
            )

            if not loaded:

                self.show_message(
                    "Open Scan Failed",
                    self.scanner.status
                )

                return

            self.manager.current = "scanner"

        except Exception as error:

            traceback.print_exc()

            self.show_message(
                "Open Scan Failed",
                str(error)
            )


    def open_scanner(self):

        if self.manager is not None:

            self.manager.current = "scanner"


    # ======================================
    # REFRESH HISTORY
    # ======================================

    def refresh_history(self):

        self.search_trigger.cancel()

        self.records_layout.clear_widgets()

        self.total_scans_label.text = "0"
        self.total_cells_label.text = "0"

        history = self.get_history_service()

        if history is None:

            self.status_label.text = (
                "Local database unavailable."
            )

            return

        try:

            keyword = (
                self.search_input.text.strip()
            )

            # Search database when keyword exists.

            if keyword:

                scans = history.search_scans(
                    keyword
                )

            else:

                scans = history.get_all_scans()

            # Global database statistics.

            statistics = history.get_statistics()

            self.total_scans_label.text = str(
                statistics.get("total_scans", 0)
            )

            self.total_cells_label.text = str(
                statistics.get("total_cells", 0)
            )

            # Search result count.

            if keyword:

                self.status_label.text = (
                    f"{len(scans)} matching scans"
                )

            else:

                self.status_label.text = (
                    f"{len(scans)} saved scans"
                )

            if not scans:

                self.show_empty_history(
                    searching=bool(keyword)
                )

                return

            for scan in scans:

                self.records_layout.add_widget(
                    self.create_scan_card(scan)
                )

            self.scroll_view.scroll_y = 1

            print(
                f"[HISTORY SCREEN] Loaded "
                f"{len(scans)} scans",
                flush=True
            )

        except Exception as error:

            traceback.print_exc()

            self.records_layout.clear_widgets()

            self.status_label.text = (
                f"History loading failed: {error}"
            )


    # ======================================
    # SCREEN LIFECYCLE
    # ======================================

    def on_pre_enter(self, *args):

        self.refresh_history()


    def on_leave(self, *args):

        self.search_trigger.cancel()

        self.search_input.focus = False
