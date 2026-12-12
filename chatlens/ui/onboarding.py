"""First-run setup: pick a translation service (offline recommended) and download language packs."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QRadioButton,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from chatlens.config import Settings
from chatlens.translate import TARGET_LANGUAGES

PAGE_WELCOME, PAGE_SERVICE, PAGE_PACKS, PAGE_DONE = range(4)

# Languages most often seen in international game chat (CS2, Dota, Valorant, ...).
POPULAR_GAMING_LANGUAGES = {"ru", "uk", "es", "pt", "zh", "tr", "pl", "de", "fr"}

# (key, title, description). Order is the order shown; offline first and recommended.
SERVICES = [
    ("local", "Offline on this PC  —  Recommended, free",
     "Free and unlimited. Translates on your own computer, so chat never leaves it. Needs a one-time "
     "download per language (about 75–300 MB each). Good for Russian, Spanish, Portuguese, German, "
     "French, Chinese, Japanese and most European languages; Korean is weak."),
    ("deepl", "DeepL  —  paid service (API key)",
     "Very good quality, including Korean. Needs a DeepL API account and key. The free API plan "
     "covers 500,000 characters a month; beyond that you pay."),
    ("gcloud", "Google Cloud Translation  —  paid service (API key)",
     "Good quality. Needs a Google Cloud account with billing enabled and an API key. A monthly free "
     "quota applies; beyond that you pay."),
    ("libre", "LibreTranslate  —  your own server, or a paid hosted one",
     "Open-source translation server. Free if you run it yourself; hosted instances need a paid key."),
    ("google", "Google, free unofficial endpoint  —  may not work",
     "No key needed, but it uses an unofficial Google endpoint that often refuses requests "
     "(“HTTP 429”) and can stop working at any time. Not recommended."),
]


def _wrapped(text: str, style: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if style:
        label.setStyleSheet(style)
    return label


class WelcomePage(QWizardPage):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("Welcome to ChatLens")
        self.setSubTitle("Live translation of game chat, shown in its own window for your second monitor.")
        layout = QVBoxLayout(self)
        layout.addWidget(_wrapped(
            "ChatLens watches the part of your screen where the game's chat is, reads it, and translates "
            "messages that aren't in your language. It only looks at the screen: it never touches the game "
            "itself.\n\nThis takes a minute: choose how to translate, and download the languages you need."))
        form = QFormLayout()
        self.target = QComboBox()
        for name, code in TARGET_LANGUAGES.items():
            self.target.addItem(name, code)
        idx = self.target.findData(settings.target_lang)
        self.target.setCurrentIndex(max(0, idx))
        form.addRow("Translate chat into", self.target)
        layout.addSpacing(8)
        layout.addLayout(form)
        layout.addStretch(1)


class ServicePage(QWizardPage):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("How should ChatLens translate?")
        self.setSubTitle("We recommend offline translation: it's free, unlimited and private. "
                         "The online services need an account, and most are paid.")
        layout = QVBoxLayout(self)
        self.group = QButtonGroup(self)
        self.radios: dict[str, QRadioButton] = {}
        for i, (key, title, desc) in enumerate(SERVICES):
            rb = QRadioButton(title)
            if key == "local":
                font = rb.font()
                font.setBold(True)
                rb.setFont(font)
            self.group.addButton(rb, i)
            self.radios[key] = rb
            layout.addWidget(rb)
            note = _wrapped(desc, "color: palette(placeholder-text); margin-left: 22px;")
            layout.addWidget(note)
            layout.addSpacing(4)

        # credentials for the selected service
        self.key_box = QWidget()
        form = QFormLayout(self.key_box)
        form.setContentsMargins(0, 6, 0, 0)
        self.deepl_key = QLineEdit(settings.deepl_key)
        self.deepl_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.deepl_key.setPlaceholderText("free-plan keys end in :fx")
        self.gcloud_key = QLineEdit(settings.gcloud_key)
        self.gcloud_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.libre_url = QLineEdit(settings.libre_url)
        self.libre_url.setPlaceholderText("https://your-server.example")
        self.libre_key = QLineEdit(settings.libre_key)
        self.libre_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.libre_key.setPlaceholderText("optional for your own server")
        form.addRow("DeepL API key", self.deepl_key)
        form.addRow("Google Cloud API key", self.gcloud_key)
        form.addRow("Server URL", self.libre_url)
        form.addRow("API key", self.libre_key)
        self._form = form
        layout.addWidget(self.key_box)
        layout.addStretch(1)

        current = settings.translator if settings.translator in self.radios else "local"
        self.radios[current].setChecked(True)
        self.group.idToggled.connect(lambda *_: self._refresh())
        for edit in (self.deepl_key, self.gcloud_key, self.libre_url):
            edit.textChanged.connect(lambda *_: self.completeChanged.emit())
        self._refresh()

    def service(self) -> str:
        for key, rb in self.radios.items():
            if rb.isChecked():
                return key
        return "local"

    def _refresh(self) -> None:
        svc = self.service()
        rows = {self.deepl_key: svc == "deepl", self.gcloud_key: svc == "gcloud",
                self.libre_url: svc == "libre", self.libre_key: svc == "libre"}
        for edit, visible in rows.items():
            self._form.setRowVisible(edit, visible)
        self.key_box.setVisible(any(rows.values()))
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        svc = self.service()
        if svc == "deepl":
            return bool(self.deepl_key.text().strip())
        if svc == "gcloud":
            return bool(self.gcloud_key.text().strip())
        if svc == "libre":
            return self.libre_url.text().strip().startswith(("https://", "http://localhost", "http://127.0.0.1"))
        return True

    def nextId(self) -> int:
        return PAGE_PACKS if self.service() == "local" else PAGE_DONE


class PacksPage(QWizardPage):
    def __init__(self, store_factory: Callable[[], object], wizard_target: Callable[[], str]) -> None:
        super().__init__()
        self.setTitle("Download language packs")
        self.setSubTitle("Pick the languages you run into in chat. You can add more later from "
                         "“Download languages for offline use…”.")
        self._store_factory = store_factory
        self._wizard_target = wizard_target
        self.picker = None
        self._advance_after_download = False
        self._advance_ready = False
        self._layout = QVBoxLayout(self)
        self.popular_btn = QPushButton("Tick languages common in online games")
        self.popular_btn.setToolTip("Russian, Ukrainian, Spanish, Portuguese, Chinese, Turkish, Polish, German, French")
        self.popular_btn.clicked.connect(self._tick_popular)
        self._layout.addWidget(self.popular_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.hint = _wrapped(
            "Tip: you can skip this. A language you haven't downloaded is fetched the first time it "
            "appears in chat, but translation pauses until that download finishes, so it's best to "
            "get the common ones now.", "color: palette(placeholder-text);")
        self._layout.addWidget(self.hint)

    def initializePage(self) -> None:
        from chatlens.ui.models_dialog import LanguagePackPicker

        target = self._wizard_target()
        if self.picker is not None and self.picker.target == target:
            return
        if self.picker is not None:
            if self.picker.busy():
                return  # target changed mid-download (Back is disabled then, so unlikely)
            self.picker.setParent(None)
            self.picker.deleteLater()
        self.picker = LanguagePackPicker(self._store_factory(), target, self, show_download_button=False,
                                         info_text="Tick the languages you expect to see. Each pack is "
                                                   "downloaded once (about 75–300 MB).")
        self.picker.busyChanged.connect(self._busy_changed)
        self.picker.downloadsFinished.connect(self._downloads_finished)
        self.picker.list.itemChanged.connect(lambda *_: self._update_button())
        self._layout.insertWidget(0, self.picker, 1)
        self._update_button()

    def _tick_popular(self) -> None:
        if self.picker is not None and self.picker.loaded and self.picker.list.isEnabled():  # not downloading
            self.picker.set_checked(POPULAR_GAMING_LANGUAGES)
            self._update_button()

    def _update_button(self) -> None:
        wiz = self.wizard()
        if wiz is None or self.picker is None:
            return
        pending = bool(self.picker.pending_packages())
        wiz.setButtonText(QWizard.WizardButton.NextButton, "Download and continue" if pending else "Next")

    def _busy_changed(self, busy: bool) -> None:
        self.completeChanged.emit()
        wiz = self.wizard()
        if wiz is not None:
            wiz.button(QWizard.WizardButton.BackButton).setEnabled(not busy)
            if not busy and self._advance_ready:
                self._advance_ready = False
                wiz.next()  # the download the user started with "Download and continue" is done

    def _downloads_finished(self, _count: int, error: str) -> None:
        # Fires just before the worker thread exits; advance once the picker reports idle.
        self._advance_ready = self._advance_after_download and not error
        self._advance_after_download = False
        self._update_button()

    def isComplete(self) -> bool:
        return self.picker is None or not self.picker.busy()

    def validatePage(self) -> bool:
        if self.picker is None or not self.picker.loaded:
            return True  # list unavailable (offline?): packs download on demand later
        if self.picker.pending_packages():
            self._advance_after_download = True
            self.picker.download()
            return False  # moves on by itself when the download finishes
        return True

    def cleanupPage(self) -> None:
        wiz = self.wizard()
        if wiz is not None:
            wiz.setButtonText(QWizard.WizardButton.NextButton, "Next")

    def nextId(self) -> int:
        return PAGE_DONE


class DonePage(QWizardPage):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("You're set")
        layout = QVBoxLayout(self)
        self.summary = _wrapped("")
        layout.addWidget(self.summary)
        layout.addSpacing(8)
        layout.addWidget(_wrapped(
            "Next step: in the ChatLens window, click “Select region…” and drag a box over "
            "your game's chat. Translations then appear in the Translations window; drag it to your "
            "other monitor.\n\nTip: run the game in borderless/windowed mode."))
        self.auto_start = QCheckBox("Start watching automatically when ChatLens opens")
        self.auto_start.setChecked(settings.auto_start)
        layout.addSpacing(8)
        layout.addWidget(self.auto_start)
        layout.addStretch(1)

    def initializePage(self) -> None:
        wiz: SetupWizard = self.wizard()  # type: ignore[assignment]
        svc = wiz.service_page.service()
        name = next(title for key, title, _ in SERVICES if key == svc).split("  —")[0]
        self.summary.setText(f"Translating into {wiz.welcome.target.currentText()} using {name}. "
                             "You can change this any time in the ChatLens window, or run this setup again.")


class SetupWizard(QWizard):
    def __init__(self, settings: Settings, store_factory: Optional[Callable[[], object]] = None,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ChatLens setup")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.resize(620, 640)
        self._closing = False
        if store_factory is None:
            from chatlens.local_translate import shared_store

            store_factory = shared_store
        self.welcome = WelcomePage(settings)
        self.service_page = ServicePage(settings)
        self.packs = PacksPage(store_factory, lambda: self.welcome.target.currentData())
        self.done_page = DonePage(settings)
        self.setPage(PAGE_WELCOME, self.welcome)
        self.setPage(PAGE_SERVICE, self.service_page)
        self.setPage(PAGE_PACKS, self.packs)
        self.setPage(PAGE_DONE, self.done_page)
        self.setStartId(PAGE_WELCOME)

    def chosen_settings(self) -> dict:
        """Settings changes to apply when the wizard is accepted."""
        sp = self.service_page
        out = {"target_lang": self.welcome.target.currentData(), "translator": sp.service(),
               "auto_start": self.done_page.auto_start.isChecked()}
        svc = sp.service()
        if svc == "deepl":
            out["deepl_key"] = sp.deepl_key.text().strip()
        elif svc == "gcloud":
            out["gcloud_key"] = sp.gcloud_key.text().strip()
        elif svc == "libre":
            out["libre_url"] = sp.libre_url.text().strip()
            out["libre_key"] = sp.libre_key.text().strip()
        return out

    def _busy(self) -> bool:
        return self.packs.picker is not None and self.packs.picker.busy()

    def reject(self) -> None:
        """Cancel never blocks: a running download is stopped first, then the wizard closes."""
        if not self._busy():
            super().reject()
            return
        if not self._closing:
            self._closing = True
            self.packs.picker.cancel()
            self.packs.picker.busyChanged.connect(lambda busy: None if busy else QWizard.reject(self))
