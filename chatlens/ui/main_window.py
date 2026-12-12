"""Control window: pick the region, start/stop, live preview, settings."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from chatlens.capture import Source, rgb_to_qimage
from chatlens.config import Settings
from chatlens.ocr import EXTRA_SCRIPTS
from chatlens.translate import TARGET_LANGUAGES


class MainWindow(QMainWindow):
    selectRegionRequested = Signal(str)  # source id
    startStopRequested = Signal()
    showTranslationsRequested = Signal()
    backendChangeRequested = Signal(str)
    manageModelsRequested = Signal()
    setupRequested = Signal()
    settingChanged = Signal(str, object)  # field name, value
    closing = Signal()

    def __init__(self, settings: Settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ChatLens")
        self._settings = settings
        self._loading = True

        central = QWidget()
        root = QVBoxLayout(central)
        scroll = QScrollArea()  # the settings are tall; keep them usable on small/scaled screens
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Content is laid out to fit ~460 px; horizontal scrolling is only a fallback (huge fonts etc.).
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(central)
        self.setCentralWidget(scroll)
        self._scroll = scroll

        # ---- capture -----------------------------------------------------
        cap = QGroupBox("Chat region")
        grid = QGridLayout(cap)
        self.backend_combo = QComboBox()
        for label, key in (("Automatic", "auto"), ("Direct (Windows / X11)", "mss"), ("Qt / Wayland portal", "qt")):
            self.backend_combo.addItem(label, key)
        self.source_combo = QComboBox()
        self.select_btn = QPushButton("Select region…")
        self.select_btn.setToolTip("Take a snapshot of the screen and drag a box over the game's chat")
        self.start_btn = QPushButton("Start watching")
        self.start_btn.setCheckable(True)
        self.start_btn.setEnabled(False)
        self.region_label = QLabel("No region selected")
        self.region_label.setTextFormat(Qt.TextFormat.PlainText)
        self.region_label.setWordWrap(True)
        self.preview = QLabel("Preview appears here while watching")
        self.preview.setTextFormat(Qt.TextFormat.PlainText)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Fixed height and an "Ignored" size policy: the label must never ask the layout for room
        # to fit its pixmap, or each frame (scaled to the label's size) would enlarge it a bit more.
        self.preview.setMinimumWidth(200)
        self.preview.setFixedHeight(160)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.preview.setStyleSheet("QLabel { background: #111; color: #777; border: 1px solid #333; }")
        grid.addWidget(QLabel("Capture method"), 0, 0)
        grid.addWidget(self.backend_combo, 0, 1, 1, 2)
        grid.addWidget(QLabel("Screen"), 1, 0)
        grid.addWidget(self.source_combo, 1, 1, 1, 2)
        grid.addWidget(self.select_btn, 2, 1)
        grid.addWidget(self.start_btn, 2, 2)
        grid.addWidget(self.region_label, 3, 0, 1, 3)
        grid.addWidget(self.preview, 4, 0, 1, 3)
        self.auto_start = QCheckBox("Start watching when ChatLens opens")
        self.auto_start.setToolTip("Begin watching the saved chat region right away on startup")
        grid.addWidget(self.auto_start, 5, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        root.addWidget(cap)

        # ---- translation ---------------------------------------------------
        tr = QGroupBox("Translation")
        form = QFormLayout(tr)
        self.target_combo = QComboBox()
        for name, code in TARGET_LANGUAGES.items():
            self.target_combo.addItem(name, code)
        self.service_combo = QComboBox()
        for label, key in (("Offline on this PC (free)", "local"), ("Google (free, unofficial)", "google"),
                           ("Google Cloud (API key)", "gcloud"),
                           ("DeepL (API key)", "deepl"), ("LibreTranslate", "libre")):
            self.service_combo.addItem(label, key)
        self.deepl_key = QLineEdit()
        self.deepl_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.deepl_key.setPlaceholderText("DeepL API key (free keys end in :fx)")
        self.gcloud_key = QLineEdit()
        self.gcloud_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.gcloud_key.setPlaceholderText("Cloud Translation API key")
        self.libre_url = QLineEdit()
        self.libre_key = QLineEdit()
        self.libre_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.libre_key.setPlaceholderText("optional")
        self.models_btn = QPushButton("Download languages for offline use…")
        self.models_btn.setToolTip("Fetch translation models now so a match isn't interrupted by a download")
        self.split_speaker = QCheckBox("Keep player names untranslated")
        self.split_speaker.setToolTip("Player names and tags like [Team] in front of a message are shown as-is; "
                                      "only the message itself is translated")
        self.show_english = QCheckBox("Also list lines needing no translation")
        self.show_english.setToolTip("Also show lines that are already in the target language")
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.addRow("Translate into", self.target_combo)
        form.addRow("Service", self.service_combo)
        form.addRow("", self.models_btn)
        form.addRow("DeepL key", self.deepl_key)
        form.addRow("Cloud key", self.gcloud_key)
        form.addRow("Libre URL", self.libre_url)
        form.addRow("Libre key", self.libre_key)
        form.addRow(self.split_speaker)
        form.addRow(self.show_english)
        self.setup_btn = QPushButton("Run setup again…")
        self.setup_btn.setToolTip("Choose the translation service and download language packs step by step")
        form.addRow("", self.setup_btn)
        self._service_form = form
        root.addWidget(tr)

        # ---- ignoring menus / UI text -------------------------------------
        ign = QGroupBox("Ignore")
        ign_layout = QVBoxLayout(ign)
        self.chat_only = QCheckBox("Only translate chat lines")
        self.chat_only.setToolTip("Only lines with a player name, like “Name: message”. Skips menus, the start "
                                  "menu, tooltips and other UI text that has no speaker")
        ign_layout.addWidget(self.chat_only)
        ign_layout.addWidget(self._wrapped_label("Never translate these lines (one per line; or right-click a "
                                                 "line in the translation window → Ignore):"))
        self.ignore_edit = QPlainTextEdit()
        self.ignore_edit.setPlaceholderText("e.g. Welcome to the server!")
        self.ignore_edit.setFixedHeight(80)
        ign_layout.addWidget(self.ignore_edit)
        self._ignore_timer = QTimer(self)
        self._ignore_timer.setSingleShot(True)
        self._ignore_timer.setInterval(700)  # save shortly after typing stops
        root.addWidget(ign)

        # ---- OCR -------------------------------------------------------------
        ocr = QGroupBox("Text recognition")
        ocr_layout = QVBoxLayout(ocr)
        ocr_layout.addWidget(self._wrapped_label("Always reads Chinese, Japanese and English. "
                                                 "Extra scripts to read:"))
        scripts = QGridLayout()
        self.script_boxes: dict[str, QCheckBox] = {}
        for i, (key, label) in enumerate(EXTRA_SCRIPTS.items()):
            cb = QCheckBox(label)
            self.script_boxes[key] = cb
            scripts.addWidget(cb, i // 2, i % 2)
        ocr_layout.addLayout(scripts)
        ocr_form = QFormLayout()
        self.interval = QSpinBox()
        self.interval.setRange(250, 10000)
        self.interval.setSingleStep(250)
        self.interval.setSuffix(" ms")
        self.min_conf = QDoubleSpinBox()
        self.min_conf.setRange(0.0, 1.0)
        self.min_conf.setSingleStep(0.05)
        self.min_conf.setToolTip("Lines the text recognizer is less sure about than this (0–1) are skipped. "
                                 "Raise it if you see garbled lines; lower it if real chat lines go missing.")
        self.upscale = QCheckBox("Enlarge small text before reading")
        self.upscale.setToolTip("Scale up small chat fonts before recognising them (slower, more accurate)")
        ocr_form.addRow("Check every", self.interval)
        ocr_form.addRow("Min. confidence", self.min_conf)
        ocr_form.labelForField(self.min_conf).setToolTip(self.min_conf.toolTip())
        ocr_form.addRow(self.upscale)
        ocr_layout.addLayout(ocr_form)
        root.addWidget(ocr)

        # ---- display -------------------------------------------------------
        disp = QGroupBox("Translation window")
        dform = QFormLayout(disp)
        self.font_size = QSpinBox()
        self.font_size.setRange(8, 40)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(30, 100)
        self.on_top = QCheckBox("Keep above other windows")
        self.show_original = QCheckBox("Show original text under translations")
        self.show_tr_btn = QPushButton("Show translation window")
        dform.addRow("Font size", self.font_size)
        dform.addRow("Opacity", self.opacity)
        dform.addRow(self.on_top)
        dform.addRow(self.show_original)
        dform.addRow(self.show_tr_btn)
        root.addWidget(disp)

        root.addStretch(1)
        self.status = self.statusBar()

        self.load_settings(settings)
        self._wire()
        self._loading = False
        self._fit_to_content()

    @staticmethod
    def _wrapped_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setTextFormat(Qt.TextFormat.PlainText)
        lbl.setWordWrap(True)
        return lbl

    def _fit_to_content(self) -> None:
        """Size the window from the content's minimum width (no clipping), capped to the screen."""
        content = self._scroll.widget()
        content.adjustSize()
        hint = content.minimumSizeHint()
        sb = self._scroll.verticalScrollBar().sizeHint().width()
        width = max(460, hint.width() + sb + 4)
        height = 820
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            width = min(width, avail.width())
            height = min(height, avail.height() - 40)
        self.resize(width, max(300, height))

    # ------------------------------------------------------------------
    def load_settings(self, s: Settings) -> None:
        self._loading = True
        self._set_combo(self.backend_combo, s.capture_backend)
        self._set_combo(self.target_combo, s.target_lang)
        self._set_combo(self.service_combo, s.translator)
        self.deepl_key.setText(s.deepl_key)
        self.gcloud_key.setText(s.gcloud_key)
        self.libre_url.setText(s.libre_url)
        self.libre_key.setText(s.libre_key)
        self.split_speaker.setChecked(s.split_speaker)
        self.show_english.setChecked(s.show_english)
        self.chat_only.setChecked(s.chat_lines_only)
        self.ignore_edit.setPlainText("\n".join(s.ignore_phrases))
        for key, cb in self.script_boxes.items():
            cb.setChecked(key in s.ocr_extra_scripts)
        self.interval.setValue(s.interval_ms)
        self.min_conf.setValue(s.min_confidence)
        self.upscale.setChecked(s.upscale_small_text)
        self.font_size.setValue(s.font_size)
        self.opacity.setValue(int(round(s.window_opacity * 100)))
        self.on_top.setChecked(s.always_on_top)
        self.show_original.setChecked(s.show_original)
        self.auto_start.setChecked(s.auto_start)
        self._update_service_fields()
        self._loading = False

    @staticmethod
    def _set_combo(combo: QComboBox, data) -> None:
        idx = combo.findData(data)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _emit(self, name: str, value) -> None:
        if not self._loading:
            self.settingChanged.emit(name, value)

    def _wire(self) -> None:
        self.select_btn.clicked.connect(lambda: self.selectRegionRequested.emit(self.source_combo.currentData() or ""))
        self.start_btn.clicked.connect(self.startStopRequested.emit)
        self.show_tr_btn.clicked.connect(self.showTranslationsRequested.emit)
        self.models_btn.clicked.connect(self.manageModelsRequested.emit)
        self.setup_btn.clicked.connect(self.setupRequested.emit)
        self.backend_combo.currentIndexChanged.connect(
            lambda: None if self._loading else self.backendChangeRequested.emit(self.backend_combo.currentData()))
        self.target_combo.currentIndexChanged.connect(lambda: self._emit("target_lang", self.target_combo.currentData()))
        self.service_combo.currentIndexChanged.connect(self._service_changed)
        self.deepl_key.editingFinished.connect(lambda: self._emit("deepl_key", self.deepl_key.text().strip()))
        self.gcloud_key.editingFinished.connect(lambda: self._emit("gcloud_key", self.gcloud_key.text().strip()))
        self.libre_url.editingFinished.connect(lambda: self._emit("libre_url", self.libre_url.text().strip()))
        self.libre_key.editingFinished.connect(lambda: self._emit("libre_key", self.libre_key.text().strip()))
        self.split_speaker.toggled.connect(lambda v: self._emit("split_speaker", v))
        self.show_english.toggled.connect(lambda v: self._emit("show_english", v))
        self.chat_only.toggled.connect(lambda v: self._emit("chat_lines_only", v))
        self.ignore_edit.textChanged.connect(lambda: None if self._loading else self._ignore_timer.start())
        self._ignore_timer.timeout.connect(lambda: self._emit("ignore_phrases", self.ignore_list()))
        for cb in self.script_boxes.values():
            cb.toggled.connect(lambda _v: self._emit("ocr_extra_scripts", self.selected_scripts()))
        self.interval.valueChanged.connect(lambda v: self._emit("interval_ms", v))
        self.min_conf.valueChanged.connect(lambda v: self._emit("min_confidence", round(v, 2)))
        self.upscale.toggled.connect(lambda v: self._emit("upscale_small_text", v))
        self.font_size.valueChanged.connect(lambda v: self._emit("font_size", v))
        self.opacity.valueChanged.connect(lambda v: self._emit("window_opacity", v / 100))
        self.on_top.toggled.connect(lambda v: self._emit("always_on_top", v))
        self.show_original.toggled.connect(lambda v: self._emit("show_original", v))
        self.auto_start.toggled.connect(lambda v: self._emit("auto_start", v))

    def _service_changed(self) -> None:
        self._update_service_fields()
        self._emit("translator", self.service_combo.currentData())

    def _update_service_fields(self) -> None:
        svc = self.service_combo.currentData()
        form = self._service_form
        form.setRowVisible(self.models_btn, svc == "local")
        form.setRowVisible(self.deepl_key, svc == "deepl")
        form.setRowVisible(self.gcloud_key, svc == "gcloud")
        form.setRowVisible(self.libre_url, svc == "libre")
        form.setRowVisible(self.libre_key, svc == "libre")

    def selected_scripts(self) -> list[str]:
        return [k for k, cb in self.script_boxes.items() if cb.isChecked()]

    # ---- state shown by the controller ------------------------------------
    def set_sources(self, sources: list[Source], current: Optional[str] = None) -> None:
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for s in sources:
            self.source_combo.addItem(s.name, s.id)
        if current is not None:
            self._set_combo(self.source_combo, current)
        self.source_combo.blockSignals(False)
        self.source_combo.setEnabled(len(sources) > 1)

    def set_region_text(self, text: str, has_region: bool) -> None:
        self.region_label.setText(text)
        self.start_btn.setEnabled(has_region)

    def set_running(self, running: bool) -> None:
        self.start_btn.setChecked(running)
        self.start_btn.setText("Stop watching" if running else "Start watching")
        self.select_btn.setEnabled(True)

    def show_preview(self, frame: np.ndarray) -> None:
        pix = QPixmap.fromImage(rgb_to_qimage(frame))
        self.preview.setPixmap(pix.scaled(self.preview.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))

    def set_status(self, text: str) -> None:
        self.status.showMessage(text)

    # sync from translation window toolbar
    def ignore_list(self) -> list[str]:
        return [ln.strip() for ln in self.ignore_edit.toPlainText().splitlines() if ln.strip()]

    def set_ignore_list(self, phrases: list[str]) -> None:
        self._loading = True
        self._ignore_timer.stop()
        self.ignore_edit.setPlainText("\n".join(phrases))
        self._loading = False

    def reflect(self, name: str, value) -> None:
        self._loading = True
        if name == "font_size":
            self.font_size.setValue(value)
        elif name == "always_on_top":
            self.on_top.setChecked(value)
        elif name == "show_original":
            self.show_original.setChecked(value)
        self._loading = False

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing.emit()
        super().closeEvent(event)
