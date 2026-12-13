"""Application wiring: windows, capture backend, watcher (GUI thread) and processor (worker thread)."""

from __future__ import annotations

import argparse
import os
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QLoggingCategory, Qt, QObject, QRect, QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from chatlens import __version__
from chatlens.capture import CaptureBackend, ImageBackend, MssBackend, make_backend, rgb_to_qimage
from chatlens.config import Region, Settings
from chatlens.pipeline import ChatEntry, Processor, ProcessorConfig, Watcher
from chatlens.textutil import normalize
from chatlens.translate import make_translator
from chatlens.ui.main_window import MainWindow
from chatlens.ui.selector import RegionSelector, find_screen
from chatlens.ui.translation_window import TranslationWindow

log = logging.getLogger("chatlens")

PROCESSOR_FIELDS = {"target_lang", "split_speaker", "show_english", "ocr_extra_scripts", "min_confidence",
                    "upscale_small_text", "chat_lines_only", "ignore_phrases"}
QUIET_QT_LOG_RULES = "qt.multimedia.ffmpeg.info=false\nqt.qpa.services.warning=false"
TRANSLATOR_FIELDS = {"translator", "deepl_key", "libre_url", "libre_key", "gcloud_key"}
FLASH_MS = 4000  # how long transient status messages stay before the persistent one returns
PAUSED_NOTICE = "Paused — press “Start watching” in the ChatLens window"
# Worker threads that would not stop at quit: kept referenced so Qt never destroys a running QThread.
_STUCK_THREADS: list[QThread] = []


def _create_backend(kind: str, parent: QObject) -> tuple[CaptureBackend, str, str]:
    """make_backend with fallbacks. Returns (backend, kind that took effect, error message or "")."""
    try:
        return make_backend(kind, parent), kind, ""
    except Exception as exc:
        log.warning("Could not start capture method %r: %s", kind, exc)
        error = f"Could not start capture method “{kind}”: {exc}"
    if kind != "auto":
        try:
            return make_backend("auto", parent), "auto", error
        except Exception as exc:
            log.warning("Could not start the automatic capture method: %s", exc)
    return MssBackend(parent), "mss", error


class ChatLensApp(QObject):
    sigApplyConfig = Signal(object)
    sigResetTranslator = Signal()
    sigResetRegion = Signal()

    def __init__(self, settings: Settings, backend: Optional[CaptureBackend] = None, save: bool = True,
                 ocr_factory=None, translator_factory=None) -> None:
        super().__init__()
        self.settings = settings
        self._save_enabled = save
        self._fixed_backend = backend is not None
        backend_error = ""
        if backend is None:
            backend, kind, backend_error = _create_backend(settings.capture_backend, self)
            settings.capture_backend = kind
        self.backend = backend
        self._wire_backend(self.backend)
        self._selector: Optional[RegionSelector] = None
        self._awaiting_snapshot: Optional[str] = None
        self._was_running = False

        # windows
        self.main = MainWindow(settings)
        self.tw = TranslationWindow(settings.font_size, settings.show_original, settings.always_on_top, settings.max_entries)
        self.tw.setWindowOpacity(settings.window_opacity)
        self.tw.restore_geometry_hex(settings.translation_geometry)
        if settings.control_geometry:
            try:
                self.main.restoreGeometry(bytes.fromhex(settings.control_geometry))
            except ValueError:
                log.warning("Ignoring unreadable saved window geometry")
        self._shutting_down = False
        self._tw_was_visible = False
        self._snapshot_token = 0
        self._status_base = ""
        self._status_token = 0
        self._notice: tuple[str, str] = ("", "info")
        self._last_logged_error = ""

        # worker
        self.thread = QThread()
        self.thread.setObjectName("chatlens-worker")
        self.processor = Processor(translator_factory or self._make_translator, self._processor_config(), ocr_factory)
        self.processor.moveToThread(self.thread)
        self.watcher = Watcher(self.backend, settings.interval_ms, self)

        self.watcher.requestProcess.connect(self.processor.process)
        self.processor.finished.connect(self.watcher.processing_done)
        self.processor.entries.connect(self._on_entries)
        self.processor.entriesUpdated.connect(self.tw.update_entries)
        self.processor.status.connect(self._on_processor_status)
        self.processor.error.connect(self._on_error)
        self.watcher.status.connect(self._set_status)
        self.watcher.frameCaptured.connect(self._on_frame)
        self.sigApplyConfig.connect(self.processor.apply_config)
        self.sigResetTranslator.connect(self.processor.reset_translator)
        self.sigResetRegion.connect(self.processor.reset_region)
        self.thread.start()

        self.main.selectRegionRequested.connect(self.select_region)
        self.main.startStopRequested.connect(self.toggle_running)
        self.main.showTranslationsRequested.connect(self.show_translation_window)
        self.main.settingChanged.connect(self.on_setting)
        self.main.backendChangeRequested.connect(self.change_backend)
        self.main.manageModelsRequested.connect(self.manage_models)
        self.main.setupRequested.connect(self.run_setup)
        self.main.closing.connect(self.shutdown)
        self.tw.settingsChanged.connect(self._on_tw_setting)
        self.tw.ignoreRequested.connect(self.add_ignore)

        self._refresh_sources()
        self._refresh_region_label()
        self._set_status(backend_error or f"ChatLens {__version__} — capture: {self.backend.name}")

    # ---- helpers ---------------------------------------------------------
    def _wire_backend(self, backend: CaptureBackend) -> None:
        backend.snapshotReady.connect(self._on_snapshot)
        backend.errorOccurred.connect(self._on_backend_error)

    def _processor_config(self) -> ProcessorConfig:
        s = self.settings
        return ProcessorConfig(s.target_lang, s.split_speaker, s.show_english, tuple(s.ocr_extra_scripts),
                               s.min_confidence, s.upscale_small_text, s.chat_lines_only,
                               frozenset(k for k in (normalize(p) for p in s.ignore_phrases) if k))

    def _make_translator(self):
        s = self.settings
        return make_translator(s.translator, s.deepl_key, s.libre_url, s.libre_key, s.gcloud_key)

    def _set_status(self, text: str) -> None:
        """Persistent status-bar message (errors, downloads, state)."""
        self._status_token += 1
        self._status_base = text
        self.main.set_status(text)

    def _flash(self, text: str, ms: int = FLASH_MS) -> None:
        """Transient status-bar message; the persistent one comes back after `ms`."""
        self._status_token += 1
        token = self._status_token
        self.main.set_status(text)
        QTimer.singleShot(ms, lambda: token == self._status_token and self.main.set_status(self._status_base))

    def _set_notice(self, text: str, kind: str = "info") -> None:
        """Banner in the translation window (where the user is looking); deduped."""
        if (text, kind) == self._notice or (not text and not self._notice[0]):
            return
        self._notice = (text, kind)
        if hasattr(self.tw, "set_notice"):
            self.tw.set_notice(text, kind)

    def _save(self) -> None:
        if self._save_enabled:
            self.settings.save()

    def _refresh_sources(self) -> None:
        try:
            sources = self.backend.sources()
        except Exception as exc:
            sources = []
            self._set_status(f"Could not list screens: {exc}")
        r = self.settings.region
        self.main.set_sources(sources, r.source if r else None)

    def _source_name(self, source_id: str) -> str:
        try:
            for s in self.backend.sources():
                if s.id == source_id:
                    return s.name
        except Exception:
            pass
        return source_id

    def _region_usable(self) -> bool:
        r = self.settings.region
        return bool(r and r.is_valid() and r.backend == self.backend.name)

    def _refresh_region_label(self) -> None:
        r = self.settings.region
        if r is None:
            self.main.set_region_text("No region selected. Click “Select region…” and drag over the game chat.", False)
        elif r.backend != self.backend.name:
            self.main.set_region_text("The saved region was made with another capture method; select it again.", False)
        else:
            self.main.set_region_text(f"{self._source_name(r.source)}\n{r.w}×{r.h} px at ({r.x}, {r.y})", True)

    # ---- region selection -------------------------------------------------
    def select_region(self, source_id: str) -> None:
        if self._selector is not None:
            return
        if not source_id:
            try:
                srcs = self.backend.sources()
            except Exception as exc:
                log.warning("Could not list screens: %s", exc)
                self._set_status(f"Could not list screens: {exc}")
                return
            if not srcs:
                self._set_status("No screens available to capture")
                return
            source_id = srcs[0].id
        self._was_running = self.watcher.running
        self.watcher.stop()
        self.main.set_running(False)
        self._awaiting_snapshot = source_id
        self._tw_was_visible = self.tw.isVisible()
        # Hide our windows so they aren't in the snapshot, then give the compositor a moment.
        self.main.hide()
        self.tw.hide()
        portal = getattr(self.backend, "portal_mode", False)
        if portal:
            self._set_status("Choose the screen with the game in the system share dialog…")
        QTimer.singleShot(350, lambda: self.backend.request_snapshot(source_id))
        # Never leave the app invisible: if no snapshot arrives (e.g. the share dialog was
        # dismissed without an error), bring the windows back.
        self._snapshot_token += 1
        token = self._snapshot_token
        QTimer.singleShot(90_000 if portal else 10_000, lambda: self._snapshot_timeout(token))

    def _snapshot_timeout(self, token: int) -> None:
        if token != self._snapshot_token or self._awaiting_snapshot is None or self._selector is not None:
            return
        self._awaiting_snapshot = None
        self._restore_windows()
        self._set_status("No screen image arrived. Try “Select region…” again (on Wayland, pick a screen in the share dialog).")

    def _on_snapshot(self, source_id: str, frame: np.ndarray) -> None:
        if self._awaiting_snapshot != source_id or self._selector is not None:
            return
        self._awaiting_snapshot = None
        r = self.settings.region
        initial = QRect(r.x, r.y, r.w, r.h) if r and r.source == source_id and r.backend == self.backend.name else None
        sel = RegionSelector(rgb_to_qimage(frame), initial)
        sel.selected.connect(lambda rect, sid=source_id: self._on_region_selected(sid, rect))
        sel.cancelled.connect(self._on_selection_cancelled)
        self._selector = sel
        try:
            geometry = next((s.geometry for s in self.backend.sources() if s.id == source_id), None)
        except Exception as exc:
            log.warning("Could not list screens: %s", exc)
            geometry = None
        sel.show_on(find_screen(geometry))

    def _restore_windows(self) -> None:
        self._selector = None
        if self._shutting_down:
            return
        self.main.show()
        if self._tw_was_visible:
            self.tw.show()

    def _on_region_selected(self, source_id: str, rect: QRect) -> None:
        if self._shutting_down:
            return
        self.settings.region = Region(self.backend.name, source_id, rect.x(), rect.y(), rect.width(), rect.height())
        self._save()
        self._refresh_region_label()
        self.sigResetRegion.emit()
        self._restore_windows()
        self.start()

    def _on_selection_cancelled(self) -> None:
        if self._selector is None or self._shutting_down:
            return
        self._restore_windows()
        if self._was_running and self._region_usable():
            self.start()

    # ---- run control --------------------------------------------------------
    def start(self) -> None:
        if not self._region_usable():
            self._set_status("Select a region first")
            self.main.set_running(False)
            return
        self.watcher.set_interval(self.settings.interval_ms)
        self.watcher.start(self.settings.region)
        self.main.set_running(True)
        self._set_status("Watching")
        if self._notice[0] == PAUSED_NOTICE:
            self._set_notice("")
        self.show_translation_window()

    def stop(self) -> None:
        self.watcher.stop()
        self.main.set_running(False)
        self._set_status("Stopped")
        if self._region_usable() and not self._shutting_down:
            self._set_notice(PAUSED_NOTICE, "info")

    def toggle_running(self) -> None:
        self.stop() if self.watcher.running else self.start()

    def show_translation_window(self) -> None:
        self.tw.show()
        self.tw.raise_()

    def manage_models(self) -> None:
        from chatlens.local_translate import shared_store
        from chatlens.ui.models_dialog import ModelsDialog

        ModelsDialog(shared_store(), self.settings.target_lang, self.main).exec()

    def run_setup(self, store_factory=None) -> bool:
        """Show the setup wizard; apply its choices if accepted. Returns True if accepted."""
        from chatlens.ui.onboarding import SetupWizard

        wizard = SetupWizard(self.settings, store_factory, self.main)
        accepted = wizard.exec() == SetupWizard.DialogCode.Accepted
        if accepted:
            for name, value in wizard.chosen_settings().items():
                if getattr(self.settings, name) != value:
                    self.on_setting(name, value)
            self.main.load_settings(self.settings)
            self._set_status("Setup done. Next: click “Select region…” and drag over the game's chat.")
        elif not self.settings.onboarded:
            self._set_status("Setup skipped: offline translation is on. Change it under Translation, "
                             "or click “Run setup again…”.")
        wizard.deleteLater()
        if not self.settings.onboarded:
            self.settings.onboarded = True  # don't ask again on every launch; the button re-runs it
            self._save()
        return accepted

    def change_backend(self, kind: str) -> None:
        if self._fixed_backend:
            self.settings.capture_backend = kind
            self._save()
            return
        running = self.watcher.running
        self.watcher.stop()
        old = self.backend
        old.close()
        old.deleteLater()
        self.backend, effective, error = _create_backend(kind, self)
        # Persist only what actually took effect, so a broken choice doesn't break the next launch.
        self.settings.capture_backend = effective
        self._save()
        if error:
            box = QMessageBox(QMessageBox.Icon.Warning, "ChatLens", f"{error}\nUsing “{self.backend.name}” instead.",
                              QMessageBox.StandardButton.Ok, self.main)
            box.setTextFormat(Qt.TextFormat.PlainText)  # error text may contain markup-like characters
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()  # non-blocking: don't freeze capture behind a modal loop
            self._reflect_backend_choice(effective)
        self._wire_backend(self.backend)
        self.watcher.set_backend(self.backend)
        self._refresh_sources()
        self._refresh_region_label()
        self._set_status(f"Capture: {self.backend.name}")
        if running and self._region_usable():
            self.start()
        else:
            self.main.set_running(False)

    def _reflect_backend_choice(self, kind: str) -> None:
        combo = getattr(self.main, "backend_combo", None)
        if combo is None:
            return
        idx = combo.findData(kind)
        if idx >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    # ---- settings -------------------------------------------------------------
    def on_setting(self, name: str, value) -> None:
        setattr(self.settings, name, value)
        self._save()
        if name in PROCESSOR_FIELDS:
            self.sigApplyConfig.emit(self._processor_config())
        if name in TRANSLATOR_FIELDS:
            self.sigResetTranslator.emit()
        if name == "interval_ms":
            self.watcher.set_interval(value)
        elif name == "font_size":
            self.tw.set_font_size(value)
        elif name == "window_opacity":
            self.tw.setWindowOpacity(value)
        elif name == "always_on_top":
            self.tw.set_always_on_top(value)
        elif name == "show_original":
            self.tw.set_show_original(value)

    def add_ignore(self, text: str) -> None:
        key = normalize(text)
        if not key or key in {normalize(p) for p in self.settings.ignore_phrases}:
            return
        phrases = [*self.settings.ignore_phrases, text.strip()]
        self.main.set_ignore_list(phrases)
        self.on_setting("ignore_phrases", phrases)
        self._flash(f"Ignoring “{text.strip()[:40]}”; edit the list under Ignore")

    def _on_tw_setting(self, changes: dict) -> None:
        for name, value in changes.items():
            setattr(self.settings, name, value)
            self.main.reflect(name, value)
        self._save()

    # ---- results ---------------------------------------------------------------
    def _on_entries(self, entries: list[ChatEntry]) -> None:
        self.tw.add_entries(entries)
        if not any(not e.error for e in entries):
            return  # only failures: keep the error visible
        self._last_logged_error = ""
        if self.watcher.running:
            if self._notice[0] != PAUSED_NOTICE:
                self._set_notice("")
            self._status_base = "Watching"
            self._flash(f"Watching — {len(entries)} new line{'s' if len(entries) != 1 else ''}")

    def _on_frame(self, frame: np.ndarray) -> None:
        # Only while someone is looking at it: during play the game has focus.
        if self.main.isVisible() and self.main.isActiveWindow() and not self.main.isMinimized():
            self.main.show_preview(frame)

    def _on_processor_status(self, message: str) -> None:
        if message.startswith(("Downloading", "Loading")):
            self._set_status(message)
            if message.startswith("Downloading"):
                self._set_notice(message, "info")
        else:
            if self._notice[1] == "info" and self._notice[0].startswith("Downloading"):
                self._set_notice("")
            if self._status_base.startswith(("Downloading", "Loading")):
                self._status_base = "Watching" if self.watcher.running else "Stopped"
            self._flash(message)

    def _on_error(self, message: str) -> None:
        if message != self._last_logged_error:  # the same failure repeats for every frame
            log.warning(message)
            self._last_logged_error = message
        if self._status_base != message:
            self._set_status(message)
        self._set_notice(message, "error")

    def _on_backend_error(self, message: str) -> None:
        log.warning(message)
        self._set_status(message)
        if self._awaiting_snapshot is not None:
            self._awaiting_snapshot = None
            self._restore_windows()

    # ---- lifecycle -----------------------------------------------------------
    def show(self) -> None:
        self.main.show()
        if not self._region_usable():
            return
        if getattr(self.settings, "auto_start", False):
            self.start()
            if getattr(self.backend, "portal_mode", False):
                self._set_status("Watching on launch — choose the screen with the game in the system share dialog…")
        else:
            self.tw.show()
            self._set_notice(PAUSED_NOTICE, "info")

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._awaiting_snapshot = None
        self.watcher.stop()
        self.settings.translation_geometry = self.tw.geometry_hex()
        self.settings.control_geometry = bytes(self.main.saveGeometry().toHex()).decode()
        self._save()
        self.tw.close()
        selector, self._selector = self._selector, None
        if selector is not None:
            selector.close()
        # Thread-safe: makes the worker stop waiting on translations and aborts model downloads.
        self.processor.cancel_event.set()
        self.thread.quit()
        if not self.thread.wait(2000):
            log.warning("Worker thread still busy at quit; cancelling pending translations")
            self.processor.shutdown()
            if not self.thread.wait(3000):
                log.error("Worker thread did not stop; terminating it")
                _STUCK_THREADS.append(self.thread)  # never let Qt destroy a running QThread
                self.thread.terminate()
                self.thread.wait(1000)
        self.processor.shutdown()
        self.backend.close()


def _data_dir() -> Path:
    from chatlens.local_translate import models_dir

    return models_dir().parent


def _setup_logging(debug: bool) -> None:
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.DEBUG if debug else logging.INFO, format=fmt)
    try:
        path = _data_dir() / "chatlens.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=1 << 20, backupCount=3, encoding="utf-8")
    except Exception as exc:  # a read-only or odd home directory must not stop the app
        log.warning("Could not open the log file: %s", exc)
        return
    handler.setFormatter(logging.Formatter(fmt))
    logging.getLogger().addHandler(handler)

    # Unhandled exceptions (including ones raised in Qt slots) go to the log file too; the
    # default hook still prints them to stderr, so the crash logger doesn't propagate.
    crash_log = logging.getLogger("chatlens.crash")
    crash_log.propagate = False
    crash_log.addHandler(handler)
    previous = sys.excepthook

    def excepthook(exc_type, exc, tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            crash_log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
        previous(exc_type, exc, tb)

    sys.excepthook = excepthook


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="chatlens", description="Translate game chat from a screen region.")
    parser.add_argument("--source-image", help="use a static image instead of the screen (testing/demo)")
    parser.add_argument("--reset", action="store_true", help="forget saved settings")
    parser.add_argument("--debug", action="store_true", help="verbose logging")
    parser.add_argument("--version", action="version", version=f"ChatLens {__version__}")
    args = parser.parse_args(argv)

    _setup_logging(args.debug)
    import platform

    log.info("ChatLens %s starting (Python %s, %s, session=%s)", __version__, platform.python_version(),
             platform.platform(), os.environ.get("XDG_SESSION_TYPE", "n/a"))

    if not args.debug:
        # Harmless startup chatter: the FFmpeg banner, and the portal app-ID warning shown when
        # packaging/chatlens.desktop isn't installed. QT_LOGGING_RULES still overrides this.
        QLoggingCategory.setFilterRules(QUIET_QT_LOG_RULES)
    qapp = QApplication.instance() or QApplication(sys.argv[:1])
    qapp.setApplicationName("ChatLens")
    qapp.setOrganizationName("ChatLens")
    qapp.setDesktopFileName("chatlens")

    # Import the OCR stack on the main thread up front: a heavy first import from the
    # worker thread can stall behind the GUI thread's GIL use.
    import chatlens.ocr  # noqa: F401
    import rapidocr  # noqa: F401

    settings = Settings() if args.reset else Settings.load()
    backend = None
    if args.source_image:
        backend = ImageBackend.from_file(args.source_image)
        settings.capture_backend = "auto"
    app = ChatLensApp(settings, backend, save=not args.source_image)
    qapp.aboutToQuit.connect(app.shutdown)
    app.show()
    if not settings.onboarded and not args.source_image:
        QTimer.singleShot(0, app.run_setup)  # first run: once the main window is up
    return qapp.exec()


if __name__ == "__main__":
    raise SystemExit(main())
