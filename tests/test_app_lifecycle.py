"""App lifecycle: prompt quit during slow work, selector + quit, backend fallback, notices, auto start, logging."""

import logging
import threading
import time

import numpy as np
from PySide6.QtWidgets import QApplication

from chatlens.capture import ImageBackend
from chatlens.config import Region, Settings
from chatlens.ocr import OcrLine
from chatlens.translate import Translation, TranslationError


def _wait_for(pred, timeout_ms=15000):
    # QTest.qWait keeps the GIL, which starves the worker thread; sleep releases it.
    deadline = time.monotonic() + timeout_ms / 1000
    while not pred() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    return pred()


class _Ocr:
    def __init__(self, lines=("[Team] Vlad: привет всем",)):
        self.lines = list(lines)

    def recognize(self, _img):
        return [OcrLine(t, 0.99, (0, 0, 1, 1)) for t in self.lines]


class _Tr:
    name = "fake"

    def translate(self, text, target):
        return {"привет всем": Translation("hello everyone", "ru")}.get(text, Translation(text, "en"))


def _app(translator_factory=_Tr, ocr=None, image=None, **settings):
    from chatlens.app import ChatLensApp

    image = image if image is not None else np.zeros((300, 400, 3), np.uint8)
    ocr = ocr or _Ocr()
    return ChatLensApp(Settings(**settings), ImageBackend(image), save=False,
                       ocr_factory=lambda _c: ocr, translator_factory=translator_factory)


def _notices(app):
    seen = []
    app.tw.set_notice = lambda text, kind="info": seen.append((text, kind))
    return seen


REGION = Region("image", "image", 0, 0, 200, 100)


def test_quit_is_prompt_while_translation_is_stuck(qapp):
    started = threading.Event()

    class Slow:
        name = "slow"
        event = None

        def set_cancel_event(self, event):
            self.event = event

        def translate(self, text, target):
            started.set()
            if self.event is None or not self.event.wait(60):  # e.g. a model download that honours cancel
                time.sleep(60)
            raise TranslationError("download cancelled")

    tr = Slow()
    app = _app(lambda: tr, region=REGION)
    app.start()
    assert _wait_for(started.is_set, 5000)
    t0 = time.monotonic()
    app.shutdown()
    assert time.monotonic() - t0 < 1.5
    assert not app.thread.isRunning()
    assert tr.event is app.processor.cancel_event and tr.event.is_set()


def test_quit_while_selector_open_does_not_restart_watcher(qapp):
    app = _app(region=REGION)
    app.show()
    app.start()
    assert app.watcher.running
    app.select_region("image")
    assert _wait_for(lambda: app._selector is not None, 3000)
    app.shutdown()
    assert app._selector is None
    assert not app.watcher.running
    assert not app.main.isVisible() and not app.tw.isVisible()
    assert not app.thread.isRunning()


def test_failed_backend_switch_is_not_persisted(qapp, monkeypatch):
    from chatlens import app as app_mod
    from chatlens.app import ChatLensApp

    made = []

    def fake_make_backend(kind, parent=None):
        if kind == "qt":
            raise RuntimeError("no portal")
        b = ImageBackend(np.zeros((50, 50, 3), np.uint8), parent)
        made.append(kind)
        return b

    monkeypatch.setattr(app_mod, "make_backend", fake_make_backend)
    monkeypatch.setattr(app_mod.QMessageBox, "warning", lambda *a, **k: None)
    app = ChatLensApp(Settings(capture_backend="qt"), save=False,
                      ocr_factory=lambda _c: _Ocr([]), translator_factory=_Tr)
    try:
        assert app.settings.capture_backend == "auto" and made == ["auto"]  # fell back at startup
        assert "no portal" in app.main.status.currentMessage()
        app.change_backend("qt")
        assert app.settings.capture_backend == "auto"
        app.change_backend("mss")
        assert app.settings.capture_backend == "mss"
    finally:
        app.shutdown()


def test_errors_reach_translation_window_and_clear_on_success(qapp):
    class Failing:
        name = "deepl"
        ok = False

        def translate(self, text, target):
            if not self.ok:
                raise TranslationError("DeepL: no API key set")
            return Translation("hello everyone", "ru")

    tr = Failing()
    app = _app(lambda: tr, region=REGION)
    seen = _notices(app)
    try:
        app.start()
        assert _wait_for(lambda: ("DeepL: no API key set", "error") in seen, 5000)
        assert app.main.status.currentMessage() == "DeepL: no API key set"
        n = len(seen)
        app._on_error("DeepL: no API key set")  # repeated failure: no new notice
        assert len(seen) == n
        tr.ok = True
        app.watcher._last_sig = None  # force another frame through
        app.watcher.processing_done()
        app.watcher._tick()
        assert _wait_for(lambda: len(app.tw.entries()) >= 1, 5000)
        assert seen[-1] == ("", "info")
        assert "new line" in app.main.status.currentMessage()
    finally:
        app.shutdown()


def test_download_status_and_pause_notice(qapp):
    app = _app(region=REGION)
    seen = _notices(app)
    try:
        app._on_processor_status("Downloading offline model ru → en: 12 %")
        assert seen[-1] == ("Downloading offline model ru → en: 12 %", "info")
        app._on_processor_status("Installed offline model ru → en")
        assert seen[-1] == ("", "info")
        app.start()
        app.stop()
        assert "Paused" in seen[-1][0]
        app.start()
        assert seen[-1] == ("", "info")
    finally:
        app.shutdown()


def test_transient_status_returns_to_persistent(qapp):
    app = _app()
    try:
        app._set_status("Stopped")
        app._flash("Watching — 2 new lines", 50)
        assert app.main.status.currentMessage() == "Watching — 2 new lines"
        assert _wait_for(lambda: app.main.status.currentMessage() == "Stopped", 2000)
    finally:
        app.shutdown()


def test_auto_start_on_launch(qapp):
    app = _app(region=REGION, auto_start=True)
    try:
        app.show()
        assert app.watcher.running and app.tw.isVisible()
    finally:
        app.shutdown()
    app = _app(region=REGION)
    try:
        app.show()
        assert not app.watcher.running and app.tw.isVisible()
    finally:
        app.shutdown()


def test_log_file_is_set_up(qapp, tmp_path, monkeypatch):
    import sys

    from chatlens import app as app_mod

    monkeypatch.setattr(app_mod, "_data_dir", lambda: tmp_path / "data")
    root = logging.getLogger()
    before = list(root.handlers)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    try:
        app_mod._setup_logging(False)
        added = [h for h in root.handlers if h not in before]
        assert any(isinstance(h, logging.handlers.RotatingFileHandler) for h in added)
        logging.getLogger("chatlens").warning("hello log")
        for h in added:
            h.flush()
        assert "hello log" in (tmp_path / "data" / "chatlens.log").read_text()
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
                h.close()
        logging.getLogger("chatlens.crash").handlers.clear()


def test_unopenable_log_file_does_not_crash(qapp, tmp_path, monkeypatch):
    from chatlens import app as app_mod

    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(app_mod, "_data_dir", lambda: blocker / "sub")  # parent is a file
    before = list(logging.getLogger().handlers)
    app_mod._setup_logging(False)
    assert logging.getLogger().handlers == before
