"""Offscreen UI tests: selector mapping, translation window rendering, app wiring end to end."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QImage, QTextCursor
from PySide6.QtTest import QTest

from chatlens.capture import ImageBackend, qimage_to_rgb, rgb_to_qimage
from chatlens.config import Region, Settings
from chatlens.ocr import OcrLine
from chatlens.pipeline import ChatEntry
from chatlens.translate import Translation
from chatlens.ui.selector import RegionSelector
from chatlens.ui.translation_window import TranslationWindow
from tests.conftest import render_chat


def test_qimage_roundtrip(qapp):
    arr = (np.arange(7 * 5 * 3) % 256).astype(np.uint8).reshape(7, 5, 3)  # odd width → padded rows
    assert np.array_equal(qimage_to_rgb(rgb_to_qimage(arr)), arr)


def test_selector_maps_drag_to_image_pixels(qapp):
    img = QImage(1000, 500, QImage.Format.Format_RGB888)
    img.fill(Qt.GlobalColor.darkGray)
    sel = RegionSelector(img)
    sel.resize(500, 500)  # image drawn at (0,125) size 500x250 → scale 2
    sel.show()
    got = []
    sel.selected.connect(got.append)
    QTest.mousePress(sel, Qt.MouseButton.LeftButton, pos=QPoint(50, 150))
    QTest.mouseMove(sel, QPoint(150, 200))
    QTest.mouseRelease(sel, Qt.MouseButton.LeftButton, pos=QPoint(250, 250))
    assert got == [QRect(100, 50, 400, 200)]


def test_selector_ignores_stray_click_and_escape_cancels(qapp):
    img = QImage(400, 300, QImage.Format.Format_RGB888)
    sel = RegionSelector(img)
    sel.resize(400, 300)
    sel.show()
    got, cancelled = [], []
    sel.selected.connect(got.append)
    sel.cancelled.connect(lambda: cancelled.append(1))
    QTest.mouseClick(sel, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert got == [] and sel.isVisible()
    QTest.keyClick(sel, Qt.Key.Key_Escape)
    assert cancelled == [1]


def test_selector_clamps_to_image(qapp):
    img = QImage(400, 300, QImage.Format.Format_RGB888)
    sel = RegionSelector(img)
    sel.resize(400, 300)
    r = sel.widget_to_image(QRect(350, 250, 200, 200))
    assert r == QRect(350, 250, 50, 50)


def test_translation_window_renders_and_caps(qapp):
    tw = TranslationWindow(font_size=12, show_original=True, max_entries=3)
    tw.add_entries([ChatEntry("привет", "hello", "Vlad:", "ru")])
    text = tw.view.toPlainText()
    assert "hello" in text and "привет" in text and "Vlad:" in text and "Russian" in text
    tw.set_show_original(False)
    assert "привет" not in tw.view.toPlainText()
    tw.add_entries([ChatEntry(f"m{i}", f"t{i}") for i in range(4)])
    assert len(tw.entries()) == 3
    assert "hello" not in tw.view.toPlainText() and "t3" in tw.view.toPlainText()
    tw.add_entries([ChatEntry("<b>x</b>", "<script>")])  # escaped, not interpreted
    assert "<script>" in tw.view.toPlainText()
    changes = []
    tw.settingsChanged.connect(changes.append)
    tw.bigger_btn.click()
    assert changes[-1] == {"font_size": 13}
    tw.clear()
    assert tw.entries() == [] and tw.view.toPlainText().strip() == ""


def test_settings_roundtrip(tmp_path):
    s = Settings(target_lang="de", region=Region("mss", "2", 10, 20, 300, 200), ocr_extra_scripts=["cyrillic"])
    p = tmp_path / "s.json"
    s.save(p)
    s2 = Settings.load(p)
    assert s2 == s
    p.write_text('{"interval_ms": "fast", "font_size": 20, "region": {"bogus": 1}, "unknown": 5}')
    s3 = Settings.load(p)
    assert s3.interval_ms == Settings().interval_ms and s3.font_size == 20 and s3.region is None
    p.write_text("not json")
    assert Settings.load(p) == Settings()


class _Tr:
    name = "fake"

    def translate(self, text, target):
        return {"привет всем": Translation("hello everyone", "ru")}.get(text, Translation(text, "en"))


def _wait_for(pred, timeout_ms=15000):
    # QTest.qWait keeps the GIL, which starves the worker thread; sleep releases it.
    import time

    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout_ms / 1000
    while not pred() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    return pred()


def test_app_end_to_end_with_fake_ocr(qapp):
    from chatlens.app import ChatLensApp

    class Ocr:
        def recognize(self, img):
            # only "sees" the text if the region is the right size, proving the crop is passed through
            return [OcrLine("[Team] Vlad: привет всем", 0.99, (0, 0, 1, 1)),
                    OcrLine("Mike: gg wp", 0.99, (0, 0, 1, 1))] if img.shape[:2] == (100, 300) else []

    image = np.zeros((400, 600, 3), np.uint8)
    image[150:160, 100:300] = 255
    app = ChatLensApp(Settings(), ImageBackend(image), save=False,
                      ocr_factory=lambda _c: Ocr(), translator_factory=_Tr)
    try:
        app.show()
        app.select_region("image")
        assert _wait_for(lambda: app._selector is not None, 3000)
        assert not app.main.isVisible()  # hidden during selection
        app._selector._finish(QRect(50, 100, 300, 100))
        assert app.settings.region == Region("image", "image", 50, 100, 300, 100)
        assert app.watcher.running and app.main.isVisible() and app.tw.isVisible()
        assert _wait_for(lambda: len(app.tw.entries()) >= 1)
        e = app.tw.entries()[0]
        assert (e.prefix, e.translated) == ("[Team] Vlad:", "hello everyone")
        assert len(app.tw.entries()) == 1  # english line skipped
        app.on_setting("font_size", 18)
        assert app.tw.font_size == 18
        app.toggle_running()
        assert not app.watcher.running
    finally:
        app.shutdown()
    assert not app.thread.isRunning()


@pytest.mark.ocr
def test_app_end_to_end_with_real_ocr(qapp, cjk_font_path):
    from chatlens.app import ChatLensApp

    chat = render_chat(["[Team] Vlad: привет всем", "Mike: gg wp everyone"], cjk_font_path)
    image = np.full((600, 900, 3), 60, np.uint8)
    image[300:300 + chat.shape[0], 100:100 + chat.shape[1]] = chat
    app = ChatLensApp(Settings(ocr_extra_scripts=["cyrillic"]), ImageBackend(image), save=False,
                      translator_factory=_Tr)
    try:
        app.settings.region = Region("image", "image", 100, 300, chat.shape[1], chat.shape[0])
        app.start()
        assert _wait_for(lambda: len(app.tw.entries()) >= 1, 60000)
        assert app.tw.entries()[0].translated == "hello everyone"
    finally:
        app.shutdown()


def _fake_app(image=None, **settings):
    from chatlens.app import ChatLensApp

    image = image if image is not None else np.zeros((300, 400, 3), np.uint8)
    return ChatLensApp(Settings(**settings), ImageBackend(image), save=False,
                       ocr_factory=lambda _c: type("O", (), {"recognize": lambda self, i: []})(),
                       translator_factory=_Tr)


def test_shutdown_during_selection_does_not_reopen_windows(qapp):
    app = _fake_app()
    app.show()
    app.select_region("image")
    assert _wait_for(lambda: app._selector is not None, 3000)
    app.shutdown()
    assert not app.main.isVisible() and not app.tw.isVisible()
    assert not app.thread.isRunning()


def test_snapshot_that_never_arrives_restores_windows(qapp):
    app = _fake_app()
    try:
        app.backend.request_snapshot = lambda _sid: None  # e.g. portal dialog dismissed silently
        app.show()
        app.select_region("image")
        assert not app.main.isVisible()
        app._snapshot_timeout(app._snapshot_token)
        assert app.main.isVisible() and app._awaiting_snapshot is None
        assert not app.tw.isVisible()  # it was hidden before, so it stays hidden
    finally:
        app.shutdown()


def test_corrupt_saved_geometry_is_ignored(qapp):
    app = _fake_app(control_geometry="zz-not-hex", translation_geometry="also bad")
    app.shutdown()


def test_models_dialog_downloads_selected(qapp, tmp_path):
    from PySide6.QtCore import Qt as _Qt

    from chatlens.local_translate import ModelIndex
    from chatlens.ui.models_dialog import ModelsDialog

    index_data = [
        {"from_code": c, "to_code": "en", "from_name": n, "to_name": "English", "package_version": "1",
         "links": [f"https://example.invalid/{c}.argosmodel"]}
        for c, n in (("ru", "Russian"), ("sv", "Swedish"), ("ja", "Japanese"))
    ]

    class Store:
        def __init__(self):
            session = type("S", (), {"get": lambda *a, **k: type("R", (), {"json": lambda s: index_data,
                                                                         "raise_for_status": lambda s: None})()})()
            self.index = ModelIndex(tmp_path, session)
            self.installed = {"ja"}

        def is_installed(self, pkg):
            return pkg.from_code in self.installed

        def install(self, pkg, status=None, cancelled=None):
            status and status(f"Downloading {pkg.from_name}")
            self.installed.add(pkg.from_code)

    store = Store()
    dlg = ModelsDialog(store, "en")
    assert _wait_for(lambda: dlg.list.count() == 3, 5000)
    items = {dlg.list.item(i).text(): dlg.list.item(i) for i in range(3)}
    assert items["Japanese  — installed"].checkState() == _Qt.CheckState.Checked
    assert items["Russian"].checkState() == _Qt.CheckState.Unchecked  # nothing pre-ticked (~150 MB each)
    assert items["Swedish"].checkState() == _Qt.CheckState.Unchecked
    assert "Nothing selected" in dlg.summary.text()
    assert dlg.info.textFormat() == _Qt.TextFormat.PlainText and dlg.status.textFormat() == _Qt.TextFormat.PlainText
    items["Russian"].setCheckState(_Qt.CheckState.Checked)
    assert "1 selected" in dlg.summary.text() and "approx. 150 MB" in dlg.summary.text()
    dlg.download_btn.click()
    assert _wait_for(lambda: "Done" in dlg.status.text(), 5000), dlg.status.text()
    assert store.installed == {"ja", "ru"}
    dlg.reject()


def test_models_dialog_reject_does_not_block_and_closes_after_cancel(qapp, tmp_path):
    import threading
    import time

    from chatlens.ui.models_dialog import ModelsDialog

    release = threading.Event()

    class Index:
        def packages(self):
            release.wait(10)
            return {}

    store = type("Store", (), {"index": Index()})()
    dlg = ModelsDialog(store, "en")
    dlg.show()
    finished = []
    dlg.finished.connect(finished.append)
    t0 = time.monotonic()
    dlg.reject()
    assert time.monotonic() - t0 < 1.0  # GUI not blocked
    assert finished == [] and "Cancelling" in dlg.status.text() and not dlg.close_btn.isEnabled()
    release.set()
    assert _wait_for(lambda: finished, 5000)


def test_offline_is_default_and_shows_models_button(qapp):
    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings())
    assert w.service_combo.currentData() == "local"
    assert not w.models_btn.isHidden()
    w.service_combo.setCurrentIndex(w.service_combo.findData("deepl"))
    assert w.models_btn.isHidden()
    assert not w.deepl_key.isHidden() and w.gcloud_key.isHidden() and w.libre_url.isHidden()
    assert w._service_form.labelForField(w.libre_key).isHidden()
    w.service_combo.setCurrentIndex(w.service_combo.findData("libre"))
    assert w.deepl_key.isHidden() and not w.libre_url.isHidden() and not w.libre_key.isHidden()


def test_control_window_buttons_are_not_clipped(qapp):
    from PySide6.QtCore import QPoint as _P
    from PySide6.QtWidgets import QApplication, QPushButton

    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings())
    w.show()
    QApplication.processEvents()
    assert w.width() <= 520
    viewport = w._scroll.viewport()
    buttons = [b for b in w.findChildren(QPushButton) if b.isVisibleTo(w)]
    assert buttons
    for b in buttons:
        left = b.mapTo(viewport, _P(0, 0)).x()
        assert left >= 0 and left + b.width() <= viewport.width(), (b.text(), left, b.width(), viewport.width())
    assert w._scroll.horizontalScrollBar().maximum() == 0  # no horizontal scrolling needed
    assert w.region_label.textFormat() == Qt.TextFormat.PlainText


def test_auto_start_checkbox(qapp):
    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings(auto_start=True))
    assert w.auto_start.isChecked()
    got = []
    w.settingChanged.connect(lambda n, v: got.append((n, v)))
    w.auto_start.setChecked(False)
    assert got == [("auto_start", False)]
    w.load_settings(Settings(auto_start=True))
    assert w.auto_start.isChecked() and got == [("auto_start", False)]
    assert w.min_conf.toolTip()


def test_selector_hint_mentions_enter_only_with_previous_region(qapp):
    img = QImage(400, 300, QImage.Format.Format_RGB888)
    assert "Enter" not in RegionSelector(img).hint_text()
    assert "Enter: keep previous region" in RegionSelector(img, QRect(10, 10, 50, 50)).hint_text()


def test_preview_does_not_grow_with_each_frame(qapp):
    from PySide6.QtWidgets import QApplication

    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings())
    w.show()
    QApplication.processEvents()
    frame = np.full((700, 1600, 3), 128, np.uint8)  # big region, wide aspect
    sizes = []
    for _ in range(15):
        w.show_preview(frame)
        QApplication.processEvents()
        sizes.append((w.preview.width(), w.preview.height(), w.width(), w.height()))
    assert sizes[-1] == sizes[1], sizes
    assert w.preview.height() <= 200


def test_right_click_ignore_removes_entry_and_updates_settings(qapp):
    app = _fake_app()
    try:
        app.tw.show()
        app.tw.add_entries([ChatEntry("Добро пожаловать!", "Welcome!", "Server:", "ru"),
                            ChatEntry("привет", "hi", "Vlad:", "ru")])
        QTest.qWait(10)
        block1 = app.tw.view.document().findBlockByNumber(1)
        pos = app.tw.view.cursorRect(QTextCursor(block1)).center()
        assert app.tw.entry_at(pos).original == "привет"
        app.tw.ignore_entry(app.tw.entries()[0])
        assert [e.original for e in app.tw.entries()] == ["привет"]
        assert app.settings.ignore_phrases == ["Добро пожаловать!"]
        assert app.main.ignore_list() == ["Добро пожаловать!"]
        app.add_ignore("добро пожаловать")  # same after normalising: no duplicate
        assert app.settings.ignore_phrases == ["Добро пожаловать!"]
        assert "добропожаловать" in app._processor_config().ignore_phrases
    finally:
        app.shutdown()


def test_ignore_box_saves_after_typing(qapp):
    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings())
    got = []
    w.settingChanged.connect(lambda n, v: got.append((n, v)))
    w.ignore_edit.setPlainText("Welcome to the server\n\n  gg  ")
    assert _wait_for(lambda: got, 3000)
    assert got[-1] == ("ignore_phrases", ["Welcome to the server", "gg"])


def _scroll_up(tw):
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()
    sb = tw.view.verticalScrollBar()
    assert sb.maximum() > 200
    sb.setValue(sb.maximum() // 2)
    return sb


def test_translation_window_trims_without_jumping_when_scrolled_up(qapp):
    tw = TranslationWindow(font_size=12, show_original=False, max_entries=60)
    tw.resize(400, 300)
    tw.show()
    tw.add_entries([ChatEntry(f"o{i}", f"line {i}") for i in range(60)])
    sb = _scroll_up(tw)
    doc = tw.view.document()
    # the entry at the top of the view before the trim
    top_before = tw.entry_at(QPoint(10, 10)).translated
    tw.add_entries([ChatEntry("o60", "line 60"), ChatEntry("o61", "line 61")])
    assert len(tw.entries()) == 60 and doc.blockCount() == 60
    assert tw.entries()[0].translated == "line 2" and doc.firstBlock().text().endswith("line 2")
    assert doc.lastBlock().text().endswith("line 61")
    assert tw.entry_at(QPoint(10, 10)).translated == top_before  # view didn't move
    assert sb.value() < sb.maximum() - 4
    assert tw.new_btn.isVisible()
    tw.new_btn.click()
    assert sb.value() == sb.maximum() and not tw.new_btn.isVisible()
    # every block still maps to its entry
    block = doc.findBlockByNumber(10)
    pos = tw.view.cursorRect(QTextCursor(block)).center()
    assert tw.entry_at(pos) is tw.entries()[10]


def test_translation_window_follows_bottom(qapp):
    tw = TranslationWindow(font_size=12, max_entries=50)
    tw.resize(400, 300)
    tw.show()
    tw.add_entries([ChatEntry(f"o{i}", f"line {i}") for i in range(80)])
    sb = tw.view.verticalScrollBar()
    tw.add_entries([ChatEntry("x", "newest")])
    assert sb.value() == sb.maximum() and not tw.new_btn.isVisible()
    assert tw.view.document().blockCount() == 50


def test_translation_window_notice(qapp):
    tw = TranslationWindow()
    tw.show()
    assert tw.notice.isHidden()
    tw.set_notice("<b>DeepL</b> quota exceeded", "error")
    assert not tw.notice.isHidden() and tw.notice.text() == "<b>DeepL</b> quota exceeded"
    assert tw.notice.textFormat() == Qt.TextFormat.PlainText and tw.notice.property("kind") == "error"
    tw.notice.setText("sentinel")
    tw.set_notice("<b>DeepL</b> quota exceeded", "error")  # same text: no-op
    assert tw.notice.text() == "sentinel"
    tw.set_notice("Downloading model…")
    assert tw.notice.property("kind") == "info" and tw.notice.text() == "Downloading model…"
    tw.set_notice("")
    assert tw.notice.isHidden()


def test_translation_window_shortcuts_and_copy(qapp):
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    tw = TranslationWindow(font_size=14)
    tw.show()
    tw.activateWindow()
    QApplication.processEvents()
    changes = []
    tw.settingsChanged.connect(changes.append)
    QTest.keyClick(tw.view, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier)
    assert tw.font_size == 15
    QTest.keyClick(tw.view, Qt.Key.Key_Minus, Qt.KeyboardModifier.ControlModifier)
    assert tw.font_size == 14
    QTest.keyClick(tw.view, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier)
    assert tw.top_btn.isChecked()
    assert "Ctrl+P" in tw.top_btn.toolTip() and "Ctrl+L" in tw.clear_btn.toolTip()
    e = ChatEntry("привет", "hello", "Vlad:", "ru")
    assert TranslationWindow.entry_text(e) == "Vlad: hello (привет)"
    tw.copy_entry(e)
    assert QGuiApplication.clipboard().text() == "Vlad: hello (привет)"
    assert TranslationWindow.entry_text(ChatEntry("gg wp")) == "gg wp"
    assert not hasattr(TranslationWindow, "closed")


def test_translation_window_updates_waiting_line_in_place(qapp):
    from dataclasses import replace

    tw = TranslationWindow()
    waiting = ChatEntry("привет", prefix="Vlad:", source_lang="ru", pending="Waiting for the Russian model to download")
    tw.add_entries([ChatEntry("a", "b"), waiting, ChatEntry("c", "d")])
    assert "Russian model" in tw.view.toPlainText()
    tw.update_entries([replace(waiting, pending="", translated="hello")])
    assert [e.translated for e in tw.entries()] == ["b", "hello", "d"]
    text = tw.view.toPlainText()
    assert "hello" in text and "Russian model" not in text
    tw.clear()
    tw.update_entries([replace(waiting, translated="late")])  # cleared meanwhile: ignored
    assert tw.entries() == []
