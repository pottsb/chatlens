"""First-run setup wizard."""

import time

import pytest
from PySide6.QtWidgets import QApplication, QWizard

from chatlens.config import Settings
from chatlens.local_translate import ModelIndex
from chatlens.translate import TranslationError
from chatlens.ui.onboarding import PAGE_DONE, PAGE_PACKS, PAGE_SERVICE, SERVICES, SetupWizard


def _wait_for(pred, timeout_ms=5000):
    deadline = time.monotonic() + timeout_ms / 1000
    while not pred() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    return pred()


class FakeStore:
    def __init__(self, tmp_path, slow=False):
        data = [{"from_code": c, "to_code": "en", "from_name": n, "to_name": "English", "package_version": "1",
                 "links": [f"https://example.invalid/{c}.argosmodel"]}
                for c, n in (("ru", "Russian"), ("es", "Spanish"), ("ja", "Japanese"))]
        session = type("S", (), {"get": lambda *a, **k: type("R", (), {"json": lambda s: data,
                                                                     "raise_for_status": lambda s: None})()})()
        self.index = ModelIndex(tmp_path, session)
        self.installed: set[str] = set()
        self.slow = slow

    def is_installed(self, pkg):
        return pkg.from_code in self.installed

    def install(self, pkg, status=None, cancelled=None):
        if self.slow:
            for _ in range(200):
                if cancelled and cancelled():
                    raise TranslationError("offline: download cancelled")
                time.sleep(0.01)
        self.installed.add(pkg.from_code)


def _next(wiz):
    wiz.next()
    QApplication.processEvents()


def test_service_wording_recommends_offline_and_flags_paid_options():
    text = {key: (title + " " + desc).lower() for key, title, desc in SERVICES}
    assert SERVICES[0][0] == "local" and "recommended" in text["local"] and "free" in text["local"]
    for key in ("deepl", "gcloud", "libre"):
        assert "paid" in text[key], key
    assert "may not work" in text["google"] and "not recommended" in text["google"]


def test_offline_flow_downloads_selected_packs_then_finishes(qapp, tmp_path):
    store = FakeStore(tmp_path)
    wiz = SetupWizard(Settings(), lambda: store)
    wiz.show()
    _next(wiz)
    assert wiz.currentId() == PAGE_SERVICE
    assert wiz.service_page.service() == "local" and wiz.service_page.radios["local"].font().bold()
    _next(wiz)
    assert wiz.currentId() == PAGE_PACKS
    picker = wiz.packs.picker
    assert _wait_for(lambda: picker.loaded)
    assert picker.list.count() == 3 and not picker.pending_packages()  # nothing pre-ticked
    picker.set_checked({"ru", "es"})
    assert wiz.buttonText(QWizard.WizardButton.NextButton) == "Download and continue"
    _next(wiz)  # starts the download instead of moving on
    assert _wait_for(lambda: wiz.currentId() == PAGE_DONE), picker.status.text()
    assert store.installed == {"ru", "es"}
    assert "Offline on this PC" in wiz.done_page.summary.text()
    assert wiz.chosen_settings() == {"target_lang": "en", "translator": "local", "auto_start": False}
    wiz.accept()


def test_skipping_packs_is_allowed(qapp, tmp_path):
    wiz = SetupWizard(Settings(), lambda: FakeStore(tmp_path))
    wiz.show()
    _next(wiz)
    _next(wiz)
    assert _wait_for(lambda: wiz.packs.picker.loaded)
    _next(wiz)
    assert wiz.currentId() == PAGE_DONE


def test_deepl_needs_a_key_and_skips_language_packs(qapp, tmp_path):
    wiz = SetupWizard(Settings(), lambda: FakeStore(tmp_path))
    wiz.show()
    _next(wiz)
    page = wiz.service_page
    page.radios["deepl"].setChecked(True)
    QApplication.processEvents()
    assert not page.isComplete() and not page.deepl_key.isHidden() and page.gcloud_key.isHidden()
    page.deepl_key.setText("  abc:fx ")
    assert page.isComplete() and page.nextId() == PAGE_DONE
    _next(wiz)
    assert wiz.currentId() == PAGE_DONE
    wiz.done_page.auto_start.setChecked(True)
    assert wiz.chosen_settings() == {"target_lang": "en", "translator": "deepl", "auto_start": True,
                                     "deepl_key": "abc:fx"}


@pytest.mark.parametrize("url,ok", [("https://lt.example.org", True), ("http://localhost:5000", True),
                                    ("http://lt.example.org", False), ("", False)])
def test_libre_requires_https_url(qapp, tmp_path, url, ok):
    wiz = SetupWizard(Settings(libre_url=""), lambda: FakeStore(tmp_path))
    page = wiz.service_page
    page.radios["libre"].setChecked(True)
    page.libre_url.setText(url)
    assert page.isComplete() is ok


def test_cancel_during_download_stops_it_and_closes(qapp, tmp_path):
    store = FakeStore(tmp_path, slow=True)
    wiz = SetupWizard(Settings(), lambda: store)
    wiz.show()
    _next(wiz)
    _next(wiz)
    picker = wiz.packs.picker
    assert _wait_for(lambda: picker.loaded)
    picker.set_checked({"ru"})
    _next(wiz)
    assert _wait_for(lambda: picker.busy())
    assert not wiz.button(QWizard.WizardButton.BackButton).isEnabled()
    wiz.reject()
    assert wiz.isVisible()  # waits for the download to stop, without blocking
    assert _wait_for(lambda: not wiz.isVisible(), 5000)
    assert store.installed == set()


def test_app_applies_wizard_choices(qapp, tmp_path, monkeypatch):
    import numpy as np

    from chatlens.app import ChatLensApp
    from chatlens.capture import ImageBackend
    from chatlens.ui import onboarding

    def fake_exec(self):
        self.welcome.target.setCurrentIndex(self.welcome.target.findData("de"))
        self.service_page.radios["deepl"].setChecked(True)
        self.service_page.deepl_key.setText("key:fx")
        self.done_page.auto_start.setChecked(True)
        return QWizard.DialogCode.Accepted

    monkeypatch.setattr(onboarding.SetupWizard, "exec", fake_exec)
    app = ChatLensApp(Settings(), ImageBackend(np.zeros((40, 40, 3), np.uint8)), save=False,
                      ocr_factory=lambda _c: None, translator_factory=lambda: None)
    try:
        assert app.run_setup(lambda: FakeStore(tmp_path))
        s = app.settings
        assert (s.target_lang, s.translator, s.deepl_key, s.auto_start, s.onboarded) == ("de", "deepl", "key:fx",
                                                                                         True, True)
        assert app.main.service_combo.currentData() == "deepl"  # control window reflects the choice
        assert app.main.target_combo.currentData() == "de"
    finally:
        app.shutdown()


def test_skipping_setup_still_marks_onboarded(qapp, tmp_path, monkeypatch):
    import numpy as np

    from chatlens.app import ChatLensApp
    from chatlens.capture import ImageBackend
    from chatlens.ui import onboarding

    monkeypatch.setattr(onboarding.SetupWizard, "exec", lambda self: QWizard.DialogCode.Rejected)
    app = ChatLensApp(Settings(), ImageBackend(np.zeros((40, 40, 3), np.uint8)), save=False,
                      ocr_factory=lambda _c: None, translator_factory=lambda: None)
    try:
        assert not app.run_setup(lambda: FakeStore(tmp_path))
        assert app.settings.onboarded and app.settings.translator == "local"
        assert "Setup skipped" in app.main.status.currentMessage()
        assert not app.main.setup_btn.isHidden() and app.main.setup_btn.text() == "Run setup again…"
    finally:
        app.shutdown()


def test_main_window_setup_button_emits(qapp):
    from chatlens.ui.main_window import MainWindow

    w = MainWindow(Settings())
    got = []
    w.setupRequested.connect(lambda: got.append(1))
    w.setup_btn.click()
    assert got == [1]


def test_popular_button_ticks_common_gaming_languages(qapp, tmp_path):
    wiz = SetupWizard(Settings(), lambda: FakeStore(tmp_path))
    wiz.show()
    _next(wiz)
    _next(wiz)
    assert _wait_for(lambda: wiz.packs.picker.loaded)
    wiz.packs.popular_btn.click()
    assert {p.from_code for p in wiz.packs.picker.pending_packages()} == {"ru", "es"}  # ja isn't in the set
    assert "approx." in wiz.packs.picker.summary.text()
