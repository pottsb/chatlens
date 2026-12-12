"""Offline translator: index/routing, safe install, detokenizing, translate flow (no network)."""

import io
import json
import zipfile
from unittest.mock import MagicMock

import pytest

from chatlens import local_translate as lt
from chatlens.translate import Translation, TranslationError

INDEX = [
    {"from_code": "ru", "to_code": "en", "from_name": "Russian", "to_name": "English", "package_version": "1.0",
     "links": ["https://example.invalid/ru_en-1_0.argosmodel"]},
    {"from_code": "ru", "to_code": "en", "from_name": "Russian", "to_name": "English", "package_version": "1.9",
     "links": ["https://example.invalid/ru_en-1_9.argosmodel"]},
    {"from_code": "en", "to_code": "de", "from_name": "English", "to_name": "German", "package_version": "1.0",
     "links": ["https://example.invalid/en_de.argosmodel"]},
    {"from_code": "broken"},
]


def make_index(tmp_path, data=INDEX):
    session = MagicMock()
    resp = MagicMock()
    resp.json.return_value = data
    session.get.return_value = resp
    return lt.ModelIndex(tmp_path, session), session


def test_index_picks_latest_version_and_caches(tmp_path):
    idx, session = make_index(tmp_path)
    pkgs = idx.packages()
    assert pkgs[("ru", "en")].version == "1.9"
    assert ("broken", None) not in pkgs and len(pkgs) == 2
    assert (tmp_path / "index.json").exists()
    # a new instance reads the fresh cache without the network
    idx2, session2 = make_index(tmp_path)
    idx2.packages()
    session2.get.assert_not_called()


def test_index_offline_without_cache_raises(tmp_path):
    import requests

    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("no network")
    with pytest.raises(TranslationError, match="model list"):
        lt.ModelIndex(tmp_path, session).packages()


def test_route_direct_pivot_and_missing(tmp_path):
    idx, _ = make_index(tmp_path)
    assert [p.key for p in idx.route("ru", "en")] == ["ru_en"]
    assert [p.key for p in idx.route("ru", "de")] == ["ru_en", "en_de"]
    with pytest.raises(TranslationError, match="no model"):
        idx.route("ru", "ja")


def test_argos_codes():
    assert lt.argos_code("zh-CN") == "zh"
    assert lt.argos_code("pt") == "pt"
    assert lt.argos_code("EN") == "en"


def test_detokenizers():
    assert lt.sp_detokenize(["▁We", "▁need", "▁more", "▁treatment", "."]) == "We need more treatment."
    assert lt.bpe_detokenize(["I", "ne@@", "ed", "hel@@", "p", "@-@", "now"]) == ["I", "need", "help-now"]


def _zip_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _store_serving(tmp_path, payload: bytes):
    store = lt.ModelStore(tmp_path / "models", session=MagicMock())
    resp = MagicMock()
    resp.headers = {"Content-Length": str(len(payload))}
    resp.iter_content.return_value = [payload[i:i + 1000] for i in range(0, len(payload), 1000)]
    resp.__enter__ = lambda self: self
    resp.__exit__ = lambda self, *a: False
    store.session.get.return_value = resp
    return store


PKG = lt.Package("ru", "en", "Russian", "English", "1.9", "https://example.invalid/x.argosmodel")


def test_install_unpacks_and_reports(tmp_path):
    payload = _zip_bytes({
        "translate-ru_en-1_9/model/model.bin": b"x",
        "translate-ru_en-1_9/sentencepiece.model": b"y",
        "translate-ru_en-1_9/metadata.json": json.dumps({"from_code": "ru"}),
    })
    store = _store_serving(tmp_path, payload)
    msgs = []
    path = store.install(PKG, msgs.append)
    assert store.is_installed(PKG) and (path / "model" / "model.bin").read_bytes() == b"x"
    assert any("Downloading" in m for m in msgs) and msgs[-1].startswith("Installed")
    assert not [p for p in store.root.iterdir() if p.name.startswith(".dl-")]  # temp cleaned up
    store.session.get.reset_mock()
    store.install(PKG)  # already there: no download
    store.session.get.assert_not_called()


def test_install_accepts_bpe_packages(tmp_path):
    payload = _zip_bytes({"p/model/model.bin": b"x", "p/bpe.model": b"#version: 0.2\n"})
    store = _store_serving(tmp_path, payload)
    store.install(PKG)
    assert store.is_installed(PKG)


def test_install_rejects_zip_slip(tmp_path):
    payload = _zip_bytes({"../../evil.txt": b"pwn", "p/model/model.bin": b"x", "p/sentencepiece.model": b"y"})
    store = _store_serving(tmp_path, payload)
    with pytest.raises(TranslationError, match="unsafe"):
        store.install(PKG)
    assert not (tmp_path / "evil.txt").exists()
    assert not store.is_installed(PKG)


def test_install_rejects_unknown_layout_and_bad_zip(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes({"p/readme.txt": b"hi"}))
    with pytest.raises(TranslationError, match="layout"):
        store.install(PKG)
    store = _store_serving(tmp_path / "b", b"not a zip at all")
    with pytest.raises(TranslationError, match="valid archive"):
        store.install(PKG)


def test_install_can_be_cancelled(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes({"p/model/model.bin": b"x" * 5000, "p/sentencepiece.model": b"y"}))
    with pytest.raises(TranslationError, match="cancelled"):
        store.install(PKG, cancelled=lambda: True)
    assert not store.is_installed(PKG)


class _FakeModel:
    def __init__(self, fn):
        self.fn = fn

    def translate(self, text):
        return self.fn(text)


class _FakeStore:
    def __init__(self, tmp_path):
        self.index, _ = make_index(tmp_path)
        self.loaded = []

    def model(self, pkg, status=None):
        self.loaded.append(pkg.key)
        return _FakeModel({"ru_en": lambda t: "hello all", "en_de": lambda t: "hallo alle"}[pkg.key])


class _FakeDetector:
    def __init__(self, answer):
        self.answer = answer

    def detect(self, text, target="en"):
        return self.answer


def test_local_translator_flow(tmp_path):
    store = _FakeStore(tmp_path)
    tr = lt.LocalTranslator(store)
    tr._detector = _FakeDetector("ru")
    assert tr.translate("привет всем", "en") == Translation("hello all", "ru")
    assert tr.translate("привет всем", "de") == Translation("hallo alle", "ru")  # pivot
    assert store.loaded == ["ru_en", "ru_en", "en_de"]
    tr._detector = _FakeDetector("en")
    assert tr.translate("good game", "en") == Translation("good game", "en")
    tr._detector = _FakeDetector(None)
    assert tr.translate("xqzt", "en") == Translation("xqzt", "")


MENU_WORDS = ["Applications", "Documents", "Dolphin", "Firefox Web Browser", "rotate b", "Places", "Favorites",
              "Konsole", "Power", "Discover", "Sleep", "Search", "Pictures", "System Settings", "Recently Added"]


def test_menu_and_ui_words_are_not_foreign():
    det = lt.LocalTranslator(_FakeStoreAllLangs()).detector()
    wrong = {w: det.detect(w, "en") for w in MENU_WORDS if det.detect(w, "en") not in (None, "en")}
    assert wrong == {}


def test_foreign_sentences_still_detected():
    det = lt.LocalTranslator(_FakeStoreAllLangs()).detector()
    cases = {"necesito ayuda por favor": "es", "vamos pessoal bora": "pt", "bonjour tout le monde": "fr",
             "wie geht es dir heute": "de", "alguien quiere jugar": "es", "merci beaucoup": "fr",
             "ciao a tutti": "it", "привет всем": "ru", "같이 하실래요?": "ko", "我们需要更多的治疗": "zh"}
    assert {s: det.detect(s, "en") for s in cases} == cases


def test_detection_respects_target_language():
    det = lt.LocalTranslator(_FakeStoreAllLangs()).detector()
    assert det.detect("wie geht es dir heute", "de") == "de"  # already in the target: skip
    assert det.detect("anyone want to group up for the raid tonight", "de") == "en"  # English → German
    assert det.detect("привет всем", "ru") == "ru"


class _FakeStoreAllLangs:
    def __init__(self):
        codes = ["ar", "bg", "ca", "cs", "da", "de", "el", "es", "et", "fa", "fi", "fr", "he", "hi", "hu", "id",
                 "it", "ja", "ko", "lt", "lv", "nb", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sq", "sv", "th",
                 "tl", "tr", "uk", "ur", "vi", "zh"]
        pkgs = {(c, "en"): lt.Package(c, "en", c, "English", "1", "x") for c in codes}
        self.index = type("I", (), {"packages": lambda s: pkgs})()


def test_real_language_detector():
    det = lt.LanguageDetector(["ru", "es", "pt", "tr", "zh", "ja", "ko", "de", "fr"])
    assert det.detect("necesito ayuda por favor") == "es"
    assert det.detect("yardım lazım arkadaşlar") == "tr"
    assert det.detect("привет всем") == "ru"
    assert det.detect("Ok Vlad привет") == "ru"  # judged by the non-Latin part
    assert det.detect("よろしくお願いします") == "ja"
    assert det.detect("같이 하실래요?") == "ko"
