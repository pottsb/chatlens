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
    resp.url, resp.history = lt.INDEX_URL, []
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


def _store_serving(tmp_path, payload: bytes, url="https://example.invalid/x.argosmodel", history=()):
    store = lt.ModelStore(tmp_path / "models", session=MagicMock())
    resp = MagicMock()
    resp.url, resp.history = url, list(history)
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

    def model(self, pkg, status=None, cancelled=None):
        self.loaded.append(pkg.key)
        self.cancelled = cancelled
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


# --- index hardening -------------------------------------------------------------------------

def _entry(f, t, url="https://example.invalid/m.argosmodel"):
    return {"from_code": f, "to_code": t, "package_version": "1", "links": [url]}


def test_index_drops_unsafe_codes_and_urls(tmp_path):
    data = [_entry("ru", "en"), _entry("../..", "en"), _entry("en", "/etc"), _entry("en", "..\\x"),
            _entry("EN", "de"), _entry("en", "fr", "http://example.invalid/m"), _entry(["x"], "en"),
            _entry("zt", "en")]
    idx, _ = make_index(tmp_path, data)
    assert set(idx.packages()) == {("ru", "en"), ("zt", "en")}


def test_install_refuses_dest_outside_root(tmp_path):
    store = _store_serving(tmp_path, b"")
    for code in ("../..", str(tmp_path / "abs")):
        evil = lt.Package(code, "x", "a", "b", "1", "https://example.invalid/x")
        with pytest.raises(TranslationError, match="outside"):
            store.install(evil)
    store.session.get.assert_not_called()


def test_corrupt_index_cache_is_replaced(tmp_path):
    (tmp_path / "index.json").write_text('[{"from_code": "ru", "to', encoding="utf-8")  # truncated, fresh
    idx, session = make_index(tmp_path)
    assert ("ru", "en") in idx.packages()
    session.get.assert_called_once()
    assert json.loads((tmp_path / "index.json").read_text(encoding="utf-8")) == INDEX
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_corrupt_index_cache_offline_raises_translation_error(tmp_path):
    import requests

    (tmp_path / "index.json").write_text("{not json", encoding="utf-8")
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("no network")
    with pytest.raises(TranslationError, match="corrupt"):
        lt.ModelIndex(tmp_path, session).packages()
    assert not (tmp_path / "index.json").exists()


def test_index_write_failure_keeps_old_cache(tmp_path, monkeypatch):
    idx, _ = make_index(tmp_path)
    idx.packages()
    good = (tmp_path / "index.json").read_text(encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(lt.os, "replace", boom)
    with pytest.raises(OSError):
        idx._fetch(tmp_path / "index.json")
    assert (tmp_path / "index.json").read_text(encoding="utf-8") == good
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


# --- download limits ---------------------------------------------------------------------------

GOOD_ZIP = {"p/model/model.bin": b"x", "p/sentencepiece.model": b"y"}


def test_download_rejects_http_and_redirect_to_http(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes(GOOD_ZIP))
    with pytest.raises(TranslationError, match="non-https"):
        store.install(lt.Package("ru", "en", "R", "E", "1", "http://example.invalid/x"))
    store.session.get.assert_not_called()
    hop = MagicMock(url="http://mirror.invalid/x")
    store = _store_serving(tmp_path / "b", _zip_bytes(GOOD_ZIP), url="https://cdn.invalid/x", history=[hop])
    with pytest.raises(TranslationError, match="non-https"):
        store.install(PKG)
    store = _store_serving(tmp_path / "c", _zip_bytes(GOOD_ZIP), url="http://cdn.invalid/x")
    with pytest.raises(TranslationError, match="non-https"):
        store.install(PKG)
    assert not store.is_installed(PKG)


def test_download_uses_short_timeouts(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes(GOOD_ZIP))
    store.install(PKG)
    assert store.session.get.call_args.kwargs["timeout"] == (10, 30)


def test_download_size_cap(tmp_path, monkeypatch):
    payload = _zip_bytes({"p/model/model.bin": b"x" * 5000, "p/sentencepiece.model": b"y"})
    monkeypatch.setattr(lt, "MAX_DOWNLOAD_BYTES", 2000)
    store = _store_serving(tmp_path, payload)  # Content-Length too big
    with pytest.raises(TranslationError, match="larger"):
        store.install(PKG)
    store = _store_serving(tmp_path / "b", payload)
    store.session.get.return_value.headers = {}  # no Content-Length: counted while streaming
    with pytest.raises(TranslationError, match="larger"):
        store.install(PKG)
    assert not store.is_installed(PKG)


def test_archive_unpacked_size_and_member_caps(tmp_path, monkeypatch):
    payload = _zip_bytes({"p/model/model.bin": b"\0" * 10000, "p/sentencepiece.model": b"y"})
    monkeypatch.setattr(lt, "MAX_UNPACKED_BYTES", 5000)
    with pytest.raises(TranslationError, match="unpacks"):
        _store_serving(tmp_path, payload).install(PKG)
    monkeypatch.setattr(lt, "MAX_UNPACKED_BYTES", 10 ** 9)
    monkeypatch.setattr(lt, "MAX_ARCHIVE_MEMBERS", 1)
    with pytest.raises(TranslationError, match="files"):
        _store_serving(tmp_path / "b", payload).install(PKG)


# --- loaded-model LRU, backoff, cancellation ---------------------------------------------------

class _CountingModel:
    instances = []

    def __init__(self, path, from_code, to_code, threads):
        self.key = f"{from_code}_{to_code}"
        self.unloaded = False
        _CountingModel.instances.append(self)

    def unload(self):
        self.unloaded = True


def _installed_store(tmp_path, monkeypatch, pkgs):
    monkeypatch.setattr(lt, "_Model", _CountingModel)
    _CountingModel.instances = []
    store = lt.ModelStore(tmp_path, session=MagicMock())
    for p in pkgs:
        d = store.installed_path(p)
        (d / "model").mkdir(parents=True)
        (d / "model" / "model.bin").write_bytes(b"x")
        (d / "sentencepiece.model").write_bytes(b"y")
    return store


def test_loaded_models_are_lru_capped(tmp_path, monkeypatch):
    pkgs = [lt.Package(c, "en", c, "English", "1", "https://example.invalid/x") for c in ("ru", "de", "fr")]
    store = _installed_store(tmp_path, monkeypatch, pkgs)
    store.max_loaded = 2
    ru, de, fr = pkgs
    m_ru = store.model(ru)
    store.model(de)
    assert store.model(ru) is m_ru  # hit: ru becomes most recent
    m_fr = store.model(fr)  # evicts de
    assert list(store._loaded) == ["ru_en", "fr_en"]
    assert [m.key for m in _CountingModel.instances if m.unloaded] == ["de_en"]
    assert store.model(fr) is m_fr
    store.model(de)  # reloaded, evicts ru
    assert len(_CountingModel.instances) == 4 and list(store._loaded) == ["fr_en", "de_en"]
    assert lt.ModelStore(tmp_path / "x", session=MagicMock()).max_loaded == lt.MAX_LOADED_MODELS


def test_real_model_unload_skips_busy_model():
    m = lt._Model.__new__(lt._Model)
    import threading

    m.lock, m.unloaded, m.translator = threading.Lock(), False, MagicMock()
    m.lock.acquire()
    m.unload()  # busy: left alone, refcount frees it later
    m.translator.unload_model.assert_not_called()
    m.lock.release()
    m.unload()
    m.translator.unload_model.assert_called_once()
    assert m.unloaded


def test_failed_download_backs_off(tmp_path, monkeypatch):
    import requests

    clock = [1000.0]
    monkeypatch.setattr(lt.time, "monotonic", lambda: clock[0])
    store = lt.ModelStore(tmp_path, session=MagicMock())
    store.session.get.side_effect = requests.ConnectionError("down")
    with pytest.raises(TranslationError, match="failed: down"):
        store.model(PKG)
    assert store.session.get.call_count == 1
    with pytest.raises(TranslationError, match="recently"):
        store.model(PKG)
    assert store.session.get.call_count == 1  # no new download attempt
    clock[0] += lt.FAIL_BACKOFF_START + 1
    with pytest.raises(TranslationError, match="failed: down"):
        store.model(PKG)
    assert store.session.get.call_count == 2
    assert store._failures[PKG.key][1] == lt.FAIL_BACKOFF_START * 2  # doubled
    clock[0] += lt.FAIL_BACKOFF_START + 1  # not long enough now
    with pytest.raises(TranslationError, match="recently"):
        store.model(PKG)
    for _ in range(10):
        clock[0] += lt.FAIL_BACKOFF_MAX + 1
        with pytest.raises(TranslationError):
            store.model(PKG)
    assert store._failures[PKG.key][1] == lt.FAIL_BACKOFF_MAX
    # a manual install (models dialog) isn't blocked by the backoff
    with pytest.raises(TranslationError, match="failed: down"):
        store.install(PKG)


def test_cancelled_download_does_not_back_off(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes(GOOD_ZIP))
    with pytest.raises(TranslationError, match="^offline: download cancelled$"):
        store.model(PKG, cancelled=lambda: True)
    assert PKG.key not in store._failures
    store.install(PKG)  # works right away
    assert store.is_installed(PKG)


def test_local_translator_passes_cancel_event(tmp_path):
    import threading

    from chatlens.translate import CachedTranslator

    store = _FakeStore(tmp_path)
    tr = lt.LocalTranslator(store)
    tr._detector = _FakeDetector("ru")
    ev = threading.Event()
    CachedTranslator(tr).set_cancel_event(ev)
    assert tr.cancel_event is ev
    tr.translate("привет", "en")
    assert store.cancelled() is False
    ev.set()
    assert store.cancelled() is True
    tr.cancel_event = None
    tr.translate("привет всем", "en")
    assert store.cancelled() is False


def test_cancel_event_stops_real_download(tmp_path):
    store = _store_serving(tmp_path, _zip_bytes(GOOD_ZIP))
    store.index, _ = make_index(tmp_path / "idx")
    tr = lt.LocalTranslator(store)
    tr._detector = _FakeDetector("ru")
    tr.cancel_event = __import__("threading").Event()
    tr.cancel_event.set()
    with pytest.raises(TranslationError, match="download cancelled"):
        tr.translate("привет", "en")
    assert not store.is_installed(store.index.route("ru", "en")[0])


def test_missing_model_downloads_in_background_when_callback_set(tmp_path):
    import threading

    from chatlens.translate import ModelPending

    store = _store_serving(tmp_path, _zip_bytes(GOOD_ZIP))
    store.index, _ = make_index(tmp_path / "idx")
    pkg = store.index.route("ru", "en")[0]
    tr = lt.LocalTranslator(store)
    tr._detector = _FakeDetector("ru")
    done = threading.Event()
    calls = []
    tr.model_ready_callback = lambda key, err: (calls.append((key, err)), done.set())
    loaded = []
    store.model = lambda p, status=None, cancelled=None: (loaded.append(p.key), _FakeModel(lambda t: "hi"))[1]
    with pytest.raises(ModelPending) as info:
        tr.translate("привет", "en")
    assert info.value.keys == (pkg.key,) and info.value.source_lang == "ru"
    assert "Russian" in str(info.value)
    assert done.wait(5)
    assert calls == [(pkg.key, "")] and store.is_installed(pkg)
    assert tr.translate("привет", "en") == Translation("hi", "ru")
    assert loaded == [pkg.key]  # no model was loaded while it was pending


def test_background_download_failure_is_reported_then_backs_off(tmp_path):
    import threading

    import requests

    from chatlens.translate import ModelPending

    store = lt.ModelStore(tmp_path, session=MagicMock())
    store.index, _ = make_index(tmp_path / "idx")
    store.session.get.side_effect = requests.ConnectionError("down")
    tr = lt.LocalTranslator(store)
    tr._detector = _FakeDetector("ru")
    done = threading.Event()
    calls = []
    tr.model_ready_callback = lambda key, err: (calls.append((key, err)), done.set())
    with pytest.raises(ModelPending):
        tr.translate("привет", "en")
    assert done.wait(5)
    assert calls[0][0] == "ru_en" and "down" in calls[0][1]
    with pytest.raises(TranslationError, match="recently") as info:  # not pending again during the backoff
        tr.translate("привет", "en")
    assert not isinstance(info.value, ModelPending)
