from unittest.mock import MagicMock

import pytest
import requests

from chatlens.translate import (
    CachedTranslator,
    DeepLTranslator,
    GoogleCloudTranslator,
    GoogleFreeTranslator,
    LibreTranslator,
    Translation,
    TranslationError,
    make_translator,
    same_language,
)


def fake_response(status=200, json_data=None, text=""):
    r = MagicMock()
    r.status_code = status
    r.text = text
    r.json.return_value = json_data
    return r


def test_google_parses_segments_and_source():
    t = GoogleFreeTranslator()
    data = [[["Hello, ", "Привет, ", None, None], ["who is going to base?", "кто идёт на базу?", None]], None, "ru"]
    t.session.request = MagicMock(return_value=fake_response(json_data=data))
    out = t.translate("Привет, кто идёт на базу?", "en")
    assert out == Translation("Hello, who is going to base?", "ru")
    params = t.session.request.call_args.kwargs["params"]
    assert params["tl"] == "en" and params["sl"] == "auto"


def test_google_errors():
    t = GoogleFreeTranslator()
    t.retry_delays = ()
    t.session.request = MagicMock(return_value=fake_response(429))
    with pytest.raises(TranslationError, match="429"):
        t.translate("x", "en")
    t.session.request = MagicMock(side_effect=requests.ConnectionError("offline"))
    with pytest.raises(TranslationError, match="offline"):
        t.translate("x", "en")
    t.session.request = MagicMock(return_value=fake_response(json_data={"weird": True}))
    with pytest.raises(TranslationError, match="unexpected"):
        t.translate("x", "en")


def test_deepl_free_host_and_target_mapping():
    t = DeepLTranslator("abc:fx")
    assert "api-free" in t.url
    t.session.request = MagicMock(return_value=fake_response(
        json_data={"translations": [{"text": "Hello", "detected_source_language": "RU"}]}))
    assert t.translate("Привет", "en") == Translation("Hello", "ru")
    assert t.session.request.call_args.kwargs["json"]["target_lang"] == "EN-US"
    assert "api.deepl.com" in DeepLTranslator("paid-key").url


def test_deepl_requires_key_and_reports_auth():
    with pytest.raises(TranslationError):
        DeepLTranslator("")
    t = DeepLTranslator("k")
    t.retry_delays = ()
    t.session.request = MagicMock(return_value=fake_response(403))
    with pytest.raises(TranslationError, match="authentication"):
        t.translate("x", "en")


def test_libre():
    t = LibreTranslator("http://localhost:5000/", "key")
    assert t.url == "http://localhost:5000/translate"
    t.session.request = MagicMock(return_value=fake_response(
        json_data={"translatedText": "Hello", "detectedLanguage": {"confidence": 90, "language": "es"}}))
    assert t.translate("Hola", "zh-CN") == Translation("Hello", "es")
    body = t.session.request.call_args.kwargs["json"]
    assert body["target"] == "zh" and body["api_key"] == "key"


def test_cache_hits_once():
    inner = MagicMock()
    inner.translate.return_value = Translation("hi", "ru")
    c = CachedTranslator(inner, capacity=2)
    assert c.translate("привет", "en").text == "hi"
    c.translate("привет", "en")
    assert inner.translate.call_count == 1
    c.translate("a", "en")
    c.translate("b", "en")  # evicts "привет"
    c.translate("привет", "en")
    assert inner.translate.call_count == 4


def test_errors_are_not_cached():
    inner = MagicMock()
    inner.translate.side_effect = [TranslationError("boom"), Translation("ok", "ru")]
    c = CachedTranslator(inner)
    with pytest.raises(TranslationError):
        c.translate("x", "en")
    assert c.translate("x", "en").text == "ok"


def test_same_language_and_factory():
    assert same_language("en", "EN-US")
    assert not same_language("", "en")
    assert not same_language("ru", "en")
    assert make_translator("google").name == "google"
    assert make_translator("libre", libre_url="http://x").name == "libre"


def test_retries_rate_limit_then_succeeds():
    t = GoogleFreeTranslator()
    t.retry_delays = (0, 0)
    ok = fake_response(json_data=[[["hi", "hola", None]], None, "es"])
    t.session.request = MagicMock(side_effect=[fake_response(429), fake_response(503), ok])
    assert t.translate("hola", "en") == Translation("hi", "es")
    assert t.session.request.call_count == 3


def test_retry_gives_up():
    t = GoogleFreeTranslator()
    t.retry_delays = (0,)
    t.session.request = MagicMock(return_value=fake_response(429))
    with pytest.raises(TranslationError, match="429"):
        t.translate("hola", "en")
    assert t.session.request.call_count == 2
    assert GoogleFreeTranslator.max_parallel == 1


def test_google_cloud():
    t = GoogleCloudTranslator("KEY")
    t.session.request = MagicMock(return_value=fake_response(
        json_data={"data": {"translations": [{"translatedText": "Hello", "detectedSourceLanguage": "ko"}]}}))
    assert t.translate("안녕", "en") == Translation("Hello", "ko")
    kw = t.session.request.call_args.kwargs
    assert kw["params"] == {"key": "KEY"} and kw["json"]["target"] == "en"
    with pytest.raises(TranslationError):
        GoogleCloudTranslator("")
    assert make_translator("gcloud", gcloud_key="k").name == "gcloud"


def test_google_free_429_explains_alternatives():
    t = GoogleFreeTranslator()
    t.retry_delays = ()
    t.session.request = MagicMock(return_value=fake_response(429))
    with pytest.raises(TranslationError, match="DeepL"):
        t.translate("hola", "en")
