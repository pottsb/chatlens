"""Translation services. Each returns the translated text and the detected source language."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

import requests

from chatlens import __version__

log = logging.getLogger(__name__)

TIMEOUT = 10
USER_AGENT = f"ChatLens/{__version__}"

# "https://host/path?key=secret" -> "https://host/path" in error messages; requests also
# reports bare paths ("Max retries exceeded with url: /v2?key=secret").
_URL_QUERY = re.compile(r"((?:https?://|/)[^\s'\"?#]*)\?[^\s'\")]*")

# Display name -> ISO code, offered as targets in the UI.
TARGET_LANGUAGES = {
    "English": "en",
    "Spanish": "es",
    "Portuguese": "pt",
    "French": "fr",
    "German": "de",
    "Russian": "ru",
    "Polish": "pl",
    "Turkish": "tr",
    "Chinese (Simplified)": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
}


class TranslationError(Exception):
    pass


class ModelPending(TranslationError):
    """The line needs a model that is downloading in the background; translate it again once
    `model_ready_callback` reports every key in `keys` as done."""

    def __init__(self, keys: tuple[str, ...], source_lang: str, label: str) -> None:
        super().__init__(f"Waiting for the {label} model to download")
        self.keys = keys
        self.source_lang = source_lang
        self.label = label


@dataclass(frozen=True)
class Translation:
    text: str
    source_lang: str  # ISO code as reported by the service, lower-case; "" if unknown


def same_language(a: str, b: str) -> bool:
    """'en' == 'en-US' == 'EN-GB'."""
    return a.split("-")[0].lower() == b.split("-")[0].lower() if a and b else False


class Translator:
    name = "base"
    max_parallel = 2  # concurrent requests the service tolerates
    retry_delays = (1.0, 2.5)  # backoff after HTTP 429 / 5xx

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def _secrets(self) -> list[str]:
        """Values that must never appear in error text (API keys etc.)."""
        key = getattr(self, "api_key", "")
        return [key] if isinstance(key, str) and key else []

    def _scrub(self, text: str) -> str:
        text = _URL_QUERY.sub(r"\1", text)
        for secret in self._secrets():
            text = text.replace(secret, "***")
        return text

    def translate(self, text: str, target: str) -> Translation:  # pragma: no cover - interface
        raise NotImplementedError

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        """HTTP request with a short backoff on rate limiting or server errors."""
        attempt = 0
        while True:
            try:
                resp = self.session.request(method, url, timeout=TIMEOUT, **kwargs)
            except requests.RequestException as exc:
                raise TranslationError(self._scrub(f"{self.name}: {exc}")) from None
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if not retryable or attempt >= len(self.retry_delays):
                return resp
            time.sleep(self.retry_delays[attempt])
            attempt += 1

    def _check(self, resp: requests.Response) -> None:
        if resp.status_code == 429:
            raise TranslationError(f"{self.name}: rate limited (HTTP 429)")
        if resp.status_code in (401, 403):
            raise TranslationError(f"{self.name}: authentication failed (HTTP {resp.status_code}); check the API key")
        if resp.status_code >= 400:
            raise TranslationError(self._scrub(f"{self.name}: HTTP {resp.status_code}: {resp.text[:200]}"))


class GoogleFreeTranslator(Translator):
    """The keyless endpoint used by Google's web widgets. Fine for chat volumes."""

    name = "google"
    max_parallel = 1  # the keyless endpoint answers 429 to parallel bursts
    URL = "https://translate.googleapis.com/translate_a/single"

    def translate(self, text: str, target: str) -> Translation:
        resp = self._send("GET", self.URL, params={"client": "gtx", "sl": "auto", "tl": target, "dt": "t", "q": text})
        if resp.status_code == 429:
            raise TranslationError(
                "google (free): refused with HTTP 429. Google throttles or blocks this unofficial endpoint for "
                "some networks/clients; switch Service to DeepL, Google Cloud or LibreTranslate."
            )
        self._check(resp)
        try:
            data = resp.json()
            if not isinstance(data, list) or not data:
                raise TypeError("not a list")
            parts = data[0] or []
            out = "".join(p[0] for p in parts if p and isinstance(p[0], str))
            src = data[2] if len(data) > 2 and isinstance(data[2], str) else ""
        except (ValueError, IndexError, TypeError) as exc:
            raise TranslationError(f"google: unexpected response: {exc}") from exc
        return Translation(out.strip(), src.lower())


class GoogleCloudTranslator(Translator):
    """Official Cloud Translation API (v2, API key)."""

    name = "gcloud"
    max_parallel = 4
    URL = "https://translation.googleapis.com/language/translate/v2"

    def __init__(self, api_key: str) -> None:
        super().__init__()
        if not api_key:
            raise TranslationError("google cloud: no API key set")
        self.api_key = api_key

    def translate(self, text: str, target: str) -> Translation:
        # Key in a header, not the query string, so it can't end up in exception text / logs.
        resp = self._send("POST", self.URL, headers={"X-Goog-Api-Key": self.api_key},
                          json={"q": text, "target": target, "format": "text"})
        self._check(resp)
        try:
            tr = resp.json()["data"]["translations"][0]
            return Translation(tr["translatedText"].strip(), tr.get("detectedSourceLanguage", "").lower())
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise TranslationError(f"google cloud: unexpected response: {exc}") from exc


class DeepLTranslator(Translator):
    name = "deepl"
    max_parallel = 4

    def __init__(self, api_key: str) -> None:
        super().__init__()
        if not api_key:
            raise TranslationError("deepl: no API key set")
        self.api_key = api_key
        host = "api-free.deepl.com" if api_key.endswith(":fx") else "api.deepl.com"
        self.url = f"https://{host}/v2/translate"

    @staticmethod
    def _target(code: str) -> str:
        code = code.upper()
        return {"EN": "EN-US", "PT": "PT-BR", "ZH-CN": "ZH-HANS", "ZH": "ZH-HANS"}.get(code, code)

    def translate(self, text: str, target: str) -> Translation:
        resp = self._send(
            "POST",
            self.url,
            headers={"Authorization": f"DeepL-Auth-Key {self.api_key}"},
            json={"text": [text], "target_lang": self._target(target)},
        )
        self._check(resp)
        try:
            tr = resp.json()["translations"][0]
            return Translation(tr["text"].strip(), tr.get("detected_source_language", "").lower())
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise TranslationError(f"deepl: unexpected response: {exc}") from exc


class LibreTranslator(Translator):
    name = "libre"

    def __init__(self, url: str, api_key: str = "") -> None:
        super().__init__()
        if not url:
            raise TranslationError("libre: no server URL set")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise TranslationError(f"libre: invalid server URL {url!r}")
        if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise TranslationError("libre: the server URL must use https:// (plain http:// is only allowed for "
                                   "localhost) so your API key and chat aren't sent unencrypted")
        self.url = url.rstrip("/") + "/translate"
        self.api_key = api_key

    def translate(self, text: str, target: str) -> Translation:
        body = {"q": text, "source": "auto", "target": target.split("-")[0].lower(), "format": "text"}
        if self.api_key:
            body["api_key"] = self.api_key
        resp = self._send("POST", self.url, json=body)
        self._check(resp)
        try:
            data = resp.json()
            detected = data.get("detectedLanguage") or {}
            src = detected.get("language", "") if isinstance(detected, dict) else ""
            return Translation(data["translatedText"].strip(), src.lower())
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise TranslationError(f"libre: unexpected response: {exc}") from exc


class CachedTranslator:
    """LRU cache in front of a translator; thread-safe."""

    def __init__(self, inner: Translator, capacity: int = 2000) -> None:
        self.inner = inner
        self.capacity = capacity
        self._cache: OrderedDict[tuple[str, str], Translation] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def max_parallel(self) -> int:
        return getattr(self.inner, "max_parallel", 1)

    def set_status_callback(self, fn) -> None:
        """Let translators that download things (offline models) report progress."""
        if hasattr(self.inner, "status_callback"):
            self.inner.status_callback = fn

    def set_cancel_event(self, event: threading.Event) -> None:
        """Let translators with long-running work (model downloads) notice a cancel request."""
        if hasattr(self.inner, "cancel_event"):
            self.inner.cancel_event = event

    def set_model_ready_callback(self, fn) -> None:
        """Let translators that fetch models in the background say when one is ready."""
        if hasattr(self.inner, "model_ready_callback"):
            self.inner.model_ready_callback = fn

    def translate(self, text: str, target: str) -> Translation:
        key = (text, target)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        result = self.inner.translate(text, target)
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        return result


def make_translator(kind: str, deepl_key: str = "", libre_url: str = "", libre_key: str = "",
                    gcloud_key: str = "") -> CachedTranslator:
    if kind == "local":
        from chatlens.local_translate import LocalTranslator

        inner: Translator = LocalTranslator()
    elif kind == "deepl":
        inner = DeepLTranslator(deepl_key)
    elif kind == "gcloud":
        inner = GoogleCloudTranslator(gcloud_key)
    elif kind == "libre":
        inner = LibreTranslator(libre_url, libre_key)
    else:
        inner = GoogleFreeTranslator()
    return CachedTranslator(inner)


LANGUAGE_NAMES = {
    "ar": "Arabic", "az": "Azerbaijani", "bg": "Bulgarian", "bn": "Bengali", "ca": "Catalan", "cs": "Czech",
    "da": "Danish", "de": "German", "el": "Greek", "en": "English", "eo": "Esperanto", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fr": "French", "ga": "Irish",
    "gl": "Galician", "he": "Hebrew", "iw": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "ky": "Kyrgyz", "lt": "Lithuanian", "lv": "Latvian",
    "ms": "Malay", "nb": "Norwegian", "no": "Norwegian", "nl": "Dutch", "pb": "Portuguese", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian", "sq": "Albanian",
    "sr": "Serbian", "sv": "Swedish", "sw": "Swahili", "th": "Thai", "tl": "Tagalog", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese", "zt": "Chinese",
}


def language_name(code: Optional[str]) -> str:
    """'ru' -> 'Russian', 'zh-CN' -> 'Chinese'; unknown codes are shown as-is."""
    if not code:
        return ""
    base = code.split("-")[0].lower()
    return LANGUAGE_NAMES.get(base, code)
