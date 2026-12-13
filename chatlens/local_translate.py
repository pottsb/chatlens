"""Free, offline translation on this PC.

Uses the open Argos Translate models (OpenNMT, run with CTranslate2 + SentencePiece) and
Lingua for language identification. Models are downloaded once per language pair from the
Argos package index and cached in the user data folder; after that nothing leaves the machine.
Pairs without a direct model are pivoted through English.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

from chatlens import __version__
from chatlens.slang import common_word_language, restore_accents, tied_languages
from chatlens.textutil import Script, char_script
from chatlens.translate import ModelPending, Translation, TranslationError, Translator, same_language

log = logging.getLogger(__name__)

INDEX_URL = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
INDEX_MAX_AGE = 7 * 24 * 3600

# Model downloads: (connect, read) timeout kept short so a cancel request is noticed promptly.
DOWNLOAD_TIMEOUT = (10, 30)
# Sanity limits for what the index may make us download and unpack. Note: packages are not
# integrity-pinned (no hash check) yet; we rely on https and these limits.
MAX_DOWNLOAD_BYTES = 600 * 1024 * 1024
MAX_UNPACKED_BYTES = 1536 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 2000
# Models kept in memory at once (each is ~100-300 MB of RAM); least recently used are dropped.
MAX_LOADED_MODELS = 4
# After a failed download, don't retry that package for a while (doubling up to the max).
FAIL_BACKOFF_START = 60.0
FAIL_BACKOFF_MAX = 600.0

# Language codes from the index become directory names, so only plain codes are accepted.
_CODE_RE = re.compile(r"[a-z]{2,3}")

# Source languages Lingua confuses with bigger neighbours on short chat lines
# (e.g. Turkish → Azerbaijani, Indonesian ↔ Malay). Leaving them out of detection
# makes the common case right; their models still work as targets.
_DETECT_EXCLUDE = {"az", "ky", "eo", "eu", "gl", "ga", "ms", "sw"}

# Argos uses a few non-ISO codes.
_TO_ARGOS = {"zh-cn": "zh", "zh": "zh", "zh-tw": "zt", "pt-br": "pb"}

StatusFn = Callable[[str], None]
CancelFn = Callable[[], bool]


class DownloadCancelled(TranslationError):
    """The user asked to stop a model download."""

    def __init__(self) -> None:
        super().__init__("offline: download cancelled")


def _require_https(resp: requests.Response, url: str) -> None:
    """Refuse a response that was (or was redirected through) anything but https."""
    for hop in [*(getattr(resp, "history", None) or []), resp]:
        hop_url = getattr(hop, "url", url)
        if not isinstance(hop_url, str) or not hop_url.lower().startswith("https://"):
            raise TranslationError(f"offline: refusing a non-https download ({url} → {hop_url})")


def models_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "ChatLens"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "chatlens"
    return base / "models"


def argos_code(code: str) -> str:
    code = code.lower()
    return _TO_ARGOS.get(code, code.split("-")[0])


@dataclass(frozen=True)
class Package:
    from_code: str
    to_code: str
    from_name: str
    to_name: str
    version: str
    url: str

    @property
    def key(self) -> str:
        return f"{self.from_code}_{self.to_code}"


class ModelIndex:
    """The Argos package list, cached on disk so the app works offline after first use."""

    def __init__(self, root: Path, session: Optional[requests.Session] = None) -> None:
        self.root = root
        self.session = session or requests.Session()
        self._packages: Optional[dict[tuple[str, str], Package]] = None
        self._lock = threading.Lock()

    _FETCH_ERRORS = (requests.RequestException, ValueError, OSError, TranslationError)

    def _fetch(self, cache: Path) -> list:
        resp = self.session.get(INDEX_URL, timeout=15)
        resp.raise_for_status()
        _require_https(resp, INDEX_URL)
        data = resp.json()
        if not isinstance(data, list):
            raise ValueError("the model list is not a JSON list")
        self.root.mkdir(parents=True, exist_ok=True)
        # Atomic: a crash mid-write must not leave a truncated cache behind.
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".index-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, cache)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return data

    def _load_raw(self) -> list:
        cache = self.root / "index.json"
        fresh = cache.exists() and time.time() - cache.stat().st_mtime < INDEX_MAX_AGE
        fetch_failed = False
        if not fresh:
            try:
                return self._fetch(cache)
            except self._FETCH_ERRORS as exc:
                if not cache.exists():
                    raise TranslationError(f"offline: can't download the model list ({exc})") from exc
                log.warning("Using cached model list; refresh failed: %s", exc)
                fetch_failed = True
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("not a JSON list")
            return data
        except (ValueError, OSError) as exc:
            log.warning("Cached model list is unreadable (%s); discarding it", exc)
            try:
                cache.unlink()
            except OSError:
                pass
            if fetch_failed:
                raise TranslationError(f"offline: the cached model list is corrupt and can't be re-downloaded "
                                       f"({exc})") from None
            try:
                return self._fetch(cache)
            except self._FETCH_ERRORS as exc2:
                raise TranslationError(f"offline: the cached model list is corrupt and can't be re-downloaded "
                                       f"({exc2})") from exc2

    def packages(self) -> dict[tuple[str, str], Package]:
        with self._lock:
            if self._packages is None:
                pkgs: dict[tuple[str, str], Package] = {}
                for p in self._load_raw():
                    try:
                        pkg = Package(p["from_code"], p["to_code"], p.get("from_name", p["from_code"]),
                                      p.get("to_name", p["to_code"]), str(p.get("package_version", "")), p["links"][0])
                    except (KeyError, IndexError, TypeError, AttributeError):
                        continue
                    if not _valid_package(pkg):
                        log.warning("Ignoring model index entry with unsafe code or URL: %r", p)
                        continue
                    old = pkgs.get((pkg.from_code, pkg.to_code))
                    if old is None or _version_tuple(pkg.version) > _version_tuple(old.version):
                        pkgs[(pkg.from_code, pkg.to_code)] = pkg
                self._packages = pkgs
            return self._packages

    def route(self, src: str, tgt: str) -> list[Package]:
        pkgs = self.packages()
        if (src, tgt) in pkgs:
            return [pkgs[(src, tgt)]]
        if src != "en" and tgt != "en" and (src, "en") in pkgs and ("en", tgt) in pkgs:
            return [pkgs[(src, "en")], pkgs[("en", tgt)]]
        raise TranslationError(f"offline: no model for {src} → {tgt}")


def _valid_package(pkg: Package) -> bool:
    codes_ok = all(isinstance(c, str) and _CODE_RE.fullmatch(c) for c in (pkg.from_code, pkg.to_code))
    return bool(codes_ok and isinstance(pkg.url, str) and pkg.url.lower().startswith("https://"))


def _version_tuple(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))


def _has_model(p: Path) -> bool:
    """Argos packages ship either a SentencePiece model or (OPUS-MT derived) Moses + BPE codes."""
    return (p / "model" / "model.bin").exists() and (
        (p / "sentencepiece.model").exists() or (p / "bpe.model").exists())


def sp_detokenize(tokens: list[str]) -> str:
    # Join pieces ourselves: some packages' target pieces aren't in the source SentencePiece
    # model, and sp.decode would then leave the "▁" word markers in the text.
    return "".join(tokens).replace("\u2581", " ").strip()


def bpe_detokenize(tokens: list[str]) -> list[str]:
    return " ".join(tokens).replace("@@ ", "").removesuffix("@@").replace(" @-@ ", "-").split()


class _Model:
    def __init__(self, path: Path, from_code: str, to_code: str, threads: int) -> None:
        import ctranslate2

        self.translator = ctranslate2.Translator(str(path / "model"), device="cpu", compute_type="int8",
                                                 inter_threads=1, intra_threads=threads)
        self.lock = threading.Lock()
        self.unloaded = False
        if (path / "sentencepiece.model").exists():
            import sentencepiece

            self.sp = sentencepiece.SentencePieceProcessor(model_file=str(path / "sentencepiece.model"))
            self.bpe = None
        else:
            import codecs

            from sacremoses import MosesDetokenizer, MosesTokenizer
            from subword_nmt.apply_bpe import BPE

            self.sp = None
            with codecs.open(str(path / "bpe.model"), encoding="utf-8") as fh:
                self.bpe = BPE(fh)
            self.moses_tok = MosesTokenizer(from_code)
            self.moses_detok = MosesDetokenizer(to_code)

    def translate(self, text: str) -> str:
        if self.sp is not None:
            tokens = self.sp.encode(text, out_type=str)
        else:
            tokens = self.bpe.segment_tokens(self.moses_tok.tokenize(text, escape=False))
        with self.lock:
            if self.unloaded:  # evicted from the store while this call was on its way: bring it back
                self.translator.load_model()
                self.unloaded = False
            result = self.translator.translate_batch([tokens], beam_size=2, max_decoding_length=256)
        hyp = result[0].hypotheses[0]
        if self.sp is not None:
            return sp_detokenize(hyp)
        return self.moses_detok.detokenize(bpe_detokenize(hyp)).strip()

    def unload(self) -> None:
        """Free the weights now if nobody is translating; otherwise refcounting frees them later."""
        if not self.lock.acquire(blocking=False):
            return
        try:
            unload = getattr(self.translator, "unload_model", None)
            if unload is not None:
                unload()
                self.unloaded = True
        except Exception as exc:  # best effort
            log.debug("unload_model failed: %s", exc)
        finally:
            self.lock.release()


class ModelStore:
    """Downloads, unpacks and loads Argos models."""

    def __init__(self, root: Optional[Path] = None, session: Optional[requests.Session] = None) -> None:
        self.root = root or models_dir()
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", f"ChatLens/{__version__}")
        self.index = ModelIndex(self.root, self.session)
        self.max_loaded = MAX_LOADED_MODELS
        self._loaded: OrderedDict[str, _Model] = OrderedDict()  # LRU order, most recent last
        self._lock = threading.Lock()
        self._pkg_locks: dict[str, threading.Lock] = {}
        self._failures: dict[str, tuple[float, float]] = {}  # key -> (retry not before, current delay)
        self.threads = max(1, min(4, (os.cpu_count() or 2) // 2))

    def installed_path(self, pkg: Package) -> Path:
        return self.root / pkg.key

    def is_installed(self, pkg: Package) -> bool:
        return _has_model(self.installed_path(pkg))

    def _pkg_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._pkg_locks.setdefault(key, threading.Lock())

    def install(self, pkg: Package, status: Optional[StatusFn] = None,
                cancelled: Optional[Callable[[], bool]] = None) -> Path:
        """Download and unpack a package (no-op if already installed)."""
        with self._pkg_lock(pkg.key):
            dest = self.installed_path(pkg)
            if self.is_installed(pkg):
                return dest
            if dest.resolve().parent != self.root.resolve():
                raise TranslationError(f"offline: refusing to install {pkg.key!r} outside the models folder")
            self.root.mkdir(parents=True, exist_ok=True)
            label = f"{pkg.from_name} → {pkg.to_name}"
            with tempfile.TemporaryDirectory(dir=self.root, prefix=".dl-") as tmp:
                archive = Path(tmp) / "pkg.zip"
                self._download(pkg.url, archive, label, status, cancelled)
                unpacked = Path(tmp) / "unpacked"
                _safe_extract(archive, unpacked)
                src = _find_model_dir(unpacked)
                if src is None:
                    raise TranslationError(f"offline: the {label} package has an unexpected layout")
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(src), str(dest))
            if status:
                status(f"Installed offline model {label}")
            return dest

    def _download(self, url: str, out: Path, label: str, status: Optional[StatusFn],
                  cancelled: Optional[Callable[[], bool]]) -> None:
        if not url.lower().startswith("https://"):
            raise TranslationError(f"offline: refusing a non-https download ({url})")
        if cancelled and cancelled():
            raise DownloadCancelled()
        too_big = TranslationError(f"offline: the {label} model is larger than "
                                   f"{MAX_DOWNLOAD_BYTES // (1 << 20)} MB; refusing it")
        try:
            with self.session.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as resp:
                resp.raise_for_status()
                _require_https(resp, url)
                try:
                    total = int(resp.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    total = 0
                if total > MAX_DOWNLOAD_BYTES:
                    raise too_big
                done, last_pct = 0, -10
                with open(out, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if cancelled and cancelled():
                            raise DownloadCancelled()
                        done += len(chunk)
                        if done > MAX_DOWNLOAD_BYTES:
                            raise too_big
                        fh.write(chunk)
                        pct = int(done * 100 / total) if total else -1
                        if status and (pct >= last_pct + 10 or pct == -1 and done % (8 << 20) < len(chunk)):
                            last_pct = pct
                            size = f"{done / 1e6:.0f}/{total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
                            status(f"Downloading offline model {label}: {size}")
        except requests.RequestException as exc:
            raise TranslationError(f"offline: downloading the {label} model failed: {exc}") from exc

    def backoff_remaining(self, pkg: Package) -> float:
        """Seconds until a failed download of `pkg` may be retried (0 when it may now)."""
        with self._lock:
            until, _delay = self._failures.get(pkg.key, (0.0, 0.0))
        return max(0.0, until - time.monotonic())

    def _install_with_backoff(self, pkg: Package, status: Optional[StatusFn],
                              cancelled: Optional[CancelFn]) -> Path:
        """install(), but after a failed download refuse to retry that package for a while,
        so every chat line in that language doesn't restart a 100+ MB download."""
        if self.is_installed(pkg):
            return self.installed_path(pkg)
        now = time.monotonic()
        with self._lock:
            until, _delay = self._failures.get(pkg.key, (0.0, 0.0))
        if now < until:
            raise TranslationError(f"offline: downloading the {pkg.from_name} → {pkg.to_name} model failed "
                                   f"recently; retrying in {int(until - now) + 1} s")
        try:
            path = self.install(pkg, status, cancelled)
        except DownloadCancelled:
            raise
        except TranslationError:
            with self._lock:
                _until, prev = self._failures.get(pkg.key, (0.0, 0.0))
                delay = min(prev * 2, FAIL_BACKOFF_MAX) if prev else FAIL_BACKOFF_START
                self._failures[pkg.key] = (time.monotonic() + delay, delay)
            raise
        with self._lock:
            self._failures.pop(pkg.key, None)
        return path

    def model(self, pkg: Package, status: Optional[StatusFn] = None,
              cancelled: Optional[CancelFn] = None) -> _Model:
        with self._lock:
            m = self._loaded.get(pkg.key)
            if m is not None:
                self._loaded.move_to_end(pkg.key)
                return m
        path = self._install_with_backoff(pkg, status, cancelled)
        evicted: list[_Model] = []
        with self._pkg_lock(pkg.key):
            with self._lock:
                m = self._loaded.get(pkg.key)
            if m is None:
                try:
                    m = _Model(path, pkg.from_code, pkg.to_code, self.threads)
                except Exception as exc:  # corrupt files etc.
                    raise TranslationError(f"offline: could not load the {pkg.key} model: {exc}") from exc
                with self._lock:
                    self._loaded[pkg.key] = m
                    while len(self._loaded) > max(1, self.max_loaded):
                        _key, old = self._loaded.popitem(last=False)
                        evicted.append(old)
        # Dropping the dict reference is enough: a caller still translating with an evicted
        # model holds its own reference, and the model frees its weights when that call ends.
        for old in evicted:
            unload = getattr(old, "unload", None)
            if unload is not None:
                try:
                    unload()
                except Exception as exc:  # pragma: no cover - best effort
                    log.debug("Unloading a model failed: %s", exc)
        return m


_shared_store: Optional[ModelStore] = None
_shared_lock = threading.Lock()


def shared_store() -> ModelStore:
    """One store per process so the translator and the download dialog share locks and loaded models."""
    global _shared_store
    with _shared_lock:
        if _shared_store is None:
            _shared_store = ModelStore()
        return _shared_store


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    try:
        with zipfile.ZipFile(archive) as zf:
            members = zf.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise TranslationError(f"offline: refusing a model archive with {len(members)} files")
            if sum(m.file_size for m in members) > MAX_UNPACKED_BYTES:
                raise TranslationError("offline: refusing a model archive that unpacks to more than "
                                       f"{MAX_UNPACKED_BYTES // (1 << 20)} MB")
            for member in members:
                target = (dest / member.filename).resolve()
                if target != dest and dest not in target.parents:
                    raise TranslationError("offline: refusing a model archive with unsafe paths")
            zf.extractall(dest)
    except zipfile.BadZipFile as exc:
        raise TranslationError(f"offline: the downloaded model is not a valid archive: {exc}") from exc


def _find_model_dir(root: Path) -> Optional[Path]:
    for cand in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        if _has_model(cand):
            return cand
    return None


class LanguageDetector:
    """Lingua restricted to languages we can translate, with script-aware preprocessing.

    Latin-script text is the hard case: short English UI words ("Applications", "Documents",
    "Dolphin") look like French, Catalan or Tagalog to any detector. So for Latin script we only
    call a line foreign when the detector is clearly confident *and* the target language is
    clearly ruled out; everything else is treated as "not foreign" and left alone.
    """

    # Measured on chat lines and desktop/menu labels: real foreign sentences score 0.5–0.9 with
    # English near 0; UI words top out around 0.35–0.5 with English still at 0.1 or more.
    LATIN_MIN_CONFIDENCE = 0.4
    LATIN_MAX_TARGET_CONFIDENCE = 0.1
    # One word is too little for the statistics: unfamiliar English words ("Flashbang!") score
    # 0.4 or more for some language. Real foreign single words mostly match the common-word
    # lists; the rest ("Schnell", "Prosze") still score well above this.
    SINGLE_WORD_MIN_CONFIDENCE = 0.6
    # Languages Lingua guesses for English words far more often than they really occur:
    # Tagalog takes "Flashbang" (0.41) and "Banana" (0.70). Their common words still count.
    NOISY_MIN_CONFIDENCE = {"tl": 0.8}

    def __init__(self, codes: list[str]) -> None:
        from lingua import IsoCode639_1, LanguageDetectorBuilder

        isos = []
        for c in sorted(set(codes) | {"en"}):
            iso = getattr(IsoCode639_1, c.upper(), None)
            if iso is not None:
                isos.append(iso)
        self._detector = LanguageDetectorBuilder.from_iso_codes_639_1(*isos).build()

    def confidences(self, text: str) -> list[tuple[str, float]]:
        return [(c.language.iso_code_639_1.name.lower(), float(c.value))
                for c in self._detector.compute_language_confidence_values(text)]

    def detect(self, text: str, target: str = "en") -> Optional[str]:
        """Source language code, the target code if the line is already in it, or None if unsure."""
        target = target.split("-")[0].lower()
        non_latin = [ch for ch in text if char_script(ch) not in (None, Script.LATIN)]
        if len(non_latin) >= 2:
            # Mixed lines like "ok Vlad привет": judge by the non-Latin part. Scripts like
            # Cyrillic, Hangul or kana narrow things down enough to trust the top guess.
            text = "".join(ch for ch in text if char_script(ch) is not Script.LATIN)
            conf = self.confidences(text)
            return conf[0][0] if conf and conf[0][1] > 0 else None
        conf = self.confidences(text)
        if not conf:
            return None
        # Short chat ("el habla espanol", "hola amigos") is too short for confident statistics
        # but obvious from its words: when most words are common words of one language, that wins.
        words = common_word_language(text)
        if words is not None:
            lang, matched = words
            if matched >= 2 or matched == len(text.split()):
                return target if lang == target else lang
        top, top_value = conf[0]
        if top == target:
            return target
        target_value = next((v for code, v in conf if code == target), 0.0)
        min_conf = self.LATIN_MIN_CONFIDENCE
        if len(re.findall(r"[^\W\d_]+", text)) == 1:
            min_conf = self.SINGLE_WORD_MIN_CONFIDENCE
        min_conf = max(min_conf, self.NOISY_MIN_CONFIDENCE.get(top, 0.0))
        if top_value >= min_conf and target_value < self.LATIN_MAX_TARGET_CONFIDENCE:
            return top
        # Ties between related languages ("vamos": es/pt): let the detector pick among them.
        tied = tied_languages(text)
        if tied and target not in tied and target_value < self.LATIN_MAX_TARGET_CONFIDENCE:
            ranked = [code for code, _ in conf if code in tied]
            if ranked:
                return ranked[0]
        return None


class LocalTranslator(Translator):
    name = "local"
    max_parallel = 1  # CTranslate2 already uses several CPU threads per call

    def __init__(self, store: Optional[ModelStore] = None) -> None:
        super().__init__()
        self.store = store or shared_store()
        self.status_callback: Optional[StatusFn] = None
        # Set by CachedTranslator.set_cancel_event(); stops a model download in progress.
        self.cancel_event: Optional[threading.Event] = None
        # When set, missing models download in a background thread: translate() raises
        # ModelPending at once and this is called as (package key, error or "") when the
        # download ends. Without it, translate() blocks until the model is installed.
        self.model_ready_callback: Optional[Callable[[str, str], None]] = None
        self._downloads: dict[str, threading.Thread] = {}
        self._dl_lock = threading.Lock()
        self._detector: Optional[LanguageDetector] = None
        self._det_lock = threading.Lock()

    def _status(self, msg: str) -> None:
        log.info(msg)
        if self.status_callback:
            self.status_callback(msg)

    def detector(self) -> LanguageDetector:
        with self._det_lock:
            if self._detector is None:
                sources = {s for (s, t) in self.store.index.packages() if t == "en"}
                sources = {"zh" if s == "zt" else s for s in sources if s != "pb"} - _DETECT_EXCLUDE
                self._detector = LanguageDetector(sorted(sources))
            return self._detector

    def translate(self, text: str, target: str) -> Translation:
        tgt = argos_code(target)
        src = self.detector().detect(text, "zh" if tgt == "zt" else tgt)
        if src is None:
            # Not clearly foreign (UI labels, short slang, OCR noise): leave it untranslated.
            return Translation(text, "")
        if same_language(src, tgt):
            return Translation(text, src)
        ev = self.cancel_event
        cancelled = lambda: ev is not None and ev.is_set()  # noqa: E731
        route = self.store.index.route(src, tgt)
        if self.model_ready_callback is not None:
            self._start_missing_downloads(route, src, cancelled)
        out = restore_accents(text, src)  # chat is typed without accents; the models need them
        for pkg in route:
            out = self.store.model(pkg, self._status, cancelled=cancelled).translate(out)
        return Translation(out, src)

    def _start_missing_downloads(self, route: list[Package], src: str, cancelled: CancelFn) -> None:
        """Download the route's missing models in the background and raise ModelPending, so the
        caller can keep translating other lines and come back to this one when they're ready."""
        missing = [pkg for pkg in route if not self.store.is_installed(pkg)]
        if not missing:
            return
        for pkg in missing:
            wait = self.store.backoff_remaining(pkg)
            if wait > 0:
                raise TranslationError(f"offline: downloading the {pkg.from_name} → {pkg.to_name} model failed "
                                       f"recently; retrying in {int(wait) + 1} s")
        callback = self.model_ready_callback
        with self._dl_lock:
            for pkg in missing:
                running = self._downloads.get(pkg.key)
                if running is not None and running.is_alive():
                    continue
                t = threading.Thread(target=self._download_worker, args=(pkg, cancelled, callback),
                                     name=f"model-{pkg.key}", daemon=True)
                self._downloads[pkg.key] = t
                t.start()
        name = missing[0].from_name if missing[0].from_code != "en" else missing[0].to_name
        raise ModelPending(tuple(pkg.key for pkg in missing), src, name)

    def _download_worker(self, pkg: Package, cancelled: CancelFn, callback: Callable[[str, str], None]) -> None:
        error = ""
        try:
            self.store._install_with_backoff(pkg, self._status, cancelled)
        except TranslationError as exc:
            error = str(exc)
        except Exception as exc:  # never lose the pending lines silently
            log.exception("Model download failed")
            error = f"offline: downloading the {pkg.from_name} → {pkg.to_name} model failed: {exc}"
        finally:
            with self._dl_lock:
                if self._downloads.get(pkg.key) is threading.current_thread():
                    del self._downloads[pkg.key]
        try:
            callback(pkg.key, error)
        except Exception:  # pragma: no cover - e.g. the receiver was deleted at quit
            log.debug("model_ready_callback failed", exc_info=True)
