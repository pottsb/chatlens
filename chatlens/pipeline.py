"""Capture loop (GUI thread) and OCR/translation processor (worker thread)."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot

from chatlens.capture import CaptureBackend
from chatlens.config import Region
from chatlens.textutil import Verdict, classify, letter_count, normalize, split_speaker
from chatlens.slang import gloss
from chatlens.tracker import LineTracker
from chatlens.translate import ModelPending, Translation, TranslationError, same_language

log = logging.getLogger(__name__)

MAX_TRANSLATE_ATTEMPTS = 3  # a line whose translation fails is retried on later frames this many times in total
MAX_PENDING = 300  # lines kept waiting for a model download; older ones are given up on

_entry_ids = itertools.count(1)


class _Cancelled(Exception):
    """Raised inside the processor when the app is quitting."""


@dataclass
class ChatEntry:
    original: str
    translated: str = ""
    prefix: str = ""
    source_lang: str = ""
    needs_translation: bool = True
    error: str = ""
    pending: str = ""  # set while the line waits for a model download; it's translated afterwards
    timestamp: float = field(default_factory=time.time)
    uid: int = field(default_factory=lambda: next(_entry_ids))  # identifies the line in entriesUpdated


@dataclass
class _Pending:
    """A line saved while its model downloads."""
    entry: ChatEntry
    target: str
    keys: frozenset[str]


@dataclass
class ProcessorConfig:
    target_lang: str = "en"
    split_speaker: bool = True
    show_english: bool = False
    extra_scripts: tuple[str, ...] = ("cyrillic", "korean")
    min_confidence: float = 0.6
    upscale_small_text: bool = True
    chat_lines_only: bool = False  # drop lines without a "Name:" / "[Tag] Name:" speaker
    ignore_phrases: frozenset[str] = frozenset()  # normalize()d lines to never translate


def frame_signature(frame: np.ndarray) -> np.ndarray:
    """Small grayscale thumbnail used to tell whether the region changed."""
    step = max(1, min(frame.shape[0], frame.shape[1]) // 120)
    return frame[::step, ::step, :3].mean(axis=2).astype(np.int16)


def changed(a: Optional[np.ndarray], b: np.ndarray, pixel_delta: int = 18, fraction: float = 0.002) -> bool:
    if a is None or a.shape != b.shape:
        return True
    return float((np.abs(a - b) > pixel_delta).mean()) > fraction


class Processor(QObject):
    """Lives in a worker thread. OCR → dedupe → classify → translate → entries."""

    entries = Signal(list)  # list[ChatEntry]
    entriesUpdated = Signal(list)  # list[ChatEntry]: new versions (same uid) of lines emitted earlier
    status = Signal(str)
    error = Signal(str)
    finished = Signal()
    # Emitted from a download thread as (model key, error or ""); delivered in the worker thread.
    _modelReady = Signal(str, str)

    def __init__(
        self,
        translator_factory: Callable[[], object],
        config: ProcessorConfig,
        ocr_factory: Optional[Callable[[ProcessorConfig], object]] = None,
    ) -> None:
        super().__init__()
        self._translator_factory = translator_factory
        self._translator = None
        self._ocr_factory = ocr_factory or self._default_ocr
        self._ocr = None
        self.config = config
        self.tracker = LineTracker()
        self._failures: dict[str, int] = {}  # normalize()d line -> failed translation attempts
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pending: list[_Pending] = []
        # Set from the GUI thread (thread-safe) when quitting: stops waits and aborts downloads.
        self.cancel_event = threading.Event()
        self._modelReady.connect(self._on_model_ready)

    @staticmethod
    def _default_ocr(cfg: ProcessorConfig):
        from chatlens.ocr import OcrEngine

        return OcrEngine(cfg.extra_scripts, cfg.min_confidence, cfg.upscale_small_text)

    # ---- slots (queued from the GUI thread) ----------------------------
    @Slot(object)
    def apply_config(self, cfg: ProcessorConfig) -> None:
        old, self.config = self.config, cfg
        if self._ocr is not None:
            if hasattr(self._ocr, "set_extra_scripts") and old.extra_scripts != cfg.extra_scripts:
                self._ocr.set_extra_scripts(cfg.extra_scripts)
            if hasattr(self._ocr, "min_confidence"):
                self._ocr.min_confidence = cfg.min_confidence
            if hasattr(self._ocr, "upscale_small_text") and old.upscale_small_text != cfg.upscale_small_text:
                self._ocr.upscale_small_text = cfg.upscale_small_text
                self._ocr.reset()
        if old.target_lang != cfg.target_lang:
            self.tracker.clear()
            self._failures.clear()

    @Slot()
    def reset_translator(self) -> None:
        self._translator = None
        self._failures.clear()
        if self._pending:  # the new service may not need the download they're waiting for
            due, self._pending = self._pending, []
            self._guarded(lambda: self._retry(due))

    @Slot()
    def reset_region(self) -> None:
        self.tracker.clear()
        self._failures.clear()
        if self._ocr is not None and hasattr(self._ocr, "reset"):
            self._ocr.reset()

    @Slot()
    def shutdown(self) -> None:
        """Cancel everything. Safe to call from any thread once the worker loop has stopped."""
        self.cancel_event.set()
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    @Slot(object)
    def process(self, frame: np.ndarray) -> None:
        try:
            self._guarded(lambda: self._process(frame), self.entries)
        finally:
            self.finished.emit()

    @Slot(str, str)
    def _on_model_ready(self, key: str, error: str) -> None:
        """A model download ended: translate (or fail) the lines that were waiting for it."""
        if self.cancel_event.is_set():
            return
        due = [p for p in self._pending if key in p.keys]
        if not due:
            return
        self._pending = [p for p in self._pending if key not in p.keys]
        if error:
            self.error.emit(error)
            self.entriesUpdated.emit([replace(p.entry, pending="", error=error) for p in due])
            return
        self._guarded(lambda: self._retry(due))

    def _guarded(self, work: Callable[[], list], signal=None) -> None:
        """Run work() and emit its entries (default: as updates); never let the worker die."""
        try:
            if self.cancel_event.is_set():
                return
            out = work()
            if out:
                (signal or self.entriesUpdated).emit(out)
        except _Cancelled:
            log.debug("processing cancelled")
        except Exception as exc:
            if self.cancel_event.is_set():
                return
            log.exception("processing failed")
            self.error.emit(f"Processing failed: {exc}")

    # ---- internals -----------------------------------------------------
    def _ensure_ready(self) -> None:
        if self._ocr is None:
            self.status.emit("Loading OCR models (first run downloads them)…")
            self._ocr = self._ocr_factory(self.config)
            self.status.emit("OCR models loaded")
        if self.cancel_event.is_set():
            raise _Cancelled
        if self._translator is None:
            self._translator = self._translator_factory()
            if hasattr(self._translator, "set_cancel_event"):
                self._translator.set_cancel_event(self.cancel_event)
            if hasattr(self._translator, "set_status_callback"):
                self._translator.set_status_callback(self.status.emit)
            if hasattr(self._translator, "set_model_ready_callback"):
                self._translator.set_model_ready_callback(self._modelReady.emit)
            if self._pool is not None:  # service changed: its parallelism may differ
                self._pool.shutdown(wait=False)
                self._pool = None
        if self._pool is None:
            workers = max(1, int(getattr(self._translator, "max_parallel", 2)))
            self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="translate")

    def _process(self, frame: np.ndarray) -> list[ChatEntry]:
        try:
            self._ensure_ready()
        except TranslationError as exc:
            self.error.emit(str(exc))
            return []
        lines = self._ocr.recognize(frame)
        if self.cancel_event.is_set():
            raise _Cancelled
        fresh = [ln.text for ln in lines if not self.tracker.seen(ln.text)]
        if not fresh:
            return []
        cfg = self.config
        jobs = []
        english_target = cfg.target_lang.split("-")[0].lower() == "en"
        for text in fresh:
            prefix, msg = split_speaker(text) if (cfg.split_speaker or cfg.chat_lines_only) else ("", text.strip())
            if cfg.chat_lines_only and not prefix:
                continue  # menus, UI labels, system text
            if not cfg.split_speaker:
                prefix, msg = "", text.strip()
            if cfg.ignore_phrases and (normalize(text) in cfg.ignore_phrases or normalize(msg) in cfg.ignore_phrases):
                continue
            slang = gloss(msg) if english_target else None
            if slang is not None:
                # Transliterated swears/shorthand ("BLYAT", "kurwa", "kkkk"): no detector or model
                # handles these, so the built-in glossary answers directly.
                fut = Future()
                fut.set_result(Translation(slang.text, slang.lang))
                jobs.append((text, prefix, msg, Verdict.FOREIGN, fut))
                continue
            if letter_count(msg) == 0:
                verdict = Verdict.ENGLISH  # numbers/punctuation only: nothing to translate
            elif english_target:
                verdict = classify(msg)  # cheap local check: obvious English never leaves the PC
            else:
                verdict = Verdict.UNSURE  # the translator decides; it skips lines already in the target
            fut = None
            if verdict is not Verdict.ENGLISH:
                fut = self._pool.submit(self._translator.translate, msg, cfg.target_lang)
            jobs.append((text, prefix, msg, verdict, fut))

        out: list[ChatEntry] = []
        errors: list[str] = []
        for text, prefix, msg, verdict, fut in jobs:  # keep on-screen order
            entry = ChatEntry(original=msg, prefix=prefix, needs_translation=verdict is not Verdict.ENGLISH)
            if fut is not None:
                try:
                    tr = self._result(fut)
                except _Cancelled:
                    raise
                except ModelPending as exc:
                    self._failures.pop(normalize(text), None)
                    entry.source_lang = exc.source_lang
                    entry.pending = str(exc)
                    self._wait_for(entry, cfg.target_lang, exc.keys)
                except Exception as exc:
                    if not isinstance(exc, TranslationError):
                        log.exception("translation failed")
                    message = str(exc) if isinstance(exc, TranslationError) else f"Translation failed: {exc}"
                    if message not in errors:
                        errors.append(message)
                    if not self._note_failure(text):
                        continue  # retried when the line is seen again
                    entry.error = message
                else:
                    self._failures.pop(normalize(text), None)
                    entry.source_lang = tr.source_lang
                    if same_language(tr.source_lang, cfg.target_lang) or normalize(tr.text) == normalize(msg):
                        entry.needs_translation = False
                    else:
                        entry.translated = tr.text
            if entry.needs_translation or cfg.show_english:
                out.append(entry)
        for message in errors:  # once per batch, not once per line
            self.error.emit(message)
        return out

    def _wait_for(self, entry: ChatEntry, target: str, keys) -> None:
        """Save a line until its model is downloaded (see _on_model_ready)."""
        self._pending.append(_Pending(entry, target, frozenset(keys)))
        if len(self._pending) > MAX_PENDING:
            dropped, self._pending = self._pending[:-MAX_PENDING], self._pending[-MAX_PENDING:]
            self.entriesUpdated.emit([replace(p.entry, pending="", error="Gave up waiting for the model download")
                                      for p in dropped])

    def _retry(self, due: list[_Pending]) -> list[ChatEntry]:
        """Translate saved lines again; returns their updated entries."""
        try:
            self._ensure_ready()
        except TranslationError as exc:
            return [replace(p.entry, pending="", error=str(exc)) for p in due]
        futures = [self._pool.submit(self._translator.translate, p.entry.original, p.target) for p in due]
        out: list[ChatEntry] = []
        for p, fut in zip(due, futures):
            try:
                tr = self._result(fut)
            except _Cancelled:
                raise
            except ModelPending as exc:  # e.g. the second model of a pivot route is still on its way
                entry = replace(p.entry, pending=str(exc), source_lang=exc.source_lang)
                self._wait_for(entry, p.target, exc.keys)
                if entry.pending != p.entry.pending:
                    out.append(entry)
                continue
            except Exception as exc:
                if not isinstance(exc, TranslationError):
                    log.exception("translation failed")
                message = str(exc) if isinstance(exc, TranslationError) else f"Translation failed: {exc}"
                out.append(replace(p.entry, pending="", error=message))
                continue
            entry = replace(p.entry, pending="", source_lang=tr.source_lang)
            if same_language(tr.source_lang, p.target) or normalize(tr.text) == normalize(entry.original):
                entry.needs_translation = False
            else:
                entry.translated = tr.text
            out.append(entry)
        return out

    def _result(self, fut: Future):
        """fut.result(), but give up promptly when the app is quitting."""
        while True:
            done, _ = wait_futures([fut], timeout=0.2)
            if self.cancel_event.is_set():  # also when a cancelled download made it fail
                fut.cancel()
                raise _Cancelled
            if done:
                return fut.result()

    def _note_failure(self, text: str) -> bool:
        """Record a failed translation. True when the line has used up its attempts (show the error)."""
        key = normalize(text)
        attempts = self._failures.get(key, 0) + 1
        if attempts >= MAX_TRANSLATE_ATTEMPTS:
            self._failures.pop(key, None)
            return True
        if len(self._failures) > 1000:
            self._failures.clear()
        self._failures[key] = attempts
        self.tracker.forget(text)
        return False


class Watcher(QObject):
    """GUI-thread timer: grab the region, skip unchanged frames, hand changed ones to the processor."""

    frameCaptured = Signal(object)  # RGB ndarray, for the preview
    requestProcess = Signal(object)
    status = Signal(str)

    def __init__(self, backend: CaptureBackend, interval_ms: int = 1000, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.backend = backend
        self.region: Optional[Region] = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.set_interval(interval_ms)
        self._busy = False
        self._last_sig: Optional[np.ndarray] = None
        self._missing = 0

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    def set_interval(self, ms: int) -> None:
        self._timer.setInterval(max(200, int(ms)))

    def set_backend(self, backend: CaptureBackend) -> None:
        self.backend = backend
        self._last_sig = None

    def start(self, region: Region) -> None:
        self.region = region
        self._last_sig = None
        self._busy = False
        self._missing = 0
        self._timer.start()
        QTimer.singleShot(0, self._tick)

    def stop(self) -> None:
        self._timer.stop()

    @Slot()
    def processing_done(self) -> None:
        self._busy = False

    @Slot()
    def _tick(self) -> None:
        if self.region is None or not self._timer.isActive():
            return
        try:
            frame = self.backend.grab(self.region)
        except Exception as exc:
            self.status.emit(f"Capture failed: {exc}")
            return
        if frame is None:
            self._missing += 1
            if self._missing in (3, 30):
                if getattr(self.backend, "portal_mode", False):
                    self.status.emit("Waiting for screen capture… (choose the screen with the game in the share dialog)")
                else:
                    self.status.emit("The captured screen is not available (monitor disconnected or changed?); "
                                     "select the region again")
            return
        if self._missing >= 3:
            self.status.emit("Watching")
        self._missing = 0
        self.frameCaptured.emit(frame)
        if self._busy:
            return
        sig = frame_signature(frame)
        if not changed(self._last_sig, sig):
            return
        self._last_sig = sig
        self._busy = True
        self.requestProcess.emit(frame)
