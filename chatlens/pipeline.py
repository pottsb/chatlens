"""Capture loop (GUI thread) and OCR/translation processor (worker thread)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot

from chatlens.capture import CaptureBackend
from chatlens.config import Region
from chatlens.textutil import Verdict, classify, letter_count, normalize, split_speaker
from chatlens.tracker import LineTracker
from chatlens.translate import TranslationError, same_language

log = logging.getLogger(__name__)


@dataclass
class ChatEntry:
    original: str
    translated: str = ""
    prefix: str = ""
    source_lang: str = ""
    needs_translation: bool = True
    error: str = ""
    timestamp: float = field(default_factory=time.time)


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
    status = Signal(str)
    error = Signal(str)
    finished = Signal()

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
        self._pool: Optional[ThreadPoolExecutor] = None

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

    @Slot()
    def reset_translator(self) -> None:
        self._translator = None

    @Slot()
    def reset_region(self) -> None:
        self.tracker.clear()
        if self._ocr is not None and hasattr(self._ocr, "reset"):
            self._ocr.reset()

    @Slot()
    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    @Slot(object)
    def process(self, frame: np.ndarray) -> None:
        try:
            out = self._process(frame)
            if out:
                self.entries.emit(out)
        except Exception as exc:  # never let the worker die
            log.exception("processing failed")
            self.error.emit(f"Processing failed: {exc}")
        finally:
            self.finished.emit()

    # ---- internals -----------------------------------------------------
    def _ensure_ready(self) -> None:
        if self._ocr is None:
            self.status.emit("Loading OCR models (first run downloads them)…")
            self._ocr = self._ocr_factory(self.config)
            self.status.emit("Watching")
        if self._translator is None:
            self._translator = self._translator_factory()
            if hasattr(self._translator, "set_status_callback"):
                self._translator.set_status_callback(self.status.emit)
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
            if letter_count(msg) == 0:
                verdict = Verdict.ENGLISH  # numbers/punctuation only: nothing to translate
            elif english_target:
                verdict = classify(msg)  # cheap local check: obvious English never leaves the PC
            else:
                verdict = Verdict.UNSURE  # the translator decides; it skips lines already in the target
            fut = None
            if verdict is not Verdict.ENGLISH:
                fut = self._pool.submit(self._translator.translate, msg, cfg.target_lang)
            jobs.append((prefix, msg, verdict, fut))

        out: list[ChatEntry] = []
        for prefix, msg, verdict, fut in jobs:  # keep on-screen order
            entry = ChatEntry(original=msg, prefix=prefix, needs_translation=verdict is not Verdict.ENGLISH)
            if fut is not None:
                try:
                    tr = fut.result()
                except TranslationError as exc:
                    entry.error = str(exc)
                    self.error.emit(str(exc))
                else:
                    entry.source_lang = tr.source_lang
                    if same_language(tr.source_lang, cfg.target_lang) or normalize(tr.text) == normalize(msg):
                        entry.needs_translation = False
                    else:
                        entry.translated = tr.text
            if entry.needs_translation or cfg.show_english:
                out.append(entry)
        return out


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
                self.status.emit("Waiting for screen capture… (on Wayland, choose a screen in the share dialog)")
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
