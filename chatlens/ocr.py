"""OCR on top of RapidOCR.

The base model (PP-OCRv6 multilingual) reads Chinese, Japanese and Latin script well but
not Cyrillic or Hangul. For each detected text box we also run the selected per-script
recognition models and keep whichever reading has the most letters × confidence.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from chatlens.textutil import fold_homoglyphs, letter_count

log = logging.getLogger(__name__)

# UI label -> RapidOCR LangRec value. All of these use PP-OCRv5 mobile recognisers.
EXTRA_SCRIPTS = {
    "cyrillic": "Cyrillic (Russian, Ukrainian…)",
    "korean": "Korean",
    "latin": "Latin extended (accents)",
    "arabic": "Arabic",
    "th": "Thai",
    "el": "Greek",
    "devanagari": "Devanagari (Hindi…)",
}


# ONNX Runtime defaults to one thread per physical core for every session, and its idle
# threads spin-wait. With a detector plus a recogniser per script that burned ~20 s of CPU
# per OCR pass on a 16-core CPU. Two threads finish a chat-sized region almost as fast.
OCR_THREADS = 2
_ENGINE_PARAMS = {
    "Global.log_level": "error",
    "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
}
TEXT_SCORE = 0.5  # readings below this are noise (RapidOCR's own default cut-off)
CACHE_SIZE = 512  # remembered line readings; chat lines that only scroll aren't read again


def _no_spinning() -> None:
    """Make RapidOCR's ONNX sessions sleep instead of spin-waiting between operations."""
    try:
        from rapidocr.inference_engine.onnxruntime.main import OrtInferSession
    except Exception:  # pragma: no cover - RapidOCR internals moved; thread limits still apply
        log.debug("could not tune ONNX Runtime sessions", exc_info=True)
        return
    original = OrtInferSession.__dict__.get("_init_sess_opts")
    if not isinstance(original, staticmethod) or getattr(original.__func__, "_chatlens", False):
        return

    def init_sess_opts(cfg):
        opts = original.__func__(cfg)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return opts

    init_sess_opts._chatlens = True
    OrtInferSession._init_sess_opts = staticmethod(init_sess_opts)


def _crop_key(crop: np.ndarray) -> bytes:
    """Identify a text box by its pixels, trimmed to the ink so a box detected a pixel or two
    larger or smaller still matches. Uses the unscaled image: a line that scrolls by whole
    pixels looks identical there, but not after resampling."""
    gray = crop[:, :, :3].mean(axis=2)
    ink = np.abs(gray - np.median(gray)) > 40
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if rows.size and cols.size:
        crop = crop[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    crop = np.ascontiguousarray(crop[:, :, :3] >> 3)  # drop the low bits: compression noise
    return hashlib.blake2b(crop.tobytes(), digest_size=16, person=str(crop.shape).encode()[:16]).digest()


@dataclass
class OcrLine:
    text: str
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in input-image pixels


@dataclass
class _Piece:
    text: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def reading_quality(text: str, score: float) -> float:
    return letter_count(text) * float(score)


def group_lines(pieces: Sequence[_Piece]) -> list[OcrLine]:
    """Merge boxes that sit on the same text row into one line, left to right."""
    rows: list[list[_Piece]] = []
    for p in sorted(pieces, key=lambda p: (p.y0 + p.y1) / 2):
        cy = (p.y0 + p.y1) / 2
        if rows:
            last = rows[-1]
            ry0 = min(q.y0 for q in last)
            ry1 = max(q.y1 for q in last)
            overlap = min(ry1, p.y1) - max(ry0, p.y0)
            if overlap >= 0.5 * min(p.height, ry1 - ry0) and ry0 <= cy <= ry1:
                last.append(p)
                continue
        rows.append([p])
    out = []
    for row in rows:
        row.sort(key=lambda p: p.x0)
        text = " ".join(p.text.strip() for p in row if p.text.strip())
        if not text:
            continue
        total = sum(len(p.text) for p in row) or 1
        score = sum(p.score * len(p.text) for p in row) / total
        box = (
            int(min(p.x0 for p in row)),
            int(min(p.y0 for p in row)),
            int(max(p.x1 for p in row)),
            int(max(p.y1 for p in row)),
        )
        out.append(OcrLine(text, score, box))
    return out


class OcrEngine:
    def __init__(
        self,
        extra_scripts: Sequence[str] = ("cyrillic", "korean"),
        min_confidence: float = 0.6,
        upscale_small_text: bool = True,
    ) -> None:
        from rapidocr import RapidOCR  # heavy import; keep it lazy

        _no_spinning()
        self._RapidOCR = RapidOCR
        self.min_confidence = min_confidence
        self.upscale_small_text = upscale_small_text
        self._lock = threading.Lock()
        self._base = RapidOCR(params={**_ENGINE_PARAMS, "Global.use_cls": False})
        self._extra: dict[str, object] = {}
        self._cache: OrderedDict[bytes, tuple[str, float]] = OrderedDict()
        self.set_extra_scripts(extra_scripts)
        self._scale: Optional[float] = None  # decided on the first frame with text

    def set_extra_scripts(self, scripts: Sequence[str]) -> None:
        from rapidocr import LangRec, ModelType, OCRVersion

        wanted = [s for s in scripts if s in EXTRA_SCRIPTS]
        with self._lock:
            self._cache.clear()
            for name in list(self._extra):
                if name not in wanted:
                    del self._extra[name]
            for name in wanted:
                if name in self._extra:
                    continue
                try:
                    self._extra[name] = self._RapidOCR(
                        params={
                            **_ENGINE_PARAMS,
                            "Rec.ocr_version": OCRVersion.PPOCRV5,
                            "Rec.model_type": ModelType.MOBILE,
                            "Rec.lang_type": LangRec(name),
                        }
                    )
                except Exception as exc:  # model download failure etc.
                    log.warning("Could not load OCR model for %s: %s", name, exc)

    def reset(self) -> None:
        """Forget the per-region scale decision (call when the region changes)."""
        self._scale = None
        self._cache.clear()

    # ------------------------------------------------------------------
    def _detect(self, img: np.ndarray) -> list[_Piece]:
        """Find text boxes (no reading yet)."""
        res = self._base(img, use_det=True, use_cls=False, use_rec=False)
        if res is None or getattr(res, "boxes", None) is None:
            return []
        pieces = []
        for box in res.boxes:
            b = np.asarray(box)
            x0, y0 = b.min(axis=0)
            x1, y1 = b.max(axis=0)
            pieces.append(_Piece("", 0.0, float(x0), float(y0), float(x1), float(y1)))
        return pieces

    @staticmethod
    def _rec_once(engine, crop: np.ndarray) -> tuple[str, float]:
        r = engine(crop, use_det=False, use_cls=False, use_rec=True)
        if not r or not r.txts:
            return "", 0.0
        return r.txts[0] or "", float(r.scores[0])

    def _read_crop(self, crop: np.ndarray, key: bytes) -> tuple[str, float]:
        """Read one text box with the base model and each extra script; keep the best reading."""
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        text, score = self._rec_once(self._base, crop)
        best = reading_quality(text, score)
        for name, engine in self._extra.items():
            try:
                txt, sc = self._rec_once(engine, crop)
            except Exception as exc:
                log.debug("extra OCR %s failed: %s", name, exc)
                continue
            q = reading_quality(txt, sc)
            if q > best * 1.05:  # require a clear win over the base reading
                best, text, score = q, txt, sc
        self._cache[key] = (text, score)
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return text, score

    @staticmethod
    def _box(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, pad: int) -> np.ndarray:
        h, w = img.shape[:2]
        return img[max(0, int(y0) - pad): min(h, int(y1) + pad), max(0, int(x0) - pad): min(w, int(x1) + pad)]

    def _read(self, img: np.ndarray, orig: np.ndarray, scale: float, pieces: list[_Piece]) -> list[_Piece]:
        out = []
        for p in pieces:
            crop = self._box(img, p.x0, p.y0, p.x1, p.y1, max(2, int(p.height * 0.1)))
            if crop.size == 0:
                continue
            small = self._box(orig, p.x0 / scale, p.y0 / scale, p.x1 / scale + 1, p.y1 / scale + 1, 2)
            key = _crop_key(small) if small.size else _crop_key(crop)
            p.text, p.score = self._read_crop(np.ascontiguousarray(crop), key)
            if p.text.strip() and p.score >= TEXT_SCORE:
                out.append(p)
        return out

    @staticmethod
    def _resize(img: np.ndarray, scale: float) -> np.ndarray:
        if scale == 1.0:
            return img
        h, w = img.shape[:2]
        pil = Image.fromarray(img).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        return np.asarray(pil)

    def recognize(self, img: np.ndarray) -> list[OcrLine]:
        """Run OCR on an RGB uint8 image. Returns lines top to bottom."""
        if img.ndim != 3 or img.shape[2] < 3:
            raise ValueError("expected an RGB image")
        img = np.ascontiguousarray(img[:, :, :3])
        with self._lock:
            scale = self._scale or 1.0
            work = self._resize(img, scale)
            pieces = self._detect(work)
            if self._scale is None and pieces:
                median_h = float(np.median([p.height for p in pieces]))
                chosen = 1.0
                if self.upscale_small_text and median_h < 22:
                    chosen = min(3.0, 28.0 / max(median_h, 1.0))
                self._scale = chosen
                if chosen != 1.0:
                    log.info("Small text (%.0fpx); upscaling region x%.1f for OCR", median_h, chosen)
                    scale = chosen
                    work = self._resize(img, scale)
                    pieces = self._detect(work)
            pieces = self._read(work, img, scale, pieces)
        lines = group_lines(pieces)
        out = []
        for ln in lines:
            if ln.score < self.min_confidence or letter_count(ln.text) < 2:
                continue
            x0, y0, x1, y1 = ln.box
            out.append(OcrLine(fold_homoglyphs(ln.text), ln.score, tuple(int(v / scale) for v in (x0, y0, x1, y1))))
        return out
