"""OCR on top of RapidOCR.

The base model (PP-OCRv6 multilingual) reads Chinese, Japanese and Latin script well but
not Cyrillic or Hangul. For each detected text box we also run the selected per-script
recognition models and keep whichever reading has the most letters × confidence.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from chatlens.textutil import letter_count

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

        self._RapidOCR = RapidOCR
        self.min_confidence = min_confidence
        self.upscale_small_text = upscale_small_text
        self._lock = threading.Lock()
        self._base = RapidOCR(params={"Global.log_level": "error"})
        self._extra: dict[str, object] = {}
        self.set_extra_scripts(extra_scripts)
        self._scale: Optional[float] = None  # decided on the first frame with text

    def set_extra_scripts(self, scripts: Sequence[str]) -> None:
        from rapidocr import LangRec, ModelType, OCRVersion

        wanted = [s for s in scripts if s in EXTRA_SCRIPTS]
        with self._lock:
            for name in list(self._extra):
                if name not in wanted:
                    del self._extra[name]
            for name in wanted:
                if name in self._extra:
                    continue
                try:
                    self._extra[name] = self._RapidOCR(
                        params={
                            "Global.log_level": "error",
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

    # ------------------------------------------------------------------
    def _detect(self, img: np.ndarray) -> list[_Piece]:
        res = self._base(img)
        if res is None or res.boxes is None or res.txts is None:
            return []
        pieces = []
        for box, txt, score in zip(res.boxes, res.txts, res.scores):
            b = np.asarray(box)
            x0, y0 = b.min(axis=0)
            x1, y1 = b.max(axis=0)
            pieces.append(_Piece(txt or "", float(score), float(x0), float(y0), float(x1), float(y1)))
        return pieces

    def _rerecognise(self, img: np.ndarray, pieces: list[_Piece]) -> None:
        if not self._extra:
            return
        h, w = img.shape[:2]
        for p in pieces:
            pad = max(2, int(p.height * 0.1))
            crop = img[
                max(0, int(p.y0) - pad): min(h, int(p.y1) + pad),
                max(0, int(p.x0) - pad): min(w, int(p.x1) + pad),
            ]
            if crop.size == 0:
                continue
            best = reading_quality(p.text, p.score)
            for name, engine in self._extra.items():
                try:
                    r = engine(crop, use_det=False, use_cls=False)
                except Exception as exc:
                    log.debug("extra OCR %s failed: %s", name, exc)
                    continue
                if not r or not r.txts:
                    continue
                txt, sc = r.txts[0], float(r.scores[0])
                q = reading_quality(txt, sc)
                if q > best * 1.05:  # require a clear win over the base reading
                    best = q
                    p.text, p.score = txt, sc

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
            self._rerecognise(work, pieces)
        lines = group_lines(pieces)
        out = []
        for ln in lines:
            if ln.score < self.min_confidence or letter_count(ln.text) < 2:
                continue
            x0, y0, x1, y1 = ln.box
            out.append(OcrLine(ln.text, ln.score, tuple(int(v / scale) for v in (x0, y0, x1, y1))))
        return out
