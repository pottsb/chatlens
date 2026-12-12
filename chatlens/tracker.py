"""Remembers recently seen chat lines so scrolling and OCR jitter don't cause re-translation."""

from __future__ import annotations

from collections import OrderedDict
from difflib import SequenceMatcher

from chatlens.textutil import normalize


class LineTracker:
    def __init__(self, capacity: int = 400, similarity: float = 0.85, fuzzy_window: int = 150):
        self.capacity = capacity
        self.similarity = similarity
        self.fuzzy_window = fuzzy_window
        self._seen: OrderedDict[str, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._seen)

    def clear(self) -> None:
        self._seen.clear()

    def forget(self, text: str) -> None:
        """Drop a line so that the next sighting counts as new (e.g. its translation failed)."""
        self._seen.pop(normalize(text), None)

    def _remember(self, key: str) -> None:
        self._seen[key] = None
        self._seen.move_to_end(key)
        while len(self._seen) > self.capacity:
            self._seen.popitem(last=False)

    def seen(self, text: str) -> bool:
        """True if the line (or something very close to it) was seen recently. Marks it seen."""
        key = normalize(text)
        if not key:
            return True
        if key in self._seen:
            self._seen.move_to_end(key)
            return True
        # Fuzzy match against the most recent entries only (newest first).
        recent = list(self._seen.keys())[-self.fuzzy_window:]
        for old in reversed(recent):
            if abs(len(old) - len(key)) > max(len(old), len(key)) * (1 - self.similarity):
                continue
            sm = SequenceMatcher(None, old, key, autojunk=False)
            if sm.real_quick_ratio() < self.similarity or sm.quick_ratio() < self.similarity:
                continue
            if sm.ratio() >= self.similarity:
                self._remember(key)
                self._seen.move_to_end(old)
                return True
        self._remember(key)
        return False
