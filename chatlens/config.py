"""Persistent settings stored as JSON in the per-user config directory."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "ChatLens"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "chatlens"


@dataclass
class Region:
    """A rectangle in the pixel space of one capture source."""

    backend: str
    source: str
    x: int
    y: int
    w: int
    h: int

    def is_valid(self) -> bool:
        return self.w >= 8 and self.h >= 8 and self.x >= 0 and self.y >= 0


@dataclass
class Settings:
    target_lang: str = "en"
    translator: str = "local"  # local | google | gcloud | deepl | libre
    deepl_key: str = ""
    gcloud_key: str = ""
    libre_url: str = "https://libretranslate.com"
    libre_key: str = ""
    interval_ms: int = 1000
    capture_backend: str = "auto"  # auto | mss | qt
    ocr_extra_scripts: list[str] = field(default_factory=lambda: ["cyrillic", "korean"])
    min_confidence: float = 0.6
    upscale_small_text: bool = True
    split_speaker: bool = True
    show_original: bool = True
    show_english: bool = False  # also list lines that needed no translation
    chat_lines_only: bool = False  # only lines with a speaker ("Name: message")
    ignore_phrases: list[str] = field(default_factory=list)
    font_size: int = 14
    window_opacity: float = 0.95
    always_on_top: bool = False
    max_entries: int = 500
    region: Optional[Region] = None
    translation_geometry: str = ""  # hex of QWidget.saveGeometry()
    control_geometry: str = ""
    auto_start: bool = False  # start watching the saved region on launch
    onboarded: bool = False  # first-run setup wizard completed (or skipped)

    # ---- persistence -------------------------------------------------
    @classmethod
    def path(cls) -> Path:
        return config_dir() / "settings.json"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        """Build settings from parsed JSON, dropping or clamping anything a hand-edited file got wrong."""
        s = cls()
        if not isinstance(data, dict):
            return s
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in known:
                continue
            if key == "region":
                s.region = _region_from(value)
                continue
            default = getattr(s, key)
            if value is None:
                continue
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    continue
            elif isinstance(default, (int, float)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if not math.isfinite(value):
                    continue
                value = int(value) if isinstance(default, int) else float(value)
                if key in _RANGES:
                    lo, hi = _RANGES[key]
                    value = max(lo, min(hi, value))
            elif isinstance(default, str):
                if not isinstance(value, str):
                    continue
            elif isinstance(default, list):
                if not isinstance(value, list):
                    continue
                value = [v for v in value if isinstance(v, str)]
            setattr(s, key, value)
        return s

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Settings":
        path = path or cls.path()
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return cls()
        except OSError as exc:
            log.warning("Could not read settings %s: %s; using defaults", path, exc)
            _backup_bad(path)
            return cls()
        try:
            return cls.from_dict(json.loads(raw.decode("utf-8")))
        except (ValueError, TypeError, RecursionError) as exc:
            log.warning("Settings file %s is corrupt (%s); using defaults", path, exc)
            _backup_bad(path)
            return cls()

    def save(self, path: Optional[Path] = None) -> None:
        path = path or self.path()
        data = json.dumps(asdict(self), indent=2, ensure_ascii=False).encode("utf-8")
        tmp = path.with_suffix(".tmp")
        try:
            if os.name == "posix":
                # The file holds API keys: keep the directory and file private to this user.
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                try:
                    os.chmod(path.parent, 0o700)
                except OSError as exc:
                    log.debug("Could not restrict %s: %s", path.parent, exc)
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.fchmod(fd, 0o600)  # in case the temp file already existed with wider permissions
                    view = memoryview(data)
                    while view:
                        n = os.write(fd, view)
                        view = view[n:]
                finally:
                    os.close(fd)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(data)
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("Could not save settings to %s: %s", path, exc)


# Allowed ranges for numeric settings; out-of-range values are clamped.
_RANGES: dict[str, tuple[float, float]] = {
    "interval_ms": (200, 10000),
    "font_size": (8, 40),
    "window_opacity": (0.3, 1.0),
    "max_entries": (50, 5000),
    "min_confidence": (0.0, 1.0),
}


def _region_from(value: Any) -> Optional[Region]:
    if not isinstance(value, dict):
        return None
    try:
        r = Region(**value)
    except TypeError:
        return None
    if not (isinstance(r.backend, str) and isinstance(r.source, str)):
        return None
    for name in ("x", "y", "w", "h"):
        v = getattr(r, name)
        if isinstance(v, bool) or not isinstance(v, int):
            return None
    return r


def _backup_bad(path: Path) -> None:
    """Keep a copy of an unreadable settings file so a later save doesn't destroy the user's keys."""
    bad = path.with_name(path.name + ".bad")
    try:
        shutil.copy2(path, bad)
        if os.name == "posix":
            os.chmod(bad, 0o600)
        log.warning("Saved a copy of the unreadable settings to %s", bad)
    except OSError as exc:
        log.warning("Could not back up %s: %s", path, exc)
