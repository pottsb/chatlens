"""Persistent settings stored as JSON in the per-user config directory."""

from __future__ import annotations

import json
import logging
import os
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

    # ---- persistence -------------------------------------------------
    @classmethod
    def path(cls) -> Path:
        return config_dir() / "settings.json"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        s = cls()
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in known:
                continue
            if key == "region":
                try:
                    value = Region(**value) if value else None
                except TypeError:
                    value = None
            default = getattr(s, key)
            # Basic type guard so a hand-edited file can't crash the app.
            if default is not None and value is not None and key != "region":
                if isinstance(default, bool) != isinstance(value, bool):
                    continue
                if isinstance(default, (int, float)) and not isinstance(value, (int, float)):
                    continue
                if isinstance(default, str) and not isinstance(value, str):
                    continue
                if isinstance(default, list) and not isinstance(value, list):
                    continue
                if isinstance(default, int) and not isinstance(default, bool):
                    value = int(value)
            setattr(s, key, value)
        return s

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Settings":
        path = path or cls.path()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as exc:
            log.warning("Could not read settings %s: %s; using defaults", path, exc)
            return cls()

    def save(self, path: Optional[Path] = None) -> None:
        path = path or self.path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("Could not save settings to %s: %s", path, exc)
