"""Settings loading is defensive (hand-edited files can't crash or wipe settings) and saving is private."""

import json
import os
import stat
import sys

import pytest

from chatlens.config import Region, Settings


def _load(tmp_path, data):
    p = tmp_path / "settings.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return Settings.load(p)


def test_non_finite_numbers_are_skipped_not_fatal(tmp_path):
    # json.loads accepts Infinity/NaN; int(inf) → OverflowError and int(nan) → ValueError used to
    # crash or reset everything (including API keys) to defaults.
    s = _load(tmp_path, '{"interval_ms": Infinity, "font_size": NaN, "min_confidence": -Infinity, '
                        '"deepl_key": "secret:fx"}')
    d = Settings()
    assert (s.interval_ms, s.font_size, s.min_confidence) == (d.interval_ms, d.font_size, d.min_confidence)
    assert s.deepl_key == "secret:fx"
    assert not (tmp_path / "settings.json.bad").exists()


def test_numeric_ranges_are_clamped(tmp_path):
    s = _load(tmp_path, {"interval_ms": 5, "font_size": 400, "window_opacity": 0.0, "max_entries": -1,
                         "min_confidence": 3.5})
    assert s.interval_ms == 200 and s.font_size == 40 and s.window_opacity == 0.3
    assert s.max_entries == 50 and s.min_confidence == 1.0
    s = _load(tmp_path, {"interval_ms": 99999, "max_entries": 10**9, "window_opacity": 2, "min_confidence": -1})
    assert s.interval_ms == 10000 and s.max_entries == 5000 and s.window_opacity == 1.0
    assert s.min_confidence == 0.0
    assert isinstance(s.window_opacity, float)
    assert _load(tmp_path, {"font_size": 15.7}).font_size == 15


def test_wrong_types_are_ignored(tmp_path):
    s = _load(tmp_path, {"interval_ms": "fast", "always_on_top": 1, "font_size": True, "target_lang": 5,
                         "ignore_phrases": [5, "gg", None, ["x"]], "ocr_extra_scripts": "cyrillic",
                         "unknown": 1})
    d = Settings()
    assert s.interval_ms == d.interval_ms and s.always_on_top is False and s.font_size == d.font_size
    assert s.target_lang == d.target_lang and s.ocr_extra_scripts == d.ocr_extra_scripts
    assert s.ignore_phrases == ["gg"]
    assert "\n".join(s.ignore_phrases) == "gg"
    assert _load(tmp_path, "[1, 2]") == Settings()  # not an object


@pytest.mark.parametrize("region", [
    {"backend": "mss", "source": "1", "x": "10", "y": 0, "w": 100, "h": 100},
    {"backend": "mss", "source": 1, "x": 10, "y": 0, "w": 100, "h": 100},
    {"backend": "mss", "source": "1", "x": 1.5, "y": 0, "w": 100, "h": 100},
    {"backend": "mss", "source": "1", "x": True, "y": 0, "w": 100, "h": 100},
    {"backend": "mss", "source": "1", "x": 0},
    {"bogus": 1},
    "mss:1:0:0:10:10",
    [1, 2, 3],
])
def test_bad_region_is_dropped(tmp_path, region):
    s = _load(tmp_path, {"region": region, "font_size": 20})
    assert s.region is None and s.font_size == 20


def test_good_region_and_auto_start_roundtrip(tmp_path):
    s = Settings(region=Region("mss", "2", 10, 20, 300, 200), auto_start=True, deepl_key="k")
    p = tmp_path / "settings.json"
    s.save(p)
    assert Settings.load(p) == s
    assert Settings().auto_start is False


def test_corrupt_file_is_backed_up(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text('{"deepl_key": "precious", ', encoding="utf-8")
    assert Settings.load(p) == Settings()
    bad = tmp_path / "settings.json.bad"
    assert bad.read_text(encoding="utf-8") == '{"deepl_key": "precious", '
    Settings().save(p)  # the defaults overwrite settings.json, but the backup survives
    assert "precious" in bad.read_text(encoding="utf-8")


def test_undecodable_file_is_backed_up(tmp_path):
    p = tmp_path / "settings.json"
    p.write_bytes(b"\xff\xfe\x00garbage")
    assert Settings.load(p) == Settings()
    assert (tmp_path / "settings.json.bad").read_bytes() == b"\xff\xfe\x00garbage"


def test_missing_file_gives_defaults_without_backup(tmp_path):
    assert Settings.load(tmp_path / "settings.json") == Settings()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32" or os.name != "posix", reason="POSIX permissions only")
def test_save_is_private(tmp_path):
    cfg = tmp_path / "cfg"
    p = cfg / "settings.json"
    Settings(deepl_key="secret").save(p)
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    # an existing world-readable dir/file (from older versions) gets tightened on the next save
    os.chmod(cfg, 0o755)
    os.chmod(p, 0o644)
    (cfg / "settings.tmp").write_text("stale")
    os.chmod(cfg / "settings.tmp", 0o666)
    Settings(deepl_key="secret2").save(p)
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o700
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert Settings.load(p).deepl_key == "secret2"
    assert not (cfg / "settings.tmp").exists()
