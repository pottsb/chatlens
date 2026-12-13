"""Capture backends, tested with a fake mss module and fake video frames (no real screen)."""

import threading
import types

import numpy as np
import pytest

from chatlens.capture import MssBackend, crop, qimage_to_rgb, rgb_to_qimage
from chatlens.config import Region


class FakeShot:
    def __init__(self, width, height, value=0):
        self.width, self.height = width, height
        self.bgra = bytes([value]) * (width * height * 4)


class FakeMss:
    """Stand-in for mss.mss(): monitors are read from the shared layout at creation and cached."""

    def __init__(self, world):
        self.world = world
        self.monitors = [dict(m) for m in world.layout]
        self.closed = False
        world.instances.append(self)

    def grab(self, box):
        if self.closed:
            raise RuntimeError("closed handle")
        if self.world.fail_next:
            self.world.fail_next -= 1
            raise RuntimeError("XGetImage failed")
        self.world.grabs.append(dict(box))
        return FakeShot(box["width"], box["height"])

    def close(self):
        self.closed = True


def _mon(left, top, w, h):
    return {"left": left, "top": top, "width": w, "height": h}


@pytest.fixture
def world(monkeypatch):
    w = types.SimpleNamespace(
        layout=[_mon(0, 0, 1920, 1080), _mon(0, 0, 1920, 1080)],
        instances=[],
        grabs=[],
        fail_next=0,
    )
    fake = types.ModuleType("mss")
    fake.mss = lambda: FakeMss(w)
    monkeypatch.setitem(__import__("sys").modules, "mss", fake)
    return w


def test_sources_reenumerate_after_hotplug(world):
    b = MssBackend()
    assert [s.id for s in b.sources()] == ["1"]
    world.layout = [_mon(0, 0, 5120, 2880), _mon(0, 0, 2560, 1440), _mon(2560, 0, 1920, 1080)]
    srcs = b.sources()
    assert [s.id for s in srcs] == ["1", "2"]
    assert srcs[1].geometry == (2560, 0, 1920, 1080)
    assert world.instances[0].closed  # stale handle released


def test_grab_uses_fresh_layout_after_refresh(world):
    b = MssBackend()
    b.sources()  # caches the single-monitor layout
    world.layout = [_mon(0, 0, 3000, 1000), _mon(0, 0, 1000, 1000), _mon(1000, 0, 2000, 1000)]
    b.grab(Region(backend="t", source="2", x=10, y=20, w=100, h=50))
    # Stale cached layout: monitor 2 does not exist yet
    assert world.grabs == []
    b.refresh()
    out = b.grab(Region(backend="t", source="2", x=10, y=20, w=100, h=50))
    assert out.shape == (50, 100, 3)
    assert world.grabs[-1] == {"left": 1010, "top": 20, "width": 100, "height": 50}


def test_grab_retries_once_after_failure(world):
    b = MssBackend()
    world.fail_next = 1
    out = b.grab(Region(backend="t", source="1", x=0, y=0, w=40, h=30))
    assert out.shape == (30, 40, 3)
    assert len(world.instances) == 2  # recreated handle for the retry


def test_grab_gives_up_after_second_failure(world):
    b = MssBackend()
    world.fail_next = 2
    with pytest.raises(RuntimeError):
        b.grab(Region(backend="t", source="1", x=0, y=0, w=40, h=30))


def test_snapshot_error_signal(world, qapp):
    b = MssBackend()
    errors, shots = [], []
    b.errorOccurred.connect(errors.append)
    b.snapshotReady.connect(lambda sid, img: shots.append((sid, img.shape)))
    b.request_snapshot("7")
    assert errors and "not found" in errors[0]
    b.request_snapshot("1")
    assert shots == [("1", (1080, 1920, 3))]
    world.fail_next = 2
    b.request_snapshot("1")
    assert "failed" in errors[-1]


def test_refresh_from_other_thread_invalidates_worker_handle(world):
    b = MssBackend()
    handles = []
    go, done = threading.Event(), threading.Event()

    def worker():
        handles.append(b._sct())
        go.wait(5)
        handles.append(b._sct())
        done.set()

    t = threading.Thread(target=worker)
    t.start()
    while not handles:
        pass
    b.refresh()  # GUI thread; cannot close the worker's handle directly
    go.set()
    done.wait(5)
    t.join(5)
    assert handles[0] is not handles[1]
    assert handles[0].closed  # closed by the worker itself


def test_screen_signals_trigger_refresh(world, qapp):
    b = MssBackend()
    gen = b._generation
    b._on_layout_changed()
    assert b._generation == gen + 1


# --- Qt backend frame cache -------------------------------------------------------


class FakeFrame:
    def __init__(self, img):
        self.img = img
        self.conversions = 0

    def isValid(self):
        return True

    def toImage(self):
        self.conversions += 1
        return self.img


class FakeCapture:
    def isActive(self):
        return True

    def stop(self):
        pass


def test_qt_backend_converts_each_frame_once(qapp):
    try:
        from chatlens.capture import QtScreenBackend

        b = QtScreenBackend()
    except Exception as exc:  # QtMultimedia unavailable in this environment
        pytest.skip(f"QtScreenBackend unavailable: {exc}")
    b._capture = FakeCapture()
    b._source = "s"
    arr = np.zeros((200, 300, 3), dtype=np.uint8)
    arr[50:100, 60:160] = (200, 10, 30)
    f1 = FakeFrame(rgb_to_qimage(arr))
    b._on_frame(f1)
    r = Region(backend="t", source="s", x=60, y=50, w=100, h=50)
    for _ in range(3):
        out = b.grab(r)
    assert f1.conversions == 1
    assert out.shape == (50, 100, 3) and (out == (200, 10, 30)).all()
    f2 = FakeFrame(rgb_to_qimage(np.zeros_like(arr)))
    b._on_frame(f2)
    assert (b.grab(r) == 0).all()
    assert f2.conversions == 1


def test_crop_and_roundtrip(qapp):
    arr = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    assert (qimage_to_rgb(rgb_to_qimage(arr)) == arr).all()
    assert crop(arr, Region(backend="t", source="x", x=45, y=0, w=10, h=10)) is not None
    assert crop(arr, Region(backend="t", source="x", x=48, y=0, w=10, h=10)) is None


@pytest.mark.parametrize("fmt", ["Format_RGB32", "Format_ARGB32", "Format_RGBX8888", "Format_RGBA8888"])
def test_crop_video_frame_copies_only_the_region(qapp, fmt):
    try:
        from PySide6.QtGui import QImage
        from PySide6.QtMultimedia import QVideoFrame

        from chatlens.capture import crop_video_frame
    except Exception as exc:  # QtMultimedia unavailable in this environment
        pytest.skip(f"QtMultimedia unavailable: {exc}")
    arr = np.random.default_rng(1).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    frame = QVideoFrame(rgb_to_qimage(arr).convertToFormat(getattr(QImage.Format, fmt)))
    got = crop_video_frame(frame, Region(backend="t", source="s", x=37, y=21, w=80, h=50))
    assert got is not None and (got == arr[21:71, 37:117]).all()
    clipped = crop_video_frame(frame, Region(backend="t", source="s", x=150, y=100, w=80, h=50))
    assert (clipped == arr[100:120, 150:200]).all()  # clamped to the frame
