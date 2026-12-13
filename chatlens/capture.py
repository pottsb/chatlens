"""Screen capture backends.

Every backend exposes a list of *sources* (monitors, or the Wayland portal stream) and
grabs RGB numpy arrays. Regions are stored in the source's own pixel space, so there is
no need for global desktop coordinates (which Wayland doesn't expose) and mixed DPI
setups map correctly.

* ``MssBackend``: Windows and X11. Synchronous and fast.
* ``QtScreenBackend``: Qt's QScreenCapture. On Wayland this goes through
  xdg-desktop-portal + PipeWire, and the system asks you which monitor to share.
* ``ImageBackend``: a static image, for tests and demos.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QImage

from chatlens.config import Region

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    id: str
    name: str
    # Logical desktop geometry (x, y, w, h) if known; used to place the selector on the right screen.
    geometry: Optional[tuple[int, int, int, int]] = None


def is_wayland() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    return os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland" or bool(os.environ.get("WAYLAND_DISPLAY"))


def qimage_to_rgb(img: QImage) -> np.ndarray:
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.sizeInBytes())
    return buf.reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


def rgb_to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr[:, :, :3])
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _byte_order_slices() -> dict:
    """QVideoFrame pixel formats we can crop straight from mapped memory -> how to pick R, G, B.
    Video formats name their bytes in memory order (BGRX = B, G, R, X)."""
    try:
        from PySide6.QtMultimedia import QVideoFrameFormat
    except Exception:  # pragma: no cover - QtMultimedia missing
        return {}
    F = QVideoFrameFormat.PixelFormat
    bgr = slice(2, None, -1)  # bytes 2, 1, 0
    return {
        F.Format_BGRX8888: bgr, F.Format_BGRA8888: bgr, F.Format_BGRA8888_Premultiplied: bgr,
        F.Format_RGBX8888: slice(0, 3), F.Format_RGBA8888: slice(0, 3),
        F.Format_XRGB8888: slice(1, 4), F.Format_ARGB8888: slice(1, 4), F.Format_ARGB8888_Premultiplied: slice(1, 4),
        F.Format_XBGR8888: slice(3, 0, -1), F.Format_ABGR8888: slice(3, 0, -1),
    }


def crop_video_frame(frame, region: Region) -> Optional[np.ndarray]:
    """Copy only the region out of a packed 32-bit QVideoFrame, without converting the whole
    (possibly 5K) frame. None when the frame's format or layout needs Qt's full conversion."""
    channels = _byte_order_slices().get(frame.surfaceFormat().pixelFormat())
    if channels is None or frame.planeCount() != 1:
        return None
    fmt = frame.surfaceFormat()
    if getattr(fmt.rotation(), "value", 0) != 0 or fmt.isMirrored():
        return None
    w, h = frame.width(), frame.height()
    x0, y0 = max(0, region.x), max(0, region.y)
    x1, y1 = min(w, region.x + region.w), min(h, region.y + region.h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros((0, 0, 3), np.uint8)
    if not frame.map(frame.MapMode.ReadOnly):
        return None
    try:
        bpl = frame.bytesPerLine(0)
        buf = np.frombuffer(frame.bits(0), dtype=np.uint8, count=bpl * h).reshape(h, bpl)
        part = buf[y0:y1, x0 * 4: x1 * 4].reshape(y1 - y0, x1 - x0, 4)
        return np.ascontiguousarray(part[:, :, channels])
    finally:
        frame.unmap()


def crop(frame: np.ndarray, region: Region) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    x0, y0 = max(0, region.x), max(0, region.y)
    x1, y1 = min(w, region.x + region.w), min(h, region.y + region.h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return frame[y0:y1, x0:x1].copy()


class CaptureBackend(QObject):
    """Base class. Snapshots can be asynchronous (the portal needs user interaction)."""

    name = "base"
    snapshotReady = Signal(str, object)  # source id, RGB ndarray
    errorOccurred = Signal(str)

    def sources(self) -> list[Source]:
        raise NotImplementedError

    def request_snapshot(self, source_id: str) -> None:
        raise NotImplementedError

    def grab(self, region: Region) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MssBackend(CaptureBackend):
    name = "mss"

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        import mss  # noqa: F401  (fail early if missing)

        self._mss_mod = mss
        self._local = threading.local()
        # mss enumerates monitors once per handle and caches them. Handles are per thread
        # and can't be closed from another thread, so refresh() bumps a generation counter
        # and each thread recreates its handle when it notices the counter moved.
        self._generation = 0
        self._gen_lock = threading.Lock()
        self._watch_screens()

    def _watch_screens(self) -> None:
        from PySide6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if app is None:
            return
        # Bound methods (not lambdas) so Qt drops the connections when this object dies.
        app.screenAdded.connect(self._on_screen_added)
        app.screenRemoved.connect(self._on_layout_changed)
        for screen in QGuiApplication.screens():
            screen.geometryChanged.connect(self._on_layout_changed)

    def _on_screen_added(self, screen) -> None:
        screen.geometryChanged.connect(self._on_layout_changed)
        self.refresh()

    def _on_layout_changed(self, *_args) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Forget the cached monitor layout; the next call re-enumerates monitors."""
        with self._gen_lock:
            self._generation += 1
        self._drop_local()  # this thread's handle can be closed right away

    def _drop_local(self) -> None:
        sct = getattr(self._local, "sct", None)
        self._local.sct = None
        if sct is not None:
            try:
                sct.close()
            except Exception:  # pragma: no cover - best effort
                log.debug("closing mss handle failed", exc_info=True)

    def _sct(self):
        # mss handles are not thread-safe; keep one per thread, recreated after refresh().
        sct = getattr(self._local, "sct", None)
        gen = self._generation
        if sct is not None and getattr(self._local, "gen", None) != gen:
            self._drop_local()
            sct = None
        if sct is None:
            sct = self._mss_mod.mss()
            self._local.sct = sct
            self._local.gen = gen
        return sct

    def _monitors(self) -> list[dict]:
        return self._sct().monitors[1:]

    def sources(self) -> list[Source]:
        self.refresh()
        out = []
        for i, m in enumerate(self._monitors(), start=1):
            out.append(
                Source(
                    str(i),
                    f"Monitor {i} — {m['width']}×{m['height']} at ({m['left']}, {m['top']})",
                    (m["left"], m["top"], m["width"], m["height"]),
                )
            )
        return out

    def _monitor(self, source_id: str) -> Optional[dict]:
        mons = self._monitors()
        try:
            idx = int(source_id) - 1
        except ValueError:
            return None
        return mons[idx] if 0 <= idx < len(mons) else None

    @staticmethod
    def _to_rgb(shot) -> np.ndarray:
        arr = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        return arr[:, :, 2::-1].copy()

    def _retrying(self, fn):
        """Run fn(); on failure (e.g. the monitor layout changed) refresh and try once more."""
        try:
            return fn()
        except Exception:
            log.debug("mss grab failed; refreshing monitor list and retrying", exc_info=True)
            self.refresh()
            return fn()

    def _snapshot_once(self, source_id: str):
        mon = self._monitor(source_id)
        if mon is None:
            return None
        return self._to_rgb(self._sct().grab(mon))

    def request_snapshot(self, source_id: str) -> None:
        try:
            frame = self._retrying(lambda: self._snapshot_once(source_id))
        except Exception as exc:
            self.errorOccurred.emit(f"Screen capture failed: {exc}")
            return
        if frame is None:
            self.errorOccurred.emit(f"Monitor {source_id} not found")
            return
        self.snapshotReady.emit(source_id, frame)

    def _grab_once(self, region: Region) -> Optional[np.ndarray]:
        mon = self._monitor(region.source)
        if mon is None:
            return None
        x0 = max(0, region.x)
        y0 = max(0, region.y)
        w = min(region.w, mon["width"] - x0)
        h = min(region.h, mon["height"] - y0)
        if w < 4 or h < 4:
            return None
        box = {"left": mon["left"] + x0, "top": mon["top"] + y0, "width": w, "height": h}
        return self._to_rgb(self._sct().grab(box))

    def grab(self, region: Region) -> Optional[np.ndarray]:
        return self._retrying(lambda: self._grab_once(region))

    def close(self) -> None:
        self._drop_local()


class QtScreenBackend(CaptureBackend):
    """QScreenCapture. Must be used from the GUI thread."""

    name = "qt"
    PORTAL = "portal"

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        from PySide6.QtMultimedia import QMediaCaptureSession, QScreenCapture, QVideoSink

        self._capture = QScreenCapture(self)
        self._session = QMediaCaptureSession(self)
        self._sink = QVideoSink(self)
        self._session.setScreenCapture(self._capture)
        self._session.setVideoSink(self._sink)
        # The stream runs at the monitor's refresh rate. Python only looks at a frame when it
        # needs one (grab() pulls the sink's latest), except while a snapshot is pending.
        self._listening = False
        self._capture.errorOccurred.connect(self._on_error)
        self._frame = None
        self._image: Optional[QImage] = None  # self._frame converted once, reused until a new frame
        self._stale = None
        self._source: Optional[str] = None
        self._pending_snapshot: Optional[str] = None
        self.portal_mode = is_wayland()

    def sources(self) -> list[Source]:
        if self.portal_mode:
            return [Source(self.PORTAL, "Screen chosen in the system share dialog")]
        from PySide6.QtGui import QGuiApplication

        out = []
        for s in QGuiApplication.screens():
            g = s.geometry()
            out.append(Source(s.name(), f"{s.name()} — {g.width()}×{g.height()} at ({g.x()}, {g.y()})",
                              (g.x(), g.y(), g.width(), g.height())))
        return out

    def _start(self, source_id: str) -> None:
        if self._source == source_id and self._capture.isActive():
            return
        self._capture.stop()
        self._frame = None
        self._image = None
        self._stale = self._sink.videoFrame()  # the sink keeps the old stream's last frame; ignore it
        if not self.portal_mode:
            from PySide6.QtGui import QGuiApplication

            screen = next((s for s in QGuiApplication.screens() if s.name() == source_id), None)
            if screen is None:
                self.errorOccurred.emit(f"Screen {source_id} not found")
                return
            self._capture.setScreen(screen)
        self._source = source_id
        self._capture.start()

    def _listen(self, on: bool) -> None:
        if on != self._listening:
            self._listening = on
            if on:
                self._sink.videoFrameChanged.connect(self._on_frame)
            else:
                self._sink.videoFrameChanged.disconnect(self._on_frame)

    def _set_frame(self, frame) -> None:
        if frame.isValid() and frame != self._frame and frame != self._stale:
            self._frame = frame
            self._image = None

    def _poll(self) -> None:
        """Take the sink's latest frame, if one arrived since we last looked."""
        self._set_frame(self._sink.videoFrame())

    def _on_frame(self, frame) -> None:
        self._set_frame(frame)
        if self._pending_snapshot is not None and self._frame is not None:
            sid, self._pending_snapshot = self._pending_snapshot, None
            self._listen(False)
            img = self._latest_rgb()
            if img is not None:
                self.snapshotReady.emit(sid, img)

    def _on_error(self, _err, message: str) -> None:
        self._pending_snapshot = None
        self._listen(False)
        self.errorOccurred.emit(f"Screen capture error: {message or 'unknown'}")

    def _latest_image(self) -> Optional[QImage]:
        """The latest frame as a QImage. Converting a full (maybe 5K) frame is the expensive
        part, so it happens at most once per frame rather than on every grab."""
        if self._frame is None:
            return None
        if self._image is None:
            img = self._frame.toImage()
            if img.isNull():
                return None
            self._image = img
        return self._image

    def _latest_rgb(self) -> Optional[np.ndarray]:
        img = self._latest_image()
        return None if img is None else qimage_to_rgb(img)

    def request_snapshot(self, source_id: str) -> None:
        if source_id != self._source or not self._capture.isActive():
            self._start(source_id)
        self._poll()
        if self._frame is not None:
            img = self._latest_rgb()
            if img is not None:
                self.snapshotReady.emit(source_id, img)
                return
        self._pending_snapshot = source_id  # delivered on the first frame
        self._listen(True)

    def grab(self, region: Region) -> Optional[np.ndarray]:
        if region.source != self._source or not self._capture.isActive():
            self._start(region.source)
            return None
        self._poll()
        if self._frame is None:
            return None
        if self._image is None:  # not converted already (e.g. for a snapshot): copy only the region
            try:
                part = crop_video_frame(self._frame, region)
            except Exception:
                log.debug("direct frame crop failed; converting the whole frame", exc_info=True)
                part = None
            if part is not None:
                return part if part.size else None
        img = self._latest_image()
        if img is None:
            return None
        part = img.copy(region.x, region.y, region.w, region.h)
        if part.isNull() or part.width() < 4 or part.height() < 4:
            return None
        return qimage_to_rgb(part)

    def close(self) -> None:
        self._listen(False)
        self._capture.stop()


class ImageBackend(CaptureBackend):
    """Serves a fixed RGB image as the single source. Used for tests and demos."""

    name = "image"

    def __init__(self, image: np.ndarray, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.image = image

    @classmethod
    def from_file(cls, path: str, parent: Optional[QObject] = None) -> "ImageBackend":
        img = QImage(path)
        if img.isNull():
            raise ValueError(f"cannot read image {path}")
        return cls(qimage_to_rgb(img), parent)

    def sources(self) -> list[Source]:
        h, w = self.image.shape[:2]
        return [Source("image", f"Test image {w}×{h}")]

    def request_snapshot(self, source_id: str) -> None:
        # Async like the portal so callers handle both paths the same way.
        QTimer.singleShot(0, lambda: self.snapshotReady.emit(source_id, self.image.copy()))

    def grab(self, region: Region) -> Optional[np.ndarray]:
        return crop(self.image, region)


def make_backend(kind: str = "auto", parent: Optional[QObject] = None) -> CaptureBackend:
    if kind == "auto":
        kind = "qt" if is_wayland() else "mss"
    if kind == "qt":
        return QtScreenBackend(parent)
    return MssBackend(parent)
