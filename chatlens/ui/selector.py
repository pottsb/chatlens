"""Full-screen overlay showing a frozen snapshot; drag a rectangle to choose the chat region."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QKeyEvent, QMouseEvent, QPainter, QPen, QScreen
from PySide6.QtWidgets import QWidget


def find_screen(geometry: Optional[tuple[int, int, int, int]]) -> QScreen:
    """Best guess at the QScreen matching a capture source's geometry."""
    screens = QGuiApplication.screens()
    if geometry:
        x, y, w, h = geometry
        for s in screens:  # exact logical match (Linux X11, Windows at 100%)
            g = s.geometry()
            if (g.x(), g.y(), g.width(), g.height()) == (x, y, w, h):
                return s
        for s in screens:  # physical size match (Windows with scaling)
            g, dpr = s.geometry(), s.devicePixelRatio()
            if (round(g.width() * dpr), round(g.height() * dpr)) == (w, h) and g.contains(QPoint(int(x / dpr), int(y / dpr))):
                return s
        cx, cy = x + w // 2, y + h // 2
        for s in screens:
            if s.geometry().contains(QPoint(cx, cy)):
                return s
    return QGuiApplication.primaryScreen()


class RegionSelector(QWidget):
    selected = Signal(QRect)  # in snapshot image pixels
    cancelled = Signal()

    MIN_SIZE = 12

    def __init__(self, image: QImage, initial: Optional[QRect] = None, parent: Optional[QWidget] = None) -> None:
        # A plain top-level window (not Qt.Tool): parentless tool windows may not get keyboard
        # focus on Wayland, which would break Esc/Enter.
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setWindowTitle("ChatLens — drag over the chat area")
        self.image = image
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._initial = initial
        self._done = False

    # ---- geometry mapping ---------------------------------------------
    def image_rect(self) -> QRectF:
        """Where the (aspect-fit) image is drawn inside the widget."""
        if self.image.isNull() or self.width() == 0 or self.height() == 0:
            return QRectF(0, 0, 0, 0)
        size = QSize(self.image.width(), self.image.height()).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - size.width()) / 2
        y = (self.height() - size.height()) / 2
        return QRectF(x, y, size.width(), size.height())

    def widget_to_image(self, rect: QRect) -> QRect:
        ir = self.image_rect()
        if ir.width() <= 0:
            return QRect()
        sx = self.image.width() / ir.width()
        sy = self.image.height() / ir.height()
        x0 = int(round((rect.left() - ir.x()) * sx))
        y0 = int(round((rect.top() - ir.y()) * sy))
        x1 = int(round((rect.left() + rect.width() - ir.x()) * sx))
        y1 = int(round((rect.top() + rect.height() - ir.y()) * sy))
        bounds = QRect(0, 0, self.image.width(), self.image.height())
        return QRect(QPoint(x0, y0), QPoint(x1 - 1, y1 - 1)).intersected(bounds)

    def image_to_widget(self, rect: QRect) -> QRectF:
        ir = self.image_rect()
        sx = ir.width() / max(1, self.image.width())
        sy = ir.height() / max(1, self.image.height())
        return QRectF(ir.x() + rect.x() * sx, ir.y() + rect.y() * sy, rect.width() * sx, rect.height() * sy)

    def _selection(self) -> Optional[QRect]:
        if self._origin is None or self._current is None:
            return None
        a, b = self._origin, self._current  # half-open: dragging 50→250 spans 200 px
        return QRect(min(a.x(), b.x()), min(a.y(), b.y()), abs(b.x() - a.x()), abs(b.y() - a.y()))

    # ---- events --------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        ir = self.image_rect()
        p.drawImage(ir, self.image)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))

        sel = self._selection()
        if sel is None and self._initial is not None:
            r = self.image_to_widget(self._initial)
            p.setPen(QPen(QColor(255, 200, 0, 200), 1, Qt.PenStyle.DashLine))
            p.drawRect(r)
        if sel is not None:
            p.drawImage(QRectF(sel), self.image, QRectF(self.widget_to_image(sel)))
            p.setPen(QPen(QColor(80, 180, 255), 2))
            p.drawRect(sel)
            img_rect = self.widget_to_image(sel)
            label = f"{img_rect.width()} × {img_rect.height()}"
            p.setFont(QFont(self.font().family(), 11))
            p.fillRect(QRect(sel.left(), max(0, sel.top() - 24), 120, 22), QColor(0, 0, 0, 180))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRect(sel.left() + 6, max(0, sel.top() - 24), 114, 22), Qt.AlignmentFlag.AlignVCenter, label)

        hint = self.hint_text()
        p.setFont(QFont(self.font().family(), 13))
        metrics = p.fontMetrics()
        box = QRect(0, 0, metrics.horizontalAdvance(hint) + 32, metrics.height() + 16)
        box.moveCenter(QPoint(self.width() // 2, 40))
        p.fillRect(box, QColor(20, 20, 20, 210))
        p.setPen(QColor(240, 240, 240))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, hint)
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self._cancel()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        self._current = event.position().toPoint()
        sel = self._selection()
        if sel is None or sel.width() < self.MIN_SIZE or sel.height() < self.MIN_SIZE:
            self._origin = self._current = None  # treat as a stray click
            self.update()
            return
        self._accept(sel)

    def hint_text(self) -> str:
        hint = "Drag over the chat area.  Release to confirm · Esc to cancel"
        if self._initial is not None:
            hint += " · Enter: keep previous region"
        return hint

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._initial is not None:
            self._finish(self._initial)

    def closeEvent(self, event) -> None:
        if not self._done:
            self._done = True
            self.cancelled.emit()
        super().closeEvent(event)

    # ---- results ---------------------------------------------------------
    def _accept(self, widget_rect: QRect) -> None:
        img_rect = self.widget_to_image(widget_rect)
        if img_rect.width() < 8 or img_rect.height() < 8:
            self._cancel()
            return
        self._finish(img_rect)

    def _finish(self, img_rect: QRect) -> None:
        self._done = True
        self.selected.emit(img_rect)
        self.close()

    def _cancel(self) -> None:
        self._done = True
        self.cancelled.emit()
        self.close()

    def show_on(self, screen: QScreen) -> None:
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
