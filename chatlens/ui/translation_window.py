"""The output window: a scrolling log of translated chat lines. Put it on any monitor."""

from __future__ import annotations

import html
import logging
import time
from collections import deque
from typing import Iterable, Optional

from PySide6.QtCore import QByteArray, QEvent, QObject, Qt, Signal
from PySide6.QtGui import QAction, QFont, QGuiApplication, QKeySequence, QTextCursor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QToolButton, QVBoxLayout, QWidget

from chatlens.pipeline import ChatEntry
from chatlens.translate import language_name

log = logging.getLogger(__name__)

STYLE = """
QWidget#TranslationWindow { background: #15171c; }
QTextBrowser { background: #15171c; color: #e8e8e8; border: none; padding: 6px; }
QToolButton { color: #ddd; background: #262a33; border: 1px solid #333844; border-radius: 4px; padding: 2px 8px; }
QToolButton:checked { background: #3b5bdb; border-color: #4c6ef5; }
QToolButton:hover { background: #2f3440; }
QLabel { color: #9aa0aa; }
QLabel#Notice { color: #f1f3f5; border-radius: 4px; padding: 4px 8px; }
QLabel#Notice[kind="info"] { background: #2b3445; border: 1px solid #3d4a61; }
QLabel#Notice[kind="error"] { background: #5c1f24; border: 1px solid #8a2c33; }
QToolButton#NewMessages { background: #3b5bdb; border-color: #4c6ef5; color: #fff; padding: 3px 10px; }
"""

TIMESTAMP_COLOR = "#9ca3af"  # ≈7:1 contrast on the #15171c background (WCAG AA needs 4.5:1)


class TranslationWindow(QWidget):
    ignoreRequested = Signal(str)  # the line's text, to add to the ignore list
    settingsChanged = Signal(dict)  # keys: font_size, always_on_top, show_original

    def __init__(self, font_size: int = 14, show_original: bool = True, always_on_top: bool = False,
                 max_entries: int = 500, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("TranslationWindow")
        self.setWindowTitle("ChatLens — Translations")
        self.setStyleSheet(STYLE)
        self.resize(520, 640)
        self._entries: deque[ChatEntry] = deque(maxlen=max_entries)
        self.font_size = font_size
        self.show_original = show_original

        bar = QHBoxLayout()
        bar.setContentsMargins(6, 6, 6, 0)
        self.count_label = QLabel("No messages yet")
        self.count_label.setTextFormat(Qt.TextFormat.PlainText)
        bar.addWidget(self.count_label)
        bar.addStretch(1)

        def button(text: str, tip: str, checkable: bool = False, checked: bool = False) -> QToolButton:
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setChecked(checked)
            bar.addWidget(b)
            return b

        self.smaller_btn = button("A−", "Smaller text (Ctrl+−)")
        self.bigger_btn = button("A+", "Larger text (Ctrl++)")
        self.original_btn = button("Original", "Show the original text under each translation", True, show_original)
        self.top_btn = button("Pin", "Keep this window above other windows (Ctrl+P)", True, always_on_top)
        self.clear_btn = button("Clear", "Clear the log (Ctrl+L)")

        self.notice = QLabel()
        self.notice.setObjectName("Notice")
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notice.hide()
        self._notice: tuple[str, str] = ("", "")

        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.setReadOnly(True)
        self.view.document().setDocumentMargin(4)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context_menu)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(bar)
        notice_row = QHBoxLayout()
        notice_row.setContentsMargins(6, 0, 6, 0)
        notice_row.addWidget(self.notice)
        layout.addLayout(notice_row)
        layout.addWidget(self.view, 1)

        # "↓ New messages": floats over the bottom of the log while the user is scrolled up.
        self.new_btn = QToolButton(self.view)
        self.new_btn.setObjectName("NewMessages")
        self.new_btn.setText("↓ New messages")
        self.new_btn.setToolTip("Jump to the newest message")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.hide()
        self.new_btn.clicked.connect(self.scroll_to_bottom)
        self.view.viewport().installEventFilter(self)
        self.view.verticalScrollBar().valueChanged.connect(self._scrolled)

        self.smaller_btn.clicked.connect(lambda: self.set_font_size(self.font_size - 1, notify=True))
        self.bigger_btn.clicked.connect(lambda: self.set_font_size(self.font_size + 1, notify=True))
        self.original_btn.toggled.connect(self._toggle_original)
        self.top_btn.toggled.connect(self._toggle_top)
        self.clear_btn.clicked.connect(self.clear)

        def shortcut(keys: list[str], slot) -> QAction:
            act = QAction(self)
            seqs: list[QKeySequence] = []
            for k in keys:  # standard keys may duplicate the explicit ones (ambiguous shortcut)
                seq = QKeySequence(k)
                if not seq.isEmpty() and seq not in seqs:
                    seqs.append(seq)
            act.setShortcuts(seqs)
            act.triggered.connect(slot)
            self.addAction(act)
            return act

        shortcut(["Ctrl+L"], self.clear)
        shortcut(["Ctrl+=", "Ctrl++", QKeySequence(QKeySequence.StandardKey.ZoomIn).toString()],
                 lambda: self.set_font_size(self.font_size + 1, notify=True))
        shortcut(["Ctrl+-", QKeySequence(QKeySequence.StandardKey.ZoomOut).toString()],
                 lambda: self.set_font_size(self.font_size - 1, notify=True))
        shortcut(["Ctrl+P"], self.top_btn.toggle)

        self.set_font_size(font_size)
        if always_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

    # ---- public API --------------------------------------------------
    def add_entries(self, entries: Iterable[ChatEntry]) -> None:
        new = list(entries)
        if not new:
            return
        sb = self.view.verticalScrollBar()
        at_bottom = self._at_bottom()
        old_value = sb.value()
        maxlen = self._entries.maxlen or 1 << 30
        drop = max(0, len(self._entries) + len(new) - maxlen)
        if drop >= len(self._entries) and drop > 0:
            # everything currently shown scrolls out: just rebuild
            self._entries.extend(new)
            self._render_all()
            removed_h = float(old_value)
        else:
            self._entries.extend(new)  # the deque drops the oldest `drop` entries
            removed_h = self._remove_first_blocks(drop) if drop else 0.0
            for e in new:
                self.view.append(self._entry_html(e))
            self._rendered = len(self._entries)
        self._update_count()
        if at_bottom:
            self.scroll_to_bottom()
        else:
            # keep the lines the user is reading in place despite the trimmed top
            sb.setValue(max(0, int(round(old_value - removed_h))))
            self._position_new_btn()
            self.new_btn.show()
            self.new_btn.raise_()

    def update_entries(self, entries: Iterable[ChatEntry]) -> None:
        """Replace earlier lines (matched by uid), e.g. ones translated after a model download."""
        new = {e.uid: e for e in entries}
        if not new:
            return
        items = list(self._entries)
        changed = False
        for i, e in enumerate(items):
            if e.uid in new:
                items[i] = new[e.uid]
                changed = True
        if not changed:
            return  # scrolled out or cleared meanwhile
        self._entries.clear()
        self._entries.extend(items)
        sb = self.view.verticalScrollBar()
        at_bottom, old_value = self._at_bottom(), sb.value()
        self._render_all()
        if not at_bottom:
            sb.setValue(min(old_value, sb.maximum()))

    def scroll_to_bottom(self) -> None:
        sb = self.view.verticalScrollBar()
        sb.setValue(sb.maximum())
        self.new_btn.hide()

    def set_notice(self, text: str, kind: str = "info") -> None:
        """Show a banner above the log (kind "error" or "info"); empty text hides it."""
        text = text or ""
        if (text, kind) == self._notice:
            return
        self._notice = (text, kind)
        if not text:
            self.notice.clear()
            self.notice.hide()
            return
        self.notice.setProperty("kind", "error" if kind == "error" else "info")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice.setText(text)
        self.notice.show()

    def clear(self) -> None:
        self._entries.clear()
        self._rendered = 0
        self.view.clear()
        self.new_btn.hide()
        self._update_count()

    def entries(self) -> list[ChatEntry]:
        return list(self._entries)

    def set_font_size(self, size: int, notify: bool = False) -> None:
        self.font_size = max(8, min(40, int(size)))
        f = QFont(self.view.font())
        f.setPointSize(self.font_size)
        self.view.setFont(f)
        self._render_all()
        if notify:
            self.settingsChanged.emit({"font_size": self.font_size})

    def set_show_original(self, show: bool) -> None:
        if self.original_btn.isChecked() != show:
            self.original_btn.setChecked(show)  # triggers _toggle_original
        else:
            self.show_original = show
            self._render_all()

    def set_always_on_top(self, on: bool) -> None:
        if self.top_btn.isChecked() != on:
            self.top_btn.setChecked(on)

    def restore_geometry_hex(self, hexstr: str) -> None:
        if hexstr:
            try:
                if not self.restoreGeometry(QByteArray.fromHex(hexstr.encode())):
                    log.info("Ignoring saved translation window geometry that could not be restored")
            except Exception:
                log.warning("Ignoring invalid saved translation window geometry", exc_info=True)

    def geometry_hex(self) -> str:
        return bytes(self.saveGeometry().toHex()).decode()

    # ---- internals ---------------------------------------------------
    _rendered = 0

    def _at_bottom(self) -> bool:
        sb = self.view.verticalScrollBar()
        return sb.value() >= sb.maximum() - 4

    def _remove_first_blocks(self, count: int) -> float:
        """Delete the first `count` entry blocks; returns the height (px) of what was removed."""
        doc = self.view.document()
        first = doc.firstBlock()
        keep = doc.findBlockByNumber(count)
        if not keep.isValid():
            self.view.clear()
            return 0.0
        layout = doc.documentLayout()
        removed = layout.blockBoundingRect(keep).top() - layout.blockBoundingRect(first).top()
        cur = QTextCursor(doc)
        cur.setPosition(first.position())
        # Selecting up to the start of the first kept block also takes the trailing paragraph separator,
        # so every remaining entry stays exactly one block.
        cur.setPosition(keep.position(), QTextCursor.MoveMode.KeepAnchor)
        cur.removeSelectedText()
        return removed

    def _scrolled(self, _value: int) -> None:
        if self.new_btn.isVisible() and self._at_bottom():
            self.new_btn.hide()

    def _position_new_btn(self) -> None:
        self.new_btn.adjustSize()
        vp = self.view.viewport().geometry()
        x = vp.x() + (vp.width() - self.new_btn.width()) // 2
        y = vp.y() + vp.height() - self.new_btn.height() - 10
        self.new_btn.move(max(0, x), max(0, y))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.view.viewport() and event.type() == QEvent.Type.Resize:
            self._position_new_btn()
        return super().eventFilter(obj, event)

    def _render_all(self) -> None:
        at_bottom = self._at_bottom()
        sb = self.view.verticalScrollBar()
        self.view.clear()
        if self._entries:
            self.view.setHtml("".join(self._entry_html(e) for e in self._entries))
        self._rendered = len(self._entries)
        if at_bottom:
            sb.setValue(sb.maximum())

    def _update_count(self) -> None:
        n = len(self._entries)
        self.count_label.setText("No messages yet" if n == 0 else f"{n} message{'s' if n != 1 else ''}")

    def _toggle_original(self, on: bool) -> None:
        self.show_original = on
        self._render_all()
        self.settingsChanged.emit({"show_original": on})

    def _toggle_top(self, on: bool) -> None:
        visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        if visible:
            self.show()  # changing flags hides the window
        self.settingsChanged.emit({"always_on_top": on})

    def _entry_html(self, e: ChatEntry) -> str:
        small = max(7, self.font_size - 3)
        ts = time.strftime("%H:%M", time.localtime(e.timestamp))
        parts = [f'<p style="margin:0 0 6px 0;"><span style="color:{TIMESTAMP_COLOR};font-size:{small}pt;">{ts}</span> ']
        if e.source_lang and e.needs_translation:
            parts.append(f'<span style="color:#a78bfa;font-size:{small}pt;">{html.escape(language_name(e.source_lang))}</span> ')
        if e.prefix:
            parts.append(f'<b style="color:#7dd3fc;">{html.escape(e.prefix)}</b> ')
        if e.error:
            parts.append(f'<span style="color:#e8e8e8;">{html.escape(e.original)}</span>'
                         f'<br/><span style="color:#f87171;font-size:{small}pt;">⚠ {html.escape(e.error)}</span>')
        elif e.pending:
            parts.append(f'<span style="color:#e8e8e8;">{html.escape(e.original)}</span>'
                         f'<br/><span style="color:#93c5fd;font-size:{small}pt;">⏳ {html.escape(e.pending)}; '
                         f'it will be translated then</span>')
        elif e.translated:
            parts.append(f'<span style="color:#f5f5f5;">{html.escape(e.translated)}</span>')
            if self.show_original:
                parts.append(f'<br/><span style="color:#8b93a1;font-size:{small}pt;">{html.escape(e.original)}</span>')
        else:
            parts.append(f'<span style="color:#b6bcc6;">{html.escape(e.original)}</span>')
        parts.append("</p>")
        return "".join(parts)

    # ---- right-click: ignore a line ---------------------------------------
    def entry_at(self, pos) -> Optional[ChatEntry]:
        """The entry under a viewport position (each entry is one text block)."""
        block = self.view.cursorForPosition(pos).block().blockNumber()
        items = list(self._entries)
        return items[block] if 0 <= block < len(items) else None

    def _context_menu(self, pos) -> None:
        menu = self.view.createStandardContextMenu(pos)
        entry = self.entry_at(pos)
        if entry is not None:
            menu.addSeparator()
            copy = menu.addAction("Copy this message")
            copy.triggered.connect(lambda: self.copy_entry(entry))
            act = menu.addAction("Ignore this line from now on")
            act.setToolTip("Lines like this (menus, UI text, bot messages) won't be translated again")
            act.triggered.connect(lambda: self.ignore_entry(entry))
        menu.exec(self.view.viewport().mapToGlobal(pos))
        menu.deleteLater()

    @staticmethod
    def entry_text(entry: ChatEntry) -> str:
        """Plain-text form of an entry: "prefix translated (original)"."""
        prefix = f"{entry.prefix} " if entry.prefix else ""
        if entry.translated and not entry.error and entry.translated != entry.original:
            return f"{prefix}{entry.translated} ({entry.original})"
        return f"{prefix}{entry.original}"

    def copy_entry(self, entry: ChatEntry) -> None:
        QGuiApplication.clipboard().setText(self.entry_text(entry))

    def ignore_entry(self, entry: ChatEntry) -> None:
        key = entry.original
        self.ignoreRequested.emit(key)
        kept = [e for e in self._entries if e.original != key]
        self._entries.clear()
        self._entries.extend(kept)
        self._render_all()
        self._update_count()
