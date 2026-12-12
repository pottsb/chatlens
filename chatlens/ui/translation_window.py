"""The output window: a scrolling log of translated chat lines. Put it on any monitor."""

from __future__ import annotations

import html
import time
from collections import deque
from typing import Iterable, Optional

from PySide6.QtCore import QByteArray, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QToolButton, QVBoxLayout, QWidget

from chatlens.pipeline import ChatEntry
from chatlens.translate import language_name

STYLE = """
QWidget#TranslationWindow { background: #15171c; }
QTextBrowser { background: #15171c; color: #e8e8e8; border: none; padding: 6px; }
QToolButton { color: #ddd; background: #262a33; border: 1px solid #333844; border-radius: 4px; padding: 2px 8px; }
QToolButton:checked { background: #3b5bdb; border-color: #4c6ef5; }
QToolButton:hover { background: #2f3440; }
QLabel { color: #9aa0aa; }
"""


class TranslationWindow(QWidget):
    closed = Signal()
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

        self.smaller_btn = button("A−", "Smaller text")
        self.bigger_btn = button("A+", "Larger text")
        self.original_btn = button("Original", "Show the original text under each translation", True, show_original)
        self.top_btn = button("Pin", "Keep this window above other windows", True, always_on_top)
        self.clear_btn = button("Clear", "Clear the log")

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
        layout.addWidget(self.view, 1)

        self.smaller_btn.clicked.connect(lambda: self.set_font_size(self.font_size - 1, notify=True))
        self.bigger_btn.clicked.connect(lambda: self.set_font_size(self.font_size + 1, notify=True))
        self.original_btn.toggled.connect(self._toggle_original)
        self.top_btn.toggled.connect(self._toggle_top)
        self.clear_btn.clicked.connect(self.clear)

        clear_act = QAction(self)
        clear_act.setShortcut("Ctrl+L")
        clear_act.triggered.connect(self.clear)
        self.addAction(clear_act)

        self.set_font_size(font_size)
        if always_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

    # ---- public API --------------------------------------------------
    def add_entries(self, entries: Iterable[ChatEntry]) -> None:
        new = list(entries)
        if not new:
            return
        sb = self.view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        overflow = len(self._entries) + len(new) > (self._entries.maxlen or 1 << 30)
        self._entries.extend(new)
        if overflow:
            self._render_all()  # oldest entries were dropped; rebuild the view
        else:
            for e in new:
                self.view.append(self._entry_html(e))
            self._rendered = len(self._entries)
        self._update_count()
        if at_bottom:
            sb.setValue(sb.maximum())

    def clear(self) -> None:
        self._entries.clear()
        self._rendered = 0
        self.view.clear()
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
                self.restoreGeometry(QByteArray.fromHex(hexstr.encode()))
            except Exception:
                pass

    def geometry_hex(self) -> str:
        return bytes(self.saveGeometry().toHex()).decode()

    # ---- internals ---------------------------------------------------
    _rendered = 0

    def _render_all(self) -> None:
        sb = self.view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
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
        parts = [f'<p style="margin:0 0 6px 0;"><span style="color:#6b7280;font-size:{small}pt;">{ts}</span> ']
        if e.source_lang and e.needs_translation:
            parts.append(f'<span style="color:#a78bfa;font-size:{small}pt;">{html.escape(language_name(e.source_lang))}</span> ')
        if e.prefix:
            parts.append(f'<b style="color:#7dd3fc;">{html.escape(e.prefix)}</b> ')
        if e.error:
            parts.append(f'<span style="color:#e8e8e8;">{html.escape(e.original)}</span>'
                         f'<br/><span style="color:#f87171;font-size:{small}pt;">⚠ {html.escape(e.error)}</span>')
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
            act = menu.addAction("Ignore this line from now on")
            act.setToolTip("Lines like this (menus, UI text, bot messages) won't be translated again")
            act.triggered.connect(lambda: self.ignore_entry(entry))
        menu.exec(self.view.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def ignore_entry(self, entry: ChatEntry) -> None:
        key = entry.original
        self.ignoreRequested.emit(key)
        kept = [e for e in self._entries if e.original != key]
        self._entries.clear()
        self._entries.extend(kept)
        self._render_all()
        self._update_count()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closed.emit()
        super().closeEvent(event)
