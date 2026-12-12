"""Offline language-pack picker, used by the models dialog and the first-run setup wizard."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

APPROX_MB_PER_MODEL = 150  # rough average; real models are about 75–300 MB

DEFAULT_INFO = ("Tick the languages you expect to see in chat. Each pack is about 75–300 MB and is "
                "downloaded once. Languages you skip are fetched automatically the first time they "
                "appear (translation pauses while that happens).")


class _Job(QObject):
    """Runs a callable in a QThread, reporting progress text."""

    progress = Signal(str)
    done = Signal(object, str)  # result, error message ("" on success)

    def __init__(self, fn: Callable[["_Job"], object]) -> None:
        super().__init__()
        self.fn = fn
        self.cancel_requested = False

    def run(self) -> None:
        try:
            self.done.emit(self.fn(self), "")
        except Exception as exc:
            self.done.emit(None, str(exc))


class LanguagePackPicker(QWidget):
    """Checklist of offline language packs with background download, progress and cancel."""

    busyChanged = Signal(bool)
    downloadsFinished = Signal(int, str)  # models installed, error ("" on success)

    def __init__(self, store, target: str, parent: Optional[QWidget] = None, info_text: str = DEFAULT_INFO,
                 show_download_button: bool = True) -> None:
        super().__init__(parent)
        from chatlens.local_translate import argos_code

        self.store = store
        self.target = argos_code(target)
        self._info_text = info_text
        self._thread: Optional[QThread] = None
        self._job: Optional[_Job] = None
        self._jobs: list[_Job] = []
        self.loaded = False

        self.info = QLabel("Loading the list of languages…")
        self.info.setTextFormat(Qt.TextFormat.PlainText)  # shows index names / exception text
        self.info.setWordWrap(True)
        self.list = QListWidget()
        self.summary = QLabel("")
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.status = QLabel("")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.download_btn = QPushButton("Download selected")
        self.download_btn.setEnabled(False)
        self.download_btn.setVisible(show_download_button)
        self.cancel_btn = QPushButton("Cancel download")
        self.cancel_btn.hide()
        self.download_btn.clicked.connect(self.download)
        self.cancel_btn.clicked.connect(self.cancel)
        self.list.itemChanged.connect(lambda _item: self._update_summary())

        buttons = QHBoxLayout()
        buttons.addWidget(self.summary, 1)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.download_btn)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.info)
        layout.addWidget(self.list, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.status)

        self._start(lambda job: self.store.index.packages(), self._on_index)

    # ---- background work -------------------------------------------------
    def _start(self, fn, on_done) -> None:
        # Parented to this widget (C++ owns it, so dropping Python references never destroys a running
        # thread); owners refuse to close until busy() is False.
        thread = QThread(self)
        job = _Job(fn)
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.progress.connect(self.status.setText)
        job.done.connect(on_done)
        job.done.connect(thread.quit)
        thread.finished.connect(job.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._thread_finished(thread))
        self._jobs.append(job)  # keep the wrapper alive until Qt deletes the job (deleteLater)
        self._thread, self._job = thread, job
        thread.start()
        self.busyChanged.emit(True)

    def _thread_finished(self, thread: QThread) -> None:
        if thread is not self._thread:
            return  # an earlier job's late notification
        self._thread = None
        self._job = None
        self.busyChanged.emit(False)

    def busy(self) -> bool:
        return self._thread is not None

    # ---- steps --------------------------------------------------------------
    def _on_index(self, _pkgs, error: str) -> None:
        if error:
            self.info.setText(f"Couldn't load the language list: {error}")
            return
        try:
            route_pkgs = self._packages_for_target()
        except Exception as exc:
            self.info.setText(str(exc))
            return
        self.info.setText(self._info_text)
        self.list.blockSignals(True)
        self.list.clear()
        for name, pkgs in route_pkgs:
            installed = all(self.store.is_installed(p) for p in pkgs)
            item = QListWidgetItem(name + ("  — installed" if installed else ""))
            item.setData(Qt.ItemDataRole.UserRole, pkgs)
            if installed:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Checked)
            else:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.download_btn.setEnabled(True)
        self.loaded = True
        self._update_summary()

    def pending_packages(self) -> list:
        todo = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled and item.checkState() == Qt.CheckState.Checked:
                for p in item.data(Qt.ItemDataRole.UserRole):
                    if not self.store.is_installed(p) and p not in todo:
                        todo.append(p)
        return todo

    def set_checked(self, codes: set[str]) -> None:
        """Tick the (not yet installed) languages whose source code is in `codes`."""
        for i in range(self.list.count()):
            item = self.list.item(i)
            pkgs = item.data(Qt.ItemDataRole.UserRole)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled and pkgs and pkgs[0].from_code in codes:
                item.setCheckState(Qt.CheckState.Checked)

    def _update_summary(self) -> None:
        selected = sum(1 for i in range(self.list.count())
                       if self.list.item(i).flags() & Qt.ItemFlag.ItemIsEnabled
                       and self.list.item(i).checkState() == Qt.CheckState.Checked)
        models = len(self.pending_packages())
        if not selected:
            self.summary.setText("Nothing selected.")
        else:
            self.summary.setText(f"{selected} selected ({models} model{'s' if models != 1 else ''}, "
                                 f"approx. {models * APPROX_MB_PER_MODEL:,} MB)")

    def _packages_for_target(self):
        out = []
        seen = set()
        for (src, tgt), _pkg in sorted(self.store.index.packages().items(), key=lambda kv: kv[1].from_name):
            if src == self.target or src in seen or src in ("pb", "zt"):
                continue
            if tgt != "en" and tgt != self.target:
                continue
            try:
                pkgs = self.store.index.route(src, self.target)
            except Exception:
                continue
            seen.add(src)
            out.append((pkgs[0].from_name, pkgs))
        return out

    def download(self) -> bool:
        """Start downloading the ticked packs. Returns False if there was nothing to do."""
        todo = self.pending_packages()
        if not todo:
            self.status.setText("Nothing to download.")
            return False
        self.download_btn.setEnabled(False)
        self.list.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()

        def work(job: _Job):
            for n, pkg in enumerate(todo, 1):
                self.store.install(pkg, lambda m, n=n: job.progress.emit(f"[{n}/{len(todo)}] {m}"),
                                   cancelled=lambda: job.cancel_requested)
            return len(todo)

        self._start(work, self._on_downloaded)
        return True

    def _on_downloaded(self, count, error: str) -> None:
        self.cancel_btn.hide()
        self.status.setText(f"Stopped: {error}" if error else f"Done. {count} language pack(s) installed.")
        self.list.setEnabled(True)
        self._on_index(None, "")
        self.downloadsFinished.emit(count or 0, error)

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel_requested = True
        self.cancel_btn.setEnabled(False)
        self.status.setText("Cancelling…")


class ModelsDialog(QDialog):
    def __init__(self, store, target: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Offline translation models")
        self.resize(440, 580)
        self._closing = False

        self.picker = LanguagePackPicker(store, target, self)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.picker.busyChanged.connect(self._busy_changed)

        layout = QVBoxLayout(self)
        layout.addWidget(self.picker, 1)
        layout.addWidget(buttons)

    # convenience accessors (tests and callers)
    @property
    def info(self) -> QLabel:
        return self.picker.info

    @property
    def list(self) -> QListWidget:
        return self.picker.list

    @property
    def status(self) -> QLabel:
        return self.picker.status

    @property
    def summary(self) -> QLabel:
        return self.picker.summary

    @property
    def download_btn(self) -> QPushButton:
        return self.picker.download_btn

    @property
    def cancel_btn(self) -> QPushButton:
        return self.picker.cancel_btn

    def _busy(self) -> bool:
        return self.picker.busy()

    def _busy_changed(self, busy: bool) -> None:
        if not busy and self._closing:
            super().reject()

    def reject(self) -> None:
        """Close without blocking the GUI: a running job is asked to stop and the dialog closes when it does."""
        if not self._busy():
            super().reject()
            return
        self._closing = True
        self.picker.cancel()
        self.close_btn.setEnabled(False)
        self.picker.download_btn.setEnabled(False)
        self.picker.list.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self._busy():
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
