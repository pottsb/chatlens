"""Dialog to pre-download offline translation models, so a match isn't interrupted by a download."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

APPROX_MB_PER_MODEL = 150  # rough average; real models are about 75–300 MB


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


class ModelsDialog(QDialog):
    def __init__(self, store, target: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from chatlens.local_translate import argos_code

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._closing = False

        self.store = store
        self.target = argos_code(target)
        self.setWindowTitle("Offline translation models")
        self.resize(420, 560)
        self._thread: Optional[QThread] = None
        self._job: Optional[_Job] = None
        self._jobs: list[_Job] = []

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
        self.cancel_btn = QPushButton("Cancel download")
        self.cancel_btn.hide()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(self.download_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self.cancel_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        self.download_btn.clicked.connect(self._download)
        self.cancel_btn.clicked.connect(self._cancel)
        self.list.itemChanged.connect(lambda _item: self._update_summary())

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.summary)
        layout.addWidget(self.status)
        layout.addWidget(buttons)

        self._start(lambda job: self.store.index.packages(), self._on_index)

    # ---- background work -------------------------------------------------
    def _start(self, fn, on_done) -> None:
        # Parented to the dialog (C++ owns it, so dropping Python references never destroys a running
        # thread); the dialog refuses to close until the thread has finished.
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

    def _thread_finished(self, thread: QThread) -> None:
        if thread is not self._thread:
            return  # an earlier job's late notification
        self._thread = None
        self._job = None
        if self._closing:
            super().reject()

    def _busy(self) -> bool:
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
        self.info.setText(
            "Tick the languages you expect to see in chat. Each model is about 75–300 MB and is "
            "downloaded once. Languages you don't download here are fetched automatically the first "
            "time they appear.")
        self.list.blockSignals(True)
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
        self._update_summary()

    def _pending_packages(self) -> list:
        todo = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled and item.checkState() == Qt.CheckState.Checked:
                for p in item.data(Qt.ItemDataRole.UserRole):
                    if not self.store.is_installed(p) and p not in todo:
                        todo.append(p)
        return todo

    def _update_summary(self) -> None:
        selected = sum(1 for i in range(self.list.count())
                       if self.list.item(i).flags() & Qt.ItemFlag.ItemIsEnabled
                       and self.list.item(i).checkState() == Qt.CheckState.Checked)
        models = len(self._pending_packages())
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

    def _download(self) -> None:
        todo = self._pending_packages()
        if not todo:
            self.status.setText("Nothing to download.")
            return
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

    def _on_downloaded(self, count, error: str) -> None:
        self.cancel_btn.hide()
        if self._closing:
            return
        self.status.setText(f"Stopped: {error}" if error else f"Done. {count} model(s) installed.")
        self.list.clear()
        self.list.setEnabled(True)
        self._on_index(None, "")

    def _cancel(self) -> None:
        if self._job is not None:
            self._job.cancel_requested = True
        self.cancel_btn.setEnabled(False)
        self.status.setText("Cancelling…")

    def reject(self) -> None:
        """Close without blocking the GUI: a running job is asked to stop and the dialog closes when it does."""
        if not self._busy():
            super().reject()
            return
        self._closing = True
        self._cancel()
        self.download_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.list.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self._busy():
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
