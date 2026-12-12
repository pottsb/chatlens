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

COMMON = {"ru", "zh", "ja", "ko", "es", "pt", "de", "fr", "pl", "tr", "uk"}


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

        self.store = store
        self.target = argos_code(target)
        self.setWindowTitle("Offline translation models")
        self.resize(420, 560)
        self._thread: Optional[QThread] = None
        self._job: Optional[_Job] = None

        self.info = QLabel("Loading the list of languages…")
        self.info.setWordWrap(True)
        self.list = QListWidget()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.download_btn = QPushButton("Download selected")
        self.download_btn.setEnabled(False)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(self.download_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        self.download_btn.clicked.connect(self._download)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.status)
        layout.addWidget(buttons)

        self._start(lambda job: self.store.index.packages(), self._on_index)

    # ---- background work -------------------------------------------------
    def _start(self, fn, on_done) -> None:
        self._thread = QThread(self)
        self._job = _Job(fn)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.progress.connect(self.status.setText)
        self._job.done.connect(on_done)
        self._job.done.connect(lambda *_: self._thread.quit())
        self._thread.start()

    def _busy(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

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
            "Tick the languages you expect to see in chat. Each model is about 100–170 MB and is "
            "downloaded once. Languages you don't download here are fetched automatically the first "
            "time they appear.")
        for name, pkgs in route_pkgs:
            installed = all(self.store.is_installed(p) for p in pkgs)
            item = QListWidgetItem(name + ("  — installed" if installed else ""))
            item.setData(Qt.ItemDataRole.UserRole, pkgs)
            if installed:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Checked)
            else:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if pkgs[0].from_code in COMMON else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.download_btn.setEnabled(True)

    def _packages_for_target(self):
        out = []
        seen = set()
        for (src, tgt), pkg in sorted(self.store.index.packages().items(), key=lambda kv: kv[1].from_name):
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
        todo = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled and item.checkState() == Qt.CheckState.Checked:
                for p in item.data(Qt.ItemDataRole.UserRole):
                    if not self.store.is_installed(p) and p not in todo:
                        todo.append(p)
        if not todo:
            self.status.setText("Nothing to download.")
            return
        self.download_btn.setEnabled(False)
        self.list.setEnabled(False)

        def work(job: _Job):
            for n, pkg in enumerate(todo, 1):
                self.store.install(pkg, lambda m, n=n: job.progress.emit(f"[{n}/{len(todo)}] {m}"),
                                   cancelled=lambda: job.cancel_requested)
            return len(todo)

        self._start(work, self._on_downloaded)

    def _on_downloaded(self, count, error: str) -> None:
        self.status.setText(f"Stopped: {error}" if error else f"Done. {count} model(s) installed.")
        self.list.clear()
        self.list.setEnabled(True)
        self._on_index(None, "")

    def reject(self) -> None:
        if self._busy():
            if self._job is not None:
                self._job.cancel_requested = True
            self.status.setText("Cancelling…")
            self._thread.wait(15000)
        super().reject()
