"""GUI tabs and background workers for Console Forge."""

from __future__ import annotations

import shutil
import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .config import Settings, save_settings
from .engine import JobConfig, JobResult, run_pipeline
from .theme import make_card
from .tools_manager import (
    check_updates,
    download_or_update_models,
    inspect_status,
    install_or_upgrade_tools,
)


class PipelineWorker(QThread):
    """Runs the generation pipeline off the UI thread."""

    log_line = Signal(str)
    stage_changed = Signal(int, int, str)
    finished_result = Signal(object)

    def __init__(self, job: JobConfig, cfg: Settings) -> None:
        super().__init__()
        self.job = job
        self.cfg = cfg
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        """Ask the running pipeline to stop at the next checkpoint."""
        self.cancel_event.set()

    def run(self) -> None:
        result: JobResult | None = None
        try:
            result = run_pipeline(
                self.job,
                self.cfg,
                on_log=self.log_line.emit,
                on_stage=self.stage_changed.emit,
                cancel_event=self.cancel_event,
            )
        except Exception as exc:
            self.log_line.emit(f"ERROR: {exc}")
        self.finished_result.emit(result)


class ToolActionWorker(QThread):
    """Runs a tools_manager action that reports progress via a log callback."""

    log_line = Signal(str)
    finished_ok = Signal(bool, str)

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            outcome = self.fn(self.log_line.emit)
        except Exception as exc:
            self.finished_ok.emit(False, f"{getattr(self.fn, '__name__', 'action')}: {exc}")
            return
        if isinstance(outcome, (tuple, list)):
            ok = bool(outcome[0])
            msg = str(outcome[1]) if len(outcome) > 1 else ""
        else:
            ok, msg = bool(outcome), ""
        self.finished_ok.emit(ok, msg)


class ToolsTab(QWidget):
    """Paths/settings, component status table and maintenance actions."""

    settings_changed = Signal(object)

    def __init__(self, cfg: Settings) -> None:
        super().__init__()
        self.cfg = cfg
        self.worker: ToolActionWorker | None = None

        root = QVBoxLayout(self)
        root.addWidget(self._build_settings_group())
        root.addWidget(self._build_status_group())
        root.addLayout(self._build_actions_row())
        root.addWidget(self._build_log_view())
        self.refresh_status()

    # ------------------------------------------------------------- builders
    def _build_settings_group(self) -> QFrame:
        card, card_layout = make_card("Paths & Settings")
        form = QFormLayout()
        card_layout.addLayout(form)

        self.data_dir_edit = QLineEdit(self.cfg.data_dir)
        form.addRow("Data Directory:", self._row(self.data_dir_edit, self._button("Browse...", self._browse_data_dir)))

        self.blender_edit = QLineEdit(self.cfg.blender_path)
        form.addRow(
            "Blender:",
            self._row(
                self.blender_edit,
                self._button("Browse...", self._browse_blender),
                self._button("Auto-Detect", self._detect_blender),
            ),
        )

        self.polystrata_edit = QLineEdit(self.cfg.polystrata_url)
        form.addRow("PolyStrata URL:", self.polystrata_edit)

        self.phobos_edit = QLineEdit(self.cfg.phobos_repo)
        form.addRow("Phobos Repo:", self._row(self.phobos_edit, self._button("Browse...", self._browse_phobos)))

        save_btn = self._button("Save Settings", self._save_settings)
        save_btn.setObjectName("primaryBtn")
        form.addRow("", save_btn)
        return card

    def _build_status_group(self) -> QFrame:
        card, card_layout = make_card("Components")
        self.status_table = QTableWidget(0, 3)
        self.status_table.setHorizontalHeaderLabels(["Component", "Status", "Details"])
        self.status_table.setShowGrid(False)
        self.status_table.setAlternatingRowColors(True)
        self.status_table.verticalHeader().setDefaultSectionSize(34)
        self.status_table.verticalHeader().setVisible(False)
        self.status_table.setFocusPolicy(Qt.NoFocus)
        self.status_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.status_table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = self.status_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        card_layout.addWidget(self.status_table)
        return card

    def _build_actions_row(self) -> QHBoxLayout:
        self.btn_refresh = self._button("Refresh Status", self.refresh_status)
        self.btn_check = self._button("Check Updates", lambda: self._run_action(self._check_updates))
        self.btn_install = self._button("Install / Repair Tools", lambda: self._run_action(self._install))
        self.btn_upgrade = self._button("Upgrade Tools", lambda: self._run_action(self._upgrade))
        self.btn_models = self._button("Download / Update Models", lambda: self._run_action(self._models))
        row = QHBoxLayout()
        for btn in (self.btn_refresh, self.btn_check, self.btn_install, self.btn_upgrade, self.btn_models):
            row.addWidget(btn)
        row.addStretch(1)
        return row

    def _build_log_view(self) -> QPlainTextEdit:
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("monospace"))
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFixedHeight(160)
        return self.log_view

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _button(text: str, handler) -> QPushButton:
        btn = QPushButton(text)
        btn.clicked.connect(handler)
        return btn

    def _row(self, edit: QLineEdit, *buttons: QPushButton) -> QWidget:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        for btn in buttons:
            layout.addWidget(btn)
        return holder

    def _log(self, line: str) -> None:
        self.log_view.appendPlainText(str(line))

    # --------------------------------------------------------------- browse
    def _browse_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose Data Directory", self.cfg.data_dir)
        if path:
            self.data_dir_edit.setText(path)

    def _browse_blender(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose Blender Executable", self.cfg.blender_path)
        if path:
            self.blender_edit.setText(path)

    def _detect_blender(self) -> None:
        found = shutil.which("blender")
        if found:
            self.blender_edit.setText(found)
            self._log(f"Detected Blender at {found}")
        else:
            QMessageBox.information(self, "Blender", "No 'blender' executable found on PATH.")

    def _browse_phobos(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose Phobos Repo", self.cfg.phobos_repo)
        if path:
            self.phobos_edit.setText(path)

    def _save_settings(self) -> None:
        self.cfg.data_dir = self.data_dir_edit.text().strip()
        self.cfg.blender_path = self.blender_edit.text().strip()
        self.cfg.polystrata_url = self.polystrata_edit.text().strip()
        self.cfg.phobos_repo = self.phobos_edit.text().strip()
        try:
            save_settings(self.cfg)
        except Exception as exc:
            self._log(f"ERROR saving settings: {exc}")
            QMessageBox.warning(self, "Settings", f"Could not save settings:\n{exc}")
            return
        self._log("Settings saved.")
        self.settings_changed.emit(self.cfg)
        self.refresh_status()

    # --------------------------------------------------------------- status
    def refresh_status(self) -> None:
        try:
            status = inspect_status(self.cfg) or {}
        except Exception as exc:
            self._log(f"ERROR inspecting status: {exc}")
            return
        rows = [
            ("Blender", status.get("blender")),
            ("uv", status.get("uv")),
            ("Hunyuan3D-2 Repo", status.get("hunyuan_repo")),
            ("Python Env (Torch/Rasterizer/xatlas)", status.get("python_env")),
            ("Shape Weights", status.get("shape_weights")),
            ("Paint Weights", status.get("paint_weights")),
            ("GPU", status.get("gpu")),
            ("PolyStrata", status.get("polystrata")),
        ]
        self.status_table.setRowCount(len(rows))
        for r, (name, entry) in enumerate(rows):
            ok, detail = self._unpack(entry)
            state = QTableWidgetItem("● OK" if ok else "● Missing")
            state.setForeground(QColor("#A6E3A1") if ok else QColor("#F37D8B"))
            self.status_table.setItem(r, 0, QTableWidgetItem(name))
            self.status_table.setItem(r, 1, state)
            self.status_table.setItem(r, 2, QTableWidgetItem(str(detail)))

    @staticmethod
    def _unpack(entry):
        if entry is None:
            return False, ""
        if isinstance(entry, (tuple, list)):
            return bool(entry[0]), (entry[1] if len(entry) > 1 else "")
        if isinstance(entry, dict):
            ok = bool(entry.get("ok") or entry.get("available") or entry.get("reachable"))
            if "free_mib" in entry:
                detail = (
                    f"{entry.get('name', 'GPU')} — {entry.get('free_mib', 0)} / {entry.get('total_mib', 0)} MiB free"
                    if ok
                    else "No CUDA GPU detected"
                )
            elif "reachable" in entry:
                detail = (
                    f"Reachable ({len(entry.get('models') or [])} models)"
                    if ok
                    else str(entry.get("error") or "Unreachable")
                )
            elif "has_torch" in entry:
                detail = (
                    f"{entry.get('path', '')} "
                    f"(torch={entry.get('has_torch')}, rasterizer={entry.get('has_rasterizer')}, xatlas={entry.get('has_xatlas')})"
                )
            elif "commit" in entry:
                detail = f"commit {entry['commit']} ({entry.get('path', '')})"
            elif "version" in entry:
                detail = f"{entry['version']} ({entry.get('path', '')})"
            elif "path" in entry:
                detail = str(entry["path"])
            else:
                detail = str(entry.get("detail", entry))
            return ok, detail
        return True, str(entry)

    # -------------------------------------------------------------- actions
    def _check_updates(self, on_log):
        return check_updates(self.cfg, on_log=on_log)

    def _install(self, on_log):
        return install_or_upgrade_tools(self.cfg, upgrade=False, on_log=on_log)

    def _upgrade(self, on_log):
        return install_or_upgrade_tools(self.cfg, upgrade=True, on_log=on_log)

    def _models(self, on_log):
        return download_or_update_models(self.cfg, which="all", on_log=on_log)

    def _run_action(self, fn) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.log_view.clear()
        self._set_actions_enabled(False)
        self._log(f"Running {getattr(fn, '__name__', 'action')} ...")
        worker = ToolActionWorker(fn)
        worker.log_line.connect(self._log)
        worker.finished_ok.connect(self._action_finished)
        self.worker = worker
        worker.start()

    def _action_finished(self, ok: bool, msg: str) -> None:
        self._set_actions_enabled(True)
        self._log(("Done: " if ok else "Failed: ") + (msg or ("ok" if ok else "error")))
        self.refresh_status()

    def _set_actions_enabled(self, enabled: bool) -> None:
        for btn in (self.btn_refresh, self.btn_check, self.btn_install, self.btn_upgrade, self.btn_models):
            btn.setEnabled(enabled)
