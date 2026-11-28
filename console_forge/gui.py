"""ConsoleForge main window: dark theme, generate tab, VRAM bar and tabs."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

from console_forge.config import Settings, load_settings
from console_forge.engine import JobConfig, JobResult
from console_forge.gui_tabs import PipelineWorker, ToolActionWorker, ToolsTab
from console_forge.tools_manager import get_gpu_vram, reload_polystrata, unload_polystrata

REF_KEYS = ("front", "back", "left", "right", "top")
REF_LABELS = {"front": "Front", "back": "Back", "left": "Left", "right": "Right", "top": "Top"}
THUMB = 56


def apply_dark_theme(app: QApplication) -> QApplication:
    """Fusion style + dark slate palette."""
    app.setStyle("Fusion")
    win, base, text, accent = QColor("#161820"), QColor("#1E222E"), QColor("#EAECEF"), QColor("#4A9EFF")
    pal = QPalette()
    pal.setColor(QPalette.Window, win)
    pal.setColor(QPalette.WindowText, text)
    pal.setColor(QPalette.Base, base)
    pal.setColor(QPalette.AlternateBase, QColor("#232838"))
    pal.setColor(QPalette.ToolTipBase, base)
    pal.setColor(QPalette.ToolTipText, text)
    pal.setColor(QPalette.Text, text)
    pal.setColor(QPalette.Button, QColor("#232838"))
    pal.setColor(QPalette.ButtonText, text)
    pal.setColor(QPalette.BrightText, QColor("#FF6B6B"))
    pal.setColor(QPalette.Link, accent)
    pal.setColor(QPalette.Highlight, accent)
    pal.setColor(QPalette.HighlightedText, QColor("#0B0D12"))
    pal.setColor(QPalette.PlaceholderText, QColor("#7C8496"))
    dim = QColor("#6A7284")
    dim.setAlpha(150)
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, dim)
    app.setPalette(pal)
    app.setStyleSheet(
        "QGroupBox{border:1px solid #2C3242;border-radius:6px;margin-top:10px;padding:6px;font-weight:600}"
        "QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px;color:#4A9EFF}"
        "QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QPlainTextEdit{background:#1E222E;"
        "border:1px solid #2C3242;border-radius:4px;padding:3px;selection-background-color:#4A9EFF}"
        "QPushButton{background:#232838;border:1px solid #2C3242;border-radius:4px;padding:5px 10px}"
        "QPushButton:hover{border-color:#4A9EFF}QPushButton:disabled{color:#6A7284}"
        "QProgressBar{border:1px solid #2C3242;border-radius:4px;text-align:center;background:#1E222E}"
        "QProgressBar::chunk{background:#4A9EFF;border-radius:3px}"
        "QTabBar::tab{background:#1B1F2A;padding:6px 14px;border:1px solid #2C3242}"
        "QTabBar::tab:selected{background:#1E222E;color:#4A9EFF}"
    )
    return app


class GenerateTab(QWidget):
    """Reference picker, parameters, progress and live log."""

    def __init__(self, cfg: Settings | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg or load_settings()
        self.worker: PipelineWorker | None = None
        self.ref_edits: dict[str, QLineEdit] = {}
        self.thumbs: dict[str, QLabel] = {}
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.addWidget(self._build_left(), 3)
        root.addWidget(self._build_right(), 2)

    # ---------------- left column ----------------
    def _build_left(self) -> QScrollArea:
        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.addWidget(self._references_box())
        lay.addWidget(self._parameters_box())
        lay.addLayout(self._action_row())
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setMinimumWidth(430)
        return scroll

    def _references_box(self) -> QGroupBox:
        box = QGroupBox("References")
        grid = QVBoxLayout(box)
        bar = QHBoxLayout()
        bar.addWidget(self._btn("Load Folder...", self.load_folder))
        bar.addWidget(self._btn("Mirror Left -> Canonical", self.mirror_left))
        bar.addStretch(1)
        grid.addLayout(bar)
        for key in REF_KEYS:
            row = QHBoxLayout()
            edit = QLineEdit()
            edit.setPlaceholderText(f"{key}.png")
            edit.textChanged.connect(lambda _t, k=key: self._refresh_thumb(k))
            self.ref_edits[key] = edit
            thumb = QLabel()
            thumb.setFixedSize(THUMB, THUMB)
            thumb.setStyleSheet("background:#12141C;border:1px solid #2C3242;border-radius:4px;")
            thumb.setAlignment(Qt.AlignCenter)
            self.thumbs[key] = thumb
            browse = self._btn("Browse", lambda _c=False, k=key: self.browse_ref(k))
            row.addWidget(QLabel(REF_LABELS[key]))
            row.addWidget(edit, 1)
            row.addWidget(browse)
            row.addWidget(thumb)
            grid.addLayout(row)
        return box

    def _parameters_box(self) -> QGroupBox:
        box = QGroupBox("Parameters")
        form = QFormLayout(box)
        cfg = self.cfg
        self.console_id = QLineEdit(str(getattr(cfg, "console_id", "") or ""))
        self.width = QDoubleSpinBox()
        self.width.setRange(0.05, 1.5)
        self.width.setDecimals(3)
        self.width.setSingleStep(0.01)
        self.width.setValue(float(getattr(cfg, "width_m", 0.30) or 0.30))
        self.center_mode = QComboBox()
        self.center_mode.addItems(["bottom", "center"])
        self.center_mode.setCurrentText(str(getattr(cfg, "center_mode", "bottom") or "bottom"))
        self.target_tris = QSpinBox()
        self.target_tris.setRange(500, 500000)
        self.target_tris.setSingleStep(500)
        self.target_tris.setValue(int(getattr(cfg, "target_tris", 12500) or 12500))
        self.steps = QSpinBox()
        self.steps.setRange(1, 120)
        self.steps.setValue(int(getattr(cfg, "steps", 15) or 15))
        self.guidance = QDoubleSpinBox()
        self.guidance.setRange(0.0, 30.0)
        self.guidance.setSingleStep(0.5)
        self.guidance.setValue(float(getattr(cfg, "guidance", 6.0) or 6.0))
        self.skip_delight = QCheckBox("Skip delight pass")
        self.skip_delight.setChecked(bool(getattr(cfg, "skip_delight", False)))
        self.sharpen = QDoubleSpinBox()
        self.sharpen.setRange(0.0, 4.0)
        self.sharpen.setSingleStep(0.05)
        self.sharpen.setValue(float(getattr(cfg, "sharpen", 1.15) or 1.15))
        self.skip_shape = QCheckBox("Skip shape refinement")
        self.skip_shape.setChecked(bool(getattr(cfg, "skip_shape", False)))
        self.output_dir = QLineEdit(str(getattr(cfg, "output_dir", "outputs") or "outputs"))
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_dir, 1)
        out_row.addWidget(self._btn("Browse", self.browse_output))
        self.import_phobos = QCheckBox("Import to Phobos")
        self.import_phobos.setChecked(bool(getattr(cfg, "import_to_phobos", False)))
        self.credit = QLineEdit(str(getattr(cfg, "credit", "") or ""))
        for label, w in (
            ("Console ID", self.console_id), ("Width (m)", self.width),
            ("Center Mode", self.center_mode), ("Target Tris", self.target_tris),
            ("Steps", self.steps), ("Guidance", self.guidance),
            ("Skip Delight", self.skip_delight), ("Sharpen", self.sharpen),
            ("Skip Shape", self.skip_shape), ("Output Dir", out_row),
            ("", self.import_phobos), ("Credit", self.credit),
        ):
            form.addRow(label, w)
        return box

    def _action_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.generate_btn = self._btn("Generate 3D Console", self.generate)
        self.generate_btn.setStyleSheet("font-weight:700;")
        self.cancel_btn = self._btn("Cancel", self.cancel)
        self.cancel_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 5)
        self.progress.setValue(0)
        self.stage_label = QLabel("Idle")
        self.stage_label.setMinimumWidth(140)
        row.addWidget(self.generate_btn)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.stage_label)
        return row

    # ---------------- right column ----------------
    def _build_right(self) -> QSplitter:
        split = QSplitter(Qt.Vertical)
        box = QGroupBox("Contact Sheet Preview")
        lay = QVBoxLayout(box)
        self.preview = QLabel("No preview yet")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(240)
        self.preview.setStyleSheet("background:#12141C;border:1px solid #2C3242;border-radius:6px;color:#7C8496;")
        lay.addWidget(self.preview, 1)
        lay.addWidget(self._btn("Open Output Folder", self.open_output))
        log_box = QGroupBox("Live Log")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        font = QFont("DejaVu Sans Mono")
        font.setStyleHint(QFont.Monospace)
        font.setPointSize(9)
        self.log_view.setFont(font)
        self.log_view.setMaximumBlockCount(4000)
        log_lay.addWidget(self.log_view)
        split.addWidget(box)
        split.addWidget(log_box)
        split.setSizes([520, 300])
        return split

    # ---------------- helpers ----------------
    def _btn(self, text: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        return btn

    def log(self, msg: str) -> None:
        self.log_view.appendPlainText(str(msg))

    def set_settings(self, cfg: Settings) -> None:
        self.cfg = cfg

    def _refresh_thumb(self, key: str) -> None:
        path = self.ref_edits[key].text().strip()
        label = self.thumbs[key]
        if path and Path(path).is_file():
            pm = QPixmap(path)
            if not pm.isNull():
                label.setPixmap(pm.scaled(THUMB, THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                return
        label.clear()

    def browse_ref(self, key: str) -> None:
        start = Path(self.ref_edits[key].text()).parent
        path, _ = QFileDialog.getOpenFileName(self, f"Select {REF_LABELS[key]} reference",
                                              str(start if start.exists() else Path.cwd()),
                                              "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.ref_edits[key].setText(path)

    def browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Output Directory", str(Path.cwd()))
        if path:
            self.output_dir.setText(path)

    def load_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Reference Folder", str(Path.cwd()))
        if not folder:
            return
        root = Path(folder)
        found = 0
        for key in REF_KEYS:
            cand = [root / f"{key}.png"]
            if key == "left":
                cand = [root / "left_canonical.png", root / "left.png"]
            for path in cand:
                if path.is_file():
                    self.ref_edits[key].setText(str(path))
                    found += 1
                    break
        if not self.console_id.text().strip():
            self.console_id.setText(root.name)
        self.log(f"Loaded {found}/{len(REF_KEYS)} references from {folder}")

    def mirror_left(self) -> None:
        src = Path(self.ref_edits["left"].text().strip())
        if not src.is_file():
            self.log("Mirror: pick a Left reference first.")
            return
        dst = src.with_name("left_canonical.png")
        image = QImage(str(src))
        if image.isNull():
            self.log(f"Mirror: cannot read {src}")
            return
        if image.mirrored(True, False).save(str(dst)):
            self.ref_edits["left"].setText(str(dst))
            self.ref_edits["right"].setText(str(src))
            self.log(f"Mirrored {src.name} -> {dst.name}")
        else:
            self.log(f"Mirror: failed to write {dst}")

    def open_output(self) -> None:
        out = Path(self.output_dir.text().strip() or ".")
        out.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out.resolve())))

    # ---------------- run ----------------
    def job_config(self) -> JobConfig:
        values = {
            "console_id": self.console_id.text().strip(),
            "references": {k: self.ref_edits[k].text().strip() for k in REF_KEYS},
            "width_m": self.width.value(),
            "center_mode": self.center_mode.currentText(),
            "target_tris": self.target_tris.value(),
            "steps": self.steps.value(),
            "guidance": self.guidance.value(),
            "skip_delight": self.skip_delight.isChecked(),
            "sharpen": self.sharpen.value(),
            "skip_shape": self.skip_shape.isChecked(),
            "output_dir": self.output_dir.text().strip(),
            "import_to_phobos": self.import_phobos.isChecked(),
            "credit": self.credit.text().strip(),
        }
        try:
            return JobConfig(**values)
        except TypeError:
            job = JobConfig()
            for key, val in values.items():
                if hasattr(job, key):
                    setattr(job, key, val)
            return job

    def generate(self) -> None:
        if self.worker is not None:
            return
        job = self.job_config()
        self.progress.setValue(0)
        self.stage_label.setText("Starting...")
        self.generate_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.log(f"Queued job: {getattr(job, 'console_id', 'console')}")
        worker = PipelineWorker(job, self.cfg)
        for name, slot in (("log", self.log), ("stage", self._on_stage),
                           ("progress", self._on_progress), ("finished_result", self._on_result)):
            signal = getattr(worker, name, None)
            if signal is not None:
                signal.connect(slot)
        worker.finished.connect(self._on_finished)
        self.worker = worker
        worker.start()

    def _on_stage(self, stage, value=None) -> None:
        self.stage_label.setText(str(stage))
        if isinstance(value, int):
            self._on_progress(value)

    def _on_progress(self, value: int) -> None:
        self.progress.setValue(max(0, min(5, int(value))))

    def _on_result(self, res: JobResult) -> None:
        self.log(f"Done: {getattr(res, 'status', 'finished')}")
        sheet = getattr(res, "contact_sheet", None)
        if sheet and Path(sheet).is_file():
            self.preview.setPixmap(QPixmap(str(sheet)).scaled(
                self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        err = getattr(res, "error", None)
        if err:
            self.log(f"Error: {err}")

    def _on_finished(self) -> None:
        self.generate_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.stage_label.setText("Idle")
        self.worker = None

    def cancel(self) -> None:
        if self.worker is not None:
            cancel = getattr(self.worker, "cancel", None)
            if callable(cancel):
                cancel()
            self.log("Cancel requested...")
            self.stage_label.setText("Cancelling...")

    def resizeEvent(self, event) -> None:  # keep preview fitted
        super().resizeEvent(event)
        pm = self.preview.pixmap()
        if pm is not None and not pm.isNull():
            self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MainWindow(QMainWindow):
    """Application shell: VRAM bar + tabs."""

    def __init__(self, cfg: Settings | None = None) -> None:
        super().__init__()
        self.cfg = cfg or load_settings()
        self.setWindowTitle("ConsoleForge — 3D Console Generator")
        self.resize(1200, 820)
        self._actions: list = []
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(8, 8, 8, 0)
        lay.addWidget(self._top_bar())
        self.tabs = QTabWidget()
        self.generate_tab = GenerateTab(self.cfg)
        self.tools_tab = ToolsTab(self.cfg)
        self.tabs.addTab(self.generate_tab, "Generate")
        self.tabs.addTab(self.tools_tab, "Tools")
        changed = getattr(self.tools_tab, "settings_changed", None)
        if changed is not None:
            changed.connect(self._on_settings_changed)
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(root)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_vram)
        self.timer.start(5000)
        self.refresh_vram()

    def _top_bar(self) -> QWidget:
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        self.vram_label = QLabel("GPU: -- / -- MiB free")
        lay.addWidget(self.vram_label)
        lay.addStretch(1)
        for text, slot in (("Refresh VRAM", self.refresh_vram),
                           ("Unload PolyStrata", lambda: self.run_tool(unload_polystrata, "Unload PolyStrata")),
                           ("Reload PolyStrata", lambda: self.run_tool(reload_polystrata, "Reload PolyStrata"))):
            lay.addWidget(self._btn(text, slot))
        return bar

    def _btn(self, text: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        return btn

    def _on_settings_changed(self, cfg=None) -> None:
        self.cfg = cfg if isinstance(cfg, Settings) else load_settings()
        self.generate_tab.set_settings(self.cfg)
        if hasattr(self.tools_tab, "set_settings"):
            self.tools_tab.set_settings(self.cfg)

    def refresh_vram(self) -> None:
        try:
            info = get_gpu_vram()
        except Exception as exc:  # pragma: no cover - environment dependent
            self.vram_label.setText(f"GPU: unavailable ({exc})")
            return
        free = total = None
        if isinstance(info, dict):
            free = info.get("free_mib", info.get("free"))
            total = info.get("total_mib", info.get("total"))
        elif isinstance(info, (tuple, list)) and len(info) >= 2:
            free, total = info[0], info[1]
        if free is None or total is None:
            self.vram_label.setText(f"GPU: {info}")
        else:
            self.vram_label.setText(f"GPU: {int(free)} / {int(total)} MiB free")

    def run_tool(self, func, name: str) -> None:
        worker = None
        for args in ((func, name), (func,), (name,)):
            try:
                worker = ToolActionWorker(*args)
                break
            except TypeError:
                continue
        if worker is None:
            self.generate_tab.log(f"{name}: unable to start worker")
            return
        for attr in ("log", "message"):
            signal = getattr(worker, attr, None)
            if signal is not None:
                signal.connect(lambda msg, n=name: self.generate_tab.log(f"[{n}] {msg}"))
        done = getattr(worker, "finished_action", None) or getattr(worker, "finished_result", None)
        if done is not None:
            done.connect(lambda *a, n=name: self.generate_tab.log(f"[{n}] done"))
        worker.finished.connect(lambda *a, w=worker: self._actions.remove(w) if w in self._actions else None)
        self._actions.append(worker)
        self.generate_tab.log(f"[{name}] running...")
        worker.start()


def launch_gui() -> int:
    """Create the QApplication, apply theming and run the main window."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("ConsoleForge")
    apply_dark_theme(app)
    win = MainWindow(load_settings())
    win.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(launch_gui())
