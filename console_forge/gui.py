"""ConsoleForge main window: dark theme, generate tab, VRAM bar and tabs."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

from console_forge.config import Settings, load_settings
from console_forge.engine import JobConfig, JobResult
from console_forge.gui_tabs import PipelineWorker, ToolActionWorker, ToolsTab
from console_forge.theme import apply_dark_theme, make_card
from console_forge.tools_manager import get_gpu_vram, reload_polystrata, unload_polystrata

REF_KEYS = ("front", "back", "left", "right", "top")
REF_LABELS = {"front": "Front", "back": "Back", "left": "Left", "right": "Right", "top": "Top"}
THUMB = 56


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

    def _references_box(self) -> QFrame:
        card, grid = make_card("References")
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
        return card

    def _parameters_box(self) -> QFrame:
        card, grid = make_card("Parameters")
        form = QFormLayout()
        grid.addLayout(form)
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
        self.target_tris.setValue(int(getattr(cfg, "target_tris", 25000) or 25000))
        self.max_tex = QComboBox()
        self.max_tex.addItems(["512", "1024", "2048"])
        self.max_tex.setCurrentText(str(getattr(cfg, "max_tex", "1024") or "1024"))
        self.max_tex.setToolTip("Embedded texture resolution (1024 recommended for crisp speaker grilles, labels, and logos)")
        self.bake_normal_map = QCheckBox("Bake high-to-low normal map (35° hard edges)")
        self.bake_normal_map.setChecked(bool(getattr(cfg, "bake_normal_map", True)))
        self.bake_normal_map.setToolTip("Bakes micro-relief from the 660K raw mesh onto the decimated mesh and splits normals at 35° for crisp retro plastic edges")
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
        self.metallic = QDoubleSpinBox()
        self.metallic.setRange(0.00, 1.00)
        self.metallic.setDecimals(2)
        self.metallic.setSingleStep(0.05)
        self.metallic.setValue(float(getattr(cfg, "metallic", 0.00) or 0.00))
        self.metallic_slider = QSlider(Qt.Horizontal)
        self.metallic_slider.setRange(0, 100)
        self.metallic_slider.setValue(int(round(self.metallic.value() * 100)))
        self.metallic_slider.setToolTip("glTF PBR Metallic Factor (0.0 = plastic/dielectric with full diffuse lighting; 1.0 = bare metal, IBL reflections only — looks very dark on plastics)")
        self.metallic.setToolTip(self.metallic_slider.toolTip())
        self.roughness = QDoubleSpinBox()
        self.roughness.setRange(0.05, 1.00)
        self.roughness.setDecimals(2)
        self.roughness.setSingleStep(0.05)
        self.roughness.setValue(float(getattr(cfg, "roughness", 0.48) or 0.48))
        self.roughness_slider = QSlider(Qt.Horizontal)
        self.roughness_slider.setRange(5, 100)
        self.roughness_slider.setValue(int(round(self.roughness.value() * 100)))
        self.roughness_slider.setToolTip("glTF PBR Roughness Factor (0.05 = glossy piano black; 0.45–0.55 = satin retro console plastic; 0.90+ = chalky matte)")
        self.roughness.setToolTip(self.roughness_slider.toolTip())
        self._wire_slider(self.metallic, self.metallic_slider)
        self._wire_slider(self.roughness, self.roughness_slider)
        self.skip_shape = QCheckBox("Skip shape refinement")
        self.skip_shape.setChecked(bool(getattr(cfg, "skip_shape", False)))
        self.output_dir = QLineEdit(str(getattr(cfg, "output_dir", "outputs") or "outputs"))
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_dir, 1)
        out_row.addWidget(self._btn("Browse", self.browse_output))
        self.import_phobos = QCheckBox("Import to Phobos")
        self.import_phobos.setChecked(bool(getattr(cfg, "import_to_phobos", False)))
        self.credit = QLineEdit(str(getattr(cfg, "credit", "") or ""))
        metallic_row = QHBoxLayout()
        metallic_row.addWidget(self.metallic_slider, 1)
        metallic_row.addWidget(self.metallic)
        roughness_row = QHBoxLayout()
        roughness_row.addWidget(self.roughness_slider, 1)
        roughness_row.addWidget(self.roughness)
        for label, w in (
            ("Console ID", self.console_id), ("Width (m)", self.width),
            ("Center Mode", self.center_mode), ("Target Tris", self.target_tris),
            ("Max Texture", self.max_tex), ("", self.bake_normal_map),
            ("Steps", self.steps), ("Guidance", self.guidance),
            ("Skip Delight", self.skip_delight), ("Sharpen", self.sharpen),
            ("Metallic", metallic_row), ("Roughness", roughness_row),
            ("Skip Shape", self.skip_shape), ("Output Dir", out_row),
            ("", self.import_phobos), ("Credit", self.credit),
        ):
            form.addRow(label, w)
        return card

    def _action_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.generate_btn = self._btn("Generate 3D Console", self.generate)
        self.generate_btn.setObjectName("primaryBtn")
        self.cancel_btn = self._btn("Cancel", self.cancel)
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 5)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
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
        box, lay = make_card("Contact Sheet Preview")
        self.preview = QLabel("No preview yet")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(240)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._preview_pm: QPixmap | None = None
        self.preview.setStyleSheet("background:#12141C;border:1px solid #2C3242;border-radius:6px;color:#7C8496;")
        lay.addWidget(self.preview, 1)
        lay.addWidget(self._btn("Open Output Folder", self.open_output))
        log_box, log_lay = make_card("Live Log")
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

    def _wire_slider(self, spin: QDoubleSpinBox, slider: QSlider) -> None:
        """Keep a QDoubleSpinBox (0.0-1.0) and a QSlider (0-100) in sync."""
        def on_spin(value: float) -> None:
            slider.blockSignals(True)
            slider.setValue(int(round(value * 100)))
            slider.blockSignals(False)

        def on_slider(value: int) -> None:
            spin.blockSignals(True)
            spin.setValue(value / 100.0)
            spin.blockSignals(False)

        spin.valueChanged.connect(on_spin)
        slider.valueChanged.connect(on_slider)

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
        return JobConfig(
            name=self.console_id.text().strip() or "console",
            front=self.ref_edits["front"].text().strip(),
            back=self.ref_edits["back"].text().strip(),
            left=self.ref_edits["left"].text().strip(),
            top=self.ref_edits["top"].text().strip(),
            right=self.ref_edits["right"].text().strip(),
            width=self.width.value(),
            center_mode=self.center_mode.currentText(),
            target_tris=self.target_tris.value(),
            max_tex=int(self.max_tex.currentText()),
            bake_normal_map=self.bake_normal_map.isChecked(),
            steps=self.steps.value(),
            guidance_scale=self.guidance.value(),
            skip_delight=self.skip_delight.isChecked(),
            sharpen=self.sharpen.value(),
            metallic=self.metallic.value(),
            roughness=self.roughness.value(),
            skip_shape=self.skip_shape.isChecked(),
            out_dir=self.output_dir.text().strip(),
            import_phobos=self.import_phobos.isChecked(),
            credit=self.credit.text().strip() or JobConfig.credit,
        )

    def generate(self) -> None:
        if self.worker is not None:
            return
        job = self.job_config()
        self.progress.setValue(0)
        self.stage_label.setText("Starting...")
        self.generate_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.log(f"Queued job: {job.name}")
        worker = PipelineWorker(job, self.cfg)
        worker.log_line.connect(self.log)
        worker.stage_changed.connect(self._on_stage)
        worker.finished_result.connect(self._on_result)
        worker.finished.connect(self._on_finished)
        self.worker = worker
        worker.start()

    def _on_stage(self, idx: int, total: int, label: str) -> None:
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(idx)
        self.stage_label.setText(f"[{idx}/{total}] {label}")

    def _on_result(self, res: JobResult | None) -> None:
        if res is None:
            return
        self.log("Done: " + (res.painted_glb if res.ok else "failed"))
        sheet = getattr(res, "contact_sheet", None)
        if sheet and Path(sheet).is_file():
            pm = QPixmap(str(sheet))
            if not pm.isNull():
                self._preview_pm = pm
                self._fit_preview()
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

    def _fit_preview(self) -> None:
        if self._preview_pm is not None and not self._preview_pm.isNull():
            rect = self.preview.contentsRect().size()
            if rect.width() > 4 and rect.height() > 4:
                self.preview.setPixmap(self._preview_pm.scaled(
                    rect, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event) -> None:  # keep preview fitted
        super().resizeEvent(event)
        self._fit_preview()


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
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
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
        lay.addWidget(self._status_bar())
        self.setCentralWidget(root)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_vram)
        self.timer.start(5000)
        self.refresh_vram()

    def _top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("headerBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(10)
        title = QLabel("ConsoleForge")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #E6EAF5;")
        lay.addWidget(title)
        subtitle = QLabel("v0.1.0")
        subtitle.setStyleSheet("font-size: 11px; color: #8E97B2;")
        lay.addWidget(subtitle)
        lay.addStretch(1)
        for text, slot in (("Refresh VRAM", self.refresh_vram),
                           ("Unload PolyStrata",
                            lambda _checked=False: self.run_tool(
                                lambda on_log=None: unload_polystrata(self.cfg.polystrata_url, on_log=on_log),
                                "Unload PolyStrata")),
                           ("Reload PolyStrata",
                            lambda _checked=False: self.run_tool(
                                lambda on_log=None: reload_polystrata(self.cfg.polystrata_url, on_log=on_log),
                                "Reload PolyStrata"))):
            lay.addWidget(self._btn(text, slot))
        self.vram_label = QLabel("GPU: -- / -- MiB free")
        self.vram_label.setObjectName("vramPill")
        lay.addWidget(self.vram_label)
        return bar

    def _status_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(28)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(0)
        status = QLabel("● Ready  |  Hunyuan3D-2mv + Paint + Blender")
        status.setStyleSheet("font-size: 11px; color: #8E97B2;")
        lay.addWidget(status)
        lay.addStretch(1)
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
        worker = ToolActionWorker(func)
        worker.log_line.connect(lambda msg, n=name: self.generate_tab.log(f"[{n}] {msg}"))
        worker.finished_ok.connect(lambda ok, msg, n=name: (self.generate_tab.log(f"[{n}] {'OK' if ok else 'FAILED'}: {msg}"),
                                                            self.refresh_vram()))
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
