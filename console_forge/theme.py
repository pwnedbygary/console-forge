"""DiscCompressor Pro dark indigo-slate Qt6 theme."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout

WINDOW = "#11131C"
CARD = "#181B28"
TEXT = "#E6EAF5"
MUTED = "#8E97B2"
ACCENT = "#7DA6FF"
BORDER = "#272C40"
FIELD = "#131622"

_QSS = """
QMainWindow, QWidget { background: #11131C; color: #E6EAF5; font-size: 13px; }
QLabel, QCheckBox { background: transparent; }
QFrame#card { background: #181B28; border: 1px solid #272C40; border-radius: 12px; }
QLabel#sectionTitle { background: transparent; color: #8E97B2; font-size: 11px;
  font-weight: 700; letter-spacing: 0.8px; }
QFrame#headerBar { background: #151824; border-bottom: 1px solid #252A3D; }
QFrame#statusBar { background: #131622; border-top: 1px solid #252A3D; }
QLabel#vramPill { background: #1C2540; color: #7DA6FF; border: 1px solid #2B3B66;
  border-radius: 12px; padding: 4px 12px; font-weight: 600; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
  background: #131622; border: 1px solid #2A3046; border-radius: 8px;
  padding: 5px 8px; color: #E6EAF5; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus { border-color: #7DA6FF; }
QPushButton { background: #1F2436; color: #E6EAF5; border: 1px solid #2E354F;
  border-radius: 8px; padding: 6px 12px; font-weight: 500; }
QPushButton:hover { background: #282F47; border-color: #4A567C; }
QPushButton:disabled { background: #181B28; color: #5C647E; }
QPushButton#primaryBtn { background: #7DA6FF; color: #0D111C; border: none;
  border-radius: 8px; padding: 7px 16px; font-weight: 700; }
QPushButton#primaryBtn:hover { background: #94B7FF; }
QPushButton#primaryBtn:disabled { background: #2B334D; color: #6E7896; }
QPushButton#dangerBtn { background: #F37D8B; color: #1A0D10; border: none;
  border-radius: 8px; padding: 7px 14px; font-weight: 700; }
QPushButton#dangerBtn:hover { background: #F799A4; }
QPushButton#dangerBtn:disabled { background: #2B2228; color: #7C6066; }
QProgressBar { max-height: 8px; border-radius: 4px; background: #131622; border: none; }
QProgressBar::chunk { background: #7DA6FF; border-radius: 4px; }
QTabWidget::pane { border: none; background: transparent; }
QTabBar::tab { background: transparent; color: #8E97B2; padding: 7px 16px;
  border-radius: 8px; margin-right: 4px; font-weight: 600; }
QTabBar::tab:selected { background: #23283D; color: #E6EAF5; border: 1px solid #353D5C; }
QTableWidget { background: #131622; alternate-background-color: #161A28;
  border: 1px solid #272C40; border-radius: 8px; color: #E6EAF5;
  gridline-color: transparent; }
QHeaderView::section { background: #181B28; color: #8E97B2; border: none;
  border-bottom: 1px solid #272C40; padding: 6px 10px; font-size: 11px;
  font-weight: 700; }
QScrollBar:vertical { width: 8px; background: transparent; margin: 0; }
QScrollBar::handle:vertical { background: #272C40; border-radius: 4px; min-height: 24px; }
QScrollBar:horizontal { height: 8px; background: transparent; margin: 0; }
QScrollBar::handle:horizontal { background: #272C40; border-radius: 4px; min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; background: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QAbstractItemView QLineEdit { padding: 0px 4px; border-radius: 2px; }
QFileDialog QTreeView, QFileDialog QListView { background: #131622; color: #E6EAF5; }
"""


def apply_dark_theme(app: QApplication) -> QApplication:
    """Apply the Fusion style, dark indigo-slate palette and QSS to `app`."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(WINDOW))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base, QColor(CARD))
    pal.setColor(QPalette.AlternateBase, QColor("#161A28"))
    pal.setColor(QPalette.ToolTipBase, QColor(CARD))
    pal.setColor(QPalette.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.Text, QColor(TEXT))
    pal.setColor(QPalette.Button, QColor("#1F2436"))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.BrightText, QColor("#F37D8B"))
    pal.setColor(QPalette.Link, QColor(ACCENT))
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("#0D111C"))
    pal.setColor(QPalette.PlaceholderText, QColor(MUTED))
    for role in (QPalette.Light, QPalette.Midlight, QPalette.Dark, QPalette.Mid, QPalette.Shadow):
        pal.setColor(role, QColor(BORDER))
    app.setPalette(pal)
    app.setStyleSheet(_QSS)
    return app


def make_card(title: str) -> tuple[QFrame, QVBoxLayout]:
    """Return a card QFrame plus its layout, pre-filled with an uppercase title label."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 14)
    layout.setSpacing(8)
    label = QLabel(title.upper())
    label.setObjectName("sectionTitle")
    layout.addWidget(label)
    return frame, layout
