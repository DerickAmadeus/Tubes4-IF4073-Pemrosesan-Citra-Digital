"""Tema gelap GUI."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette

BG = "#0f1218"
SURFACE = "#151a22"
CARD = "#1a2029"
CARD_HOVER = "#212835"
BORDER = "#2a3240"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#7c83ff"
GOOD = "#3fb950"
BAD = "#f85149"
RED_SUIT = "#ff7b72"
METHOD_COLORS = {"classic": "#f5a524", "yolo": "#22d3ee"}

QSS = f"""
#sidebar {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
#brandTitle {{ font-size: 16pt; font-weight: 700; }}
#brandSub {{ color: {MUTED}; font-size: 9pt; }}
#section {{ color: {MUTED}; font-size: 8pt; font-weight: 700; padding-top: 10px; }}
#topTitle {{ font-size: 13pt; font-weight: 700; }}
#panelTitle {{ font-size: 11pt; font-weight: 700; }}
#muted {{ color: {MUTED}; }}
#hint {{ color: {MUTED}; font-size: 9pt; }}
#badge {{ background: {CARD_HOVER}; border-radius: 10px; padding: 2px 10px; color: {MUTED}; font-size: 9pt; }}
#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; }}

QPushButton {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 12px;
}}
QPushButton:hover {{ background: {CARD_HOVER}; border-color: #3a4456; }}
QPushButton:pressed {{ background: #262e3c; }}
QPushButton:disabled {{ color: #4f5765; border-color: #222935; }}
QPushButton[seg="true"] {{ padding: 7px 4px; }}
QPushButton[seg="true"]:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton[task="true"] {{ text-align: left; padding: 11px 12px; font-size: 10.5pt; }}
QPushButton[task="true"]:checked {{ background: #262a52; border-color: {ACCENT}; font-weight: 600; }}
#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
#primary:hover {{ background: #9097ff; border-color: #9097ff; }}
#danger {{ background: #3b1e23; border-color: {BAD}; color: #ffb4ae; font-weight: 600; }}
#danger:hover {{ background: #4a232a; }}
#nav {{ padding: 6px 0; min-width: 36px; }}

QProgressBar {{ background: {CARD_HOVER}; border: none; border-radius: 4px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QComboBox {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px; }}
QComboBox:hover {{ border-color: #3a4456; }}
QComboBox:disabled {{ color: #4f5765; }}
QComboBox QAbstractItemView {{
    background: {CARD}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; outline: none;
}}
QSplitter::handle {{ background: transparent; }}
QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; }}
QStatusBar, QStatusBar QLabel {{ color: {MUTED}; }}
QStatusBar::item {{ border: none; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2f3846; border-radius: 3px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QToolTip {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}
"""


def apply(app):
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(["Segoe UI", "Inter", "Helvetica Neue", "Arial"])
    font.setPointSize(10)
    app.setFont(font)

    pal = QPalette()
    R = QPalette.ColorRole
    for role, color in [
        (R.Window, BG), (R.WindowText, TEXT), (R.Base, CARD), (R.AlternateBase, SURFACE),
        (R.Text, TEXT), (R.Button, CARD), (R.ButtonText, TEXT), (R.ToolTipBase, CARD),
        (R.ToolTipText, TEXT), (R.Highlight, ACCENT), (R.HighlightedText, "#ffffff"),
        (R.PlaceholderText, MUTED), (R.Link, ACCENT),
    ]:
        pal.setColor(role, QColor(color))
    for role in (R.WindowText, R.Text, R.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor("#4f5765"))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    try:  # title bar gelap (Qt >= 6.8)
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    except AttributeError:
        pass
