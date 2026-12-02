"""Colour themes, fonts and the application style sheet."""
from __future__ import annotations

from importlib import resources

from PySide6.QtGui import QColor, QFont, QFontDatabase

THEMES = {
    # deep graphite with warm paper-white text; amber = positive, teal = negative
    "night": {
        "bg": "#0E1014", "surface": "#14171C", "surface2": "#1A1E25", "raised": "#21262E",
        "line": "#2A3039", "line2": "#363D48", "text": "#ECE7DE", "muted": "#8A919C", "faint": "#5A616C",
        "accent": "#E9B353", "accent_text": "#14110B",
        "pos": "#F0A24A", "neg": "#3FB8C6", "zero": "#232830",
        "wire": "#39404B", "wire_on": "#E9B353",
        "f": "#EC6B6B", "i": "#8DCB7C", "g": "#B79AF2", "o": "#EAC45A",
        "r": "#6EA8F7", "z": "#E98BC2", "h": "#5FB4F2", "c": "#5FB4F2",
        "good": "#8DCB7C", "bad": "#EC6B6B",
        "pixel_on": "#ECE7DE", "pixel_off": "#181B21",
    },
    # warm paper, ink text; same semantic hues, darker for contrast
    "paper": {
        "bg": "#F3EFE6", "surface": "#FAF8F3", "surface2": "#EEE9DE", "raised": "#FFFFFF",
        "line": "#DED7C8", "line2": "#CFC6B4", "text": "#1C1F24", "muted": "#6B6F76", "faint": "#A39C8E",
        "accent": "#B8661B", "accent_text": "#FFFFFF",
        "pos": "#D27A1F", "neg": "#16889A", "zero": "#E6E0D3",
        "wire": "#CFC6B4", "wire_on": "#B8661B",
        "f": "#C84646", "i": "#4E9A3E", "g": "#7A5BC4", "o": "#B8921C",
        "r": "#2F6FC8", "z": "#B54D8A", "h": "#2A7FBF", "c": "#2A7FBF",
        "good": "#4E9A3E", "bad": "#C84646",
        "pixel_on": "#1C1F24", "pixel_off": "#ECE6D9",
    },
}

UI_FONT = "Inter"
DISPLAY_FONT = "Inter Display"
MONO_FONT = "JetBrains Mono"


def load_fonts() -> None:
    folder = resources.files("neurz.assets").joinpath("fonts")
    for entry in folder.iterdir():
        if entry.name.endswith(".ttf"):
            QFontDatabase.addApplicationFontFromData(entry.read_bytes())


def font(size: float, weight: QFont.Weight = QFont.Weight.Normal, family: str = UI_FONT) -> QFont:
    f = QFont(family)
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def mono(size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return font(size, weight, MONO_FONT)


class Palette:
    """Attribute access to a theme's colours as QColor."""

    def __init__(self, name: str = "night") -> None:
        self.name = name if name in THEMES else "night"
        self.hex = THEMES[self.name]
        for k, v in self.hex.items():
            setattr(self, k, QColor(v))

    def role(self, key: str) -> QColor:
        return QColor(self.hex.get(key, self.hex["accent"]))

    def heat(self, v: float, scale: float = 1.0) -> QColor:
        """Diverging colour: teal (negative) — surface (0) — amber (positive)."""
        if v != v:  # NaN = not computed yet
            return QColor(self.hex["surface2"])
        a = max(-1.0, min(1.0, v / scale if scale else 0.0))
        base = QColor(self.hex["zero"])
        tgt = QColor(self.hex["pos"] if a >= 0 else self.hex["neg"])
        k = abs(a) ** 0.8
        return QColor(
            int(base.red() + (tgt.red() - base.red()) * k),
            int(base.green() + (tgt.green() - base.green()) * k),
            int(base.blue() + (tgt.blue() - base.blue()) * k),
        )

    def unit(self, v: float, color: QColor) -> QColor:
        """0…1 value as a mix from surface to the given colour (for gates)."""
        if v != v:
            return QColor(self.hex["surface2"])
        base = QColor(self.hex["zero"])
        k = max(0.0, min(1.0, v))
        return QColor(
            int(base.red() + (color.red() - base.red()) * k),
            int(base.green() + (color.green() - base.green()) * k),
            int(base.blue() + (color.blue() - base.blue()) * k),
        )


def stylesheet(p: Palette) -> str:
    h = p.hex
    return f"""
* {{ font-family: "{UI_FONT}"; }}
QMainWindow, QWidget#root {{ background: {h['bg']}; color: {h['text']}; }}
QWidget {{ color: {h['text']}; font-size: 10pt; }}
QToolTip {{ background: {h['raised']}; color: {h['text']}; border: 1px solid {h['line2']}; padding: 6px 8px; border-radius: 6px; }}

QMenuBar {{ background: {h['bg']}; color: {h['muted']}; padding: 2px 8px; border-bottom: 1px solid {h['line']}; }}
QMenuBar::item {{ padding: 6px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {h['surface2']}; color: {h['text']}; }}
QMenu {{ background: {h['raised']}; border: 1px solid {h['line2']}; padding: 6px; border-radius: 10px; }}
QMenu::item {{ padding: 7px 28px 7px 14px; border-radius: 6px; color: {h['text']}; }}
QMenu::item:selected {{ background: {h['surface2']}; }}
QMenu::item:disabled {{ color: {h['faint']}; }}
QMenu::separator {{ height: 1px; background: {h['line']}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}

QFrame#sidebar, QFrame#explain {{ background: {h['surface']}; border: none; }}
QFrame#sidebar {{ border-right: 1px solid {h['line']}; }}
QFrame#explain {{ border-left: 1px solid {h['line']}; }}
QFrame#card {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 12px; }}
QFrame#stage {{ background: {h['bg']}; }}
QFrame#transport {{ background: {h['surface']}; border-top: 1px solid {h['line']}; }}

QLabel#eyebrow {{ color: {h['faint']}; font-size: 8pt; font-weight: 600; letter-spacing: 1.6px; }}
QLabel#muted {{ color: {h['muted']}; }}
QLabel#phaseTitle {{ font-family: "{DISPLAY_FONT}"; font-size: 17pt; font-weight: 600; color: {h['text']}; }}
QLabel#counter {{ font-family: "{MONO_FONT}"; color: {h['muted']}; font-size: 9pt; }}
QLabel#chip {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 9px; padding: 2px 9px; color: {h['muted']}; font-family: "{MONO_FONT}"; font-size: 9pt; }}
QLabel#formula {{ font-family: "{MONO_FONT}"; font-size: 9.5pt; color: {h['text']}; background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 9px 11px; }}

QPushButton {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 6px 12px; color: {h['text']}; }}
QPushButton:hover {{ border-color: {h['line2']}; background: {h['raised']}; }}
QPushButton:pressed {{ background: {h['surface']}; }}
QPushButton:checked {{ background: {h['accent']}; color: {h['accent_text']}; border-color: {h['accent']}; }}
QPushButton#seg {{ border-radius: 0; padding: 5px 10px; font-size: 9pt; }}
QPushButton#segL {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; border-top-right-radius: 0; border-bottom-right-radius: 0; padding: 5px 10px; font-size: 9pt; }}
QPushButton#segR {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 5px 10px; font-size: 9pt; }}
QPushButton#icon {{ background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 6px; }}
QPushButton#icon:hover {{ background: {h['surface2']}; border-color: {h['line']}; }}
QPushButton#icon:checked {{ background: {h['surface2']}; border-color: {h['accent']}; }}
QPushButton#play {{ background: {h['accent']}; border: none; border-radius: 22px; }}
QPushButton#play:hover {{ background: {h['o']}; }}
QPushButton#speedBtn {{ font-family: "{MONO_FONT}"; font-size: 13pt; padding: 0; }}
QPushButton#link {{ background: transparent; border: none; color: {h['accent']}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}

QSpinBox, QComboBox {{ background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 7px; padding: 4px 8px; min-height: 20px; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {h['raised']}; border: 1px solid {h['line2']}; selection-background-color: {h['surface2']}; outline: none; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 7px; color: {h['muted']}; }}
QListWidget::item:hover {{ background: {h['surface2']}; color: {h['text']}; }}
QListWidget::item:selected {{ background: {h['surface2']}; color: {h['accent']}; }}

QTextBrowser {{ background: transparent; border: none; color: {h['text']}; font-size: 10.5pt; selection-background-color: {h['accent']}; }}

QSlider::groove:horizontal {{ height: 4px; background: {h['line']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {h['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {h['text']}; border: 2px solid {h['accent']}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {h['line2']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {h['line']}; }}
"""
