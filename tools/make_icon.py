"""Draw the neurz app icon (three wired neurons on a graphite tile) into
src/neurz/assets/icon.png. PyInstaller turns it into .ico / .icns.

    python tools/make_icon.py
"""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPen, QRadialGradient  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def draw(size: int = 512) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 512.0
    tile = QRectF(24 * s, 24 * s, 464 * s, 464 * s)
    g = QLinearGradient(tile.topLeft(), tile.bottomRight())
    g.setColorAt(0, QColor("#1D222A"))
    g.setColorAt(1, QColor("#0E1014"))
    p.setPen(QPen(QColor("#2A3039"), 4 * s))
    p.setBrush(g)
    p.drawRoundedRect(tile, 108 * s, 108 * s)
    pts = [QPointF(170 * s, 270 * s), QPointF(342 * s, 160 * s), QPointF(342 * s, 368 * s)]
    p.setPen(QPen(QColor("#4A5260"), 18 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        p.drawLine(pts[a], pts[b])
    # a pulse travelling along the top wire
    pulse = pts[0] + (pts[1] - pts[0]) * 0.55
    glow = QRadialGradient(pulse, 60 * s)
    glow.setColorAt(0, QColor(233, 179, 83, 170))
    glow.setColorAt(1, QColor(233, 179, 83, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(glow)
    p.drawEllipse(pulse, 60 * s, 60 * s)
    p.setBrush(QColor("#ECE7DE"))
    p.drawEllipse(pulse, 13 * s, 13 * s)
    for pt, col, r in ((pts[0], "#E9B353", 62), (pts[1], "#3FB8C6", 48), (pts[2], "#F0A24A", 48)):
        halo = QRadialGradient(pt, r * 1.9 * s)
        c = QColor(col)
        c.setAlpha(90)
        halo.setColorAt(0, c)
        c.setAlpha(0)
        halo.setColorAt(1, c)
        p.setBrush(halo)
        p.drawEllipse(pt, r * 1.9 * s, r * 1.9 * s)
        p.setBrush(QColor(col))
        p.drawEllipse(pt, r * s, r * s)
    p.end()
    return img


def main() -> None:
    QGuiApplication.instance() or QGuiApplication(sys.argv)
    out = ROOT / "src" / "neurz" / "assets" / "icon.png"
    draw(512).save(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
