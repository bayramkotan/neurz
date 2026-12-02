"""Small hand-drawn widgets: transport icons, the step timeline, model cards, the logo."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QWidget

from . import theme
from .theme import Palette


# ------------------------------------------------------------------ icons
def icon(kind: str, color: QColor, size: int = 22) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    s = size

    def tri(x0, pointing_right=True, w=None):
        w = w or s * 0.42
        path = QPainterPath()
        if pointing_right:
            path.moveTo(x0, s * 0.24)
            path.lineTo(x0 + w, s * 0.5)
            path.lineTo(x0, s * 0.76)
        else:
            path.moveTo(x0 + w, s * 0.24)
            path.lineTo(x0, s * 0.5)
            path.lineTo(x0 + w, s * 0.76)
        path.closeSubpath()
        p.drawPath(path)

    def bar(x0, w=None):
        p.drawRoundedRect(QRectF(x0, s * 0.24, w or s * 0.12, s * 0.52), 1.2, 1.2)

    if kind == "play":
        tri(s * 0.34, True, s * 0.42)
    elif kind == "pause":
        bar(s * 0.30, s * 0.14)
        bar(s * 0.56, s * 0.14)
    elif kind == "next":
        tri(s * 0.26, True, s * 0.36)
        bar(s * 0.64)
    elif kind == "prev":
        bar(s * 0.24)
        tri(s * 0.38, False, s * 0.36)
    elif kind == "first":
        bar(s * 0.16)
        tri(s * 0.30, False, s * 0.28)
        tri(s * 0.54, False, s * 0.28)
    elif kind == "last":
        tri(s * 0.18, True, s * 0.28)
        tri(s * 0.42, True, s * 0.28)
        bar(s * 0.72)
    elif kind == "loop":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, s * 0.09, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        r = QRectF(s * 0.2, s * 0.28, s * 0.6, s * 0.44)
        p.drawArc(r, 30 * 16, 300 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        path = QPainterPath()
        path.moveTo(s * 0.70, s * 0.18)
        path.lineTo(s * 0.86, s * 0.34)
        path.lineTo(s * 0.64, s * 0.40)
        path.closeSubpath()
        p.drawPath(path)
    p.end()
    return QIcon(pm)


# ------------------------------------------------------------------ logo
class Logo(QWidget):
    """Three tiny neurons wired together + the wordmark."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette()
        self.tagline = ""
        self.setFixedHeight(58)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        pts = [QPointF(14, 30), QPointF(34, 16), QPointF(34, 44)]
        p.setPen(QPen(pal.line2, 1.6))
        p.drawLine(pts[0], pts[1])
        p.drawLine(pts[0], pts[2])
        p.drawLine(pts[1], pts[2])
        for k, (pt, col) in enumerate(zip(pts, (pal.accent, pal.neg, pal.pos))):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(pt, 5.5 if k == 0 else 4.5, 5.5 if k == 0 else 4.5)
        f = QFont(theme.DISPLAY_FONT)
        f.setPixelSize(25)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(pal.text)
        p.drawText(QRectF(52, 4, 200, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "neurz")
        f2 = QFont(theme.UI_FONT)
        f2.setPixelSize(11)
        p.setFont(f2)
        p.setPen(pal.muted)
        p.drawText(QRectF(53, 34, self.width() - 56, 18), Qt.AlignmentFlag.AlignLeft, self.tagline)
        p.end()


# ------------------------------------------------------------------ model card
class ModelCard(QAbstractButton):

    def __init__(self, key: str, title: str, sub: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.title = title
        self.sub = sub
        self.pal = Palette()
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(58)
        self._hover = False

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def sizeHint(self):
        return QSize(220, 58)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        p.setPen(QPen(pal.accent if on else (pal.line2 if self._hover else pal.line), 1.3 if on else 1))
        p.setBrush(pal.raised if on or self._hover else pal.surface2)
        p.drawRoundedRect(r, 11, 11)
        # glyph tile
        tile = QRectF(r.x() + 10, r.y() + 10, 36, 36)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.accent if on else pal.bg)
        p.drawRoundedRect(tile, 9, 9)
        f = QFont(theme.MONO_FONT)
        f.setPixelSize(13)
        f.setWeight(QFont.Weight.Bold)
        p.setFont(f)
        p.setPen(QColor(pal.accent_text) if on else pal.muted)
        p.drawText(tile, Qt.AlignmentFlag.AlignCenter, {"attn": "ATT", "compare": "≡"}.get(self.key, self.key.upper()[:4]))
        f = QFont(theme.UI_FONT)
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(pal.text)
        p.drawText(QRectF(tile.right() + 12, r.y() + 9, r.width() - 70, 20), Qt.AlignmentFlag.AlignLeft, self.title)
        f.setPixelSize(11)
        f.setWeight(QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(pal.muted)
        p.drawText(QRectF(tile.right() + 12, r.y() + 29, r.width() - 70, 18), Qt.AlignmentFlag.AlignLeft, self.sub)
        p.end()


# ------------------------------------------------------------------ timeline
class Timeline(QWidget):
    """Every frame as a tick, grouped by time step; drag or click to scrub."""

    seek = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette()
        self.trace = None
        self.index = 0
        self.progress = 1.0
        self.titles: list[str] = []
        self.setFixedHeight(46)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hover = -1

    def set_trace(self, trace, titles: list[str]) -> None:
        self.trace = trace
        self.titles = titles
        self.update()

    def set_index(self, i: int, progress: float = 1.0) -> None:
        self.index = i
        self.progress = progress
        self.update()

    def _x(self, i: int) -> float:
        n = max(1, len(self.trace) - 1)
        return 12 + (self.width() - 24) * i / n

    def _i(self, x: float) -> int:
        n = max(1, len(self.trace) - 1)
        return int(round((x - 12) / max(1, self.width() - 24) * n))

    def mousePressEvent(self, e):
        if self.trace:
            self.seek.emit(max(0, min(len(self.trace) - 1, self._i(e.position().x()))))

    def mouseMoveEvent(self, e):
        if not self.trace:
            return
        i = max(0, min(len(self.trace) - 1, self._i(e.position().x())))
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(i)
        if i != self._hover:
            self._hover = i
            self.setToolTip(f"{i + 1} · {self.titles[i]}" if i < len(self.titles) else "")
            self.update()

    def leaveEvent(self, e):
        self._hover = -1
        self.update()

    def paintEvent(self, e) -> None:
        if not self.trace:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        n = len(self.trace)
        y = 20.0
        # step groups
        groups: dict[int, list[int]] = {}
        for i, fr in enumerate(self.trace.frames):
            groups.setdefault(fr.t, []).append(i)
        f = QFont(theme.MONO_FONT)
        f.setPixelSize(10)
        p.setFont(f)
        word = self.trace.meta.get("word")
        for t, idx in groups.items():
            if t < 0 or self.trace.model == "cnn":
                continue
            x0, x1 = self._x(idx[0]) - 3, self._x(idx[-1]) + 3
            cur = t == self.trace[self.index].t
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(pal.accent if cur else pal.line)
            c.setAlphaF(0.20 if cur else 0.55)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x0, y - 8, x1 - x0, 16), 8, 8)
            p.setPen(pal.accent if cur else pal.muted)
            lab = f"t={t}" + (f" '{word[t]}'" if word else "")
            p.drawText(QRectF(x0, y + 9, max(60, x1 - x0), 14), Qt.AlignmentFlag.AlignLeft, lab)
        # ticks
        for i in range(n):
            x = self._x(i)
            done = i <= self.index
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.accent if done else pal.line2)
            r = 2.6 if i != self._hover else 4.2
            p.drawEllipse(QPointF(x, y), r, r)
        # playhead
        x = self._x(self.index)
        p.setPen(QPen(pal.text, 2))
        p.setBrush(pal.accent)
        p.drawEllipse(QPointF(x, y), 7, 7)
        p.end()


# ------------------------------------------------------------------ CNN drawing pad
class DrawPad(QWidget):
    """8×8 grid: click or drag to paint, right-click or drag from a lit cell to erase."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        import numpy as np
        self.img = np.zeros((8, 8))
        self.pal = Palette()
        self._paint = 1.0
        self.setFixedSize(176, 176)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, img) -> None:
        import numpy as np
        self.img = np.array(img, dtype=float)
        self.update()

    def _cell(self, pos):
        c = int(pos.x() // 22)
        r = int(pos.y() // 22)
        return (r, c) if 0 <= r < 8 and 0 <= c < 8 else None

    def mousePressEvent(self, e):
        rc = self._cell(e.position())
        if rc is None:
            return
        erase = e.button() == Qt.MouseButton.RightButton or self.img[rc] > 0.5
        self._paint = 0.0 if erase else 1.0
        self.img[rc] = self._paint
        self.update()
        self.changed.emit()

    def mouseMoveEvent(self, e):
        if not e.buttons():
            return
        rc = self._cell(e.position())
        if rc is not None and self.img[rc] != self._paint:
            self.img[rc] = self._paint
            self.update()
            self.changed.emit()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for r in range(8):
            for c in range(8):
                rect = QRectF(c * 22 + 1, r * 22 + 1, 20, 20)
                p.setPen(QPen(self.pal.line, 1))
                p.setBrush(self.pal.pixel_on if self.img[r, c] > 0.5 else self.pal.pixel_off)
                p.drawRoundedRect(rect, 4, 4)
        p.end()


# ------------------------------------------------------------------ loss curve
class LossCurve(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette()
        self.values: list[float] = []
        self.setMinimumHeight(220)

    def set_values(self, values) -> None:
        self.values = list(values)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        r = QRectF(self.rect()).adjusted(44, 12, -14, -28)
        p.fillRect(self.rect(), pal.surface)
        p.setPen(QPen(pal.line, 1))
        for k in range(5):
            y = r.top() + r.height() * k / 4
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        f = QFont(theme.MONO_FONT)
        f.setPixelSize(10)
        p.setFont(f)
        vals = self.values
        top = max(vals) if vals else 1.0
        top = max(top, 1e-6)
        for k in range(5):
            y = r.top() + r.height() * k / 4
            p.setPen(pal.muted)
            p.drawText(QRectF(0, y - 8, 40, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{top * (1 - k / 4):.2f}")
        if len(vals) >= 2:
            path = QPainterPath()
            for i, v in enumerate(vals):
                pt = QPointF(r.left() + r.width() * i / (len(vals) - 1), r.bottom() - r.height() * v / top)
                path.moveTo(pt) if i == 0 else path.lineTo(pt)
            p.setPen(QPen(pal.accent, 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setPen(pal.text)
            p.drawText(QRectF(r.left(), r.bottom() + 6, r.width(), 16), Qt.AlignmentFlag.AlignRight,
                       f"{len(vals)} · loss {vals[-1]:.4f}")
        p.end()


# ------------------------------------------------------------------ weight matrix heat map
class MatrixGrid(QWidget):
    """One weight matrix as a heat map; the mouse wheel over a cell changes its value."""

    edited = Signal(str)

    def __init__(self, name: str, W: dict, parent=None) -> None:
        super().__init__(parent)
        self.name = name
        self.W = W
        self.pal = Palette()
        self.setMouseTracking(True)
        m = self._m()
        self.cell = 26 if m.shape[1] <= 12 else 18
        self.setFixedSize(m.shape[1] * self.cell + 2, m.shape[0] * self.cell + 2)

    def _m(self):
        import numpy as np
        a = np.asarray(self.W[self.name])
        return a.reshape(1, -1) if a.ndim == 1 else a

    def _rc(self, pos):
        m = self._m()
        c, r = int(pos.x() // self.cell), int(pos.y() // self.cell)
        return (r, c) if 0 <= r < m.shape[0] and 0 <= c < m.shape[1] else None

    def mouseMoveEvent(self, e):
        rc = self._rc(e.position())
        if rc is not None:
            from PySide6.QtWidgets import QToolTip
            QToolTip.showText(e.globalPosition().toPoint(), f"{self.name}[{rc[0]},{rc[1]}] = {self._m()[rc]:+.4f}", self)

    def wheelEvent(self, e):
        rc = self._rc(e.position())
        if rc is None:
            return
        step = 0.05 if e.angleDelta().y() > 0 else -0.05
        a = self.W[self.name]
        if a.ndim == 1:
            a[rc[1]] += step
        else:
            a[rc] += step
        self.update()
        self.edited.emit(self.name)
        e.accept()

    def paintEvent(self, e):
        p = QPainter(self)
        m = self._m()
        scale = max(1e-6, float(abs(m).max()))
        for r in range(m.shape[0]):
            for c in range(m.shape[1]):
                p.setPen(QPen(self.pal.line, 1))
                p.setBrush(self.pal.heat(float(m[r, c]), scale))
                p.drawRect(QRectF(c * self.cell + 1, r * self.cell + 1, self.cell - 1, self.cell - 1))
        p.end()
