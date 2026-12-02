"""Shared canvas: virtual coordinates, hit regions, wires with travelling pulses,
heat-map vectors and matrices."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen,
                           QRadialGradient, QTransform)
from PySide6.QtWidgets import QToolTip, QWidget

from .. import theme
from ..theme import Palette


TEXT_SCALE = 1.18   # diagrams are drawn in virtual pixels; text a bit larger reads better once scaled down


def F(size: float, weight=QFont.Weight.Normal, family: str | None = None) -> QFont:
    f = QFont(family or theme.UI_FONT)
    f.setPixelSize(max(1, int(round(size * TEXT_SCALE * theme.DIAGRAM_SCALE))))
    f.setWeight(weight)
    return f


def MF(size: float, weight=QFont.Weight.Normal) -> QFont:
    return F(size, weight, theme.MONO_FONT)


def DF(size: float, weight=QFont.Weight.DemiBold) -> QFont:
    return F(size, weight, theme.DISPLAY_FONT)


def poly_path(points) -> QPainterPath:
    path = QPainterPath(QPointF(*points[0]))
    for p in points[1:]:
        path.lineTo(QPointF(*p))
    return path


def rounded_poly(points, radius: float = 14) -> QPainterPath:
    """Polyline with rounded corners (looks like a hand-drawn schematic, not a CAD grid)."""
    if len(points) < 3:
        return poly_path(points)
    path = QPainterPath(QPointF(*points[0]))
    for k in range(1, len(points) - 1):
        p0, p1, p2 = (np.array(points[k - 1], float), np.array(points[k], float), np.array(points[k + 1], float))
        d1 = p0 - p1
        d2 = p2 - p1
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        r = min(radius, l1 / 2, l2 / 2)
        a = p1 + d1 / l1 * r
        b = p1 + d2 / l2 * r
        path.lineTo(QPointF(*a))
        path.quadTo(QPointF(*p1), QPointF(*b))
    path.lineTo(QPointF(*points[-1]))
    return path


class Canvas(QWidget):
    """Base for all model views. Subclasses draw in a fixed virtual space
    (``VW`` × ``VH``) that is scaled to fit the widget."""

    VW = 1200.0
    VH = 680.0
    clicked = Signal(str, str, QPointF)   # concept, element, global position
    hovered = Signal(str)                  # concept ('' when nothing)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(640, 380)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)   # diagrams read left to right in every language
        self.pal = Palette()
        self.lang = "tr"
        self.trace = None
        self.frame = None
        self.index = 0
        self.progress = 1.0
        self._hits: list[tuple[QPainterPath, str, str]] = []
        self._hover: str = ""
        self._xf = QTransform()

    # ------------------------------------------------------------ state
    def set_palette(self, pal: Palette) -> None:
        self.pal = pal
        self.update()

    def set_lang(self, lang: str) -> None:
        self.lang = lang
        self.update()

    def set_trace(self, trace) -> None:
        self.trace = trace
        self.update()

    def set_frame(self, index: int, progress: float) -> None:
        if self.trace is None:
            return
        self.index = index
        self.frame = self.trace[index]
        self.progress = progress
        self.update()

    def val(self, key, default=None):
        if self.frame is None:
            return default
        return self.frame.values.get(key, default)

    def is_active(self, key: str) -> bool:
        return self.frame is not None and key in self.frame.active

    def wire_on(self, key: str) -> bool:
        return self.frame is not None and key in self.frame.wires

    # ------------------------------------------------------------ hit testing
    def hit(self, shape, element: str, concept: str) -> None:
        if isinstance(shape, QRectF):
            path = QPainterPath()
            path.addRoundedRect(shape.adjusted(-4, -4, 4, 4), 8, 8)
        else:
            path = shape
        self._hits.append((path, element, concept))

    def _hit_at(self, pos) -> tuple[str, str]:
        inv, ok = self._xf.inverted()
        if not ok:
            return "", ""
        v = inv.map(QPointF(pos))
        for path, el, concept in reversed(self._hits):
            if path.contains(v):
                return el, concept
        return "", ""

    # element on the canvas → key of the value it shows (for the hover read-out)
    VALUE_OF = {"gate_f": "f", "gate_i": "i", "gate_g": "g", "gate_o": "o", "gate_r": "r", "gate_z": "z",
                "gate_h": "hc", "mul_f": "fc", "mul_i": "ig", "tanh_c": "tc", "mul_r": "rh", "mul_keep": "keep",
                "mul_new": "new", "c_next": "c", "h_next": "h", "concat": "v", "y": "p", "x": "x", "A": "A"}

    def value_for(self, element: str):
        if self.frame is None or not element:
            return None, ""
        key = self.VALUE_OF.get(element, element)
        if element.startswith("y") and element[1:].isdigit():
            key = "p" + element[1:]
        if element in ("img", "win", "flat", "dense"):
            key = {"img": "img", "win": "win", "flat": "flat", "dense": "p"}[element]
        v = self.frame.values.get(key)
        return v, key

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        el, concept = self._hit_at(e.position())
        if el != self._hover:
            self._hover = el
            self.setCursor(Qt.CursorShape.PointingHandCursor if el else Qt.CursorShape.ArrowCursor)
            self.hovered.emit(concept)
            self.update()
            v, key = self.value_for(el)
            if v is not None:
                a = np.asarray(v, dtype=float)
                if a.ndim <= 1:
                    txt = f"{key} = [" + ", ".join("—" if x != x else f"{x:.4f}" for x in a.ravel()) + "]"
                else:
                    rows = ["  [" + ", ".join("—" if x != x else f"{x:+.2f}" for x in r) + "]" for r in a]
                    txt = f"{key} =\n" + "\n".join(rows)
                QToolTip.showText(e.globalPosition().toPoint(), txt, self)
            else:
                QToolTip.hideText()

    def leaveEvent(self, e) -> None:
        self._hover = ""
        self.hovered.emit("")
        self.update()

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        el, concept = self._hit_at(e.position())
        if concept:
            self.clicked.emit(concept, el, e.globalPosition())

    # ------------------------------------------------------------ painting
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setLayoutDirection(Qt.LayoutDirection.LeftToRight)   # numbers like −1 must not be mirrored in RTL languages
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.fillRect(self.rect(), self.pal.bg)
        self._draw_grid(p)
        s = min(self.width() / self.VW, self.height() / self.VH)
        ox = (self.width() - self.VW * s) / 2
        oy = (self.height() - self.VH * s) / 2
        self._xf = QTransform().translate(ox, oy).scale(s, s)
        p.setTransform(self._xf)
        self._hits = []
        if self.frame is not None:
            self.draw(p)
            if "_bwd" in self.frame.phase:
                self.draw_bptt(p)
        p.end()

    # ------------------------------------------------------------ backpropagation overlay
    bptt_label = "BACKPROPAGATION · ‖∂L/∂h‖"

    def draw_bptt(self, p: QPainter) -> None:
        """Panel over the diagram during the backward pass: the gradient size reaching each
        step (bars, filled from the last step back) and ∂L/∂h (and ∂L/∂c) of the current step."""
        pal = self.pal
        gn = self.frame.values.get("gn")
        if gn is None:
            gn = np.full(self.trace.meta.get("T", 1), np.nan)
        gn = np.asarray(gn, dtype=float)
        T = len(gn)
        word = self.trace.meta.get("word", "")
        violet = QColor("#B48CFF") if pal.name not in ("paper", "sepia") else QColor("#6A3FC0")
        w, h = 560.0, 250.0
        r = QRectF((self.VW - w) / 2, self.VH - h - 18, w, h)
        p.setPen(QPen(violet, 1.6))
        bg = QColor(pal.raised)
        bg.setAlphaF(0.97)
        p.setBrush(bg)
        p.drawRoundedRect(r, 16, 16)
        self.label(p, QRectF(r.x() + 18, r.y() + 10, w - 36, 18), self.bptt_label, 11, violet,
                   Qt.AlignmentFlag.AlignLeft, QFont.Weight.DemiBold)
        fin = gn[np.isfinite(gn)]
        top = float(fin.max()) if fin.size else 1.0
        base_y = r.y() + 150
        bw = min(70.0, (w - 60) / max(1, T) - 14)
        x0 = r.x() + (w - (T * (bw + 14) - 14)) / 2
        cur = self.frame.t
        for t in range(T):
            x = x0 + t * (bw + 14)
            track = QRectF(x, r.y() + 40, bw, 110)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.surface2)
            p.drawRoundedRect(track, 6, 6)
            v = gn[t]
            if v == v:
                hh = max(3.0, 108 * v / (top + 1e-12))
                c = QColor(violet)
                if t != cur:
                    c.setAlphaF(0.55)
                p.setBrush(c)
                p.drawRoundedRect(QRectF(x, base_y - hh, bw, hh), 6, 6)
                self.label(p, QRectF(x - 10, r.y() + 24, bw + 20, 14), f"{v:.3f}", 10, pal.text, mono=True)
            lab = f"h{t}" + (f" '{word[t]}'" if word and t < len(word) else "")
            self.label(p, QRectF(x - 14, base_y + 4, bw + 28, 16), lab, 10.5,
                        pal.text if t == cur else pal.muted, mono=True)
        dh = self.frame.values.get("dh")
        if dh is not None and self.frame.phase.endswith("_bwd"):
            self.label(p, QRectF(r.x() + 18, r.y() + 182, 90, 18), f"∂L/∂h{cur}", 12, violet,
                       Qt.AlignmentFlag.AlignLeft, mono=True)
            self.vector(p, QRectF(r.x() + 110, r.y() + 180, 180, 22), dh, scale=max(1e-6, float(np.abs(dh).max())))
            dc = self.frame.values.get("dc")
            if dc is not None and self.trace.model == "lstm":
                self.label(p, QRectF(r.x() + 300, r.y() + 182, 70, 18), f"∂L/∂c{cur}", 12, violet,
                           Qt.AlignmentFlag.AlignLeft, mono=True)
                self.vector(p, QRectF(r.x() + 370, r.y() + 180, 170, 22), dc,
                            scale=max(1e-6, float(np.abs(dc).max())))
        if self.frame.phase.endswith("_bwd_done"):
            ratio = self.frame.extra.get("ratio", 0.0)
            self.label(p, QRectF(r.x() + 18, r.y() + 184, w - 36, 22),
                       f"‖∂L/∂h₀‖ / ‖∂L/∂h{T-1}‖ = {ratio:.3f}", 14, pal.text, weight=QFont.Weight.DemiBold, mono=True)
        self.hit(r, "bptt", "backprop")

    def _draw_grid(self, p: QPainter) -> None:
        """Faint dot grid: the 'engineering paper' the diagrams sit on."""
        c = QColor(self.pal.line)
        c.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        step = 22
        for x in range(step // 2, self.width(), step):
            for y in range(step // 2, self.height(), step):
                p.drawEllipse(QPointF(x, y), 0.9, 0.9)

    def draw(self, p: QPainter) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # ------------------------------------------------------------ primitives
    def hover_ring(self, p: QPainter, rect: QRectF, element: str, radius: float = 12) -> None:
        if self._hover == element:
            pen = QPen(self.pal.accent, 1.6, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-6, -6, 6, 6), radius + 4, radius + 4)

    def glow(self, p: QPainter, center: QPointF, radius: float, color: QColor, strength: float = 0.55) -> None:
        g = QRadialGradient(center, radius)
        c1 = QColor(color)
        c1.setAlphaF(strength)
        c2 = QColor(color)
        c2.setAlphaF(0.0)
        g.setColorAt(0.0, c1)
        g.setColorAt(1.0, c2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(center, radius, radius)

    def wire(self, p: QPainter, points, key: str, color: QColor | None = None, width: float = 2.2,
             arrow: bool = True, concept: str = "", dashed: bool = False) -> None:
        on = self.wire_on(key)
        path = rounded_poly(points)
        base = QColor(color) if (color is not None and on) else (self.pal.wire_on if on else self.pal.wire)
        if on and color is None:
            base = self.pal.wire_on
        if on:
            halo = QColor(base)
            halo.setAlphaF(0.18)
            p.setPen(QPen(halo, width + 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        pen = QPen(base, width + (0.6 if on else 0), Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if arrow:
            self._arrowhead(p, points[-2], points[-1], base, 8 if on else 7)
        if on and 0.0 <= self.progress < 1.0:
            self._pulse(p, path, base)
        if concept:
            stroker_path = QPainterPath(path)
            from PySide6.QtGui import QPainterPathStroker
            st = QPainterPathStroker()
            st.setWidth(14)
            self.hit(st.createStroke(stroker_path), key, concept)

    def _pulse(self, p: QPainter, path: QPainterPath, color: QColor) -> None:
        t = self.progress
        ease = 1 - (1 - t) ** 3
        for k, (dt, r, a) in enumerate(((0.0, 6.5, 1.0), (-0.05, 4.5, 0.45), (-0.10, 3.0, 0.22))):
            q = ease + dt
            if q < 0:
                continue
            pt = path.pointAtPercent(min(1.0, q))
            self.glow(p, pt, r * 3.2, color, 0.35 * a)
            c = QColor(self.pal.text if k == 0 else color)
            c.setAlphaF(a)
            p.setBrush(c)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pt, r * 0.75, r * 0.75)

    def _arrowhead(self, p: QPainter, a, b, color: QColor, size: float = 7) -> None:
        ax, ay = a
        bx, by = b
        ang = math.atan2(by - ay, bx - ax)
        tip = QPointF(bx, by)
        l = QPointF(bx - size * math.cos(ang - 0.45), by - size * math.sin(ang - 0.45))
        r = QPointF(bx - size * math.cos(ang + 0.45), by - size * math.sin(ang + 0.45))
        path = QPainterPath(tip)
        path.lineTo(l)
        path.lineTo(r)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPath(path)

    def vector(self, p: QPainter, rect: QRectF, values, *, horizontal: bool = True, unit_color: QColor | None = None,
               show_numbers: bool = True, scale: float = 1.0, digits: int = 2, highlight: int | None = None,
               labels=None) -> None:
        """Row (or column) of heat cells. ``unit_color`` → 0…1 gate colouring."""
        vals = np.asarray(values, dtype=float).ravel() if values is not None else None
        n = len(vals) if vals is not None else 4
        gap = 3.0
        if horizontal:
            cw = (rect.width() - gap * (n - 1)) / n
            cells = [QRectF(rect.x() + k * (cw + gap), rect.y(), cw, rect.height()) for k in range(n)]
        else:
            ch = (rect.height() - gap * (n - 1)) / n
            cells = [QRectF(rect.x(), rect.y() + k * (ch + gap), rect.width(), ch) for k in range(n)]
        plate = QRectF(rect).adjusted(-3, -3, 3, 3)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.pal.bg)
        p.drawRoundedRect(plate, 6, 6)
        for k, cell in enumerate(cells):
            v = vals[k] if vals is not None else float("nan")
            col = self.pal.unit(v, unit_color) if unit_color is not None else self.pal.heat(v, scale)
            p.setPen(QPen(self.pal.line2 if highlight != k else self.pal.accent, 1.0 if highlight != k else 2.0))
            p.setBrush(col)
            p.drawRoundedRect(cell, 4, 4)
            if show_numbers and v == v:
                lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
                p.setPen(QColor("#111316") if lum > 150 else self.pal.text)
                size = min(cell.height() * 0.46, cell.width() * 0.30)
                p.setFont(MF(size))
                txt = f"{v:.{digits}f}".replace("-0.00", "0.00")
                if txt.startswith("0.") or txt.startswith("-0."):
                    txt = txt.replace("0.", ".", 1)
                p.drawText(cell, Qt.AlignmentFlag.AlignCenter, txt)
            if labels is not None:
                p.setPen(self.pal.muted)
                p.setFont(MF(11))
                if horizontal:
                    p.drawText(QRectF(cell.x(), cell.bottom() + 2, cell.width(), 16), Qt.AlignmentFlag.AlignCenter, labels[k])
                else:
                    p.drawText(QRectF(cell.x() - 26, cell.y(), 22, cell.height()),
                               Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, labels[k])

    def matrix(self, p: QPainter, x: float, y: float, cell: float, m, *, numbers: bool = True, scale: float = 1.0,
               pixel: bool = False, digits: int = 0, gap: float = 2.0) -> QRectF:
        m = np.asarray(m, dtype=float)
        R, C = m.shape
        for r in range(R):
            for c in range(C):
                v = m[r, c]
                rc = QRectF(x + c * (cell + gap), y + r * (cell + gap), cell, cell)
                if pixel:
                    col = self.pal.pixel_on if v > 0.5 else self.pal.pixel_off
                else:
                    col = self.pal.heat(v, scale)
                p.setPen(QPen(self.pal.line, 1))
                p.setBrush(col)
                p.drawRoundedRect(rc, 3, 3)
                if numbers and v == v and not pixel:
                    lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
                    p.setPen(QColor("#111316") if lum > 150 else self.pal.text)
                    p.setFont(MF(cell * 0.38))
                    txt = f"{v:.{digits}f}"
                    if txt == "-0":
                        txt = "0"
                    p.drawText(rc, Qt.AlignmentFlag.AlignCenter, txt)
        return QRectF(x, y, C * (cell + gap) - gap, R * (cell + gap) - gap)

    def sym(self, p: QPainter, x: float, y: float, base: str, sub: str = "", color: QColor | None = None,
            size: float = 14, right: bool = False) -> QRectF:
        """Math symbol with a real subscript, e.g. c + 't−1' (Unicode subscripts render badly in most fonts)."""
        from PySide6.QtGui import QFontMetricsF
        fb = MF(size, QFont.Weight.DemiBold)
        fs = MF(size * 0.68, QFont.Weight.Medium)
        wb = QFontMetricsF(fb).horizontalAdvance(base)
        ws = QFontMetricsF(fs).horizontalAdvance(sub) if sub else 0.0
        x0 = x - (wb + ws + 1) if right else x
        p.setPen(color or self.pal.text)
        p.setFont(fb)
        p.drawText(QPointF(x0, y), base)
        if sub:
            p.setFont(fs)
            p.drawText(QPointF(x0 + wb + 1, y + size * 0.32), sub)
        return QRectF(x0, y - size, wb + ws + 1, size * 1.4)

    def label(self, p: QPainter, rect: QRectF, text: str, size: float = 13, color: QColor | None = None,
              align=Qt.AlignmentFlag.AlignCenter, weight=QFont.Weight.Medium, mono: bool = False) -> None:
        p.setPen(color or self.pal.muted)
        p.setFont(MF(size, weight) if mono else F(size, weight))
        p.drawText(rect, align, text)

    def node_box(self, p: QPainter, rect: QRectF, title: str, color: QColor, element: str, concept: str,
                 sub: str = "", radius: float = 12) -> None:
        on = self.is_active(element)
        if on:
            self.glow(p, rect.center(), max(rect.width(), rect.height()) * 0.9, color, 0.30)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        top = QColor(self.pal.raised if not on else color)
        bot = QColor(self.pal.surface2 if not on else color.darker(118))
        grad.setColorAt(0, top)
        grad.setColorAt(1, bot)
        p.setBrush(QBrush(grad))
        p.setPen(QPen(color if on else self.pal.line2, 1.6 if on else 1.2))
        p.drawRoundedRect(rect, radius, radius)
        # coloured spine on the left: reads as "this box belongs to that gate"
        if not on:
            spine = QRectF(rect.x() + 1, rect.y() + 8, 3, rect.height() - 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(spine, 1.5, 1.5)
        txt_col = QColor("#121418") if on else self.pal.text
        p.setPen(txt_col)
        p.setFont(DF(18 if len(title) <= 4 else 15))
        if sub:
            p.drawText(QRectF(rect.x(), rect.y() + 3, rect.width(), rect.height() * 0.62), Qt.AlignmentFlag.AlignCenter, title)
            p.setFont(F(10.5, QFont.Weight.Medium))
            c = QColor(txt_col)
            c.setAlphaF(0.72)
            p.setPen(c)
            p.drawText(QRectF(rect.x(), rect.y() + rect.height() * 0.52, rect.width(), rect.height() * 0.4),
                       Qt.AlignmentFlag.AlignCenter, sub)
        else:
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, title)
        self.hover_ring(p, rect, element, radius)
        self.hit(rect, element, concept)

    def op_node(self, p: QPainter, center, symbol: str, element: str, concept: str, color: QColor | None = None,
                r: float = 15) -> None:
        c = QPointF(*center)
        on = self.is_active(element)
        col = color or self.pal.accent
        if on:
            self.glow(p, c, r * 2.6, col, 0.4)
        p.setPen(QPen(col if on else self.pal.line2, 1.6))
        p.setBrush(col if on else self.pal.raised)
        p.drawEllipse(c, r, r)
        p.setPen(QColor("#121418") if on else self.pal.text)
        p.setFont(F(r * 1.15 if len(symbol) == 1 else r * 0.75, QFont.Weight.DemiBold))
        p.drawText(QRectF(c.x() - r, c.y() - r - 1, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, symbol)
        rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        self.hover_ring(p, rect, element, r)
        self.hit(rect, element, concept)

    def prob_bars(self, p: QPainter, rect: QRectF, probs, labels, guess: int | None, target: int | None,
                  color: QColor | None = None) -> None:
        n = len(labels)
        gap = 6
        bw = (rect.width() - gap * (n - 1)) / n
        base_y = rect.bottom() - 20
        hmax = rect.height() - 40
        for k in range(n):
            x = rect.x() + k * (bw + gap)
            track = QRectF(x, rect.y() + 18, bw, hmax)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self.pal.surface2)
            p.drawRoundedRect(track, 4, 4)
            if probs is not None:
                v = float(probs[k])
                h = max(2.0, hmax * v)
                bar = QRectF(x, base_y - h, bw, h)
                col = QColor(color or self.pal.accent)
                if guess is not None and k != guess:
                    col = QColor(self.pal.line2)
                p.setBrush(col)
                p.drawRoundedRect(bar, 4, 4)
                p.setPen(self.pal.muted if k != guess else self.pal.text)
                p.setFont(MF(10))
                p.drawText(QRectF(x - 6, rect.y(), bw + 12, 16), Qt.AlignmentFlag.AlignCenter, f"{v*100:.0f}%")
            p.setPen(self.pal.text if k == target else self.pal.muted)
            p.setFont(MF(13, QFont.Weight.DemiBold if k == target else QFont.Weight.Normal))
            lr = QRectF(x - 4, base_y + 2, bw + 8, 18)
            p.drawText(lr, Qt.AlignmentFlag.AlignCenter, labels[k])
            if k == target:
                p.setPen(QPen(self.pal.good, 2))
                p.drawLine(QPointF(x + bw * 0.2, base_y + 20), QPointF(x + bw * 0.8, base_y + 20))
