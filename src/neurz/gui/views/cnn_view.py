"""CNN pipeline left to right: image → kernels → feature maps → ReLU → pooling → flatten → dense → softmax."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from ...core import data
from ...core.i18n import ui
from .base import F, MF, Canvas


class CNNView(Canvas):
    VW = 1500.0
    VH = 720.0

    IMG = (40.0, 170.0, 38.0)          # x, y, cell
    K = [(400.0, 150.0), (400.0, 410.0)]
    KC = 34.0
    PROD = [(560.0, 150.0), (560.0, 410.0)]
    PC = 30.0
    FM = [(740.0, 120.0), (740.0, 400.0)]
    FC = 31.0
    RL = [(980.0, 120.0), (980.0, 400.0)]
    PL = [(1210.0, 160.0), (1210.0, 440.0)]
    PLC = 34.0

    def _section(self, p, x, y, w, title, concept, element, sub=""):
        r = QRectF(x, y, w, 20)
        on = self.is_active(element)
        self.label(p, r, title, 12, self.pal.accent if on else self.pal.muted, Qt.AlignmentFlag.AlignLeft,
                   QFont.Weight.DemiBold)
        if sub:
            self.label(p, QRectF(x, y + 18, w, 16), sub, 10.5, self.pal.faint, Qt.AlignmentFlag.AlignLeft, mono=True)
        self.hit(QRectF(x, y, w, 34), element + "_title", concept)

    def _frame_rect(self, p, rect, element, color=None):
        on = self.is_active(element)
        col = color or self.pal.accent
        if on:
            self.glow(p, rect.center(), max(rect.width(), rect.height()) * 0.7, col, 0.12)
        p.setPen(QPen(col if on else self.pal.line, 1.3 if on else 1))
        p.setBrush(self.pal.surface)
        p.drawRoundedRect(rect.adjusted(-10, -10, 10, 10), 12, 12)

    def draw(self, p: QPainter) -> None:
        pal = self.pal
        ph = self.frame.phase
        ex = self.frame.extra
        T = ui  # noqa: F841

        # ---------------------------------------------------------------- input image
        ix, iy, ic = self.IMG
        img = self.val("img")
        ir = QRectF(ix, iy, 8 * (ic + 2) - 2, 8 * (ic + 2) - 2)
        self._section(p, ix - 4, iy - 62, 300, ui(self.lang, "sample").upper() + " · 8×8", "input_image", "img")
        self._frame_rect(p, ir, "img")
        self.matrix(p, ix, iy, ic, img, pixel=True)
        for r in range(8):
            for c in range(8):
                v = img[r, c]
                self.label(p, QRectF(ix + c * (ic + 2), iy + r * (ic + 2) + ic - 13, ic - 3, 12), f"{v:.0f}", 8.5,
                           QColor("#1A1C20") if v > 0.5 else pal.faint, Qt.AlignmentFlag.AlignRight, mono=True)
        self.hit(ir, "img", "input_image")
        self.hover_ring(p, ir, "img")

        # sliding window
        if ph == "cnn_conv":
            r0, c0 = ex["r"], ex["c"]
            wr = QRectF(ix + c0 * (ic + 2) - 3, iy + r0 * (ic + 2) - 3, 3 * (ic + 2) + 4, 3 * (ic + 2) + 4)
            self.glow(p, wr.center(), wr.width() * 0.9, pal.accent, 0.22)
            p.setPen(QPen(pal.accent, 2.6))
            fill = QColor(pal.accent)
            fill.setAlphaF(0.14)
            p.setBrush(fill)
            p.drawRoundedRect(wr, 6, 6)
            self.hit(wr, "win", "receptive_field")

        # ---------------------------------------------------------------- kernels + products
        names = ["K₁ · dikey" if self.lang == "tr" else "K₁ · vertical", "K₂ · yatay" if self.lang == "tr" else "K₂ · horizontal"]
        for k in range(2):
            kx, ky = self.K[k]
            kr = QRectF(kx, ky, 3 * (self.KC + 2) - 2, 3 * (self.KC + 2) - 2)
            self._section(p, kx - 4, ky - 50, 150, names[k], "kernel", f"k{k}")
            self._frame_rect(p, kr, f"k{k}")
            self.matrix(p, kx, ky, self.KC, self.val(f"k{k}"), scale=2.0)
            self.hit(kr, f"k{k}", "kernel")
            self.hover_ring(p, kr, f"k{k}")

            px, py = self.PROD[k]
            prod = self.val(f"prod{k}")
            pr = QRectF(px, py, 3 * (self.PC + 2) - 2, 3 * (self.PC + 2) - 2)
            self._section(p, px - 4, py - 50, 160, "x ⊙ K", "hadamard", f"prod{k}")
            self.label(p, QRectF(px - 34, py + pr.height() / 2 - 12, 26, 24), "⊙", 20, pal.faint)
            if prod is not None and ph == "cnn_conv":
                self.matrix(p, px, py, self.PC, prod, scale=2.0)
                s = float(np.sum(prod))
                self.label(p, QRectF(px - 8, pr.bottom() + 10, pr.width() + 16, 22), f"Σ = {s:.0f}", 15,
                           pal.pos if s > 0 else (pal.neg if s < 0 else pal.muted), weight=QFont.Weight.DemiBold, mono=True)
            else:
                self.matrix(p, px, py, self.PC, np.full((3, 3), np.nan))
            self.hit(pr, f"prod{k}", "convolution")

        # ---------------------------------------------------------------- feature maps
        for k in range(2):
            fx, fy = self.FM[k]
            fm = self.val(f"fmap{k}")
            fr = QRectF(fx, fy, 6 * (self.FC + 2) - 2, 6 * (self.FC + 2) - 2)
            self._section(p, fx - 4, fy - 46, 220, f"F{'₁₂'[k]} · feature map", "feature_map", f"fmap{k}", "6×6")
            self._frame_rect(p, fr, f"fmap{k}")
            self.matrix(p, fx, fy, self.FC, fm, scale=4.0)
            if ph == "cnn_conv":
                r0, c0 = ex["r"], ex["c"]
                cell = QRectF(fx + c0 * (self.FC + 2) - 2, fy + r0 * (self.FC + 2) - 2, self.FC + 4, self.FC + 4)
                p.setPen(QPen(pal.accent, 2.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(cell, 5, 5)
                if k == 0:
                    # the pulse: window → feature-map cell
                    wx = ix + (c0 + 1.5) * (ic + 2)
                    wy = iy + (r0 + 1.5) * (ic + 2)
                    self._arc(p, QPointF(wx, wy), cell.center(), pal.accent)
            self.hit(fr, f"fmap{k}", "feature_map")
            self.hover_ring(p, fr, f"fmap{k}")

        # ---------------------------------------------------------------- relu
        for k in range(2):
            rx, ry = self.RL[k]
            rl = self.val(f"relu{k}")
            rr = QRectF(rx, ry, 6 * (self.FC + 2) - 2, 6 * (self.FC + 2) - 2)
            self._section(p, rx - 4, ry - 46, 200, "ReLU", "relu", f"relu{k}", "max(0, F)")
            self._frame_rect(p, rr, f"relu{k}")
            self.matrix(p, rx, ry, self.FC, rl if rl is not None else np.full((6, 6), np.nan), scale=4.0)
            if ph == "cnn_pool":
                a = ex[f"arg{k}"]
                r0, c0 = ex["r"], ex["c"]
                blk = QRectF(rx + 2 * c0 * (self.FC + 2) - 3, ry + 2 * r0 * (self.FC + 2) - 3, 2 * (self.FC + 2) + 4,
                             2 * (self.FC + 2) + 4)
                p.setPen(QPen(pal.accent, 2.2, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(blk, 6, 6)
                win = QRectF(rx + a[1] * (self.FC + 2) - 1, ry + a[0] * (self.FC + 2) - 1, self.FC + 2, self.FC + 2)
                p.setPen(QPen(pal.text, 2.2))
                p.drawRoundedRect(win, 4, 4)
            self.hit(rr, f"relu{k}", "relu")
            self.hover_ring(p, rr, f"relu{k}")
        if ph in ("cnn_relu",):
            for k in range(2):
                a = QPointF(self.FM[k][0] + 6 * (self.FC + 2) + 4, self.FM[k][1] + 3 * (self.FC + 2))
                b = QPointF(self.RL[k][0] - 12, a.y())
                self._arc(p, a, b, pal.accent, bend=0)

        # ---------------------------------------------------------------- pooling
        for k in range(2):
            qx, qy = self.PL[k]
            pl = self.val(f"pool{k}")
            qr = QRectF(qx, qy, 3 * (self.PLC + 2) - 2, 3 * (self.PLC + 2) - 2)
            self._section(p, qx - 4, qy - 46, 160, "max-pool", "maxpool", f"pool{k}", "2×2 → 3×3")
            self._frame_rect(p, qr, f"pool{k}")
            self.matrix(p, qx, qy, self.PLC, pl if pl is not None else np.full((3, 3), np.nan), scale=4.0)
            if ph == "cnn_pool":
                r0, c0 = ex["r"], ex["c"]
                cell = QRectF(qx + c0 * (self.PLC + 2) - 2, qy + r0 * (self.PLC + 2) - 2, self.PLC + 4, self.PLC + 4)
                p.setPen(QPen(pal.accent, 2.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(cell, 5, 5)
                a = ex[f"arg{k}"]
                src = QPointF(self.RL[k][0] + (a[1] + 0.5) * (self.FC + 2), self.RL[k][1] + (a[0] + 0.5) * (self.FC + 2))
                self._arc(p, src, cell.center(), pal.accent)
            self.hit(qr, f"pool{k}", "maxpool")
            self.hover_ring(p, qr, f"pool{k}")

        # ---------------------------------------------------------------- flatten + dense + softmax
        fx0, fy0, fcell = 1375.0, 120.0, 22.0
        flat = self.val("flat")
        self._section(p, fx0 - 30, 60, 110, "flatten", "flatten", "flat", "ℝ¹⁸")
        fr = QRectF(fx0, fy0, fcell, 18 * (fcell + 3) - 3)
        self._frame_rect(p, fr, "flat")
        self.vector(p, fr, flat if flat is not None else np.full(18, np.nan), horizontal=False, show_numbers=False, scale=4.0)
        self.hit(fr, "flat", "flatten")
        self.hover_ring(p, fr, "flat")
        if ph == "cnn_flatten":
            for k in range(2):
                a = QPointF(self.PL[k][0] + 3 * (self.PLC + 2) + 6, self.PL[k][1] + 1.5 * (self.PLC + 2))
                b = QPointF(fx0 - 12, fy0 + (k * 9 + 4.5) * (fcell + 3))
                self._arc(p, a, b, pal.accent)

        # dense + output sits under the flatten column, to the left of it
        self._output(p, flat)

    def _output(self, p, flat):
        pal = self.pal
        r = QRectF(1180, 618, 300, 98)
        on = self.is_active("dense") or self.is_active("probs")
        if on:
            self.glow(p, r.center(), 220, pal.accent, 0.12)
        p.setPen(QPen(pal.accent if on else pal.line2, 1.4 if on else 1.1))
        p.setBrush(pal.surface2)
        p.drawRoundedRect(r, 14, 14)
        probs = self.val("p")
        logits = self.val("logits")
        labels = [ui(self.lang, "class_" + c) for c in data.CNN_CLASSES]
        sample = self.trace.meta["sample"]
        target = data.CNN_CLASSES.index(sample) if sample in data.CNN_CLASSES else None
        guess = None if probs is None else int(np.argmax(probs))
        self.label(p, QRectF(r.x() + 14, r.y() + 8, 200, 18), "dense → softmax", 12, pal.muted, Qt.AlignmentFlag.AlignLeft,
                   mono=True)
        for k in range(3):
            y = r.y() + 28 + k * 22
            self.label(p, QRectF(r.x() + 14, y, 80, 18), labels[k], 12, pal.text if k == target else pal.muted,
                       Qt.AlignmentFlag.AlignLeft, QFont.Weight.DemiBold if k == target else QFont.Weight.Normal)
            track = QRectF(r.x() + 96, y + 3, 150, 12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.surface)
            p.drawRoundedRect(track, 6, 6)
            if probs is not None:
                bar = QRectF(track.x(), track.y(), max(4.0, track.width() * float(probs[k])), track.height())
                p.setBrush(pal.accent if k == guess else pal.line2)
                p.drawRoundedRect(bar, 6, 6)
                self.label(p, QRectF(r.right() - 52, y, 44, 18), f"{probs[k]*100:.0f}%", 11, pal.text, Qt.AlignmentFlag.AlignRight, mono=True)
            elif logits is not None:
                self.label(p, QRectF(r.right() - 64, y, 56, 18), f"{logits[k]:+.1f}", 11, pal.muted, Qt.AlignmentFlag.AlignRight, mono=True)
        self.hit(r, "dense", "dense" if probs is None else "softmax")
        self.hover_ring(p, r, "dense", 14)
        if self.frame.phase in ("cnn_dense", "cnn_softmax"):
            self._arc(p, QPointF(1375, 120 + 18 * 25 - 3), QPointF(r.right() - 20, r.y() - 4), pal.accent, bend=40)

    def _arc(self, p, a: QPointF, b: QPointF, color, bend: float = 60):
        path = QPainterPath(a)
        mid = QPointF((a.x() + b.x()) / 2, min(a.y(), b.y()) - bend)
        path.quadTo(mid, b)
        c = QColor(color)
        c.setAlphaF(0.85)
        p.setPen(QPen(c, 2.0, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if 0 <= self.progress < 1:
            t = 1 - (1 - self.progress) ** 3
            self._pulse(p, path, color)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawEllipse(b, 4, 4)
