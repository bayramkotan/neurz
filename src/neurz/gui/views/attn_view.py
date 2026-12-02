"""Self-attention: letters with their x, q, k, v on the left, the attention matrix in
the middle, the mixed vector o and the prediction on the right."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from ...core.i18n import ui
from .base import Canvas


class AttnView(Canvas):
    VW = 1300.0
    VH = 720.0

    def _rows(self):
        n = self.trace.meta["T"]
        rh = min(78.0, 600.0 / n)
        return n, rh, 88.0

    def row_y(self, t: int) -> float:
        n, rh, y0 = self._rows()
        return y0 + t * rh

    def draw(self, p: QPainter) -> None:
        pal = self.pal
        n, rh, y0 = self._rows()
        word = self.trace.meta["word"]
        vocab = self.trace.meta["vocab"]
        ft = self.frame.t
        ph = self.frame.phase
        cols = {"x": (96.0, pal.h), "q": (236.0, pal.o), "k": (346.0, pal.r), "v": (456.0, pal.g)}
        for key, (x, col) in cols.items():
            self.label(p, QRectF(x, y0 - 50, 104, 18), {"x": "x = E + P", "q": "q = W_q x", "k": "k = W_k x",
                                                         "v": "v = W_v x"}[key], 11.5, col, mono=True)
            self.hit(QRectF(x, y0 - 52, 104, 22), "head_" + key, "embedding" if key == "x" else "qkv")
        vh = min(22.0, rh - 22)
        for t in range(n):
            y = self.row_y(t)
            seen = f"x{t}" in self.frame.values
            p.setOpacity(1.0 if seen else 0.28)
            cur = t == ft
            band = QRectF(24, y - 6, 548, rh - 8)
            p.setPen(QPen(pal.accent if cur else pal.line, 1.3 if cur else 1))
            p.setBrush(pal.surface if cur else Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(band, 10, 10)
            self.label(p, QRectF(34, y, 50, vh + 4), f"'{word[t]}'", 15, pal.text, Qt.AlignmentFlag.AlignLeft,
                       QFont.Weight.DemiBold, mono=True)
            self.label(p, QRectF(34, y + vh + 2, 50, 14), f"t={t}", 9.5, pal.faint, Qt.AlignmentFlag.AlignLeft,
                       mono=True)
            for key, (x, col) in cols.items():
                vk = f"{key}{t}"
                rect = QRectF(x, y + 2, 104, vh)
                self.vector(p, rect, self.val(vk), scale=1.5)
                if self.is_active(vk):
                    p.setPen(QPen(col, 2))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRoundedRect(rect.adjusted(-4, -4, 4, 4), 7, 7)
                self.hit(rect, vk, "embedding" if key == "x" else "qkv")
                self.hover_ring(p, rect, vk, 6)
            p.setOpacity(1.0)

        # ---------------------------------------------------------------- attention matrix
        A = self.val("A")
        cell = min(56.0, 470.0 / n)
        mx, my = 660.0, y0 + 6
        self.label(p, QRectF(mx, y0 - 50, n * cell, 18), ui(self.lang, "attention_matrix"), 12, pal.muted,
                   Qt.AlignmentFlag.AlignLeft, QFont.Weight.DemiBold)
        for j in range(n):
            self.label(p, QRectF(mx + j * cell, my - 24, cell, 18), f"'{word[j]}'", 11, pal.muted, mono=True)
        for i in range(n):
            self.label(p, QRectF(mx - 44, my + i * cell, 40, cell), f"'{word[i]}'", 11,
                       pal.accent if i == ft else pal.muted, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       mono=True)
            for j in range(n):
                rc = QRectF(mx + j * cell, my + i * cell, cell - 3, cell - 3)
                if j > i:
                    p.setPen(QPen(pal.line, 1))
                    p.setBrush(pal.bg)
                    p.drawRoundedRect(rc, 4, 4)
                    p.setPen(QPen(pal.line, 1))
                    for k in range(1, 4):
                        p.drawLine(QPointF(rc.x() + rc.width() * k / 4, rc.y() + 2),
                                   QPointF(rc.x() + 2, rc.y() + rc.height() * k / 4))
                    continue
                v = float(A[i, j]) if A is not None else float("nan")
                col = pal.unit(v, pal.accent)
                p.setPen(QPen(pal.accent if (i == ft and ph in ("attn_softmax", "attn_mix")) else pal.line, 1))
                p.setBrush(col)
                p.drawRoundedRect(rc, 4, 4)
                if v == v and cell >= 30:
                    lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
                    self.label(p, rc, f"{v:.2f}".replace("0.", "."), cell * 0.27,
                               QColor("#111316") if lum > 150 else pal.text, mono=True)
        mrect = QRectF(mx, my, n * cell, n * cell)
        self.hit(mrect, "A", "attention_weights")
        self.hover_ring(p, mrect, "A", 6)
        if ft >= 0 and ph in ("attn_scores", "attn_softmax", "attn_mix", "attn_output"):
            p.setPen(QPen(pal.accent, 2.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(mx - 3, my + ft * cell - 3, (ft + 1) * cell + 3, cell + 3), 6, 6)

        # scores row (before softmax)
        sc = self.val("scores")
        if ph == "attn_scores" and sc is not None:
            sy = my + n * cell + 18
            self.label(p, QRectF(mx, sy, 300, 16), f"s{ft},j = q·k / √d", 11, pal.o, Qt.AlignmentFlag.AlignLeft, mono=True)
            self.vector(p, QRectF(mx, sy + 20, n * cell - 3, 24), sc, scale=3.0)
            for j in range(ft + 1):
                self._arc(p, QPointF(236 + 104, self.row_y(ft) + 12), QPointF(346, self.row_y(j) + 12), pal.r, 0.6)

        # weighted sum arcs: v_j → o_t, thickness = attention
        if ph == "attn_mix" and A is not None:
            for j in range(ft + 1):
                a = float(A[ft, j])
                self._arc(p, QPointF(560, self.row_y(j) + 12), QPointF(1046, 180), pal.g, a)

        # ---------------------------------------------------------------- right: o_t and prediction
        rx = 1046.0
        t = max(0, ft)
        self.label(p, QRectF(rx, 150, 220, 18), f"o{t} = Σ a·v", 12, pal.g, Qt.AlignmentFlag.AlignLeft, mono=True)
        orect = QRectF(rx, 172, 220, 26)
        self.vector(p, orect, self.val(f"o{t}"), scale=1.5)
        self.hit(orect, f"o{t}", "attention_mix")
        yb = QRectF(rx - 10, 250, 240, 170)
        on = self.is_active(f"y{t}")
        p.setPen(QPen(pal.accent if on else pal.line2, 1.5 if on else 1.1))
        p.setBrush(pal.surface2)
        p.drawRoundedRect(yb, 14, 14)
        probs = self.val(f"p{t}")
        target = self.trace.meta["targets"][t] if ft >= 0 else None
        guess = None if probs is None else int(np.argmax(probs))
        self.label(p, QRectF(yb.x() + 12, yb.y() + 6, 200, 18), f"y{t} = softmax", 12, pal.muted,
                   Qt.AlignmentFlag.AlignLeft, mono=True)
        if guess is not None:
            ok = guess == target
            self.label(p, QRectF(yb.right() - 40, yb.y() + 4, 28, 22), "✓" if ok else "✗", 16,
                       pal.good if ok else pal.bad, Qt.AlignmentFlag.AlignRight, QFont.Weight.Bold)
        self.prob_bars(p, QRectF(yb.x() + 12, yb.y() + 24, yb.width() - 24, yb.height() - 28), probs, vocab, guess,
                       target)
        self.hit(yb, f"y{t}", "softmax")
        self.hover_ring(p, yb, f"y{t}", 14)
        if self.frame.phase == "attn_done":
            loss = self.frame.extra.get("loss", 0.0)
            r = QRectF(rx - 10, 450, 240, 44)
            p.setPen(QPen(pal.accent, 1.4))
            p.setBrush(pal.surface)
            p.drawRoundedRect(r, 12, 12)
            self.label(p, r, f"{ui(self.lang, 'loss')} = {loss:.3f}", 16, pal.text, mono=True)
            self.hit(r, "loss", "loss")

    def _arc(self, p, a: QPointF, b: QPointF, color, strength: float):
        path = QPainterPath(a)
        c1 = QPointF((a.x() + b.x()) / 2, a.y())
        c2 = QPointF((a.x() + b.x()) / 2, b.y())
        path.cubicTo(c1, c2, b)
        c = QColor(color)
        c.setAlphaF(0.25 + 0.7 * max(0.0, min(1.0, strength)))
        p.setPen(QPen(c, 1.0 + 7.0 * max(0.0, min(1.0, strength)), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if 0 <= self.progress < 1 and strength > 0.05:
            self._pulse(p, path, color)
