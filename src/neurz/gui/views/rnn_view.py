"""RNN unrolled in time: one column per letter, memory flowing left to right."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from ...core import data
from ...core.i18n import ui
from .base import DF, F, MF, Canvas


class RNNView(Canvas):
    VW = 1240.0
    VH = 700.0

    X0 = 300.0   # first column centre
    DX = 255.0
    Y_OUT = 105.0
    Y_H = 345.0
    Y_X = 585.0

    def col_x(self, t: int) -> float:
        return self.X0 + t * self.DX

    def set_trace(self, trace) -> None:
        # longer words get a wider virtual canvas; it is scaled to fit the window
        self.VW = max(1240.0, self.X0 + trace.meta["T"] * self.DX - 60)
        super().set_trace(trace)

    def draw(self, p: QPainter) -> None:
        T = self.trace.meta["T"]
        word = self.trace.meta["word"]
        ft = self.frame.t
        pal = self.pal

        # current column band
        if ft >= 0:
            cx = self.col_x(ft)
            band = QRectF(cx - 112, 24, 224, self.VH - 40)
            c = QColor(pal.surface)
            p.setPen(QPen(pal.line, 1))
            p.setBrush(c)
            p.drawRoundedRect(band, 18, 18)
            self.label(p, QRectF(cx - 100, 30, 200, 18), f"t = {ft}", 12, pal.accent, mono=True)

        # row captions on the far left
        for y, txt, concept in ((self.Y_OUT, "y", "softmax"), (self.Y_H, "h", "hidden_state"), (self.Y_X, "x", "one_hot")):
            r = QRectF(14, y - 18, 40, 36)
            self.label(p, r, txt, 22, pal.faint, weight=QFont.Weight.DemiBold)
            self.hit(r, "row_" + txt, concept)

        # initial memory h₋₁
        hin = QRectF(56, self.Y_H - 40, 96, 80)
        self._hcell(p, hin, self.val("h_init"), "h₋₁", "h_init", self.is_active("h_init"))

        for t in range(T):
            cx = self.col_x(t)
            seen = f"x{t}" in self.frame.values
            done = f"h{t}" in self.frame.values
            future = not seen
            p.setOpacity(0.28 if future else 1.0)

            # ---- wires (drawn first so boxes sit on top)
            self.wire(p, [(cx, self.Y_X - 42), (cx, self.Y_H + 52)], f"xh{t}", concept="weights_xh")
            left = 152 if t == 0 else self.col_x(t - 1) + 85
            self.wire(p, [(left, self.Y_H), (cx - 85, self.Y_H)], f"hh{t}", concept="weights_hh")
            self.wire(p, [(cx, self.Y_H - 52), (cx, self.Y_OUT + 78)], f"hy{t}", concept="weights_hy")
            # weight tags on the wires
            self._tag(p, QPointF(cx + 40, (self.Y_X + self.Y_H) / 2 + 6), "W_xh", f"xh{t}", "weights_xh")
            self._tag(p, QPointF((left + cx - 85) / 2, self.Y_H - 22), "W_hh", f"hh{t}", "weights_hh")
            self._tag(p, QPointF(cx + 40, (self.Y_H + self.Y_OUT) / 2 + 12), "W_hy", f"hy{t}", "weights_hy")

            # ---- input x_t
            xr = QRectF(cx - 80, self.Y_X - 40, 160, 76)
            self._card(p, xr, f"x{t}", self.is_active(f"x{t}"))
            self.label(p, QRectF(xr.x() + 10, xr.y() + 6, 60, 18), f"x{t}", 12, pal.muted, Qt.AlignmentFlag.AlignLeft, mono=True)
            self.label(p, QRectF(xr.right() - 50, xr.y() + 2, 40, 24), f"'{word[t]}'", 17, pal.text,
                       Qt.AlignmentFlag.AlignRight, QFont.Weight.DemiBold, mono=True)
            self.vector(p, QRectF(xr.x() + 12, xr.y() + 32, xr.width() - 24, 26), self.val(f"x{t}"),
                        digits=0, labels=None)
            self.hit(xr, f"x{t}", "one_hot")
            self.hover_ring(p, xr, f"x{t}")
            self.label(p, QRectF(cx - 80, xr.bottom() + 6, 160, 18), "  ".join(self.trace.meta["vocab"]), 11,
                       pal.faint, mono=True)

            # ---- hidden h_t
            hr = QRectF(cx - 85, self.Y_H - 52, 170, 104)
            self._hcell(p, hr, self.val(f"h{t}") if done else self._partial(t), f"h{t}", f"h{t}",
                        self.is_active(f"h{t}"), sub=self._hsub(t))

            # ---- output y_t
            yr = QRectF(cx - 85, self.Y_OUT - 78, 170, 156)
            self._card(p, yr, f"y{t}", self.is_active(f"y{t}"))
            probs = self.val(f"p{t}")
            target = self.trace.meta["targets"][t]
            guess = None if probs is None else int(probs.argmax())
            self.label(p, QRectF(yr.x() + 10, yr.y() + 6, 80, 18), f"y{t}", 12, pal.muted, Qt.AlignmentFlag.AlignLeft, mono=True)
            if guess is not None:
                ok = guess == target
                self.label(p, QRectF(yr.right() - 70, yr.y() + 4, 60, 22), "✓" if ok else "✗", 16,
                           pal.good if ok else pal.bad, Qt.AlignmentFlag.AlignRight, QFont.Weight.Bold)
            self.prob_bars(p, QRectF(yr.x() + 12, yr.y() + 24, yr.width() - 24, yr.height() - 28), probs,
                           self.trace.meta["vocab"], guess, target)
            self.hit(yr, f"y{t}", "softmax")
            self.hover_ring(p, yr, f"y{t}")
            p.setOpacity(1.0)

        # finished: loss badge
        if self.frame.phase.endswith("_done"):
            loss = self.frame.extra.get("loss", 0.0)
            r = QRectF(self.VW - 250, self.VH - 64, 230, 44)
            p.setPen(QPen(pal.accent, 1.4))
            p.setBrush(pal.surface)
            p.drawRoundedRect(r, 12, 12)
            self.label(p, r, f"{ui(self.lang, 'loss')} = {loss:.3f}", 16, pal.text, mono=True)
            self.hit(r, "loss", "loss")

    # ------------------------------------------------------------------ helpers
    def _partial(self, t):
        """While h_t is being built, show the pre-activation a_t (or nothing)."""
        for k in (f"a{t}",):
            v = self.val(k)
            if v is not None:
                return v
        return None

    def _hsub(self, t) -> str:
        ph = self.frame.phase
        if self.frame.t != t:
            return "tanh"
        return {"rnn_wx": "W_xh·x", "rnn_wh": "+ W_hh·h", "rnn_sum": "a = Σ + b", "rnn_tanh": "tanh(a)"}.get(ph, "tanh")

    def _card(self, p, rect, element, on):
        pal = self.pal
        if on:
            self.glow(p, rect.center(), rect.width() * 0.75, pal.accent, 0.16)
        p.setPen(QPen(pal.accent if on else pal.line2, 1.5 if on else 1.1))
        p.setBrush(pal.surface2 if not on else pal.raised)
        p.drawRoundedRect(rect, 14, 14)

    def _hcell(self, p, rect, values, title, element, on, sub="tanh"):
        pal = self.pal
        if on:
            self.glow(p, rect.center(), rect.width() * 0.85, pal.h, 0.25)
        p.setPen(QPen(pal.h if on else pal.line2, 1.8 if on else 1.2))
        p.setBrush(pal.raised)
        p.drawRoundedRect(rect, 16, 16)
        self.label(p, QRectF(rect.x() + 12, rect.y() + 8, 80, 18), title, 13, pal.h, Qt.AlignmentFlag.AlignLeft,
                   QFont.Weight.DemiBold, mono=True)
        if sub and rect.width() > 120:
            self.label(p, QRectF(rect.right() - 92, rect.y() + 8, 80, 18), sub, 11, pal.muted, Qt.AlignmentFlag.AlignRight, mono=True)
        self.vector(p, QRectF(rect.x() + 12, rect.y() + 36, rect.width() - 24, rect.height() - 50), values)
        self.hit(rect, element, "hidden_state")
        self.hover_ring(p, rect, element, 16)

    def _tag(self, p, pt: QPointF, text: str, wire_key: str, concept: str):
        on = self.wire_on(wire_key)
        p.setFont(MF(11))
        w = 48
        r = QRectF(pt.x() - w / 2, pt.y() - 10, w, 20)
        self.hit(r, "tag_" + wire_key, concept)
        p.setPen(QPen(self.pal.accent if on else self.pal.line, 1))
        p.setBrush(self.pal.bg)
        p.drawRoundedRect(r, 6, 6)
        p.setPen(self.pal.accent if on else self.pal.muted)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
