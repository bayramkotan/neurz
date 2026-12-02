"""RNN, LSTM, GRU and attention on the same word, one row each: confidence in the
right letter, hidden state and the gradient reaching back to every step."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from ...core import data, models, nets
from ...core.i18n import ui
from ...core.trace import Frame, Trace
from .base import Canvas

ROWS = ["rnn", "lstm", "gru", "attn"]
TITLES = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "attn": "Attention"}


def build_compare(word: str, trained: bool, seed: int) -> Trace:
    word = data.clean_word(word)
    xs, ys = data.sequence(word)
    T = len(xs)
    rows = {}
    for m in ROWS:
        W = data.weights(m, trained, seed, word)
        if m == "attn":
            ps, *_ = models.attn_forward(W, xs)
            H = None
        else:
            fwd = {"rnn": models.rnn_forward, "lstm": models.lstm_forward, "gru": models.gru_forward}[m](W, xs)
            hs, ps = fwd[0], fwd[-1]
            H = np.stack(hs)
        loss, _, per_step, _ = nets.loss_and_grads(m, W, xs, ys)
        gn = np.array([np.linalg.norm(d.get("dh", d.get("dx", np.zeros(1)))) for d in per_step])
        rows[m] = {"pc": np.array([p[y] for p, y in zip(ps, ys)]), "H": H, "gn": gn, "loss": loss,
                   "guess": [int(np.argmax(p)) for p in ps]}
    frames = [Frame("cmp_start", -1, [], [], {}, "L = −(1/T) Σ log p_t[y_t]", "compare")]
    for t in range(T):
        f = "   ".join(f"{TITLES[m]}: p('{word[t+1]}') = {rows[m]['pc'][t]:.2f}" for m in ROWS)
        frames.append(Frame("cmp_step", t, [], [], {}, f, "compare"))
    return Trace("compare", frames, {"T": T, "word": word, "vocab": data.vocab_for(word), "rows": rows,
                                     "targets": ys})


class CompareView(Canvas):
    VW = 1300.0
    VH = 720.0

    def draw(self, p: QPainter) -> None:
        pal = self.pal
        meta = self.trace.meta
        T, word, rows = meta["T"], meta["word"], meta["rows"]
        ft = self.frame.t
        x0, colw = 230.0, min(150.0, 1040.0 / T)
        top = 64.0
        rowh = 150.0
        for t in range(T):
            x = x0 + t * colw
            cur = t == ft
            if cur:
                p.setPen(QPen(pal.line, 1))
                p.setBrush(pal.surface)
                p.drawRoundedRect(QRectF(x - 6, top - 44, colw - 4, 4 * rowh + 40), 14, 14)
            self.label(p, QRectF(x, top - 38, colw - 16, 20), f"'{word[t]}' → '{word[t+1]}'", 13,
                       pal.accent if cur else pal.muted, weight=QFont.Weight.DemiBold, mono=True)
            self.hit(QRectF(x, top - 40, colw - 16, 24), f"step{t}", "timestep")
        legend = (f"▮ {ui(self.lang, 'p_correct')}    ▮ {ui(self.lang, 'hidden')}    "
                  f"▮ {ui(self.lang, 'grad_norm')}")
        self.label(p, QRectF(x0, self.VH - 34, 900, 18), legend, 11, pal.faint, Qt.AlignmentFlag.AlignLeft)
        violet = QColor("#B48CFF") if pal.name not in ("paper", "sepia") else QColor("#6A3FC0")
        for r, m in enumerate(ROWS):
            d = rows[m]
            y = top + r * rowh
            card = QRectF(24, y, 180, rowh - 14)
            p.setPen(QPen(pal.line2, 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(card, 12, 12)
            self.label(p, QRectF(card.x() + 14, y + 12, 160, 22), TITLES[m], 17, pal.text, Qt.AlignmentFlag.AlignLeft,
                       QFont.Weight.DemiBold)
            self.label(p, QRectF(card.x() + 14, y + 40, 160, 18), f"{ui(self.lang, 'loss')} = {d['loss']:.3f}", 12,
                       pal.muted, Qt.AlignmentFlag.AlignLeft, mono=True)
            ok = sum(g == t for g, t in zip(d["guess"], meta["targets"]))
            self.label(p, QRectF(card.x() + 14, y + 62, 160, 18), f"✓ {ok}/{T}", 12,
                       pal.good if ok == T else pal.bad, Qt.AlignmentFlag.AlignLeft, mono=True)
            self.hit(card, "row_" + m, {"attn": "attention"}.get(m, m))
            gmax = float(np.max(d["gn"])) if d["gn"].size else 1.0
            for t in range(T):
                x = x0 + t * colw
                dim = ft >= 0 and t > ft
                p.setOpacity(0.3 if dim else 1.0)
                bw = colw * 0.28
                track = QRectF(x, y + 6, bw, rowh - 34)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(track, 5, 5)
                v = float(d["pc"][t])
                hh = max(2.0, track.height() * v)
                p.setBrush(pal.good if d["guess"][t] == meta["targets"][t] else pal.bad)
                p.drawRoundedRect(QRectF(x, track.bottom() - hh, bw, hh), 5, 5)
                self.label(p, QRectF(x - 8, track.bottom() + 2, bw + 16, 14), f"{v:.2f}", 9.5, pal.text, mono=True)
                if d["H"] is not None:
                    self.vector(p, QRectF(x + bw + 8, y + 10, colw * 0.22, rowh - 44), d["H"][t], horizontal=False,
                                show_numbers=False)
                g = float(d["gn"][t])
                gh = max(2.0, (rowh - 44) * g / (gmax + 1e-12))
                gx = x + bw + 16 + colw * 0.22
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(QRectF(gx, y + 10, colw * 0.12, rowh - 44), 4, 4)
                p.setBrush(violet)
                p.drawRoundedRect(QRectF(gx, y + 10 + (rowh - 44) - gh, colw * 0.12, gh), 4, 4)
                p.setOpacity(1.0)
            self.hit(QRectF(x0, y, T * colw, rowh - 14), "grid_" + m, "compare")
