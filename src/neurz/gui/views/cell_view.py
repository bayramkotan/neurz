"""LSTM and GRU drawn as one big cell, the way they are usually taught:
gates as coloured boxes, ⊙/+ as round operators, memory lines with travelling pulses."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from ...core import data
from .base import F, MF, Canvas


class CellBase(Canvas):
    VW = 1240.0
    VH = 720.0
    CELL = QRectF(190, 150, 830, 400)
    PORT_L = 22.0
    PORT_R = 1218.0

    def gate_colors(self):
        return {}

    # ------------------------------------------------------------------ shared furniture
    def frame_cell(self, p: QPainter, title: str) -> None:
        pal = self.pal
        r = self.CELL
        p.setPen(QPen(pal.line2, 1.4))
        p.setBrush(pal.surface)
        p.drawRoundedRect(r, 30, 30)
        self.label(p, QRectF(r.x() + 22, r.bottom() - 34, 300, 22), title, 12, pal.faint,
                   Qt.AlignmentFlag.AlignLeft, QFont.Weight.DemiBold)
        self.hit(QRectF(r.x() + 16, r.bottom() - 36, 160, 26), "cell_title", self.trace.model)

    def timeline(self, p: QPainter) -> None:
        """Letter chips along the top-left: which step are we on, what was read so far."""
        pal = self.pal
        word = self.trace.meta["word"]
        T = self.trace.meta["T"]
        x0, y0 = 40.0, 34.0
        self.label(p, QRectF(x0, y0 - 24, 200, 16), "t →", 11, pal.faint, Qt.AlignmentFlag.AlignLeft, mono=True)
        step = min(92.0, 930.0 / max(1, T))
        for t in range(T):
            r = QRectF(x0 + t * step, y0, step - 10, 64)
            cur = t == self.frame.t
            seen = f"x{t}" in self.frame.values
            p.setPen(QPen(pal.accent if cur else pal.line, 1.4 if cur else 1))
            p.setBrush(pal.raised if cur else pal.surface)
            p.drawRoundedRect(r, 11, 11)
            p.setOpacity(1.0 if seen else 0.35)
            self.label(p, QRectF(r.x() + 8, r.y() + 4, 30, 20), f"'{word[t]}'", 14, pal.text,
                       Qt.AlignmentFlag.AlignLeft, QFont.Weight.DemiBold, mono=True)
            self.label(p, QRectF(r.right() - 40, r.y() + 5, 32, 18), f"→{word[t+1]}", 11, pal.muted,
                       Qt.AlignmentFlag.AlignRight, mono=True)
            h = self.val(f"h{t}")
            self.vector(p, QRectF(r.x() + 8, r.y() + 30, r.width() - 16, 12), h, show_numbers=False)
            c = self.val(f"c{t}")
            if self.trace.model == "lstm":
                self.vector(p, QRectF(r.x() + 8, r.y() + 46, r.width() - 16, 10), c, show_numbers=False,
                            scale=2.0)
            p.setOpacity(1.0)
            self.hit(r, f"step{t}", "timestep")
            self.hover_ring(p, r, f"step{t}", 11)

    def output_box(self, p: QPainter, wire_x: float, wire_from_y: float) -> None:
        pal = self.pal
        r = QRectF(1000, 4, 216, 132)
        on = self.is_active("y")
        if on:
            self.glow(p, r.center(), 150, pal.accent, 0.15)
        p.setPen(QPen(pal.accent if on else pal.line2, 1.5 if on else 1.1))
        p.setBrush(pal.surface2)
        p.drawRoundedRect(r, 14, 14)
        t = max(0, self.frame.t)
        probs = self.val("p")
        target = self.trace.meta["targets"][t] if self.frame.t >= 0 else None
        guess = None if probs is None else int(probs.argmax())
        self.label(p, QRectF(r.x() + 12, r.y() + 6, 100, 18), f"y{t} = softmax", 12, pal.muted,
                   Qt.AlignmentFlag.AlignLeft, mono=True)
        if guess is not None:
            ok = guess == target
            self.label(p, QRectF(r.right() - 40, r.y() + 4, 28, 22), "✓" if ok else "✗", 16,
                       pal.good if ok else pal.bad, Qt.AlignmentFlag.AlignRight, QFont.Weight.Bold)
        self.prob_bars(p, QRectF(r.x() + 12, r.y() + 22, r.width() - 24, r.height() - 26), probs, self.trace.meta["vocab"],
                       guess, target)
        self.hit(r, "y", "softmax")
        self.hover_ring(p, r, "y", 14)

    def _p_is_current(self) -> bool:
        idx = self.index
        ph = self.frame.phase
        return ph.endswith("_output") or ph.endswith("_done") or (
            self.frame.t >= 0 and f"p{self.frame.t}" in self.frame.values)

    def input_box(self, p: QPainter, cx: float) -> None:
        pal = self.pal
        word = self.trace.meta["word"]
        t = max(0, self.frame.t)
        r = QRectF(cx - 95, 600, 190, 78)
        on = self.is_active("x")
        p.setPen(QPen(pal.accent if on else pal.line2, 1.5 if on else 1.1))
        p.setBrush(pal.surface2)
        p.drawRoundedRect(r, 14, 14)
        self.label(p, QRectF(r.x() + 12, r.y() + 6, 60, 18), f"x{t}", 12, pal.muted, Qt.AlignmentFlag.AlignLeft, mono=True)
        if self.frame.t >= 0:
            self.label(p, QRectF(r.right() - 60, r.y() + 3, 48, 22), f"'{word[t]}'", 16, pal.text,
                       Qt.AlignmentFlag.AlignRight, QFont.Weight.DemiBold, mono=True)
        self.vector(p, QRectF(r.x() + 12, r.y() + 32, r.width() - 24, 26), self.val("x"), digits=0)
        self.hit(r, "x", "one_hot")
        self.hover_ring(p, r, "x", 14)

    def port(self, p: QPainter, x: float, y: float, base: str, sub: str, key: str, concept: str, color: QColor,
             right: bool = False, scale: float = 1.0, below: bool = False) -> None:
        """Vector read-out sitting on a memory line at the cell's edge (left: previous step, right: this step)."""
        w = 124.0
        x0 = self.PORT_R - w if right else 22.0
        vy = y + 12 if below else y - 36
        r = QRectF(x0, vy, w, 26)
        ly = (vy + 26 + 20) if below else (vy - 8)
        self.sym(p, x0 + (w if right else 0), ly, base, sub, color, 15, right=right)
        self.vector(p, r, self.val(key), scale=scale)
        hr = QRectF(x0, min(vy, ly - 18), w, 52)
        self.hit(hr, key, concept)
        self.hover_ring(p, hr, key, 8)

    def gate_vec(self, p: QPainter, cx: float, y: float, key: str, color: QColor, unit: bool = True,
                 w: float = 112) -> None:
        r = QRectF(cx - w / 2, y, w, 24)
        self.vector(p, r, self.val(key), unit_color=color if unit else None, digits=2)

    def junction(self, p, x, y, on: bool):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.pal.accent if on else self.pal.wire)
        p.drawEllipse(QPointF(x, y), 4.5, 4.5)


class LSTMView(CellBase):
    YC = 210.0     # cell-state line
    YB = 490.0     # bus line ([h, x])
    YG = 395.0     # gate row

    def draw(self, p: QPainter) -> None:
        pal = self.pal
        self.timeline(p)
        self.frame_cell(p, "LSTM")
        GX = {"f": 340.0, "i": 480.0, "g": 600.0, "o": 760.0}
        col = {"f": pal.f, "i": pal.i, "g": pal.g, "o": pal.o}
        yc, yb, yg = self.YC, self.YB, self.YG
        mul_f = (GX["f"], yc)
        add_c = (GX["g"], yc)
        mul_i = (GX["g"], 300.0)
        tanh_c = (880.0, 300.0)
        mul_o = (880.0, yg)
        cx_in = 260.0

        # ---------------- wires
        self.wire(p, [(self.PORT_L, yc), (mul_f[0] - 16, yc)], "w_c_in", pal.c, 3.2, concept="cell_state")
        self.wire(p, [(mul_f[0] + 16, yc), (add_c[0] - 16, yc)], "w_c_mid", pal.c, 3.2, concept="cell_state")
        self.wire(p, [(add_c[0] + 16, yc), (self.PORT_R, yc)], "w_c_out", pal.c, 3.2, concept="cell_state")
        self.wire(p, [(tanh_c[0], yc), (tanh_c[0], tanh_c[1] - 18)], "w_c_down", pal.c, concept="tanh")
        self.wire(p, [(self.PORT_L, yb), (cx_in - 6, yb)], "w_hprev", pal.h, concept="hidden_state", arrow=False)
        self.wire(p, [(cx_in, 600), (cx_in, yb + 6)], "w_x", None, concept="one_hot", arrow=False)
        self.wire(p, [(cx_in, yb), (GX["o"], yb)], "w_concat", None, concept="concat", arrow=False)
        for g in "figo":
            self.wire(p, [(GX[g], yb), (GX[g], yg + 26)], f"w_to_{g}", col[g], concept="concat")
        self.wire(p, [(GX["f"], yg - 26), (GX["f"], yc + 16)], "w_f_up", pal.f, concept="forget_gate")
        self.wire(p, [(GX["i"], yg - 26), (GX["i"], mul_i[1]), (mul_i[0] - 16, mul_i[1])], "w_i_up", pal.i,
                  concept="input_gate")
        self.wire(p, [(GX["g"], yg - 26), (GX["g"], mul_i[1] + 16)], "w_g_up", pal.g, concept="candidate")
        self.wire(p, [(mul_i[0], mul_i[1] - 16), (add_c[0], yc + 16)], "w_ig", pal.i, concept="input_gate")
        self.wire(p, [(GX["o"] + 44, yg), (mul_o[0] - 16, yg)], "w_o_up", pal.o, concept="output_gate")
        self.wire(p, [(tanh_c[0], tanh_c[1] + 18), (mul_o[0], yg - 16)], "w_tanh_mul", pal.c, concept="tanh")
        self.wire(p, [(mul_o[0], yg + 16), (mul_o[0], yb), (self.PORT_R, yb)], "w_h_out", pal.h, concept="hidden_state")
        self.wire(p, [(1060, yb), (1060, 138)], "w_h_up", pal.h, concept="weights_hy")
        self.junction(p, cx_in, yb, self.wire_on("w_concat"))
        self.junction(p, 1060, yb, self.wire_on("w_h_up"))
        self.hit(QRectF(cx_in - 12, yb - 12, 24, 24), "concat", "concat")

        # ---------------- gates
        names = {"f": ("σ", "forget"), "i": ("σ", "input"), "g": ("tanh", "c̃"), "o": ("σ", "output")}
        concepts = {"f": "forget_gate", "i": "input_gate", "g": "candidate", "o": "output_gate"}
        for g in "figo":
            r = QRectF(GX[g] - 44, yg - 26, 88, 52)
            self.node_box(p, r, names[g][0], col[g], f"gate_{g}", concepts[g], names[g][1])
            self.gate_vec(p, GX[g], yg + 34, g, col[g], unit=(g != "g"), w=92)

        # ---------------- operators
        self.op_node(p, mul_f, "×", "mul_f", "hadamard", pal.f)
        self.op_node(p, add_c, "+", "add_c", "cell_state", pal.c)
        self.op_node(p, mul_i, "×", "mul_i", "hadamard", pal.i)
        self.op_node(p, mul_o, "×", "mul_o", "hadamard", pal.o)
        self._tanh_pill(p, tanh_c, "tanh_c")

        # small value read-outs next to operators
        self.vector(p, QRectF(mul_f[0] - 46, yc - 50, 92, 16), self.val("fc"), scale=2.0)
        self.vector(p, QRectF(mul_i[0] + 26, mul_i[1] - 8, 92, 16), self.val("ig"))
        self.vector(p, QRectF(tanh_c[0] + 26, tanh_c[1] - 8, 92, 16), self.val("tc"))

        # ---------------- ports
        self.port(p, 0, yc, "c", "t−1", "c_prev", "cell_state", pal.c, scale=2.0)
        self.port(p, 0, yb, "h", "t−1", "h_prev", "hidden_state", pal.h, below=True)
        self.port(p, 0, yc, "c", "t", "c", "cell_state", pal.c, right=True, scale=2.0)
        self.port(p, 0, yb, "h", "t", "h", "hidden_state", pal.h, right=True, below=True)
        self.label(p, QRectF(self.CELL.x() + 300, yc - 30, 300, 18), "cell state  ·  c", 11, pal.c,
                   Qt.AlignmentFlag.AlignLeft, QFont.Weight.Medium, mono=True)

        self.input_box(p, cx_in)
        self.output_box(p, 1110, 158)

    def _tanh_pill(self, p, center, element):
        c = QPointF(*center)
        on = self.is_active(element)
        r = QRectF(c.x() - 28, c.y() - 16, 56, 32)
        if on:
            self.glow(p, c, 60, self.pal.c, 0.35)
        p.setPen(QPen(self.pal.c if on else self.pal.line2, 1.5))
        p.setBrush(self.pal.c if on else self.pal.raised)
        p.drawRoundedRect(r, 16, 16)
        p.setPen(QColor("#121418") if on else self.pal.text)
        p.setFont(F(13, QFont.Weight.DemiBold))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, "tanh")
        self.hit(r, element, "tanh")
        self.hover_ring(p, r, element, 16)


class GRUView(CellBase):
    YH = 210.0     # hidden-state line on top
    YB = 490.0
    YG = 395.0

    def draw(self, p: QPainter) -> None:
        pal = self.pal
        self.timeline(p)
        self.frame_cell(p, "GRU")
        yh, yb, yg = self.YH, self.YB, self.YG
        GX = {"r": 380.0, "z": 540.0, "h": 860.0}
        mul_r = (380.0, 300.0)
        one_minus = (660.0, 300.0)
        mul_keep = (660.0, yh)
        add_h = (860.0, yh)
        mul_new = (860.0, 300.0)
        cx_in = 260.0
        drop_x = 230.0

        # ---------------- wires
        self.wire(p, [(self.PORT_L, yh), (mul_keep[0] - 16, yh)], "w_h_top", pal.h, 3.2, concept="hidden_state")
        self.wire(p, [(mul_keep[0] + 16, yh), (add_h[0] - 16, yh)], "w_keep", pal.h, 3.2, concept="gru_mix")
        self.wire(p, [(add_h[0] + 16, yh), (self.PORT_R, yh)], "w_h_out", pal.h, 3.2, concept="hidden_state")
        self.wire(p, [(drop_x, yh), (drop_x, yb), (cx_in - 6, yb)], "w_hprev", pal.h, concept="hidden_state", arrow=False)
        self.wire(p, [(310, yh), (310, mul_r[1]), (mul_r[0] - 16, mul_r[1])], "w_h_to_r", pal.h, concept="reset_gate")
        self.wire(p, [(cx_in, 600), (cx_in, yb + 6)], "w_x", None, concept="one_hot", arrow=False)
        self.wire(p, [(cx_in, yb), (GX["h"], yb), (GX["h"], yg + 26)], "w_x_to_h", None, concept="gru_candidate")
        self.wire(p, [(cx_in, yb), (GX["z"], yb)], "w_concat", None, concept="concat", arrow=False)
        self.wire(p, [(GX["r"], yb), (GX["r"], yg + 26)], "w_to_r", pal.r, concept="concat")
        self.wire(p, [(GX["z"], yb), (GX["z"], yg + 26)], "w_to_z", pal.z, concept="concat")
        self.wire(p, [(GX["r"], yg - 26), (mul_r[0], mul_r[1] + 16)], "w_r_out", pal.r, concept="reset_gate")
        self.wire(p, [(mul_r[0] + 16, mul_r[1]), (760, mul_r[1]), (760, yg), (GX["h"] - 46, yg)], "w_rh_to_h",
                  pal.r, concept="gru_candidate")
        self.wire(p, [(GX["z"], yg - 26), (GX["z"], 345), (one_minus[0], 345), (one_minus[0], one_minus[1] + 16)],
                  "w_z_out", pal.z, concept="update_gate")
        self.wire(p, [(one_minus[0], one_minus[1] - 16), (mul_keep[0], yh + 16)], "w_z_keep", pal.z, concept="update_gate")
        self.wire(p, [(one_minus[0], 345), (800, 345), (800, mul_new[1]), (mul_new[0] - 16, mul_new[1])], "w_z_new",
                  pal.z, concept="update_gate")
        self.wire(p, [(GX["h"], yg - 26), (mul_new[0], mul_new[1] + 16)], "w_hc_up", pal.g, concept="gru_candidate")
        self.wire(p, [(mul_new[0], mul_new[1] - 16), (add_h[0], yh + 16)], "w_new", pal.g, concept="gru_mix")
        self.wire(p, [(1060, yh), (1060, 138)], "w_h_up", pal.h, concept="weights_hy")
        self.junction(p, cx_in, yb, self.wire_on("w_concat"))
        self.junction(p, drop_x, yh, self.wire_on("w_hprev"))
        self.junction(p, 310, yh, self.wire_on("w_h_to_r"))
        self.junction(p, one_minus[0], 345, self.wire_on("w_z_out"))
        self.junction(p, 1060, yh, self.wire_on("w_h_up"))
        self.hit(QRectF(cx_in - 12, yb - 12, 24, 24), "concat", "concat")

        # mix-in of the new-step wires drawn by the trace under different keys
        # ---------------- gates
        self.node_box(p, QRectF(GX["r"] - 44, yg - 26, 88, 52), "σ", pal.r, "gate_r", "reset_gate", "reset")
        self.gate_vec(p, GX["r"], yg + 34, "r", pal.r)
        self.node_box(p, QRectF(GX["z"] - 44, yg - 26, 88, 52), "σ", pal.z, "gate_z", "update_gate", "update")
        self.gate_vec(p, GX["z"], yg + 34, "z", pal.z)
        self.node_box(p, QRectF(GX["h"] - 44, yg - 26, 88, 52), "tanh", pal.g, "gate_h", "gru_candidate", "h̃")
        self.gate_vec(p, GX["h"] + 0, yg + 34, "hc", pal.g, unit=False)

        # ---------------- operators
        self.op_node(p, mul_r, "×", "mul_r", "hadamard", pal.r)
        self.op_node(p, one_minus, "1−", "one_minus", "update_gate", pal.z)
        self.op_node(p, mul_keep, "×", "mul_keep", "gru_mix", pal.z)
        self.op_node(p, mul_new, "×", "mul_new", "gru_mix", pal.g)
        self.op_node(p, add_h, "+", "add_h", "gru_mix", pal.h)
        self.vector(p, QRectF(mul_r[0] + 22, mul_r[1] - 30, 92, 16), self.val("rh"))
        self.vector(p, QRectF(mul_keep[0] - 46, yh - 50, 92, 16), self.val("keep"))
        self.vector(p, QRectF(mul_new[0] + 26, mul_new[1] - 8, 92, 16), self.val("new"))

        # ---------------- ports
        self.port(p, 0, yh, "h", "t−1", "h_prev", "hidden_state", pal.h)
        self.port(p, 0, yh, "h", "t", "h", "hidden_state", pal.h, right=True, below=True)
        self.input_box(p, cx_in)
        self.output_box(p, 1110, 158)

    def wire_on(self, key: str) -> bool:
        # the z-to-mix branches light up together with the mix step
        if key in ("w_z_keep", "w_z_new") and self.frame is not None and self.frame.phase == "gru_mix":
            return True
        if key == "w_z_out" and self.frame is not None and self.frame.phase == "gru_mix":
            return True
        return super().wire_on(key)
