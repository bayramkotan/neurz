"""The four sequence networks written with the autograd engine: loss, gradients
of every hidden state (back-propagation through time) and in-app training.

The traced runs in ``models.py`` use plain NumPy so every number can be shown;
this module only adds what needs derivatives.
"""
from __future__ import annotations

import numpy as np

from .autograd import T, concat, cross_entropy, mean, stack

HIDDEN = 4
D_ATTN = 4
MAX_T = 12


def shapes(model: str, V: int) -> dict[str, tuple[int, ...]]:
    H = HIDDEN
    if model == "rnn":
        return {"W_xh": (H, V), "W_hh": (H, H), "b_h": (H,), "W_hy": (V, H), "b_y": (V,)}
    if model == "lstm":
        s = {}
        for g in "figo":
            s[f"W_{g}"] = (H, H + V)
            s[f"b_{g}"] = (H,)
        s.update({"W_hy": (V, H), "b_y": (V,)})
        return s
    if model == "gru":
        s = {}
        for g in "rzh":
            s[f"W_{g}"] = (H, H + V)
            s[f"b_{g}"] = (H,)
        s.update({"W_hy": (V, H), "b_y": (V,)})
        return s
    if model == "attn":
        d = D_ATTN
        return {"E": (V, d), "P": (MAX_T, d), "W_q": (d, d), "W_k": (d, d), "W_v": (d, d),
                "W_o": (V, d), "b_o": (V,)}
    if model == "cnn":
        return {"W_d": (3, 18), "b_d": (3,)}
    raise ValueError(model)


def init(model: str, V: int, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for k, shp in shapes(model, V).items():
        if k.startswith("b"):
            out[k] = np.zeros(shp)
        else:
            out[k] = rng.normal(0, 0.6 if model != "attn" else 0.5, shp)
    return out


# ------------------------------------------------------------------ forward with autograd
def forward(model: str, P: dict[str, T], xs: list[np.ndarray], ys: list[int]):
    """Returns (loss, states) where states[t] holds the T nodes of step t."""
    H = HIDDEN
    states = []
    losses = []
    if model == "attn":
        n = len(xs)
        X = stack([P["E"].T_ @ T(x) + P["P"][t] for t, x in enumerate(xs)])     # n×d
        Q = X @ P["W_q"].T_
        K = X @ P["W_k"].T_
        Vv = X @ P["W_v"].T_
        S = (Q @ K.T_) * (1.0 / np.sqrt(D_ATTN))
        mask = np.tril(np.ones((n, n), dtype=bool))
        A = S.softmax_rows(mask)
        O = A @ Vv
        for t in range(n):
            logits = P["W_o"] @ (O[t] + X[t]) + P["b_o"]
            losses.append(cross_entropy(logits, ys[t]))
            states.append({"x": X[t], "o": O[t], "logits": logits})
        return mean(losses), states, {"A": A, "S": S, "Q": Q, "K": K, "V": Vv, "X": X}
    h = T(np.zeros(H))
    c = T(np.zeros(H))
    for x, y in zip(xs, ys):
        xt = T(x)
        st = {}
        if model == "rnn":
            h = (P["W_xh"] @ xt + P["W_hh"] @ h + P["b_h"]).tanh()
        elif model == "lstm":
            v = concat([h, xt])
            f = (P["W_f"] @ v + P["b_f"]).sigmoid()
            i = (P["W_i"] @ v + P["b_i"]).sigmoid()
            g = (P["W_g"] @ v + P["b_g"]).tanh()
            o = (P["W_o"] @ v + P["b_o"]).sigmoid()
            c = f * c + i * g
            h = o * c.tanh()
            st["c"] = c
        else:
            v = concat([h, xt])
            r = (P["W_r"] @ v + P["b_r"]).sigmoid()
            z = (P["W_z"] @ v + P["b_z"]).sigmoid()
            hc = (P["W_h"] @ concat([r * h, xt]) + P["b_h"]).tanh()
            h = (1.0 - z) * h + z * hc
        st["h"] = h
        logits = P["W_hy"] @ h + P["b_y"]
        st["logits"] = logits
        states.append(st)
        losses.append(cross_entropy(logits, y))
    return mean(losses), states, {}


def _wrap(W):
    return {k: T(np.array(v, dtype=float), name=k) for k, v in W.items()}


def loss_and_grads(model: str, W: dict[str, np.ndarray], xs, ys):
    """Loss, parameter gradients and the gradient reaching every hidden state."""
    P = _wrap(W)
    loss, states, extra = forward(model, P, xs, ys)
    loss.backward()
    grads = {k: p.g.copy() for k, p in P.items()}
    per_step = []
    for st in states:
        d = {}
        for key in ("h", "c", "o", "x"):
            if key in st:
                d["d" + key] = st[key].g.copy()
        per_step.append(d)
    return float(loss.v), grads, per_step, extra


def train(model: str, W: dict[str, np.ndarray], xs, ys, steps: int = 300, lr: float = 0.05,
          callback=None) -> tuple[dict[str, np.ndarray], list[float]]:
    """Adam on the autograd gradients; returns new weights and the loss after every step."""
    W = {k: np.array(v, dtype=float) for k, v in W.items()}
    m = {k: np.zeros_like(v) for k, v in W.items()}
    s = {k: np.zeros_like(v) for k, v in W.items()}
    hist = []
    for it in range(1, steps + 1):
        loss, g, _, _ = loss_and_grads(model, W, xs, ys)
        hist.append(loss)
        for k in W:
            gk = np.clip(g[k], -5, 5)
            m[k] = 0.9 * m[k] + 0.1 * gk
            s[k] = 0.999 * s[k] + 0.001 * gk * gk
            W[k] -= lr * (m[k] / (1 - 0.9 ** it)) / (np.sqrt(s[k] / (1 - 0.999 ** it)) + 1e-8)
        if callback is not None and callback(it, loss, W) is False:
            break
    return W, hist
