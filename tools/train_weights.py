"""Train the small demo networks and write src/neurz/core/weights.json.

Sequence models learn to predict the next letter of "neurz"; the CNN's dense
layer learns to tell vertical bars, horizontal bars and plus signs apart.
Gradients are taken by central finite differences: slow for big networks but
fine for these few hundred weights, and it keeps the trainer free of any deep
learning library so every step can be read.

    python tools/train_weights.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurz.core import data, models  # noqa: E402


def seq_loss(model, W):
    xs, ys = data.sequence()
    if model == "rnn":
        _, ps = models.rnn_forward(W, xs)
    elif model == "lstm":
        _, _, ps = models.lstm_forward(W, xs)
    else:
        _, ps = models.gru_forward(W, xs)
    return -np.mean([np.log(p[y] + 1e-12) for p, y in zip(ps, ys)])


def cnn_set():
    X, Y = [], []
    for k, kind in enumerate(data.CNN_CLASSES):
        for pos in range(2, 6):
            img = data.bar_image(kind, pos)
            X.append(models.cnn_forward({"W_d": np.zeros((3, 18)), "b_d": np.zeros(3)}, img)[3])
            Y.append(k)
    return np.array(X), np.array(Y)


def cnn_loss(W, X, Y):
    tot = 0.0
    for x, y in zip(X, Y):
        tot -= np.log(models.softmax(W["W_d"] @ x + W["b_d"])[y] + 1e-12)
    return tot / len(Y) + 1e-3 * np.sum(W["W_d"] ** 2)


def adam(loss_fn, W, steps=600, lr=0.05, eps=1e-4):
    m = {k: np.zeros_like(v) for k, v in W.items()}
    s = {k: np.zeros_like(v) for k, v in W.items()}
    for it in range(1, steps + 1):
        for k, v in W.items():
            g = np.zeros_like(v)
            flat = v.reshape(-1)
            gf = g.reshape(-1)
            for j in range(flat.size):
                old = flat[j]
                flat[j] = old + eps
                lp = loss_fn(W)
                flat[j] = old - eps
                lm = loss_fn(W)
                flat[j] = old
                gf[j] = (lp - lm) / (2 * eps)
            m[k] = 0.9 * m[k] + 0.1 * g
            s[k] = 0.999 * s[k] + 0.001 * g * g
            mh = m[k] / (1 - 0.9 ** it)
            sh = s[k] / (1 - 0.999 ** it)
            v -= lr * mh / (np.sqrt(sh) + 1e-8)
    return W


def main():
    out = {}
    for model in ("rnn", "lstm", "gru"):
        W = data.random_weights(model, seed=3)
        W = adam(lambda w: seq_loss(model, w), W, steps=45)
        print(model, "loss", round(float(seq_loss(model, W)), 4))
        out[model] = {k: np.round(v, 5).tolist() for k, v in W.items()}
    # attention: trained with the autograd engine (neurz.core.nets), few steps so the
    # attention weights stay soft enough to be interesting on screen
    from neurz.core import nets
    xs, ys = data.sequence()
    W, hist = nets.train("attn", nets.init("attn", len(data.VOCAB), seed=3), xs, ys, steps=25)
    print("attn loss", round(hist[-1], 4))
    out["attn"] = {k: np.round(v, 5).tolist() for k, v in W.items()}
    X, Y = cnn_set()
    W = {"W_d": np.zeros((3, 18)), "b_d": np.zeros(3)}
    W = adam(lambda w: cnn_loss(w, X, Y), W, steps=300, lr=0.05)
    print("cnn loss", round(float(cnn_loss(W, X, Y)), 4))
    out["cnn"] = {k: np.round(v, 5).tolist() for k, v in W.items()}
    path = ROOT / "src" / "neurz" / "core" / "weights.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for copy in (ROOT / "js" / "weights.json", ROOT / "rust" / "weights.json"):
        copy.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path, "and the js/ and rust/ copies")


if __name__ == "__main__":
    main()
