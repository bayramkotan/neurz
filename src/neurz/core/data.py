"""Sample inputs and stored weights.

Sequence models (RNN, LSTM, GRU) read the word "neurz" one letter at a time and
try to predict the next letter: n→e, e→u, u→r, r→z. Each letter enters as a
one-hot vector. The CNN looks at small 8×8 pictures of a vertical bar, a
horizontal bar or a plus sign.

Trained weights live in ``weights.json`` (made by ``tools/train_weights.py``);
"random" weights come from a seed so a student can compare an untrained network
with a trained one.
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

VOCAB = ["n", "e", "u", "r", "z"]
WORD = "neurz"
HIDDEN = 4


def one_hot(ch: str) -> np.ndarray:
    v = np.zeros(len(VOCAB))
    v[VOCAB.index(ch)] = 1.0
    return v


def sequence(word: str = WORD):
    """Inputs (all letters but the last) and targets (all but the first)."""
    xs = [one_hot(c) for c in word[:-1]]
    ys = [VOCAB.index(c) for c in word[1:]]
    return xs, ys


# ---------------------------------------------------------------- CNN images
CNN_CLASSES = ["vertical", "horizontal", "plus"]


def bar_image(kind: str, pos: int = 3) -> np.ndarray:
    img = np.zeros((8, 8))
    if kind in ("vertical", "plus"):
        img[1:7, pos] = 1.0
    if kind in ("horizontal", "plus"):
        img[pos, 1:7] = 1.0
    return img


CNN_SAMPLES = {
    "vertical": bar_image("vertical", 3),
    "horizontal": bar_image("horizontal", 4),
    "plus": bar_image("plus", 3),
}

KERNELS = np.array([
    [[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]],   # vertical-line detector
    [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]],   # horizontal-line detector
])


# ---------------------------------------------------------------- weights
@lru_cache(maxsize=1)
def _stored() -> dict:
    text = resources.files("neurz.core").joinpath("weights.json").read_text(encoding="utf-8")
    return json.loads(text)


def _shapes(model: str) -> dict[str, tuple[int, ...]]:
    V, H = len(VOCAB), HIDDEN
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
    if model == "cnn":
        return {"W_d": (len(CNN_CLASSES), 18), "b_d": (len(CNN_CLASSES),)}
    raise ValueError(model)


def random_weights(model: str, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for k, shp in _shapes(model).items():
        out[k] = np.zeros(shp) if k.startswith("b") else rng.normal(0, 0.6, shp)
    return out


def weights(model: str, trained: bool = True, seed: int = 7) -> dict[str, np.ndarray]:
    if trained:
        try:
            raw = _stored()[model]
            return {k: np.array(v, dtype=float) for k, v in raw.items()}
        except (FileNotFoundError, KeyError):
            pass
    return random_weights(model, seed)
