"""Sample inputs and weights.

Sequence models (RNN, LSTM, GRU, attention) read a word one letter at a time
and predict the next letter; the default word is "neurz" (n→e, e→u, u→r, r→z).
The vocabulary is the word's own letters in order of first appearance, so any
word the student types works. Each letter enters as a one-hot vector.

The CNN looks at small 8×8 pictures: a vertical bar, a horizontal bar, a plus
sign, or a picture the student draws.

Weights: the shipped ``weights.json`` holds trained weights for "neurz"; for any
other word neurz trains the network in the app (autograd + Adam, a fraction of
a second). "Random" weights come from a seed, to compare with an untrained net.
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

from . import nets

WORD = "neurz"
VOCAB = ["n", "e", "u", "r", "z"]   # vocabulary of the default word
HIDDEN = nets.HIDDEN
SEQ_MODELS = ("rnn", "lstm", "gru", "attn")


def clean_word(word: str) -> str:
    w = "".join(ch for ch in (word or "").lower() if ch.isalpha())[: nets.MAX_T + 1]
    return w if len(w) >= 2 else WORD


def vocab_for(word: str) -> list[str]:
    out: list[str] = []
    for ch in word:
        if ch not in out:
            out.append(ch)
    return out


def one_hot(ch: str, vocab: list[str] | None = None) -> np.ndarray:
    vocab = vocab or VOCAB
    v = np.zeros(len(vocab))
    v[vocab.index(ch)] = 1.0
    return v


def sequence(word: str = WORD):
    """Inputs (all letters but the last) and targets (all but the first)."""
    vocab = vocab_for(word)
    xs = [one_hot(c, vocab) for c in word[:-1]]
    ys = [vocab.index(c) for c in word[1:]]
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


def _shapes(model: str, V: int | None = None):
    return nets.shapes(model, V or len(VOCAB))


def random_weights(model: str, seed: int = 7, word: str = WORD) -> dict[str, np.ndarray]:
    V = len(vocab_for(word)) if model != "cnn" else 3
    return nets.init(model, V, seed)


_trained_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}


def trained_for_word(model: str, word: str, steps: int = 250) -> dict[str, np.ndarray]:
    """Train a fresh network on ``word`` (cached for the session)."""
    key = (model, word)
    if key not in _trained_cache:
        xs, ys = sequence(word)
        W0 = nets.init(model, len(vocab_for(word)), seed=3)
        W, _ = nets.train(model, W0, xs, ys, steps=steps, lr=0.05)
        _trained_cache[key] = W
    return {k: v.copy() for k, v in _trained_cache[key].items()}


def weights(model: str, trained: bool = True, seed: int = 7, word: str = WORD) -> dict[str, np.ndarray]:
    word = clean_word(word) if model != "cnn" else WORD
    if trained:
        if model == "cnn" or word == WORD:
            try:
                raw = _stored()[model]
                return {k: np.array(v, dtype=float) for k, v in raw.items()}
            except (FileNotFoundError, KeyError):
                pass
        if model != "cnn":
            return trained_for_word(model, word)
    return random_weights(model, seed, word)
