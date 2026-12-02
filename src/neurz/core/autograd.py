"""A tiny reverse-mode automatic differentiation engine on NumPy arrays.

Small enough to read in one sitting: every operation stores how to send its
gradient back to its inputs. neurz uses it to train the demo networks inside
the app (on any word the student types) and to show back-propagation through
time: the gradient that reaches every hidden state is kept and drawn.
"""
from __future__ import annotations

import numpy as np


class T:
    """A NumPy array that remembers how it was made."""

    __slots__ = ("v", "g", "_prev", "_back", "name")

    def __init__(self, v, prev=(), back=None, name: str = "") -> None:
        self.v = np.asarray(v, dtype=float)
        self.g = np.zeros_like(self.v)
        self._prev = prev
        self._back = back
        self.name = name

    # ------------------------------------------------------------ operations
    def __add__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.v + o.v, (self, o))

        def back():
            self.g += _unbroadcast(out.g, self.v.shape)
            o.g += _unbroadcast(out.g, o.v.shape)
        out._back = back
        return out

    __radd__ = __add__

    def __sub__(self, o):
        return self + (o * -1.0 if isinstance(o, T) else T(-np.asarray(o, float)))

    def __rsub__(self, o):
        return T(o) + self * -1.0

    def __mul__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.v * o.v, (self, o))

        def back():
            self.g += _unbroadcast(out.g * o.v, self.v.shape)
            o.g += _unbroadcast(out.g * self.v, o.v.shape)
        out._back = back
        return out

    __rmul__ = __mul__

    def __matmul__(self, o):
        out = T(self.v @ o.v, (self, o))

        def back():
            a, b, g = self.v, o.v, out.g
            if a.ndim == 2 and b.ndim == 1:
                self.g += np.outer(g, b)
                o.g += a.T @ g
            elif a.ndim == 2 and b.ndim == 2:
                self.g += g @ b.T
                o.g += a.T @ g
            elif a.ndim == 1 and b.ndim == 2:
                self.g += b @ g
                o.g += np.outer(a, g)
            else:
                self.g += g * b
                o.g += g * a
        out._back = back
        return out

    def tanh(self):
        y = np.tanh(self.v)
        out = T(y, (self,))

        def back():
            self.g += out.g * (1 - y * y)
        out._back = back
        return out

    def sigmoid(self):
        y = 1.0 / (1.0 + np.exp(-self.v))
        out = T(y, (self,))

        def back():
            self.g += out.g * y * (1 - y)
        out._back = back
        return out

    def relu(self):
        out = T(np.maximum(self.v, 0), (self,))

        def back():
            self.g += out.g * (self.v > 0)
        out._back = back
        return out

    @property
    def T_(self):
        out = T(self.v.T, (self,))

        def back():
            self.g += out.g.T
        out._back = back
        return out

    def __getitem__(self, idx):
        out = T(self.v[idx], (self,))

        def back():
            np.add.at(self.g, idx, out.g)
        out._back = back
        return out

    def softmax_rows(self, mask=None):
        """Row-wise softmax (masked entries get probability 0)."""
        z = self.v.copy()
        if mask is not None:
            z = np.where(mask, z, -1e9)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        y = e / e.sum(axis=-1, keepdims=True)
        out = T(y, (self,))

        def back():
            g = out.g
            self.g += y * (g - (g * y).sum(axis=-1, keepdims=True))
        out._back = back
        return out

    # ------------------------------------------------------------ backprop
    def backward(self) -> None:
        order, seen = [], set()

        def visit(n):
            if id(n) in seen:
                return
            seen.add(id(n))
            for p in n._prev:
                visit(p)
            order.append(n)
        visit(self)
        self.g = np.ones_like(self.v)
        for n in reversed(order):
            if n._back is not None:
                n._back()


def concat(parts) -> T:
    out = T(np.concatenate([p.v for p in parts]), tuple(parts))

    def back():
        k = 0
        for p in parts:
            n = p.v.size
            p.g += out.g[k:k + n]
            k += n
    out._back = back
    return out


def stack(rows) -> T:
    out = T(np.stack([r.v for r in rows]), tuple(rows))

    def back():
        for i, r in enumerate(rows):
            r.g += out.g[i]
    out._back = back
    return out


def cross_entropy(logits: T, target: int) -> T:
    """−log softmax(logits)[target], with the fused, numerically stable gradient."""
    z = logits.v - logits.v.max()
    p = np.exp(z) / np.exp(z).sum()
    out = T(-np.log(p[target] + 1e-12), (logits,))

    def back():
        g = p.copy()
        g[target] -= 1.0
        logits.g += out.g * g
    out._back = back
    return out


def mean(items) -> T:
    total = items[0]
    for it in items[1:]:
        total = total + it
    return total * (1.0 / len(items))


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g
