"""RNN, LSTM, GRU and CNN forward passes, recorded frame by frame.

All arithmetic is plain NumPy so the code can be read next to the screen: the
formula on every frame is exactly the line that produced its numbers.
"""
from __future__ import annotations

import numpy as np

from . import data, nets
from .trace import Recorder, Trace, fmt_vec, sigmoid, softmax

MODELS = ["rnn", "lstm", "gru", "attn", "cnn"]


# ======================================================================= plain forward passes
# (used by the trainer and by tests; the traced versions below must agree with them)

def rnn_forward(W, xs):
    h = np.zeros(data.HIDDEN)
    hs, ps = [], []
    for x in xs:
        h = np.tanh(W["W_xh"] @ x + W["W_hh"] @ h + W["b_h"])
        hs.append(h)
        ps.append(softmax(W["W_hy"] @ h + W["b_y"]))
    return hs, ps


def lstm_forward(W, xs):
    h = np.zeros(data.HIDDEN)
    c = np.zeros(data.HIDDEN)
    hs, cs, ps = [], [], []
    for x in xs:
        v = np.concatenate([h, x])
        f = sigmoid(W["W_f"] @ v + W["b_f"])
        i = sigmoid(W["W_i"] @ v + W["b_i"])
        g = np.tanh(W["W_g"] @ v + W["b_g"])
        o = sigmoid(W["W_o"] @ v + W["b_o"])
        c = f * c + i * g
        h = o * np.tanh(c)
        hs.append(h)
        cs.append(c)
        ps.append(softmax(W["W_hy"] @ h + W["b_y"]))
    return hs, cs, ps


def gru_forward(W, xs):
    h = np.zeros(data.HIDDEN)
    hs, ps = [], []
    for x in xs:
        v = np.concatenate([h, x])
        r = sigmoid(W["W_r"] @ v + W["b_r"])
        z = sigmoid(W["W_z"] @ v + W["b_z"])
        hc = np.tanh(W["W_h"] @ np.concatenate([r * h, x]) + W["b_h"])
        h = (1 - z) * h + z * hc
        hs.append(h)
        ps.append(softmax(W["W_hy"] @ h + W["b_y"]))
    return hs, ps


def conv2d_valid(img, k):
    H, Wd = img.shape
    kh, kw = k.shape
    out = np.zeros((H - kh + 1, Wd - kw + 1))
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            out[r, c] = float(np.sum(img[r:r + kh, c:c + kw] * k))
    return out


def maxpool2(m):
    R, C = m.shape[0] // 2, m.shape[1] // 2
    out = np.zeros((R, C))
    arg = np.zeros((R, C, 2), dtype=int)
    for r in range(R):
        for c in range(C):
            win = m[2 * r:2 * r + 2, 2 * c:2 * c + 2]
            idx = np.unravel_index(int(np.argmax(win)), win.shape)
            out[r, c] = win[idx]
            arg[r, c] = (2 * r + idx[0], 2 * c + idx[1])
    return out, arg


def cnn_forward(W, img):
    fmaps = np.stack([conv2d_valid(img, k) for k in data.KERNELS])
    relu = np.maximum(fmaps, 0)
    pooled = np.stack([maxpool2(m)[0] for m in relu])
    flat = pooled.reshape(-1)
    logits = W["W_d"] @ flat + W["b_d"]
    return fmaps, relu, pooled, flat, softmax(logits)


# ======================================================================= traced runs

def _pv(t: int) -> str:
    """Index of the previous step for formulas: 1, 2 … or ₋₁ before the first letter."""
    return "₋₁" if t == 0 else str(t - 1)


def _bptt(R: Recorder, model: str, W, xs, ys) -> None:
    """Back-propagation through time, recorded backwards from the last step:
    the gradient of the loss reaching every hidden (and cell) state."""
    T = len(xs)
    _, _, per_step, _ = nets.loss_and_grads(model, W, xs, ys)
    norms = [float(np.linalg.norm(d["dh"])) for d in per_step]
    R.add(f"{model}_bwd_start", T - 1, ["y"] + [f"y{t}" for t in range(T)], [], "∂L/∂y_t = p_t − onehot(target_t)",
          "backprop")
    shown = [float("nan")] * T
    for t in range(T - 1, -1, -1):
        d = per_step[t]
        shown[t] = norms[t]
        R.set(**{f"dh{t}": d["dh"], "dh": d["dh"], "gn": np.array(shown)})
        if "dc" in d:
            R.set(**{f"dc{t}": d["dc"], "dc": d["dc"]})
        extra = f"   ∂L/∂c{t} = {fmt_vec(d['dc'])}" if "dc" in d else ""
        R.add(f"{model}_bwd", t, [f"h{t}", "h_next", "c_next"], [f"bw{t}"],
              f"∂L/∂h{t} = {fmt_vec(d['dh'])}   ‖·‖ = {norms[t]:.3f}" + extra, "backprop")
    ratio = norms[0] / (norms[-1] + 1e-12)
    R.add(f"{model}_bwd_done", 0, [], [], "‖∂L/∂h₀‖ / ‖∂L/∂h_T‖ = " + f"{ratio:.3f}", "vanishing_gradient",
          ratio=ratio)


def trace_rnn(W, word: str = data.WORD, bptt: bool = True) -> Trace:
    xs, ys = data.sequence(word)
    vocab = data.vocab_for(word)
    T = len(xs)
    R = Recorder()
    h = np.zeros(data.HIDDEN)
    R.set(h_init=h)
    R.add("rnn_start", -1, ["h_init"], [], "h₋₁ = " + fmt_vec(h), "hidden_state")
    for t, x in enumerate(xs):
        prev = "h_init" if t == 0 else f"h{_pv(t)}"
        R.set(**{f"x{t}": x})
        R.add("rnn_input", t, [f"x{t}"], [], f"x{t} = one_hot('{word[t]}') = {fmt_vec(x)}", "one_hot")
        wx = W["W_xh"] @ x
        R.set(**{f"wx{t}": wx})
        R.add("rnn_wx", t, [f"x{t}", f"h{t}"], [f"xh{t}"], f"W_xh · x{t} = {fmt_vec(wx)}", "weights_xh")
        wh = W["W_hh"] @ h
        R.set(**{f"wh{t}": wh})
        R.add("rnn_wh", t, [prev, f"h{t}"], [f"hh{t}"], f"W_hh · h{_pv(t)} = {fmt_vec(wh)}", "weights_hh")
        a = wx + wh + W["b_h"]
        R.set(**{f"a{t}": a})
        R.add("rnn_sum", t, [f"h{t}"], [], f"a{t} = W_xh·x{t} + W_hh·h{_pv(t)} + b = {fmt_vec(a)}", "bias")
        h = np.tanh(a)
        R.set(**{f"h{t}": h})
        R.add("rnn_tanh", t, [f"h{t}"], [], f"h{t} = tanh(a{t}) = {fmt_vec(h)}", "tanh")
        z = W["W_hy"] @ h + W["b_y"]
        p = softmax(z)
        R.set(**{f"z{t}": z, f"p{t}": p})
        guess = int(np.argmax(p))
        R.add("rnn_output", t, [f"h{t}", f"y{t}"], [f"hy{t}"],
              f"y{t} = softmax(W_hy · h{t} + b_y) = {fmt_vec(p)}  →  '{vocab[guess]}'",
              "softmax", guess=guess, target=ys[t])
    loss = -float(np.mean([np.log(R.values[f"p{t}"][ys[t]] + 1e-12) for t in range(T)]))
    R.add("rnn_done", T - 1, [f"y{t}" for t in range(T)], [], f"loss = −mean(log p(target)) = {loss:.3f}",
          "loss", loss=loss)
    if bptt:
        _bptt(R, "rnn", W, xs, ys)
    return Trace("rnn", R.frames, {"T": T, "word": word, "vocab": vocab, "targets": ys, "loss": loss})


def trace_lstm(W, word: str = data.WORD, bptt: bool = True) -> Trace:
    xs, ys = data.sequence(word)
    vocab = data.vocab_for(word)
    T = len(xs)
    R = Recorder()
    h = np.zeros(data.HIDDEN)
    c = np.zeros(data.HIDDEN)
    R.set(h_init=h, c_init=c)
    R.add("lstm_start", -1, ["c_prev", "h_prev"], [], "c₋₁ = h₋₁ = " + fmt_vec(h), "cell_state")
    for t, x in enumerate(xs):
        R.clear("v", "f", "i", "g", "fc", "ig", "c", "o", "tc", "h", "p")
        R.set(c_prev=c, h_prev=h, x=x)
        R.set(**{f"x{t}": x})
        R.add("lstm_input", t, ["x", "h_prev"], ["w_x", "w_hprev"],
              f"x{t} = one_hot('{word[t]}') = {fmt_vec(x)}", "one_hot")
        v = np.concatenate([h, x])
        R.set(v=v)
        R.add("lstm_concat", t, ["concat"], ["w_concat"], f"[h{_pv(t)}, x{t}] = {fmt_vec(v, limit=9)}", "concat")
        f = sigmoid(W["W_f"] @ v + W["b_f"])
        R.set(f=f)
        R.add("lstm_forget", t, ["gate_f"], ["w_to_f", "w_f_up"], f"f = σ(W_f·[h,x] + b_f) = {fmt_vec(f)}", "forget_gate")
        i = sigmoid(W["W_i"] @ v + W["b_i"])
        R.set(i=i)
        R.add("lstm_input_gate", t, ["gate_i"], ["w_to_i", "w_i_up"], f"i = σ(W_i·[h,x] + b_i) = {fmt_vec(i)}", "input_gate")
        g = np.tanh(W["W_g"] @ v + W["b_g"])
        R.set(g=g)
        R.add("lstm_candidate", t, ["gate_g"], ["w_to_g", "w_g_up"], f"c̃ = tanh(W_c·[h,x] + b_c) = {fmt_vec(g)}", "candidate")
        fc = f * c
        R.set(fc=fc)
        R.add("lstm_forget_mul", t, ["mul_f", "c_prev"], ["w_c_in", "w_f_up"],
              f"f ⊙ c{_pv(t)} = {fmt_vec(f)} ⊙ {fmt_vec(c)} = {fmt_vec(fc)}", "hadamard")
        ig = i * g
        R.set(ig=ig)
        R.add("lstm_input_mul", t, ["mul_i"], ["w_i_up", "w_g_up", "w_ig"],
              f"i ⊙ c̃ = {fmt_vec(ig)}", "hadamard")
        c = fc + ig
        R.set(c=c, **{f"c{t}": c})
        R.add("lstm_cell_update", t, ["add_c", "c_next"], ["w_c_mid", "w_ig", "w_c_out"],
              f"c{t} = f⊙c{_pv(t)} + i⊙c̃ = {fmt_vec(c)}", "cell_state")
        o = sigmoid(W["W_o"] @ v + W["b_o"])
        R.set(o=o)
        R.add("lstm_output_gate", t, ["gate_o"], ["w_to_o", "w_o_up"], f"o = σ(W_o·[h,x] + b_o) = {fmt_vec(o)}", "output_gate")
        tc = np.tanh(c)
        h = o * tc
        R.set(tc=tc, h=h, **{f"h{t}": h})
        R.add("lstm_hidden", t, ["tanh_c", "mul_o", "h_next"], ["w_c_down", "w_tanh_mul", "w_h_out"],
              f"h{t} = o ⊙ tanh(c{t}) = {fmt_vec(h)}", "hidden_state")
        p = softmax(W["W_hy"] @ h + W["b_y"])
        R.set(p=p, **{f"p{t}": p})
        guess = int(np.argmax(p))
        R.add("lstm_output", t, ["y"], ["w_h_up"],
              f"y{t} = softmax(W_hy·h{t} + b_y) = {fmt_vec(p)}  →  '{vocab[guess]}'",
              "softmax", guess=guess, target=ys[t])
    loss = -float(np.mean([np.log(R.values[f"p{t}"][ys[t]] + 1e-12) for t in range(T)]))
    R.add("lstm_done", T - 1, ["y"], [], f"loss = {loss:.3f}", "loss", loss=loss)
    if bptt:
        _bptt(R, "lstm", W, xs, ys)
    return Trace("lstm", R.frames, {"T": T, "word": word, "vocab": vocab, "targets": ys, "loss": loss})


def trace_gru(W, word: str = data.WORD, bptt: bool = True) -> Trace:
    xs, ys = data.sequence(word)
    vocab = data.vocab_for(word)
    T = len(xs)
    R = Recorder()
    h = np.zeros(data.HIDDEN)
    R.set(h_init=h)
    R.add("gru_start", -1, ["h_prev"], [], "h₋₁ = " + fmt_vec(h), "hidden_state")
    for t, x in enumerate(xs):
        R.clear("v", "r", "z", "rh", "hc", "keep", "new", "h", "p")
        R.set(h_prev=h, x=x, **{f"x{t}": x})
        R.add("gru_input", t, ["x", "h_prev"], ["w_x", "w_hprev"], f"x{t} = one_hot('{word[t]}') = {fmt_vec(x)}", "one_hot")
        v = np.concatenate([h, x])
        R.set(v=v)
        R.add("gru_concat", t, ["concat"], ["w_concat"], f"[h{_pv(t)}, x{t}] = {fmt_vec(v, limit=9)}", "concat")
        r = sigmoid(W["W_r"] @ v + W["b_r"])
        R.set(r=r)
        R.add("gru_reset", t, ["gate_r"], ["w_to_r", "w_r_out"], f"r = σ(W_r·[h,x] + b_r) = {fmt_vec(r)}", "reset_gate")
        z = sigmoid(W["W_z"] @ v + W["b_z"])
        R.set(z=z)
        R.add("gru_update", t, ["gate_z"], ["w_to_z", "w_z_out"], f"z = σ(W_z·[h,x] + b_z) = {fmt_vec(z)}", "update_gate")
        rh = r * h
        R.set(rh=rh)
        R.add("gru_reset_mul", t, ["mul_r"], ["w_r_out", "w_h_to_r"], f"r ⊙ h{_pv(t)} = {fmt_vec(rh)}", "hadamard")
        hc = np.tanh(W["W_h"] @ np.concatenate([rh, x]) + W["b_h"])
        R.set(hc=hc)
        R.add("gru_candidate", t, ["gate_h"], ["w_rh_to_h", "w_x_to_h"],
              f"h̃ = tanh(W_h·[r⊙h, x] + b_h) = {fmt_vec(hc)}", "gru_candidate")
        keep = (1 - z) * h
        new = z * hc
        h = keep + new
        R.set(keep=keep, new=new, h=h, **{f"h{t}": h})
        R.add("gru_mix", t, ["one_minus", "mul_keep", "mul_new", "add_h", "h_next"],
              ["w_z_out", "w_h_top", "w_hc_up", "w_keep", "w_new", "w_h_out"],
              f"h{t} = (1−z)⊙h{_pv(t)} + z⊙h̃ = {fmt_vec(keep)} + {fmt_vec(new)} = {fmt_vec(h)}", "gru_mix")
        p = softmax(W["W_hy"] @ h + W["b_y"])
        R.set(p=p, **{f"p{t}": p})
        guess = int(np.argmax(p))
        R.add("gru_output", t, ["y"], ["w_h_up"],
              f"y{t} = softmax(W_hy·h{t} + b_y) = {fmt_vec(p)}  →  '{vocab[guess]}'",
              "softmax", guess=guess, target=ys[t])
    loss = -float(np.mean([np.log(R.values[f"p{t}"][ys[t]] + 1e-12) for t in range(T)]))
    R.add("gru_done", T - 1, ["y"], [], f"loss = {loss:.3f}", "loss", loss=loss)
    if bptt:
        _bptt(R, "gru", W, xs, ys)
    return Trace("gru", R.frames, {"T": T, "word": word, "vocab": vocab, "targets": ys, "loss": loss})


def trace_cnn(W, sample: str = "plus", image=None) -> Trace:
    img = np.asarray(image, dtype=float) if image is not None else data.CNN_SAMPLES[sample]
    K = data.KERNELS
    R = Recorder()
    n_out = img.shape[0] - 2
    fm = np.full((2, n_out, n_out), np.nan)
    R.set(img=img, k0=K[0], k1=K[1], fmap0=fm[0], fmap1=fm[1])
    R.add("cnn_start", -1, ["img"], [], "x ∈ ℝ^(8×8)", "cnn")
    R.add("cnn_kernels", -1, ["k0", "k1"], [], "K₁, K₂ ∈ ℝ^(3×3)", "kernel")
    pos = 0
    for r in range(n_out):
        for c in range(n_out):
            win = img[r:r + 3, c:c + 3]
            s0 = float(np.sum(win * K[0]))
            s1 = float(np.sum(win * K[1]))
            fm[0, r, c] = s0
            fm[1, r, c] = s1
            R.set(win=win, prod0=win * K[0], prod1=win * K[1], fmap0=fm[0], fmap1=fm[1])
            R.add("cnn_conv", pos, ["img", "win", "k0", "k1", "fmap0", "fmap1"], ["w_conv"],
                  f"F₁[{r},{c}] = Σ(x[{r}:{r+3},{c}:{c+3}] ⊙ K₁) = {s0:.0f}\nF₂[{r},{c}] = Σ(x[{r}:{r+3},{c}:{c+3}] ⊙ K₂) = {s1:.0f}",
                  "convolution", r=r, c=c)
            pos += 1
    relu = np.maximum(fm, 0)
    R.set(relu0=relu[0], relu1=relu[1])
    R.add("cnn_relu", pos, ["fmap0", "fmap1", "relu0", "relu1"], ["w_relu"], "R = max(0, F)", "relu")
    pooled = np.full((2, n_out // 2, n_out // 2), np.nan)
    args = [maxpool2(relu[k])[1] for k in range(2)]
    pool_full = [maxpool2(relu[k])[0] for k in range(2)]
    for r in range(n_out // 2):
        for c in range(n_out // 2):
            pooled[:, r, c] = [pool_full[0][r, c], pool_full[1][r, c]]
            R.set(pool0=pooled[0], pool1=pooled[1])
            R.add("cnn_pool", pos, ["relu0", "relu1", "pool0", "pool1"], ["w_pool"],
                  f"P₁[{r},{c}] = max(R₁[{2*r}:{2*r+2},{2*c}:{2*c+2}]) = {pooled[0, r, c]:.0f}\nP₂[{r},{c}] = max(R₂[{2*r}:{2*r+2},{2*c}:{2*c+2}]) = {pooled[1, r, c]:.0f}",
                  "maxpool", r=r, c=c, arg0=args[0][r, c].tolist(), arg1=args[1][r, c].tolist())
            pos += 1
    flat = pooled.reshape(-1)
    R.set(flat=flat)
    R.add("cnn_flatten", pos, ["pool0", "pool1", "flat"], ["w_flat"], f"v = flatten(P) ∈ ℝ^{flat.size}", "flatten")
    logits = W["W_d"] @ flat + W["b_d"]
    R.set(logits=logits)
    R.add("cnn_dense", pos, ["flat", "dense"], ["w_dense"], f"z = W·v + b = {fmt_vec(logits)}", "dense")
    p = softmax(logits)
    R.set(p=p)
    guess = int(np.argmax(p))
    R.add("cnn_softmax", pos, ["dense", "probs"], ["w_soft"], f"p = softmax(z) = {fmt_vec(p)}", "softmax",
          guess=guess, target=data.CNN_CLASSES.index(sample) if image is None else -1)
    return Trace("cnn", R.frames, {"sample": sample if image is None else "custom", "guess": guess})


def attn_forward(W, xs):
    """Causal single-head self-attention; returns per-step probabilities and the attention matrix."""
    n = len(xs)
    X = np.stack([W["E"].T @ x + W["P"][t] for t, x in enumerate(xs)])
    Q, K, Vv = X @ W["W_q"].T, X @ W["W_k"].T, X @ W["W_v"].T
    S = Q @ K.T / np.sqrt(nets.D_ATTN)
    S = np.where(np.tril(np.ones((n, n), dtype=bool)), S, -1e9)
    A = np.exp(S - S.max(axis=1, keepdims=True))
    A /= A.sum(axis=1, keepdims=True)
    O = A @ Vv
    ps = [softmax(W["W_o"] @ (O[t] + X[t]) + W["b_o"]) for t in range(n)]
    return ps, A, X, Q, K, Vv, O


def trace_attn(W, word: str = data.WORD) -> Trace:
    xs, ys = data.sequence(word)
    vocab = data.vocab_for(word)
    n = len(xs)
    R = Recorder()
    ps, A, X, Q, K, Vv, O = attn_forward(W, xs)
    S = Q @ K.T / np.sqrt(nets.D_ATTN)
    A_shown = np.full((n, n), np.nan)
    R.set(A=A_shown)
    R.add("attn_start", -1, [], [], f"T = {n}, d = {nets.D_ATTN}", "attention")
    for t in range(n):
        R.set(**{f"x{t}": X[t]})
        R.add("attn_embed", t, [f"x{t}"], [f"emb{t}"],
              f"x{t} = E['{word[t]}'] + P[{t}] = {fmt_vec(X[t])}", "embedding")
        R.set(**{f"q{t}": Q[t], f"k{t}": K[t], f"v{t}": Vv[t]})
        R.add("attn_qkv", t, [f"q{t}", f"k{t}", f"v{t}"], [f"qkv{t}"],
              f"q{t} = W_q·x{t} = {fmt_vec(Q[t])}   k{t} = {fmt_vec(K[t])}   v{t} = {fmt_vec(Vv[t])}", "qkv")
        row = np.full(n, np.nan)
        row[: t + 1] = S[t, : t + 1]
        R.set(scores=row)
        R.add("attn_scores", t, [f"q{t}"] + [f"k{j}" for j in range(t + 1)], [f"sc{t}"],
              f"s{t},j = q{t}·k_j / √d = {fmt_vec(S[t, : t + 1])}   (j > {t} masked)", "attention_scores")
        A_shown[t, : t + 1] = A[t, : t + 1]
        R.set(A=A_shown)
        R.add("attn_softmax", t, ["A"], [], f"a{t} = softmax(s{t}) = {fmt_vec(A[t, : t + 1])}", "attention_weights")
        R.set(**{f"o{t}": O[t]})
        R.add("attn_mix", t, [f"o{t}"] + [f"v{j}" for j in range(t + 1)], [f"mix{t}"],
              f"o{t} = Σ_j a{t},j · v_j = {fmt_vec(O[t])}", "attention_mix")
        R.set(**{f"p{t}": ps[t]})
        guess = int(np.argmax(ps[t]))
        R.add("attn_output", t, [f"y{t}"], [f"out{t}"],
              f"y{t} = softmax(W_o·(o{t} + x{t}) + b) = {fmt_vec(ps[t])}  →  '{vocab[guess]}'",
              "softmax", guess=guess, target=ys[t])
    loss = -float(np.mean([np.log(ps[t][ys[t]] + 1e-12) for t in range(n)]))
    R.add("attn_done", n - 1, [f"y{t}" for t in range(n)], [], f"loss = {loss:.3f}", "loss", loss=loss)
    return Trace("attn", R.frames, {"T": n, "word": word, "vocab": vocab, "targets": ys, "loss": loss, "A": A})


def build(model: str, trained: bool = True, seed: int = 7, word: str = data.WORD, sample: str = "plus",
          image=None, bptt: bool = True, weights=None) -> Trace:
    word = data.clean_word(word)
    W = weights if weights is not None else data.weights(model, trained, seed, word)
    if model == "rnn":
        return trace_rnn(W, word, bptt)
    if model == "lstm":
        return trace_lstm(W, word, bptt)
    if model == "gru":
        return trace_gru(W, word, bptt)
    if model == "attn":
        return trace_attn(W, word)
    if model == "cnn":
        return trace_cnn(W, sample, image)
    raise ValueError(f"unknown model: {model}")
