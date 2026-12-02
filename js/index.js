// neurz for JavaScript: the same RNN, LSTM, GRU and CNN runs as the Python app,
// recorded step by step with the same trained weights (weights.json).
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(readFileSync(join(here, "..", "package.json"), "utf8"));
export const version = pkg.version;

export const VOCAB = ["n", "e", "u", "r", "z"];
export const WORD = "neurz";
export const HIDDEN = 4;
export const MODELS = ["rnn", "lstm", "gru", "cnn"];
export const CNN_CLASSES = ["vertical", "horizontal", "plus"];
export const KERNELS = [
  [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
  [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
];

const WEIGHTS = JSON.parse(readFileSync(join(here, "weights.json"), "utf8"));

// ------------------------------------------------------------------ small linear algebra
const matvec = (M, v) => M.map((row) => row.reduce((s, w, j) => s + w * v[j], 0));
const add = (...vs) => vs[0].map((_, k) => vs.reduce((s, v) => s + v[k], 0));
const mul = (a, b) => a.map((x, k) => x * b[k]);
const sigmoid = (v) => v.map((x) => 1 / (1 + Math.exp(-x)));
const tanh = (v) => v.map((x) => Math.tanh(x));
const softmax = (v) => {
  const m = Math.max(...v);
  const e = v.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};
const argmax = (v) => v.indexOf(Math.max(...v));
const zeros = (n) => new Array(n).fill(0);

export function oneHot(ch) {
  const v = zeros(VOCAB.length);
  v[VOCAB.indexOf(ch)] = 1;
  return v;
}

export function fmtVec(v, digits = 2, limit = 6) {
  const parts = v.slice(0, limit).map((x) => x.toFixed(digits));
  if (v.length > limit) parts.push("…");
  return "[" + parts.join(", ") + "]";
}

export function barImage(kind, pos = 3) {
  const img = Array.from({ length: 8 }, () => zeros(8));
  if (kind === "vertical" || kind === "plus") for (let r = 1; r < 7; r++) img[r][pos] = 1;
  if (kind === "horizontal" || kind === "plus") for (let c = 1; c < 7; c++) img[pos][c] = 1;
  return img;
}

export const CNN_SAMPLES = {
  vertical: barImage("vertical", 3),
  horizontal: barImage("horizontal", 4),
  plus: barImage("plus", 3),
};

const pv = (t) => (t === 0 ? "₋₁" : String(t - 1));

function sequence(word) {
  return {
    xs: [...word.slice(0, -1)].map(oneHot),
    ys: [...word.slice(1)].map((c) => VOCAB.indexOf(c)),
  };
}

// ------------------------------------------------------------------ traced runs
function recurrent(model, word = WORD) {
  const W = WEIGHTS[model];
  const { xs, ys } = sequence(word);
  const steps = [];
  const add_ = (phase, t, formula, extra = {}) => steps.push({ phase, t, formula, ...extra });
  let h = zeros(HIDDEN);
  let c = zeros(HIDDEN);
  const probs = [];
  add_(`${model}_start`, -1, (model === "lstm" ? "c₋₁ = h₋₁ = " : "h₋₁ = ") + fmtVec(h));
  xs.forEach((x, t) => {
    add_(`${model}_input`, t, `x${t} = one_hot('${word[t]}') = ${fmtVec(x)}`);
    if (model === "rnn") {
      const wx = matvec(W.W_xh, x);
      add_("rnn_wx", t, `W_xh · x${t} = ${fmtVec(wx)}`);
      const wh = matvec(W.W_hh, h);
      add_("rnn_wh", t, `W_hh · h${pv(t)} = ${fmtVec(wh)}`);
      const a = add(wx, wh, W.b_h);
      add_("rnn_sum", t, `a${t} = W_xh·x${t} + W_hh·h${pv(t)} + b = ${fmtVec(a)}`);
      h = tanh(a);
      add_("rnn_tanh", t, `h${t} = tanh(a${t}) = ${fmtVec(h)}`);
    } else if (model === "lstm") {
      const v = [...h, ...x];
      add_("lstm_concat", t, `[h${pv(t)}, x${t}] = ${fmtVec(v, 2, 9)}`);
      const f = sigmoid(add(matvec(W.W_f, v), W.b_f));
      add_("lstm_forget", t, `f = σ(W_f·[h,x] + b_f) = ${fmtVec(f)}`);
      const i = sigmoid(add(matvec(W.W_i, v), W.b_i));
      add_("lstm_input_gate", t, `i = σ(W_i·[h,x] + b_i) = ${fmtVec(i)}`);
      const g = tanh(add(matvec(W.W_g, v), W.b_g));
      add_("lstm_candidate", t, `c̃ = tanh(W_c·[h,x] + b_c) = ${fmtVec(g)}`);
      const fc = mul(f, c);
      add_("lstm_forget_mul", t, `f ⊙ c${pv(t)} = ${fmtVec(fc)}`);
      const ig = mul(i, g);
      add_("lstm_input_mul", t, `i ⊙ c̃ = ${fmtVec(ig)}`);
      c = add(fc, ig);
      add_("lstm_cell_update", t, `c${t} = f⊙c${pv(t)} + i⊙c̃ = ${fmtVec(c)}`);
      const o = sigmoid(add(matvec(W.W_o, v), W.b_o));
      add_("lstm_output_gate", t, `o = σ(W_o·[h,x] + b_o) = ${fmtVec(o)}`);
      h = mul(o, tanh(c));
      add_("lstm_hidden", t, `h${t} = o ⊙ tanh(c${t}) = ${fmtVec(h)}`);
    } else {
      const v = [...h, ...x];
      add_("gru_concat", t, `[h${pv(t)}, x${t}] = ${fmtVec(v, 2, 9)}`);
      const r = sigmoid(add(matvec(W.W_r, v), W.b_r));
      add_("gru_reset", t, `r = σ(W_r·[h,x] + b_r) = ${fmtVec(r)}`);
      const z = sigmoid(add(matvec(W.W_z, v), W.b_z));
      add_("gru_update", t, `z = σ(W_z·[h,x] + b_z) = ${fmtVec(z)}`);
      const rh = mul(r, h);
      add_("gru_reset_mul", t, `r ⊙ h${pv(t)} = ${fmtVec(rh)}`);
      const hc = tanh(add(matvec(W.W_h, [...rh, ...x]), W.b_h));
      add_("gru_candidate", t, `h̃ = tanh(W_h·[r⊙h, x] + b_h) = ${fmtVec(hc)}`);
      const keep = mul(z.map((q) => 1 - q), h);
      const nw = mul(z, hc);
      h = add(keep, nw);
      add_("gru_mix", t, `h${t} = (1−z)⊙h${pv(t)} + z⊙h̃ = ${fmtVec(h)}`);
    }
    const p = softmax(add(matvec(W.W_hy, h), W.b_y));
    probs.push(p);
    add_(`${model}_output`, t, `y${t} = softmax(W_hy·h${t} + b_y) = ${fmtVec(p)}  →  '${VOCAB[argmax(p)]}'`, {
      guess: argmax(p),
      target: ys[t],
    });
  });
  const loss = -probs.reduce((s, p, t) => s + Math.log(p[ys[t]] + 1e-12), 0) / probs.length;
  add_(`${model}_done`, xs.length - 1, `loss = ${loss.toFixed(3)}`);
  return { model, steps, loss, guesses: probs.map(argmax), targets: ys, probs };
}

function conv2dValid(img, k) {
  const n = img.length - 2;
  return Array.from({ length: n }, (_, r) =>
    Array.from({ length: n }, (_, c) => {
      let s = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += img[r + i][c + j] * k[i][j];
      return s;
    }),
  );
}

function maxpool2(m) {
  const n = m.length / 2;
  return Array.from({ length: n }, (_, r) =>
    Array.from({ length: n }, (_, c) =>
      Math.max(m[2 * r][2 * c], m[2 * r][2 * c + 1], m[2 * r + 1][2 * c], m[2 * r + 1][2 * c + 1]),
    ),
  );
}

function cnn(sample = "plus") {
  const W = WEIGHTS.cnn;
  const img = CNN_SAMPLES[sample];
  const steps = [{ phase: "cnn_start", t: -1, formula: "x ∈ ℝ^(8×8)" }, { phase: "cnn_kernels", t: -1, formula: "K₁, K₂ ∈ ℝ^(3×3)" }];
  const fm = KERNELS.map((k) => conv2dValid(img, k));
  let pos = 0;
  for (let r = 0; r < 6; r++)
    for (let c = 0; c < 6; c++)
      steps.push({ phase: "cnn_conv", t: pos++, formula: `F₁[${r},${c}] = ${fm[0][r][c].toFixed(0)}  F₂[${r},${c}] = ${fm[1][r][c].toFixed(0)}` });
  const relu = fm.map((m) => m.map((row) => row.map((v) => Math.max(0, v))));
  steps.push({ phase: "cnn_relu", t: pos, formula: "R = max(0, F)" });
  const pooled = relu.map(maxpool2);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      steps.push({ phase: "cnn_pool", t: pos++, formula: `P₁[${r},${c}] = ${pooled[0][r][c]}  P₂[${r},${c}] = ${pooled[1][r][c]}` });
  const flat = pooled.flat(2);
  steps.push({ phase: "cnn_flatten", t: pos, formula: `v = flatten(P) ∈ ℝ^${flat.length}` });
  const logits = add(matvec(W.W_d, flat), W.b_d);
  steps.push({ phase: "cnn_dense", t: pos, formula: `z = W·v + b = ${fmtVec(logits)}` });
  const p = softmax(logits);
  steps.push({ phase: "cnn_softmax", t: pos, formula: `p = softmax(z) = ${fmtVec(p)}` });
  return { model: "cnn", sample, steps, probs: p, guess: argmax(p), target: CNN_CLASSES.indexOf(sample) };
}

export function run(model, { word = WORD, sample = "plus" } = {}) {
  if (model === "cnn") return cnn(sample);
  if (["rnn", "lstm", "gru"].includes(model)) return recurrent(model, word);
  throw new Error(`unknown model: ${model}`);
}
