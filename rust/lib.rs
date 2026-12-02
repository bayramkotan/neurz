//! neurz for Rust: the same RNN, LSTM, GRU and CNN runs as the Python app,
//! recorded step by step with the same trained weights (`weights.json`).

#![allow(clippy::needless_range_loop)]

use serde_json::Value;
use std::sync::OnceLock;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const VOCAB: [char; 5] = ['n', 'e', 'u', 'r', 'z'];
pub const WORD: &str = "neurz";
pub const HIDDEN: usize = 4;
pub const MODELS: [&str; 4] = ["rnn", "lstm", "gru", "cnn"];
pub const CNN_CLASSES: [&str; 3] = ["vertical", "horizontal", "plus"];
pub const KERNELS: [[[f64; 3]; 3]; 2] = [
    [[-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, 2.0, -1.0]],
    [[-1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]],
];

static WEIGHTS: OnceLock<Value> = OnceLock::new();

fn weights() -> &'static Value {
    WEIGHTS.get_or_init(|| serde_json::from_str(include_str!("weights.json")).expect("weights.json"))
}

type Vector = Vec<f64>;
type Matrix = Vec<Vec<f64>>;

fn mat(model: &str, key: &str) -> Matrix {
    weights()[model][key]
        .as_array()
        .expect("matrix")
        .iter()
        .map(|r| r.as_array().expect("row").iter().map(|x| x.as_f64().unwrap()).collect())
        .collect()
}

fn vecw(model: &str, key: &str) -> Vector {
    weights()[model][key].as_array().expect("vector").iter().map(|x| x.as_f64().unwrap()).collect()
}

fn matvec(m: &Matrix, v: &[f64]) -> Vector {
    m.iter().map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum()).collect()
}
fn add(a: &[f64], b: &[f64]) -> Vector {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}
fn mul(a: &[f64], b: &[f64]) -> Vector {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}
fn sigmoid(v: &[f64]) -> Vector {
    v.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
}
fn tanh(v: &[f64]) -> Vector {
    v.iter().map(|x| x.tanh()).collect()
}
fn softmax(v: &[f64]) -> Vector {
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vector = v.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}
fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (k, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = k;
        }
    }
    best
}
fn concat(a: &[f64], b: &[f64]) -> Vector {
    a.iter().chain(b).cloned().collect()
}

pub fn one_hot(ch: char) -> Vector {
    let mut v = vec![0.0; VOCAB.len()];
    v[VOCAB.iter().position(|c| *c == ch).expect("letter in vocabulary")] = 1.0;
    v
}

pub fn fmt_vec(v: &[f64], limit: usize) -> String {
    let mut parts: Vec<String> = v.iter().take(limit).map(|x| format!("{x:.2}")).collect();
    if v.len() > limit {
        parts.push("…".into());
    }
    format!("[{}]", parts.join(", "))
}

fn pv(t: usize) -> String {
    if t == 0 { "₋₁".into() } else { (t - 1).to_string() }
}

/// One recorded operation.
#[derive(Debug, Clone)]
pub struct Step {
    pub phase: String,
    pub t: i32,
    pub formula: String,
}

/// A whole run: its steps and what the network predicted.
#[derive(Debug, Clone)]
pub struct Run {
    pub model: String,
    pub steps: Vec<Step>,
    pub guesses: Vec<usize>,
    pub targets: Vec<usize>,
    pub loss: f64,
}

fn push(steps: &mut Vec<Step>, phase: &str, t: i32, formula: String) {
    steps.push(Step { phase: phase.into(), t, formula });
}

fn recurrent(model: &str, word: &str) -> Run {
    let chars: Vec<char> = word.chars().collect();
    let xs: Vec<Vector> = chars[..chars.len() - 1].iter().map(|c| one_hot(*c)).collect();
    let ys: Vec<usize> = chars[1..].iter().map(|c| VOCAB.iter().position(|v| v == c).unwrap()).collect();
    let mut steps = Vec::new();
    let mut h = vec![0.0; HIDDEN];
    let mut c = vec![0.0; HIDDEN];
    let mut guesses = Vec::new();
    let mut loss = 0.0;
    let start = if model == "lstm" { "c₋₁ = h₋₁ = " } else { "h₋₁ = " };
    push(&mut steps, &format!("{model}_start"), -1, format!("{start}{}", fmt_vec(&h, 6)));
    for (t, x) in xs.iter().enumerate() {
        let ti = t as i32;
        push(&mut steps, &format!("{model}_input"), ti, format!("x{t} = one_hot('{}') = {}", chars[t], fmt_vec(x, 6)));
        match model {
            "rnn" => {
                let wx = matvec(&mat("rnn", "W_xh"), x);
                push(&mut steps, "rnn_wx", ti, format!("W_xh · x{t} = {}", fmt_vec(&wx, 6)));
                let wh = matvec(&mat("rnn", "W_hh"), &h);
                push(&mut steps, "rnn_wh", ti, format!("W_hh · h{} = {}", pv(t), fmt_vec(&wh, 6)));
                let a = add(&add(&wx, &wh), &vecw("rnn", "b_h"));
                push(&mut steps, "rnn_sum", ti, format!("a{t} = W_xh·x{t} + W_hh·h{} + b = {}", pv(t), fmt_vec(&a, 6)));
                h = tanh(&a);
                push(&mut steps, "rnn_tanh", ti, format!("h{t} = tanh(a{t}) = {}", fmt_vec(&h, 6)));
            }
            "lstm" => {
                let v = concat(&h, x);
                push(&mut steps, "lstm_concat", ti, format!("[h{}, x{t}] = {}", pv(t), fmt_vec(&v, 9)));
                let gate = |w: &str, b: &str| add(&matvec(&mat("lstm", w), &v), &vecw("lstm", b));
                let f = sigmoid(&gate("W_f", "b_f"));
                push(&mut steps, "lstm_forget", ti, format!("f = σ(W_f·[h,x] + b_f) = {}", fmt_vec(&f, 6)));
                let i = sigmoid(&gate("W_i", "b_i"));
                push(&mut steps, "lstm_input_gate", ti, format!("i = σ(W_i·[h,x] + b_i) = {}", fmt_vec(&i, 6)));
                let g = tanh(&gate("W_g", "b_g"));
                push(&mut steps, "lstm_candidate", ti, format!("c̃ = tanh(W_c·[h,x] + b_c) = {}", fmt_vec(&g, 6)));
                let fc = mul(&f, &c);
                push(&mut steps, "lstm_forget_mul", ti, format!("f ⊙ c{} = {}", pv(t), fmt_vec(&fc, 6)));
                let ig = mul(&i, &g);
                push(&mut steps, "lstm_input_mul", ti, format!("i ⊙ c̃ = {}", fmt_vec(&ig, 6)));
                c = add(&fc, &ig);
                push(&mut steps, "lstm_cell_update", ti, format!("c{t} = f⊙c{} + i⊙c̃ = {}", pv(t), fmt_vec(&c, 6)));
                let o = sigmoid(&gate("W_o", "b_o"));
                push(&mut steps, "lstm_output_gate", ti, format!("o = σ(W_o·[h,x] + b_o) = {}", fmt_vec(&o, 6)));
                h = mul(&o, &tanh(&c));
                push(&mut steps, "lstm_hidden", ti, format!("h{t} = o ⊙ tanh(c{t}) = {}", fmt_vec(&h, 6)));
            }
            _ => {
                let v = concat(&h, x);
                push(&mut steps, "gru_concat", ti, format!("[h{}, x{t}] = {}", pv(t), fmt_vec(&v, 9)));
                let r = sigmoid(&add(&matvec(&mat("gru", "W_r"), &v), &vecw("gru", "b_r")));
                push(&mut steps, "gru_reset", ti, format!("r = σ(W_r·[h,x] + b_r) = {}", fmt_vec(&r, 6)));
                let z = sigmoid(&add(&matvec(&mat("gru", "W_z"), &v), &vecw("gru", "b_z")));
                push(&mut steps, "gru_update", ti, format!("z = σ(W_z·[h,x] + b_z) = {}", fmt_vec(&z, 6)));
                let rh = mul(&r, &h);
                push(&mut steps, "gru_reset_mul", ti, format!("r ⊙ h{} = {}", pv(t), fmt_vec(&rh, 6)));
                let hc = tanh(&add(&matvec(&mat("gru", "W_h"), &concat(&rh, x)), &vecw("gru", "b_h")));
                push(&mut steps, "gru_candidate", ti, format!("h̃ = tanh(W_h·[r⊙h, x] + b_h) = {}", fmt_vec(&hc, 6)));
                let keep: Vector = z.iter().zip(&h).map(|(q, x)| (1.0 - q) * x).collect();
                h = add(&keep, &mul(&z, &hc));
                push(&mut steps, "gru_mix", ti, format!("h{t} = (1−z)⊙h{} + z⊙h̃ = {}", pv(t), fmt_vec(&h, 6)));
            }
        }
        let p = softmax(&add(&matvec(&mat(model, "W_hy"), &h), &vecw(model, "b_y")));
        let guess = argmax(&p);
        loss -= (p[ys[t]] + 1e-12).ln();
        guesses.push(guess);
        push(&mut steps, &format!("{model}_output"), ti,
             format!("y{t} = softmax(W_hy·h{t} + b_y) = {}  →  '{}'", fmt_vec(&p, 6), VOCAB[guess]));
    }
    loss /= xs.len() as f64;
    push(&mut steps, &format!("{model}_done"), xs.len() as i32 - 1, format!("loss = {loss:.3}"));
    Run { model: model.into(), steps, guesses, targets: ys, loss }
}

pub fn bar_image(kind: &str, pos: usize) -> [[f64; 8]; 8] {
    let mut img = [[0.0; 8]; 8];
    if kind == "vertical" || kind == "plus" {
        for row in img.iter_mut().take(7).skip(1) {
            row[pos] = 1.0;
        }
    }
    if kind == "horizontal" || kind == "plus" {
        for c in 1..7 {
            img[pos][c] = 1.0;
        }
    }
    img
}

pub fn cnn_sample(name: &str) -> [[f64; 8]; 8] {
    match name {
        "vertical" => bar_image("vertical", 3),
        "horizontal" => bar_image("horizontal", 4),
        _ => bar_image("plus", 3),
    }
}

fn cnn(sample: &str) -> Run {
    let img = cnn_sample(sample);
    let mut steps = Vec::new();
    push(&mut steps, "cnn_start", -1, "x ∈ ℝ^(8×8)".into());
    push(&mut steps, "cnn_kernels", -1, "K₁, K₂ ∈ ℝ^(3×3)".into());
    let mut fm = [[[0.0f64; 6]; 6]; 2];
    let mut pos = 0;
    for r in 0..6 {
        for c in 0..6 {
            for (k, ker) in KERNELS.iter().enumerate() {
                let mut s = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        s += img[r + i][c + j] * ker[i][j];
                    }
                }
                fm[k][r][c] = s;
            }
            push(&mut steps, "cnn_conv", pos, format!("F₁[{r},{c}] = {:.0}  F₂[{r},{c}] = {:.0}", fm[0][r][c], fm[1][r][c]));
            pos += 1;
        }
    }
    push(&mut steps, "cnn_relu", pos, "R = max(0, F)".into());
    let mut pooled = [[[0.0f64; 3]; 3]; 2];
    for r in 0..3 {
        for c in 0..3 {
            for k in 0..2 {
                let m = |a: usize, b: usize| fm[k][a][b].max(0.0);
                pooled[k][r][c] = m(2 * r, 2 * c).max(m(2 * r, 2 * c + 1)).max(m(2 * r + 1, 2 * c)).max(m(2 * r + 1, 2 * c + 1));
            }
            push(&mut steps, "cnn_pool", pos, format!("P₁[{r},{c}] = {:.0}  P₂[{r},{c}] = {:.0}", pooled[0][r][c], pooled[1][r][c]));
            pos += 1;
        }
    }
    let flat: Vector = pooled.iter().flat_map(|m| m.iter().flat_map(|row| row.iter().cloned())).collect();
    push(&mut steps, "cnn_flatten", pos, format!("v = flatten(P) ∈ ℝ^{}", flat.len()));
    let logits = add(&matvec(&mat("cnn", "W_d"), &flat), &vecw("cnn", "b_d"));
    push(&mut steps, "cnn_dense", pos, format!("z = W·v + b = {}", fmt_vec(&logits, 6)));
    let p = softmax(&logits);
    push(&mut steps, "cnn_softmax", pos, format!("p = softmax(z) = {}", fmt_vec(&p, 6)));
    let target = CNN_CLASSES.iter().position(|c| *c == sample).unwrap_or(2);
    Run { model: "cnn".into(), steps, guesses: vec![argmax(&p)], targets: vec![target], loss: -(p[target] + 1e-12).ln() }
}

/// Run one model ("rnn", "lstm", "gru", "cnn"); `sample` is only used by the CNN.
pub fn run(model: &str, sample: &str) -> Option<Run> {
    match model {
        "rnn" | "lstm" | "gru" => Some(recurrent(model, WORD)),
        "cnn" => Some(cnn(sample)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trained_sequence_models_predict_every_letter() {
        for m in ["rnn", "lstm", "gru"] {
            let r = run(m, "").unwrap();
            assert_eq!(r.guesses, r.targets, "{m}");
            assert!(r.loss < 0.5);
        }
    }

    #[test]
    fn cnn_classifies_every_sample() {
        for s in CNN_CLASSES {
            let r = run("cnn", s).unwrap();
            assert_eq!(r.guesses, r.targets, "{s}");
            assert_eq!(r.steps.iter().filter(|x| x.phase == "cnn_conv").count(), 36);
        }
    }
}
