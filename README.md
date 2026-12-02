# neurz

**See RNN, LSTM, GRU and CNN work, one operation at a time.**

neurz is an educational desktop app that runs small neural networks with real NumPy
arithmetic, records every operation and lets you play, pause, step and scrub through
them like a video. Every number on screen is the number the network actually computed;
every box, gate, wire and matrix can be clicked for an explanation in plain language,
in detail or as a formula.

![LSTM forget gate](docs/lstm.png)

## What you can watch

| Model | Task | What is animated |
|---|---|---|
| **RNN** | reads `n e u r` and predicts the next letter (`e u r z`) | the network unrolled in time: input, `W_xh·x`, `W_hh·h`, sum + bias, tanh, softmax |
| **LSTM** | same task | forget / input / output gates, candidate memory, the cell-state highway, `f ⊙ c + i ⊙ c̃`, `o ⊙ tanh(c)` |
| **GRU** | same task | reset and update gates, `r ⊙ h`, the candidate, the `(1 − z)·h + z·h̃` mix |
| **CNN** | is this 8×8 picture a vertical bar, a horizontal bar or a plus? | the 3×3 window sliding over the image, `x ⊙ K` and its sum, feature maps filling cell by cell, ReLU, max-pooling with the chosen maximum marked, flatten, dense, softmax |

![CNN convolution](docs/cnn.png)

- **Playback:** play / pause, step forward and back, jump to start or end, loop, speed 0.25×–8×, a timeline grouped by time step that you can click or drag.
- **Click to learn:** clicking any element opens a short bubble next to it; the panel on the right explains it at three levels (Simple · Detailed · Math) with links to related concepts.
- **"Now" card:** what the current step does, the operation with its own numbers, and whether the guess was right.
- **Trained vs. random weights:** switch to an untrained network (any seed) and watch the predictions and the loss fall apart.
- Turkish and English interface, Night and Paper themes, keyboard shortcuts, settings remembered between runs.

## Download (portable, nothing to install)

Every release on the [Releases page](https://github.com/bayramkotan/neurz/releases) carries ready-to-run builds:

| System | File | How to start |
|---|---|---|
| Windows 10/11 | `neurz-<version>-windows-x64.exe` | double-click (SmartScreen: *More info → Run anyway*) |
| Linux x86-64 | `neurz-<version>-linux-x86_64.AppImage` | `chmod +x neurz-*.AppImage && ./neurz-*.AppImage` |
| macOS (Apple silicon) | `neurz-<version>-macos-arm64.zip` | unzip, then right-click `neurz.app` → *Open* (the app is not notarised) |

## Install

The desktop app (Python, PyPI):

```bash
pip install neurz
neurz        # or: nz
```

Python 3.10+ with PySide6 and NumPy; runs on Windows, Linux and macOS.

The same runs, step by step in the terminal or in your own code, without the window:

```bash
npm install -g neurz         # JavaScript (npm)
neurz run lstm

cargo install neurz          # Rust (crates.io)
neurz run cnn --sample plus
```

```js
import { run } from "neurz";
const r = run("gru");        // r.steps: [{ phase, t, formula }], r.guesses, r.loss
```

```rust
let r = neurz::run("lstm", "").unwrap();   // r.steps, r.guesses, r.loss
```

All three packages are called `neurz` and share the same trained weights;
`neurz gui` in the npm and Rust versions opens the Python desktop app if it is installed.

## Command line

```bash
nz -V                              # version
nz models                          # list the models
nz run lstm                        # print every step with its numbers
nz run rnn --random --seed 3       # the same with untrained weights
nz run cnn --sample vertical
nz concepts                        # every concept key
nz explain forget_gate --level math
nz update                          # upgrade with this Python's pip
```

## Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| → / ← | step forward / back |
| Home / End | start / end |
| + / − | faster / slower |
| L | loop |
| 1 2 3 4 | RNN · LSTM · GRU · CNN |
| F1 F2 F3 | Simple · Detailed · Math explanation |

## How it works

`neurz.core` has no Qt in it. Each model runs once (`core/models.py`) and writes every
operation down as a frame: which elements are active, along which wires the data moves,
every vector known so far and the formula with its numbers. The GUI player only moves
through these frames, so stepping back never recomputes anything. The trained weights
in `core/weights.json` come from `tools/train_weights.py`, which trains the tiny
networks with plain finite-difference gradients, no deep-learning library needed.

## Development

```bash
git clone https://github.com/bayramkotan/neurz
cd neurz
pip install -e .[dev]
pytest          # Python
npm test        # JavaScript (js/)
cargo test      # Rust (rust/)
```

Portable build for the machine you are on: `pip install pyinstaller pillow` and
`python packaging/build.py` (result in `dist/`).

Pushing a `vX.Y.Z` tag runs `.github/workflows/release.yml` as one run: the tests of all
three languages, portable builds on Windows, Linux and macOS attached to a GitHub
release, and publishing to PyPI, npm (Trusted Publishing, no token) and crates.io
(secrets: `PYPI_API_TOKEN`, `CARGO_REGISTRY_TOKEN`).

## License

MIT. Bundled fonts: Inter and JetBrains Mono (SIL Open Font License 1.1).
