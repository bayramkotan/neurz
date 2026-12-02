import re

import numpy as np
import pytest

from neurz.core import data, glossary, i18n, models
from neurz.core.trace import sigmoid


@pytest.mark.parametrize("model", ["rnn", "lstm", "gru"])
def test_trained_sequence_models_predict_every_next_letter(model):
    tr = models.build(model)
    outs = [f for f in tr.frames if "guess" in f.extra]
    assert len(outs) == 4
    assert all(f.extra["guess"] == f.extra["target"] for f in outs)


@pytest.mark.parametrize("sample", data.CNN_CLASSES)
def test_trained_cnn_classifies_every_sample(sample):
    tr = models.build("cnn", sample=sample)
    assert tr.meta["guess"] == data.CNN_CLASSES.index(sample)


def test_rnn_trace_matches_plain_forward():
    W = data.weights("rnn")
    xs, _ = data.sequence()
    hs, ps = models.rnn_forward(W, xs)
    last = models.trace_rnn(W).frames[-1].values
    for t in range(4):
        assert np.allclose(last[f"h{t}"], hs[t])
        assert np.allclose(last[f"p{t}"], ps[t])


def test_lstm_trace_matches_plain_forward():
    W = data.weights("lstm", trained=False, seed=11)
    xs, _ = data.sequence()
    hs, cs, ps = models.lstm_forward(W, xs)
    last = models.trace_lstm(W).frames[-1].values
    for t in range(4):
        assert np.allclose(last[f"h{t}"], hs[t])
        assert np.allclose(last[f"c{t}"], cs[t])
        assert np.allclose(last[f"p{t}"], ps[t])


def test_lstm_cell_update_formula():
    W = data.weights("lstm")
    tr = models.trace_lstm(W)
    fr = next(f for f in tr.frames if f.phase == "lstm_cell_update")
    v = fr.values
    assert np.allclose(v["c"], v["f"] * v["c_prev"] + v["i"] * v["g"])


def test_gru_trace_matches_plain_forward_and_mix():
    W = data.weights("gru", trained=False, seed=5)
    xs, _ = data.sequence()
    hs, _ = models.gru_forward(W, xs)
    tr = models.trace_gru(W)
    last = tr.frames[-1].values
    for t in range(4):
        assert np.allclose(last[f"h{t}"], hs[t])
    mix = next(f for f in tr.frames if f.phase == "gru_mix").values
    assert np.allclose(mix["h"], (1 - mix["z"]) * mix["h_prev"] + mix["z"] * mix["hc"])
    assert np.allclose(mix["r"], sigmoid(W["W_r"] @ mix["v"] + W["b_r"]))


def test_conv_is_sum_of_products():
    img = data.CNN_SAMPLES["plus"]
    k = data.KERNELS[0]
    out = models.conv2d_valid(img, k)
    assert out.shape == (6, 6)
    assert out[2, 1] == pytest.approx(float(np.sum(img[2:5, 1:4] * k)))


def test_cnn_trace_fills_maps_cell_by_cell():
    tr = models.build("cnn")
    conv = [f for f in tr.frames if f.phase == "cnn_conv"]
    pool = [f for f in tr.frames if f.phase == "cnn_pool"]
    assert len(conv) == 36 and len(pool) == 9
    first = conv[0].values["fmap0"]
    assert np.isnan(first).sum() == 35
    assert not np.isnan(conv[-1].values["fmap0"]).any()


def test_random_weights_are_seeded():
    a = data.weights("rnn", trained=False, seed=3)["W_xh"]
    b = data.weights("rnn", trained=False, seed=3)["W_xh"]
    c = data.weights("rnn", trained=False, seed=4)["W_xh"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_glossary_complete_in_both_languages():
    for key in glossary.keys():
        for lang in ("tr", "en"):
            g = glossary.get(key, lang)
            for f in ("title", "simple", "detail", "math"):
                assert g[f].strip(), (key, lang, f)
        for r in glossary.related(key):
            assert r in glossary.G, (key, r)


def test_every_frame_concept_and_phase_has_text():
    for m in models.MODELS:
        for fr in models.build(m).frames:
            assert fr.concept in glossary.G, (m, fr.concept)
            for lang in ("tr", "en"):
                assert fr.phase in i18n.PHASES[lang], (lang, fr.phase)


def test_view_concepts_exist():
    import pathlib
    src = pathlib.Path(models.__file__).resolve().parents[1] / "gui"
    used = set()
    for py in src.rglob("*.py"):
        used |= set(re.findall(r'concept="([a-z_]+)"', py.read_text(encoding="utf-8")))
    assert used <= set(glossary.G) | set(models.MODELS), used - set(glossary.G)


def test_ui_keys_match_between_languages():
    assert set(i18n.UI["tr"]) == set(i18n.UI["en"])
    assert set(i18n.PHASES["tr"]) == set(i18n.PHASES["en"])


def test_app_icon_and_fonts_are_package_data():
    from importlib import resources
    assets = resources.files("neurz.assets")
    assert assets.joinpath("icon.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert any(f.name.endswith(".ttf") for f in assets.joinpath("fonts").iterdir())
