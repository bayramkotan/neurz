import os

import pytest

from neurz import __version__, cli

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.mark.parametrize("flag", ["-v", "-V", "--version", "--Version"])
def test_version_flags(flag, capsys):
    assert cli.main([flag]) == 0
    assert capsys.readouterr().out.strip() == f"neurz {__version__}"


def test_run_prints_every_frame(capsys):
    assert cli.main(["--lang", "en", "run", "gru"]) == 0
    out = capsys.readouterr().out
    assert "Update gate" in out and "h3 = (1−z)" in out


def test_explain(capsys):
    assert cli.main(["--lang", "tr", "explain", "forget_gate", "--level", "math"]) == 0
    assert "Unutma kapısı" in capsys.readouterr().out


def test_unknown_concept():
    assert cli.main(["explain", "nope"]) == 2


def test_window_builds_and_plays(tmp_path):
    from PySide6.QtWidgets import QApplication

    from neurz.gui.main_window import MainWindow
    from neurz.gui.theme import load_fonts
    from neurz.settings import Settings

    app = QApplication.instance() or QApplication([])
    load_fonts()
    s = Settings(tmp_path / "s.json")
    s["lang"] = "en"
    w = MainWindow(s)
    w.show()
    for m in ("rnn", "lstm", "gru", "attn", "cnn", "compare"):
        w.select_model(m)
        n = len(w.trace)
        for i in range(n):
            w.player.seek(i, animate=False)
            w.views[m].grab()
        assert w.player.index == n - 1
        w.player.step(-1)
        assert w.player.index == n - 2
    for name in ("paper", "dusk", "fjord", "oled", "sepia", "forest", "contrast", "night"):
        w.set_theme(name)
    for code in ("de", "ar", "zh", "tr"):
        w.set_lang(code)
        assert w.phase_title.text()
    w.select_model("gru")
    w.word.setText("kelebek")
    w._word_entered()
    assert w.trace.meta["word"] == "kelebek"
    W = {k: v * 0.5 for k, v in w.current_weights().items()}
    w._use_weights(W)
    assert w.btn_yours.isChecked()
    w.select_model("cnn")
    w.sample.setCurrentIndex(3)
    assert w.trace.meta["sample"] == "custom"
    w.close()
    assert (tmp_path / "s.json").exists()
