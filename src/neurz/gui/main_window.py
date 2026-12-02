"""Main window: models on the left, the simulation in the middle, explanations on the right."""
from __future__ import annotations

import json
import threading
import urllib.request

from PySide6.QtCore import QObject, QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QSizePolicy, QSpinBox,
                               QStackedWidget, QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from ..core import data, glossary, models
from ..core.i18n import LANGS, phase, ui
from ..settings import Settings
from .player import SPEEDS, Player
from .theme import Palette, stylesheet
from .views.cell_view import GRUView, LSTMView
from .views.cnn_view import CNNView
from .views.rnn_view import RNNView
from .widgets import Logo, ModelCard, Timeline, icon

MODEL_TITLES = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "cnn": "CNN"}
MODEL_CONCEPTS = {
    "rnn": ["rnn", "unrolling", "timestep", "one_hot", "hidden_state", "weights_xh", "weights_hh", "bias", "tanh",
            "weights_hy", "softmax", "loss", "vanishing_gradient"],
    "lstm": ["lstm", "cell_state", "hidden_state", "concat", "forget_gate", "input_gate", "candidate", "output_gate",
             "hadamard", "sigmoid", "tanh", "one_hot", "softmax", "loss", "vanishing_gradient"],
    "gru": ["gru", "hidden_state", "concat", "reset_gate", "update_gate", "gru_candidate", "gru_mix", "hadamard",
            "sigmoid", "tanh", "one_hot", "softmax", "loss"],
    "cnn": ["cnn", "input_image", "kernel", "convolution", "receptive_field", "feature_map", "relu", "maxpool",
            "flatten", "dense", "softmax"],
}


def eyebrow(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("eyebrow")
    return lab


class _UpdateSignal(QObject):
    done = Signal(str, str)   # latest version, error


class ConceptPopup(QFrame):
    """Small bubble next to the clicked element: plain-language first, 'more' opens the panel."""

    more = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.key = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.box = QFrame()
        self.box.setObjectName("popup")
        outer.addWidget(self.box)
        lay = QVBoxLayout(self.box)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("popupTitle")
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setObjectName("popupBody")
        self.btn = QPushButton()
        self.btn.setObjectName("link")
        self.btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn.clicked.connect(lambda: (self.hide(), self.more.emit(self.key)))
        lay.addWidget(self.title)
        lay.addWidget(self.body)
        lay.addWidget(self.btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.setFixedWidth(340)

    def show_concept(self, key: str, lang: str, pos: QPoint, pal: Palette) -> None:
        self.key = key
        g = glossary.get(key, lang)
        self.title.setText(g["title"])
        self.body.setText(g["simple"])
        self.btn.setText(ui(lang, "more"))
        h = pal.hex
        self.box.setStyleSheet(
            f"QFrame#popup {{ background: {h['raised']}; border: 1px solid {h['line2']}; border-radius: 14px; }}"
            f"QLabel#popupTitle {{ font-family: 'Inter Display'; font-size: 13pt; font-weight: 600; color: {h['text']}; }}"
            f"QLabel#popupBody {{ color: {h['muted']}; font-size: 10pt; line-height: 140%; }}")
        self.adjustSize()
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        geo = scr.availableGeometry()
        x = min(pos.x() + 14, geo.right() - self.width() - 8)
        y = min(pos.y() + 14, geo.bottom() - self.height() - 8)
        self.move(x, y)
        self.show()


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.s = settings or Settings()
        self.lang = self.s["lang"]
        self.pal = Palette(self.s["theme"])
        self.model = self.s["model"] if self.s["model"] in models.MODELS else "lstm"
        self.trace = None
        self.follow = True
        self.concept = "lstm"
        self.player = Player(self)
        self.player.speed_i = int(self.s.get("speed_i", 3))
        self.player.loop = bool(self.s.get("loop", False))
        self.popup = ConceptPopup(self)
        self.popup.more.connect(self._more)
        self._upd = _UpdateSignal()
        self._upd.done.connect(self._update_result)

        self.setWindowTitle(f"neurz {__version__}")
        scr = QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.resize(min(1900, int(g.width() * 0.94)), min(1120, int(g.height() * 0.92)))
        else:
            self.resize(1640, 960)
        self.setMinimumSize(1200, 760)
        self._build()
        self._build_menu()
        self.player.frameChanged.connect(self._on_frame)
        self.player.indexChanged.connect(self._on_index)
        self.player.stateChanged.connect(self._on_state)
        self.apply_theme()
        self.retranslate()
        self.select_model(self.model)

    # ================================================================== layout
    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---------------- left: models, weights, concepts
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(250)
        sl = QVBoxLayout(self.sidebar)
        sl.setContentsMargins(18, 16, 18, 16)
        sl.setSpacing(8)
        self.logo = Logo()
        sl.addWidget(self.logo)
        sl.addSpacing(10)
        self.lbl_models = eyebrow("")
        sl.addWidget(self.lbl_models)
        self.cards = {}
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        for k in models.MODELS:
            c = ModelCard(k, MODEL_TITLES[k], "")
            c.clicked.connect(lambda _=False, k=k: self.select_model(k))
            grp.addButton(c)
            self.cards[k] = c
            sl.addWidget(c)
        sl.addSpacing(12)
        self.lbl_weights = eyebrow("")
        sl.addWidget(self.lbl_weights)
        wrow = QHBoxLayout()
        wrow.setSpacing(0)
        self.btn_trained = QPushButton()
        self.btn_trained.setObjectName("segL")
        self.btn_random = QPushButton()
        self.btn_random.setObjectName("segR")
        for b in (self.btn_trained, self.btn_random):
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            wrow.addWidget(b)
        wg = QButtonGroup(self)
        wg.addButton(self.btn_trained)
        wg.addButton(self.btn_random)
        self.btn_trained.setChecked(bool(self.s["trained"]))
        self.btn_random.setChecked(not self.s["trained"])
        self.btn_trained.clicked.connect(self.rebuild)
        self.btn_random.clicked.connect(self.rebuild)
        wrow.addSpacing(8)
        self.seed = QSpinBox()
        self.seed.setRange(0, 9999)
        self.seed.setValue(int(self.s["seed"]))
        self.seed.setFixedWidth(70)
        self.seed.valueChanged.connect(self.rebuild)
        wrow.addWidget(self.seed)
        sl.addLayout(wrow)
        self.sample = QComboBox()
        self.sample.currentIndexChanged.connect(self.rebuild)
        sl.addWidget(self.sample)
        sl.addSpacing(12)
        self.lbl_concepts = eyebrow("")
        sl.addWidget(self.lbl_concepts)
        self.concepts = QListWidget()
        self.concepts.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.concepts.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.concepts.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.concepts.itemClicked.connect(lambda it: self.show_concept(it.data(Qt.ItemDataRole.UserRole), pin=True))
        sl.addWidget(self.concepts, 1)
        h.addWidget(self.sidebar)

        # ---------------- centre: header, stage, transport
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        head = QFrame()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(28, 18, 28, 6)
        self.phase_title = QLabel()
        self.phase_title.setObjectName("phaseTitle")
        self.t_chip = QLabel()
        self.t_chip.setObjectName("chip")
        self.counter = QLabel()
        self.counter.setObjectName("counter")
        hl.addWidget(self.phase_title)
        hl.addSpacing(10)
        hl.addWidget(self.t_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        hl.addStretch(1)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        hl.addWidget(self.hint)
        hl.addSpacing(16)
        hl.addWidget(self.counter)
        cl.addWidget(head)

        self.stage = QStackedWidget()
        self.views = {"rnn": RNNView(), "lstm": LSTMView(), "gru": GRUView(), "cnn": CNNView()}
        for k, v in self.views.items():
            v.clicked.connect(self._canvas_click)
            self.stage.addWidget(v)
        cl.addWidget(self.stage, 1)

        tr = QFrame()
        tr.setObjectName("transport")
        tl = QVBoxLayout(tr)
        tl.setContentsMargins(24, 8, 24, 12)
        tl.setSpacing(4)
        self.timeline = Timeline()
        self.timeline.seek.connect(lambda i: (self.player.pause(), self.player.seek(i, animate=True)))
        tl.addWidget(self.timeline)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_first = self._ibtn("first", self.player.first)
        self.b_prev = self._ibtn("prev", lambda: self.player.step(-1))
        self.b_play = QPushButton()
        self.b_play.setObjectName("play")
        self.b_play.setFixedSize(44, 44)
        self.b_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.b_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_play.clicked.connect(self.player.toggle)
        self.b_next = self._ibtn("next", lambda: self.player.step(1))
        self.b_last = self._ibtn("last", self.player.last)
        self.b_loop = self._ibtn("loop", self._toggle_loop)
        self.b_loop.setCheckable(True)
        self.b_loop.setChecked(self.player.loop)
        for b in (self.b_first, self.b_prev, self.b_play, self.b_next, self.b_last):
            row.addWidget(b)
        row.addSpacing(10)
        row.addWidget(self.b_loop)
        row.addStretch(1)
        self.lbl_speed = QLabel()
        self.lbl_speed.setObjectName("muted")
        row.addWidget(self.lbl_speed)
        self.b_slow = QPushButton("−")
        self.b_fast = QPushButton("+")
        self.speed_val = QLabel()
        self.speed_val.setObjectName("chip")
        self.speed_val.setMinimumWidth(54)
        self.speed_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for b, fn in ((self.b_slow, self._slower), (self.b_fast, self._faster)):
            b.setFixedSize(32, 32)
            b.setObjectName("speedBtn")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(fn)
        row.addWidget(self.b_slow)
        row.addWidget(self.speed_val)
        row.addWidget(self.b_fast)
        tl.addLayout(row)
        cl.addWidget(tr)
        h.addWidget(centre, 1)

        # ---------------- right: now + explanation
        self.explain = QFrame()
        self.explain.setObjectName("explain")
        self.explain.setFixedWidth(356)
        el = QVBoxLayout(self.explain)
        el.setContentsMargins(22, 20, 22, 16)
        el.setSpacing(10)
        self.lbl_now = eyebrow("")
        el.addWidget(self.lbl_now)
        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)
        self.now_text = QLabel()
        self.now_text.setWordWrap(True)
        self.now_text.setTextFormat(Qt.TextFormat.RichText)
        self.now_text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.lbl_formula = eyebrow("")
        self.formula = QLabel()
        self.formula.setObjectName("formula")
        self.formula.setWordWrap(True)
        self.formula.setTextFormat(Qt.TextFormat.PlainText)
        self.formula.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cv.addWidget(self.now_text)
        cv.addWidget(self.lbl_formula)
        cv.addWidget(self.formula)
        el.addWidget(card)
        el.addSpacing(8)
        erow = QHBoxLayout()
        self.lbl_explain = eyebrow("")
        erow.addWidget(self.lbl_explain)
        erow.addStretch(1)
        self.level_btns = {}
        lg = QButtonGroup(self)
        for k, name in zip(glossary.LEVELS, ("segL", "seg", "segR")):
            b = QPushButton()
            b.setObjectName(name)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=k: self.set_level(k))
            lg.addButton(b)
            erow.addWidget(b)
            self.level_btns[k] = b
        self.level_btns[self.s["level"] if self.s["level"] in glossary.LEVELS else "simple"].setChecked(True)
        el.addLayout(erow)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(lambda url: self.show_concept(url.toString().split(":", 1)[-1], pin=True))
        el.addWidget(self.browser, 1)
        self.b_follow = QPushButton()
        self.b_follow.setObjectName("link")
        self.b_follow.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_follow.clicked.connect(self._follow_again)
        el.addWidget(self.b_follow, 0, Qt.AlignmentFlag.AlignLeft)
        h.addWidget(self.explain)

        self.sidebar.setVisible(bool(self.s["show_left"]))
        self.explain.setVisible(bool(self.s["show_right"]))

    def _ibtn(self, kind: str, fn) -> QPushButton:
        b = QPushButton()
        b.setObjectName("icon")
        b.setFixedSize(38, 38)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setProperty("kind", kind)
        b.clicked.connect(fn)
        return b

    # ================================================================== menu
    def _act(self, menu, text, fn, shortcut=None, checkable=False, checked=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def _build_menu(self) -> None:
        mb = self.menuBar()
        mb.clear()
        L = self.lang
        m = mb.addMenu(ui(L, "menu_file"))
        self._act(m, ui(L, "quit"), self.close, "Ctrl+Q")

        m = mb.addMenu(ui(L, "menu_view"))
        tm = m.addMenu(ui(L, "theme"))
        g = QActionGroup(self)
        for k in ("night", "paper"):
            a = self._act(tm, ui(L, "theme_" + ("dark" if k == "night" else "light")), lambda _=False, k=k: self.set_theme(k),
                          checkable=True, checked=self.pal.name == k)
            g.addAction(a)
        lm = m.addMenu(ui(L, "language"))
        g2 = QActionGroup(self)
        for k, name in LANGS.items():
            a = self._act(lm, name, lambda _=False, k=k: self.set_lang(k), checkable=True, checked=self.lang == k)
            g2.addAction(a)
        m.addSeparator()
        self._act(m, ui(L, "show_left"), lambda on: self._panel("show_left", self.sidebar, on), "Ctrl+B", True,
                  self.sidebar.isVisible())
        self._act(m, ui(L, "show_right"), lambda on: self._panel("show_right", self.explain, on), "Ctrl+E", True,
                  self.explain.isVisible())

        m = mb.addMenu(ui(L, "menu_play"))
        self._act(m, ui(L, "play_pause"), self.player.toggle, "Space")
        self._act(m, ui(L, "step_fwd"), lambda: self.player.step(1), "Right")
        self._act(m, ui(L, "step_back"), lambda: self.player.step(-1), "Left")
        self._act(m, ui(L, "to_start"), self.player.first, "Home")
        self._act(m, ui(L, "to_end"), self.player.last, "End")
        m.addSeparator()
        self._act(m, ui(L, "faster"), self._faster, "+")
        self._act(m, ui(L, "slower"), self._slower, "-")
        self.act_loop = self._act(m, ui(L, "loop"), lambda on: self._toggle_loop(on), "L", True, self.player.loop)

        m = mb.addMenu(ui(L, "menu_model"))
        g3 = QActionGroup(self)
        for n, k in enumerate(models.MODELS, 1):
            a = self._act(m, f"{MODEL_TITLES[k]} — {ui(L, k + '_sub')}", lambda _=False, k=k: self.select_model(k),
                          str(n), True, self.model == k)
            g3.addAction(a)
        m.addSeparator()
        for n, k in enumerate(glossary.LEVELS, 1):
            self._act(m, ui(L, "level_" + k), lambda _=False, k=k: self.set_level(k), f"F{n}")

        m = mb.addMenu(ui(L, "menu_help"))
        self._act(m, ui(L, "shortcuts"), self._shortcuts, "Ctrl+/")
        self._act(m, ui(L, "check_updates"), self.check_updates)
        m.addSeparator()
        self._act(m, ui(L, "about"), self._about)

    # ================================================================== theme / language
    def apply_theme(self) -> None:
        self.setStyleSheet(stylesheet(self.pal))
        for w in [self.logo, self.timeline, *self.cards.values(), *self.views.values()]:
            if hasattr(w, "set_palette"):
                w.set_palette(self.pal)
            else:
                w.pal = self.pal
                w.update()
        for b in (self.b_first, self.b_prev, self.b_next, self.b_last, self.b_loop):
            b.setIcon(icon(b.property("kind"), self.pal.text))
        self._on_state(self.player.playing)

    def set_theme(self, name: str) -> None:
        self.pal = Palette(name)
        self.s["theme"] = name
        self.s.save()
        self.apply_theme()
        self._refresh_text()

    def set_lang(self, lang: str) -> None:
        self.lang = lang
        self.s["lang"] = lang
        self.s.save()
        self.retranslate()
        self._build_menu()

    def retranslate(self) -> None:
        L = self.lang
        self.logo.tagline = ui(L, "app_tagline")
        self.logo.update()
        self.lbl_models.setText(ui(L, "models"))
        self.lbl_weights.setText(ui(L, "weights").upper())
        self.lbl_concepts.setText(ui(L, "concepts"))
        for k, c in self.cards.items():
            c.sub = ui(L, k + "_sub")
            c.update()
        self.btn_trained.setText(ui(L, "trained"))
        self.btn_random.setText(ui(L, "random"))
        self.seed.setToolTip(ui(L, "seed"))
        self.sample.blockSignals(True)
        cur = self.sample.currentData() or self.s.get("sample", "plus")
        self.sample.clear()
        for k in data.CNN_CLASSES:
            self.sample.addItem(ui(L, k), k)
        self.sample.setCurrentIndex(max(0, data.CNN_CLASSES.index(cur)))
        self.sample.blockSignals(False)
        self.lbl_now.setText(ui(L, "now"))
        self.lbl_formula.setText(ui(L, "formula"))
        self.lbl_explain.setText(ui(L, "explain"))
        for k, b in self.level_btns.items():
            b.setText(ui(L, "level_" + k))
        self.lbl_speed.setText(ui(L, "speed"))
        self.hint.setText(ui(L, "click_hint"))
        self.b_follow.setText("↺  " + ("Adımı takip et" if L == "tr" else "Follow the step"))
        for v in self.views.values():
            v.set_lang(L)
        self._fill_concepts()
        if self.trace is not None:
            self.timeline.set_trace(self.trace, self._titles())
        self._refresh_text()

    # ================================================================== model / trace
    def select_model(self, key: str) -> None:
        self.model = key
        self.cards[key].setChecked(True)
        self.s["model"] = key
        self.s.save()
        self.stage.setCurrentWidget(self.views[key])
        self.sample.setVisible(key == "cnn")
        self.seed.setEnabled(True)
        self.follow = True
        self._fill_concepts()
        self.rebuild()

    def rebuild(self) -> None:
        trained = self.btn_trained.isChecked()
        self.seed.setEnabled(not trained)
        sample = self.sample.currentData() or "plus"
        self.s.update(trained=trained, seed=self.seed.value(), sample=sample)
        self.s.save()
        self.trace = models.build(self.model, trained=trained, seed=self.seed.value(), sample=sample)
        view = self.views[self.model]
        view.set_trace(self.trace)
        self.timeline.set_trace(self.trace, self._titles())
        self.player.load(len(self.trace))

    def _titles(self) -> list[str]:
        out = []
        for fr in self.trace.frames:
            out.append(phase(self.lang, fr.phase, **self._fmt(fr))[0])
        return out

    def _fmt(self, fr) -> dict:
        kw = {"t": max(0, fr.t), "r": fr.extra.get("r", 0), "c": fr.extra.get("c", 0)}
        word = self.trace.meta.get("word")
        if word and fr.t >= 0:
            kw["ch"] = word[fr.t]
            kw["nx"] = word[fr.t + 1]
        else:
            kw["ch"] = kw["nx"] = ""
        return kw

    def _fill_concepts(self) -> None:
        self.concepts.clear()
        for k in MODEL_CONCEPTS[self.model]:
            it = QListWidgetItem(_plain(glossary.get(k, self.lang)["title"]))
            it.setData(Qt.ItemDataRole.UserRole, k)
            self.concepts.addItem(it)

    # ================================================================== playback → UI
    def _on_frame(self, i: int, progress: float) -> None:
        self.views[self.model].set_frame(i, progress)
        self.timeline.set_index(i, progress)

    def _on_index(self, i: int) -> None:
        self._refresh_text()

    def _on_state(self, playing: bool) -> None:
        self.b_play.setIcon(icon("pause" if playing else "play", self.pal.accent_text, 24))
        self.speed_val.setText(f"{SPEEDS[self.player.speed_i]:g}×")

    def _refresh_text(self) -> None:
        if self.trace is None:
            return
        fr = self.trace[self.player.index]
        title, body = phase(self.lang, fr.phase, **self._fmt(fr))
        self.phase_title.setText(title)
        self.counter.setText(f"{ui(self.lang, 'step')} {self.player.index + 1} / {len(self.trace)}")
        if self.model == "cnn":
            self.t_chip.setVisible(False)
        else:
            self.t_chip.setVisible(fr.t >= 0)
            self.t_chip.setText(f"t = {fr.t}")
        extra = ""
        if "guess" in fr.extra:
            labels = data.VOCAB if self.model != "cnn" else [ui(self.lang, "class_" + c) for c in data.CNN_CLASSES]
            ok = fr.extra["guess"] == fr.extra["target"]
            col = self.pal.hex["good" if ok else "bad"]
            extra = (f"<br><br><span style='color:{self.pal.hex['muted']}'>{ui(self.lang, 'guess')}:</span> "
                     f"<b>{labels[fr.extra['guess']]}</b> &nbsp; <span style='color:{self.pal.hex['muted']}'>"
                     f"{ui(self.lang, 'target')}:</span> <b>{labels[fr.extra['target']]}</b> &nbsp; "
                     f"<span style='color:{col}'>● {ui(self.lang, 'correct' if ok else 'wrong')}</span>")
        self.now_text.setText(f"<div style='line-height:145%'>{body}{extra}</div>")
        self.formula.setText(fr.formula)
        self._fit_labels()
        if self.follow:
            self.show_concept(fr.concept, pin=False)
        self.b_follow.setVisible(not self.follow)

    def _fit_labels(self) -> None:
        """Word-wrapped QLabels don't grow by themselves inside a fixed-width card; size them to their text."""
        w = self.explain.width() - 44 - 32
        if w <= 50:
            w = 356 - 44 - 32
        for lab in (self.now_text, self.formula):
            lab.setMinimumHeight(lab.heightForWidth(w) + (0 if lab is self.now_text else 4))

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if hasattr(self, "now_text"):
            self._fit_labels()

    # ================================================================== explanations
    def set_level(self, level: str) -> None:
        self.s["level"] = level
        self.s.save()
        self.level_btns[level].setChecked(True)
        self.show_concept(self.concept, pin=not self.follow)

    def show_concept(self, key: str, pin: bool = False) -> None:
        if not key or key not in glossary.G:
            return
        self.concept = key
        if pin:
            self.follow = False
            self.b_follow.setVisible(True)
        level = self.s.get("level", "simple")
        g = glossary.get(key, self.lang)
        h = self.pal.hex
        body = g[level]
        if level == "math":
            body = (f"<div style=\"font-family:'JetBrains Mono'; font-size:10.5pt; line-height:175%; "
                    f"background:{h['bg']}; padding:10px;\">{body}</div>")
        rel = glossary.related(key)
        rel_html = ""
        if rel:
            links = " &nbsp;·&nbsp; ".join(
                f"<a href='concept:{r}' style='color:{h['accent']}; text-decoration:none'>{_plain(glossary.get(r, self.lang)['title'])}</a>"
                for r in rel)
            rel_html = (f"<p style='margin-top:18px; color:{h['faint']}; font-size:8pt; letter-spacing:1px'>"
                        f"{ui(self.lang, 'related').upper()}</p><p style='line-height:160%'>{links}</p>")
        self.browser.setHtml(
            f"<div style='color:{h['text']}'>"
            f"<p style=\"font-family:'Inter Display'; font-size:15pt; font-weight:600; margin:0 0 10px 0\">{g['title']}</p>"
            f"<div style='font-size:10.5pt; line-height:160%; color:{h['text']}'>{body}</div>{rel_html}</div>")
        for i in range(self.concepts.count()):
            it = self.concepts.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.concepts.setCurrentItem(it)
                break
        else:
            self.concepts.clearSelection()

    def _canvas_click(self, concept: str, element: str, gpos: QPointF) -> None:
        self.show_concept(concept, pin=True)
        self.popup.show_concept(concept, self.lang, gpos.toPoint(), self.pal)

    def _more(self, key: str) -> None:
        if not self.explain.isVisible():
            self._panel("show_right", self.explain, True)
        self.set_level("detail")
        self.show_concept(key, pin=True)

    def _follow_again(self) -> None:
        self.follow = True
        self._refresh_text()

    # ================================================================== misc actions
    def _panel(self, key, widget, on) -> None:
        widget.setVisible(bool(on))
        self.s[key] = bool(on)
        self.s.save()

    def _toggle_loop(self, on) -> None:
        self.player.loop = bool(on)
        self.b_loop.setChecked(self.player.loop)
        if hasattr(self, "act_loop"):
            self.act_loop.setChecked(self.player.loop)
        self.s["loop"] = self.player.loop
        self.s.save()

    def _faster(self) -> None:
        self.player.faster()
        self._speed_changed()

    def _slower(self) -> None:
        self.player.slower()
        self._speed_changed()

    def _speed_changed(self) -> None:
        self.speed_val.setText(f"{SPEEDS[self.player.speed_i]:g}×")
        self.s["speed_i"] = self.player.speed_i
        self.s.save()

    def _shortcuts(self) -> None:
        QMessageBox.information(self, ui(self.lang, "shortcuts"), ui(self.lang, "shortcuts_text"))

    def _about(self) -> None:
        QMessageBox.about(self, ui(self.lang, "about"), ui(self.lang, "about_text", v=__version__))

    def check_updates(self) -> None:
        self.statusBar().showMessage(ui(self.lang, "upd_checking"), 3000)

        def work():
            try:
                with urllib.request.urlopen("https://pypi.org/pypi/neurz/json", timeout=8) as r:
                    latest = json.load(r)["info"]["version"]
                self._upd.done.emit(latest, "")
            except Exception as e:  # noqa: BLE001 - shown to the user
                self._upd.done.emit("", str(e))

        threading.Thread(target=work, daemon=True).start()

    def _update_result(self, latest: str, err: str) -> None:
        L = self.lang
        if err:
            QMessageBox.warning(self, ui(L, "check_updates"), ui(L, "upd_fail", err=err))
        elif _vtuple(latest) > _vtuple(__version__):
            QMessageBox.information(self, ui(L, "check_updates"), ui(L, "upd_new", new=latest, cur=__version__))
        else:
            QMessageBox.information(self, ui(L, "check_updates"), ui(L, "upd_latest", v=__version__))

    def closeEvent(self, e) -> None:
        self.s.save()
        super().closeEvent(e)


def _plain(html: str) -> str:
    import re
    return re.sub(r"<[^>]+>", "", html)


def _vtuple(v: str):
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)
