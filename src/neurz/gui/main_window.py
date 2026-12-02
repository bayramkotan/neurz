"""Main window: models and inputs on the left, the simulation in the middle,
explanations and lessons on the right."""
from __future__ import annotations

import json
import re
import threading
import urllib.request

from PySide6.QtCore import QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from ..core import data, glossary, lessons, models
from ..core.i18n import LANGS, is_rtl, lang_name, phase, ui
from ..settings import Settings
from . import theme
from .dialogs import SettingsDialog, TrainDialog, WeightsDialog
from .player import SPEEDS, Player
from .theme import THEME_ORDER, Palette, stylesheet
from .views.attn_view import AttnView
from .views.cell_view import GRUView, LSTMView
from .views.cnn_view import CNNView
from .views.compare_view import CompareView, build_compare
from .views.rnn_view import RNNView
from .widgets import DrawPad, Logo, ModelCard, Timeline, icon

UI_MODELS = ["rnn", "lstm", "gru", "attn", "cnn", "compare"]
SEQ = ("rnn", "lstm", "gru", "attn")
MODEL_TITLES = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "attn": "Attention", "cnn": "CNN", "compare": "Compare"}
MODEL_CONCEPTS = {
    "rnn": ["rnn", "unrolling", "timestep", "one_hot", "hidden_state", "weights_xh", "weights_hh", "bias", "tanh",
            "weights_hy", "softmax", "loss", "backprop", "vanishing_gradient", "training"],
    "lstm": ["lstm", "cell_state", "hidden_state", "concat", "forget_gate", "input_gate", "candidate", "output_gate",
             "hadamard", "sigmoid", "tanh", "one_hot", "softmax", "loss", "backprop", "vanishing_gradient", "training"],
    "gru": ["gru", "hidden_state", "concat", "reset_gate", "update_gate", "gru_candidate", "gru_mix", "hadamard",
            "sigmoid", "tanh", "one_hot", "softmax", "loss", "backprop", "training"],
    "attn": ["attention", "embedding", "qkv", "attention_scores", "attention_weights", "attention_mix", "softmax",
             "loss", "training"],
    "cnn": ["cnn", "input_image", "kernel", "convolution", "receptive_field", "feature_map", "relu", "maxpool",
            "flatten", "dense", "softmax", "draw_input"],
    "compare": ["compare", "rnn", "lstm", "gru", "attention", "vanishing_gradient", "backprop", "loss"],
}


def eyebrow(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("eyebrow")
    return lab


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html)


def _vtuple(v: str):
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


class _UpdateSignal(QObject):
    done = Signal(str, str)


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
            f"QLabel#popupTitle {{ font-family: '{theme.DISPLAY_FONT}'; font-size: {13 * theme.UI_SCALE:.1f}pt;"
            f" font-weight: 600; color: {h['text']}; }}"
            f"QLabel#popupBody {{ color: {h['muted']}; font-size: {10 * theme.UI_SCALE:.1f}pt; }}")
        self.adjustSize()
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        geo = scr.availableGeometry()
        self.move(min(pos.x() + 14, geo.right() - self.width() - 8), min(pos.y() + 14, geo.bottom() - self.height() - 8))
        self.show()


class LessonPanel(QWidget):
    """Guided steps for the current model, each tied to a moment of the run, and a question."""

    go = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.steps, self.quiz, self.i, self.lang = [], None, 0, "tr"
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(10)
        self.count = QLabel()
        self.count.setObjectName("counter")
        self.title = QLabel()
        self.title.setObjectName("lessonTitle")
        self.title.setWordWrap(True)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        row = QHBoxLayout()
        self.b_prev, self.b_go, self.b_next = QPushButton(), QPushButton(), QPushButton()
        self.b_go.setObjectName("primary")
        for b in (self.b_prev, self.b_go, self.b_next):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(b)
        self.b_prev.clicked.connect(lambda: self._move(-1))
        self.b_next.clicked.connect(lambda: self._move(1))
        self.b_go.clicked.connect(lambda: self.steps and self.go.emit(self.steps[self.i]["phase"]))
        lay.addWidget(self.count)
        lay.addWidget(self.title)
        lay.addWidget(self.text)
        lay.addLayout(row)
        lay.addSpacing(16)
        self.q_eye = eyebrow()
        self.q = QLabel()
        self.q.setWordWrap(True)
        lay.addWidget(self.q_eye)
        lay.addWidget(self.q)
        self.opts = [QRadioButton() for _ in range(4)]
        for o in self.opts:
            lay.addWidget(o)
        crow = QHBoxLayout()
        self.b_check = QPushButton()
        self.b_check.clicked.connect(self._check)
        self.result = QLabel()
        crow.addWidget(self.b_check)
        crow.addWidget(self.result, 1)
        lay.addLayout(crow)
        lay.addStretch(1)

    def load(self, model: str, lang: str) -> None:
        self.lang = lang
        self.steps, self.quiz = lessons.lesson(model, lang)
        self.i = 0
        self.b_prev.setText("← " + ui(lang, "prev"))
        self.b_next.setText(ui(lang, "next") + " →")
        self.b_go.setText(ui(lang, "lesson_go"))
        self.q_eye.setText(ui(lang, "quiz"))
        self.b_check.setText(ui(lang, "check"))
        self.result.setText("")
        if self.quiz:
            self.q.setText(self.quiz["q"])
            for o, t in zip(self.opts, self.quiz["options"]):
                o.setText(t)
                o.setAutoExclusive(False)
                o.setChecked(False)
                o.setAutoExclusive(True)
        for w in (self.q_eye, self.q, self.b_check, *self.opts):
            w.setVisible(self.quiz is not None)
        self._show()

    def _show(self) -> None:
        if not self.steps:
            self.title.setText("")
            self.text.setText("")
            self.count.setText("")
            return
        st = self.steps[self.i]
        self.count.setText(f"{self.i + 1} / {len(self.steps)}")
        self.title.setText(st["title"])
        self.text.setText(f"<div style='line-height:150%'>{st['text']}</div>")
        self.b_prev.setEnabled(self.i > 0)
        self.b_next.setEnabled(self.i < len(self.steps) - 1)

    def _move(self, d: int) -> None:
        self.i = max(0, min(len(self.steps) - 1, self.i + d))
        self._show()
        self.go.emit(self.steps[self.i]["phase"])

    def _check(self) -> None:
        picked = next((k for k, o in enumerate(self.opts) if o.isChecked()), None)
        if picked is None:
            return
        ok = picked == self.quiz["answer"]
        self.result.setText(("✓ " + ui(self.lang, "right")) if ok else ("✗ " + ui(self.lang, "try_again")))
        self.result.setStyleSheet(f"color: {'#8DCB7C' if ok else '#EC6B6B'}; font-weight: 600;")


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.s = settings or Settings()
        self.lang = self.s["lang"] if self.s["lang"] in LANGS else "en"
        self._apply_fonts()
        self.pal = Palette(self.s["theme"])
        self.model = self.s["model"] if self.s["model"] in UI_MODELS else "lstm"
        self.trace = None
        self.custom_W = None          # weights the student trained or edited (current model + word only)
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
            self.resize(min(1920, int(g.width() * 0.94)), min(1120, int(g.height() * 0.92)))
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

        # ---------------- left: models, input, weights, concepts
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(288)
        outer = QVBoxLayout(self.sidebar)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("sideInner")
        sl = QVBoxLayout(inner)
        sl.setContentsMargins(14, 14, 18, 14)
        sl.setSpacing(7)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.logo = Logo()
        sl.addWidget(self.logo)
        sl.addSpacing(6)
        self.lbl_models = eyebrow()
        sl.addWidget(self.lbl_models)
        self.cards = {}
        grp = QButtonGroup(self)
        for k in UI_MODELS:
            c = ModelCard(k, MODEL_TITLES[k], "")
            c.setFixedHeight(52)
            c.clicked.connect(lambda _=False, k=k: self.select_model(k))
            grp.addButton(c)
            self.cards[k] = c
            sl.addWidget(c)
        sl.addSpacing(10)

        # input
        self.lbl_input = eyebrow()
        sl.addWidget(self.lbl_input)
        self.word = QLineEdit(self.s.get("word", data.WORD))
        self.word.returnPressed.connect(self._word_entered)
        sl.addWidget(self.word)
        self.sample = QComboBox()
        self.sample.currentIndexChanged.connect(self._sample_changed)
        sl.addWidget(self.sample)
        self.pad = DrawPad()
        self.pad.changed.connect(self._pad_changed)
        prow = QHBoxLayout()
        prow.addWidget(self.pad)
        prow.addStretch(1)
        self.pad_box = QWidget()
        pv = QVBoxLayout(self.pad_box)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addLayout(prow)
        self.b_clear = QPushButton()
        self.b_clear.clicked.connect(lambda: (self.pad.set_image(self.pad.img * 0), self._pad_changed()))
        pv.addWidget(self.b_clear)
        sl.addWidget(self.pad_box)
        sl.addSpacing(10)

        # weights
        self.lbl_weights = eyebrow()
        sl.addWidget(self.lbl_weights)
        wrow = QHBoxLayout()
        wrow.setSpacing(0)
        self.btn_trained, self.btn_random, self.btn_yours = QPushButton(), QPushButton(), QPushButton()
        for b, name in ((self.btn_trained, "segL"), (self.btn_random, "seg"), (self.btn_yours, "segR")):
            b.setObjectName(name)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            wrow.addWidget(b)
        wg = QButtonGroup(self)
        for b in (self.btn_trained, self.btn_random, self.btn_yours):
            wg.addButton(b)
        self.btn_trained.setChecked(bool(self.s["trained"]))
        self.btn_random.setChecked(not self.s["trained"])
        self.btn_trained.clicked.connect(self._weights_mode)
        self.btn_random.clicked.connect(self._weights_mode)
        self.btn_yours.clicked.connect(self.rebuild)
        sl.addLayout(wrow)
        srow = QHBoxLayout()
        self.lbl_seed = QLabel()
        self.lbl_seed.setObjectName("muted")
        self.seed = QSpinBox()
        self.seed.setRange(0, 9999)
        self.seed.setValue(int(self.s["seed"]))
        self.seed.setFixedWidth(70)
        self.seed.valueChanged.connect(self._weights_mode)
        srow.addWidget(self.lbl_seed)
        srow.addStretch(1)
        srow.addWidget(self.seed)
        sl.addLayout(srow)
        brow = QHBoxLayout()
        self.b_weights = QPushButton()
        self.b_weights.clicked.connect(self._open_weights)
        self.b_train = QPushButton()
        self.b_train.clicked.connect(self._open_train)
        brow.addWidget(self.b_weights)
        brow.addWidget(self.b_train)
        sl.addLayout(brow)
        self.cb_bptt = QCheckBox()
        self.cb_bptt.setChecked(bool(self.s.get("bptt", True)))
        self.cb_bptt.toggled.connect(self._bptt_toggled)
        sl.addWidget(self.cb_bptt)
        sl.addSpacing(10)
        self.lbl_concepts = eyebrow()
        sl.addWidget(self.lbl_concepts)
        self.concepts = QListWidget()
        self.concepts.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.concepts.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.concepts.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.concepts.setMinimumHeight(220)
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
        self.views = {"rnn": RNNView(), "lstm": LSTMView(), "gru": GRUView(), "attn": AttnView(), "cnn": CNNView(),
                      "compare": CompareView()}
        for v in self.views.values():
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
        self.b_slow, self.b_fast = QPushButton("−"), QPushButton("+")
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

        # ---------------- right: explanation and lesson tabs
        self.explain = QFrame()
        self.explain.setObjectName("explain")
        self.explain.setFixedWidth(372)
        el = QVBoxLayout(self.explain)
        el.setContentsMargins(18, 14, 18, 14)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("rightTabs")
        el.addWidget(self.tabs)
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 10, 0, 0)
        pl.setSpacing(10)
        self.lbl_now = eyebrow()
        pl.addWidget(self.lbl_now)
        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)
        self.now_text = QLabel()
        self.now_text.setWordWrap(True)
        self.now_text.setTextFormat(Qt.TextFormat.RichText)
        self.now_text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.lbl_formula = eyebrow()
        self.formula = QLabel()
        self.formula.setObjectName("formula")
        self.formula.setWordWrap(True)
        self.formula.setTextFormat(Qt.TextFormat.PlainText)
        self.formula.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cv.addWidget(self.now_text)
        cv.addWidget(self.lbl_formula)
        cv.addWidget(self.formula)
        pl.addWidget(card)
        pl.addSpacing(6)
        erow = QHBoxLayout()
        self.lbl_explain = eyebrow()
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
        pl.addLayout(erow)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(lambda url: self.show_concept(url.toString().split(":", 1)[-1], pin=True))
        pl.addWidget(self.browser, 1)
        self.b_follow = QPushButton()
        self.b_follow.setObjectName("link")
        self.b_follow.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_follow.clicked.connect(self._follow_again)
        pl.addWidget(self.b_follow, 0, Qt.AlignmentFlag.AlignLeft)
        self.tabs.addTab(page, "")
        self.lesson = LessonPanel()
        self.lesson.go.connect(self._go_phase)
        self.tabs.addTab(self.lesson, "")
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
        self._act(m, ui(L, "settings"), self.open_settings, "Ctrl+,")
        m.addSeparator()
        self._act(m, ui(L, "quit"), self.close, "Ctrl+Q")

        m = mb.addMenu(ui(L, "menu_view"))
        tm = m.addMenu(ui(L, "theme"))
        g = QActionGroup(self)
        for k in THEME_ORDER:
            g.addAction(self._act(tm, ui(L, "theme_" + k), lambda _=False, k=k: self.set_theme(k), checkable=True,
                                  checked=self.pal.name == k))
        lm = m.addMenu(ui(L, "language"))
        g2 = QActionGroup(self)
        for k in LANGS:
            g2.addAction(self._act(lm, lang_name(k), lambda _=False, k=k: self.set_lang(k), checkable=True,
                                   checked=self.lang == k))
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
        for n, k in enumerate(UI_MODELS, 1):
            g3.addAction(self._act(m, f"{self._title(k)} — {ui(L, k + '_sub')}",
                                   lambda _=False, k=k: self.select_model(k), str(n), True, self.model == k))
        m.addSeparator()
        self._act(m, ui(L, "weights_btn"), self._open_weights, "Ctrl+W")
        self._act(m, ui(L, "train_btn"), self._open_train, "Ctrl+T")

        m = mb.addMenu(ui(L, "menu_learn"))
        self._act(m, ui(L, "lesson"), lambda: (self._panel("show_right", self.explain, True),
                                                self.tabs.setCurrentIndex(1)), "Ctrl+L")
        self.act_bptt = self._act(m, ui(L, "bptt"), lambda on: self.cb_bptt.setChecked(on), "B", True,
                                  self.cb_bptt.isChecked())
        m.addSeparator()
        for n, k in enumerate(glossary.LEVELS, 1):
            self._act(m, ui(L, "level_" + k), lambda _=False, k=k: self.set_level(k), f"F{n}")

        m = mb.addMenu(ui(L, "menu_help"))
        self._act(m, ui(L, "shortcuts"), self._shortcuts, "Ctrl+/")
        self._act(m, ui(L, "check_updates"), self.check_updates)
        m.addSeparator()
        self._act(m, ui(L, "about"), self._about)

    def _title(self, k: str) -> str:
        return ui(self.lang, "compare_title") if k == "compare" else MODEL_TITLES[k]

    # ================================================================== theme / fonts / language
    def _apply_fonts(self) -> None:
        theme.set_fonts(self.s.get("ui_font") or theme.BUNDLED_UI, self.s.get("mono_font") or theme.BUNDLED_MONO,
                        float(self.s.get("ui_scale", 1.0)), float(self.s.get("diagram_scale", 1.0)))
        app = QApplication.instance()
        if app is not None:
            f = QFont(theme.UI_FONT)
            f.setPointSizeF(10 * theme.UI_SCALE)
            app.setFont(f)

    def apply_theme(self) -> None:
        self.setStyleSheet(stylesheet(self.pal) + self._extra_qss())
        for w in [self.logo, self.timeline, self.pad, *self.cards.values(), *self.views.values()]:
            if hasattr(w, "set_palette"):
                w.set_palette(self.pal)
            else:
                w.pal = self.pal
                w.update()
        for b in (self.b_first, self.b_prev, self.b_next, self.b_last, self.b_loop):
            b.setIcon(icon(b.property("kind"), self.pal.text))
        self._on_state(self.player.playing)

    def _extra_qss(self) -> str:
        h = self.pal.hex
        k = theme.UI_SCALE
        return f"""
QWidget#sideInner {{ background: {h['surface']}; }}
QLineEdit {{ background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 6px 9px;
            font-family: "{theme.MONO_FONT}"; font-size: {11 * k:.1f}pt; }}
QLineEdit:focus {{ border-color: {h['accent']}; }}
QCheckBox {{ color: {h['muted']}; spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {h['line2']}; background: {h['bg']}; }}
QCheckBox::indicator:checked {{ background: {h['accent']}; border-color: {h['accent']}; }}
QRadioButton {{ color: {h['text']}; spacing: 8px; padding: 3px 0; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 8px; border: 2px solid {h['line2']}; background: {h['bg']}; }}
QRadioButton::indicator:checked {{ border-color: {h['accent']}; background: {h['accent']}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {h['muted']}; padding: 7px 14px; border: none;
               border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {h['text']}; border-bottom: 2px solid {h['accent']}; }}
QLabel#lessonTitle {{ font-family: "{theme.DISPLAY_FONT}"; font-size: {15 * k:.1f}pt; font-weight: 600; }}
QPushButton#primary {{ background: {h['accent']}; color: {h['accent_text']}; border-color: {h['accent']}; }}
QDialog {{ background: {h['surface']}; }}
QTabWidget QWidget {{ background: transparent; }}
QScrollArea {{ background: transparent; }}
"""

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
        QApplication.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_rtl(lang) else Qt.LayoutDirection.LeftToRight)
        self.retranslate()
        self._build_menu()

    def retranslate(self) -> None:
        L = self.lang
        QApplication.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_rtl(L) else Qt.LayoutDirection.LeftToRight)
        self.logo.tagline = ui(L, "app_tagline")
        self.logo.update()
        self.lbl_models.setText(ui(L, "models"))
        self.lbl_input.setText(ui(L, "input"))
        self.lbl_weights.setText(ui(L, "weights").upper())
        self.lbl_concepts.setText(ui(L, "concepts"))
        for k, c in self.cards.items():
            c.title = self._title(k)
            c.sub = ui(L, k + "_sub")
            c.update()
        self.word.setPlaceholderText(ui(L, "word_hint"))
        self.word.setToolTip(ui(L, "word_hint"))
        self.btn_trained.setText(ui(L, "trained"))
        self.btn_random.setText(ui(L, "random"))
        self.btn_yours.setText(ui(L, "yours"))
        self.seed.setToolTip(ui(L, "seed"))
        self.lbl_seed.setText(ui(L, "seed"))
        self.b_weights.setText(ui(L, "weights_btn"))
        self.b_train.setText(ui(L, "train_btn"))
        self.cb_bptt.setText(ui(L, "bptt"))
        self.b_clear.setText(ui(L, "clear"))
        self.sample.blockSignals(True)
        cur = self.sample.currentData() or self.s.get("sample", "plus")
        self.sample.clear()
        for k in data.CNN_CLASSES:
            self.sample.addItem(ui(L, k), k)
        self.sample.addItem(ui(L, "custom"), "custom")
        self.sample.setCurrentIndex(max(0, [*data.CNN_CLASSES, "custom"].index(cur) if cur in
                                        [*data.CNN_CLASSES, "custom"] else 2))
        self.sample.blockSignals(False)
        self.lbl_now.setText(ui(L, "now"))
        self.lbl_formula.setText(ui(L, "formula"))
        self.lbl_explain.setText(ui(L, "explain"))
        for k, b in self.level_btns.items():
            b.setText(ui(L, "level_" + k))
        self.tabs.setTabText(0, ui(L, "tab_explain"))
        self.tabs.setTabText(1, ui(L, "tab_lesson"))
        self.lbl_speed.setText(ui(L, "speed"))
        self.hint.setText(ui(L, "click_hint"))
        self.b_follow.setText("↺  " + ui(L, "follow"))
        for v in self.views.values():
            v.set_lang(L)
            v.bptt_label = ui(L, "bwd_panel")
        self.lesson.load(self.model, L)
        self._fill_concepts()
        if self.trace is not None:
            self.timeline.set_trace(self.trace, self._titles())
        self._refresh_text()

    # ================================================================== model / trace
    def select_model(self, key: str) -> None:
        if key != self.model:
            self.custom_W = None
        self.model = key
        self.cards[key].setChecked(True)
        self.s["model"] = key
        self.s.save()
        self.stage.setCurrentWidget(self.views[key])
        seq = key in SEQ or key == "compare"
        self.word.setVisible(seq)
        self.sample.setVisible(key == "cnn")
        self.pad_box.setVisible(key == "cnn" and self.sample.currentData() == "custom")
        self.cb_bptt.setVisible(key in ("rnn", "lstm", "gru"))
        self.b_train.setVisible(key in SEQ)
        self.b_weights.setVisible(key != "compare")
        self.btn_yours.setVisible(key != "compare")
        self.follow = True
        self._fill_concepts()
        self.lesson.load(key, self.lang)
        self.rebuild()

    def _weights_mode(self) -> None:
        self.custom_W = None
        self.rebuild()

    def _word_entered(self) -> None:
        w = data.clean_word(self.word.text())
        self.word.setText(w)
        self.s["word"] = w
        self.custom_W = None
        self.rebuild()

    def _sample_changed(self) -> None:
        self.pad_box.setVisible(self.model == "cnn" and self.sample.currentData() == "custom")
        if self.sample.currentData() == "custom" and not self.pad.img.any():
            self.pad.set_image(data.CNN_SAMPLES["plus"])
        self.rebuild()

    def _pad_changed(self) -> None:
        if self.model == "cnn":
            self.rebuild(keep_index=True)

    def _bptt_toggled(self, on: bool) -> None:
        self.s["bptt"] = bool(on)
        self.s.save()
        if hasattr(self, "act_bptt"):
            self.act_bptt.setChecked(bool(on))
        self.rebuild()

    def current_weights(self):
        if self.custom_W is not None:
            return self.custom_W
        return data.weights(self.model, self.btn_trained.isChecked(), self.seed.value(), self.word.text())

    def rebuild(self, keep_index: bool = False) -> None:
        trained = self.btn_trained.isChecked()
        if self.custom_W is None and self.btn_yours.isChecked():
            self.btn_trained.setChecked(True)
            trained = True
        self.btn_yours.setEnabled(self.custom_W is not None)
        self.seed.setEnabled(not trained)
        sample = self.sample.currentData() or "plus"
        word = data.clean_word(self.word.text())
        self.s.update(trained=trained, seed=self.seed.value(), sample=sample, word=word)
        self.s.save()
        needs_training = trained and word != data.WORD and self.model in (*SEQ, "compare")
        if needs_training:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.statusBar().showMessage(ui(self.lang, "training"))
            QApplication.processEvents()
        try:
            if self.model == "compare":
                self.trace = build_compare(word, trained, self.seed.value())
            else:
                image = self.pad.img.copy() if (self.model == "cnn" and sample == "custom") else None
                self.trace = models.build(self.model, trained=trained, seed=self.seed.value(), word=word,
                                          sample=sample if sample != "custom" else "plus", image=image,
                                          bptt=self.cb_bptt.isChecked(), weights=self.custom_W)
        finally:
            if needs_training:
                QApplication.restoreOverrideCursor()
                self.statusBar().clearMessage()
        idx = min(self.player.index, len(self.trace) - 1) if keep_index else 0
        view = self.views[self.model]
        view.set_trace(self.trace)
        self.timeline.set_trace(self.trace, self._titles())
        self.player.load(len(self.trace))
        if keep_index:
            self.player.seek(idx, animate=False)

    def _titles(self) -> list[str]:
        return [_plain(phase(self.lang, fr.phase, **self._fmt(fr))[0]) for fr in self.trace.frames]

    def _fmt(self, fr) -> dict:
        kw = {"t": max(0, fr.t), "r": fr.extra.get("r", 0), "c": fr.extra.get("c", 0), "ch": "", "nx": ""}
        word = self.trace.meta.get("word")
        if word and 0 <= fr.t < len(word) - 1:
            kw["ch"] = word[fr.t]
            kw["nx"] = word[fr.t + 1]
        return kw

    def _fill_concepts(self) -> None:
        self.concepts.clear()
        for k in MODEL_CONCEPTS[self.model]:
            it = QListWidgetItem(_plain(glossary.get(k, self.lang)["title"]))
            it.setData(Qt.ItemDataRole.UserRole, k)
            self.concepts.addItem(it)

    def _go_phase(self, ph: str) -> None:
        if self.trace is None:
            return
        if "_bwd" in ph and not self.cb_bptt.isChecked():
            self.cb_bptt.setChecked(True)
        for i, fr in enumerate(self.trace.frames):
            if fr.phase == ph:
                self.player.pause()
                self.player.seek(i, animate=True)
                return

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
        self.phase_title.setText(_plain(title))
        self.counter.setText(f"{ui(self.lang, 'step')} {self.player.index + 1} / {len(self.trace)}")
        self.t_chip.setVisible(self.model != "cnn" and fr.t >= 0)
        self.t_chip.setText(f"t = {fr.t}")
        extra = ""
        if "guess" in fr.extra:
            labels = self.trace.meta.get("vocab") if self.model != "cnn" else \
                [ui(self.lang, "class_" + c) for c in data.CNN_CLASSES]
            tgt = fr.extra.get("target", -1)
            m = self.pal.hex["muted"]
            extra = f"<br><br><span style='color:{m}'>{ui(self.lang, 'guess')}:</span> <b>{labels[fr.extra['guess']]}</b>"
            if tgt is not None and tgt >= 0:
                ok = fr.extra["guess"] == tgt
                col = self.pal.hex["good" if ok else "bad"]
                extra += (f" &nbsp; <span style='color:{m}'>{ui(self.lang, 'target')}:</span> <b>{labels[tgt]}</b>"
                          f" &nbsp; <span style='color:{col}'>● {ui(self.lang, 'correct' if ok else 'wrong')}</span>")
        self.now_text.setText(f"<div style='line-height:145%'>{body}{extra}</div>")
        self.formula.setText(fr.formula)
        self._fit_labels()
        if self.follow:
            self.show_concept(fr.concept, pin=False)
        self.b_follow.setVisible(not self.follow)

    def _fit_labels(self) -> None:
        w = max(200, self.explain.width() - 36 - 32)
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
            body = (f"<div style=\"font-family:'{theme.MONO_FONT}'; font-size:{10.5 * theme.UI_SCALE:.1f}pt; "
                    f"line-height:175%; background:{h['bg']}; padding:10px;\">{body}</div>")
        note = ""
        if g.get("fallback") and level != "math":
            note = f"<p style='color:{h['faint']}; font-size:{8.5 * theme.UI_SCALE:.1f}pt'>{ui(self.lang, 'explain_fallback')}</p>"
        rel = glossary.related(key)
        rel_html = ""
        if rel:
            links = " &nbsp;·&nbsp; ".join(
                f"<a href='concept:{r}' style='color:{h['accent']}; text-decoration:none'>"
                f"{_plain(glossary.get(r, self.lang)['title'])}</a>" for r in rel)
            rel_html = (f"<p style='margin-top:18px; color:{h['faint']}; font-size:{8 * theme.UI_SCALE:.1f}pt; "
                        f"letter-spacing:1px'>{ui(self.lang, 'related').upper()}</p><p style='line-height:160%'>{links}</p>")
        self.browser.setHtml(
            f"<div style='color:{h['text']}'>"
            f"<p style=\"font-family:'{theme.DISPLAY_FONT}'; font-size:{15 * theme.UI_SCALE:.1f}pt; font-weight:600; "
            f"margin:0 0 10px 0\">{g['title']}</p>{note}"
            f"<div style='font-size:{10.5 * theme.UI_SCALE:.1f}pt; line-height:160%'>{body}</div>{rel_html}</div>")
        for i in range(self.concepts.count()):
            it = self.concepts.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.concepts.setCurrentItem(it)
                break
        else:
            self.concepts.clearSelection()

    def _canvas_click(self, concept: str, element: str, gpos: QPointF) -> None:
        self.tabs.setCurrentIndex(0)
        self.show_concept(concept, pin=True)
        self.popup.show_concept(concept, self.lang, gpos.toPoint(), self.pal)

    def _more(self, key: str) -> None:
        if not self.explain.isVisible():
            self._panel("show_right", self.explain, True)
        self.tabs.setCurrentIndex(0)
        self.set_level("detail")
        self.show_concept(key, pin=True)

    def _follow_again(self) -> None:
        self.follow = True
        self._refresh_text()

    # ================================================================== windows
    def open_settings(self) -> None:
        dlg = SettingsDialog(self.s, self.lang, self)
        dlg.setStyleSheet(self.styleSheet())

        def changed():
            self._apply_fonts()
            self.pal = Palette(self.s["theme"])
            self.player.speed_i = int(self.s.get("speed_i", 3))
            self.apply_theme()
            dlg.setStyleSheet(self.styleSheet())
            if self.s["lang"] != self.lang:
                self.set_lang(self.s["lang"])
            else:
                self._build_menu()
                self.retranslate()
            for v in self.views.values():
                v.update()
        dlg.changed.connect(changed)
        dlg.exec()

    def _open_train(self) -> None:
        if self.model not in SEQ:
            return
        self.player.pause()
        dlg = TrainDialog(self.model, data.clean_word(self.word.text()), self.current_weights(), self.lang, self.pal, self)
        dlg.setStyleSheet(self.styleSheet())
        dlg.use.connect(self._use_weights)
        dlg.exec()

    def _open_weights(self) -> None:
        if self.model == "compare":
            return
        dlg = WeightsDialog(self.model, self.current_weights(), self.lang, self.pal, self)
        dlg.setStyleSheet(self.styleSheet())
        dlg.edited.connect(lambda W: self._use_weights(W, keep_index=True))
        dlg.show()

    def _use_weights(self, W, keep_index: bool = False) -> None:
        self.custom_W = W
        self.btn_yours.setEnabled(True)
        self.btn_yours.setChecked(True)
        self.rebuild(keep_index=keep_index)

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
