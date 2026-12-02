"""Settings, training and weight-matrix windows."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDoubleSpinBox, QFontComboBox, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from ..core import data, nets
from ..core.i18n import LANGS, lang_name, ui
from . import theme
from .player import SPEEDS
from .theme import THEME_ORDER, Palette
from .widgets import LossCurve, MatrixGrid


class ThemeSwatch(QWidget):
    """A small preview of a theme: its background, a card, a gate and the heat colours."""

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette(name)
        self.setFixedSize(150, 62)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        p.setPen(QPen(pal.line2, 1))
        p.setBrush(pal.bg)
        p.drawRoundedRect(QRectF(1, 1, 148, 60), 10, 10)
        p.setBrush(pal.surface2)
        p.drawRoundedRect(QRectF(10, 10, 60, 42), 8, 8)
        for k, key in enumerate(("f", "i", "g", "o")):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.role(key))
            p.drawRoundedRect(QRectF(16 + k * 13, 34, 10, 12), 3, 3)
        p.setBrush(pal.text)
        p.drawRoundedRect(QRectF(16, 18, 40, 6), 3, 3)
        for k, v in enumerate((-1, -0.5, 0, 0.5, 1)):
            p.setBrush(pal.heat(v))
            p.drawRoundedRect(QRectF(80 + k * 12, 18, 10, 26), 3, 3)
        p.end()


class SettingsDialog(QDialog):
    changed = Signal()

    def __init__(self, settings, lang: str, parent=None) -> None:
        super().__init__(parent)
        self.s = settings
        self.lang = lang
        self.setWindowTitle(ui(lang, "settings").rstrip("…").rstrip("."))
        self.setMinimumSize(640, 520)
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        lay.addWidget(tabs)

        # ------------------------------------------------ appearance
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(self._eyebrow(ui(lang, "theme").upper()))
        grid = QGridLayout()
        self.theme_btns = {}
        for i, name in enumerate(THEME_ORDER):
            box = QVBoxLayout()
            sw = ThemeSwatch(name)
            b = QPushButton(ui(lang, "theme_" + name))
            b.setCheckable(True)
            b.setChecked(self.s.get("theme") == name)
            b.clicked.connect(lambda _=False, n=name: self._set("theme", n))
            box.addWidget(sw)
            box.addWidget(b)
            w = QWidget()
            w.setLayout(box)
            grid.addWidget(w, i // 4, i % 4)
            self.theme_btns[name] = b
        form.addLayout(grid)
        fl = QFormLayout()
        self.ui_font = QFontComboBox()
        self.ui_font.setCurrentFont(QFont(self.s.get("ui_font") or theme.BUNDLED_UI))
        self.ui_font.currentFontChanged.connect(lambda f: self._set("ui_font", f.family()))
        self.mono_font = QFontComboBox()
        self.mono_font.setFontFilters(QFontComboBox.FontFilter.MonospacedFonts)
        self.mono_font.setCurrentFont(QFont(self.s.get("mono_font") or theme.BUNDLED_MONO))
        self.mono_font.currentFontChanged.connect(lambda f: self._set("mono_font", f.family()))
        self.ui_scale = QSpinBox()
        self.ui_scale.setRange(80, 150)
        self.ui_scale.setSuffix(" %")
        self.ui_scale.setValue(int(round(100 * float(self.s.get("ui_scale", 1.0)))))
        self.ui_scale.valueChanged.connect(lambda v: self._set("ui_scale", v / 100))
        self.dg_scale = QSpinBox()
        self.dg_scale.setRange(70, 160)
        self.dg_scale.setSuffix(" %")
        self.dg_scale.setValue(int(round(100 * float(self.s.get("diagram_scale", 1.0)))))
        self.dg_scale.valueChanged.connect(lambda v: self._set("diagram_scale", v / 100))
        fl.addRow(ui(lang, "ui_font"), self.ui_font)
        fl.addRow(ui(lang, "mono_font"), self.mono_font)
        fl.addRow(ui(lang, "ui_scale"), self.ui_scale)
        fl.addRow(ui(lang, "diagram_scale"), self.dg_scale)
        form.addLayout(fl)
        form.addStretch(1)
        tabs.addTab(page, ui(lang, "appearance"))

        # ------------------------------------------------ language
        page = QWidget()
        v = QVBoxLayout(page)
        self.langs = QListWidget()
        for code in LANGS:
            it = QListWidgetItem(f"{lang_name(code)}   ·   {code}")
            it.setData(Qt.ItemDataRole.UserRole, code)
            self.langs.addItem(it)
            if code == lang:
                self.langs.setCurrentItem(it)
        self.langs.itemClicked.connect(lambda it: self._set("lang", it.data(Qt.ItemDataRole.UserRole)))
        v.addWidget(self.langs)
        tabs.addTab(page, ui(lang, "language"))

        # ------------------------------------------------ playback
        page = QWidget()
        fl2 = QFormLayout(page)
        self.speed = QComboBox()
        for i, sp in enumerate(SPEEDS):
            self.speed.addItem(f"{sp:g}×", i)
        self.speed.setCurrentIndex(int(self.s.get("speed_i", 3)))
        self.speed.currentIndexChanged.connect(lambda i: self._set("speed_i", i))
        fl2.addRow(ui(lang, "default_speed"), self.speed)
        tabs.addTab(page, ui(lang, "playback"))

        row = QHBoxLayout()
        reset = QPushButton(ui(lang, "reset_defaults"))
        reset.clicked.connect(self._reset)
        close = QPushButton(ui(lang, "close"))
        close.clicked.connect(self.accept)
        row.addWidget(reset)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def _eyebrow(self, text):
        lab = QLabel(text)
        lab.setObjectName("eyebrow")
        return lab

    def _set(self, key, value) -> None:
        self.s[key] = value
        if key == "theme":
            for n, b in self.theme_btns.items():
                b.setChecked(n == value)
        self.s.save()
        self.changed.emit()

    def _reset(self) -> None:
        for k, v in (("theme", "night"), ("ui_font", None), ("mono_font", None), ("ui_scale", 1.0),
                     ("diagram_scale", 1.0), ("speed_i", 3)):
            self.s[k] = v
        self.s.save()
        self.changed.emit()
        self.accept()


class TrainDialog(QDialog):
    """Train the current sequence model on the current word and watch the loss fall."""

    use = Signal(object)

    def __init__(self, model: str, word: str, start_weights: dict, lang: str, pal: Palette, parent=None) -> None:
        super().__init__(parent)
        self.model, self.word, self.lang = model, word, lang
        self.W = {k: np.array(v, dtype=float) for k, v in start_weights.items()}
        self.hist: list[float] = []
        self.setWindowTitle(f"{ui(lang, 'train_title')} · {model.upper()} · '{word}'")
        self.setMinimumSize(560, 460)
        lay = QVBoxLayout(self)
        head = QLabel(ui(lang, "loss_curve"))
        head.setObjectName("eyebrow")
        lay.addWidget(head)
        self.curve = LossCurve()
        self.curve.pal = pal
        lay.addWidget(self.curve, 1)
        fl = QFormLayout()
        self.steps = QSpinBox()
        self.steps.setRange(1, 5000)
        self.steps.setValue(100)
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(3)
        self.lr.setRange(0.001, 1.0)
        self.lr.setSingleStep(0.01)
        self.lr.setValue(0.05)
        fl.addRow(ui(lang, "steps"), self.steps)
        fl.addRow(ui(lang, "lr"), self.lr)
        lay.addLayout(fl)
        row = QHBoxLayout()
        b_rand = QPushButton(ui(lang, "reset_random"))
        b_rand.clicked.connect(self._random)
        b_train = QPushButton(ui(lang, "start_training"))
        b_train.setDefault(True)
        b_train.clicked.connect(self._train)
        b_use = QPushButton(ui(lang, "use_weights"))
        b_use.clicked.connect(lambda: (self.use.emit({k: v.copy() for k, v in self.W.items()}), self.accept()))
        row.addWidget(b_rand)
        row.addStretch(1)
        row.addWidget(b_train)
        row.addWidget(b_use)
        lay.addLayout(row)
        xs, ys = data.sequence(word)
        self.xs, self.ys = xs, ys
        self.hist.append(nets.loss_and_grads(model, self.W, xs, ys)[0])
        self.curve.set_values(self.hist)

    def _random(self) -> None:
        self.W = nets.init(self.model, len(data.vocab_for(self.word)), seed=int(np.random.randint(0, 9999)))
        self.hist = [nets.loss_and_grads(self.model, self.W, self.xs, self.ys)[0]]
        self.curve.set_values(self.hist)

    def _train(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        def cb(it, loss, W):
            self.hist.append(loss)
            if it % 5 == 0:
                self.curve.set_values(self.hist)
                QApplication.processEvents()
        try:
            self.W, _ = nets.train(self.model, self.W, self.xs, self.ys, steps=self.steps.value(),
                                   lr=self.lr.value(), callback=cb)
        finally:
            QApplication.restoreOverrideCursor()
        self.curve.set_values(self.hist)


class WeightsDialog(QDialog):
    """Every weight matrix of the current model as a heat map; edits apply live."""

    edited = Signal(object)

    def __init__(self, model: str, W: dict, lang: str, pal: Palette, parent=None) -> None:
        super().__init__(parent)
        self.W = {k: np.array(v, dtype=float) for k, v in W.items()}
        self.orig = {k: v.copy() for k, v in self.W.items()}
        self.setWindowTitle(f"{ui(lang, 'weights_title')} · {model.upper()}")
        self.resize(760, 640)
        lay = QVBoxLayout(self)
        hint = QLabel(ui(lang, "weights_hint"))
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        lay.addWidget(hint)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        grid = QVBoxLayout(inner)
        self.grids = []
        for name, a in self.W.items():
            lab = QLabel(f"{name}   {' × '.join(str(n) for n in a.shape)}")
            lab.setObjectName("counter")
            grid.addWidget(lab)
            g = MatrixGrid(name, self.W)
            g.pal = pal
            g.edited.connect(lambda _n: self.edited.emit({k: v.copy() for k, v in self.W.items()}))
            grid.addWidget(g)
            self.grids.append(g)
        grid.addStretch(1)
        area.setWidget(inner)
        lay.addWidget(area, 1)
        row = QHBoxLayout()
        reset = QPushButton(ui(lang, "reset"))
        reset.clicked.connect(self._reset)
        close = QPushButton(ui(lang, "close"))
        close.clicked.connect(self.accept)
        row.addWidget(reset)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def _reset(self) -> None:
        for k in self.W:
            self.W[k][...] = self.orig[k]
        for g in self.grids:
            g.update()
        self.edited.emit({k: v.copy() for k, v in self.W.items()})
