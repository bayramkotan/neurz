"""Start the desktop window."""
from __future__ import annotations

import sys


def run(argv: list[str] | None = None) -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import UI_FONT, font, load_fonts

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("neurz")
    app.setOrganizationName("bayramkotan")
    app.setStyle("Fusion")
    load_fonts()
    app.setFont(font(10, family=UI_FONT))
    win = MainWindow()
    win.show()
    return app.exec()
