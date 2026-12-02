"""Build the portable desktop app for the current platform (no installer).

    python packaging/build.py            # version read from src/neurz/__init__.py

Output in dist/:
    Windows  neurz-<V>-windows-x64.exe       one self-contained exe
    Linux    neurz-<V>-linux-x86_64.AppImage  one self-contained AppImage
    macOS    neurz-<V>-macos-arm64.zip        neurz.app zipped (unsigned)
"""
from __future__ import annotations

import os
import pathlib
import platform
import re
import shutil
import stat
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
WORK = ROOT / "build" / "pyinstaller"
ICON = ROOT / "src" / "neurz" / "assets" / "icon.png"
ENTRY = ROOT / "packaging" / "neurz_app.py"
APPIMAGETOOL = "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"

# Qt parts neurz never imports; leaving them out keeps the builds small
EXCLUDES = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtQml",
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtSql", "PySide6.QtTest",
    "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtOpenGL", "PySide6.QtSvg", "PySide6.QtNetwork",
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest",
]


def version() -> str:
    text = (ROOT / "src" / "neurz" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def pyinstaller(name: str, onefile: bool) -> None:
    args = [
        sys.executable, "-m", "PyInstaller", str(ENTRY), "--noconfirm", "--clean", "--windowed",
        "--name", name, "--distpath", str(DIST), "--workpath", str(WORK), "--specpath", str(WORK),
        "--collect-data", "neurz", "--icon", str(ICON),
        "--onefile" if onefile else "--onedir",
    ]
    for mod in EXCLUDES:
        args += ["--exclude-module", mod]
    subprocess.check_call(args, cwd=ROOT)


def build_windows(v: str) -> pathlib.Path:
    name = f"neurz-{v}-windows-x64"
    pyinstaller(name, onefile=True)
    return DIST / f"{name}.exe"


def build_macos(v: str) -> pathlib.Path:
    pyinstaller("neurz", onefile=False)
    arch = "arm64" if platform.machine() == "arm64" else "x86_64"
    out = DIST / f"neurz-{v}-macos-{arch}.zip"
    subprocess.check_call(["ditto", "-c", "-k", "--keepParent", str(DIST / "neurz.app"), str(out)])
    return out


def build_linux(v: str) -> pathlib.Path:
    pyinstaller("neurz", onefile=False)
    appdir = WORK / "neurz.AppDir"
    shutil.rmtree(appdir, ignore_errors=True)
    (appdir / "usr" / "bin").mkdir(parents=True)
    shutil.copytree(DIST / "neurz", appdir / "usr" / "bin" / "neurz")
    shutil.copy(ICON, appdir / "neurz.png")
    (appdir / "neurz.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=neurz\nComment=RNN, LSTM, GRU and CNN step by step\n"
        "Exec=neurz\nIcon=neurz\nCategories=Education;Science;\nTerminal=false\n", encoding="utf-8")
    run = appdir / "AppRun"
    run.write_text('#!/bin/sh\nHERE="$(dirname "$(readlink -f "$0")")"\nexec "$HERE/usr/bin/neurz/neurz" "$@"\n',
                   encoding="utf-8")
    run.chmod(run.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    tool = WORK / "appimagetool"
    if not tool.exists():
        urllib.request.urlretrieve(APPIMAGETOOL, tool)
        tool.chmod(0o755)
    out = DIST / f"neurz-{v}-linux-x86_64.AppImage"
    env = dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1")
    subprocess.check_call([str(tool), "--no-appstream", str(appdir), str(out)], env=env)
    return out


def main() -> None:
    v = version()
    DIST.mkdir(exist_ok=True)
    if sys.platform.startswith("win"):
        out = build_windows(v)
    elif sys.platform == "darwin":
        out = build_macos(v)
    else:
        out = build_linux(v)
    print(f"built {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
