"""User settings in a small JSON file (read once at start, written on change)."""
from __future__ import annotations

import json
import locale
import os
import sys
from pathlib import Path

DEFAULTS = {
    "lang": None,          # None → system language on first start
    "theme": "night",
    "level": "simple",
    "speed_i": 3,
    "loop": False,
    "model": "lstm",
    "trained": True,
    "seed": 7,
    "sample": "plus",
    "show_left": True,
    "show_right": True,
    "geometry": None,
}


def config_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "neurz"


def system_lang() -> str:
    try:
        loc = (locale.getlocale()[0] or os.environ.get("LANG", "")).lower()
    except ValueError:
        loc = os.environ.get("LANG", "").lower()
    return "tr" if loc.startswith("tr") or "turkish" in loc else "en"


class Settings(dict):
    def __init__(self, path: Path | None = None) -> None:
        super().__init__(DEFAULTS)
        self.path = path or (config_dir() / "settings.json")
        try:
            self.update(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        if not self.get("lang"):
            self["lang"] = system_lang()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
