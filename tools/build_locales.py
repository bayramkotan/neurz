"""Build src/neurz/core/locales/<lang>.json from the compact sources in tools/locales_src/.

Source format, one entry per line:
    [ui]        key|text
    [phases]    key|title|narration      (bwd_start / bwd / bwd_done expand to rnn_, lstm_, gru_)
    [concepts]  key|title
Turkish and English live in src/neurz/core/i18n.py and glossary.py; every other
language falls back to English for anything it does not list.

    python tools/build_locales.py            # all languages
    python tools/build_locales.py de.txt     # one language
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DST = HERE.parent / "src" / "neurz" / "core" / "locales"


def build(src: pathlib.Path) -> None:
    out = {"ui": {}, "phases": {}, "concepts": {}}
    sec = None
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.rstrip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1]
            continue
        parts = line.split("|")
        key = parts[0].strip()
        if sec == "ui":
            out["ui"][key] = "|".join(parts[1:]).strip()
        elif sec == "phases":
            title, body = parts[1].strip(), "|".join(parts[2:]).strip()
            keys = [f"{m}_{key}" for m in ("rnn", "lstm", "gru")] if key.startswith("bwd") else [key]
            for k in keys:
                out["phases"][k] = [title, body]
        elif sec == "concepts":
            out["concepts"][key] = {"title": parts[1].strip()}
    DST.mkdir(parents=True, exist_ok=True)
    (DST / f"{src.stem}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(src.stem, len(out["ui"]), len(out["phases"]), len(out["concepts"]))


def main() -> None:
    files = [HERE / "locales_src" / a for a in sys.argv[1:]] or sorted((HERE / "locales_src").glob("*.txt"))
    for f in files:
        build(f)


if __name__ == "__main__":
    main()
