"""Command line: ``neurz`` / ``nz``.

No arguments opens the window. Subcommands work in a terminal:

    nz models                         list the models
    nz run lstm [--random --seed 3]   print every step of a run with its numbers
    nz run cnn --sample vertical
    nz concepts                       list every concept key
    nz explain forget_gate --level math
    nz update                         upgrade neurz with this Python's pip
    nz -v | -V | --version
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

from . import __version__

VERSION_FLAGS = {"-v", "-V", "--version", "--Version", "-version", "--v", "--V"}


def _plain(s: str) -> str:
    s = s.replace("<br>", "\n").replace("<sub>", "").replace("</sub>", "").replace("<sup>", "^").replace("</sup>", "")
    return re.sub(r"<[^>]+>", "", s)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in VERSION_FLAGS for a in argv):
        print(f"neurz {__version__}")
        return 0
    if not argv or argv[0] == "gui":
        from .gui.app import run
        return run()

    from .core import data, glossary, models
    from .core.i18n import LANGS, phase
    from .settings import system_lang

    ap = argparse.ArgumentParser(prog="neurz", description="Educational RNN / LSTM / GRU / CNN visualiser")
    ap.add_argument("--lang", choices=list(LANGS), default=None)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("models")
    r = sub.add_parser("run")
    r.add_argument("model", choices=models.MODELS)
    r.add_argument("--random", action="store_true", help="untrained random weights")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--sample", choices=data.CNN_CLASSES, default="plus")
    r.add_argument("--word", default=data.WORD, help="word for RNN / LSTM / GRU / attention (trained in place)")
    r.add_argument("--no-bptt", action="store_true", help="leave out the backpropagation steps")
    sub.add_parser("concepts")
    e = sub.add_parser("explain")
    e.add_argument("concept")
    e.add_argument("--level", choices=glossary.LEVELS, default="detail")
    sub.add_parser("update")
    args = ap.parse_args(argv)
    lang = args.lang or system_lang()

    if args.cmd == "models":
        for m in models.MODELS:
            print(f"{m:5s} {_plain(glossary.get(m, lang)['title'])}")
        return 0
    if args.cmd == "run":
        tr = models.build(args.model, trained=not args.random, seed=args.seed, sample=args.sample, word=args.word,
                          bptt=not args.no_bptt)
        word = tr.meta.get("word")
        for k, fr in enumerate(tr.frames, 1):
            ok = bool(word) and 0 <= fr.t < len(word) - 1
            kw = {"t": max(0, fr.t), "r": fr.extra.get("r", 0), "c": fr.extra.get("c", 0),
                  "ch": word[fr.t] if ok else "", "nx": word[fr.t + 1] if ok else ""}
            title = phase(lang, fr.phase, **kw)[0]
            print(f"{k:3d}  {_plain(title):32s} {fr.formula}")
        return 0
    if args.cmd == "concepts":
        for k in glossary.keys():
            print(f"{k:20s} {_plain(glossary.get(k, lang)['title'])}")
        return 0
    if args.cmd == "explain":
        try:
            g = glossary.get(args.concept, lang)
        except KeyError:
            print(f"unknown concept: {args.concept}  (see: neurz concepts)", file=sys.stderr)
            return 2
        print(_plain(g["title"]))
        print()
        print(_plain(g[args.level]))
        return 0
    if args.cmd == "update":
        return subprocess.call([sys.executable, "-m", "pip", "install", "-U", "neurz"])
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
