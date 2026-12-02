"""The npm (js/) and crates.io (rust/) packages carry their own copy of the trained
weights and their own version; both must stay identical to the Python package."""
import json
import pathlib
import re

from neurz import __version__

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_weight_copies_identical():
    core = (ROOT / "src" / "neurz" / "core" / "weights.json").read_bytes()
    assert (ROOT / "js" / "weights.json").read_bytes() == core
    assert (ROOT / "rust" / "weights.json").read_bytes() == core


def test_versions_match_everywhere():
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    cargo = re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1)
    npm = json.loads((ROOT / "package.json").read_text())["version"]
    lock = re.search(r'name = "neurz"\nversion = "([^"]+)"', (ROOT / "Cargo.lock").read_text()).group(1)
    assert __version__ == pyproject == cargo == npm == lock


def test_package_names_are_neurz():
    assert json.loads((ROOT / "package.json").read_text())["name"] == "neurz"
    assert re.search(r'^name = "neurz"', (ROOT / "Cargo.toml").read_text(), re.M)
    assert re.search(r'^name = "neurz"', (ROOT / "pyproject.toml").read_text(), re.M)
