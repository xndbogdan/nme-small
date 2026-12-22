"""The two 7B figures: plotted values, their sources and the committed manifest."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_figures as mf  # noqa: E402

MANIFEST = json.loads((ROOT / "figures" / "manifest.json").read_text())


def test_fig5_matches_sections_12_13_and_16():
    data = mf.mechanism_data()
    assert {k: v["all"] for k, v in data["without_source"].items()} == {
        "Frozen model": [21, 72], "Routed LoRA": [39, 72], "KV cartridges": [61, 72]}
    assert {k: v["all"] for k, v in data["with_source"].items()} == {
        "Frozen model": [63, 72], "Routed LoRA": [59, 72], "KV cartridges, ungated": [51, 72],
        "KV cartridges, gated (2 seeds)": [42, 48]}
    assert data["without_source"]["KV cartridges"] == {"A": [25, 36], "B": [36, 36], "all": [61, 72]}
    assert MANIFEST["mechanisms_7b"] == data


def test_fig6_matches_sections_21_and_22():
    data = mf.composition_data()
    got = {(a["order"], a["build"]): (a["whole_documents"], a["compacted_seed0"], a["compacted_seed1"])
           for a in data["arms"]}
    assert got == {
        ("log, store", "Each built on its own"): (28, 40, 24),
        ("log, store", "Store built behind the log"): (62, 60, None),
        ("log, store", "Only the store built behind prose"): (64, 56, None),
        ("log, store", "Both built behind prose"): (44, 36, 40),
        ("store, log", "Each built on its own"): (None, 56, None),
        ("store, log", "Both built behind prose"): (64, 56, 64),
    }
    assert (data["total_checks"], data["works_bar"], data["both_documents_in_prompt"]) == (80, 54, 66)
    assert MANIFEST["composition_7b"] == data


def test_every_listed_figure_and_source_exists():
    paths = [p for group in MANIFEST["figures"].values() for p in group]
    paths += MANIFEST["mechanisms_7b"]["sources"] + MANIFEST["composition_7b"]["sources"]
    assert len(MANIFEST["figures"]) == 6
    assert all((ROOT / p).is_file() for p in paths)
