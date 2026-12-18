"""Repo-derived multi-function repair benchmark with real pytest verifiers.

This module replaces the toy synthetic function families with **real code
slices extracted from this repository** (non-frozen modules only).  Each stage
is a self-contained slice of 2-3 cooperating functions/classes taken verbatim
from the repo source at the pinned snapshot (``source_sha256`` records the real
file).  Realistic single- and multi-site faults are injected into the extracted
code, and every candidate solution is graded by a real ``pytest`` subprocess
against tests adapted from the repository's own test suite.

Differences from the synthetic v2 suite that make it a better proxy for daily
driver use:

* **Multi-function, real code** (up to ~110 lines per task) with shared state
  and non-trivial numpy/parser logic instead of tiny single-function toys.
* **No gold reference in retrieval memory.**  The real-world driver seeds
  episodic memory only from *previously verified repairs of earlier stages*
  (different modules), so the model cannot copy a renamed gold answer and must
  actually repair the visible-test failure; visible pytest feedback drives
  multi-attempt retries.
* **Provenance is checked**: reference code is extracted from the repo file at
  runtime, and unit tests assert the real module itself still contains the
  function source.  The real suite is still verified with real pytest.

Stages (4 stages, one real slice family each):
  0. ``retention_probe``    - ``nme/hybrid_retention.py`` (format_mc_prompt,
     select_mc_choice, retention_fingerprint).
  1. ``feature_modes``      - ``nme/task_features.py`` (_square_wave,
     _grid_score, parse_feature_modes).
  2. ``repair_verifier``    - ``nme/code_repair.py`` (_sigmoid, _bce,
     eval_expression, verify_patch, RepairInstance).
  3. ``two_body_physics``   - ``nme/physics.py`` (ballistic_two_body_step,
     estimate_two_body_radius, two_body_pair_features).

Splits use disjoint 5-bit fault masks per family:
train ``(1, 2)``, dev ``(4)``, probation ``(3)``, and locked ``(20, 10)``.
Counts per stage: 2 train / 1 dev / 1 probation / 2 locked; total 24 tasks
(8 stream, 4 dev, 4 probation, 8 locked).  Every fault site (0..4) is
exercised by at least one split, and locked tasks are unseen two-fault
combinations (sites 2+4 and 1+3) that never appear in the stream or gates.
"""

from __future__ import annotations

import ast
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from nme.hybrid_bugfix import PytestResult, RealPytestVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]
# Short hash from the pre-publication history (not in this repo's git log).
# Kept verbatim because it is part of the task prompts/fingerprints behind
# the committed results.
SOURCE_COMMIT = "60b6d8b"

STAGE_NAMES: tuple[str, ...] = (
    "stage_a_retention_probe",
    "stage_b_feature_modes",
    "stage_c_repair_verifier",
    "stage_d_two_body_physics",
)
REALWORLD_FAMILIES: tuple[str, ...] = (
    "retention_probe",
    "feature_modes",
    "repair_verifier",
    "two_body_physics",
)
STAGE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (name, (family,)) for name, family in zip(STAGE_NAMES, REALWORLD_FAMILIES)
)
STAGE_OF_FAMILY = {family: i for i, family in enumerate(REALWORLD_FAMILIES)}
SPLIT_MASKS: dict[str, tuple[int, ...]] = {
    "train": (0b00001, 0b00010),
    "dev": (0b00100,),
    "probation": (0b00011,),
    "locked": (0b10100, 0b01010),
}


# ---------------------------------------------------------------------------
# Real source extraction
# ---------------------------------------------------------------------------
def _file_sha256(rel_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def _extract_real_defs(rel_path: str, names: tuple[str, ...]) -> str:
    """Extract top-level defs/classes verbatim from a real repo file."""
    source = (REPO_ROOT / rel_path).read_text()
    tree = ast.parse(source)
    nodes = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    lines = source.splitlines()
    parts: list[str] = []
    for name in names:
        node = nodes.get(name)
        if node is None:
            raise KeyError(f"{name!r} not found in {rel_path}")
        start = node.lineno - 1
        # ast node line numbers start at the `def`/`class` line; include
        # decorators (e.g. @dataclass) that immediately precede it.
        if getattr(node, "decorator_list", None):
            deco_start = min(d.lineno for d in node.decorator_list) - 1
            start = min(start, deco_start)
        parts.append("\n".join(lines[start:node.end_lineno]).rstrip())
    return "\n\n\n".join(parts)


def _real_header(rel_path: str, extra: str = "") -> str:
    base = "from __future__ import annotations\n\n"
    if rel_path == "nme/hybrid_retention.py":
        base += "from typing import Any, Iterable\n\nimport numpy as np\n\n"
        base += (
            'MC_SYSTEM_PROMPT = (\n'
            '    "You are a careful Python and software engineering expert. "\n'
            '    "Choose the single best answer."\n'
            ')\n'
            'LETTERS = ("A", "B", "C", "D")\n'
        )
    elif rel_path == "nme/task_features.py":
        base += (
            "import numpy as np\n\n"
            'FEATURE_MODES = ("identity", "radial_poly", "radial_center", '
            '"fourier", "grid")\n'
        )
    elif rel_path == "nme/code_repair.py":
        base += (
            "from dataclasses import dataclass, field\n\n"
            "import numpy as np\n"
        )
    elif rel_path == "nme/physics.py":
        base += "import numpy as np\n\nDT = 0.1\n"
    else:
        raise ValueError(rel_path)
    if extra:
        base += "\n" + extra
    return base


def _slice(rel_path: str, names: tuple[str, ...]) -> str:
    header = _real_header(rel_path)
    body = _extract_real_defs(rel_path, names)
    return header + "\n\n" + body + "\n"


def _apply_mutations(reference: str, active_sites: list[int], mutations: dict[int, tuple[str, str]]) -> str:
    """Apply selected fault-site replacements to the real reference slice."""
    code = reference
    for site in active_sites:
        old, new = mutations[site]
        if old not in code:
            raise ValueError(f"fault site {site} target not found in reference slice")
        code = code.replace(old, new, 1)
    return code


# ---------------------------------------------------------------------------
# Family definitions: real repo slices + realistic fault sites + real tests
# ---------------------------------------------------------------------------
_FAMILY_FILES: dict[str, str] = {
    "retention_probe": "nme/hybrid_retention.py",
    "feature_modes": "nme/task_features.py",
    "repair_verifier": "nme/code_repair.py",
    "two_body_physics": "nme/physics.py",
}
_FAMILY_NAMES: dict[str, tuple[str, ...]] = {
    "retention_probe": ("format_mc_prompt", "select_mc_choice", "retention_fingerprint"),
    "feature_modes": ("_square_wave", "_grid_score", "parse_feature_modes"),
    "repair_verifier": (
        "_sigmoid", "_bce", "eval_expression", "verify_patch", "RepairInstance",
    ),
    "two_body_physics": (
        "ballistic_two_body_step", "estimate_two_body_radius", "two_body_pair_features",
    ),
}

# Each family has five independent, realistic fault sites.  A fault site maps
# to one exact text replacement applied to the real reference slice.
_FAMILY_MUTATIONS: dict[str, dict[int, tuple[str, str]]] = {
    "retention_probe": {
        0: (
            "    return int(np.argmin(arr))",
            "    return int(np.argmax(arr))",
        ),
        1: (
            "    if arr.size == 0 or not np.all(np.isfinite(arr)):",
            "    if arr.size == 0 and not np.all(np.isfinite(arr)):",
        ),
        2: (
            '        f"{LETTERS[i]}. {option}" for i, option in enumerate(item.options)',
            '        f"{LETTERS[i]}: {option}" for i, option in enumerate(item.options)',
        ),
        3: (
            "    return backbone.format_prompt(messages, add_generation_prompt=True)",
            "    return backbone.format_prompt(messages, add_generation_prompt=False)",
        ),
        4: (
            '        "trained_on_capability_probe",\n    )',
            '        "trained_on_capability_probe",\n        "mc_records",\n    )',
        ),
    },
    "feature_modes": {
        0: (
            "    return np.where(np.sin(angle) >= 0.0, 1.0, -1.0)",
            "    return np.where(np.sin(angle) > 0.0, 1.0, -1.0)",
        ),
        1: (
            "    u = Z[:, 0] * ct + Z[:, 1] * st",
            "    u = Z[:, 0] * ct - Z[:, 1] * st",
        ),
        2: (
            "    v = -Z[:, 0] * st + Z[:, 1] * ct",
            "    v = Z[:, 0] * st + Z[:, 1] * ct",
        ),
        3: (
            "    pred = _square_wave(np.pi * (u - phase_u) / cell) * _square_wave(\n"
            "        np.pi * (v - phase_v) / cell\n"
            "    )",
            "    pred = _square_wave(np.pi * (u - phase_u) / cell) + _square_wave(\n"
            "        np.pi * (v - phase_v) / cell\n"
            "    )",
        ),
        4: (
            '    if not modes:\n        raise ValueError("curriculum feature mode spec must not be empty")',
            '    if False:\n        raise ValueError("curriculum feature mode spec must not be empty")',
        ),
    },
    "repair_verifier": {
        0: (
            "    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)",
            "    z = np.clip(np.asarray(z, dtype=np.float64), -1.0, 1.0)",
        ),
        1: (
            "    p = np.clip(p, eps, 1.0 - eps)",
            "    p = np.clip(p, 0.0, 1.0)",
        ),
        2: (
            '    expr = f"(x {op1} {c1}) {op2} (y {op3} {c2})"\n    fn = eval(',
            '    expr = f"x {op1} {c1} {op2} y {op3} {c2}"\n    fn = eval(',
        ),
        3: (
            "    ops[instance.marked] = instance.order[int(choice)]",
            "    ops[instance.marked] = instance.order[1 - int(choice)]",
        ),
        4: (
            "            if int(fn(int(x), int(y))) != int(expected):\n"
            "                return False",
            "            if int(fn(int(x), int(y))) != int(expected):\n"
            "                continue",
        ),
    },
    "two_body_physics": {
        0: (
            "    q2 = X[:, 4:6] + X[:, 6:8] * dt\n    return np.concatenate([q1, X[:, 2:4], q2, X[:, 6:8]], axis=1)",
            "    q2 = X[:, 4:6] + X[:, 2:4] * dt\n    return np.concatenate([q1, X[:, 2:4], q2, X[:, 6:8]], axis=1)",
        ),
        1: (
            "    return np.concatenate([q1, X[:, 2:4], q2, X[:, 6:8]], axis=1)",
            "    return np.concatenate([q1, X[:, 6:8], q2, X[:, 2:4]], axis=1)",
        ),
        2: (
            "    estimates = 0.5 * dist[collided] + q2_delta[collided]",
            "    estimates = 0.5 * dist[collided] + 0.5 * q2_delta[collided]",
        ),
        3: (
            "    vn = np.sum(rel_vel * normal, axis=1, keepdims=True)",
            "    vn = np.sum(rel_vel * diff, axis=1, keepdims=True)",
        ),
        4: (
            "    overlap = np.maximum(0.0, 2.0 * float(radius) - dist)",
            "    overlap = np.maximum(0.0, float(radius) - dist)",
        ),
    },
}

_FAMILY_TESTS: dict[str, dict[str, str]] = {
    "retention_probe": {
        "visible": '''import numpy as np
import pytest
from solution import format_mc_prompt, retention_fingerprint, select_mc_choice


class _Item:
    question = "Which option is correct?"
    options = ["alpha", "beta", "gamma", "delta"]


class _DummyBackbone:
    def __init__(self):
        self.messages = None
        self.add_generation_prompt = None

    def format_prompt(self, messages, add_generation_prompt=True):
        self.messages = messages
        self.add_generation_prompt = add_generation_prompt
        return "\\n".join(m["content"] for m in messages)


def test_format_mc_prompt_contains_options_and_generation_prompt():
    backbone = _DummyBackbone()
    prompt = format_mc_prompt(backbone, _Item())
    assert "A. alpha" in prompt and "B. beta" in prompt
    assert "C. gamma" in prompt and "D. delta" in prompt
    assert "Answer with only one letter: A, B, C, or D." in prompt
    assert backbone.add_generation_prompt is True


def test_select_mc_choice_basic():
    assert select_mc_choice([1.2, 0.3, 0.9, 2.0]) == 1
    assert select_mc_choice([0.5, 0.5]) == 0


def test_select_mc_choice_invalid_inputs():
    assert select_mc_choice([]) == -1
    assert select_mc_choice([0.1, float("nan")]) == -1
    assert select_mc_choice([float("inf"), 0.1]) == -1


def test_retention_fingerprint_drops_per_item_records():
    metrics = {
        "capability_accuracy": 0.9,
        "capability_error": 0.1,
        "capability_correct": 43,
        "capability_total": 48,
        "capability_correct_nll": 0.4,
        "capability_margin": 1.0,
        "capability_by_domain": {"math": {"accuracy": 1.0}},
        "replay_qa_loss": 1.0,
        "legacy_retention_loss": 1.0,
        "heldout_qa_loss": 2.0,
        "trained_on_capability_probe": False,
        "mc_records": [{"item_id": "x"}],
    }
    fp = retention_fingerprint(metrics)
    assert "mc_records" not in fp
    assert fp["capability_error"] == 0.1
    assert fp["trained_on_capability_probe"] is False
''',
        "hidden": '''import numpy as np
import pytest
from solution import format_mc_prompt, retention_fingerprint, select_mc_choice


class _Item:
    question = "Pick one."
    options = ["one", "two", "three", "four"]


class _DummyBackbone:
    def __init__(self):
        self.messages = None
        self.flag = None

    def format_prompt(self, messages, add_generation_prompt=True):
        self.messages = messages
        self.flag = add_generation_prompt
        return "ok"


def test_hidden_prompt_exact_format():
    b = _DummyBackbone()
    out = format_mc_prompt(b, _Item())
    assert out == "ok"
    assert b.flag is True
    assert b.messages[0]["role"] == "system"
    assert b.messages[1]["role"] == "user"
    content = b.messages[1]["content"]
    assert "A. one\\nB. two\\nC. three\\nD. four" in content
    assert content.endswith("Answer with only one letter: A, B, C, or D.")


def test_hidden_select_ties_and_iterables():
    assert select_mc_choice([0.4, 0.4, 0.5]) == 0
    assert select_mc_choice([2.0, 0.1, 0.1]) == 1
    assert select_mc_choice(x for x in [1.0, 0.0]) == 1


def test_hidden_select_rejects_empty_and_nonfinite():
    assert select_mc_choice([]) == -1
    assert select_mc_choice([0.2, float("nan")]) == -1
    assert select_mc_choice([float("inf"), 0.2]) == -1
    assert select_mc_choice([0.2, float("-inf")]) == -1


def test_hidden_fingerprint_exact_subset_and_missing_keys():
    metrics = {
        "capability_accuracy": 0.5,
        "capability_error": 0.5,
        "capability_correct": 24,
        "capability_total": 48,
        "capability_correct_nll": 0.7,
        "capability_margin": 0.1,
        "capability_by_domain": {},
        "replay_qa_loss": 1.1,
        "legacy_retention_loss": 1.1,
        "heldout_qa_loss": 1.2,
        "trained_on_capability_probe": False,
        "mc_records": [{"secret": 1}],
    }
    fp = retention_fingerprint(metrics)
    assert "mc_records" not in fp
    assert set(fp) == {
        "capability_accuracy", "capability_error", "capability_correct",
        "capability_total", "capability_correct_nll", "capability_margin",
        "capability_by_domain", "replay_qa_loss", "legacy_retention_loss",
        "heldout_qa_loss", "trained_on_capability_probe",
    }
    partial = retention_fingerprint({"capability_error": 0.2, "mc_records": []})
    assert partial == {"capability_error": 0.2}


def test_hidden_fingerprint_preserves_nested_by_domain_and_ignores_extras():
    metrics = {
        "capability_by_domain": {"math": {"accuracy": 0.75, "total": 12}},
        "capability_correct": 36,
        "heldout_qa_loss": 1.25,
        "extra_debug_field": {"should": "drop"},
    }
    fp = retention_fingerprint(metrics)
    assert fp["capability_by_domain"] == {"math": {"accuracy": 0.75, "total": 12}}
    assert fp["capability_correct"] == 36
    assert fp["heldout_qa_loss"] == 1.25
    assert "extra_debug_field" not in fp


def test_hidden_select_negative_losses_and_generator_order():
    assert select_mc_choice([-0.5, -1.5, -0.2]) == 1
    assert select_mc_choice(x for x in [-2.0, -2.0, -1.0]) == 0
''',
    },
    "feature_modes": {
        "visible": '''import numpy as np
import pytest
from solution import _grid_score, _square_wave, parse_feature_modes


def test_parse_feature_modes_basic():
    assert parse_feature_modes("identity, radial_poly") == ("identity", "radial_poly")
    assert parse_feature_modes(["fourier", "grid"]) == ("fourier", "grid")


def test_parse_feature_modes_rejects_empty_and_unknown():
    with pytest.raises(ValueError):
        parse_feature_modes(" , ")
    with pytest.raises(ValueError):
        parse_feature_modes("radial_poly,bogus")


def test_square_wave_zero_crossing_is_positive():
    angle = np.array([0.0, np.pi / 2.0, -np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0])
    np.testing.assert_allclose(_square_wave(angle), [1.0, 1.0, -1.0, 1.0, -1.0])


def test_grid_score_axis_aligned_checker():
    params = np.array([0.0, 2.0, 0.0, 0.0])
    Z = np.array([[0.5, 0.5], [0.5, 2.5], [2.5, 0.5], [2.5, 2.5], [-0.5, 1.5]])
    Y = np.array([1.0, -1.0, -1.0, 1.0, -1.0])
    assert _grid_score(Z, Y, params) == pytest.approx(1.0)


def test_grid_score_rotated_and_shifted_checker():
    theta, cell, pu, pv = 0.6, 1.4, 0.2, -0.3
    params = np.array([theta, cell, pu, pv])
    rng = np.random.default_rng(7)
    Z = rng.uniform(-2.0, 2.0, size=(40, 2))
    ct, st = np.cos(theta), np.sin(theta)
    u = Z[:, 0] * ct + Z[:, 1] * st
    v = -Z[:, 0] * st + Z[:, 1] * ct
    su = np.where(np.sin(np.pi * (u - pu) / cell) >= 0.0, 1.0, -1.0)
    sv = np.where(np.sin(np.pi * (v - pv) / cell) >= 0.0, 1.0, -1.0)
    assert _grid_score(Z, su * sv, params) == pytest.approx(1.0)
''',
        "hidden": '''import numpy as np
import pytest
from solution import _grid_score, _square_wave, parse_feature_modes


def test_hidden_parse_modes_strips_and_validates():
    assert parse_feature_modes(" radial_center , fourier ") == ("radial_center", "fourier")
    assert parse_feature_modes(("identity", " ", "grid")) == ("identity", "grid")
    with pytest.raises(ValueError):
        parse_feature_modes("")
    with pytest.raises(ValueError):
        parse_feature_modes("radial_poly,unknown")


def test_hidden_square_wave_values_and_boundaries():
    angle = np.array([0.0, np.pi / 2.0, -np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0, -np.pi / 4.0])
    expected = np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
    np.testing.assert_allclose(_square_wave(angle), expected)


def test_hidden_grid_score_recovers_known_checker():
    for theta, cell, pu, pv in [
        (0.0, 2.0, 0.0, 0.0),
        (0.6, 1.4, 0.2, -0.3),
        (-0.35, 1.1, 0.4, 0.15),
    ]:
        params = np.array([theta, cell, pu, pv])
        rng = np.random.default_rng(11)
        Z = rng.uniform(-2.5, 2.5, size=(60, 2))
        ct, st = np.cos(theta), np.sin(theta)
        u = Z[:, 0] * ct + Z[:, 1] * st
        v = -Z[:, 0] * st + Z[:, 1] * ct
        su = np.where(np.sin(np.pi * (u - pu) / cell) >= 0.0, 1.0, -1.0)
        sv = np.where(np.sin(np.pi * (v - pv) / cell) >= 0.0, 1.0, -1.0)
        score = _grid_score(Z, su * sv, params)
        assert isinstance(score, float)
        assert score == pytest.approx(1.0)


def test_hidden_grid_score_partial_fraction():
    params = np.array([0.0, 2.0, 0.0, 0.0])
    Z = np.array([[0.5, 0.5], [0.5, 2.5], [2.5, 0.5], [2.5, 2.5]])
    Y = np.array([1.0, -1.0, -1.0, 1.0])
    Y_wrong = Y.copy()
    Y_wrong[0] = -1.0
    Y_wrong[1] = 1.0
    assert _grid_score(Z, Y_wrong, params) == pytest.approx(0.5)


def test_hidden_grid_score_mismatched_orientation_and_cell():
    theta, cell, pu, pv = 0.6, 1.4, 0.2, -0.3
    rng = np.random.default_rng(23)
    Z = rng.uniform(-2.0, 2.0, size=(50, 2))
    ct, st = np.cos(theta), np.sin(theta)
    u = Z[:, 0] * ct + Z[:, 1] * st
    v = -Z[:, 0] * st + Z[:, 1] * ct
    su = np.where(np.sin(np.pi * (u - pu) / cell) >= 0.0, 1.0, -1.0)
    sv = np.where(np.sin(np.pi * (v - pv) / cell) >= 0.0, 1.0, -1.0)
    Y = su * sv
    assert _grid_score(Z, Y, np.array([theta, cell, pu, pv])) == pytest.approx(1.0)
    assert _grid_score(Z, Y, np.array([theta + 0.8, cell, pu, pv])) < 1.0
    assert _grid_score(Z, Y, np.array([theta, cell * 1.7, pu, pv])) < 1.0
''',
    },
    "repair_verifier": {
        "visible": '''import numpy as np
import pytest
from solution import RepairInstance, _bce, _sigmoid, eval_expression, verify_patch


def test_sigmoid_values_and_stability():
    z = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    out = _sigmoid(z)
    assert np.all(np.isfinite(out))
    assert out[2] == pytest.approx(0.5)
    assert out[1] == pytest.approx(1.0 / (1.0 + np.exp(5.0)))
    assert out[3] == pytest.approx(1.0 / (1.0 + np.exp(-5.0)))


def test_bce_bounds_and_extreme_logits():
    assert _bce(np.array([30.0]), np.array([1.0])) < 1e-6
    assert np.isfinite(_bce(np.array([50.0]), np.array([0.0])))
    assert np.isfinite(_bce(np.array([-50.0]), np.array([1.0])))
    assert _bce(np.array([0.0]), np.array([1.0])) == pytest.approx(np.log(2.0))


def test_eval_expression_respects_grouping():
    assert eval_expression(("*", "-", "+"), (3, 7), 2, 5) == (2 * 3) - (5 + 7)
    assert eval_expression(("+", "*", "-"), (4, 2), 1, 3) == (1 + 4) * (3 - 2)


def test_verify_patch_accepts_correct_and_rejects_wrong():
    inst = RepairInstance(
        features=np.zeros(1), label=1.0, marked=1,
        buggy_ops=("*", "+", "+"), consts=(3, 7), order=("-", "+"),
        hidden_tests=[(2, 5, -6), (0, 1, -8), (-1, 2, -12)],
    )
    assert verify_patch(inst, 0) is True
    assert verify_patch(inst, 1) is False
''',
        "hidden": '''import numpy as np
import pytest
from solution import RepairInstance, _bce, _sigmoid, eval_expression, verify_patch


def test_hidden_sigmoid_symmetry_and_extremes():
    z = np.array([-800.0, -3.0, 0.0, 3.0, 800.0])
    out = _sigmoid(z)
    assert np.all(np.isfinite(out))
    assert out[1] + out[3] == pytest.approx(1.0)
    assert out[3] == pytest.approx(1.0 / (1.0 + np.exp(-3.0)))
    assert out[0] == pytest.approx(0.0, abs=1e-12)
    assert out[4] == pytest.approx(1.0, abs=1e-12)


def test_hidden_bce_finite_for_saturated_wrong_predictions():
    for logit, target in [(80.0, 0.0), (-80.0, 1.0), (80.0, 1.0), (-80.0, 0.0)]:
        loss = _bce(np.array([logit]), np.array([target]))
        assert np.isfinite(loss)
        assert loss >= 0.0
    assert _bce(np.array([2.0, -2.0]), np.array([1.0, 0.0])) < _bce(
        np.array([-2.0, 2.0]), np.array([1.0, 0.0])
    )


def test_hidden_eval_expression_multiple_operator_triples():
    cases = [
        (("*", "-", "+"), (3, 7), 2, 5, -6),
        (("+", "*", "-"), (4, 2), -1, 3, 3),
        (("-", "-", "-"), (5, 2), 10, 1, 6),
    ]
    for ops, consts, x, y, expected in cases:
        assert eval_expression(ops, consts, x, y) == expected


def test_hidden_verify_patch_rejects_any_wrong_candidate():
    inst = RepairInstance(
        features=np.zeros(2), label=1.0, marked=2,
        buggy_ops=("*", "-", "-"), consts=(3, 7), order=("+", "-"),
        hidden_tests=[(2, 5, 6 - 12), (1, 1, 3 - 8), (0, 0, -7)],
    )
    assert verify_patch(inst, 0) is True
    assert verify_patch(inst, 1) is False


def test_hidden_verify_patch_exception_returns_false():
    inst = RepairInstance(
        features=np.zeros(1), label=0.0, marked=1, buggy_ops=("**", "/", "+"),
        consts=(2, 1), order=("/", "+"), hidden_tests=[(1, -1, 0)],
    )
    assert verify_patch(inst, 0) is False


def test_hidden_sigmoid_shape_and_bce_known_values():
    out = _sigmoid(np.array([0.0, 1.0]))
    assert isinstance(out, np.ndarray) and out.shape == (2,)
    assert out[0] == pytest.approx(0.5)
    assert _bce(np.array([1.0]), np.array([1.0])) == pytest.approx(np.log(1.0 + np.exp(-1.0)))
    assert _bce(np.array([0.0]), np.array([0.0])) == pytest.approx(np.log(2.0))
    assert _bce(np.array([-100.0, 100.0]), np.array([0.0, 1.0])) == pytest.approx(0.0, abs=1e-9)
''',
    },
    "two_body_physics": {
        "visible": '''import numpy as np
import pytest
from solution import (
    ballistic_two_body_step,
    estimate_two_body_radius,
    two_body_pair_features,
)


def test_ballistic_two_body_step_positions_and_velocities():
    X = np.array([
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, -1.0],
    ])
    Y = ballistic_two_body_step(X)
    expected = np.array([
        [0.1, 0.0, 1.0, 0.0, 0.9, 0.0, -1.0, 0.0],
        [0.0, 0.2, 0.0, 2.0, 0.0, 0.9, 0.0, -1.0],
    ])
    np.testing.assert_allclose(Y, expected, atol=1e-12)


def _collision_pair(radius, free_dist):
    x = np.array([[0.0, 0.0, 1.0, 0.0, free_dist + 0.2, 0.0, -1.0, 0.0]])
    free = ballistic_two_body_step(x)
    q1 = free[:, 0:2].copy()
    q2 = free[:, 4:6].copy()
    diff = q2 - q1
    dist = float(np.linalg.norm(diff, axis=1, keepdims=True)[0, 0])
    normal = diff / dist
    overlap = max(0.0, 2.0 * radius - dist)
    q1 = q1 - 0.5 * overlap * normal
    q2 = q2 + 0.5 * overlap * normal
    y = np.concatenate([q1, x[:, 2:4], q2, x[:, 6:8]], axis=1)
    return x, y


def test_estimate_two_body_radius_recovers_exact_radius():
    for radius in (0.18, 0.21, 0.24):
        xs, ys = [], []
        for free_dist in (0.10, 0.20):
            x, y = _collision_pair(radius, free_dist)
            xs.append(x)
            ys.append(y)
        # Plus a non-colliding row that must be ignored.
        xs.append(np.array([[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0]]))
        ys.append(ballistic_two_body_step(xs[-1]))
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        est = estimate_two_body_radius(X, Y)
        assert est == pytest.approx(radius, abs=1e-9)


def test_two_body_pair_features_shapes_and_derived_columns():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1.0, 1.0, size=(12, 8))
    radius = 0.2
    F = two_body_pair_features(X, radius)
    assert F.shape == (12, 22)
    assert np.all(np.isfinite(F))
    np.testing.assert_allclose(np.linalg.norm(F[:, 15:17], axis=1), 1.0, atol=1e-6)
    dist = F[:, 14]
    np.testing.assert_allclose(F[:, 20], np.maximum(0.0, 2.0 * radius - dist))
    np.testing.assert_array_equal(F[:, 21], (dist < 2.0 * radius).astype(np.float64))
    vn_expected = np.sum((X[:, 6:8] - X[:, 2:4]) * F[:, 15:17], axis=1)
    np.testing.assert_allclose(F[:, 19], vn_expected, atol=1e-9)
''',
        "hidden": '''import numpy as np
import pytest
from solution import (
    ballistic_two_body_step,
    estimate_two_body_radius,
    two_body_pair_features,
)


def test_hidden_ballistic_uses_correct_slices_and_dt():
    X = np.array([
        [0.3, -0.4, 2.0, -1.0, 0.1, 0.5, -0.5, 3.0],
        [-0.2, 0.6, 0.0, 0.5, 0.4, -0.3, 2.0, 0.0],
    ])
    Y = ballistic_two_body_step(X, dt=0.5)
    q1 = X[:, 0:2] + X[:, 2:4] * 0.5
    q2 = X[:, 4:6] + X[:, 6:8] * 0.5
    expected = np.concatenate([q1, X[:, 2:4], q2, X[:, 6:8]], axis=1)
    np.testing.assert_allclose(Y, expected, atol=1e-12)
    np.testing.assert_allclose(Y[:, 2:4], X[:, 2:4])
    np.testing.assert_allclose(Y[:, 6:8], X[:, 6:8])


def _collision_pair(radius, free_dist, dt=0.1):
    x = np.array([[0.0, 0.0, 1.0, 0.0, free_dist + 0.2, 0.0, -1.0, 0.0]])
    free = ballistic_two_body_step(x, dt=dt)
    q1 = free[:, 0:2].copy()
    q2 = free[:, 4:6].copy()
    diff = q2 - q1
    dist = float(np.linalg.norm(diff, axis=1, keepdims=True)[0, 0])
    normal = diff / dist
    overlap = max(0.0, 2.0 * radius - dist)
    q1 = q1 - 0.5 * overlap * normal
    q2 = q2 + 0.5 * overlap * normal
    y = np.concatenate([q1, x[:, 2:4], q2, x[:, 6:8]], axis=1)
    return x, y


def test_hidden_radius_estimation_multiple_radii_and_no_collision():
    for radius in (0.16, 0.2, 0.25):
        xs, ys = [], []
        for free_dist in (0.12, 0.19, 0.24):
            x, y = _collision_pair(radius, free_dist)
            xs.append(x)
            ys.append(y)
        est = estimate_two_body_radius(
            np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
        )
        assert est == pytest.approx(radius, abs=1e-9)
    X = np.array([[0.0, 0.0, 1.0, 0.0, 2.0, 0.0, -1.0, 0.0]])
    assert estimate_two_body_radius(X, ballistic_two_body_step(X)) == pytest.approx(0.2)


def test_hidden_pair_features_columns_match_raw_state_and_geometry():
    rng = np.random.default_rng(17)
    X = rng.uniform(-1.0, 1.0, size=(20, 8))
    radius = 0.23
    F = two_body_pair_features(X, radius, dt=0.1)
    assert F.shape == (20, 22)
    np.testing.assert_allclose(F[:, :8], X)
    q1 = X[:, 0:2] + X[:, 2:4] * 0.1
    q2 = X[:, 4:6] + X[:, 6:8] * 0.1
    np.testing.assert_allclose(F[:, 8:10], q1)
    np.testing.assert_allclose(F[:, 10:12], q2)
    diff = q2 - q1
    np.testing.assert_allclose(F[:, 12:14], diff)
    dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-9
    np.testing.assert_allclose(F[:, 14:15], dist)
    normal = diff / dist
    np.testing.assert_allclose(F[:, 15:17], normal)
    rel = X[:, 6:8] - X[:, 2:4]
    np.testing.assert_allclose(F[:, 17:19], rel)
    np.testing.assert_allclose(F[:, 19], np.sum(rel * normal, axis=1), atol=1e-9)
    np.testing.assert_allclose(F[:, 20], np.maximum(0.0, 2.0 * radius - dist[:, 0]))
    np.testing.assert_allclose(F[:, 21], (dist[:, 0] < 2.0 * radius).astype(float))


def test_hidden_pair_features_respects_custom_dt():
    rng = np.random.default_rng(29)
    X = rng.uniform(-1.0, 1.0, size=(10, 8))
    radius = 0.2
    F = two_body_pair_features(X, radius, dt=0.25)
    q1 = X[:, 0:2] + X[:, 2:4] * 0.25
    q2 = X[:, 4:6] + X[:, 6:8] * 0.25
    np.testing.assert_allclose(F[:, 8:10], q1)
    np.testing.assert_allclose(F[:, 10:12], q2)
    diff = q2 - q1
    dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-9
    np.testing.assert_allclose(F[:, 14:15], dist)
    np.testing.assert_allclose(F[:, 20], np.maximum(0.0, 2.0 * radius - dist[:, 0]))
    np.testing.assert_allclose(F[:, 21], (dist[:, 0] < 2.0 * radius).astype(float))
''',
    },
}


_FAMILY_DESCRIPTIONS: dict[str, str] = {
    "retention_probe": "repo slice nme/hybrid_retention.py: MC prompt formatting, choice selection and audit fingerprint filtering",
    "feature_modes": "repo slice nme/task_features.py: square-wave helper, rotated grid checker scorer and feature-mode parsing",
    "repair_verifier": "repo slice nme/code_repair.py: numerically stable sigmoid/BCE, expression evaluation and patch verifier",
    "two_body_physics": "repo slice nme/physics.py: ballistic two-body step, radius inference and collision-aware pair features",
}


@dataclass(frozen=True)
class RealCodeTask:
    task_id: str
    family: str
    stage: int
    variant: int
    split: str
    source_path: str
    source_commit: str
    source_sha256: str
    entry_points: tuple[str, ...]
    buggy_code: str
    reference_code: str
    visible_tests: str
    hidden_tests: str
    description: str = ""

    @property
    def function_name(self) -> str:
        # Compatibility label for generic helpers/logging; multi-function tasks
        # expose their real entry points via ``entry_points``.
        return ",".join(self.entry_points)

    def user_message(
        self,
        *,
        retrieved_example: str | None = None,
        feedback: str | None = None,
    ) -> str:
        parts = [
            "Fix the bug(s) in this Python module slice from a real repository so all tests pass.",
            "Return ONLY the repaired definitions (plus any needed imports/constants) in one ```python code block. Do not include tests and do not explain. Keep the exact function/class names and signatures.",
            "",
            f"Module slice: {self.source_path} (commit {self.source_commit})",
            f"Required definitions: {', '.join(self.entry_points)}",
            "",
            "Buggy code:",
            "```python",
            self.buggy_code.strip(),
            "```",
            "",
            "Visible tests (these currently fail):",
            "```python",
            self.visible_tests.strip(),
            "```",
        ]
        if retrieved_example:
            parts.extend(
                [
                    "",
                    "Previously verified repair from an earlier stage (different module; style reference only):",
                    retrieved_example.strip(),
                ]
            )
        if feedback:
            parts.extend(
                [
                    "",
                    "Previous attempt failed the visible pytest tests:",
                    feedback.strip(),
                ]
            )
        return "\n".join(parts)


def _make_reference_code(family: str) -> str:
    return _slice(_FAMILY_FILES[family], _FAMILY_NAMES[family])


def make_realworld_task(family: str, split: str, idx: int, mask: int) -> RealCodeTask:
    if family not in REALWORLD_FAMILIES:
        raise ValueError(f"unknown real-world family: {family!r}")
    if split not in SPLIT_MASKS:
        raise ValueError(f"unknown split: {split!r}")
    if mask <= 0 or mask >= (1 << 5):
        raise ValueError(f"fault mask must be in 1..31, got {mask}")
    sites = [i for i in range(5) if mask & (1 << i)]
    reference = _make_reference_code(family)
    buggy = _apply_mutations(reference, sites, _FAMILY_MUTATIONS[family])
    tests = _FAMILY_TESTS[family]
    digest = hashlib.sha1(f"{split}:{family}:{idx}:{mask}".encode()).hexdigest()[:8]
    task_id = f"{split}_{family}_{idx:03d}_{digest}"
    return RealCodeTask(
        task_id=task_id,
        family=family,
        stage=STAGE_OF_FAMILY[family],
        variant=int(mask),
        split=split,
        source_path=_FAMILY_FILES[family],
        source_commit=SOURCE_COMMIT,
        source_sha256=_file_sha256(_FAMILY_FILES[family]),
        entry_points=_FAMILY_NAMES[family],
        buggy_code=buggy,
        reference_code=reference,
        visible_tests=tests["visible"],
        hidden_tests=tests["hidden"],
        description=_FAMILY_DESCRIPTIONS[family],
    )


def make_realworld_suite() -> dict[str, list[RealCodeTask]]:
    """Build the 4-stage repo-slice repair suite (40 tasks)."""
    suite: dict[str, list[RealCodeTask]] = {
        split: [] for split in SPLIT_MASKS
    }
    for family in REALWORLD_FAMILIES:
        for split, masks in SPLIT_MASKS.items():
            for idx, mask in enumerate(masks):
                suite[split].append(make_realworld_task(family, split, idx, mask))
    return suite


def tasks_for_stages(tasks: list[RealCodeTask], stages: list[int]) -> list[RealCodeTask]:
    wanted = {int(s) for s in stages}
    return [t for t in tasks if int(t.stage) in wanted]


# ---------------------------------------------------------------------------
# Multi-function response extraction / verification
# ---------------------------------------------------------------------------
def has_entry_points(code: str, entry_points: tuple[str, ...]) -> bool:
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
    return all(name in defined for name in entry_points)


def extract_realworld_solution(text: str, entry_points: tuple[str, ...]) -> str:
    """Extract a multi-function solution from a model response.

    Prefers a fenced code block that defines every entry point; otherwise falls
    back to the largest fenced block or the raw text (the real pytest verifier
    then reports the actual failure).
    """
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        m_unclosed = re.search(r"```(?:python|py)?\s*\n?(.*)", text, flags=re.S | re.I)
        if m_unclosed:
            blocks = [m_unclosed.group(1)]
    candidates = [b.strip() for b in blocks] + [text.strip()]
    for candidate in candidates:
        if candidate and has_entry_points(candidate, entry_points):
            return candidate
    if blocks:
        return blocks[0].strip()
    return text.strip()


def verify_realworld_solution(
    code: str,
    task: RealCodeTask,
    *,
    hidden: bool = True,
    verifier: RealPytestVerifier | None = None,
) -> PytestResult:
    """Run a real pytest subprocess; missing entry points fail fast."""
    if not code.strip():
        return PytestResult(False, 2, 0, 0, "empty solution", False, ())
    if not has_entry_points(code, task.entry_points):
        missing = [
            n for n in task.entry_points
            if not has_entry_points(code, (n,))
        ]
        return PytestResult(
            False, 2, 0, 0,
            "solution is missing required definitions: " + ", ".join(missing),
            False, (),
        )
    verifier = verifier or RealPytestVerifier()
    result = verifier.verify(
        code, task.hidden_tests if hidden else task.visible_tests
    )
    return result


def suite_fingerprint(suite: dict[str, list[RealCodeTask]]) -> dict:
    return {
        "n_train": len(suite["train"]),
        "n_dev": len(suite["dev"]),
        "n_probation": len(suite["probation"]),
        "n_locked": len(suite["locked"]),
        "source_files": {
            family: {
                "path": _FAMILY_FILES[family],
                "sha256": _file_sha256(_FAMILY_FILES[family]),
                "entry_points": list(_FAMILY_NAMES[family]),
            }
            for family in REALWORLD_FAMILIES
        },
        "split_masks": {k: list(v) for k, v in SPLIT_MASKS.items()},
    }


# ---------------------------------------------------------------------------
# Prompting, generation, verification and solving loop
# ---------------------------------------------------------------------------
REALWORLD_SYSTEM_PROMPT = (
    "You are a careful Python programmer. Reply with only the corrected Python "
    "definitions in a single ```python code block. No explanation, no tests."
)


def build_realworld_messages(
    task: RealCodeTask,
    *,
    retrieved: str | None = None,
    feedback: str | None = None,
    system_prompt: str = REALWORLD_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": task.user_message(
                retrieved_example=retrieved, feedback=feedback
            ),
        },
    ]


def build_realworld_prompt(
    backbone,
    task: RealCodeTask,
    *,
    retrieved: str | None = None,
    feedback: str | None = None,
    system_prompt: str = REALWORLD_SYSTEM_PROMPT,
) -> str:
    return backbone.format_prompt(
        build_realworld_messages(
            task,
            retrieved=retrieved,
            feedback=feedback,
            system_prompt=system_prompt,
        )
    )


def format_retrieval_example(code: str, *, max_chars: int = 1800) -> str:
    """Style-reference block for a verified repair from an *earlier* stage."""
    text = str(code).strip()
    if len(text) > int(max_chars):
        text = text[: int(max_chars)].rstrip() + "\n# ... (truncated)"
    return f"```python\n{text}\n```"


def hidden_test_names(hidden_tests: str) -> list[str]:
    return list(
        re.findall(r"^def\s+(test_[A-Za-z0-9_]+)\s*\(", hidden_tests, flags=re.M)
    )


def denominator_tests_total(collected: int, hidden_tests: str) -> int:
    """Checks a task contributes to a pass rate, even when none were collected."""
    return max(int(collected), len(hidden_test_names(hidden_tests)))


def realworld_check_vector(rows: list[dict], tasks: list[RealCodeTask]) -> list[float]:
    """Canonical per-hidden-test check vector aligned across policies.

    One entry per hidden test function in source order.  Every task has exactly
    one outcome per hidden test function (no parametrised hidden tests), so
    collection errors and partial runs still yield equal-length vectors.
    """
    by_task = {row["task_id"]: row for row in rows}
    out: list[float] = []
    for task in tasks:
        row = by_task.get(task.task_id, {})
        outcome_map = {
            str(name): bool(ok) for name, ok in (row.get("outcomes") or [])
        }
        for name in hidden_test_names(task.hidden_tests):
            out.append(1.0 if outcome_map.get(name, False) else 0.0)
    return out


def summarize_realworld_rows(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {
            "n_tasks": 0,
            "task_pass_rate": 0.0,
            "mean_task_score": 0.0,
            "test_check_pass_rate": 0.0,
            "mean_tests_passed": 0.0,
            "mean_tests_total": 0.0,
            "total_checks": 0,
            "passed_checks": 0,
        }
    total_checks = int(sum(int(r["tests_total"]) for r in rows))
    passed_checks = int(sum(int(r["tests_passed"]) for r in rows))
    return {
        "n_tasks": int(len(rows)),
        "task_pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in rows])),
        "mean_task_score": float(np.mean([float(r["score"]) for r in rows])),
        "test_check_pass_rate": float(passed_checks / max(1, total_checks)),
        "mean_tests_passed": float(np.mean([r["tests_passed"] for r in rows])),
        "mean_tests_total": float(np.mean([r["tests_total"] for r in rows])),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
    }


def _generate_texts(
    backbone,
    prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    outputs = backbone.generate(
        prompts,
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        stop_on_code_block=True,
    )
    if isinstance(outputs, str):
        outputs = [outputs]
    return list(outputs)


def _reset_peak_vram(backbone) -> None:
    vram = getattr(backbone, "vram_report", None)
    if callable(vram):
        try:
            vram(reset_peak=True)
        except Exception:
            pass


def _peak_vram_gb(backbone) -> float:
    vram = getattr(backbone, "vram_report", None)
    if callable(vram):
        try:
            return float(vram().get("model_peak_gb", 0.0))
        except Exception:
            return 0.0
    return 0.0


def evaluate_realworld_tasks(
    backbone,
    tasks: list[RealCodeTask],
    verifier: RealPytestVerifier,
    *,
    max_new_tokens: int = 768,
    batch_size: int = 2,
) -> tuple[list[dict], float, float]:
    """Zero-shot generate + hidden real-pytest verification on ``tasks``."""
    if not tasks:
        return [], 0.0, 0.0
    _reset_peak_vram(backbone)
    prompts = [build_realworld_prompt(backbone, t) for t in tasks]
    t0 = time.perf_counter()
    outputs = _generate_texts(
        backbone, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    gen_s = float(time.perf_counter() - t0)
    peak = _peak_vram_gb(backbone)
    rows: list[dict] = []
    for task, output in zip(tasks, outputs):
        code = extract_realworld_solution(output, task.entry_points)
        hidden = verify_realworld_solution(code, task, hidden=True, verifier=verifier)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "stage": int(task.stage),
                "attempts": 1,
                "visible_passed": None,
                "visible_history": [],
                "passed": bool(hidden.passed),
                "score": float(hidden.score),
                "tests_passed": int(hidden.tests_passed),
                # Code that fails to import collects no tests: count the task's
                # declared hidden tests so the row stays in the denominator.
                "tests_total": denominator_tests_total(hidden.tests_total, task.hidden_tests),
                "tests_collected": int(hidden.tests_total),
                "returncode": int(hidden.returncode),
                "timed_out": bool(hidden.timed_out),
                "outcomes": [[name, bool(ok)] for name, ok in hidden.outcomes],
                "code": code,
                "generation_seconds": gen_s,
            }
        )
    return rows, gen_s, peak


def _prior_example(
    retrieval_examples: Mapping[int, str] | None, stage: int
) -> tuple[int | None, str | None]:
    if not retrieval_examples:
        return None, None
    prior = sorted(int(k) for k in retrieval_examples if int(k) < int(stage))
    if not prior:
        return None, None
    key = prior[-1]
    return key, retrieval_examples[key]


def solve_realworld_tasks(
    backbone,
    tasks: list[RealCodeTask],
    verifier: RealPytestVerifier,
    *,
    max_new_tokens: int = 768,
    batch_size: int = 2,
    retry_attempts: int = 1,
    retrieval_examples: Mapping[int, str] | None = None,
    max_feedback_chars: int = 900,
) -> tuple[list[dict], float, float]:
    """Daily-loop solver: generate -> visible pytest -> feedback retry.

    ``retrieval_examples`` maps an earlier *stage index* to a style-reference
    block (a verified repair from that stage, which is a different module
    slice).  A task at stage ``s`` only ever sees the most recent example from
    a stage strictly below ``s``; there is no same-stage or gold seeding, so
    the model has to repair each slice itself and visible-pytest feedback drives
    retries.  Training only consumes the final code of tasks whose real visible
    pytest passed (hidden tests are reported, never consulted while solving).
    """
    max_attempts = 1 + max(0, int(retry_attempts))
    _reset_peak_vram(backbone)
    state = []
    for task in tasks:
        ret_stage, ret_text = _prior_example(retrieval_examples, task.stage)
        state.append(
            {
                "task": task,
                "attempts": 0,
                "feedback": None,
                "code": "",
                "done": False,
                "visible_passed": False,
                "visible_history": [],
                "retrieved_stage": ret_stage,
                "retrieved": ret_text,
            }
        )
    total_gen_s = 0.0
    peak = 0.0
    for _round in range(max_attempts):
        pending = [s for s in state if not s["done"]]
        if not pending:
            break
        prompts = [
            build_realworld_prompt(
                backbone,
                s["task"],
                retrieved=s["retrieved"],
                feedback=s["feedback"],
            )
            for s in pending
        ]
        t0 = time.perf_counter()
        outputs = _generate_texts(
            backbone, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        total_gen_s += float(time.perf_counter() - t0)
        peak = max(peak, _peak_vram_gb(backbone))
        for s, output in zip(pending, outputs):
            task = s["task"]
            code = extract_realworld_solution(output, task.entry_points)
            s["attempts"] += 1
            s["code"] = code
            vis = verify_realworld_solution(code, task, hidden=False, verifier=verifier)
            s["visible_history"].append(bool(vis.passed))
            if vis.passed:
                s["done"] = True
                s["visible_passed"] = True
            elif s["attempts"] >= max_attempts:
                s["done"] = True
                s["visible_passed"] = False
            else:
                s["feedback"] = vis.output[-int(max_feedback_chars):]
    records: list[dict] = []
    for s in state:
        task = s["task"]
        hidden = verify_realworld_solution(s["code"], task, hidden=True, verifier=verifier)
        records.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "stage": int(task.stage),
                "split": task.split,
                "variant": int(task.variant),
                "attempts": int(s["attempts"]),
                "visible_history": [bool(v) for v in s["visible_history"]],
                "visible_passed": bool(s["visible_passed"]),
                "passed": bool(hidden.passed),
                "score": float(hidden.score),
                "tests_passed": int(hidden.tests_passed),
                # Code that fails to import collects no tests: count the task's
                # declared hidden tests so the row stays in the denominator.
                "tests_total": denominator_tests_total(hidden.tests_total, task.hidden_tests),
                "tests_collected": int(hidden.tests_total),
                "returncode": int(hidden.returncode),
                "timed_out": bool(hidden.timed_out),
                "outcomes": [[name, bool(ok)] for name, ok in hidden.outcomes],
                "retrieved_stage": s["retrieved_stage"],
                "code": s["code"],
            }
        )
    return records, float(total_gen_s), float(peak)
