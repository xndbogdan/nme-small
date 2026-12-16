"""Tests for shared hybrid experiment helpers (fast)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from nme.hybrid_bugfix import make_bugfix_suite


def _load_experiment_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "hybrid_continual_experiment.py"
    spec = importlib.util.spec_from_file_location("hybrid_continual_experiment", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_hidden_test_names_and_aligned_check_vectors() -> None:
    mod = _load_experiment_module()
    suite = make_bugfix_suite(seed=9000, n_train=1, n_dev=1, n_probation=1, n_locked=8)
    tasks = suite["locked"]
    names = {t.family: mod._hidden_test_names(t.hidden_tests) for t in tasks}
    assert all(len(v) >= 3 for v in names.values()), names

    # Policy A: all checks pass. Policy B: collection error (no canonical JUnit
    # outcomes, only a synthetic "pytest" error case). Vectors must stay aligned.
    rows_a = [
        {
            "task_id": t.task_id,
            "passed": True,
            "score": 1.0,
            "outcomes": [[n, True] for n in names[t.family]],
        }
        for t in tasks
    ]
    rows_b = [
        {"task_id": t.task_id, "passed": False, "score": 0.0, "outcomes": [["pytest", False]]}
        for t in tasks
    ]
    vec_a = mod._check_vector(rows_a, tasks)
    vec_b = mod._check_vector(rows_b, tasks)
    assert len(vec_a) == len(vec_b) == sum(len(v) for v in names.values())
    assert all(x == 1.0 for x in vec_a) and all(x == 0.0 for x in vec_b)
    comp = mod._paired_compare(rows_b, rows_a, tasks, n_boot=200, seed=0)
    assert set(comp) == {"test_check_pass_rate", "task_pass_rate", "task_score"}
    assert comp["task_pass_rate"]["mean_delta"] == 1.0
    assert comp["test_check_pass_rate"]["n"] == len(vec_a)

