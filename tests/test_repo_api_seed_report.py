"""Seed report: evaluate-only, attempt-offset and start-stage runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "repo_api_seed_report.py"


def _load():
    spec = importlib.util.spec_from_file_location("repo_api_seed_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _attempt(stage, attempt, status, new, old=None):
    stats = {"new_stage": {"current_passed": new[0], "candidate_passed": new[1], "n_checks": 8}}
    if old is not None:
        stats["previous_stages"] = {"current_passed": old[0], "candidate_passed": old[1], "n_checks": 8}
    return {"stage": stage, "attempt": attempt, "status": status,
            "edit_gate": {"stats": stats, "reason": ""}, "train": {"steps": 48}}


def _summary(attempts_by_stage, *, config=None, init=None, promotions=0):
    nme = {
        "sleep_history": [
            {"event": "sleep_cycle", "stage": stage, "tune_attempts": atts}
            for stage, atts in attempts_by_stage.items()
        ],
        "promotions": promotions,
        "final_active_adapter": "v1",
        "summary": {"task_pass_rate": 0.5, "n_tasks": 6, "passed_checks": 9, "total_checks": 24},
        "rows": [{"stage": 0, "tests_passed": 9, "tests_total": 12},
                 {"stage": 1, "tests_passed": 0, "tests_total": 12}],
    }
    if init is not None:
        nme["init"] = init
    return {"config": {"seed": 0, **(config or {})}, "nme": nme, "comparisons": {},
            "frozen_locked": {"summary": {"passed_checks": 3}}}


def _row(mod, tmp_path, name, summary):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(summary))
    return mod.run_row(path)


INIT = {"adapter": "v1.pt", "start_stage": 1, "skipped_stages": [0]}


def test_evaluate_only_run_counts_would_promote_and_prior_promotion(tmp_path) -> None:
    mod = _load()
    run = _row(mod, tmp_path, "eval", _summary(
        {1: [_attempt(1, 0, "would_promote", (0, 4), (8, 8)),
             _attempt(1, 1, "edit_rejected", (0, 7), (8, 6)),
             _attempt(1, 2, "would_promote", (0, 8), (8, 8))]},
        config={"evaluate_only": True, "attempt_offset": 0}, init=INIT,
    ))
    assert run["evaluate_only"] and run["would_promote"] == 2 and run["promotions"] == 0
    assert run["attempt_offset"] == 0 and run["skipped_stages"] == [0]
    totals = mod.arm_totals([run])
    assert totals["would_promote"] == 2 and totals["attempts_passing_gates"] == 2
    assert totals["evaluate_only_runs"] == 1 and totals["runs_with_stage1_would_promote"] == 1
    assert totals["runs_with_stage1_promotion"] == 0 and totals["promotions"] == 0
    # The saved stage-0 adapter makes the stage-1 first attempt "after promotion".
    assert list(totals["first_attempts"]) == ["stage1_after_promotion"]
    assert totals["first_attempts"]["stage1_after_promotion"] == {
        "n": 1, "improved_new_dev": 1, "regressed_old_dev": 0, "with_old_dev": 1,
    }


def test_flags_are_inferred_for_summaries_that_predate_them(tmp_path) -> None:
    mod = _load()
    # No evaluate_only / attempt_offset in the config: read them off the rows.
    replay = _row(mod, tmp_path, "replay", _summary(
        {1: [_attempt(1, 2, "promoted", (0, 8), (8, 8))]}, init=INIT, promotions=1,
    ))
    assert replay["attempt_offset"] == 2 and not replay["evaluate_only"]
    old_eval = _row(mod, tmp_path, "old_eval", _summary(
        {1: [_attempt(1, 0, "would_promote", (0, 4), (8, 8))]}, init=INIT,
    ))
    assert old_eval["evaluate_only"] and old_eval["attempt_offset"] == 0
    totals = mod.arm_totals([replay, old_eval])
    # The replayed attempt 2 is not a first attempt; the other run's attempt 0 is.
    assert totals["first_attempts"]["stage1_after_promotion"]["n"] == 1
    assert totals["attempt_offset_runs"] == 1 and totals["attempts_passing_gates"] == 2
    assert totals["promotions"] == 1 and totals["would_promote"] == 1


def test_plain_run_is_unchanged(tmp_path) -> None:
    mod = _load()
    run = _row(mod, tmp_path, "plain", _summary(
        {0: [_attempt(0, 0, "edit_rejected", (5, 5)), _attempt(0, 1, "promoted", (5, 8))],
         1: [_attempt(1, 0, "promoted", (0, 3), (8, 8))]},
        promotions=2,
    ))
    assert not run["evaluate_only"] and run["attempt_offset"] == 0 and run["skipped_stages"] == []
    assert run["would_promote"] == 0
    totals = mod.arm_totals([run])
    assert totals["promotions"] == 2 and totals["attempts_passing_gates"] == 2
    assert totals["evaluate_only_runs"] == 0 and totals["would_promote"] == 0
    assert set(totals["first_attempts"]) == {"stage0", "stage1_after_promotion"}
    assert totals["runs_with_stage1_promotion"] == 1


def test_all_rejected_evaluate_only_run_needs_the_arm_override(tmp_path) -> None:
    mod = _load()
    summary = _summary({1: [_attempt(1, 0, "edit_rejected", (0, 8), (8, 5))]}, init=INIT)
    path = tmp_path / "rejected.json"
    path.write_text(json.dumps(summary))
    assert not mod.run_row(path)["evaluate_only"]
    assert mod.run_row(path, assume_evaluate_only=True)["evaluate_only"]
    # A recorded config value always wins over the override.
    summary["config"]["evaluate_only"] = False
    path.write_text(json.dumps(summary))
    assert not mod.run_row(path, assume_evaluate_only=True)["evaluate_only"]
