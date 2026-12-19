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


# ---------------------------------------------------------------------------
# --extended-dev runs: "core" dev counts from the per-task dev checks
# ---------------------------------------------------------------------------
S0_DEV = ("dev_episode_log_004_3cae0e0f", "dev_episode_log_005_cbf3b43b")
S0_EXTRA = tuple(f"devx_episode_log_{i:03d}_0000000{i}" for i in range(4))
S1_DEV = ("dev_adapter_store_004_2821ffec", "dev_adapter_store_005_f47cac29")


def _checked_attempt(stage, attempt, status, new, old=None):
    """Attempt with ``dev_task_checks``; ``new``/``old`` map task id -> (before, after) of 4."""
    att = _attempt(
        stage, attempt, status,
        (sum(b for b, _ in new.values()), sum(a for _, a in new.values())),
        None if old is None else (sum(b for b, _ in old.values()), sum(a for _, a in old.values())),
    )
    stats = att["edit_gate"]["stats"]
    stats["new_stage"]["n_checks"] = 4 * len(new)
    if old is not None:
        stats["previous_stages"]["n_checks"] = 4 * len(old)
    att["dev_task_checks"] = {
        task_id: {"active": [before, 4], "candidate": [after, 4]}
        for task_id, (before, after) in {**(old or {}), **new}.items()
    }
    return att


def _report_text(mod, monkeypatch, capsys, label, path) -> str:
    monkeypatch.setattr("sys.argv", ["repo_api_seed_report.py", f"{label}={path}"])
    capsys.readouterr()
    mod.main()
    return capsys.readouterr().out.split("\nNote:")[0]


def test_core_dev_counts_cover_only_the_suite_dev_tasks_of_the_stage(tmp_path, monkeypatch, capsys) -> None:
    from nme.hybrid_repo_api import REPO_API_FAMILIES

    mod = _load()
    assert mod.STAGE_FAMILIES == REPO_API_FAMILIES
    all_s0 = {**{t: (4, 4) for t in S0_DEV}, **{t: (4, 4) for t in S0_EXTRA}}
    summary = _summary(
        {
            # The extra tasks improve, the two suite dev tasks do not.
            0: [_checked_attempt(0, 0, "edit_rejected", {
                    S0_DEV[0]: (4, 4), S0_DEV[1]: (1, 1),
                    S0_EXTRA[0]: (0, 3), S0_EXTRA[1]: (0, 3), S0_EXTRA[2]: (0, 3), S0_EXTRA[3]: (0, 0)}),
                _checked_attempt(0, 1, "promoted", {
                    S0_DEV[0]: (4, 4), S0_DEV[1]: (1, 4), **{t: (0, 4) for t in S0_EXTRA}})],
            # Stage 1 has no extra tasks; stage 0's dev tasks are its old dev.
            1: [_checked_attempt(1, 0, "promoted", {S1_DEV[0]: (0, 3), S1_DEV[1]: (0, 0)}, old=all_s0)],
        },
        config={"extended_dev": True, "extended_dev_task_ids": list(S0_EXTRA)}, promotions=2,
    )
    path = tmp_path / "extended.json"
    path.write_text(json.dumps(summary))
    run = mod.run_row(path)
    a0, a1, b0 = run["attempts"]
    assert (a0["new_dev_before"], a0["new_dev_after"], a0["new_dev_total"]) == (5, 14, 24)
    assert (a0["core_new_dev_before"], a0["core_new_dev_after"], a0["core_new_dev_total"]) == (5, 5, 8)
    assert (a1["new_dev_before"], a1["new_dev_after"], a1["new_dev_total"]) == (5, 24, 24)
    assert (a1["core_new_dev_before"], a1["core_new_dev_after"], a1["core_new_dev_total"]) == (5, 8, 8)
    # Stage 1: only its own suite dev tasks, not the stage-0 ones it also saw.
    assert (b0["old_dev_before"], b0["old_dev_after"], b0["old_dev_total"]) == (24, 24, 24)
    assert (b0["core_new_dev_before"], b0["core_new_dev_after"], b0["core_new_dev_total"]) == (0, 3, 8)

    totals = mod.arm_totals([run])
    assert totals["attempts"] == 3 and totals["attempts_improving_new_dev"] == 3
    assert totals["attempts_with_core_dev"] == 3 and totals["attempts_improving_core_new_dev"] == 2

    lines = _report_text(mod, monkeypatch, capsys, "extended", path).splitlines()
    assert "   stage 0 try 0: edit_rejected      new dev 5->14/24 | 48 steps, core dev 5->5/8" in lines
    assert "   stage 0 try 1: promoted           new dev 5->24/24 | 48 steps, core dev 5->8/8" in lines
    assert (
        "   stage 1 try 0: promoted           new dev 0->3/8, old dev 24->24/24 | 48 steps, "
        "core dev 0->3/8"
    ) in lines

    # No suite dev task of the attempt's own stage among the counts: no core counts.
    one = {"active": [0, 4], "candidate": [4, 4]}
    assert mod.core_dev_counts({"dev_task_checks": {S0_DEV[0]: one}}, 0) == (0, 4, 4)
    assert mod.core_dev_counts({"dev_task_checks": {S0_EXTRA[0]: one}}, 0) is None
    assert mod.core_dev_counts({"dev_task_checks": {S0_DEV[0]: one}}, 1) is None
    # A stage the report cannot place (missing -> -1) has none either.
    assert mod.core_dev_counts({"dev_task_checks": {S1_DEV[0]: one}}, -1) is None
    assert mod.core_dev_counts({"dev_task_checks": {S0_DEV[0]: one}}, 7) is None
    assert mod.core_dev_counts({}, 0) is None


def test_summary_without_dev_task_checks_reports_as_before(tmp_path, monkeypatch, capsys) -> None:
    mod = _load()
    summary = _summary(
        {0: [_attempt(0, 0, "edit_rejected", (5, 5)), _attempt(0, 1, "promoted", (5, 8))],
         1: [_attempt(1, 0, "promoted", (0, 3), (8, 8))]},
        promotions=2,
    )
    path = tmp_path / "plain.json"
    path.write_text(json.dumps(summary))
    run = mod.run_row(path)
    # Fields added later (core dev counts, --log-candidate-locked) are None.
    core_keys = (
        "core_new_dev_before", "core_new_dev_after", "core_new_dev_total", "candidate_locked",
    )
    assert all(a[k] is None for a in run["attempts"] for k in core_keys)

    def row(stage, attempt, status, new, old):
        return {
            "stage": stage, "attempt": attempt, "status": status, "reason": "",
            "new_dev_before": new[0], "new_dev_after": new[1], "new_dev_total": 8,
            "old_dev_before": old[0], "old_dev_after": old[1], "old_dev_total": old[2],
            "steps": 48, "stopped_early": False, "task_loss_after": None, "tune_seconds": None,
        }

    # Every field the report had before those were added.
    assert [{k: v for k, v in a.items() if k not in core_keys} for a in run["attempts"]] == [
        row(0, 0, "edit_rejected", (5, 5), (0, 0, 0)),
        row(0, 1, "promoted", (5, 8), (0, 0, 0)),
        row(1, 0, "promoted", (0, 3), (8, 8, 8)),
    ]
    totals = mod.arm_totals([run])
    assert totals["attempts_with_core_dev"] == 0 and totals["attempts_improving_core_new_dev"] == 0
    assert totals["attempts"] == 3 and totals["attempts_improving_new_dev"] == 2
    assert totals["attempts_improving_new_and_keeping_old"] == 2 and totals["promotions"] == 2
    # The printed report is character for character what it was.
    assert _report_text(mod, monkeypatch, capsys, "plain", path) == (
        "\n== plain (1 runs) ==\n"
        " seed 0: final v1, promotions 2, locked 3/6 tasks, 9/24 checks "
        "(by stage {'0': [9, 12], '1': [0, 12]}; frozen 3)\n"
        "   stage 0 try 0: edit_rejected      new dev 5->5/8 | 48 steps\n"
        "   stage 0 try 1: promoted           new dev 5->8/8 | 48 steps\n"
        "   stage 1 try 0: promoted           new dev 0->3/8, old dev 8->8/8 | 48 steps\n"
        " total: 2 promotions over 1 runs (1 with a stage-1 promotion); 2/3 attempts passed every "
        "gate; 2/3 attempts improved new dev, 0/1 regressed old dev; locked 9/24 checks, 3/6 tasks\n"
        "   first attempts, stage0: 0/1 improved new dev\n"
        "   first attempts, stage1_after_promotion: 1/1 improved new dev, 0/1 regressed old dev\n"
    )
