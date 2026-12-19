#!/usr/bin/env python
"""Aggregate repo-API runs over seeds and recipes.

    python scripts/repo_api_seed_report.py \
        baseline=results/repo_api_sweep/baseline/seed*/summary.json \
        recipe=results/repo_api_sweep/recipe/seed*/summary.json

Each argument is ``label=glob``.  Reads only the ``summary.json`` files written
by ``scripts/repo_api_experiment.py`` (no model, no GPU) and prints, per arm,
every tune attempt's dev outcome and the locked result per seed, then the
across-seed totals.  First-attempt dev deltas are the ungated endpoint;
promotions and locked checks depend on the gate decision.  ``--json PATH`` also writes the table as JSON.

Diagnostic runs are read as what they are:

  * ``--evaluate-only`` runs never promote: an attempt that passed every gate
    has status ``would_promote`` and is counted as passing the gates, not as a
    promotion (the run's locked score is still the starting adapter's).
  * ``--attempt-offset N`` runs replay attempt N's seeds, so their first row
    is attempt N; only attempt 0 counts as a first attempt.
  * ``--start-stage`` runs begin from a promoted adapter: the skipped stages
    count as already promoted when later first attempts are classified.
  * ``--extended-dev`` runs gate stage A on extra dev tasks, so their ``new
    dev`` counts cover more checks.  Their attempt lines end with ``core dev``:
    the counts on the suite's own dev tasks of that stage, which is the number
    to compare with runs gated without the extra tasks.  Caveats: the core
    tasks are generated in the same batch as in a non-extended run only with
    ``--batch-size`` 1 or 2 (padding changes generations otherwise), and only
    ``--evaluate-only`` runs keep the same attempt sequence (elsewhere a
    different gate decision changes which adapter later attempts start from).
    ``old dev``, ``regressed old dev`` and the first-attempt lines still count
    every gate task, the extra ones included.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


# Task families in stage order (REPO_API_FAMILIES in nme/hybrid_repo_api.py),
# repeated here so the report does not import the model code.
STAGE_FAMILIES = ("episode_log", "adapter_store")
CORE_DEV_PREFIX = "dev_"


def core_dev_counts(att: dict, stage: int) -> tuple[int, int, int] | None:
    """(before, after, total) checks on the suite dev tasks of ``stage``.

    Runs with ``--extended-dev`` gate on extra dev tasks (ids ``devx_...``)
    and record per-task counts in ``dev_task_checks``; the suite's own dev
    tasks (ids ``dev_<family>_...``) give the dev rate that is comparable with
    runs gated without the extra tasks.  None when the attempt has no such
    counts.
    """
    checks = att.get("dev_task_checks")
    if not isinstance(checks, dict) or not 0 <= stage < len(STAGE_FAMILIES):
        return None
    prefix = f"{CORE_DEV_PREFIX}{STAGE_FAMILIES[stage]}_"
    core = [c for task_id, c in checks.items() if str(task_id).startswith(prefix)]
    if not core:
        return None
    return (
        sum(int(c["active"][0]) for c in core),
        sum(int(c["candidate"][0]) for c in core),
        sum(int(c["candidate"][1]) for c in core),
    )


def attempt_rows(summary: dict) -> list[dict]:
    rows = []
    for cycle in summary.get("nme", {}).get("sleep_history", []):
        if cycle.get("event") != "sleep_cycle":
            continue
        for att in cycle.get("tune_attempts", []):
            stats = att.get("edit_gate", {}).get("stats", {})
            new = stats.get("new_stage", {})
            old = stats.get("previous_stages", {})
            train = att.get("train", {})
            stage = int(att.get("stage", cycle.get("stage", -1)))
            core = core_dev_counts(att, stage)
            cand_locked = candidate_locked_counts(att)
            rows.append(
                {
                    "stage": stage,
                    "attempt": int(att.get("attempt", -1)),
                    "status": str(att.get("status", "")),
                    "reason": str(att.get("edit_gate", {}).get("reason", "")),
                    "new_dev_before": int(new.get("current_passed", 0)),
                    "new_dev_after": int(new.get("candidate_passed", 0)),
                    "new_dev_total": int(new.get("n_checks", 0)),
                    "old_dev_before": int(old.get("current_passed", 0)),
                    "old_dev_after": int(old.get("candidate_passed", 0)),
                    "old_dev_total": int(old.get("n_checks", 0)),
                    "steps": int(train.get("steps", 0)),
                    "stopped_early": bool(train.get("stopped_early", False)),
                    "task_loss_after": train.get("task_loss_after"),
                    "tune_seconds": train.get("seconds"),
                    "core_new_dev_before": core[0] if core else None,
                    "core_new_dev_after": core[1] if core else None,
                    "core_new_dev_total": core[2] if core else None,
                    "candidate_locked": cand_locked,
                }
            )
    return rows


def candidate_locked_counts(att: dict) -> dict[str, list[int]] | None:
    """``{"stage": [passed, total]}`` locked checks of a tune's candidate, from
    a --log-candidate-locked run; None when the attempt was not scored.  Keys
    are strings, like ``locked_checks_by_stage`` (and as JSON stores them)."""
    block = att.get("candidate_locked")
    if not isinstance(block, dict):
        return None
    out: dict[int, list[int]] = {}
    for r in block.get("rows", []):
        cell = out.setdefault(int(r.get("stage", -1)), [0, 0])
        cell[0] += int(r.get("tests_passed", 0))
        cell[1] += int(r.get("tests_total", 0))
    return {str(k): v for k, v in sorted(out.items())}


PASSED_GATES = ("promoted", "would_promote")


def run_flags(summary: dict, attempts: list[dict], *, assume_evaluate_only: bool = False) -> dict:
    """Diagnostic settings of a run; inferred from the rows for older summaries
    whose config predates the flag being recorded."""
    config = summary.get("config", {})
    init = summary.get("nme", {}).get("init") or {}
    evaluate_only = config.get("evaluate_only")
    if evaluate_only is None:
        # Older summaries: a would_promote row proves it.  An evaluate-only
        # run whose attempts were all rejected cannot be told apart from a
        # normal one here; pass --evaluate-only-arms for those.
        evaluate_only = assume_evaluate_only or any(
            a["status"] == "would_promote" for a in attempts
        )
    offset = config.get("attempt_offset")
    if offset is None:
        offset = min((a["attempt"] for a in attempts), default=0)
    return {
        "evaluate_only": bool(evaluate_only),
        "attempt_offset": int(offset),
        "start_stage": int(init.get("start_stage", config.get("start_stage") or 0) or 0),
        "skipped_stages": [int(s) for s in init.get("skipped_stages", [])],
        "init_adapter": init.get("adapter") or config.get("init_adapter"),
    }


def run_row(path: Path, *, assume_evaluate_only: bool = False) -> dict:
    summary = json.loads(path.read_text())
    nme = summary.get("nme", {})
    attempts = attempt_rows(summary)
    locked = nme.get("summary", {})
    frozen = summary.get("frozen_locked", {}).get("summary", {})
    by_stage: dict[int, list[int]] = {}
    for row in nme.get("rows", []):
        acc = by_stage.setdefault(int(row.get("stage", -1)), [0, 0])
        acc[0] += int(row.get("tests_passed", 0))
        acc[1] += int(row.get("tests_total", 0))
    return {
        "path": str(path),
        "seed": summary.get("config", {}).get("seed"),
        "complete": "comparisons" in summary,
        "attempts": attempts,
        **run_flags(summary, attempts, assume_evaluate_only=assume_evaluate_only),
        "promotions": int(nme.get("promotions", 0)),
        "would_promote": sum(1 for a in attempts if a["status"] == "would_promote"),
        "final_adapter": nme.get("final_active_adapter"),
        "locked_tasks_passed": round(
            float(locked.get("task_pass_rate", 0.0)) * int(locked.get("n_tasks", 0))
        ),
        "locked_tasks": int(locked.get("n_tasks", 0)),
        "locked_checks": int(locked.get("passed_checks", 0)),
        "locked_checks_total": int(locked.get("total_checks", 0)),
        "locked_checks_by_stage": {str(k): v for k, v in sorted(by_stage.items())},
        "frozen_locked_checks": int(frozen.get("passed_checks", 0)),
        "capability_correct": locked.get("capability_correct"),
        "elapsed_seconds": summary.get("elapsed_seconds"),
    }


def arm_totals(runs: list[dict]) -> dict:
    done = [r for r in runs if r["complete"]]
    attempts = [a for r in done for a in r["attempts"]]

    def learned(a: dict) -> bool:
        return a["new_dev_after"] > a["new_dev_before"]

    def kept_old(a: dict) -> bool:
        return a["old_dev_after"] >= a["old_dev_before"]

    with_core = [a for a in attempts if a.get("core_new_dev_total") is not None]

    # First attempts are the ungated endpoint: a retry only exists when the
    # first attempt was rejected, and promotions / locked checks mostly encode
    # the gate decision.  Stage >= 1 is split by whether an earlier stage was
    # promoted, because without one there is no prior code to replay or break.
    first: dict[str, dict] = {}
    for r in done:
        # A run started from a saved promoted adapter has its skipped stages
        # promoted already.
        promoted_stages: set[int] = (
            set(r.get("skipped_stages", [])) if r.get("init_adapter") else set()
        )
        for a in r["attempts"]:
            if a["attempt"] == 0:
                key = f"stage{a['stage']}" + (
                    "" if a["stage"] == 0
                    else ("_after_promotion" if promoted_stages else "_no_prior_promotion")
                )
                acc = first.setdefault(
                    key, {"n": 0, "improved_new_dev": 0, "regressed_old_dev": 0, "with_old_dev": 0}
                )
                acc["n"] += 1
                acc["improved_new_dev"] += int(learned(a))
                if a["old_dev_total"]:
                    acc["with_old_dev"] += 1
                    acc["regressed_old_dev"] += int(not kept_old(a))
            if a["status"] == "promoted":
                promoted_stages.add(a["stage"])

    return {
        "first_attempts": first,
        "runs": len(done),
        "incomplete_runs": len(runs) - len(done),
        "promotions": sum(r["promotions"] for r in done),
        "would_promote": sum(r.get("would_promote", 0) for r in done),
        "evaluate_only_runs": sum(1 for r in done if r.get("evaluate_only")),
        "attempt_offset_runs": sum(1 for r in done if r.get("attempt_offset")),
        "attempts_passing_gates": sum(1 for a in attempts if a["status"] in PASSED_GATES),
        "attempts": len(attempts),
        "attempts_improving_new_dev": sum(1 for a in attempts if learned(a)),
        "attempts_with_old_dev": sum(1 for a in attempts if a["old_dev_total"]),
        "attempts_regressing_old_dev": sum(
            1 for a in attempts if a["old_dev_total"] and not kept_old(a)
        ),
        "attempts_improving_new_and_keeping_old": sum(
            1 for a in attempts if learned(a) and kept_old(a)
        ),
        # Suite dev tasks only (see core_dev_counts); 0 for runs without
        # per-task dev counts.
        "attempts_with_core_dev": len(with_core),
        "attempts_improving_core_new_dev": sum(
            1 for a in with_core if a["core_new_dev_after"] > a["core_new_dev_before"]
        ),
        "locked_checks": sum(r["locked_checks"] for r in done),
        "locked_checks_total": sum(r["locked_checks_total"] for r in done),
        "locked_tasks_passed": sum(r["locked_tasks_passed"] for r in done),
        "locked_tasks": sum(r["locked_tasks"] for r in done),
        "runs_with_stage1_promotion": sum(
            1
            for r in done
            if any(a["stage"] == 1 and a["status"] == "promoted" for a in r["attempts"])
        ),
        "runs_with_stage1_would_promote": sum(
            1
            for r in done
            if any(a["stage"] == 1 and a["status"] == "would_promote" for a in r["attempts"])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arms", nargs="+", help="label=glob of summary.json files")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--evaluate-only-arms", default="",
        help="comma-separated arm labels whose runs used --evaluate-only, for "
        "summaries written before the flag was recorded in their config",
    )
    args = parser.parse_args()
    eval_only_arms = {x.strip() for x in args.evaluate_only_arms.split(",") if x.strip()}

    report: dict[str, dict] = {}
    for spec in args.arms:
        label, _, pattern = spec.partition("=")
        if not pattern:
            raise SystemExit(f"expected label=glob, got {spec!r}")
        paths = sorted(Path(p) for p in glob.glob(pattern))
        runs = sorted((run_row(p, assume_evaluate_only=label in eval_only_arms) for p in paths), key=lambda r: (r["seed"] is None, r["seed"]))
        report[label] = {"runs": runs, "totals": arm_totals(runs)}

    for label, arm in report.items():
        print(f"\n== {label} ({len(arm['runs'])} runs) ==")
        for run in arm["runs"]:
            flag = "" if run["complete"] else "  [INCOMPLETE]"
            notes = []
            if run["skipped_stages"]:
                notes.append(f"starts after stage(s) {run['skipped_stages']} from a saved adapter")
            if run["evaluate_only"]:
                notes.append(
                    f"evaluate-only: {run['would_promote']} attempt(s) would promote, "
                    "locked score is the starting adapter's"
                )
            if run["attempt_offset"]:
                notes.append(f"replays from attempt {run['attempt_offset']}")
            print(
                f" seed {run['seed']}: final {run['final_adapter']}, promotions {run['promotions']}, "
                f"locked {run['locked_tasks_passed']}/{run['locked_tasks']} tasks, "
                f"{run['locked_checks']}/{run['locked_checks_total']} checks "
                f"(by stage {run['locked_checks_by_stage']}; frozen {run['frozen_locked_checks']}){flag}"
            )
            for note in notes:
                print(f"   [{note}]")
            for a in run["attempts"]:
                old = (
                    f", old dev {a['old_dev_before']}->{a['old_dev_after']}/{a['old_dev_total']}"
                    if a["old_dev_total"]
                    else ""
                )
                core = (
                    f", core dev {a['core_new_dev_before']}->{a['core_new_dev_after']}"
                    f"/{a['core_new_dev_total']}"
                    if a.get("core_new_dev_total") is not None
                    else ""
                )
                cand = (
                    ", cand locked "
                    + " ".join(
                        f"s{st} {p}/{t}" for st, (p, t) in a["candidate_locked"].items()
                    )
                    if a.get("candidate_locked") is not None
                    else ""
                )
                print(
                    f"   stage {a['stage']} try {a['attempt']}: {a['status']:<18} "
                    f"new dev {a['new_dev_before']}->{a['new_dev_after']}/{a['new_dev_total']}{old} "
                    f"| {a['steps']} steps{' (early stop)' if a['stopped_early'] else ''}{core}{cand}"
                )
        t = arm["totals"]
        print(
            f" total: {t['promotions']} promotions over {t['runs']} runs "
            f"({t['runs_with_stage1_promotion']} with a stage-1 promotion); "
            + (
                f"{t['would_promote']} would-promote attempts in {t['evaluate_only_runs']} "
                f"evaluate-only run(s) ({t['runs_with_stage1_would_promote']} with a stage-1 would-promote); "
                if t["evaluate_only_runs"] else ""
            )
            + f"{t['attempts_passing_gates']}/{t['attempts']} attempts passed every gate; "
            f"{t['attempts_improving_new_dev']}/{t['attempts']} attempts improved new dev"
            + (
                f" ({t['attempts_improving_core_new_dev']}/{t['attempts_with_core_dev']} on the "
                "core dev tasks)"
                if t["attempts_with_core_dev"] else ""
            )
            + ", "
            f"{t['attempts_regressing_old_dev']}/{t['attempts_with_old_dev']} regressed old dev; "
            f"locked {t['locked_checks']}/{t['locked_checks_total']} checks, "
            f"{t['locked_tasks_passed']}/{t['locked_tasks']} tasks"
            + (f"; {t['incomplete_runs']} incomplete run(s) excluded" if t["incomplete_runs"] else "")
        )
        for key, acc in sorted(t["first_attempts"].items()):
            old = (
                f", {acc['regressed_old_dev']}/{acc['with_old_dev']} regressed old dev"
                if acc["with_old_dev"] else ""
            )
            print(f"   first attempts, {key}: {acc['improved_new_dev']}/{acc['n']} improved new dev{old}")
    print(
        "\nNote: --seed changes only tune sampling and bootstrap resampling; the suite, "
        "first-attempt greedy generations and frozen eval are identical across seeds. A stream "
        "retry can differ from run to run unless the run used --verifier-hash-seeds with "
        "--normalize-feedback, or --stream-from. "
        "Small seed counts are descriptive."
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
