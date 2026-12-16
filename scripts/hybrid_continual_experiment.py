#!/usr/bin/env python3
"""Continual hybrid LLM + NME sleep-distillation experiment (Qwen2.5-Coder-14B).

Locks the 4-bit
Qwen2.5-Coder-14B-Instruct backbone and runs a four-stage continual bug-fix
stream (stage A -> B -> C -> D, two new families per stage) on a 32-task locked
set generated from unseen two-bug combinations (and 16 dev / 16 probation
tasks, 16 stream tasks):

  1. frozen zero-shot
  2. frozen + warm-memory retrieval/retry with visible-pytest verification
  3. static LoRA, sequential fine-tuning on each stage's gold pairs (no replay,
     no gating, fixed max rank) -- the forgetting baseline
  4. static LoRA, joint fine-tuning on all stages' gold pairs (fixed max rank,
     compute-matched total steps)
  5. NME sleep distillation: solve stream tasks with retrieval/retry + real
     visible pytest; distill verified solutions into the adapter with replay
     and retention regularization; gate each tune / grow_rank / prune_rank
     edit on independent real hidden-pytest dev/probation checks with paired
     bootstrap and rollback; after each stage evaluate zero-shot on all locked
     tasks seen so far to measure backward transfer and forgetting.

Retention is audited with an independent 48-item multiple-choice capability
probe (never trained on) plus a disjoint held-out Q&A style probe; the old
12-item Q&A replay loss is reported only as a legacy audit number.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import (  # noqa: E402
    RealPytestVerifier,
    extract_code_from_response,
    make_retention_examples,
)
from nme.hybrid_continual import (  # noqa: E402
    STAGE_SPECS,
    STAGE_OF_FAMILY,
    make_capability_probe,
    make_continual_bugfix_suite,
    make_heldout_qa_probe,
    rename_function_in_code,
    tasks_for_stages,
)
from nme.hybrid_nme import (  # noqa: E402
    GateDecision,
    edit_gate,
    paired_bootstrap_ci,
    promotion_gate,
)
from nme.hybrid_retention import (  # noqa: E402
    evaluate_retention,
    retention_fingerprint,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


# ---------------------------------------------------------------------------
# Shared experiment helpers
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a careful Python programmer. Reply with only the corrected Python "
    "function code in a single ```python code block. No explanation, no tests."
)


def _summarize_eval_rows(rows: list[dict], retention_loss: float = float("nan")) -> dict:
    if not rows:
        return {
            "n_tasks": 0,
            "task_pass_rate": 0.0,
            "mean_task_score": 0.0,
            "test_check_pass_rate": 0.0,
            "mean_tests_passed": 0.0,
            "mean_tests_total": 0.0,
            "retention_loss": float(retention_loss),
        }
    total_checks = sum(int(r["tests_total"]) for r in rows)
    passed_checks = sum(int(r["tests_passed"]) for r in rows)
    return {
        "n_tasks": int(len(rows)),
        "task_pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in rows])),
        "mean_task_score": float(np.mean([float(r["score"]) for r in rows])),
        "test_check_pass_rate": float(passed_checks / max(1, total_checks)),
        "mean_tests_passed": float(np.mean([r["tests_passed"] for r in rows])),
        "mean_tests_total": float(np.mean([r["tests_total"] for r in rows])),
        "retention_loss": float(retention_loss),
    }


def _hidden_test_names(hidden_tests: str) -> list[str]:
    names = re.findall(r"^def\s+(test_[A-Za-z0-9_]+)\s*\(", hidden_tests, flags=re.M)
    return list(names)


def _check_vector(rows: list[dict], tasks) -> list[float]:
    """Canonical per-hidden-test check vector aligned across policies.

    Hidden tests are fixed per task, but a policy that emits unparseable code
    can yield a pytest collection error with different JUnit case names/counts.
    Aligning to the canonical hidden-test names keeps paired bootstrap arrays
    element-for-element comparable (missing/failed checks count as 0).
    """
    by_task = {row["task_id"]: row for row in rows}
    out: list[float] = []
    for task in tasks:
        row = by_task.get(task.task_id, {})
        outcome_map = {
            str(name): bool(ok) for name, ok in (row.get("outcomes") or [])
        }
        for name in _hidden_test_names(task.hidden_tests):
            out.append(1.0 if outcome_map.get(name, False) else 0.0)
    return out


def _build_prompt(
    backbone: HybridLlmBackbone,
    task,
    *,
    retrieved: str | None = None,
    feedback: str | None = None,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": task.user_message(
                retrieved_example=retrieved, feedback=feedback
            ),
        },
    ]
    return backbone.format_prompt(messages)


def _generate_and_verify(
    backbone: HybridLlmBackbone,
    prompts: list[str],
    tasks,
    verifier: RealPytestVerifier,
    *,
    max_new_tokens: int,
    batch_size: int,
    stop_on_code_block: bool = True,
) -> tuple[list[dict], float, float]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    outputs = backbone.generate(
        prompts,
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        stop_on_code_block=bool(stop_on_code_block),
    )
    if isinstance(outputs, str):
        outputs = [outputs]
    gen_seconds = float(time.perf_counter() - t0)
    peak_vram = float(backbone.vram_report()["model_peak_gb"])
    rows = []
    for task, output in zip(tasks, outputs):
        code = extract_code_from_response(output, task.function_name)
        result = verifier.verify_task(code, task, hidden=True)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "passed": bool(result.passed),
                "score": float(result.score),
                "tests_passed": int(result.tests_passed),
                "tests_total": int(result.tests_total),
                "returncode": int(result.returncode),
                "timed_out": bool(result.timed_out),
                "outcomes": [[name, bool(ok)] for name, ok in result.outcomes],
                "code": code[:4000],
            }
        )
    return rows, gen_seconds, peak_vram


def _make_sft_pairs(backbone: HybridLlmBackbone, tasks) -> list[tuple[str, str]]:
    pairs = []
    for task in tasks:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.user_message()},
        ]
        target = f"```python\n{task.reference_code.strip()}\n```"
        pairs.append(backbone.format_sft_pair(messages, target))
    return pairs


def _save_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _paired_compare(
    base_rows: list[dict],
    cand_rows: list[dict],
    tasks,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    return {
        "test_check_pass_rate": paired_bootstrap_ci(
            _check_vector(base_rows, tasks),
            _check_vector(cand_rows, tasks),
            n_boot=n_boot, seed=seed,
        ),
        "task_pass_rate": paired_bootstrap_ci(
            [1.0 if r["passed"] else 0.0 for r in base_rows],
            [1.0 if r["passed"] else 0.0 for r in cand_rows],
            n_boot=n_boot, seed=seed + 1,
        ),
        "task_score": paired_bootstrap_ci(
            [float(r["score"]) for r in base_rows],
            [float(r["score"]) for r in cand_rows],
            n_boot=n_boot, seed=seed + 2,
        ),
    }


# ---------------------------------------------------------------------------
# Formatting / summaries
# ---------------------------------------------------------------------------
def _retention_summary(metrics: dict) -> dict:
    fp = retention_fingerprint(metrics)
    return {
        "capability_accuracy": fp["capability_accuracy"],
        "capability_error": fp["capability_error"],
        "capability_correct": fp["capability_correct"],
        "capability_total": fp["capability_total"],
        "capability_correct_nll": fp["capability_correct_nll"],
        "capability_margin": fp["capability_margin"],
        "replay_qa_loss": fp["replay_qa_loss"],
        "legacy_retention_loss": fp["legacy_retention_loss"],
        "heldout_qa_loss": fp["heldout_qa_loss"],
        "capability_by_domain": fp["capability_by_domain"],
    }


def _fmt_eval(prefix: str, summary: dict) -> str:
    cap = summary.get("capability_accuracy", float("nan"))
    nll = summary.get("capability_correct_nll", float("nan"))
    return (
        f"{prefix:34s} pass {summary['task_pass_rate']*100:5.1f}% "
        f"score {summary['mean_task_score']:.3f} "
        f"checks {summary['test_check_pass_rate']:.3f} "
        f"cap {cap*100:5.1f}% cap_nll {nll:.3f}"
    )


def _paired_eval_summary(rows: list[dict]) -> dict:
    summary = _summarize_eval_rows(rows)
    summary.pop("retention_loss", None)
    return summary


def _attach_retention(summary: dict, metrics: dict) -> None:
    summary.update(
        {
            "retention_loss": float(metrics["capability_error"]),
            "capability_accuracy": float(metrics["capability_accuracy"]),
            "capability_error": float(metrics["capability_error"]),
            "capability_correct_nll": float(metrics["capability_correct_nll"]),
            "capability_margin": float(metrics["capability_margin"]),
            "capability_correct": int(metrics["capability_correct"]),
            "capability_total": int(metrics["capability_total"]),
            "replay_qa_loss": float(metrics["replay_qa_loss"]),
            "legacy_retention_loss": float(metrics["legacy_retention_loss"]),
            "heldout_qa_loss": float(metrics["heldout_qa_loss"]),
        }
    )


# ---------------------------------------------------------------------------
# Evaluation / retention
# ---------------------------------------------------------------------------
def _evaluate_rows(backbone, tasks, verifier, args) -> tuple[list[dict], dict]:
    if not tasks:
        return [], _summarize_eval_rows([])
    prompts = [_build_prompt(backbone, t) for t in tasks]
    rows, gen_s, peak = _generate_and_verify(
        backbone,
        prompts,
        tasks,
        verifier,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    summary = _summarize_eval_rows(rows)
    summary["generation_seconds"] = float(gen_s)
    summary["peak_vram_gb"] = float(peak)
    return rows, summary


def _eval_locked(backbone, tasks, verifier, args, retention_ctx) -> dict:
    t0 = time.perf_counter()
    rows, summary = _evaluate_rows(backbone, tasks, verifier, args)
    metrics = evaluate_retention(
        backbone,
        retention_ctx["capability_items"],
        retention_ctx["replay_pairs"],
        retention_ctx["heldout_pairs"],
        max_length=512,
        batch_size=args.batch_size,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _attach_retention(summary, metrics)
    summary["wall_seconds"] = float(time.perf_counter() - t0)
    return {"rows": rows, "summary": summary, "_retention_full": metrics}


def _measure_retention(backbone, retention_ctx, args) -> dict:
    metrics = evaluate_retention(
        backbone,
        retention_ctx["capability_items"],
        retention_ctx["replay_pairs"],
        retention_ctx["heldout_pairs"],
        max_length=512,
        batch_size=args.batch_size,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


# ---------------------------------------------------------------------------
# Warm memory retrieval + visible-pytest verification (sleep-distillation data)
# ---------------------------------------------------------------------------
def _seed_memory(train_tasks) -> dict[str, tuple[object, str]]:
    memory: dict[str, tuple[object, str]] = {}
    for task in train_tasks:
        if task.family not in memory:
            memory[task.family] = (task, task.reference_code)
    return memory


def _retrieval_example_text(entry, target_task) -> str:
    source_task, code = entry
    buggy = rename_function_in_code(
        source_task.buggy_code, source_task.function_name, target_task.function_name
    )
    fixed = rename_function_in_code(
        str(code), source_task.function_name, target_task.function_name
    )
    return (
        f"Buggy:\n```python\n{buggy.strip()}\n```\n"
        f"Fixed:\n```python\n{fixed.strip()}\n```"
    )


def _verified_pair(backbone, task, code: str) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.user_message()},
    ]
    target = f"```python\n{code.strip()}\n```"
    return backbone.format_sft_pair(messages, target)


def _stage_tune_examples(
    verified_by_stage: dict[int, list[tuple[str, str]]],
    stage: int,
    qa_replay_pairs: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Sleep-distillation data for one stream stage.

    Task pairs are the *current* stage's visible-pytest-verified solutions.
    Retention replay combines the audited QA replay bank with verified code
    solutions from all previous stages, so distillation focuses on the new
    coding family while explicitly rehearsing earlier families and general
    QA capability.  The current stage's pairs are never duplicated into the
    replay term.
    """
    task_pairs = list(verified_by_stage.get(stage, []))
    old_code_pairs = [
        pair
        for s in sorted(verified_by_stage)
        if s < stage
        for pair in verified_by_stage[s]
    ]
    return task_pairs, list(qa_replay_pairs) + old_code_pairs


def _solve_tasks_retrieval_retry(
    backbone,
    tasks,
    memory: dict[str, tuple[object, str]],
    verifier: RealPytestVerifier,
    *,
    args,
    update_memory: bool = True,
) -> tuple[list[dict], float, float]:
    """Solve tasks with warm-memory retrieval + visible-pytest retry.

    Returns per-task records (visible/hidden results, attempts, final code),
    total generation seconds, and peak VRAM.  Distillation data is only the
    final code of tasks whose code passed the real *visible* pytest suite.
    """
    max_attempts = 1 + int(args.retry_attempts)
    state = [
        {
            "task": task,
            "attempts": 0,
            "feedback": None,
            "code": "",
            "done": False,
            "visible_passed": False,
            "hidden_passed": False,
            "hidden_score": 0.0,
            "tests_passed": 0,
            "tests_total": 0,
        }
        for task in tasks
    ]
    total_gen_s = 0.0
    peak = 0.0
    for _round in range(max_attempts):
        pending = [s for s in state if not s["done"]]
        if not pending:
            break
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        prompts = []
        for s in pending:
            task = s["task"]
            entry = memory.get(task.family)
            retrieved = _retrieval_example_text(entry, task) if entry is not None else None
            prompts.append(
                _build_prompt(backbone, task, retrieved=retrieved, feedback=s["feedback"])
            )
        t_gen = time.perf_counter()
        outputs = backbone.generate(
            prompts,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            stop_on_code_block=True,
        )
        total_gen_s += float(time.perf_counter() - t_gen)
        if torch.cuda.is_available():
            peak = max(peak, float(backbone.vram_report()["model_peak_gb"]))
        if isinstance(outputs, str):
            outputs = [outputs]
        for s, output in zip(pending, outputs):
            task = s["task"]
            code = extract_code_from_response(output, task.function_name)
            s["attempts"] += 1
            s["code"] = code
            vis = verifier.verify_task(code, task, hidden=False)
            if vis.passed:
                s["done"] = True
                s["visible_passed"] = True
                if update_memory:
                    memory[task.family] = (task, code)
            elif s["attempts"] >= max_attempts:
                s["done"] = True
                s["visible_passed"] = False
            else:
                s["feedback"] = vis.output[-900:]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    records: list[dict] = []
    for s in state:
        task = s["task"]
        hidden = verifier.verify_task(s["code"], task, hidden=True)
        record = {
            "task_id": task.task_id,
            "family": task.family,
            "stage": int(task.stage),
            "attempts": int(s["attempts"]),
            "visible_passed": bool(s["visible_passed"]),
            "passed": bool(hidden.passed),
            "score": float(hidden.score),
            "tests_passed": int(hidden.tests_passed),
            "tests_total": int(hidden.tests_total),
            "returncode": int(hidden.returncode),
            "timed_out": bool(hidden.timed_out),
            "outcomes": [[name, bool(ok)] for name, ok in hidden.outcomes],
            "code": s["code"][:4000],
        }
        records.append(record)
    return records, float(total_gen_s), float(peak)


# ---------------------------------------------------------------------------
# Backward transfer / forgetting
# ---------------------------------------------------------------------------
def _rows_metric(rows: list[dict], stage: int) -> dict[str, float]:
    subset = [r for r in rows if STAGE_OF_FAMILY.get(r["family"], -1) == int(stage)]
    if not subset:
        return {"n_tasks": 0, "pass": 0.0, "score": 0.0, "checks": 0.0}
    total_checks = sum(int(r["tests_total"]) for r in subset)
    passed_checks = sum(int(r["tests_passed"]) for r in subset)
    return {
        "n_tasks": int(len(subset)),
        "pass": float(np.mean([1.0 if r["passed"] else 0.0 for r in subset])),
        "score": float(np.mean([float(r["score"]) for r in subset])),
        "checks": float(passed_checks / max(1, total_checks)),
    }


def backward_transfer_metrics(stage_rows: dict[int, list[dict]]) -> dict:
    """Compute final-time backward transfer and forgetting per stage/family.

    ``stage_rows[t]`` is the cumulative locked evaluation after stage ``t``
    (contains rows for every stage i <= t).  Backward transfer for stage i is
    R[T][i] - R[i][i]; forgetting is max_{t in [i..T]} R[t][i] - R[T][i].
    """
    if not stage_rows:
        return {"stages": {}, "mean_bwt": {}, "mean_forgetting": {}}
    ordered = sorted(int(s) for s in stage_rows)
    final = ordered[-1]
    per_stage: dict[str, dict] = {}
    bwt_values: dict[str, list[float]] = {"pass": [], "score": [], "checks": []}
    forget_values: dict[str, list[float]] = {"pass": [], "score": [], "checks": []}
    for i in ordered:
        trajectory = {
            t: _rows_metric(stage_rows[t], i) for t in ordered if t >= i
        }
        after_learning = trajectory[i]
        final_metrics = trajectory[final]
        peak = {
            metric: max(trajectory[t][metric] for t in trajectory)
            for metric in ("pass", "score", "checks")
        }
        bwt = {
            metric: float(final_metrics[metric] - after_learning[metric])
            for metric in ("pass", "score", "checks")
        }
        forgetting = {
            metric: float(peak[metric] - final_metrics[metric])
            for metric in ("pass", "score", "checks")
        }
        if i != final:
            for metric in bwt_values:
                bwt_values[metric].append(bwt[metric])
                forget_values[metric].append(forgetting[metric])
        per_stage[str(i)] = {
            "tasks": int(after_learning["n_tasks"]),
            "after_learning": {k: (float(v) if k != "n_tasks" else int(v)) for k, v in after_learning.items()},
            "final": {k: (float(v) if k != "n_tasks" else int(v)) for k, v in final_metrics.items()},
            "peak": peak,
            "bwt": bwt,
            "forgetting": forgetting,
            "trajectory": {str(t): trajectory[t] for t in trajectory},
        }
    mean_bwt = {
        metric: float(np.mean(vals)) if vals else 0.0
        for metric, vals in bwt_values.items()
    }
    mean_forgetting = {
        metric: float(np.mean(vals)) if vals else 0.0
        for metric, vals in forget_values.items()
    }
    return {
        "stages": per_stage,
        "mean_bwt": mean_bwt,
        "mean_forgetting": mean_forgetting,
        "note": "BWT = final - after_learning per locked stage; forgetting = peak - final; earlier stages only averaged.",
    }


def _rows_for_tasks(rows: list[dict], tasks) -> list[dict]:
    by_id = {r["task_id"]: r for r in rows}
    return [by_id[t.task_id] for t in tasks]


def _train_report(tune_res: dict) -> dict:
    return {
        "steps": int(tune_res["steps"]),
        "n_params": int(tune_res["n_params"]),
        "task_loss_before": float(tune_res["task_loss_before"]),
        "task_loss_after": float(tune_res["task_loss_after"]),
        "retention_loss_before": float(tune_res["retention_loss_before"]),
        "retention_loss_after": float(tune_res["retention_loss_after"]),
        "loss_history": [float(x) for x in tune_res.get("loss_history", [])],
        "seconds": float(tune_res["seconds"]),
        "peak_vram_gb": float(tune_res["peak_vram_gb"]),
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _gate_stats(stats: dict) -> dict:
    return _jsonable(dict(stats))


def _edit_gate_stage_split(
    active_dev_rows,
    dev_rows,
    seen_dev_tasks,
    new_dev_tasks,
    active_ret: dict,
    candidate_ret: dict,
    args,
    *,
    seed: int,
) -> GateDecision:
    """Stage-wise edit gate for a tune candidate.

    A tune must strictly improve hidden pytest checks on the *current* stage's
    dev tasks (the new tasks just added to the gate set) while being
    non-inferior (within ``old_stage_margin``) on all previously seen stages,
    and must respect the audited capability retention guards.  Previously seen
    stages are often saturated, so requiring strict improvement pooled over
    them would reject every edit on a tie; separating new-stage improvement
    from old-stage non-inferiority keeps both statistical claims explicit.
    """
    new_ids = {t.task_id for t in new_dev_tasks}
    old_dev_tasks = [t for t in seen_dev_tasks if t.task_id not in new_ids]
    cur_new = _check_vector(active_dev_rows, new_dev_tasks)
    cand_new = _check_vector(dev_rows, new_dev_tasks)
    new_dec = edit_gate(
        cur_new,
        cand_new,
        mode="strict",
        margin=args.edit_margin,
        n_boot=args.bootstrap_samples,
        seed=seed,
        current_retention=active_ret["capability_error"],
        candidate_retention=candidate_ret["capability_error"],
        retention_tolerance=args.retention_tolerance,
        current_retention_nll=active_ret["capability_correct_nll"],
        candidate_retention_nll=candidate_ret["capability_correct_nll"],
        retention_nll_tolerance=args.retention_nll_tolerance,
    )
    if old_dev_tasks:
        cur_old = _check_vector(active_dev_rows, old_dev_tasks)
        cand_old = _check_vector(dev_rows, old_dev_tasks)
        old_dec = edit_gate(
            cur_old,
            cand_old,
            mode="non_inferior",
            margin=args.old_stage_margin,
            n_boot=args.bootstrap_samples,
            seed=seed + 1,
        )
    else:
        old_dec = GateDecision(
            True,
            "no_previous_stage_tasks",
            {"n": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        )
    accepted = bool(new_dec.accepted and old_dec.accepted)
    if accepted:
        reason = "stage_improvement_and_old_non_inferior"
    elif not new_dec.accepted:
        reason = f"new_stage:{new_dec.reason}"
    else:
        reason = f"old_stage:{old_dec.reason}"
    cur_all = _check_vector(active_dev_rows, seen_dev_tasks)
    cand_all = _check_vector(dev_rows, seen_dev_tasks)
    overall = paired_bootstrap_ci(
        cur_all, cand_all, n_boot=args.bootstrap_samples, seed=seed + 2
    )
    stats: dict = {
        "mean_delta": float(overall["mean_delta"]),
        "ci_low": float(overall["ci_low"]),
        "ci_high": float(overall["ci_high"]),
        "n": int(overall["n"]),
        "new_stage": {
            "accepted": bool(new_dec.accepted),
            "reason": new_dec.reason,
            "n_tasks": int(len(new_dev_tasks)),
            "n_checks": int(len(cur_new)),
            **new_dec.stats,
        },
        "previous_stages": {
            "accepted": bool(old_dec.accepted),
            "reason": old_dec.reason,
            "n_tasks": int(len(old_dev_tasks)),
            "n_checks": int(len(cur_old)) if old_dev_tasks else 0,
            **old_dec.stats,
        },
    }
    for key in ("retention_delta", "retention_nll_delta"):
        if key in new_dec.stats:
            stats[key] = new_dec.stats[key]
    return GateDecision(accepted, reason, stats)


def _gate_candidate(
    backbone,
    seen_dev_tasks,
    seen_prob_tasks,
    active_dev_rows,
    active_prob_rows,
    active_ret: dict,
    candidate_ret: dict,
    verifier: RealPytestVerifier,
    args,
    *,
    mode: str,
    seed: int,
    new_dev_tasks=None,
) -> dict:
    """Evaluate a candidate on seen dev/probation hidden checks and gate it."""
    dev_rows, dev_summary = _evaluate_rows(backbone, seen_dev_tasks, verifier, args)
    cur_dev = _check_vector(active_dev_rows, seen_dev_tasks)
    cand_dev = _check_vector(dev_rows, seen_dev_tasks)
    if mode == "strict" and new_dev_tasks:
        decision = _edit_gate_stage_split(
            active_dev_rows,
            dev_rows,
            seen_dev_tasks,
            new_dev_tasks,
            active_ret,
            candidate_ret,
            args,
            seed=seed,
        )
    else:
        decision = edit_gate(
            cur_dev,
            cand_dev,
            mode=mode,
            margin=args.edit_margin,
            n_boot=args.bootstrap_samples,
            seed=seed,
            current_retention=active_ret["capability_error"],
            candidate_retention=candidate_ret["capability_error"],
            retention_tolerance=args.retention_tolerance,
            current_retention_nll=active_ret["capability_correct_nll"],
            candidate_retention_nll=candidate_ret["capability_correct_nll"],
            retention_nll_tolerance=args.retention_nll_tolerance,
        )
    promo_info = None
    prob_rows = None
    prob_summary = None
    if decision.accepted:
        prob_rows, prob_summary = _evaluate_rows(
            backbone, seen_prob_tasks, verifier, args
        )
        cur_all = cur_dev + _check_vector(active_prob_rows, seen_prob_tasks)
        cand_all = cand_dev + _check_vector(prob_rows, seen_prob_tasks)
        promo = promotion_gate(
            cur_all,
            cand_all,
            margin=args.promotion_margin,
            n_boot=args.bootstrap_samples,
            seed=seed + 4000,
            current_retention=active_ret["capability_error"],
            candidate_retention=candidate_ret["capability_error"],
            retention_tolerance=args.retention_tolerance,
            current_retention_nll=active_ret["capability_correct_nll"],
            candidate_retention_nll=candidate_ret["capability_correct_nll"],
            retention_nll_tolerance=args.retention_nll_tolerance,
        )
        promo_info = {
            "accepted": bool(promo.accepted),
            "reason": promo.reason,
            "stats": _gate_stats(promo.stats),
        }
    accepted = bool(
        decision.accepted and (promo_info is None or promo_info["accepted"])
    )
    return {
        "edit_gate": {
            "accepted": bool(decision.accepted),
            "reason": decision.reason,
            "stats": _gate_stats(decision.stats),
        },
        "promotion": promo_info,
        "accepted": accepted,
        "dev_rows": dev_rows,
        "dev_summary": dev_summary,
        "prob_rows": prob_rows,
        "prob_summary": prob_summary,
    }


def _candidate_row_summary(gated: dict) -> dict:
    return {
        "dev_mean_score": float(gated["dev_summary"]["mean_task_score"]),
        "dev_pass_rate": float(gated["dev_summary"]["task_pass_rate"]),
        "dev_check_rate": float(gated["dev_summary"]["test_check_pass_rate"]),
        "probation_mean_score": (
            float(gated["prob_summary"]["mean_task_score"])
            if gated.get("prob_summary") is not None else None
        ),
        "candidate_generation_seconds": float(
            gated["dev_summary"].get("generation_seconds", 0.0)
            + (gated["prob_summary"].get("generation_seconds", 0.0) if gated.get("prob_summary") else 0.0)
        ),
        "promotion_checked": bool(gated.get("promotion") is not None),
    }


# ---------------------------------------------------------------------------
# Static baselines
# ---------------------------------------------------------------------------
def run_static_sequential(
    backbone,
    suite,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
) -> tuple[list[dict], dict[int, list[dict]], dict]:
    backbone.load_adapter_state(v0, activate_name="v0")
    if backbone.rank < int(args.max_rank):
        backbone.grow_rank(int(args.max_rank) - backbone.rank, seed=args.seed + 7)
    history: list[dict] = []
    stage_rows: dict[int, list[dict]] = {}
    last_eval: dict = {}
    for stage in stage_ids:
        stage_t0 = time.perf_counter()
        gold_tasks = tasks_for_stages(suite["train"], [stage])
        pairs = _make_sft_pairs(backbone, gold_tasks)
        train_res = backbone.tune(
            pairs,
            steps=int(args.tune_steps),
            lr=float(args.lr),
            batch_size=1,
            retention_examples=None,
            retention_weight=0.0,
            anchor_state=None,
            anchor_weight=0.0,
            weight_decay=float(args.weight_decay),
            max_length=int(args.max_seq_len),
            seed=args.seed + stage * 101 + 11,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        train_report = _train_report(train_res)
        seen_locked = tasks_for_stages(suite["locked"], stage_ids[: stage_ids.index(stage) + 1])
        ev = _eval_locked(backbone, seen_locked, verifier, args, retention_ctx)
        ev.pop("_retention_full", None)
        stage_rows[stage] = ev["rows"]
        last_eval = ev
        history.append(
            {
                "stage": int(stage),
                "stage_name": STAGE_SPECS[stage][0],
                "rank": int(backbone.rank),
                "train": train_report,
                "locked": {"summary": ev["summary"], "rows": ev["rows"]},
                "seconds": float(time.perf_counter() - stage_t0),
            }
        )
        print(
            _fmt_eval(f"static_sequential stage {stage}", ev["summary"])
            + f" train_loss {train_report['task_loss_before']:.3f}->{train_report['task_loss_after']:.3f}",
            flush=True,
        )
    return history, stage_rows, last_eval


def run_static_joint(
    backbone,
    suite,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
) -> dict:
    backbone.load_adapter_state(v0, activate_name="v0")
    if backbone.rank < int(args.max_rank):
        backbone.grow_rank(int(args.max_rank) - backbone.rank, seed=args.seed + 9)
    gold_tasks = tasks_for_stages(suite["train"], stage_ids)
    pairs = _make_sft_pairs(backbone, gold_tasks)
    train_res = backbone.tune(
        pairs,
        steps=int(args.static_joint_steps),
        lr=float(args.lr),
        batch_size=1,
        retention_examples=None,
        retention_weight=0.0,
        anchor_state=None,
        anchor_weight=0.0,
        weight_decay=float(args.weight_decay),
        max_length=int(args.max_seq_len),
        seed=args.seed + 13,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    locked_tasks = tasks_for_stages(suite["locked"], stage_ids)
    ev = _eval_locked(backbone, locked_tasks, verifier, args, retention_ctx)
    ev["training"] = _train_report(train_res)
    ev["training"]["rank"] = int(backbone.rank)
    print(_fmt_eval("static_joint final", ev["summary"]), flush=True)
    return ev


# ---------------------------------------------------------------------------
# NME sleep-distillation continual stream
# ---------------------------------------------------------------------------
def run_nme_stream(
    backbone,
    suite,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
    base_ret: dict,
    out_path: Path,
    payload: dict,
) -> dict:
    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    active_name = "v0"
    active_dev_rows: list[dict] = []
    active_prob_rows: list[dict] = []
    seen_dev_tasks: list = []
    seen_prob_tasks: list = []
    active_ret = base_ret
    memory = _seed_memory(suite["train"])
    all_verified_pairs: list[tuple[str, str]] = []
    verified_pairs_by_stage: dict[int, list[tuple[str, str]]] = {}
    all_verified_records: list[dict] = []
    stage_rows: dict[int, list[dict]] = {}
    history: list[dict] = []
    promotions = 0
    promotion_attempts = 0
    promotion_rollbacks = 0
    edit_rejections = 0
    grown_flag = False
    pruned_flag = False
    last_eval: dict = {}
    depth_counter = 0

    def register_snapshot(name: str, metadata: dict | None = None):
        state = backbone.snapshot_adapter(name=name, metadata=metadata)
        backbone.register_adapter(name, state)
        return state

    for stage in stage_ids:
        stage_t0 = time.perf_counter()
        stage_history: dict = {
            "stage": int(stage),
            "stage_name": STAGE_SPECS[stage][0],
            "families": list(STAGE_SPECS[stage][1]),
            "edits": [],
        }
        # Extend the active baseline with the newly seen stage's dev/probation tasks.
        new_dev = tasks_for_stages(suite["dev"], [stage])
        new_prob = tasks_for_stages(suite["probation"], [stage])
        seen_dev_tasks.extend(new_dev)
        seen_prob_tasks.extend(new_prob)
        dev_base_rows, _ = _evaluate_rows(backbone, new_dev, verifier, args)
        prob_base_rows, _ = _evaluate_rows(backbone, new_prob, verifier, args)
        active_dev_rows.extend(dev_base_rows)
        active_prob_rows.extend(prob_base_rows)
        stage_history["active_before"] = {
            "dev_rows": len(active_dev_rows),
            "prob_rows": len(active_prob_rows),
            "active_adapter": active_name,
            "rank": int(backbone.rank),
            "retention": _retention_summary(active_ret),
        }

        # 1) Daily loop: solve this stage's stream tasks with retrieval/retry + real
        #    visible pytest; verified solutions become sleep-distillation targets.
        stage_stream = tasks_for_stages(suite["train"], [stage])
        solve_records, solve_gen_s, solve_peak = _solve_tasks_retrieval_retry(
            backbone,
            stage_stream,
            memory,
            verifier,
            args=args,
            update_memory=True,
        )
        verified_here = [r for r in solve_records if r["visible_passed"]]
        task_by_id = {t.task_id: t for t in stage_stream}
        stage_pairs: list[tuple[str, str]] = []
        for rec in verified_here:
            task = task_by_id[rec["task_id"]]
            stage_pairs.append(_verified_pair(backbone, task, rec["code"]))
        verified_pairs_by_stage[stage] = stage_pairs
        all_verified_pairs.extend(stage_pairs)
        all_verified_records.extend(solve_records)
        stage_history["sleep_solve"] = {
            "n_stream_tasks": int(len(stage_stream)),
            "n_visible_verified": int(len(verified_here)),
            "visible_verify_rate": float(len(verified_here) / max(1, len(stage_stream))),
            "hidden_summary": _paired_eval_summary(solve_records),
            "mean_attempts": float(np.mean([r["attempts"] for r in solve_records])) if solve_records else 0.0,
            "generation_seconds": float(solve_gen_s),
            "peak_vram_gb": float(solve_peak),
            "awareness_of_hidden_used_for_training": False,
            "records": solve_records,
        }
        print(
            f"\n=== NME stage {stage} ({STAGE_SPECS[stage][0]}) === solve verified "
            f"{len(verified_here)}/{len(stage_stream)} "
            f"(hidden pass {stage_history['sleep_solve']['hidden_summary']['task_pass_rate']*100:.0f}%, {solve_gen_s:.1f}s)",
            flush=True,
        )

        # 2) Tune edit (sleep distillation on this stage's verified solutions,
        #    with prior-stage verified code + audited QA replay), retry once after
        #    rejection; stage-wise strict real-verifier edit gate + promotion gate.
        tune_promoted = False
        grew_this_stage = False
        task_pairs, tune_replay_pairs = _stage_tune_examples(
            verified_pairs_by_stage, stage, retention_ctx["replay_pairs"]
        )
        if task_pairs:
            for attempt in range(2):
                depth_counter += 1
                before_name = f"before_s{stage}_tune{attempt}"
                before = register_snapshot(before_name, {"stage": stage, "action": "tune"})
                entry: dict = {
                    "stage": int(stage),
                    "action": "tune",
                    "attempt": int(attempt),
                    "rank_before": int(backbone.rank),
                    "n_task_pairs_current": int(len(task_pairs)),
                    "n_verified_pairs_total": int(len(all_verified_pairs)),
                    "n_retention_code_pairs": int(
                        len(tune_replay_pairs) - len(retention_ctx["replay_pairs"])
                    ),
                    "n_retention_pairs_total": int(len(tune_replay_pairs)),
                    "active_before": active_name,
                }
                t_edit = time.perf_counter()
                tune_res = backbone.tune(
                    task_pairs,
                    steps=int(args.tune_steps),
                    lr=float(args.lr),
                    batch_size=1,
                    retention_examples=tune_replay_pairs,
                    retention_weight=float(args.replay_weight),
                    anchor_state=before,
                    anchor_weight=float(args.anchor_weight),
                    weight_decay=float(args.weight_decay),
                    max_length=int(args.max_seq_len),
                    seed=args.seed + stage * 101 + attempt * 17 + 1,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                entry["train"] = _train_report(tune_res)
                cand_ret = _measure_retention(backbone, retention_ctx, args)
                entry["candidate_retention"] = _retention_summary(cand_ret)
                gated = _gate_candidate(
                    backbone,
                    seen_dev_tasks,
                    seen_prob_tasks,
                    active_dev_rows,
                    active_prob_rows,
                    active_ret,
                    cand_ret,
                    verifier,
                    args,
                    mode="strict",
                    seed=args.seed + 1000 + stage * 50 + attempt,
                    new_dev_tasks=new_dev,
                )
                entry.update(_candidate_row_summary(gated))
                entry["edit_gate"] = gated["edit_gate"]
                entry["promotion"] = gated["promotion"]
                entry["dev_tasks_seen"] = int(len(seen_dev_tasks))
                entry["probation_tasks_seen"] = int(len(seen_prob_tasks))
                entry["accepted"] = bool(gated["accepted"])
                if gated["edit_gate"]["accepted"]:
                    promotion_attempts += 1
                    if gated["accepted"]:
                        promotions += 1
                        promoted_name = f"v_s{stage}_tune{attempt + 1}"
                        backbone.register_adapter(promoted_name)
                        backbone.active_adapter_name = promoted_name
                        active_name = promoted_name
                        active_dev_rows = gated["dev_rows"]
                        active_prob_rows = gated["prob_rows"]
                        active_ret = cand_ret
                        tune_promoted = True
                        entry["active_after"] = active_name
                    else:
                        promotion_rollbacks += 1
                        backbone.load_adapter_state(before, activate_name=active_name)
                else:
                    edit_rejections += 1
                    backbone.load_adapter_state(before, activate_name=active_name)
                entry["rank_after"] = int(backbone.rank)
                entry["seconds"] = float(time.perf_counter() - t_edit)
                stage_history["edits"].append(entry)
                history.append(entry)
                gate_stats = gated["edit_gate"]["stats"]
                new_stats = gate_stats.get("new_stage", {})
                old_stats = gate_stats.get("previous_stages", {})
                print(
                    f"  tune[{attempt}] accepted={entry['accepted']} "
                    f"edit={entry['edit_gate']['reason']} "
                    f"promo={(entry['promotion'] or {}).get('reason')} "
                    f"new {new_stats.get('mean_delta', 0):+.3f}"
                    f"[{new_stats.get('ci_low', 0):+.3f},{new_stats.get('ci_high', 0):+.3f}] "
                    f"old {old_stats.get('mean_delta', 0):+.3f}"
                    f"[{old_stats.get('ci_low', 0):+.3f},{old_stats.get('ci_high', 0):+.3f}] "
                    f"cap {(cand_ret['capability_correct'])}/{cand_ret['capability_total']} "
                    f"rank={backbone.rank} [{entry['seconds']:.1f}s]",
                    flush=True,
                )
                payload["nme_stream_partial"] = {"history": history}
                _save_summary(out_path, payload)
                if gated["accepted"]:
                    break
        else:
            entry = {
                "stage": int(stage),
                "action": "tune",
                "attempt": 0,
                "accepted": False,
                "gate_reason": "no_verified_solutions",
                "edit_gate": {"accepted": False, "reason": "no_verified_solutions", "stats": {}},
                "promotion": None,
            }
            stage_history["edits"].append(entry)
            history.append(entry)
            print("  tune skipped: no verified solutions", flush=True)

        # 3) Function-preserving rank growth after an accepted tune, if capacity remains.
        if tune_promoted and not grown_flag and int(backbone.rank) < int(args.max_rank):
            depth_counter += 1
            before_name = f"before_s{stage}_grow"
            before = register_snapshot(before_name, {"stage": stage, "action": "grow_rank"})
            entry = {
                "stage": int(stage),
                "action": "grow_rank",
                "rank_before": int(backbone.rank),
                "active_before": active_name,
            }
            t_edit = time.perf_counter()
            added = backbone.grow_rank(
                int(args.max_rank) - int(backbone.rank),
                seed=args.seed + stage * 31 + 5,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            entry["added_rank"] = int(added)
            cand_ret = _measure_retention(backbone, retention_ctx, args)
            entry["candidate_retention"] = _retention_summary(cand_ret)
            gated = _gate_candidate(
                backbone,
                seen_dev_tasks,
                seen_prob_tasks,
                active_dev_rows,
                active_prob_rows,
                active_ret,
                cand_ret,
                verifier,
                args,
                mode="non_inferior",
                seed=args.seed + 2000 + stage * 50,
            )
            entry.update(_candidate_row_summary(gated))
            entry["edit_gate"] = gated["edit_gate"]
            entry["promotion"] = gated["promotion"]
            entry["accepted"] = bool(gated["accepted"])
            if gated["edit_gate"]["accepted"]:
                promotion_attempts += 1
                if gated["accepted"]:
                    promotions += 1
                    promoted_name = f"v_s{stage}_grow"
                    backbone.register_adapter(promoted_name)
                    backbone.active_adapter_name = promoted_name
                    active_name = promoted_name
                    active_dev_rows = gated["dev_rows"]
                    active_prob_rows = gated["prob_rows"]
                    active_ret = cand_ret
                    grown_flag = True
                    grew_this_stage = True
                    entry["active_after"] = active_name
                else:
                    promotion_rollbacks += 1
                    backbone.load_adapter_state(before, activate_name=active_name)
            else:
                edit_rejections += 1
                backbone.load_adapter_state(before, activate_name=active_name)
            entry["rank_after"] = int(backbone.rank)
            entry["seconds"] = float(time.perf_counter() - t_edit)
            stage_history["edits"].append(entry)
            history.append(entry)
            print(
                f"  grow_rank +{entry['added_rank']} accepted={entry['accepted']} "
                f"edit={entry['edit_gate']['reason']} promo={(entry['promotion'] or {}).get('reason')} "
                f"rank={backbone.rank} [{entry['seconds']:.1f}s]",
                flush=True,
            )
            payload["nme_stream_partial"] = {"history": history}
            _save_summary(out_path, payload)

        # 4) Sleep consolidation (prune_rank) at the end of the stream: try
        #    dropping the least-important rank component from any non-trivial
        #    active adapter, gated on non-inferiority with rollback.
        if (
            stage == stage_ids[-1]
            and active_name != "v0"
            and not pruned_flag
            and int(backbone.rank) > int(args.min_rank)
        ):
            depth_counter += 1
            before_name = f"before_s{stage}_prune"
            before = register_snapshot(before_name, {"stage": stage, "action": "prune_rank"})
            entry = {
                "stage": int(stage),
                "action": "prune_rank",
                "rank_before": int(backbone.rank),
                "active_before": active_name,
            }
            t_edit = time.perf_counter()
            dropped = backbone.prune_rank(1, min_rank=int(args.min_rank))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            entry["dropped_rank"] = int(dropped)
            cand_ret = _measure_retention(backbone, retention_ctx, args)
            entry["candidate_retention"] = _retention_summary(cand_ret)
            gated = _gate_candidate(
                backbone,
                seen_dev_tasks,
                seen_prob_tasks,
                active_dev_rows,
                active_prob_rows,
                active_ret,
                cand_ret,
                verifier,
                args,
                mode="non_inferior",
                seed=args.seed + 3000 + stage * 50,
            )
            entry.update(_candidate_row_summary(gated))
            entry["edit_gate"] = gated["edit_gate"]
            entry["promotion"] = gated["promotion"]
            entry["accepted"] = bool(gated["accepted"])
            if gated["edit_gate"]["accepted"]:
                promotion_attempts += 1
                if gated["accepted"]:
                    promotions += 1
                    promoted_name = f"v_s{stage}_prune"
                    backbone.register_adapter(promoted_name)
                    backbone.active_adapter_name = promoted_name
                    active_name = promoted_name
                    active_dev_rows = gated["dev_rows"]
                    active_prob_rows = gated["prob_rows"]
                    active_ret = cand_ret
                    pruned_flag = True
                    entry["active_after"] = active_name
                else:
                    promotion_rollbacks += 1
                    backbone.load_adapter_state(before, activate_name=active_name)
            else:
                edit_rejections += 1
                backbone.load_adapter_state(before, activate_name=active_name)
            entry["rank_after"] = int(backbone.rank)
            entry["seconds"] = float(time.perf_counter() - t_edit)
            stage_history["edits"].append(entry)
            history.append(entry)
            print(
                f"  prune_rank -{entry['dropped_rank']} accepted={entry['accepted']} "
                f"edit={entry['edit_gate']['reason']} promo={(entry['promotion'] or {}).get('reason')} "
                f"rank={backbone.rank} [{entry['seconds']:.1f}s]",
                flush=True,
            )
            payload["nme_stream_partial"] = {"history": history}
            _save_summary(out_path, payload)

        # 5) Cumulative zero-shot evaluation on all locked stages seen so far.
        seen_locked = tasks_for_stages(suite["locked"], stage_ids[: stage_ids.index(stage) + 1])
        ev = _eval_locked(backbone, seen_locked, verifier, args, retention_ctx)
        ev.pop("_retention_full", None)
        stage_rows[stage] = ev["rows"]
        last_eval = ev
        stage_history["rank_after"] = int(backbone.rank)
        stage_history["active_after"] = active_name
        stage_history["locked"] = {"summary": ev["summary"], "rows": ev["rows"]}
        stage_history["seconds"] = float(time.perf_counter() - stage_t0)
        stage_history["retention"] = _retention_summary(active_ret)
        history_stage_summary = {
            "stage": int(stage),
            "stage_name": STAGE_SPECS[stage][0],
            "rank_after": int(backbone.rank),
            "active_after": active_name,
            "summary": ev["summary"],
        }
        payload.setdefault("nme_sleep_distill", {}).setdefault("stage_history", []).append(stage_history)
        payload["nme_sleep_distill"]["summary"] = ev["summary"]
        payload["nme_sleep_distill"]["rows"] = ev["rows"]
        payload["nme_stream_partial"] = {"history": history}
        _save_summary(out_path, payload)
        print(_fmt_eval(f"NME stage {stage} cumulative locked", ev["summary"]), flush=True)

    final_state = backbone.snapshot_adapter(name=f"nme_final_{active_name}")
    backbone.adapter_bank["nme_final"] = final_state
    backbone.save_adapter(final_state, out_path.parent / "adapter_nme_continual_final.pt")
    backbone.save_adapter(v0, out_path.parent / "adapter_v0.pt")
    return {
        "rows": last_eval["rows"],
        "summary": last_eval["summary"],
        "stage_history": payload.get("nme_sleep_distill", {}).get("stage_history", []),
        "history": history,
        "stage_rows": stage_rows,
        "final_active_adapter": active_name,
        "final_rank": int(final_state.rank),
        "final_adapter_params": int(final_state.n_params()),
        "promotions": int(promotions),
        "promotion_attempts": int(promotion_attempts),
        "promotion_rollbacks": int(promotion_rollbacks),
        "edit_rejections": int(edit_rejections),
        "promotion_survival_rate": float(promotions / max(1, promotion_attempts)),
        "rolled_back_to_v0": bool(active_name == "v0"),
        "grown": bool(grown_flag),
        "pruned": bool(pruned_flag),
        "verified_solutions_total": int(len(all_verified_pairs)),
        "verified_records_total": int(len(all_verified_records)),
    }


def _retention_entry(metrics: dict) -> dict:
    entry = _retention_summary(metrics)
    if "mc_records" in metrics:
        entry["mc_records"] = metrics["mc_records"]
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=2)
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=176)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stage-limit", type=int, default=4)
    parser.add_argument("--tune-steps", type=int, default=8)
    parser.add_argument("--static-joint-steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--replay-weight", type=float, default=0.2)
    parser.add_argument("--anchor-weight", type=float, default=0.01)
    parser.add_argument("--retention-tolerance", type=float, default=0.0625)
    parser.add_argument("--retention-nll-tolerance", type=float, default=0.15)
    parser.add_argument("--edit-margin", type=float, default=0.05)
    parser.add_argument("--old-stage-margin", type=float, default=0.15)
    parser.add_argument("--promotion-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "hybrid_continual" / "qwen25_coder_14b" / "summary.json",
    )
    args = parser.parse_args()
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target_modules = tuple(
        name.strip() for name in str(args.target_modules).split(",") if name.strip()
    )
    if not target_modules:
        raise ValueError("--target-modules must name at least one module")
    stage_limit = max(1, min(int(args.stage_limit), len(STAGE_SPECS)))
    stage_ids = list(range(stage_limit))
    t_total = time.perf_counter()

    suite = make_continual_bugfix_suite()
    if stage_limit < len(STAGE_SPECS):
        suite = {
            split: tasks_for_stages(tasks, stage_ids)
            for split, tasks in suite.items()
        }
    verifier = RealPytestVerifier(timeout=12.0)
    capability_items = make_capability_probe()
    replay_examples = make_retention_examples()
    heldout_examples = make_heldout_qa_probe()

    backbone_cfg = HybridBackboneConfig(
        model_id=args.model_id,
        load_in_4bit=True,
        local_files_only=bool(args.local_files_only),
        compute_dtype="float16",
        adapter_rank=int(args.adapter_rank),
        adapter_alpha=float(args.adapter_alpha),
        target_modules=target_modules,
        max_seq_len=int(args.max_seq_len),
        gradient_checkpointing=True,
    )
    print(
        f"loading {args.model_id} (4-bit NF4, dense Qwen2.5-Coder-14B only; "
        f"stages={stage_limit}, locked={len(suite['locked'])}) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    backbone = HybridLlmBackbone.load(backbone_cfg)
    load_seconds = float(time.perf_counter() - t0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vram_after_load = backbone.vram_report(reset_peak=True)
    print(
        f"loaded in {load_seconds:.1f}s | rank {backbone.rank} "
        f"wrappers {len(backbone.wrappers)} params {backbone.n_adapter_params()} "
        f"vram {json.dumps({k: round(v, 3) for k, v in vram_after_load.items()})}",
        flush=True,
    )
    v0 = backbone.adapter_bank["v0"]
    replay_pairs = [
        backbone.format_sft_pair(msgs, a) for msgs, a in replay_examples
    ]
    heldout_pairs = [
        backbone.format_sft_pair([{"role": "user", "content": q}], a)
        for q, a in heldout_examples
    ]
    retention_ctx = {
        "capability_items": capability_items,
        "replay_pairs": replay_pairs,
        "heldout_pairs": heldout_pairs,
    }

    print("measuring audited retention probe ...", flush=True)
    base_ret = _measure_retention(backbone, retention_ctx, args)
    print(
        f"base retention: capability {base_ret['capability_correct']}/{base_ret['capability_total']} "
        f"({base_ret['capability_accuracy']*100:.1f}%) correct_nll {base_ret['capability_correct_nll']:.4f} | "
        f"legacy replay QA loss {base_ret['replay_qa_loss']:.4f} | "
        f"heldout QA loss {base_ret['heldout_qa_loss']:.4f}",
        flush=True,
    )

    payload: dict = {
        "environment": "hybrid_continual_sleep_distillation",
        "config": {
            "model_id": args.model_id,
            "architecture": "dense_qwen25_coder_14b_locked",
            "load_in_4bit": True,
            "quantization": "NF4 double-quant, fp16 compute",
            "target_modules": list(target_modules),
            "adapter_rank": int(backbone.rank),
            "max_rank": int(args.max_rank),
            "min_rank": int(args.min_rank),
            "alpha": float(args.adapter_alpha),
            "max_seq_len": int(args.max_seq_len),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "stage_limit": int(stage_limit),
            "tune_steps": int(args.tune_steps),
            "static_joint_steps": int(args.static_joint_steps),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "tune_protocol": "current-staged verified sleep solutions as task pairs; audited 12-item QA replay + prior-stage verified code replay; anchor to pre-edit adapter; stage-split strict edit gate + pooled dev/probation non-inferiority promotion gate",
            "retention_tolerance": float(args.retention_tolerance),
            "retention_nll_tolerance": float(args.retention_nll_tolerance),
            "edit_margin": float(args.edit_margin),
            "old_stage_margin": float(args.old_stage_margin),
            "promotion_margin": float(args.promotion_margin),
            "bootstrap_samples": int(args.bootstrap_samples),
            "retry_attempts": int(args.retry_attempts),
            "seed": int(args.seed),
        },
        "benchmark": {
            "name": "continual_bugfix_v2",
            "stages": [
                {"stage": i, "name": STAGE_SPECS[i][0], "families": list(STAGE_SPECS[i][1])}
                for i in stage_ids
            ],
            "split_counts": {split: len(tasks) for split, tasks in suite.items()},
            "locked_hidden_checks": int(
                sum(
                    1
                    for task in suite["locked"]
                    for line in task.hidden_tests.splitlines()
                    if line.startswith("def test_")
                )
            ),
            "bug_mask_split_assignment": {
                "train": [1, 2],
                "dev": [4, 8],
                "probation": [16, 3],
                "locked": [5, 10, 20, 12],
            },
            "note": "Locked tasks use unseen two-bug combinations; function names unique per split; prompts show visible tests only.",
        },
        "backbone": {
            "load_seconds": load_seconds,
            "wrapper_count": len(backbone.wrappers),
            "adapter_params_rank_initial": int(backbone.n_adapter_params()),
            "vram_after_load": {k: float(v) for k, v in vram_after_load.items()},
            "device": str(backbone.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "stages": {},
        "retention_audit": {
            "probe": {
                "capability_items": len(capability_items),
                "domains": sorted({item.domain for item in capability_items}),
                "scoring": "teacher-forced letter NLL; argmin of 4 option letters; capability error = 1 - accuracy",
                "trained_on_capability_probe": False,
                "heldout_qa_items": len(heldout_examples),
                "replay_bank_items": len(replay_examples),
                "trained_on_heldout_qa_probe": False,
                "trained_on_replay_bank": True,
            },
            "base": _retention_entry(base_ret),
        },
    }
    _save_summary(args.out, payload)

    # 1. Frozen zero-shot on all locked tasks.
    print("\n=== frozen zero-shot (all locked) ===", flush=True)
    frozen_ev = _eval_locked(backbone, suite["locked"], verifier, args, retention_ctx)
    frozen_ret_full = frozen_ev.pop("_retention_full", None)
    if frozen_ret_full is not None:
        payload["retention_audit"]["frozen_zero_shot"] = _retention_entry(frozen_ret_full)
    payload["stages"]["frozen_zero_shot"] = frozen_ev
    print(_fmt_eval("frozen_zero_shot", frozen_ev["summary"]), flush=True)
    _save_summary(args.out, payload)

    # 2. Frozen backbone + warm-memory retrieval/retry (batched first attempt).
    print("\n=== frozen retrieval/retry (all locked) ===", flush=True)
    t_ret = time.perf_counter()
    retrieval_memory = _seed_memory(suite["train"])
    ret_records, ret_gen_s, ret_peak = _solve_tasks_retrieval_retry(
        backbone,
        suite["locked"],
        retrieval_memory,
        verifier,
        args=args,
        update_memory=False,
    )
    ret_summary = _paired_eval_summary(ret_records)
    ret_summary["mean_attempts"] = float(
        np.mean([r["attempts"] for r in ret_records])
    ) if ret_records else 0.0
    ret_summary["generation_seconds"] = float(ret_gen_s)
    ret_summary["peak_vram_gb"] = float(ret_peak)
    ret_summary["wall_seconds"] = float(time.perf_counter() - t_ret)
    _attach_retention(ret_summary, base_ret)
    payload["stages"]["frozen_retrieval_retry"] = {
        "rows": ret_records,
        "summary": ret_summary,
    }
    print(
        _fmt_eval("frozen_retrieval_retry", ret_summary)
        + f" att {ret_summary['mean_attempts']:.2f}",
        flush=True,
    )
    _save_summary(args.out, payload)

    # 3. Static LoRA sequential (gold stage pairs, no replay/gating).
    print("\n=== static LoRA sequential ===", flush=True)
    seq_history, seq_stage_rows, seq_final = run_static_sequential(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0
    )
    payload["stages"]["static_sequential"] = {
        "rows": seq_final["rows"],
        "summary": seq_final["summary"],
        "history": seq_history,
    }
    _save_summary(args.out, payload)

    # 4. Static LoRA joint (all gold pairs, compute-matched total steps).
    print("\n=== static LoRA joint ===", flush=True)
    joint_ev = run_static_joint(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0
    )
    joint_ret_full = joint_ev.pop("_retention_full", None)
    if joint_ret_full is not None:
        payload["retention_audit"]["static_joint_final"] = _retention_entry(joint_ret_full)
    payload["stages"]["static_joint"] = joint_ev
    _save_summary(args.out, payload)

    # 5. NME sleep-distillation continual stream.
    print("\n=== NME sleep-distillation stream ===", flush=True)
    payload["nme_sleep_distill"] = {}
    nme_result = run_nme_stream(
        backbone,
        suite,
        verifier,
        args,
        stage_ids,
        retention_ctx,
        v0,
        base_ret,
        args.out,
        payload,
    )
    nme_final_ret = _measure_retention(backbone, retention_ctx, args)
    payload["retention_audit"]["nme_final"] = _retention_entry(nme_final_ret)
    if seq_history:
        payload["retention_audit"]["static_sequential_final"] = seq_history[-1]["locked"]["summary"]
    nme_payload = {k: v for k, v in nme_result.items() if k != "stage_rows"}
    nme_payload["final_retention"] = _retention_summary(nme_final_ret)
    payload["stages"]["nme_sleep_distill"] = nme_payload
    payload["nme_sleep_distill"] = nme_payload

    # 6. Continual backward transfer / forgetting.
    payload["continual"] = {
        "static_sequential": backward_transfer_metrics(seq_stage_rows),
        "nme_sleep_distill": backward_transfer_metrics(nme_result["stage_rows"]),
    }

    # 7. Paired bootstrap comparisons on locked tasks and canonical hidden checks.
    locked_tasks = tasks_for_stages(suite["locked"], stage_ids)
    frozen_rows = frozen_ev["rows"]
    retrieval_rows = ret_records
    seq_rows = seq_final["rows"]
    joint_rows = joint_ev["rows"]
    nme_rows = nme_result["rows"]
    comps = {
        "retrieval_vs_frozen": _paired_compare(
            frozen_rows, retrieval_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 100,
        ),
        "static_sequential_vs_frozen": _paired_compare(
            frozen_rows, seq_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 200,
        ),
        "static_joint_vs_frozen": _paired_compare(
            frozen_rows, joint_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 300,
        ),
        "nme_sleep_distill_vs_frozen": _paired_compare(
            frozen_rows, nme_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 400,
        ),
        "nme_sleep_distill_vs_retrieval_retry": _paired_compare(
            retrieval_rows, nme_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 500,
        ),
        "nme_sleep_distill_vs_static_sequential": _paired_compare(
            seq_rows, nme_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 600,
        ),
        "nme_sleep_distill_vs_static_joint": _paired_compare(
            joint_rows, nme_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 700,
        ),
    }
    earlier_tasks = tasks_for_stages(suite["locked"], stage_ids[:-1])
    if earlier_tasks:
        comps["nme_vs_static_sequential_earlier_stages"] = _paired_compare(
            _rows_for_tasks(seq_rows, earlier_tasks),
            _rows_for_tasks(nme_rows, earlier_tasks),
            earlier_tasks,
            n_boot=args.bootstrap_samples,
            seed=args.seed + 800,
        )
    payload["comparisons"] = comps
    payload.pop("nme_stream_partial", None)
    payload["final_vram"] = {k: float(v) for k, v in backbone.vram_report().items()}
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    _save_summary(args.out, payload)
    print(f"\nWrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
