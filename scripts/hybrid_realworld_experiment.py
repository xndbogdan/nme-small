#!/usr/bin/env python3
"""Real-world repo-slice continual sleep-distillation experiment (Qwen2.5-Coder-14B).

Replaces the synthetic function-family suite with **real multi-function repo
slices** (``nme/hybrid_realworld.py``): four sequential stages, each a real
module slice with realistic fault injections and real ``pytest`` verifiers.

Protocol highlights
-------------------
* **No gold seeding in retrieval.**  Retrieval memory only contains verified
  repairs from *earlier* stages (different module slices; style reference
  only).  Each stream stage is solved cold; the model has to repair the slice
  itself, fails visible pytest, receives the visible failure output as
  feedback and retries.  Hidden tests are never shown.
* **Real verified sleep episodes.**  Only repairs that passed the real visible
  pytest run are logged to ``sleep_episodes.jsonl`` as
  ``(prompt, diff, verifier_pass)`` records.
* **Idle sleep runner = the same code path as the local CLI.**  Each stage's
  logged episodes are consumed by ``nme.idle_sleep.IdleSleepRunner`` (one stage
  batch per cycle): tune on the current verified episodes with QA replay +
  prior promoted-code replay + anchor to the pre-edit adapter; strict
  new-stage / non-inferior old-stage edit gate on held-out real-pytest dev
  tasks; pooled dev + current-stage probation promotion gate; audited
  retention guards (48-item never-trained capability probe error + NLL, and
  disjoint held-out QA NLL); rollback on any rejection.  A function-preserving
  rank growth is gated after the first promoted tune, and a final gated
  one-rank prune (consolidation) runs at the end of the stream.
* **Baselines.**  Frozen zero-shot v0 and static joint LoRA (rank 4, 32 steps
  on all gold stream pairs, no replay/anchor/gates) on the same locked tasks,
  plus backward-transfer evaluation of the NME adapter after each stage.
* **No hidden-test leakage into training or gates**: locked tasks are only
  reported; dev/probation hidden tests gate edits; capability/heldout probes
  are never trained on.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier, make_retention_examples  # noqa: E402
from nme.hybrid_continual import make_capability_probe, make_heldout_qa_probe  # noqa: E402
from nme.hybrid_nme import paired_bootstrap_ci  # noqa: E402
from nme.hybrid_realworld import (  # noqa: E402
    REALWORLD_FAMILIES,
    build_realworld_messages,
    build_realworld_prompt,
    evaluate_realworld_tasks,
    format_retrieval_example,
    make_realworld_suite,
    realworld_check_vector,
    solve_realworld_tasks,
    summarize_realworld_rows,
    suite_fingerprint,
    tasks_for_stages,
)
from nme.hybrid_retention import evaluate_retention, retention_fingerprint  # noqa: E402
from nme.idle_sleep import (  # noqa: E402
    IdleSleepConfig,
    IdleSleepRunner,
    SleepEpisode,
    append_episode,
    make_patch_diff,
    new_episode_id,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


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
    if isinstance(value, Path):
        return str(value)
    return value


def _save_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Retention / evaluation
# ---------------------------------------------------------------------------
def _build_retention_ctx(backbone) -> dict:
    capability_items = make_capability_probe()
    replay_examples = make_retention_examples()
    heldout_examples = make_heldout_qa_probe()
    replay_pairs = [
        backbone.format_sft_pair(msgs, ans) for msgs, ans in replay_examples
    ]
    heldout_pairs = [
        backbone.format_sft_pair([{"role": "user", "content": q}], a)
        for q, a in heldout_examples
    ]
    return {
        "capability_items": capability_items,
        "replay_pairs": replay_pairs,
        "heldout_pairs": heldout_pairs,
    }


def _measure_retention(backbone, retention_ctx: dict, args) -> dict:
    metrics = evaluate_retention(
        backbone,
        retention_ctx["capability_items"],
        retention_ctx["replay_pairs"],
        retention_ctx["heldout_pairs"],
        max_length=512,
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def _evaluate_locked(
    backbone, tasks, verifier: RealPytestVerifier, args, retention_ctx: dict
) -> dict:
    t0 = time.perf_counter()
    rows, gen_s, peak = evaluate_realworld_tasks(
        backbone,
        list(tasks),
        verifier,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics = _measure_retention(backbone, retention_ctx, args)
    summary = summarize_realworld_rows(rows)
    summary["retention_loss"] = float(metrics["capability_error"])
    summary.update(retention_fingerprint(metrics))
    summary["generation_seconds"] = float(gen_s)
    summary["peak_vram_gb"] = float(peak)
    summary["wall_seconds"] = float(time.perf_counter() - t0)
    return {"rows": rows, "summary": summary, "retention": metrics}


# ---------------------------------------------------------------------------
# Backward transfer
# ---------------------------------------------------------------------------
def _rows_metric(rows: list[dict], task_ids: set[str]) -> dict[str, float]:
    subset = [r for r in rows if r["task_id"] in task_ids]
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


def backward_transfer_metrics(
    stage_rows: dict[int, list[dict]], tasks_by_stage: dict[int, list]
) -> dict:
    """BWT = final - after_learning per locked stage; forgetting = peak - final."""
    if not stage_rows:
        return {"stages": {}, "mean_bwt": {}, "mean_forgetting": {}}
    ordered = sorted(int(s) for s in stage_rows)
    final = ordered[-1]
    task_ids = {
        int(s): {t.task_id for t in tasks} for s, tasks in tasks_by_stage.items()
    }
    per_stage: dict[str, dict] = {}
    bwt_values: dict[str, list[float]] = {"pass": [], "score": [], "checks": []}
    forget_values: dict[str, list[float]] = {"pass": [], "score": [], "checks": []}
    for i in ordered:
        trajectory = {
            t: _rows_metric(stage_rows[t], task_ids.get(i, set()))
            for t in ordered
            if t >= i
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
            "after_learning": {
                k: (float(v) if k != "n_tasks" else int(v))
                for k, v in after_learning.items()
            },
            "final": {
                k: (float(v) if k != "n_tasks" else int(v))
                for k, v in final_metrics.items()
            },
            "peak": peak,
            "bwt": bwt,
            "forgetting": forgetting,
            "trajectory": {str(t): trajectory[t] for t in trajectory},
        }
    return {
        "stages": per_stage,
        "mean_bwt": {
            metric: float(np.mean(vals)) if vals else 0.0
            for metric, vals in bwt_values.items()
        },
        "mean_forgetting": {
            metric: float(np.mean(vals)) if vals else 0.0
            for metric, vals in forget_values.items()
        },
        "note": "Earlier locked stages only; BWT = final - after_learning; forgetting = peak - final.",
    }


def _row_metric_vector(rows: list[dict], tasks, key: str) -> list[float]:
    by_task = {row["task_id"]: row for row in rows}
    if key == "pass":
        return [
            1.0 if by_task.get(t.task_id, {}).get("passed") else 0.0 for t in tasks
        ]
    return [float(by_task.get(t.task_id, {}).get("score", 0.0)) for t in tasks]


def _paired_compare(
    rows_a: list[dict],
    rows_b: list[dict],
    tasks,
    label_a: str,
    label_b: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap over locked tasks: pass, mean score and aligned checks."""
    tasks = list(tasks)
    out: dict = {
        "comparison": f"{label_b} - {label_a}",
        "n_tasks": int(len(tasks)),
    }
    for name, va, vb in (
        ("pass", _row_metric_vector(rows_a, tasks, "pass"), _row_metric_vector(rows_b, tasks, "pass")),
        ("score", _row_metric_vector(rows_a, tasks, "score"), _row_metric_vector(rows_b, tasks, "score")),
        ("checks", realworld_check_vector(rows_a, tasks), realworld_check_vector(rows_b, tasks)),
    ):
        ci = paired_bootstrap_ci(va, vb, n_boot=int(n_boot), seed=int(seed))
        out[name] = {
            "n": int(ci["n"]),
            "mean_delta": float(ci["mean_delta"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
        }
    out["metric"] = "locked tasks: pass, mean score, canonical hidden-pytest checks"
    out["n_checks"] = int(out["checks"]["n"])
    out["mean_delta"] = float(out["checks"]["mean_delta"])
    out["ci_low"] = float(out["checks"]["ci_low"])
    out["ci_high"] = float(out["checks"]["ci_high"])
    return out


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def _gold_sft_pairs(backbone, tasks) -> list[tuple[str, str]]:
    pairs = []
    for task in tasks:
        messages = build_realworld_messages(task)
        target = f"```python\n{task.reference_code.strip()}\n```"
        pairs.append(backbone.format_sft_pair(messages, target))
    return pairs


def run_static_joint(
    backbone,
    suite: dict,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
    out_dir: Path,
) -> dict:
    """Static joint LoRA baseline: all gold stream pairs, fixed rank 4, no gates."""
    backbone.load_adapter_state(v0, activate_name="v0")
    if int(backbone.rank) < int(args.max_rank):
        backbone.grow_rank(int(args.max_rank) - int(backbone.rank), seed=int(args.seed) + 9)
    gold_tasks = tasks_for_stages(suite["train"], stage_ids)
    pairs = _gold_sft_pairs(backbone, gold_tasks)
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
        score_batch_size=1,
        seed=int(args.seed) + 13,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    training = _train_report(train_res)
    training["rank"] = int(backbone.rank)
    training["n_train_pairs"] = int(len(pairs))
    training["data"] = "gold reference code for every stream task (all stages)"
    state = backbone.snapshot_adapter(name="static_joint")
    backbone.save_adapter(state, out_dir / "adapter_static_joint.pt")
    ev = _evaluate_locked(
        backbone,
        tasks_for_stages(suite["locked"], stage_ids),
        verifier,
        args,
        retention_ctx,
    )
    ev["training"] = training
    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ev


# ---------------------------------------------------------------------------
# NME sleep distillation on the real-world stream (shared idle-sleep runner)
# ---------------------------------------------------------------------------
def _build_realworld_runner(
    backbone,
    args,
    *,
    state_dir: Path,
    episodes_path: Path,
    suite: dict,
    verifier: RealPytestVerifier,
    retention_ctx: dict,
    stage_ids: list[int],
    logger=None,
) -> IdleSleepRunner:
    gate_tasks = {s: tasks_for_stages(suite["dev"], [s]) for s in stage_ids}
    prob_tasks = {s: tasks_for_stages(suite["probation"], [s]) for s in stage_ids}

    def gate_eval(bb, tasks):
        rows, _gen_s, _peak = evaluate_realworld_tasks(
            bb,
            list(tasks),
            verifier,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
        )
        return rows

    def retention_eval(bb):
        return evaluate_retention(
            bb,
            retention_ctx["capability_items"],
            retention_ctx["replay_pairs"],
            retention_ctx["heldout_pairs"],
            max_length=512,
            batch_size=int(args.batch_size),
        )

    cfg = IdleSleepConfig(
        state_dir=state_dir,
        episodes_path=episodes_path,
        tune_steps=int(args.tune_steps),
        tune_attempts=int(args.tune_attempts),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        replay_weight=float(args.replay_weight),
        anchor_weight=float(args.anchor_weight),
        retention_tolerance=float(args.retention_tolerance),
        retention_nll_tolerance=float(args.retention_nll_tolerance),
        edit_margin=float(args.edit_margin),
        old_stage_margin=float(args.old_stage_margin),
        promotion_margin=float(args.promotion_margin),
        bootstrap_samples=int(args.bootstrap_samples),
        max_seq_len=int(args.max_seq_len),
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
        score_batch_size=1,
        seed=int(args.seed),
        max_code_replay_episodes=int(args.max_code_replay_episodes),
        allow_grow=False,
        max_rank=int(args.max_rank),
        allow_prune=False,
        min_rank=int(args.min_rank),
    )
    return IdleSleepRunner(
        backbone,
        config=cfg,
        gate_eval=gate_eval,
        retention_eval=retention_eval,
        gate_tasks_by_stage=gate_tasks,
        probation_tasks_by_stage=prob_tasks,
        replay_pairs=retention_ctx["replay_pairs"],
        logger=logger or (lambda msg: print("  " + str(msg), flush=True)),
    )


def run_nme_realworld(
    backbone,
    suite: dict,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
    out_dir: Path,
    payload: dict,
    out_path: Path,
) -> dict:
    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state_dir = out_dir / "idle_sleep_state"
    episodes_path = out_dir / "sleep_episodes.jsonl"
    if state_dir.exists():
        shutil.rmtree(state_dir)
    if episodes_path.exists():
        episodes_path.unlink()
    runner = _build_realworld_runner(
        backbone,
        args,
        state_dir=state_dir,
        episodes_path=episodes_path,
        suite=suite,
        verifier=verifier,
        retention_ctx=retention_ctx,
        stage_ids=stage_ids,
    )

    prior_examples: dict[int, str] = {}
    stage_history: list[dict] = []
    stage_rows: dict[int, list[dict]] = {}
    all_solve_records: list[dict] = []
    last_eval: dict = {"rows": [], "summary": summarize_realworld_rows([]), "retention": {}}
    active_name = "v0"

    for idx, stage in enumerate(stage_ids):
        stage_t0 = time.perf_counter()
        stream_tasks = tasks_for_stages(suite["train"], [stage])
        task_by_id = {t.task_id: t for t in stream_tasks}
        records, gen_s, peak = solve_realworld_tasks(
            backbone,
            stream_tasks,
            verifier,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            retry_attempts=int(args.retry_attempts),
            retrieval_examples=prior_examples,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        all_solve_records.extend(records)

        # Log verified repairs as (prompt, diff, verifier_pass) sleep episodes.
        logged_ids: list[str] = []
        n_exact_reference = 0
        for rec in records:
            if not rec["visible_passed"]:
                continue
            task = task_by_id[rec["task_id"]]
            prompt = build_realworld_prompt(backbone, task)
            completion = f"```python\n{rec['code'].strip()}\n```"
            exact_ref = rec["code"].strip() == task.reference_code.strip()
            if exact_ref:
                n_exact_reference += 1
            ep = SleepEpisode(
                episode_id=new_episode_id(task.task_id),
                task_id=task.task_id,
                stage=int(stage),
                prompt=prompt,
                completion=completion,
                diff=make_patch_diff(
                    task.buggy_code, rec["code"], filename=f"{task.family}.py"
                ),
                verifier_pass=True,
                verifier_score=float(rec["score"]),
                verifier_tests_passed=int(rec["tests_passed"]),
                verifier_tests_total=int(rec["tests_total"]),
                source="realworld_stream",
                metadata={
                    "family": task.family,
                    "variant": int(task.variant),
                    "attempts": int(rec["attempts"]),
                    "visible_history": list(rec["visible_history"]),
                    "hidden_passed": bool(rec["passed"]),
                    "exact_reference_match": bool(exact_ref),
                },
            )
            append_episode(episodes_path, ep)
            logged_ids.append(ep.episode_id)

        # Only after the whole stage is solved: its verified repairs become
        # style references for later stages (never for its own stage).
        if logged_ids:
            rec0 = next(r for r in records if r["visible_passed"])
            prior_examples[int(stage)] = format_retrieval_example(
                rec0["code"], max_chars=int(args.max_retrieval_chars)
            )

        solve_summary = summarize_realworld_rows(records)
        solve_summary.update(
            {
                "mean_attempts": float(np.mean([r["attempts"] for r in records]))
                if records
                else 0.0,
                "n_retried": int(sum(1 for r in records if r["attempts"] > 1)),
                "n_first_attempt_visible_pass": int(
                    sum(1 for r in records if r["visible_history"] and r["visible_history"][0])
                ),
                "n_visible_verified": int(len(logged_ids)),
                "n_exact_reference_match": int(n_exact_reference),
                "verified_episode_ids": logged_ids,
                "generation_seconds": float(gen_s),
                "peak_vram_gb": float(peak),
                "awareness_of_hidden_used_for_training": False,
            }
        )
        print(
            f"\n=== NME stage {stage} ({REALWORLD_FAMILIES[stage]}) === stream visible "
            f"verified {len(logged_ids)}/{len(stream_tasks)} "
            f"(hidden pass {solve_summary['task_pass_rate']*100:.0f}%, "
            f"mean attempts {solve_summary['mean_attempts']:.1f}, {gen_s:.1f}s gen)",
            flush=True,
        )

        # Gated sleep-distillation cycle(s) for this stage's verified episodes.
        is_last = idx == len(stage_ids) - 1
        sleep_records: list[dict] = []
        cycle = runner.run_once(
            check_resources=False, allow_grow=True, allow_prune=is_last
        )
        sleep_records.append(cycle)
        if is_last and cycle.get("event") == "no_episodes":
            # No verified episodes in the final stage: still attempt the gated
            # end-of-stream consolidation prune on the active adapter.
            cycle = runner.run_once(
                check_resources=False, allow_grow=False, allow_prune=True
            )
            sleep_records.append(cycle)
        info = runner.store.active_info() or {}
        active_name = str(info.get("active", active_name))
        for rec in sleep_records:
            if rec.get("event") == "sleep_cycle":
                attempts = rec.get("tune_attempts", [])
                print(
                    f"  sleep stage {stage}: statuses={[a.get('status') for a in attempts]} "
                    f"grow={(rec.get('grow') or {}).get('status')} "
                    f"prune={(rec.get('prune') or {}).get('status')} "
                    f"active {rec.get('active_before')} -> {rec.get('active_after')} "
                    f"rank {rec.get('rank_after')} [{rec.get('wall_seconds', 0):.1f}s]",
                    flush=True,
                )
            elif rec.get("event") == "sleep_consolidate":
                print(
                    f"  sleep consolidate: prune={(rec.get('prune') or {}).get('status')} "
                    f"active {rec.get('active_before')} -> {rec.get('active_after')} "
                    f"rank {rec.get('rank_after')}",
                    flush=True,
                )
            else:
                print(f"  sleep stage {stage}: {rec.get('event')}", flush=True)

        # Cumulative zero-shot locked evaluation on all stages seen so far.
        seen_locked = tasks_for_stages(suite["locked"], stage_ids[: idx + 1])
        ev = _evaluate_locked(backbone, seen_locked, verifier, args, retention_ctx)
        stage_rows[stage] = ev["rows"]
        last_eval = ev
        stage_entry = {
            "stage": int(stage),
            "family": REALWORLD_FAMILIES[stage],
            "retrieval_used_from_stage": sorted(int(k) for k in prior_examples if k < stage) or [],
            "stream_solve": {**solve_summary, "records": records},
            "sleep_cycles": sleep_records,
            "active_after": active_name,
            "rank_after": int(backbone.rank),
            "locked": {"summary": ev["summary"], "rows": ev["rows"]},
            "wall_seconds": float(time.perf_counter() - stage_t0),
        }
        stage_history.append(stage_entry)
        payload["nme"] = {
            "stage_history": stage_history,
            "stage_rows": {str(k): v for k, v in stage_rows.items()},
            "sleep_history": runner.store.read_history(),
            "active": runner.store.active_info(),
            "episodes_path": str(episodes_path),
            "state_dir": str(state_dir),
        }
        _save_summary(out_path, payload)
        print(_fmt_eval(f"NME stage {stage} cumulative locked", ev["summary"]), flush=True)

    # Save final NME adapter and finish with full locked evaluation.
    final_state = backbone.snapshot_adapter(name=f"nme_final_{active_name}")
    backbone.adapter_bank["nme_final"] = final_state
    backbone.save_adapter(final_state, out_dir / "adapter_nme_realworld_final.pt")
    sleep_history = runner.store.read_history()
    info = runner.store.active_info() or {}
    active = str(info.get("active", active_name))
    tune_attempts = [
        a for rec in sleep_history if rec.get("event") == "sleep_cycle"
        for a in rec.get("tune_attempts", [])
    ]
    grow_entries = [rec["grow"] for rec in sleep_history if rec.get("grow")]
    prune_entries = [rec["prune"] for rec in sleep_history if rec.get("prune")]
    result = {
        "rows": last_eval["rows"],
        "summary": last_eval["summary"],
        "retention": last_eval.get("retention", {}),
        "stage_history": stage_history,
        "stage_rows": {str(k): v for k, v in stage_rows.items()},
        "sleep_history": sleep_history,
        "final_active_adapter": active,
        "final_rank": int(final_state.rank),
        "final_adapter_params": int(final_state.n_params()),
        "promotion_attempts": int(
            sum(1 for a in tune_attempts if "promotion" in a)
            + sum(1 for e in grow_entries if e.get("promotion") is not None)
            + sum(1 for e in prune_entries if e.get("promotion") is not None)
        ),
        "promotions": int(
            sum(1 for a in tune_attempts if a.get("status") == "promoted")
            + sum(1 for e in grow_entries if e.get("status") == "promoted")
            + sum(1 for e in prune_entries if e.get("status") == "promoted")
        ),
        "edit_rejections": int(
            sum(1 for a in tune_attempts if a.get("status") == "edit_rejected")
            + sum(1 for e in grow_entries if e.get("status") == "edit_rejected")
            + sum(1 for e in prune_entries if e.get("status") == "edit_rejected")
        ),
        "promotion_rollbacks": int(
            sum(1 for a in tune_attempts if a.get("status") == "promotion_rollback")
            + sum(1 for e in grow_entries if e.get("status") == "promotion_rollback")
            + sum(1 for e in prune_entries if e.get("status") == "promotion_rollback")
        ),
        "tune_attempts": int(len(tune_attempts)),
        "tune_promotions": int(sum(1 for a in tune_attempts if a.get("status") == "promoted")),
        "grow_attempts": int(len(grow_entries)),
        "grow_promotions": int(sum(1 for e in grow_entries if e.get("status") == "promoted")),
        "prune_attempts": int(len(prune_entries)),
        "prune_promotions": int(sum(1 for e in prune_entries if e.get("status") == "promoted")),
        "verified_solutions_total": int(len(logged_ids_total(stage_history))),
        "episodes_path": str(episodes_path),
        "state_dir": str(state_dir),
        "active": info,
        "backward_transfer": backward_transfer_metrics(
            stage_rows,
            {
                s: tasks_for_stages(suite["locked"], [s])
                for s in stage_ids
            },
        ),
    }
    payload["nme"] = result
    _save_summary(out_path, payload)
    return result


def logged_ids_total(stage_history: list[dict]) -> list[str]:
    out: list[str] = []
    for entry in stage_history:
        out.extend(entry.get("stream_solve", {}).get("verified_episode_ids", []))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=2)
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--stage-limit", type=int, default=4)
    parser.add_argument("--tune-steps", type=int, default=8)
    parser.add_argument("--tune-attempts", type=int, default=2)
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
    parser.add_argument("--max-retrieval-chars", type=int, default=1800)
    parser.add_argument("--max-code-replay-episodes", type=int, default=32)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--baselines",
        default="frozen,static_joint",
        help="comma-separated baselines to run: frozen, static_joint",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "hybrid_realworld" / "qwen25_coder_14b" / "summary.json",
    )
    args = parser.parse_args()

    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target_modules = tuple(
        name.strip() for name in str(args.target_modules).split(",") if name.strip()
    )
    if not target_modules:
        raise ValueError("--target-modules must name at least one module")
    stage_limit = max(1, min(int(args.stage_limit), len(REALWORLD_FAMILIES)))
    stage_ids = list(range(stage_limit))
    baselines = [b.strip() for b in str(args.baselines).split(",") if b.strip()]
    for b in baselines:
        if b not in ("frozen", "static_joint"):
            raise ValueError(f"unknown baseline: {b!r}")
    t_total = time.perf_counter()

    suite = make_realworld_suite()
    if stage_limit < len(REALWORLD_FAMILIES):
        suite = {
            split: tasks_for_stages(tasks, stage_ids)
            for split, tasks in suite.items()
        }
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout))
    locked_tasks = tasks_for_stages(suite["locked"], stage_ids)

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
        f"loading {args.model_id} (4-bit NF4 dense; real-world repo-slice suite; "
        f"stages={stage_limit}, stream={len(suite['train'])}, dev={len(suite['dev'])}, "
        f"probation={len(suite['probation'])}, locked={len(locked_tasks)}) ...",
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
    backbone.save_adapter(v0, out_dir / "adapter_v0.pt")
    retention_ctx = _build_retention_ctx(backbone)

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
        "environment": "hybrid_realworld_idle_sleep",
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
            "tune_attempts": int(args.tune_attempts),
            "static_joint_steps": int(args.static_joint_steps),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "retention_tolerance": float(args.retention_tolerance),
            "retention_nll_tolerance": float(args.retention_nll_tolerance),
            "edit_margin": float(args.edit_margin),
            "old_stage_margin": float(args.old_stage_margin),
            "promotion_margin": float(args.promotion_margin),
            "bootstrap_samples": int(args.bootstrap_samples),
            "retry_attempts": int(args.retry_attempts),
            "max_retrieval_chars": int(args.max_retrieval_chars),
            "retrieval_protocol": "no gold seeding; only verified repairs from strictly earlier stages are style references",
            "sleep_protocol": "IdleSleepRunner: verified current-stage episodes + QA replay + prior promoted-code replay + anchor; strict new-stage dev edit gate + old-stage dev non-inferiority; pooled dev + current-stage probation promotion gate; audited capability/heldout retention guards; rollback on rejection; gated grow after first promoted tune; gated final prune",
            "baselines": baselines,
            "seed": int(args.seed),
        },
        "suite": suite_fingerprint(suite),
        "load_seconds": load_seconds,
        "vram_after_load": vram_after_load,
        "base_retention": _retention_summary(base_ret),
    }
    _save_summary(args.out, payload)

    # 1) Frozen zero-shot v0.
    if "frozen" in baselines:
        backbone.load_adapter_state(v0, activate_name="v0")
        ev = _evaluate_locked(backbone, locked_tasks, verifier, args, retention_ctx)
        payload["frozen_locked"] = ev
        _save_summary(args.out, payload)
        print(_fmt_eval("frozen v0 locked", ev["summary"]), flush=True)

    # 2) Static joint LoRA on all gold stream pairs.
    if "static_joint" in baselines:
        sj = run_static_joint(
            backbone, suite, verifier, args, stage_ids, retention_ctx, v0, out_dir
        )
        payload["static_joint_locked"] = sj
        _save_summary(args.out, payload)
        print(
            _fmt_eval("static_joint locked", sj["summary"])
            + f" train {sj['training']['task_loss_before']:.3f}->{sj['training']['task_loss_after']:.3f}",
            flush=True,
        )

    # 3) NME stream with verified episodes + idle sleep runner.
    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nme = run_nme_realworld(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, out_dir, payload, args.out
    )
    payload["nme"] = nme

    # 4) Paired comparisons on locked tasks (pass, score, canonical checks).
    comparisons: dict = {}
    nme_rows = nme["rows"]
    if "frozen_locked" in payload:
        comparisons["nme_vs_frozen"] = _paired_compare(
            payload["frozen_locked"]["rows"], nme_rows, locked_tasks,
            "frozen_v0", "nme_sleep", n_boot=args.bootstrap_samples, seed=args.seed + 100,
        )
    if "static_joint_locked" in payload:
        comparisons["nme_vs_static_joint"] = _paired_compare(
            payload["static_joint_locked"]["rows"], nme_rows, locked_tasks,
            "static_joint", "nme_sleep", n_boot=args.bootstrap_samples, seed=args.seed + 200,
        )
    if "frozen_locked" in payload and "static_joint_locked" in payload:
        comparisons["static_joint_vs_frozen"] = _paired_compare(
            payload["frozen_locked"]["rows"], payload["static_joint_locked"]["rows"], locked_tasks,
            "frozen_v0", "static_joint", n_boot=args.bootstrap_samples, seed=args.seed + 300,
        )
    payload["comparisons"] = comparisons
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    _save_summary(args.out, payload)

    # Final console summary.
    print("\n================ real-world repo-slice summary ================", flush=True)
    if "frozen_locked" in payload:
        print(_fmt_eval("frozen v0 locked", payload["frozen_locked"]["summary"]), flush=True)
    if "static_joint_locked" in payload:
        print(_fmt_eval("static_joint locked", payload["static_joint_locked"]["summary"]), flush=True)
    print(_fmt_eval(f"NME final ({nme['final_active_adapter']}, rank {nme['final_rank']})", nme["summary"]), flush=True)
    for key, comp in comparisons.items():
        parts = [
            f"{m} {comp[m]['mean_delta']:+.3f} [{comp[m]['ci_low']:+.3f}, {comp[m]['ci_high']:+.3f}]"
            for m in ("pass", "score", "checks")
        ]
        print(f"  {comp['comparison']}: " + "; ".join(parts), flush=True)
    print(
        f"  sleep: promotions {nme['promotions']}/{nme['promotion_attempts']} "
        f"(tune {nme['tune_promotions']}/{nme['tune_attempts']}, grow {nme['grow_promotions']}/{nme['grow_attempts']}, "
        f"prune {nme['prune_promotions']}/{nme['prune_attempts']}), edit rejections {nme['edit_rejections']}, "
        f"promotion rollbacks {nme['promotion_rollbacks']}",
        flush=True,
    )
    print(f"  mean BWT {nme['backward_transfer']['mean_bwt']}", flush=True)
    print(f"Wrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
