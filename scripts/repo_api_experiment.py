#!/usr/bin/env python3
"""Real-world repo-API adaptation experiment: frozen vs IdleSleepRunner (NME).

Upgrade over the standard-Python repo slices (``hybrid_realworld_experiment.py``): the 20 tasks in
``nme/hybrid_repo_api.py`` require the repository's real private API
(``nme.idle_sleep`` episode log + ``AdapterStore``), which the base
Qwen2.5-Coder-14B model has never seen.  The wake (stream solve) prompt
includes the real API source, a buggy implementation and failing visible pytest
tests; verified repairs become sleep episodes.  Context distillation strips the
API source and visible tests from the logged sleep pair and replaces the buggy
body with a stub, so training sees the same prompt shape as dev/probation/
locked prompts (spec + required function + stub).  Frozen v0 fails those
held-out prompts because it does not know the private API; a gated adapter
distilled from verified stream repairs can internalize the API and pass.

Protocol:
  * frozen zero-shot on all 6 locked tasks + audited retention;
  * 2 stages: solve 4 stream tasks visibly with retries (log verified episodes),
    then one ``IdleSleepRunner`` cycle per stage (tune on verified episodes with
    QA + prior-promoted-code replay + anchor; strict new-stage dev edit gate +
    old-stage dev non-inferiority; pooled dev + current-stage probation
    promotion gate; audited retention guards; rollback on rejection);
  * cumulative locked evaluation after each stage (BWT), final comparisons.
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

from hybrid_realworld_experiment import (  # noqa: E402
    _build_retention_ctx,
    _fmt_eval,
    _jsonable,
    _paired_compare,
    _save_summary,
    _train_report,
    backward_transfer_metrics,
)
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_nme import paired_bootstrap_ci  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    REPO_API_FAMILIES,
    build_repo_api_prompt,
    build_repo_api_sleep_prompt,
    evaluate_repo_api_tasks,
    format_retrieval_example,
    make_repo_api_suite,
    repo_api_check_vector,
    solve_repo_api_tasks,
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


def _retention_summary_view(metrics: dict) -> dict:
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
    rows, gen_s, peak = evaluate_repo_api_tasks(
        backbone,
        list(tasks),
        verifier,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics = _measure_retention(backbone, retention_ctx, args)
    summary = {}
    from nme.hybrid_repo_api import summarize_repo_api_rows

    summary.update(summarize_repo_api_rows(rows))
    summary["retention_loss"] = float(metrics["capability_error"])
    summary.update(retention_fingerprint(metrics))
    summary["generation_seconds"] = float(gen_s)
    summary["peak_vram_gb"] = float(peak)
    summary["wall_seconds"] = float(time.perf_counter() - t0)
    return {"rows": rows, "summary": summary, "retention": metrics}


def _build_runner(
    backbone,
    args,
    *,
    state_dir: Path,
    episodes_path: Path,
    suite: dict,
    verifier: RealPytestVerifier,
    retention_ctx: dict,
    stage_ids: list[int],
) -> IdleSleepRunner:
    gate_tasks = {s: tasks_for_stages(suite["dev"], [s]) for s in stage_ids}
    prob_tasks = {s: tasks_for_stages(suite["probation"], [s]) for s in stage_ids}

    def gate_eval(bb, tasks):
        rows, _gen_s, _peak = evaluate_repo_api_tasks(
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
        logger=lambda msg: print("  " + str(msg), flush=True),
    )


def run_nme(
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
    runner = _build_runner(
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
    last_eval: dict = {"rows": [], "summary": {}, "retention": {}}
    active_name = "v0"

    for idx, stage in enumerate(stage_ids):
        stage_t0 = time.perf_counter()
        stream_tasks = tasks_for_stages(suite["train"], [stage])
        task_by_id = {t.task_id: t for t in stream_tasks}
        records, gen_s, peak = solve_repo_api_tasks(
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
        logged_ids: list[str] = []
        n_exact_reference = 0
        for rec in records:
            if not rec["visible_passed"]:
                continue
            task = task_by_id[rec["task_id"]]
            # Context distillation: solve with the API source + visible tests
            # (wake prompt), but log/train the sleep pair with the API source
            # and visible tests stripped so it matches the held-out context.
            prompt = build_repo_api_sleep_prompt(backbone, task)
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
                    task.buggy_code, rec["code"], filename=f"{task.function_name}.py"
                ),
                verifier_pass=True,
                verifier_score=float(rec["score"]),
                verifier_tests_passed=int(rec["tests_passed"]),
                verifier_tests_total=int(rec["tests_total"]),
                source="repo_api_stream",
                metadata={
                    "family": task.family,
                    "variant": int(task.variant),
                    "attempts": int(rec["attempts"]),
                    "visible_history": list(rec["visible_history"]),
                    "hidden_passed": bool(rec["passed"]),
                    "exact_reference_match": bool(exact_ref),
                    "context_distilled": True,
                    "wake_prompt_had_api": bool(task.api_excerpt),
                },
            )
            append_episode(episodes_path, ep)
            logged_ids.append(ep.episode_id)
        if logged_ids:
            rec0 = next(r for r in records if r["visible_passed"])
            prior_examples[int(stage)] = format_retrieval_example(rec0["code"])
        from nme.hybrid_repo_api import summarize_repo_api_rows

        solve_summary = summarize_repo_api_rows(records)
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
            }
        )
        print(
            f"\n=== repo-API stage {stage} ({REPO_API_FAMILIES[stage]}) === stream visible "
            f"verified {len(logged_ids)}/{len(stream_tasks)} "
            f"(hidden pass {solve_summary['task_pass_rate']*100:.0f}%, "
            f"mean attempts {solve_summary['mean_attempts']:.1f}, {gen_s:.1f}s gen)",
            flush=True,
        )

        cycle = runner.run_once(check_resources=False, allow_grow=None, allow_prune=None)
        attempts = cycle.get("tune_attempts", []) if cycle.get("event") == "sleep_cycle" else []
        print(
            f"  sleep stage {stage}: event={cycle.get('event')} "
            f"statuses={[a.get('status') for a in attempts]} "
            f"active {cycle.get('active_before')} -> {cycle.get('active_after')} "
            f"rank {cycle.get('rank_after')} [{cycle.get('wall_seconds', 0):.1f}s]",
            flush=True,
        )
        info = runner.store.active_info() or {}
        active_name = str(info.get("active", active_name))

        seen_locked = tasks_for_stages(suite["locked"], stage_ids[: idx + 1])
        ev = _evaluate_locked(backbone, seen_locked, verifier, args, retention_ctx)
        stage_rows[stage] = ev["rows"]
        last_eval = ev
        stage_history.append(
            {
                "stage": int(stage),
                "family": REPO_API_FAMILIES[stage],
                "retrieval_used_from_stage": sorted(int(k) for k in prior_examples if k < stage) or [],
                "stream_solve": {**solve_summary, "records": records},
                "sleep_cycles": [cycle],
                "active_after": active_name,
                "rank_after": int(backbone.rank),
                "locked": {"summary": ev["summary"], "rows": ev["rows"]},
                "wall_seconds": float(time.perf_counter() - stage_t0),
            }
        )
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

    final_state = backbone.snapshot_adapter(name=f"nme_final_{active_name}")
    backbone.adapter_bank["nme_final"] = final_state
    backbone.save_adapter(final_state, out_dir / "adapter_nme_repo_api_final.pt")
    sleep_history = runner.store.read_history()
    info = runner.store.active_info() or {}
    active = str(info.get("active", active_name))
    tune_attempts = [
        a for rec in sleep_history if rec.get("event") == "sleep_cycle"
        for a in rec.get("tune_attempts", [])
    ]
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
        "promotion_attempts": int(sum(1 for a in tune_attempts if "promotion" in a)),
        "promotions": int(sum(1 for a in tune_attempts if a.get("status") == "promoted")),
        "edit_rejections": int(sum(1 for a in tune_attempts if a.get("status") == "edit_rejected")),
        "promotion_rollbacks": int(
            sum(1 for a in tune_attempts if a.get("status") == "promotion_rollback")
        ),
        "tune_attempts": int(len(tune_attempts)),
        "tune_promotions": int(sum(1 for a in tune_attempts if a.get("status") == "promoted")),
        "verified_solutions_total": int(sum(len(st.get("stream_solve", {}).get("verified_episode_ids", [])) for st in stage_history)),
        "episodes_path": str(episodes_path),
        "state_dir": str(state_dir),
        "active": info,
        "backward_transfer": backward_transfer_metrics(
            stage_rows,
            {s: tasks_for_stages(suite["locked"], [s]) for s in stage_ids},
        ),
    }
    payload["nme"] = result
    _save_summary(out_path, payload)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--tune-steps", type=int, default=48)
    parser.add_argument("--tune-attempts", type=int, default=2)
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
    parser.add_argument("--max-code-replay-episodes", type=int, default=32)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "repo_api" / "qwen25_coder_14b" / "summary.json",
    )
    args = parser.parse_args()
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target_modules = tuple(
        name.strip() for name in str(args.target_modules).split(",") if name.strip()
    )
    if not target_modules:
        raise ValueError("--target-modules must name at least one module")
    stage_ids = list(range(len(REPO_API_FAMILIES)))
    t_total = time.perf_counter()

    suite = make_repo_api_suite()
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
        f"loading {args.model_id} (4-bit NF4 dense; repo-API suite; "
        f"stream={len(suite['train'])}, dev={len(suite['dev'])}, "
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
        f"loaded in {load_seconds:.1f}s | rank {backbone.rank} wrappers {len(backbone.wrappers)} "
        f"params {backbone.n_adapter_params()}",
        flush=True,
    )
    v0 = backbone.adapter_bank["v0"]
    backbone.save_adapter(v0, out_dir / "adapter_v0.pt")
    retention_ctx = _build_retention_ctx(backbone)
    base_ret = _measure_retention(backbone, retention_ctx, args)
    print(
        f"base retention: capability {base_ret['capability_correct']}/{base_ret['capability_total']} "
        f"({base_ret['capability_accuracy']*100:.1f}%) correct_nll {base_ret['capability_correct_nll']:.4f} | "
        f"heldout QA loss {base_ret['heldout_qa_loss']:.4f} | replay QA loss {base_ret['replay_qa_loss']:.4f}",
        flush=True,
    )

    payload: dict = {
        "environment": "repo_api_idle_sleep",
        "config": {
            "model_id": args.model_id,
            "architecture": "dense_qwen25_coder_14b_locked",
            "load_in_4bit": True,
            "target_modules": list(target_modules),
            "adapter_rank": int(backbone.rank),
            "max_rank": int(args.max_rank),
            "max_seq_len": int(args.max_seq_len),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "tune_steps": int(args.tune_steps),
            "tune_attempts": int(args.tune_attempts),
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
            "seed": int(args.seed),
            "protocol": "repo-API adaptation + context distillation: wake (stream solve) prompts include real nme.idle_sleep API source + buggy code + visible pytest; logged sleep pairs and dev/probation/locked prompts strip the API source and visible tests (spec + required function + code only), so training must internalize the API instead of copying from context; IdleSleepRunner tunes on verified sleep pairs with QA+prior-promoted-code replay/anchor, strict dev edit gate + promotion gate + audited retention guards + rollback",
        },
        "suite": suite_fingerprint(suite),
        "load_seconds": load_seconds,
        "vram_after_load": {k: float(v) for k, v in vram_after_load.items()},
        "base_retention": _retention_summary_view(base_ret),
    }
    _save_summary(args.out, payload)

    backbone.load_adapter_state(v0, activate_name="v0")
    frozen = _evaluate_locked(backbone, locked_tasks, verifier, args, retention_ctx)
    payload["frozen_locked"] = frozen
    _save_summary(args.out, payload)
    print(_fmt_eval("frozen v0 locked", frozen["summary"]), flush=True)

    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nme = run_nme(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, out_dir, payload, args.out
    )
    payload["nme"] = nme

    comparisons = {
        "nme_vs_frozen": _paired_compare(
            frozen["rows"], nme["rows"], locked_tasks,
            "frozen_v0", "nme_sleep", n_boot=args.bootstrap_samples, seed=args.seed + 100,
        ),
    }
    payload["comparisons"] = comparisons
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    _save_summary(args.out, payload)

    print("\n================ repo-API adaptation summary ================", flush=True)
    print(_fmt_eval("frozen v0 locked", frozen["summary"]), flush=True)
    print(_fmt_eval(f"NME final ({nme['final_active_adapter']}, rank {nme['final_rank']})", nme["summary"]), flush=True)
    for key, comp in comparisons.items():
        parts = [
            f"{m} {comp[m]['mean_delta']:+.3f} [{comp[m]['ci_low']:+.3f}, {comp[m]['ci_high']:+.3f}]"
            for m in ("pass", "score", "checks")
        ]
        print(f"  {comp['comparison']}: " + "; ".join(parts), flush=True)
    print(
        f"  sleep: promotions {nme['promotions']}/{nme['promotion_attempts']} "
        f"(tune {nme['tune_promotions']}/{nme['tune_attempts']}), "
        f"edit rejections {nme['edit_rejections']}, rollbacks {nme['promotion_rollbacks']}",
        flush=True,
    )
    print(f"  mean BWT {nme['backward_transfer']['mean_bwt']}", flush=True)
    print(f"Wrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
