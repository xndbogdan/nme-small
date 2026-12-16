#!/usr/bin/env python3
"""Ablation: Stage-wise + Replay/Anchor WITHOUT gating or grow/prune.

Question: The continual run's NME locked win (78.1% pass / .9411 score) bundles (a) QA +
prior-code replay + anchor regularization, (b) stage-wise tunes on the current
stage's verified stream repairs, and (c) edit/promotion gating with rollback +
function-preserving rank growth + final pruning.  The replay/anchor ablation
(Static Joint + Replay/Anchor: 34.4% / .7866) showed replay/anchor alone on a
fixed joint SFT does not reproduce the win.  This run holds the data and
optimization protocol to NME's *stage-wise* schedule but removes every gate and
structural edit:

  * fixed rank 4 from the start (function-preserving grow 2→4 before stage 0;
    no pruning);
  * four sequential tunes (stages 0..3), 8 steps each, lr 1e-3, batch 1, seed
    `0 + stage*101 + 1` (NME attempt-0 seeds);
  * task pairs = that stage's verified stream repairs from the committed continual-run
    NME run (4 pairs per stage, all visible-pytest verified);
  * replay = 12-item audited QA bank + all previous stages' verified code
    pairs (weight .2); anchor L2 `.01` to the pre-stage adapter snapshot;
  * every stage's tune is kept unconditionally (no edit gate, no promotion gate,
    no rollback).

Compared against: frozen, Static Joint, Static Joint + Replay/Anchor
(``hybrid_ablation_replay_anchor.py``), and full NME.  This isolates the stage-wise schedule from
gating + structural edits.
"""

from __future__ import annotations

import argparse
import json
import os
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

import hybrid_continual_experiment as hce  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier, make_retention_examples  # noqa: E402
from nme.hybrid_continual import (  # noqa: E402
    STAGE_SPECS,
    make_capability_probe,
    make_continual_bugfix_suite,
    make_heldout_qa_probe,
    tasks_for_stages,
)
from nme.hybrid_retention import retention_fingerprint  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def _build_retention_ctx(backbone) -> dict:
    capability_items = make_capability_probe()
    replay_examples = make_retention_examples()
    heldout_examples = make_heldout_qa_probe()
    replay_pairs = [
        backbone.format_sft_pair(msgs, a) for msgs, a in replay_examples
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


def _verified_stage_pairs(backbone, ref_summary: dict, suite: dict) -> dict[int, list[tuple[str, str]]]:
    by_id = {t.task_id: t for t in suite["train"]}
    nme = ref_summary.get("nme_sleep_distill") or {}
    history = nme.get("stage_history", [])
    pairs_by_stage: dict[int, list[tuple[str, str]]] = {}
    for stage, entry in enumerate(history):
        solve = entry.get("sleep_solve") or {}
        pairs: list[tuple[str, str]] = []
        for rec in solve.get("records", []):
            if not rec.get("visible_passed"):
                continue
            task = by_id[rec["task_id"]]
            messages = [
                {"role": "system", "content": hce.SYSTEM_PROMPT},
                {"role": "user", "content": task.user_message()},
            ]
            target = f"```python\n{rec['code'].strip()}\n```"
            pairs.append(backbone.format_sft_pair(messages, target))
        pairs_by_stage[int(entry.get("stage", stage))] = pairs
    return pairs_by_stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=2)
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=176)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tune-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--replay-weight", type=float, default=0.2)
    parser.add_argument("--anchor-weight", type=float, default=0.01)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reference-summary",
        type=Path,
        default=ROOT / "results" / "hybrid_continual" / "qwen25_coder_14b" / "summary.json",
        help="committed continual-run summary (verified stream repairs + frozen/static-joint/NME rows)",
    )
    parser.add_argument(
        "--joint-ablation-summary",
        type=Path,
        default=ROOT / "results" / "hybrid_ablation_replay_anchor" / "summary.json",
        help="Static Joint + Replay/Anchor ablation summary for comparisons (optional)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "hybrid_ablation_stagewise" / "summary.json",
    )
    args = parser.parse_args()
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target_modules = tuple(
        name.strip() for name in str(args.target_modules).split(",") if name.strip()
    )
    if not target_modules:
        raise ValueError("--target-modules must name at least one module")
    stage_ids = list(range(len(STAGE_SPECS)))
    t_total = time.perf_counter()

    suite = make_continual_bugfix_suite()
    verifier = RealPytestVerifier(timeout=12.0)
    locked_tasks = tasks_for_stages(suite["locked"], stage_ids)
    ref_path = Path(args.reference_summary)
    if not ref_path.exists():
        raise FileNotFoundError(f"reference summary not found: {ref_path}")
    ref = json.loads(ref_path.read_text())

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
    print(f"loading {args.model_id} (4-bit NF4 dense; continual-run 32-task continual suite) ...", flush=True)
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
    retention_ctx = _build_retention_ctx(backbone)
    base_ret = hce._measure_retention(backbone, retention_ctx, args)
    base_ret_fp = retention_fingerprint(base_ret)
    print(
        f"base retention: capability {base_ret_fp['capability_correct']}/{base_ret_fp['capability_total']} "
        f"correct_nll {base_ret_fp['capability_correct_nll']:.4f} | "
        f"heldout QA loss {base_ret_fp['heldout_qa_loss']:.4f} | replay QA {base_ret_fp['replay_qa_loss']:.4f}",
        flush=True,
    )

    pairs_by_stage = _verified_stage_pairs(backbone, ref, suite)
    print(
        "verified stage pairs from continual-run: "
        + ", ".join(f"stage {s}: {len(p)}" for s, p in sorted(pairs_by_stage.items())),
        flush=True,
    )

    # Fixed rank 4 from the start; no pruning, no gates, no rollback.
    backbone.load_adapter_state(v0, activate_name="v0")
    if int(backbone.rank) < int(args.max_rank):
        backbone.grow_rank(int(args.max_rank) - int(backbone.rank), seed=int(args.seed) + 9)
    qa_replay_pairs = list(retention_ctx["replay_pairs"])
    prior_code_pairs: list[tuple[str, str]] = []
    stage_reports: list[dict] = []

    for stage in stage_ids:
        before = backbone.snapshot_adapter(name=f"before_stage{stage}")
        stage_pairs = pairs_by_stage.get(stage, [])
        if not stage_pairs:
            raise RuntimeError(f"no verified task pairs for stage {stage}")
        replay = qa_replay_pairs + prior_code_pairs
        seed = int(args.seed) + int(stage) * 101 + 1
        print(
            f"\n=== stage-wise tune stage {stage} ({STAGE_SPECS[stage][0]}): "
            f"{len(stage_pairs)} verified pairs + {len(qa_replay_pairs)} QA replay + "
            f"{len(prior_code_pairs)} prior-code replay, anchor {args.anchor_weight}, ungated ===",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tune_res = backbone.tune(
            stage_pairs,
            steps=int(args.tune_steps),
            lr=float(args.lr),
            batch_size=1,
            retention_examples=replay,
            retention_weight=float(args.replay_weight),
            anchor_state=before,
            anchor_weight=float(args.anchor_weight),
            weight_decay=0.0,
            max_length=int(args.max_seq_len),
            score_batch_size=1,
            seed=seed,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        report = {
            "stage": int(stage),
            "stage_name": STAGE_SPECS[stage][0],
            "rank": int(backbone.rank),
            "n_params": int(backbone.n_adapter_params()),
            "n_task_pairs": int(len(stage_pairs)),
            "n_qa_replay_pairs": int(len(qa_replay_pairs)),
            "n_prior_code_replay_pairs": int(len(prior_code_pairs)),
            "n_retention_pairs_total": int(len(replay)),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "lr": float(args.lr),
            "steps": int(args.tune_steps),
            "seed": int(seed),
            "task_loss_before": float(tune_res["task_loss_before"]),
            "task_loss_after": float(tune_res["task_loss_after"]),
            "retention_loss_before": float(tune_res["retention_loss_before"]),
            "retention_loss_after": float(tune_res["retention_loss_after"]),
            "loss_history": [float(x) for x in tune_res.get("loss_history", [])],
            "seconds": float(tune_res["seconds"]),
            "peak_vram_gb": float(tune_res["peak_vram_gb"]),
            "kept_unconditionally": True,
        }
        stage_reports.append(report)
        print(
            f"kept stage {stage}: task loss {report['task_loss_before']:.4f}->{report['task_loss_after']:.4f}, "
            f"retention loss {report['retention_loss_before']:.4f}->{report['retention_loss_after']:.4f}, "
            f"{report['seconds']:.1f}s, peak VRAM {report['peak_vram_gb']:.2f} GB",
            flush=True,
        )
        prior_code_pairs.extend(stage_pairs)

    final_state = backbone.snapshot_adapter(name="stagewise_replay_anchor")
    backbone.save_adapter(final_state, out_dir / "adapter_stagewise_replay_anchor.pt")

    locked_ev = hce._eval_locked(backbone, locked_tasks, verifier, args, retention_ctx)
    locked_ret_full = locked_ev.pop("_retention_full", None)
    locked_ev["retention"] = (
        retention_fingerprint(locked_ret_full) if locked_ret_full is not None else {}
    )
    if locked_ret_full is not None:
        locked_ev["retention_records"] = locked_ret_full.get("mc_records", [])
    print(hce._fmt_eval("stage-wise+replay+anchor (ungated)", locked_ev["summary"]), flush=True)
    print(
        f"retention: capability {locked_ret_full['capability_correct']}/{locked_ret_full['capability_total']} "
        f"correct_nll {locked_ret_full['capability_correct_nll']:.4f} | "
        f"heldout QA {locked_ret_full['heldout_qa_loss']:.4f} | replay QA {locked_ret_full['replay_qa_loss']:.4f}",
        flush=True,
    )

    ablation_rows = hce._rows_for_tasks(locked_ev["rows"], locked_tasks)
    ref_rows = {}
    if "frozen_zero_shot" in ref.get("stages", {}):
        ref_rows["frozen_zero_shot"] = hce._rows_for_tasks(
            ref["stages"]["frozen_zero_shot"]["rows"], locked_tasks
        )
    if "static_joint" in ref.get("stages", {}):
        ref_rows["static_joint"] = hce._rows_for_tasks(
            ref["stages"]["static_joint"]["rows"], locked_tasks
        )
    nme_block = ref.get("nme_sleep_distill") or ref.get("stages", {}).get("nme_sleep_distill")
    if nme_block and "rows" in nme_block:
        ref_rows["nme_sleep_distill"] = hce._rows_for_tasks(
            nme_block["rows"], locked_tasks
        )
    comparisons: dict = {}
    if "static_joint" in ref_rows:
        comparisons["stagewise_minus_static_joint"] = hce._paired_compare(
            ref_rows["static_joint"], ablation_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 2100,
        )
    if "frozen_zero_shot" in ref_rows:
        comparisons["stagewise_minus_frozen"] = hce._paired_compare(
            ref_rows["frozen_zero_shot"], ablation_rows, locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 2200,
        )
    if "nme_sleep_distill" in ref_rows:
        comparisons["nme_minus_stagewise"] = hce._paired_compare(
            ablation_rows, ref_rows["nme_sleep_distill"], locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 2300,
        )
    if "static_joint" in ref_rows and "nme_sleep_distill" in ref_rows:
        comparisons["nme_minus_static_joint_ref"] = hce._paired_compare(
            ref_rows["static_joint"], ref_rows["nme_sleep_distill"], locked_tasks,
            n_boot=args.bootstrap_samples, seed=args.seed + 2400,
        )
    joint_path = Path(args.joint_ablation_summary)
    joint_summary = None
    if joint_path.exists():
        joint = json.loads(joint_path.read_text())
        if "locked" in joint and "rows" in joint["locked"]:
            joint_rows = hce._rows_for_tasks(joint["locked"]["rows"], locked_tasks)
            comparisons["stagewise_minus_joint_replay_anchor"] = hce._paired_compare(
                joint_rows, ablation_rows, locked_tasks,
                n_boot=args.bootstrap_samples, seed=args.seed + 2500,
            )
            comparisons["static_joint_minus_joint_replay_anchor_ref"] = hce._paired_compare(
                ref_rows["static_joint"], joint_rows, locked_tasks,
                n_boot=args.bootstrap_samples, seed=args.seed + 2600,
            ) if "static_joint" in ref_rows else None
            joint_summary = joint.get("locked", {}).get("summary")
    comparisons = {k: v for k, v in comparisons.items() if v is not None}

    payload = {
        "environment": "hybrid_ablation_stagewise_replay_anchor_ungated",
        "question": "How much of the continual run's NME locked win comes from the stage-wise verified-repair schedule with replay/anchor versus gating + structural grow/prune?",
        "config": {
            "model_id": args.model_id,
            "architecture": "dense_qwen25_coder_14b_locked",
            "load_in_4bit": True,
            "target_modules": list(target_modules),
            "adapter_rank": int(args.adapter_rank),
            "final_rank": int(final_state.rank),
            "max_rank": int(args.max_rank),
            "max_seq_len": int(args.max_seq_len),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "tune_steps_per_stage": int(args.tune_steps),
            "lr": float(args.lr),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "bootstrap_samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
            "protocol": "fixed rank 4 from start (grown before stage 0, never pruned); 4 sequential ungated tunes (8 steps each) on continual-run verified stream repairs; replay = 12-item QA bank + prior-stage verified code pairs (.2); anchor L2 .01 to pre-stage snapshot; every tune kept unconditionally; no gating/rollback/grow/prune",
        },
        "benchmark": {
            "name": "continual_bugfix_v2",
            "split_counts": {split: len(tasks) for split, tasks in suite.items()},
            "locked_hidden_checks": int(sum(
                1
                for task in suite["locked"]
                for line in task.hidden_tests.splitlines()
                if line.startswith("def test_")
            )),
        },
        "load_seconds": load_seconds,
        "vram_after_load": {k: float(v) for k, v in vram_after_load.items()},
        "base_retention": base_ret_fp,
        "stages": stage_reports,
        "training_summary": {
            "total_steps": int(sum(r["steps"] for r in stage_reports)),
            "total_tune_seconds": float(sum(r["seconds"] for r in stage_reports)),
            "max_tune_peak_vram_gb": float(max(r["peak_vram_gb"] for r in stage_reports)),
            "final_rank": int(final_state.rank),
            "final_n_params": int(final_state.n_params()),
        },
        "locked": locked_ev,
        "reference_summaries": {
            "frozen_zero_shot": ref.get("stages", {}).get("frozen_zero_shot", {}).get("summary"),
            "static_joint": ref.get("stages", {}).get("static_joint", {}).get("summary"),
            "nme_sleep_distill": (nme_block or {}).get("summary"),
            "joint_replay_anchor": joint_summary,
        },
        "comparisons": comparisons,
        "final_vram": {k: float(v) for k, v in backbone.vram_report().items()},
        "elapsed_seconds": float(time.perf_counter() - t_total),
    }
    hce._save_summary(args.out, hce._jsonable(payload))
    print(f"\nWrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)
    for key, comp in comparisons.items():
        parts = []
        for metric in ("task_pass_rate", "task_score", "test_check_pass_rate"):
            ci = comp[metric]
            parts.append(
                f"{metric} {ci['mean_delta']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]"
            )
        print(f"  {key}: " + "; ".join(parts), flush=True)


if __name__ == "__main__":
    main()
