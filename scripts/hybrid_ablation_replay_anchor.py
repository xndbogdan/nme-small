#!/usr/bin/env python3
"""Ablation: Static Joint + Replay/Anchor vs. Static Joint vs. NME.

Question: The continual run's NME bundled (a) QA + prior-code replay and anchor
regularization with (b) gating/rollback and structural grow/prune edits.  This
script isolates replay/anchor on the same working 32-task 4-stage continual
benchmark (``nme/hybrid_continual.py``, 16 train/16 dev/16 probation/32 locked,
184 hidden pytest checks) by training a fixed-rank-4 joint LoRA on all 16 gold
stream pairs with the continual-run regularizers and **no** gating/structural edits:

  task pairs      : all 16 gold stream pairs (joint over all stages)
  retention replay: 12-item audited QA bank + all 16 gold code pairs, weight .2
  anchor          : L2 penalty .01 to the pre-tune rank-4 snapshot
  steps / lr      : 32 steps, lr 1e-3, batch 1, seed+13 (same as static joint)
  no gating, no rollback, no growth/pruning after the fixed rank-4 start

It is evaluated on the same 32 locked tasks and audited retention probes, and
compared with the committed continual-run runs:
  * ablation - static_joint : effect of adding replay/anchor alone
  * nme - ablation          : remaining gain attributable to gating + structural edits
  * nme - static_joint      : total continual-run gain (from the committed summary)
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
    parser.add_argument("--static-joint-steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--replay-weight", type=float, default=0.2)
    parser.add_argument("--anchor-weight", type=float, default=0.01)
    parser.add_argument("--include-code-replay", action="store_true", default=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reference-summary",
        type=Path,
        default=ROOT / "results" / "hybrid_continual" / "qwen25_coder_14b" / "summary.json",
        help="committed continual-run summary for static-joint/NME comparisons (optional)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "hybrid_ablation_replay_anchor" / "summary.json",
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
    train_tasks = tasks_for_stages(suite["train"], stage_ids)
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

    # Fixed rank-4 joint adapter, exactly as static joint, then add the continual-run
    # replay bank (QA + gold code pairs, weight .2) and anchor (.01).
    backbone.load_adapter_state(v0, activate_name="v0")
    if int(backbone.rank) < int(args.max_rank):
        backbone.grow_rank(int(args.max_rank) - int(backbone.rank), seed=int(args.seed) + 9)
    before = backbone.snapshot_adapter(name="before_sj_replay_anchor")
    task_pairs = hce._make_sft_pairs(backbone, train_tasks)
    qa_replay_pairs = list(retention_ctx["replay_pairs"])
    gold_code_replay_pairs = hce._make_sft_pairs(backbone, train_tasks) if args.include_code_replay else []
    retention_pairs = qa_replay_pairs + gold_code_replay_pairs
    print(
        f"task pairs {len(task_pairs)} (all 16 gold stream pairs) | retention replay "
        f"{len(retention_pairs)} ({len(qa_replay_pairs)} QA + {len(gold_code_replay_pairs)} gold code) "
        f"weight {args.replay_weight} | anchor {args.anchor_weight} | steps {args.static_joint_steps}",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tune_res = backbone.tune(
        task_pairs,
        steps=int(args.static_joint_steps),
        lr=float(args.lr),
        batch_size=1,
        retention_examples=retention_pairs,
        retention_weight=float(args.replay_weight),
        anchor_state=before,
        anchor_weight=float(args.anchor_weight),
        weight_decay=float(args.weight_decay),
        max_length=int(args.max_seq_len),
        score_batch_size=1,
        seed=int(args.seed) + 13,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    training = {
        "steps": int(tune_res["steps"]),
        "n_params": int(tune_res["n_params"]),
        "rank": int(backbone.rank),
        "task_loss_before": float(tune_res["task_loss_before"]),
        "task_loss_after": float(tune_res["task_loss_after"]),
        "retention_loss_before": float(tune_res["retention_loss_before"]),
        "retention_loss_after": float(tune_res["retention_loss_after"]),
        "loss_history": [float(x) for x in tune_res.get("loss_history", [])],
        "seconds": float(tune_res["seconds"]),
        "peak_vram_gb": float(tune_res["peak_vram_gb"]),
        "n_task_pairs": int(len(task_pairs)),
        "n_qa_replay_pairs": int(len(qa_replay_pairs)),
        "n_gold_code_replay_pairs": int(len(gold_code_replay_pairs)),
        "n_retention_pairs_total": int(len(retention_pairs)),
        "replay_weight": float(args.replay_weight),
        "anchor_weight": float(args.anchor_weight),
        "lr": float(args.lr),
        "seed": int(args.seed) + 13,
        "data": "all 16 gold stream pairs jointly; replay = 12 audited QA pairs + 16 gold code pairs; anchor to pre-tune rank-4 snapshot",
    }
    print(
        f"trained in {training['seconds']:.1f}s (task loss {training['task_loss_before']:.4f}->{training['task_loss_after']:.4f}, "
        f"retention loss {training['retention_loss_before']:.4f}->{training['retention_loss_after']:.4f}, "
        f"peak VRAM {training['peak_vram_gb']:.2f} GB)",
        flush=True,
    )
    final_state = backbone.snapshot_adapter(name="static_joint_replay_anchor")
    backbone.save_adapter(final_state, out_dir / "adapter_static_joint_replay_anchor.pt")

    # Locked zero-shot eval + audited retention (same suite/protocol as continual-run).
    locked_ev = hce._eval_locked(backbone, locked_tasks, verifier, args, retention_ctx)
    locked_ret_full = locked_ev.pop("_retention_full", None)
    locked_ev["retention"] = (
        retention_fingerprint(locked_ret_full) if locked_ret_full is not None else {}
    )
    if locked_ret_full is not None:
        locked_ev["retention_records"] = locked_ret_full.get("mc_records", [])
    print(hce._fmt_eval("static_joint+replay+anchor", locked_ev["summary"]), flush=True)
    print(
        f"retention: capability {locked_ret_full['capability_correct']}/{locked_ret_full['capability_total']} "
        f"correct_nll {locked_ret_full['capability_correct_nll']:.4f} | "
        f"heldout QA {locked_ret_full['heldout_qa_loss']:.4f} | replay QA {locked_ret_full['replay_qa_loss']:.4f}",
        flush=True,
    )

    # Paired comparisons against the committed continual-run runs (same locked tasks).
    comparisons: dict = {}
    ref_path = Path(args.reference_summary)
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        ref_locked = tasks_for_stages(suite["locked"], stage_ids)
        ablation_rows = hce._rows_for_tasks(locked_ev["rows"], ref_locked)
        ref_rows = {}
        if "frozen_zero_shot" in ref.get("stages", {}):
            ref_rows["frozen_zero_shot"] = hce._rows_for_tasks(
                ref["stages"]["frozen_zero_shot"]["rows"], ref_locked
            )
        if "static_joint" in ref.get("stages", {}):
            ref_rows["static_joint"] = hce._rows_for_tasks(
                ref["stages"]["static_joint"]["rows"], ref_locked
            )
        nme_block = ref.get("nme_sleep_distill") or ref.get("stages", {}).get("nme_sleep_distill")
        if nme_block and "rows" in nme_block:
            ref_rows["nme_sleep_distill"] = hce._rows_for_tasks(
                nme_block["rows"], ref_locked
            )
        if "static_joint" in ref_rows:
            comparisons["ablation_minus_static_joint"] = hce._paired_compare(
                ref_rows["static_joint"], ablation_rows, ref_locked,
                n_boot=args.bootstrap_samples, seed=args.seed + 1100,
            )
        if "static_joint" in ref_rows and "nme_sleep_distill" in ref_rows:
            comparisons["nme_minus_static_joint_ref"] = hce._paired_compare(
                ref_rows["static_joint"], ref_rows["nme_sleep_distill"], ref_locked,
                n_boot=args.bootstrap_samples, seed=args.seed + 1200,
            )
        if "nme_sleep_distill" in ref_rows:
            comparisons["nme_minus_ablation"] = hce._paired_compare(
                ablation_rows, ref_rows["nme_sleep_distill"], ref_locked,
                n_boot=args.bootstrap_samples, seed=args.seed + 1300,
            )
        if "frozen_zero_shot" in ref_rows:
            comparisons["ablation_minus_frozen"] = hce._paired_compare(
                ref_rows["frozen_zero_shot"], ablation_rows, ref_locked,
                n_boot=args.bootstrap_samples, seed=args.seed + 1400,
            )
        ref_summary = {
            "frozen_zero_shot": ref.get("stages", {}).get("frozen_zero_shot", {}).get("summary"),
            "static_joint": ref.get("stages", {}).get("static_joint", {}).get("summary"),
            "nme_sleep_distill": (nme_block or {}).get("summary"),
        }
    else:
        ref_summary = {}

    payload = {
        "environment": "hybrid_ablation_static_joint_replay_anchor",
        "question": "How much of the continual run's NME locked gain comes from QA+code replay and anchor regularization versus gating + structural grow/prune edits?",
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
            "static_joint_steps": int(args.static_joint_steps),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "include_code_replay": bool(args.include_code_replay),
            "bootstrap_samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
            "protocol": "fixed rank 4; joint SFT on all 16 gold stream pairs (32 steps); retention replay = 12-item QA bank + 16 gold code pairs at weight .2; anchor L2 .01 to pre-tune rank-4 snapshot; no gating, no rollback, no grow/prune",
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
        "training": training,
        "locked": locked_ev,
        "reference_summaries": ref_summary,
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
