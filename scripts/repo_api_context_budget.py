#!/usr/bin/env python3
"""Repo-API context-budget baseline: when does an adapter beat in-context API?

The repo-API experiment compares the promoted adapter with a frozen model that
never sees the ``nme.idle_sleep`` API source.  That leaves out the baseline a
practical system would use: the frozen model with the API source in its prompt.
This script fills that gap and then shrinks the context budget, to test the
one case where a weight edit could beat retrieval -- the API does not fit.

Policies, all evaluated zero-shot on the same held-out tasks with real hidden
pytest (greedy decoding, no retries):

  * ``frozen``  : frozen v0 adapter;
  * ``adapter`` : the promoted adapter from a finished repo-API run (``--adapter``).

Context conditions (fraction of the stage's API excerpt kept in the prompt,
head-truncated by token count, i.e. what a naive context budget would cut):

  * ``api_0``   : no API source (the committed protocol; reproduces its numbers);
  * ``api_25`` / ``api_50`` / ``api_75`` : truncated API source;
  * ``api_100`` : full API source.

Only the ``locked`` split is clean for the adapter (its dev/probation tasks
selected the promotion).  Dev/probation rows are reported separately.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_nme import paired_bootstrap_ci  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    REPO_API_FAMILIES,
    api_excerpt,
    build_repo_api_prompt,
    evaluate_repo_api_tasks,
    make_repo_api_suite,
    suite_fingerprint,
    summarize_repo_api_rows,
)
from nme.idle_sleep import check_idle  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
TRUNCATION_MARK = "\n# ... (rest of the API omitted: context budget exhausted)"


def truncate_excerpt(tokenizer, excerpt: str, fraction: float) -> tuple[str, int, int]:
    """Keep the first ``fraction`` of the excerpt's tokens; return text + counts."""
    ids = tokenizer(excerpt, add_special_tokens=False).input_ids
    total = len(ids)
    if fraction >= 1.0:
        return excerpt, total, total
    keep = int(round(total * max(0.0, float(fraction))))
    if keep <= 0:
        return "", 0, total
    text = tokenizer.decode(ids[:keep], skip_special_tokens=True)
    return text.rstrip() + TRUNCATION_MARK, keep, total


def with_api_budget(tokenizer, task, fraction: float):
    excerpt, kept, total = truncate_excerpt(tokenizer, api_excerpt(task.stage), fraction)
    return replace(task, api_excerpt=excerpt), kept, total


def _task_metric(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, default=None,
                        help="promoted adapter .pt from a finished repo-API run (e.g. idle_sleep_state/adapters/v1.pt); "
                             "omit to evaluate only the frozen model")
    parser.add_argument("--splits", default="locked,dev_probation",
                        help="comma-separated subset of: locked, dev_probation")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--fractions", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "results" / "repo_api_context" / "qwen25_coder_14b" / "summary.json",
    )
    args = parser.parse_args()
    fractions = [float(x) for x in str(args.fractions).split(",") if x.strip()]

    status = check_idle()
    if not status.idle:
        raise SystemExit(f"GPU/CPU busy, not starting: {status.reasons} {status.details}")

    t_total = time.perf_counter()
    suite = make_repo_api_suite()
    splits = {
        "locked": list(suite["locked"]),
        "dev_probation": list(suite["dev"]) + list(suite["probation"]),
    }
    wanted = [x.strip() for x in str(args.splits).split(",") if x.strip()]
    unknown = [x for x in wanted if x not in splits]
    if unknown or not wanted:
        raise SystemExit(f"--splits must name locked and/or dev_probation, got {args.splits!r}")
    splits = {name: splits[name] for name in wanted}
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout))
    backbone = HybridLlmBackbone.load(
        HybridBackboneConfig(
            model_id=args.model_id,
            load_in_4bit=True,
            local_files_only=True,
            compute_dtype="float16",
            adapter_rank=int(args.adapter_rank),
            adapter_alpha=float(args.adapter_alpha),
            target_modules=TARGET_MODULES,
            max_seq_len=int(args.max_seq_len),
            gradient_checkpointing=False,
        )
    )
    v0 = backbone.adapter_bank["v0"]
    policies = {"frozen": v0}
    promoted = None
    if args.adapter is not None:
        promoted = HybridLlmBackbone.load_adapter_file(args.adapter)
        policies["adapter"] = promoted

    payload: dict = {
        "environment": "repo_api_context_budget",
        "config": {
            "model_id": args.model_id,
            "policies": list(policies),
            "splits": list(splits),
            "adapter_file": args.adapter.name if promoted is not None else None,
            "adapter_rank": int(promoted.rank) if promoted is not None else None,
            "adapter_metadata": dict(promoted.metadata) if promoted is not None else {},
            "fractions": fractions,
            "max_seq_len": int(args.max_seq_len),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "protocol": "zero-shot greedy generation, no retries, hidden real pytest; API excerpt head-truncated to a fraction of its tokens; visible tests never shown",
        },
        "suite": suite_fingerprint(suite),
        "api_excerpt_tokens": {
            str(stage): len(backbone.tokenizer(api_excerpt(stage), add_special_tokens=False).input_ids)
            for stage in range(len(REPO_API_FAMILIES))
        },
        "results": {},
    }

    for policy, state in policies.items():
        backbone.load_adapter_state(state, activate_name=policy)
        for fraction in fractions:
            cond = f"api_{int(round(fraction * 100))}"
            for split, base_tasks in splits.items():
                tasks, kept_tokens, prompt_tokens = [], [], []
                for task in base_tasks:
                    t, kept, _total = with_api_budget(backbone.tokenizer, task, fraction)
                    tasks.append(t)
                    kept_tokens.append(kept)
                    prompt = build_repo_api_prompt(backbone, t)
                    prompt_tokens.append(
                        len(backbone.tokenizer(prompt, add_special_tokens=False).input_ids)
                    )
                if max(prompt_tokens) > int(args.max_seq_len):
                    raise SystemExit(
                        f"{policy}/{cond}/{split}: prompt of {max(prompt_tokens)} tokens exceeds "
                        f"--max-seq-len {args.max_seq_len}; raise it so prompts are not cut silently"
                    )
                rows, gen_s, peak = evaluate_repo_api_tasks(
                    backbone, tasks, verifier,
                    max_new_tokens=int(args.max_new_tokens), batch_size=int(args.batch_size),
                )
                summary = summarize_repo_api_rows(rows)
                entry = {
                    "policy": policy,
                    "api_fraction": fraction,
                    "split": split,
                    "summary": summary,
                    "api_tokens_kept": kept_tokens,
                    "prompt_tokens": prompt_tokens,
                    "generation_seconds": gen_s,
                    "peak_vram_gb": peak,
                    "rows": rows,
                }
                payload["results"][f"{policy}/{cond}/{split}"] = entry
                print(
                    f"{policy:8s} {cond:8s} {split:14s} pass {sum(1 for r in rows if r['passed'])}/{summary['n_tasks']} "
                    f"checks {summary['passed_checks']}/{summary['total_checks']} "
                    f"prompt<= {max(prompt_tokens)} tok  ({gen_s:.0f}s)",
                    flush=True,
                )
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))

    # Paired task-level bootstrap (locked only): adapter without API vs frozen at each budget.
    comparisons = {}
    adapter_blind = payload["results"].get("adapter/api_0/locked", {}).get("rows")
    for fraction in fractions if adapter_blind else []:
        cond = f"api_{int(round(fraction * 100))}"
        frozen_rows = payload["results"][f"frozen/{cond}/locked"]["rows"]
        comparisons[f"adapter_api_0_minus_frozen_{cond}"] = {
            metric: paired_bootstrap_ci(
                _task_metric(frozen_rows, key), _task_metric(adapter_blind, key),
                n_boot=int(args.bootstrap_samples), seed=int(args.seed) + 100,
            )
            for metric, key in (("pass", "passed"), ("score", "score"))
        }
    payload["comparisons_locked_task_bootstrap"] = comparisons
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    if torch.cuda.is_available():
        payload["final_peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote {args.out} in {payload['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
