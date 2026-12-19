#!/usr/bin/env python3
"""Score composed stage adapters on the repo-API locked tasks (diagnostic).

Every ``--block STAGE=PATH[:START:END]`` names one stage's rank block: a whole
saved adapter, or rank components ``[START, END)`` of one (a grow-and-freeze
adapter holds stage A in ``[0, 4)`` and stage B in ``[4, 8)``).  Each
``--mode`` then scores the locked tasks with a different set of blocks
active, on one loaded model:

* ``base``      no adapter (the frozen model);
* ``sum``       every block at once (what a stacked adapter does);
* ``oracle``    each task gets only the block of its own stage (an upper
                bound for a router; a stage without a block gets the base);
* ``only:S``    the block of stage ``S`` for every task.

Blocks are stacked so the composed delta is exactly the sum of the chosen
blocks' own deltas (``nme.adapter_compose``).  Tasks are generated in
per-stage batches in every mode (``batch_groups``), so a task has the same
batch partners whichever blocks are active and mode differences are adapter
effects, not padding effects.  (The driver's own locked evaluation batches
all stages together, so its numbers can differ slightly from ``sum`` here.)
The verifier defaults to hash seeds 0,1,2, as in the pinned v0.3 runs.
Example, stage A adapter of a
finished run plus a stage-B candidate tuned from the frozen base::

    python scripts/compose_adapters_eval.py \\
        --block 0=results/.../stageA_v1.pt \\
        --block 1=results/.../candidate_adapters/s1_t0.pt \\
        --modes base,sum,oracle --out results/.../compose.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from nme.adapter_compose import slice_block, stack_blocks  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    REPO_API_FAMILIES,
    evaluate_repo_api_tasks,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    summarize_repo_api_rows,
    tasks_for_stages,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
# Same as scripts/repo_api_experiment.py (the saved adapters wrap these).
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def parse_block(spec: str) -> tuple[int, Path, tuple[int, int] | None]:
    """``STAGE=PATH`` or ``STAGE=PATH:START:END``."""
    if "=" not in spec:
        raise ValueError(f"--block {spec!r}: expected STAGE=PATH[:START:END]")
    stage_s, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return int(stage_s), Path(parts[0]), (int(parts[1]), int(parts[2]))
    return int(stage_s), Path(rest), None


def parse_modes(text: str, block_stages: set[int]) -> list[str]:
    modes = [m.strip() for m in str(text).split(",") if m.strip()]
    for mode in modes:
        if mode in ("base", "sum", "oracle"):
            continue
        if mode.startswith("only:") and mode[5:].isdigit() and int(mode[5:]) in block_stages:
            continue
        raise ValueError(f"unknown mode {mode!r} (base, sum, oracle, only:<stage with a block>)")
    return modes


def route(mode: str, task_stage: int, block_stages: list[int]) -> tuple[int, ...]:
    """Stages whose blocks are active for a task of ``task_stage``."""
    if mode == "base":
        return ()
    if mode == "sum":
        return tuple(block_stages)
    if mode == "oracle":
        return (task_stage,) if task_stage in block_stages else ()
    return (int(mode[5:]),)


SPLITS = ("dev", "extra_dev", "probation", "locked")


def parse_splits(text: str) -> list[str]:
    splits = [s.strip() for s in str(text).split(",") if s.strip()]
    bad = [s for s in splits if s not in SPLITS]
    if bad or not splits:
        raise ValueError(f"--splits {text!r}: choose from {','.join(SPLITS)}")
    return splits


def split_tasks(suite: dict, extra_dev: dict, splits: list[str], stage_ids: list[int]):
    """``[(split, task)]`` for the chosen splits and stages, split-major."""
    out = []
    for split in splits:
        if split == "extra_dev":
            tasks = [t for s in stage_ids for t in extra_dev.get(s, [])]
        else:
            tasks = tasks_for_stages(suite[split], stage_ids)
        out.extend((split, t) for t in tasks)
    return out


def batch_groups(mode: str, tasks, block_stages: list[int], splits=None) -> dict[tuple, list]:
    """``{(split, task stage, active stages): tasks}`` in task order."""
    groups: dict[tuple, list] = {}
    for i, task in enumerate(tasks):
        stage = int(task.stage)
        split = splits[i] if splits is not None else "locked"
        groups.setdefault((split, stage, route(mode, stage, block_stages)), []).append(task)
    return groups


def checks_by_stage(rows: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for r in rows:
        cell = out.setdefault(str(int(r["stage"])), [0, 0])
        cell[0] += int(r["tests_passed"])
        cell[1] += int(r["tests_total"])
    return dict(sorted(out.items()))


def checks_by_split(rows: list[dict]) -> dict[str, dict[str, list[int]]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(str(r.get("split", "locked")), []).append(r)
    return {split: checks_by_stage(rs) for split, rs in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--block", action="append", required=True, default=[])
    parser.add_argument("--modes", default="base,sum,oracle")
    parser.add_argument("--stages", default="", help="stages to score (default: all)")
    parser.add_argument(
        "--splits", default="locked",
        help="comma-separated task splits: dev, extra_dev (the --extended-dev tasks), "
        "probation, locked (default: locked)",
    )
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--verifier-hash-seeds", default="0,1,2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    try:
        blocks_spec = [parse_block(s) for s in args.block]
        stages_with_blocks = [s for s, _p, _r in blocks_spec]
        if len(set(stages_with_blocks)) != len(stages_with_blocks):
            raise ValueError("one --block per stage")
        modes = parse_modes(args.modes, set(stages_with_blocks))
        splits = parse_splits(args.splits)
        for _s, path, _r in blocks_spec:
            if not path.is_file():
                raise ValueError(f"file not found: {path}")
    except ValueError as exc:
        parser.error(str(exc))
    stage_ids = (
        [int(s) for s in args.stages.split(",") if s.strip()]
        if args.stages else list(range(len(REPO_API_FAMILIES)))
    )
    hash_seeds = [int(s) for s in str(args.verifier_hash_seeds).split(",") if s.strip()]
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout), hash_seeds=hash_seeds or None)
    suite = make_repo_api_suite()
    pairs = split_tasks(suite, make_repo_api_extra_dev(), splits, stage_ids)
    tasks = [t for _s, t in pairs]
    task_splits = [s for s, _t in pairs]
    split_of = {t.task_id: s for s, t in pairs}

    blocks = {}
    for stage, path, rng in blocks_spec:
        state = HybridLlmBackbone.load_adapter_file(path)
        if rng is None and int(state.rank) > int(args.adapter_rank):
            print(
                f"WARNING: --block {stage}={path} has rank {state.rank} > "
                f"--adapter-rank {args.adapter_rank} and no :START:END range; a "
                "grown adapter holds several stages' blocks and would be counted whole",
                flush=True,
            )
        if rng is not None:
            state = slice_block(state, rng[0], rng[1], name=f"s{stage}:{path.name}[{rng[0]}:{rng[1]}]")
        else:
            state = slice_block(state, 0, int(state.rank), name=f"s{stage}:{path.name}")
        blocks[stage] = state
    block_stages = sorted(blocks)
    template = blocks[block_stages[0]]

    t0 = time.perf_counter()
    backbone = HybridLlmBackbone.load(
        HybridBackboneConfig(
            model_id=args.model_id,
            load_in_4bit=True,
            local_files_only=True,
            compute_dtype="float16",
            adapter_rank=int(args.adapter_rank),
            adapter_alpha=float(args.adapter_alpha),
            target_modules=tuple(m for m in args.target_modules.split(",") if m),
            max_seq_len=int(args.max_seq_len),
            gradient_checkpointing=True,
        )
    )
    print(f"loaded {args.model_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    result: dict = {
        "config": {
            "blocks": [
                {"stage": s, "path": str(p), "range": list(r) if r else None,
                 "rank": int(blocks[s].rank)}
                for s, p, r in blocks_spec
            ],
            "modes": modes,
            "stages": stage_ids,
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "verifier_hash_seeds": hash_seeds,
            "splits": splits,
            "batching": "per (split, task stage), same in every mode",
            "model_id": args.model_id,
        },
        "modes": {},
    }
    for mode in modes:
        rows_by_id: dict[str, dict] = {}
        t_mode = time.perf_counter()
        for (_split, _stage, active), group in batch_groups(
            mode, tasks, block_stages, task_splits
        ).items():
            state = stack_blocks([blocks[s] for s in active], template=template, name=f"{mode}:{active}")
            backbone.load_adapter_state(state, activate_name=f"{mode}:{active}")
            rows, _gen_s, _peak = evaluate_repo_api_tasks(
                backbone, group, verifier,
                max_new_tokens=int(args.max_new_tokens), batch_size=int(args.batch_size),
            )
            for r in rows:
                r["active_blocks"] = list(active)
                r["split"] = split_of[r["task_id"]]
                rows_by_id[r["task_id"]] = r
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows = [rows_by_id[t.task_id] for t in tasks]
        keep = (
            "task_id", "split", "stage", "tests_passed", "tests_total", "outcomes", "code",
            "active_blocks",
        )
        result["modes"][mode] = {
            # Per split: never mix dev and locked numbers in one summary.
            "summary_by_split": {
                split: summarize_repo_api_rows([r for r in rows if r["split"] == split])
                for split in splits
            },
            "checks_by_split": checks_by_split(rows),
            "seconds": float(time.perf_counter() - t_mode),
            "rows": [{k: r.get(k) for k in keep} for r in rows],
        }
        by = " | ".join(
            f"{split} " + " ".join(f"s{s} {p}/{t}" for s, (p, t) in cells.items())
            for split, cells in result["modes"][mode]["checks_by_split"].items()
        )
        print(f"{mode:<10} {by}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
