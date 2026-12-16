#!/usr/bin/env python3
"""Lightweight local idle sleep-distillation runner (Qwen2.5-Coder-14B + NME LoRA).

Subcommands
-----------
  log-episode   verify a fixed Python slice with real pytest and append a
                ``(prompt, diff, verifier_pass)`` record to the episode log
  status        show the active adapter, pending verified episodes and history
  run-once      if the machine is idle (no other GPU process, enough free VRAM,
                low CPU load), load the frozen 4-bit backbone, distill pending
                verified episodes into a candidate adapter, gate it on held-out
                real-pytest tasks + audited retention probes, and promote or
                roll back.  Busy resources => report and exit without loading.
  daemon        poll, and run sleep cycles asynchronously whenever idle

Examples
--------
  # log a verified real-world repair (real pytest runs; only a pass is trained on)
  python scripts/idle_sleep_runner.py log-episode \
      --realworld-task-id train_retention_probe_000_... --solution-file fixed.py

  # check status / what would happen, without touching the GPU
  python scripts/idle_sleep_runner.py status
  python scripts/idle_sleep_runner.py run-once --dry-run

  # run one gated sleep cycle (refuses if another process holds the GPU)
  python scripts/idle_sleep_runner.py run-once

  # background daemon, polling every 5 minutes
  python scripts/idle_sleep_runner.py daemon --poll-seconds 300
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from nme.hybrid_bugfix import RealPytestVerifier, make_retention_examples  # noqa: E402
from nme.hybrid_continual import make_capability_probe, make_heldout_qa_probe  # noqa: E402
from nme.hybrid_realworld import (  # noqa: E402
    REALWORLD_SYSTEM_PROMPT,
    build_realworld_messages,
    evaluate_realworld_tasks,
    make_realworld_suite,
    tasks_for_stages,
    verify_realworld_solution,
)
from nme.hybrid_retention import evaluate_retention  # noqa: E402
from nme.idle_sleep import (  # noqa: E402
    AdapterStore,
    IdleSleepConfig,
    IdleSleepRunner,
    SleepEpisode,
    append_episode,
    check_idle,
    list_gpu_processes,
    make_patch_diff,
    new_episode_id,
    read_episodes,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
LOCAL_SYSTEM_PROMPT = REALWORLD_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Prompt formatting (tokenizer-only; no model weights needed to log an episode)
# ---------------------------------------------------------------------------
def _load_tokenizer(model_id: str, *, local_files_only: bool = True):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, local_files_only=bool(local_files_only))


def _format_messages(tokenizer, messages: list[dict[str, str]]) -> str:
    """Same formatting as HybridLlmBackbone.format_prompt."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": m["role"], "content": m["content"]} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
        )
    parts = [
        "You are a concise Python programming assistant. Answer only with the requested code or text."
    ]
    for m in messages:
        parts.append(f"### {m['role'].capitalize()}:\n{m['content']}")
    parts.append("### Response:")
    return "\n".join(parts)


def _local_messages(buggy_code: str, tests_code: str) -> list[dict[str, str]]:
    content = (
        "Fix the bug(s) in this Python module so all tests pass.\n"
        "Return ONLY the repaired definitions (plus any needed imports/constants) "
        "in one ```python code block. Do not include tests and do not explain. "
        "Keep the exact function/class names and signatures.\n\n"
        "Buggy code:\n```python\n"
        + buggy_code.strip()
        + "\n```\n\n"
        "Visible tests (these currently fail):\n```python\n"
        + tests_code.strip()
        + "\n```"
    )
    return [
        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _fenced(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


# ---------------------------------------------------------------------------
# log-episode
# ---------------------------------------------------------------------------
def cmd_log_episode(args) -> int:
    solution = Path(args.solution_file).read_text(encoding="utf-8")
    verifier = RealPytestVerifier(timeout=float(args.timeout))
    metadata: dict = {"attempts": int(args.attempts)}

    if args.realworld_task_id:
        suite = make_realworld_suite()
        matches = [
            t
            for tasks in suite.values()
            for t in tasks
            if t.task_id == args.realworld_task_id
        ]
        if not matches:
            raise SystemExit(f"unknown real-world task id: {args.realworld_task_id}")
        task = matches[0]
        res = verify_realworld_solution(solution, task, hidden=False, verifier=verifier)
        tokenizer = _load_tokenizer(args.model_id, local_files_only=not args.allow_download)
        prompt = _format_messages(tokenizer, build_realworld_messages(task))
        diff = make_patch_diff(task.buggy_code, solution, filename=f"{task.family}.py")
        task_id = task.task_id
        stage = int(task.stage)
        metadata.update(
            {
                "family": task.family,
                "split": task.split,
                "variant": int(task.variant),
                "source_path": task.source_path,
                "realworld_task": True,
            }
        )
    else:
        if not (args.task_id and args.stage is not None and args.buggy_file and args.tests_file):
            raise SystemExit(
                "custom episodes need --task-id, --stage, --buggy-file, --solution-file and --tests-file "
                "(or use --realworld-task-id)"
            )
        buggy = Path(args.buggy_file).read_text(encoding="utf-8")
        tests = Path(args.tests_file).read_text(encoding="utf-8")
        res = verifier.verify(solution, tests)
        if args.prompt_file:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        else:
            tokenizer = _load_tokenizer(args.model_id, local_files_only=not args.allow_download)
            prompt = _format_messages(tokenizer, _local_messages(buggy, tests))
        diff = make_patch_diff(buggy, solution, filename=args.filename)
        task_id = str(args.task_id)
        stage = int(args.stage)
        metadata.update({"custom_task": True, "tests_file": str(args.tests_file)})

    episode = SleepEpisode(
        episode_id=new_episode_id(task_id),
        task_id=task_id,
        stage=stage,
        prompt=prompt,
        completion=_fenced(solution),
        diff=diff,
        verifier_pass=bool(res.passed),
        verifier_score=float(res.score),
        verifier_tests_passed=int(res.tests_passed),
        verifier_tests_total=int(res.tests_total),
        source="idle_sleep_cli",
        metadata=metadata,
    )
    written = append_episode(args.episodes, episode)
    out = {
        "logged": True,
        "episode_id": written.episode_id,
        "task_id": written.task_id,
        "stage": written.stage,
        "verifier_pass": bool(res.passed),
        "verifier_score": float(res.score),
        "tests_passed": int(res.tests_passed),
        "tests_total": int(res.tests_total),
        "episodes_path": str(Path(args.episodes)),
    }
    print(json.dumps(out, indent=2))
    if args.require_pass and not res.passed:
        return 2
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
def _pending_verified(args) -> tuple[list[SleepEpisode], list[SleepEpisode]]:
    store = AdapterStore(args.state_dir)
    processed = store.load_processed()
    episodes = read_episodes(args.episodes)
    verified = [e for e in episodes if e.verified]
    pending = [e for e in verified if e.episode_id not in processed]
    return pending, episodes


def cmd_status(args) -> int:
    store = AdapterStore(args.state_dir)
    pending, episodes = _pending_verified(args)
    history = store.read_history()
    tail = []
    for rec in history[-10:]:
        item = {
            "event": rec.get("event"),
            "timestamp": rec.get("timestamp"),
            "stage": rec.get("stage"),
            "active_before": rec.get("active_before"),
            "active_after": rec.get("active_after"),
            "promoted": rec.get("promoted"),
        }
        if "tune_attempts" in rec:
            item["tune_statuses"] = [a.get("status") for a in rec.get("tune_attempts", [])]
        tail.append(item)
    out = {
        "state_dir": str(store.root),
        "episodes_path": str(Path(args.episodes)),
        "active": store.active_info(),
        "episodes_total": len(episodes),
        "episodes_verified": sum(1 for e in episodes if e.verified),
        "episodes_processed": len(store.load_processed()),
        "episodes_pending": len(pending),
        "pending_stages": sorted({int(e.stage) for e in pending}),
        "promoted_replay_pairs": len(store.load_promoted_pairs()),
        "adapter_files": sorted(p.name for p in store.adapters_dir.glob("*.pt")),
        "history_events": len(history),
        "history_tail": tail,
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# Backbone / runner construction
# ---------------------------------------------------------------------------
def _load_backbone(args, max_seq_len: int):
    import torch

    from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone

    cfg = HybridBackboneConfig(
        model_id=args.model_id,
        load_in_4bit=True,
        local_files_only=not args.allow_download,
        compute_dtype="float16",
        adapter_rank=int(args.adapter_rank),
        adapter_alpha=float(args.adapter_alpha),
        max_seq_len=int(max_seq_len),
        gradient_checkpointing=True,
    )
    backbone = HybridLlmBackbone.load(cfg)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return backbone


def _build_runner(backbone, args, *, logger=None) -> IdleSleepRunner:
    suite = make_realworld_suite()
    stage_ids = list(range(max(1, min(int(args.stage_limit), 4))))
    suite = {split: tasks_for_stages(tasks, stage_ids) for split, tasks in suite.items()}
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout))
    gate_tasks_by_stage = {s: tasks_for_stages(suite["dev"], [s]) for s in stage_ids}
    probation_tasks_by_stage = {s: tasks_for_stages(suite["probation"], [s]) for s in stage_ids}
    capability_items = make_capability_probe()
    heldout_examples = make_heldout_qa_probe()
    replay_pairs = [
        backbone.format_sft_pair(msgs, ans) for msgs, ans in make_retention_examples()
    ]
    heldout_pairs = [
        backbone.format_sft_pair([{"role": "user", "content": q}], a)
        for q, a in heldout_examples
    ]

    def gate_eval(bb, tasks):
        rows, _gen_s, _peak = evaluate_realworld_tasks(
            bb,
            tasks,
            verifier,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
        )
        return rows

    def retention_eval(bb):
        return evaluate_retention(
            bb,
            capability_items,
            replay_pairs,
            heldout_pairs,
            max_length=512,
            batch_size=int(args.batch_size),
        )

    cfg = IdleSleepConfig(
        state_dir=args.state_dir,
        episodes_path=args.episodes,
        tune_steps=int(args.tune_steps),
        tune_attempts=int(args.tune_attempts),
        lr=float(args.lr),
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
        allow_grow=False,
        max_rank=int(args.max_rank),
        allow_prune=False,
        min_rank=int(args.min_rank),
        min_free_gb=float(args.min_free_gb),
        max_cpu_load=float(args.max_cpu_load),
    )
    return IdleSleepRunner(
        backbone,
        config=cfg,
        gate_eval=gate_eval,
        retention_eval=retention_eval,
        gate_tasks_by_stage=gate_tasks_by_stage,
        probation_tasks_by_stage=probation_tasks_by_stage,
        replay_pairs=replay_pairs,
        logger=logger or (lambda msg: print(msg, file=sys.stderr, flush=True)),
    )


def _unload_backbone(backbone) -> None:
    try:
        import torch

        del backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _idle_preflight(args, store: AdapterStore) -> tuple[object, dict]:
    status = check_idle(
        min_free_gb=float(args.min_free_gb),
        max_cpu_load=float(args.max_cpu_load),
        require_no_other_gpu_processes=True,
    )
    return status, {
        "idle": status.idle,
        "reasons": status.reasons,
        "details": status.details,
    }


def _has_work(args, store: AdapterStore, pending: list[SleepEpisode]) -> bool:
    if pending:
        return True
    info = store.active_info()
    active = str((info or {}).get("active", "v0"))
    return bool(
        (args.allow_prune or args.prune_at_end)
        and active != "v0"
        and not store.consolidation_done()
    )


# ---------------------------------------------------------------------------
# run-once / daemon
# ---------------------------------------------------------------------------
def cmd_run_once(args) -> int:
    store = AdapterStore(args.state_dir)
    pending, episodes = _pending_verified(args)
    work = _has_work(args, store, pending)
    idle_status, idle_payload = _idle_preflight(args, store)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "event": "would_run" if (work and idle_status.idle) else (
                        "skipped_busy" if (work and not idle_status.idle) else "no_episodes"
                    ),
                    "idle": idle_payload,
                    "episodes_total": len(episodes),
                    "episodes_pending": len(pending),
                    "pending_stages": sorted({int(e.stage) for e in pending}),
                    "active": store.active_info(),
                    "gpu_processes": [
                        p for p in list_gpu_processes() if int(p.get("pid", -1)) != os.getpid()
                    ],
                },
                indent=2,
            )
        )
        return 0

    if not work:
        print(json.dumps({"event": "no_episodes", "episodes_pending": 0, "active": store.active_info()}, indent=2))
        return 0
    if not idle_status.idle:
        print(json.dumps({"event": "skipped_busy", **idle_payload}, indent=2))
        return 0

    print(
        f"idle check passed (free {idle_status.details.get('gpu_free_gb')} GB, "
        f"load {idle_status.details.get('cpu_load_1m')}); loading {args.model_id} ...",
        file=sys.stderr,
        flush=True,
    )
    backbone = _load_backbone(args, args.max_seq_len)
    try:
        runner = _build_runner(backbone, args)
        allow_grow = True if args.allow_grow else None
        allow_prune = True if (args.allow_prune or args.prune_at_end) else None
        record = runner.run_once(
            check_resources=False,
            allow_grow=allow_grow,
            allow_prune=allow_prune,
        )
        print(json.dumps(record, indent=2, default=str))
    finally:
        _unload_backbone(backbone)
    return 0


def cmd_daemon(args) -> int:
    store = AdapterStore(args.state_dir)
    cycles = 0
    poll = max(0.05, float(args.poll_seconds))
    print(
        f"idle sleep daemon: state={store.root} episodes={args.episodes} poll={poll}s",
        file=sys.stderr,
        flush=True,
    )
    while int(args.max_cycles) <= 0 or cycles < int(args.max_cycles):
        pending, _episodes = _pending_verified(args)
        if not _has_work(args, store, pending):
            time.sleep(poll)
            continue
        status, payload = _idle_preflight(args, store)
        if not status.idle:
            print(json.dumps({"event": "skipped_busy", **payload}), flush=True)
            time.sleep(poll)
            continue
        print(
            f"idle: starting sleep cycles for {len(pending)} pending verified episodes",
            file=sys.stderr,
            flush=True,
        )
        try:
            backbone = _load_backbone(args, args.max_seq_len)
        except Exception as exc:
            print(json.dumps({"event": "load_failed", "error": repr(exc)}), flush=True)
            time.sleep(poll)
            continue
        try:
            runner = _build_runner(backbone, args)
            while int(args.max_cycles) <= 0 or cycles < int(args.max_cycles):
                record = runner.run_once(
                    check_resources=False,
                    allow_grow=True if args.allow_grow else None,
                    allow_prune=True if (args.allow_prune or args.prune_at_end) else None,
                )
                if record.get("event") not in ("sleep_cycle", "sleep_consolidate"):
                    break
                cycles += 1
                print(json.dumps(record, default=str), flush=True)
        finally:
            _unload_backbone(backbone)
        if int(args.max_cycles) > 0 and cycles >= int(args.max_cycles):
            break
        time.sleep(poll)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-dir", default=str(ROOT / "results" / "idle_sleep" / "state"))
    parser.add_argument("--episodes", default=str(ROOT / "results" / "idle_sleep" / "episodes.jsonl"))
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--seed", type=int, default=0)


def _add_sleep_args(parser: argparse.ArgumentParser) -> None:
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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--replay-weight", type=float, default=0.2)
    parser.add_argument("--anchor-weight", type=float, default=0.01)
    parser.add_argument("--retention-tolerance", type=float, default=0.0625)
    parser.add_argument("--retention-nll-tolerance", type=float, default=0.15)
    parser.add_argument("--edit-margin", type=float, default=0.05)
    parser.add_argument("--old-stage-margin", type=float, default=0.15)
    parser.add_argument("--promotion-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--min-free-gb", type=float, default=13.0)
    parser.add_argument("--max-cpu-load", type=float, default=2.0)
    parser.add_argument("--allow-grow", action="store_true")
    parser.add_argument("--allow-prune", action="store_true", help="prune once per active-adapter generation")
    parser.add_argument("--prune-at-end", action="store_true", help="run a final one-rank prune after pending episodes")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_log = sub.add_parser("log-episode", help="verify a repair with pytest and log the episode")
    _add_model_args(p_log)
    p_log.add_argument("--realworld-task-id", default=None)
    p_log.add_argument("--task-id", default=None)
    p_log.add_argument("--stage", type=int, default=None)
    p_log.add_argument("--buggy-file", default=None)
    p_log.add_argument("--solution-file", required=True)
    p_log.add_argument("--tests-file", default=None)
    p_log.add_argument("--prompt-file", default=None)
    p_log.add_argument("--filename", default="solution.py")
    p_log.add_argument("--attempts", type=int, default=1)
    p_log.add_argument("--timeout", type=float, default=15.0)
    p_log.add_argument("--require-pass", action="store_true")
    p_log.set_defaults(func=cmd_log_episode)

    p_status = sub.add_parser("status", help="show adapter store / pending episodes")
    _add_model_args(p_status)
    p_status.set_defaults(func=cmd_status)

    p_once = sub.add_parser("run-once", help="run one idle-gated sleep cycle")
    _add_model_args(p_once)
    _add_sleep_args(p_once)
    p_once.add_argument("--dry-run", action="store_true")
    p_once.set_defaults(func=cmd_run_once)

    p_daemon = sub.add_parser("daemon", help="poll and run sleep cycles when idle")
    _add_model_args(p_daemon)
    _add_sleep_args(p_daemon)
    p_daemon.add_argument("--poll-seconds", type=float, default=60.0)
    p_daemon.add_argument("--max-cycles", type=int, default=0)
    p_daemon.set_defaults(func=cmd_daemon)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
