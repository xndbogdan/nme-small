#!/usr/bin/env python3
"""Export one stage's sleep pairs from a run's episode log (step 3, E0).

    python scripts/export_stage_pairs.py \\
        --episodes results/repo_api_work/v07b_route_seed1/sleep_episodes.jsonl \\
        --stage 0 --model-id Qwen/Qwen2.5-Coder-7B-Instruct \\
        --summary results/repo_api_work/v07b_route_seed1/summary.json \\
        --out results/repo_api_work/v07b_e0_pairs_seed1/stageA_pairs.jsonl

Writes the pairs the runner tunes stage ``--stage`` on: every verified
episode of that stage (``SleepEpisode.verified``: a real verifier pass and a
non-empty prompt and completion; stream and practice episodes alike), in log
order, each turned into ``(prompt, completion)`` by the runner's own
``IdleSleepRunner._episode_pair``, which appends the tokenizer's EOS unless
the completion already ends with it.  The log is read with ``read_episodes``,
as the runner reads it (malformed lines are skipped).

Each output line is ``{"completion": ..., "prompt": ...}`` (the store's
``promoted_replay.jsonl`` format, written the same way), the format
``--init-promoted-pairs`` (``_read_pairs_jsonl``) and
``compose_adapters_eval.py --pairs-a/--pairs-b`` read.

Only the tokenizer is loaded (local files, CPU), for its EOS token.
``--summary`` (the run's ``summary.json``) also checks that the exported
episodes are exactly the ones the run's stage cycle trained on
(``stage_history[].sleep_cycles[0].episode_ids``): a fresh run's single
sleep cycle per stage tunes on all of that stage's verified episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nme.idle_sleep import IdleSleepRunner, SleepEpisode, read_episodes  # noqa: E402


def load_tokenizer(model_id: str, *, local_files_only: bool = True):
    """The tokenizer ``HybridLlmBackbone`` loads (no model, no GPU)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(model_id), trust_remote_code=False, local_files_only=bool(local_files_only)
    )


def stage_episodes(episodes_path: Path, stage: int) -> list[SleepEpisode]:
    """Verified episodes of ``stage``, in log order (the runner's batch)."""
    return [
        e for e in read_episodes(episodes_path) if e.verified and int(e.stage) == int(stage)
    ]


def episode_pair(episode: SleepEpisode, tokenizer) -> tuple[str, str]:
    """``IdleSleepRunner._episode_pair`` itself (it reads only the backbone's
    tokenizer), so the EOS rule cannot drift from the runner's."""
    holder = SimpleNamespace(backbone=SimpleNamespace(tokenizer=tokenizer))
    return IdleSleepRunner._episode_pair(holder, episode)


def export_stage_pairs(episodes_path: Path, stage: int, tokenizer) -> tuple[list[tuple[str, str]], list[SleepEpisode]]:
    episodes = stage_episodes(Path(episodes_path), int(stage))
    return [episode_pair(e, tokenizer) for e in episodes], episodes


def summary_episode_ids(summary: dict, stage: int) -> list[str] | None:
    """Episode ids of the stage's first sleep cycle in a run summary (None if
    the summary has no such cycle)."""
    history = (summary.get("nme") or {}).get("stage_history") or []
    for entry in history:
        if int(entry.get("stage", -1)) != int(stage):
            continue
        for cycle in entry.get("sleep_cycles") or []:
            if cycle.get("event") == "sleep_cycle":
                return [str(i) for i in cycle.get("episode_ids") or []]
    return None


def check_against_summary(summary: dict, stage: int, episodes: list[SleepEpisode]) -> None:
    want = summary_episode_ids(summary, stage)
    if want is None:
        raise ValueError(f"--summary has no stage-{stage} sleep cycle to check against")
    got = [e.episode_id for e in episodes]
    if got != want:
        raise ValueError(
            f"stage {stage}: the log's verified episodes {got} are not the ones the run's "
            f"sleep cycle trained on {want}"
        )


def write_pairs(path: Path, pairs: list[tuple[str, str]]) -> None:
    """One ``{"completion", "prompt"}`` object per line, as
    ``AdapterStore.append_promoted_pairs`` writes them (sorted keys)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps({"prompt": str(p), "completion": str(c)}, sort_keys=True) + "\n"
        for p, c in pairs
    )
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=Path, required=True, help="a run's sleep_episodes.jsonl")
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--model-id", required=True, help="the run's model (its tokenizer's EOS)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="the run's summary.json: check the exported episodes are the "
                        "stage cycle's training batch")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.episodes.is_file():
        parser.error(f"file not found: {args.episodes}")
    if args.summary is not None and not args.summary.is_file():
        parser.error(f"file not found: {args.summary}")
    if args.stage < 0:
        parser.error("--stage must be >= 0")
    tokenizer = load_tokenizer(args.model_id)
    eos = getattr(tokenizer, "eos_token", None)
    if not eos:
        parser.error(f"{args.model_id}: the tokenizer has no eos_token")
    pairs, episodes = export_stage_pairs(args.episodes, args.stage, tokenizer)
    if not pairs:
        parser.error(f"{args.episodes}: no verified stage-{args.stage} episodes")
    if args.summary is not None:
        try:
            check_against_summary(
                json.loads(args.summary.read_text(encoding="utf-8")), args.stage, episodes
            )
        except ValueError as exc:
            parser.error(str(exc))
    write_pairs(args.out, pairs)
    by_source: dict[str, int] = {}
    for e in episodes:
        by_source[e.source] = by_source.get(e.source, 0) + 1
    print(
        f"wrote {len(pairs)} stage-{args.stage} pairs to {args.out} "
        f"(by source {dict(sorted(by_source.items()))}; eos {eos!r}"
        + ("; matches the summary's sleep cycle" if args.summary is not None else "")
        + ")",
        flush=True,
    )


if __name__ == "__main__":
    main()
