#!/usr/bin/env python
"""Score saved KV cartridges on tasks that need both repo APIs (v0.6).

Trains and builds nothing.  Rules and tasks: ``nme/cross_api.py`` and section
17 of docs/EXPERIMENTS.md.

  --phase 0          both documents in the prompt, nothing, and each cartridge
                     alone; writes the go / stop record (--decision)
  --phase 1          both cartridges in one prompt; needs a "go" record of the
                     same tasks, and reuses phase 0's scores for the verdict
  --phase reference  both documents in the prompt of another model (--model-id)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cartridge_compose_eval as cce  # noqa: E402
import repo_api_experiment as drv  # noqa: E402
from nme import cross_api as ca  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import build_repo_api_prompt, make_repo_api_suite  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import KvCartridgeBackbone  # noqa: E402

CONFIG_KEYS = ("model_id", "max_new_tokens", "batch_size", "max_seq_len", "repetition_penalty",
               "verifier_hash_seeds", "verifier_timeout")
AM = ("am_seed0", "am_seed2")
# arm: (run, slot mask, concat options)
PHASE0_ARMS = {
    f"{run}:{side}": (run, mask, None) for run in AM for side, mask in (("A", (1.0, 0.0)), ("B", (0.0, 1.0)))
}
PHASE1_ARMS = {
    "am_seed0:both": ("am_seed0", (1.0, 1.0), {}),
    "am_seed2:both": ("am_seed2", (1.0, 1.0), {}),
    "am_seed0:both_rev": ("am_seed0", (1.0, 1.0), {"reverse": True}),
    "kv_full_seed0:both": ("kv_full_seed0", (1.0, 1.0), {}),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run(path: Path):
    summary = json.loads((path / "summary.json").read_text())
    state = KvCartridgeBackbone.load_adapter_file(path / "adapter_nme_repo_api_final.pt")
    if [int(s.meta["stage"]) for s in state.slots if s is not None] != [0, 1] or state.rank != 2:
        raise SystemExit(f"{path}: needs one stage-A and one stage-B cartridge")
    if [s.digest() for s in state.slots] != [s["digest"] for s in summary["nme"]["final_slots"]]:
        raise SystemExit(f"{path}: the adapter file is not the summary's")
    return summary, state


def check_untruncated(backbone, tasks, max_len: int) -> int:
    longest = max(
        len(backbone.tokenizer(build_repo_api_prompt(backbone, t), add_special_tokens=False)["input_ids"])
        for t in tasks
    )
    if longest > int(max_len):
        raise SystemExit(f"a prompt has {longest} tokens, over the limit of {max_len}")
    return longest


def score(backbone, name, tasks, verifier, args, *, mask=None, concat=None) -> dict:
    if concat is not None:
        backbone.enable_multi_slot(**concat)
    backbone.rank_mask_fn = None if mask is None else (lambda _p: mask)
    try:
        res = drv._measure_task_checks(backbone, tasks, verifier, args)
    finally:
        backbone.rank_mask_fn = None
        backbone.disable_multi_slot()
    res["tasks_solved"] = ca.solved(res)
    res["member_recall"] = ca.member_recall(res["rows"], tasks)
    recall = res["member_recall"]
    print(f"  {name:20s} {res['passed']}/{res['total']} checks, {res['tasks_solved']}/{len(tasks)} tasks, "
          f"log API {recall['episode_log']}, store API {recall['adapter_store']}", flush=True)
    return res


def reload_check(backbone, name, summary, verifier, args) -> None:
    """The reloaded cartridges, routed, must give the saved run's locked answers."""
    tasks = drv._canonical_calls(make_repo_api_suite())["ab0_locked"]
    want = cce.saved_rows(summary, "ab0_locked", frozen=False)
    if want is None:
        raise SystemExit(f"{name}: no saved locked answers to compare with")
    prompts = [build_repo_api_prompt(backbone, t) for t in tasks]
    backbone.rank_mask_fn = cce.slot_masks(tasks, prompts, backbone.slots, both=False).__getitem__
    try:
        rows = drv._measure_task_checks(backbone, tasks, verifier, args)["rows"]
    finally:
        backbone.rank_mask_fn = None
    diff = cce.differing(rows, want)
    print(f"  {name}: reloaded answers differing from the saved run: {diff}", flush=True)
    if diff:
        raise SystemExit(f"{name}: the reloaded cartridges do not reproduce the saved run")


def check_go(decision: dict, phase0: dict, phase0_sha: str, tasks_sha: str) -> None:
    if not decision.get("go"):
        raise SystemExit("phase 0 did not pass: stop and report")
    if decision["tasks_sha256"] != tasks_sha or phase0["tasks_sha256"] != tasks_sha:
        raise SystemExit("the tasks are not the ones phase 0 scored")
    if decision["phase0_summary_sha256"] != phase0_sha or not phase0.get("finished"):
        raise SystemExit("the phase-0 summary is not the one the decision was made from")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("0", "1", "reference"), required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--task-set", type=int, choices=sorted(ca.TASK_SETS), default=2)
    ap.add_argument("--decision", type=Path, default=None,
                    help="default docs/v06_phase0.json (set 1) or docs/v06_phase0_set2.json")
    ap.add_argument("--phase0-summary", type=Path, default=None)
    ap.add_argument("--model-id", default=None, help="only with --phase reference")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    if (opts.model_id is not None) != (opts.phase == "reference"):
        ap.error("--model-id goes with --phase reference, and only with it")

    if opts.decision is None:
        opts.decision = ROOT / "docs" / f"v06_phase0{'' if opts.task_set == 1 else f'_set{opts.task_set}'}.json"
    if opts.phase == "0" and opts.decision.exists():
        ap.error(f"{opts.decision} exists: phase 0 of this task set has been decided")
    tasks = ca.TASK_SETS[opts.task_set]()
    doc_tasks = [ca.with_both_docs(t) for t in tasks]
    tasks_sha = ca.tasks_sha256(tasks)
    phase0 = None
    if opts.phase != "0":
        if opts.phase0_summary is None:
            ap.error("--phase0-summary is required after phase 0")
        phase0 = json.loads(opts.phase0_summary.read_text())
        check_go(json.loads(opts.decision.read_text()), phase0, sha256(opts.phase0_summary), tasks_sha)

    runs = {name: load_run(Path(path)) for name, _, path in (r.partition("=") for r in opts.run)}
    arms = {"0": PHASE0_ARMS, "1": PHASE1_ARMS, "reference": {}}[opts.phase]
    if missing := {a[0] for a in arms.values()} - set(runs):
        ap.error(f"missing --run for {sorted(missing)}")
    config = {k: next(iter(runs.values()))[0]["config"].get(k) for k in CONFIG_KEYS}
    for name, (summary, _s) in runs.items():
        if {k: summary["config"].get(k) for k in CONFIG_KEYS} != config:
            ap.error(f"{name}: its config differs from the other runs'")
    if opts.model_id:
        config["model_id"] = opts.model_id
    args = argparse.Namespace(max_new_tokens=config["max_new_tokens"], batch_size=config["batch_size"])
    verifier = RealPytestVerifier(
        timeout=float(config["verifier_timeout"] or 15.0), hash_seeds=tuple(config["verifier_hash_seeds"]),
    )
    t0 = time.perf_counter()
    backbone = KvCartridgeBackbone.load(HybridBackboneConfig(
        model_id=config["model_id"], load_in_4bit=True, local_files_only=not opts.allow_download,
        compute_dtype="float16", adapter_rank=1, max_seq_len=config["max_seq_len"],
        gradient_checkpointing=True, repetition_penalty=config["repetition_penalty"],
    ))
    payload: dict = {
        "phase": opts.phase, "task_set": opts.task_set, "config": config, "tasks_sha256": tasks_sha, "arms": {},
        "longest_prompt_tokens": check_untruncated(backbone, doc_tasks, config["max_seq_len"]),
        "slots": {n: [s.digest() for s in st.slots] for n, (_x, st) in runs.items()},
    }

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    if opts.phase in ("0", "reference"):
        payload["arms"]["docs"] = score(backbone, "docs", doc_tasks, verifier, args)
        save()
    if opts.phase == "0":
        payload["arms"]["frozen"] = score(backbone, "frozen", tasks, verifier, args)
        save()
    for name in dict.fromkeys(a[0] for a in arms.values()):
        summary, state = runs[name]
        backbone.load_adapter_state(state, activate_name=name)
        reload_check(backbone, name, summary, verifier, args)
        for arm, (run, mask, concat) in arms.items():
            if run == name:
                payload["arms"][arm] = score(backbone, arm, tasks, verifier, args, mask=mask, concat=concat)
                save()
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    if opts.phase == "1":
        payload["verdict"] = ca.verdict({**phase0["arms"], **payload["arms"]})
        print(json.dumps(payload["verdict"], indent=2), flush=True)
    save(finished=True)
    if opts.phase == "0":
        decision = ca.phase0_decision(payload["arms"])
        decision.update(tasks_sha256=tasks_sha, phase0_summary_sha256=sha256(opts.out))
        _atomic_write_json(opts.decision, decision)
        print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
