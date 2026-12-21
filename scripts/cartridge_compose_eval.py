#!/usr/bin/env python
"""Score saved KV cartridges behind the doc gate and concatenated in one prompt (v0.5).

Trains and builds nothing.  It loads the final cartridges of finished
``--mechanism kv_cartridge`` runs and makes the driver's own generate calls:
the doc guard's 10 tasks and the 6 locked tasks, each without (``ab0``) and
with (``ab100``) their stage's API source in the prompt, plus the HumanEval
audit subset.  Arms:

  routed       one cartridge per prompt, by the task's true stage.  Must
               reproduce the source run's saved answers, or the script stops.
  routed_gate  the same with ``doc_gate``.
  both         no router: both cartridges on every prompt, stage A then B.
  both_gate    the same with ``doc_gate``.
  both_nosink  ``both_gate`` without the second cartridge's sink entry.
  both_rev     ``both_gate`` with stage B first, stage A nearest the prompt.

The gate changes nothing on a prompt without a document, so gated arms take
those calls from the arm they differ from only by the gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import repo_api_experiment as drv  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_repo_api import build_repo_api_prompt, make_repo_api_suite  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import KvCartridgeBackbone  # noqa: E402

AB0, AB100 = ("ab0_gate", "ab0_locked"), ("ab100_gate", "ab100_locked")
# arm: (both slots, gate, concat options, calls, HumanEval audit)
ARMS = {
    "routed": (False, False, {}, AB0 + AB100, False),
    "routed_gate": (False, True, {}, AB100, False),
    "both": (True, False, {}, AB0 + AB100, True),
    "both_gate": (True, True, {}, AB100, False),
    "both_nosink": (True, True, {"drop_later_sinks": True}, AB0 + AB100, True),
    "both_rev": (True, True, {"reverse": True}, AB0 + AB100, True),
}
FULL_ARMS = ("routed", "both", "both_gate")


def answers(rows) -> dict[str, str]:
    return {str(r["task_id"]): str(r["code"]) for r in rows}


def differing(rows, reference) -> list[str]:
    got, want = answers(rows), answers(reference)
    if set(got) != set(want):
        raise RuntimeError("the saved run scored other tasks")
    return sorted(t for t in got if got[t] != want[t])


def saved_rows(summary: dict, call: str, *, frozen: bool):
    paths = drv._FROZEN_CALL_ROWS if frozen else drv._FINAL_CALL_ROWS
    if call not in paths:
        return None
    node = summary
    for key in paths[call].split("."):
        node = node[key]
    return node


def slot_masks(tasks, prompts, slots, *, both: bool):
    """prompt -> mask: every slot, or only the one of the task's own stage."""
    stages = [int(s.meta["stage"]) for s in slots]
    return {
        p: tuple(1.0 if both or s == int(t.stage) else 0.0 for s in stages)
        for t, p in zip(tasks, prompts)
    }


def run_arm(backbone, name, calls, audit, verifier, args) -> dict:
    both, gate, concat, wanted, with_audit = ARMS[name]
    if both:
        backbone.enable_multi_slot(**concat)
    else:
        backbone.disable_multi_slot()
    backbone.doc_gate = gate
    out: dict = {"calls": {}}
    try:
        for call in wanted:
            tasks = calls[call]
            prompts = [build_repo_api_prompt(backbone, t) for t in tasks]
            masks = slot_masks(tasks, prompts, backbone.slots, both=both)
            backbone.rank_mask_fn = masks.__getitem__
            res = drv._measure_task_checks(backbone, tasks, verifier, args)
            res["slots_on"] = {
                t.task_id: list(m) for t, m in zip(tasks, backbone.route_masks(prompts))
            }
            out["calls"][call] = res
            print(f"  {name:12s} {call:12s} {res['passed']}/{res['total']} {res['by_stage']}", flush=True)
        if with_audit:
            backbone.rank_mask_fn = lambda _p: (1.0,) * backbone.rank
            res = drv._measure_coding_probe(backbone, audit, args)
            out["humaneval_audit"] = drv.summarize_coding_probe(res)
            print(drv._fmt_coding_probe(name, {"audit": res}), flush=True)
    finally:
        backbone.rank_mask_fn = None
        backbone.doc_gate = False
        backbone.disable_multi_slot()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                    help="a finished kv_cartridge run dir (summary.json + final adapter)")
    ap.add_argument("--coding-probe-path", default=None)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    runs = {}
    for item in opts.run:
        name, _, path = item.partition("=")
        summary = json.loads((Path(path) / "summary.json").read_text())
        state = KvCartridgeBackbone.load_adapter_file(Path(path) / "adapter_nme_repo_api_final.pt")
        if [int(s.meta["stage"]) for s in state.slots if s is not None] != [0, 1] or state.rank != 2:
            ap.error(f"{name}: needs one stage-A and one stage-B cartridge")
        if [s.digest() for s in state.slots] != [s["digest"] for s in summary["nme"]["final_slots"]]:
            ap.error(f"{name}: the adapter file is not the summary's")
        runs[name] = (summary, state)
    first = next(iter(runs.values()))[0]["config"]
    probe = first["coding_probe"]
    args = argparse.Namespace(
        max_new_tokens=first["max_new_tokens"], batch_size=first["batch_size"],
        verifier_hash_seeds=",".join(map(str, first["verifier_hash_seeds"])),
        coding_probe=probe["gate_size"], coding_probe_audit=probe["audit_size"],
        coding_probe_path=opts.coding_probe_path, coding_probe_max_new_tokens=probe["max_new_tokens"],
        coding_probe_batch_size=probe["batch_size"], coding_probe_timeout=probe["timeout"],
    )
    for name, (summary, _s) in runs.items():
        for key in ("model_id", "max_new_tokens", "batch_size", "max_seq_len", "repetition_penalty",
                    "verifier_hash_seeds", "verifier_timeout"):
            if summary["config"].get(key) != first.get(key):
                ap.error(f"{name}: config {key} differs between the runs")
    calls = drv._canonical_calls(make_repo_api_suite())
    audit = drv._coding_probe_ctx(args)["audit"]
    if [p.task_id for p in audit] != probe["audit_task_ids"]:
        ap.error("the HumanEval audit subset is not the saved run's")
    verifier = RealPytestVerifier(
        timeout=float(first.get("verifier_timeout") or 15.0),
        hash_seeds=tuple(first["verifier_hash_seeds"]),
    )
    t0 = time.perf_counter()
    backbone = KvCartridgeBackbone.load(HybridBackboneConfig(
        model_id=first["model_id"], load_in_4bit=True, local_files_only=not opts.allow_download,
        compute_dtype="float16", adapter_rank=1, max_seq_len=first["max_seq_len"],
        gradient_checkpointing=True, repetition_penalty=first["repetition_penalty"],
    ))
    payload: dict = {
        "config": {k: first.get(k) for k in ("model_id", "max_new_tokens", "batch_size", "max_seq_len",
                                              "repetition_penalty", "verifier_hash_seeds")},
        "arms": {k: {"both": v[0], "doc_gate": v[1], **v[2]} for k, v in ARMS.items()},
        "runs": {},
    }
    for name, (summary, state) in runs.items():
        print(f"== {name}", flush=True)
        backbone.load_adapter_state(state, activate_name=name)
        init = state.slots[0].meta["init"]
        entry = payload["runs"][name] = {
            "init": init, "slots": [s.digest() for s in state.slots], "arms": {},
            "saved_frozen": {c: saved_rows(summary, c, frozen=True) for c in AB0 + AB100},
        }
        for arm in ARMS if init == "am" else FULL_ARMS:
            res = entry["arms"][arm] = run_arm(backbone, arm, calls, audit, verifier, args)
            reference = {"routed": False, "routed_gate": True}.get(arm)
            if reference is not None:
                res["answers_differing_from_saved"] = {
                    c: differing(r["rows"], ref) for c, r in res["calls"].items()
                    if (ref := saved_rows(summary, c, frozen=reference)) is not None
                }
                print(f"  {arm}: differs from the saved run in {res['answers_differing_from_saved']}", flush=True)
            payload["elapsed_seconds"] = float(time.perf_counter() - t0)
            _atomic_write_json(opts.out, payload)
            if arm == "routed" and any(res["answers_differing_from_saved"].values()):
                raise SystemExit(f"{name}: the reloaded cartridges do not reproduce the saved run")
    payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9 if drv.torch.cuda.is_available() else None
    payload["finished"] = True
    _atomic_write_json(opts.out, payload)


if __name__ == "__main__":
    main()
