#!/usr/bin/env python
"""Can cartridges be built behind a fixed stand-in and stay independent? (section 21)

Uncompressed documents, no training; tasks and rules in ``nme/cross_api.py``
(set 3, 20 fresh tasks).  In every pair, document A is as saved and B is
encoded behind some text of exactly A's token count, which is cut off again.

  --phase 0  both documents in the task message, nothing, A alone, B alone,
             ``joined`` (B encoded alone) and ``behind_a``; writes the go /
             stop record (--decision)
  --phase 1  B behind each of the six stand-ins.  Phase 0 failed on a badly
             set bar, so this needs the amended record, which ``amend`` made
             from phase 0's summary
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

import cross_api_eval as cae  # noqa: E402
import repo_api_experiment as drv  # noqa: E402
from joint_prefix_eval import compare, joint_slot  # noqa: E402
from nme import cross_api as ca  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import _extract_defs  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import CartridgeState, KvCartridgeBackbone, _find_rotary  # noqa: E402
from shared_prefix_eval import append_rest, encode_behind  # noqa: E402
from standin_prefix_eval import standin_ids, standin_sources  # noqa: E402

AST_HEADER = "from __future__ import annotations\n\nimport ast\nimport builtins\nimport re\n"
REPORT_HEADER = "from __future__ import annotations\n\nimport json\nfrom pathlib import Path\nfrom typing import Any\n"
KIND = {name: kind for kind, names in ca.STANDIN_KINDS.items() for name in names}


def sources() -> dict[str, str]:
    """The six stand-ins, uncut."""
    earlier = standin_sources()
    texts = Path(__file__).resolve().parent / "standins"
    return {
        "prose": (texts / "prose.txt").read_text(encoding="utf-8").strip(),
        "math": (texts / "math.txt").read_text(encoding="utf-8").strip(),
        "physics": earlier["standin_physics"],
        "ast_tools": AST_HEADER + "\n" + _extract_defs(
            "nme/practice_tasks.py", ("_Normalizer", "normalize_solution", "_unbound_names", "order_members_by_usage")),
        "idle_check": earlier["standin"],
        "gate_report": REPORT_HEADER + "\n" + _extract_defs(
            "scripts/gate_stress.py", ("_label_summary", "summarize_decisions", "format_table")),
    }


def turn_ids(backbone, name: str, length: int) -> list[int]:
    """Code stands in a document turn like A's; a neutral text is the bare
    content of a system turn, without the API header and the code fence."""
    source = sources()[name]
    if KIND[name] != "neutral":
        return standin_ids(backbone, source, length)
    mark = "@@TEXT@@"
    head, tail = backbone.format_prompt(
        [{"role": "system", "content": mark}], add_generation_prompt=False).split(mark)
    head, text, tail = backbone._ids(head), backbone._ids(source), backbone._ids(tail)
    room = int(length) - len(head) - len(tail)
    if room < 1 or len(text) < room:
        raise ValueError(f"{name} has {len(text)} tokens, {room} are needed")
    return head + text[:room] + tail


def standins_sha256(turns: dict[str, list[int]]) -> str:
    return hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest()


def check_go(decision: dict, tasks_sha: str, turns_sha: str) -> None:
    if not decision.get("go"):
        raise SystemExit("phase 0 did not pass: stop and report")
    if decision["tasks_sha256"] != tasks_sha or decision["standins_sha256"] != turns_sha:
        raise SystemExit("the tasks or stand-ins are not the ones registered with phase 0")


def amend(phase0_path: Path, record_path: Path, out: Path) -> dict:
    """The amended record, from the phase-0 summary the failed record names."""
    phase0, record = json.loads(phase0_path.read_text()), json.loads(record_path.read_text())
    if record["phase0_summary_sha256"] != cae.sha256(phase0_path) or not phase0.get("finished"):
        raise SystemExit("not the phase-0 summary the record was made from")
    amended = ca.standins_amendment(phase0["arms"])
    amended.update({k: record[k] for k in ("tasks_sha256", "standins_sha256", "slots", "phase0_summary_sha256")})
    _atomic_write_json(out, amended)
    return amended


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("0", "1"), required=True)
    ap.add_argument("--run", type=Path, required=True, help="the finished kv_full run dir")
    ap.add_argument("--decision", type=Path, default=ROOT / "docs" / "v06_standins_phase0.json")
    ap.add_argument("--amended", type=Path, default=ROOT / "docs" / "v06_standins_amended.json")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    if opts.phase == "0" and opts.decision.exists():
        ap.error(f"{opts.decision} exists: phase 0 has been decided")
    tasks = ca.make_cross_api_tasks_3()
    tasks_sha = ca.tasks_sha256(tasks)
    decision = None if opts.phase == "0" else json.loads(opts.amended.read_text())
    summary, state = cae.load_run(opts.run)
    config = {k: summary["config"].get(k) for k in cae.CONFIG_KEYS}
    args = argparse.Namespace(max_new_tokens=config["max_new_tokens"], batch_size=config["batch_size"])
    verifier = RealPytestVerifier(
        timeout=float(config["verifier_timeout"] or 15.0), hash_seeds=tuple(config["verifier_hash_seeds"]),
    )
    t0 = time.perf_counter()
    backbone = KvCartridgeBackbone.load(HybridBackboneConfig(
        model_id=config["model_id"], load_in_4bit=True, local_files_only=True,
        compute_dtype="float16", adapter_rank=1, max_seq_len=config["max_seq_len"],
        gradient_checkpointing=True, repetition_penalty=config["repetition_penalty"],
    ))
    split = state.slots[0].p
    turns = {name: turn_ids(backbone, name, split) for name in KIND}
    turns_sha = standins_sha256(turns)
    if decision is not None:
        check_go(decision, tasks_sha, turns_sha)
        if decision["slots"] != [s.digest() for s in state.slots]:
            raise SystemExit("the cartridges are not the ones phase 0 scored")
    doc_tasks = [ca.with_both_docs(t) for t in tasks]
    payload: dict = {
        "phase": opts.phase, "config": config, "tasks_sha256": tasks_sha, "standins_sha256": turns_sha,
        "slots": [s.digest() for s in state.slots], "arms": {},
        "longest_prompt_tokens": cae.check_untruncated(backbone, doc_tasks, config["max_seq_len"]),
    }

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    def run(name, scored=tasks, **kw):
        res = payload["arms"][name] = cae.score(backbone, name, scored, verifier, args, **kw)
        res["dict_style_tasks"] = ca.dict_style_tasks(res["rows"])
        print(f"  {'':20s} episodes read as dicts in {len(res['dict_style_tasks'])} answers", flush=True)
        save()

    # Every prefix is encoded before a cartridge is active.
    inv_freq = _find_rotary(backbone.model).inv_freq
    a, ids_a, ids_b = state.slots[0].clone(device="cpu"), backbone.doc_ids(0), backbone.doc_ids(1)
    if a.p != len(ids_a):
        raise SystemExit("the saved cartridge is not the whole document")
    behind = {"behind_a": ids_a} if opts.phase == "0" else turns
    prefixes = {n: append_rest(a, encode_behind(backbone, ids, ids_b), len(ids), inv_freq) for n, ids in behind.items()}
    joint = joint_slot(backbone)
    payload["difference_from_joint"] = {n: compare(s, joint, split) for n, s in prefixes.items()}
    if opts.phase == "0":
        run("docs", doc_tasks)
        run("frozen")
        backbone.load_adapter_state(state, activate_name="kv_full")
        run("a_alone", mask=(1.0, 0.0))
        run("b_alone", mask=(0.0, 1.0))
        run("joined", mask=(1.0, 1.0), concat={})
    for name, slot in prefixes.items():
        if (slot.p, slot.logical_len) != (joint.p, joint.logical_len):
            raise SystemExit(f"{name} does not cover the joint prefix's positions")
        backbone.load_adapter_state(CartridgeState(name=name, slots=[slot]), activate_name=name)
        run(name, mask=(1.0,))
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    if opts.phase == "1":
        payload["bars"] = {k: decision[k] for k in ("recovers_at_least", "fails_at_most")}
        payload["verdict"] = ca.standins_verdict(payload["arms"], **payload["bars"])
        print(json.dumps(payload["verdict"], indent=2), flush=True)
    save(finished=True)
    if opts.phase == "0":
        record = ca.standins_gate(payload["arms"])
        record.update(tasks_sha256=tasks_sha, standins_sha256=turns_sha, slots=payload["slots"],
                      phase0_summary_sha256=cae.sha256(opts.out))
        _atomic_write_json(opts.decision, record)
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
