#!/usr/bin/env python
"""Does B need A in view, or just a realistic document of A's length? (section 20)

Every arm is document A as saved, then document B encoded behind another
document of exactly A's token count, which is cut off again.  Tokens and
positions are those of sections 18 and 19, and B is never moved.

  behind_a         behind A itself; must reproduce section 18's ``joint``
                   answers, or the script stops
  standin          behind the idle-check API of nme/idle_sleep.py.  Decides.
  standin_physics  behind nme/physics.py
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

import cartridge_compose_eval as cce  # noqa: E402
import cross_api_eval as cae  # noqa: E402
import repo_api_experiment as drv  # noqa: E402
from joint_prefix_eval import compare, joint_slot  # noqa: E402
from nme import cross_api as ca  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import _extract_defs  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import DOC_HEADER, CartridgeSlot, CartridgeState, KvCartridgeBackbone, _find_rotary  # noqa: E402
from shared_prefix_eval import append_rest, encode_behind  # noqa: E402

IDLE_HEADER = (
    "from __future__ import annotations\n\n"
    "import json\nimport os\nimport shutil\nimport subprocess\n"
    "from dataclasses import dataclass\nfrom typing import Any, Callable, Iterable\n"
)


def standin_sources() -> dict[str, str]:
    return {
        "standin": IDLE_HEADER + "\n" + _extract_defs(
            "nme/idle_sleep.py", ("IdleStatus", "list_gpu_processes", "check_idle")),
        "standin_physics": (ROOT / "nme" / "physics.py").read_text(encoding="utf-8").strip(),
    }


def standin_ids(backbone, source: str, length: int) -> list[int]:
    """The source as a document turn like A's and B's, cut to ``length`` tokens
    inside the code block, so that the turn is still closed."""
    mark = "@@CODE@@"
    head, tail = backbone.format_prompt(
        [{"role": "system", "content": f"{DOC_HEADER}\n```python\n{mark}\n```"}], add_generation_prompt=False,
    ).split(mark)
    head, code, tail = backbone._ids(head), backbone._ids(source), backbone._ids(tail)
    room = int(length) - len(head) - len(tail)
    if room < 1 or len(code) < room:
        raise ValueError(f"the stand-in has {len(code)} code tokens, {room} are needed")
    return head + code[:room] + tail


def build_arms(backbone, a: CartridgeSlot) -> dict[str, CartridgeSlot]:
    """Needs a backbone without an active cartridge."""
    inv_freq = _find_rotary(backbone.model).inv_freq
    a = a.clone(device="cpu")
    ids_a, ids_b = backbone.doc_ids(0), backbone.doc_ids(1)
    if a.p != len(ids_a):
        raise RuntimeError("the saved cartridge is not the whole document")
    prefixes = {"behind_a": ids_a}
    prefixes |= {name: standin_ids(backbone, src, len(ids_a)) for name, src in standin_sources().items()}
    return {
        name: append_rest(a, encode_behind(backbone, ids, ids_b), len(ids), inv_freq)
        for name, ids in prefixes.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the finished kv_full run dir")
    ap.add_argument("--joint-summary", type=Path,
                    default=ROOT / "results/repo_api_v06/joint_prefix/summary.json")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    tasks = ca.make_cross_api_tasks_2()
    reference = json.loads(opts.joint_summary.read_text())
    if reference["tasks_sha256"] != ca.tasks_sha256(tasks) or not reference.get("finished"):
        ap.error("the section-18 summary is not a finished run of these tasks")
    summary, state = cae.load_run(opts.run)
    config = {k: summary["config"].get(k) for k in cae.CONFIG_KEYS}
    if config != reference["config"]:
        ap.error("the run's config is not section 18's")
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
    prefixes, joint = build_arms(backbone, state.slots[0]), joint_slot(backbone)
    split = state.slots[0].p
    payload: dict = {
        "config": config, "tasks_sha256": reference["tasks_sha256"], "prefix_tokens": joint.p,
        "standins": {n: backbone.tokenizer.decode(standin_ids(backbone, s, split))
                     for n, s in standin_sources().items()},
        "difference_from_joint": {n: compare(s, joint, split) for n, s in prefixes.items()}, "arms": {},
    }
    print(json.dumps(payload["difference_from_joint"]), flush=True)

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    for name, slot in prefixes.items():
        if (slot.p, slot.logical_len) != (joint.p, joint.logical_len):
            raise SystemExit(f"{name} does not cover the joint prefix's positions")
        backbone.load_adapter_state(CartridgeState(name=name, slots=[slot]), activate_name=name)
        payload["arms"][name] = cae.score(backbone, name, tasks, verifier, args, mask=(1.0,))
        save()
        if name == "behind_a":
            diff = cce.differing(payload["arms"][name]["rows"], reference["arms"]["joint"]["rows"])
            save(behind_a_differs_from_joint=diff)
            if diff:
                raise SystemExit(f"B behind A does not reproduce section 18's joint prefix: {diff}")
    payload["reading"] = ca.standin_reading(payload["arms"]["standin"])
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    save(finished=True)
    print(json.dumps(payload["reading"], indent=2), flush=True)


if __name__ == "__main__":
    main()
