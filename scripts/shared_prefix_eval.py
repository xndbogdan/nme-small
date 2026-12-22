#!/usr/bin/env python
"""Does B lose A because it was encoded as the start of a sequence? (section 19)

Section 18's ``joined`` pair (24/40) and ``joint`` prefix (40/40) differ only
in document B's entries.  Here B never sees A either, but it is not the start
of its sequence:

  joined       the saved ``kv_full`` pair; must reproduce phase 1's answers
  shared       A as saved, then B encoded behind a short neutral system turn
               that is cut off again.  Same tokens and positions as ``joined``
               and ``joint``.  Decides.
  shared_both  both documents encoded behind that turn, which is kept once
  stripped     A as saved, then the saved B without the tokens both documents
               start with (nothing is encoded again)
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
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import (  # noqa: E402
    CartridgeSlot, CartridgeState, KvCartridgeBackbone, _common_prefix_len, _find_rotary, shift_keys,
)

SHARED_TURN = "You are a helpful assistant."


def shared_ids(backbone) -> list[int]:
    return backbone._ids(backbone.format_prompt(
        [{"role": "system", "content": SHARED_TURN}], add_generation_prompt=False))


def encode_behind(backbone, prefix: list[int], ids: list[int]) -> CartridgeSlot:
    """``prefix + ids`` in one pass, positions from 0."""
    backbone.model.eval()
    with drv.torch.no_grad():
        keys, values = backbone._capture_doc_kv([*prefix, *ids])
    return CartridgeSlot(keys=keys, values=values, beta=None, logical_len=len(prefix) + len(ids), n_frozen=0)


def append_rest(first: CartridgeSlot, second: CartridgeSlot, cut: int, inv_freq) -> CartridgeSlot:
    """``first``, then ``second`` without its first ``cut`` entries, moved to
    the positions right behind ``first``.  Uncompressed slots only, where
    entry ``i`` sits at position ``i``."""
    for s in (first, second):
        if s.has_beta or s.p != s.logical_len:
            raise ValueError("append_rest needs uncompressed slots")
    device = first.keys[0].device
    move = first.p - int(cut)
    keys, values = [], []
    for (k1, v1, _), (k2, v2, _) in zip(map(first.layer_kv, range(first.n_layers)),
                                        map(second.layer_kv, range(second.n_layers))):
        keys.append(drv.torch.cat([k1, shift_keys(k2.to(device), inv_freq, move)[:, cut:]], dim=1))
        values.append(drv.torch.cat([v1, v2.to(device)[:, cut:]], dim=1))
    n = first.p + second.p - int(cut)
    return CartridgeSlot(keys=keys, values=values, beta=None, logical_len=n, n_frozen=1, meta={"cut": int(cut)})


def build_arms(backbone, saved: CartridgeState) -> dict[str, CartridgeSlot]:
    """The three prefixes; needs a backbone without an active cartridge."""
    inv_freq = _find_rotary(backbone.model).inv_freq
    a, b = (s.clone(device="cpu") for s in saved.slots)
    ids_a, ids_b, turn = backbone.doc_ids(0), backbone.doc_ids(1), shared_ids(backbone)
    if (a.p, b.p) != (len(ids_a), len(ids_b)):
        raise RuntimeError("the saved cartridges are not the whole documents")
    behind_b = encode_behind(backbone, turn, ids_b)
    common = _common_prefix_len([ids_a, ids_b])
    return {
        "shared": append_rest(a, behind_b, len(turn), inv_freq),
        "shared_both": append_rest(encode_behind(backbone, turn, ids_a), behind_b, len(turn), inv_freq),
        "stripped": append_rest(a, b, common, inv_freq),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the finished kv_full run dir")
    ap.add_argument("--phase1-summary", type=Path,
                    default=ROOT / "results/repo_api_v06/cross_api_set2/phase1.json")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    tasks = ca.make_cross_api_tasks_2()
    phase1 = json.loads(opts.phase1_summary.read_text())
    if phase1["tasks_sha256"] != ca.tasks_sha256(tasks) or not phase1.get("finished"):
        ap.error("the phase-1 summary is not a finished run of these tasks")
    summary, state = cae.load_run(opts.run)
    if [s.digest() for s in state.slots] != phase1["slots"]["kv_full_seed0"]:
        ap.error("the cartridges are not the ones phase 1 scored")
    config = {k: summary["config"].get(k) for k in cae.CONFIG_KEYS}
    if config != phase1["config"]:
        ap.error("the run's config is not phase 1's")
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
    payload: dict = {"config": config, "tasks_sha256": phase1["tasks_sha256"], "shared_turn": SHARED_TURN,
                     "arms": {}, "prefix": {}}

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    prefixes, joint = build_arms(backbone, state), joint_slot(backbone)
    split = state.slots[0].p
    backbone.load_adapter_state(state, activate_name="kv_full_seed0")
    joined_res = cae.score(backbone, "joined", tasks, verifier, args, mask=(1.0, 1.0), concat={})
    payload["arms"]["joined"] = joined_res
    diff = cce.differing(joined_res["rows"], phase1["arms"]["kv_full_seed0:both"]["rows"])
    save(joined_differs_from_phase1=diff)
    if diff:
        raise SystemExit(f"the joined cartridges do not reproduce phase 1: {diff}")
    backbone.enable_multi_slot()
    joined = backbone._concat_row([0, 1])
    backbone.disable_multi_slot()
    # How far each version of B is from B encoded after A.
    payload["difference_from_joint"] = {
        "joined": compare(joined, joint, split), "shared": compare(prefixes["shared"], joint, split)}
    print(json.dumps(payload["difference_from_joint"], indent=2), flush=True)
    for name, slot in prefixes.items():
        payload["prefix"][name] = {"tokens": slot.p, "cut": slot.meta["cut"]}
        backbone.load_adapter_state(CartridgeState(name=name, slots=[slot]), activate_name=name)
        payload["arms"][name] = cae.score(backbone, name, tasks, verifier, args, mask=(1.0,))
        save()
    payload["reading"] = ca.shared_prefix_reading(payload["arms"]["shared"])
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    save(finished=True)
    print(json.dumps(payload["reading"], indent=2), flush=True)


if __name__ == "__main__":
    main()
