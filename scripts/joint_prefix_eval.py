#!/usr/bin/env python
"""Is the loss of two documents joined as KV due to the joining? (section 18)

Scores task set 2 of ``nme/cross_api.py`` with the 7B and both whole documents
in front of the prompt, uncompressed, in three forms:

  joined      the saved ``kv_full`` cartridges, encoded apart and concatenated;
              must reproduce phase 1's answers, or the script stops
  joint       the same tokens at the same positions, encoded in one pass
  joint_text  the same tokens again, as text in front of the prompt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cartridge_compose_eval as cce  # noqa: E402
import cross_api_eval as cae  # noqa: E402
import repo_api_experiment as drv  # noqa: E402
from nme import cross_api as ca  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import CartridgeSlot, CartridgeState, KvCartridgeBackbone  # noqa: E402


def joint_slot(backbone, stages=(0, 1)) -> CartridgeSlot:
    """The stages' whole document turns, back to back, encoded in one pass."""
    ids = [i for s in stages for i in backbone.doc_ids(s)]
    backbone.model.eval()
    with drv.torch.no_grad():
        keys, values = backbone._capture_doc_kv(ids)
    return CartridgeSlot(
        keys=keys, values=values, beta=None, logical_len=len(ids), n_frozen=1,
        meta={"init": "kv_full", "joint_stages": list(stages)},
    )


def joint_text(backbone, stages=(0, 1)) -> str:
    text = "".join(backbone.doc_text(s) for s in stages)
    if backbone._ids(text) != [i for s in stages for i in backbone.doc_ids(s)]:
        raise RuntimeError("the documents tokenize differently side by side")
    return text


@contextmanager
def text_in_front(backbone, prefix: str):
    """Every prompt formatted inside the block starts with ``prefix``."""
    original = backbone.format_prompt
    backbone.format_prompt = lambda *a, **k: prefix + original(*a, **k)
    try:
        yield
    finally:
        del backbone.format_prompt


def compare(joint: CartridgeSlot, joined: CartridgeSlot, split: int) -> dict:
    """Relative L2 difference of the two prefixes, per document, mean and max
    over layers.  Document A cannot see B, so its part should only differ by
    rounding."""
    out = {}
    for part, cut in (("A", slice(0, split)), ("B", slice(split, None))):
        for name in ("keys", "values"):
            rel = []
            for x, y in zip(getattr(joint, name), getattr(joined, name)):
                x, y = x[:, cut].cpu().float(), y[:, cut].cpu().float()
                rel.append(float((x - y).norm() / y.norm()))
            out[f"{part}_{name}"] = {"mean": sum(rel) / len(rel), "max": max(rel)}
    return out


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
    payload: dict = {"config": config, "tasks_sha256": phase1["tasks_sha256"], "arms": {}}

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    # Built while the backbone has no cartridge.
    slot, prefix = joint_slot(backbone), joint_text(backbone)
    backbone.load_adapter_state(state, activate_name="kv_full_seed0")
    arms = payload["arms"]
    arms["joined"] = cae.score(backbone, "joined", tasks, verifier, args, mask=(1.0, 1.0), concat={})
    diff = cce.differing(arms["joined"]["rows"], phase1["arms"]["kv_full_seed0:both"]["rows"])
    save(joined_differs_from_phase1=diff)
    if diff:
        raise SystemExit(f"the joined cartridges do not reproduce phase 1: {diff}")
    backbone.enable_multi_slot()
    joined = backbone._concat_row([0, 1])
    backbone.disable_multi_slot()
    if (joined.p, joined.logical_len) != (slot.p, slot.logical_len):
        raise SystemExit("the joint prefix does not cover the joined one's positions")
    save(prefix_tokens=slot.p, relative_difference=compare(slot, joined, state.slots[0].p))
    print(json.dumps(payload["relative_difference"], indent=2), flush=True)

    backbone.load_adapter_state(CartridgeState(name="joint", slots=[slot]), activate_name="joint")
    arms["joint"] = cae.score(backbone, "joint", tasks, verifier, args, mask=(1.0,))
    save()
    with text_in_front(backbone, prefix):
        payload["longest_text_prompt"] = cae.check_untruncated(backbone, tasks, config["max_seq_len"])
        arms["joint_text"] = cae.score(backbone, "joint_text", tasks, verifier, args, mask=(0.0,))
    payload["joint_answers_differing_from_text"] = cce.differing(arms["joint"]["rows"], arms["joint_text"]["rows"])
    payload["reading"] = ca.joint_reading(arms["joint"], arms["joint_text"])
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    save(finished=True)
    print(json.dumps({k: payload[k] for k in ("joint_answers_differing_from_text", "reading")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
