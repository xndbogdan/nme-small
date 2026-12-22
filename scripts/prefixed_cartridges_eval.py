#!/usr/bin/env python
"""Compacted cartridges built behind a fixed neutral text (section 22).

Every cartridge is built the same way, without knowing any other: its document
is encoded behind the 1,277 tokens of ``standins/prose.txt``, compacted to 352
keys as in section 13, and stored without the prose.  In use, one start entry
goes in front: the first token's keys and values.  That token sees only itself,
so the entry is the same for every text.  The prose's other entries are gone,
but their positions stay empty.

Arms on task set 3 (both APIs), per seed of saved sleep pairs:
  saved          section 13's cartridges, each encoded alone, A then B
  forward        start, A, B.  Decides
  reversed       start, B, A.  Decides
Stage-B tasks (6 of the suite and task set 4):
  saved_b        section 13's B alone
  b              start, B.  Decides
``full:`` arms are the same shapes with whole documents.  The rest is
descriptive; section 22 of docs/EXPERIMENTS.md lists it.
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

import cross_api_eval as cae  # noqa: E402
import repo_api_experiment as drv  # noqa: E402
import standins_eval as se  # noqa: E402
from nme import cross_api as ca  # noqa: E402
from nme.hybrid_backbone import HybridBackboneConfig  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import make_repo_api_suite  # noqa: E402
from nme.idle_sleep import _atomic_write_json  # noqa: E402
from nme.kv_cartridge import (  # noqa: E402
    CartridgeSlot, CartridgeState, KvCartridgeBackbone, _find_rotary, concat_slots, shift_keys,
)

STANDIN = "prose"
TEACHER_MAX_LEN = 4096  # prose, document and one sleep pair


def sleep_pairs(run: Path, eos: str) -> dict[int, tuple[list[tuple[str, str]], str]]:
    """stage -> (its verified pairs in the order they were tuned on, digest of
    the cartridge the run built from them).  As in ``IdleSleepRunner``, a
    completion ends with the end-of-text token."""
    episodes = {}
    for line in (run / "sleep_episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        episodes[r["episode_id"]] = (r["prompt"], r["completion"].removesuffix(eos) + eos)
    out = {}
    for line in (run / "idle_sleep_state" / "sleep_history.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("tune_attempts"):
            continue
        (attempt,) = r["tune_attempts"]
        out[int(r["stage"])] = ([episodes[e] for e in r["episode_ids"]], attempt["train"]["slot"]["digest"])
    return out


def move(slot: CartridgeSlot, inv_freq, delta: int) -> CartridgeSlot:
    slot.keys = [shift_keys(k, inv_freq, delta) for k in slot.keys]
    return slot


def build(backbone, stage: int, prefix: list[int], pairs=None) -> tuple[CartridgeSlot, dict | None]:
    """The stage's cartridge, encoded behind ``prefix``; its keys start at
    position 0 again.  Without ``pairs`` the whole document is kept.  With an
    empty prefix this is section 13's build."""
    ids, n = backbone.doc_ids(stage), len(prefix)
    backbone.model.eval()
    with drv.torch.no_grad(), backbone.fixed_rank_mask([0.0] * backbone.rank):
        keys, values = backbone._capture_doc_kv([*prefix, *ids])
        keys, values = [k[:, n:] for k in keys], [v[:, n:] for v in values]
        if pairs is None:
            slot, info = CartridgeSlot(keys=keys, values=values, logical_len=len(ids), n_frozen=0), None
        else:
            encoded = [backbone._encode_teacher_pair(p, c, [*prefix, *ids], TEACHER_MAX_LEN) for p, c in pairs]
            _cache, queries, q_info = backbone._teacher_pass(
                encoded, n + len(ids), want_cache=False, want_queries=True, stage=stage)
            slot, info = backbone._init_slot(
                stage=stage, doc_text=backbone.doc_text(stage), doc_k=keys, doc_v=values, queries=queries, q_info=q_info)
            info = {k: info[k] for k in ("mass_err_mean", "mass_err_max", "out_err_mean", "out_err_max")}
    slot = slot.clone(device="cpu")
    return (move(slot, _find_rotary(backbone.model).inv_freq.cpu(), -n) if n else slot), info


def start_entry(backbone, prefix: list[int]) -> CartridgeSlot:
    """The first token alone, holding the prefix's positions."""
    with drv.torch.no_grad():
        keys, values = backbone._capture_doc_kv(prefix)
    return CartridgeSlot(keys=[k[:, :1] for k in keys], values=[v[:, :1] for v in values],
                         logical_len=len(prefix), n_frozen=1)


def relative_difference(a: CartridgeSlot, b: CartridgeSlot) -> float:
    """Largest relative L2 difference of two slots' first entries, over layers."""
    return max(float((x[:, :1].cpu() - y[:, :1].cpu()).norm() / y[:, :1].cpu().norm())
               for name in ("keys", "values") for x, y in zip(getattr(a, name), getattr(b, name)))


def stage_tasks(stage: int) -> list:
    """The suite's held-out tasks of one stage, without the API in the prompt."""
    calls = drv._canonical_calls(make_repo_api_suite())
    return [t for t in calls["ab0_gate"] + calls["ab0_locked"] if int(t.stage) == stage]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, action="append", required=True, help="the am runs of seeds 0 and 1, in order")
    ap.add_argument("--full-run", type=Path, required=True, help="the kv_full run, for the start-entry check")
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    if len(opts.run) != len(ca.SEEDS22):
        ap.error("needs two --run")
    tasks, tasks_a, tasks_b = ca.make_cross_api_tasks_3(), stage_tasks(0), stage_tasks(1) + ca.make_store_only_tasks()
    registered = json.loads((ROOT / "docs/v06_standins_amended.json").read_text())
    if ca.tasks_sha256(tasks) != registered["tasks_sha256"]:
        ap.error("task set 3 is not section 21's")
    summaries = [json.loads((r / "summary.json").read_text()) for r in opts.run]
    configs = [{k: s["config"].get(k) for k in (*cae.CONFIG_KEYS, "cartridge")} for s in summaries]
    if configs[0] != configs[1]:
        ap.error("the runs' configs differ")
    config = configs[0]
    args = argparse.Namespace(max_new_tokens=config["max_new_tokens"], batch_size=config["batch_size"])
    verifier = RealPytestVerifier(
        timeout=float(config["verifier_timeout"] or 15.0), hash_seeds=tuple(config["verifier_hash_seeds"]))
    t0 = time.perf_counter()
    backbone = KvCartridgeBackbone.load(HybridBackboneConfig(
        model_id=config["model_id"], load_in_4bit=True, local_files_only=True,
        compute_dtype="float16", adapter_rank=1, max_seq_len=config["max_seq_len"],
        gradient_checkpointing=True, repetition_penalty=config["repetition_penalty"],
    ))
    if backbone.cart_config.to_dict() != config["cartridge"]:
        raise SystemExit("the cartridge settings are not the saved runs'")
    ids_a = backbone.doc_ids(0)
    turns = {name: se.turn_ids(backbone, name, len(ids_a)) for name in se.KIND}
    if se.standins_sha256(turns) != registered["standins_sha256"]:
        raise SystemExit("the prose is not section 21's")
    prose = turns[STANDIN]
    payload: dict = {
        "config": config, "standin": STANDIN, "prefix_tokens": len(prose), "tasks_sha256": registered["tasks_sha256"],
        "tasks_b_sha256": ca.tasks_sha256(tasks_b), "slots": {}, "compaction": {}, "pair": {}, "alone": {}, "alone_a": {},
    }

    def save(**extra):
        payload.update(extra, elapsed_seconds=float(time.perf_counter() - t0))
        _atomic_write_json(opts.out, payload)

    # Every cartridge is built before one is active.
    slots: dict[str, CartridgeSlot] = {}
    eos = backbone.tokenizer.eos_token
    for seed, run in zip(ca.SEEDS22, opts.run):
        for stage, side in ((0, "a"), (1, "b")):
            pairs, digest = sleep_pairs(run, eos)[stage]
            slots[f"{seed}:saved_{side}"], _ = build(backbone, stage, [], pairs)
            if slots[f"{seed}:saved_{side}"].digest() != digest:
                raise SystemExit(f"{seed}, stage {stage}: the build does not reproduce the saved cartridge")
            slots[f"{seed}:{side}"], payload["compaction"][f"{seed}:{side}"] = build(backbone, stage, prose, pairs)
    slots["s0:b_behind_a"], payload["compaction"]["s0:b_behind_a"] = build(
        backbone, 1, ids_a, sleep_pairs(opts.run[0], eos)[1][0])
    slots["full:a"], _ = build(backbone, 0, prose)
    slots["full:b"], _ = build(backbone, 1, prose)
    start = start_entry(backbone, prose)
    _summary, full = cae.load_run(opts.full_run)
    payload["start_entry_difference"] = [relative_difference(start, s) for s in full.slots]
    payload["slots"] = {n: s.digest() for n, s in slots.items()}
    save()
    print(json.dumps({k: payload[k] for k in ("start_entry_difference", "compaction")}, indent=2), flush=True)
    if max(payload["start_entry_difference"]) > 0.01:
        raise SystemExit("the start entry depends on the text")

    inv_freq = _find_rotary(backbone.model).inv_freq.cpu()

    def run_arm(group, name, scored, *parts):
        slot = concat_slots([start if p == "start" else slots[p] for p in parts], inv_freq)
        backbone.load_adapter_state(CartridgeState(name="arm", slots=[slot]), activate_name="arm")
        res = payload[group][name] = cae.score(backbone, f"{group} {name}", scored, verifier, args, mask=(1.0,))
        res["parts"], res["dict_style_tasks"] = list(parts), ca.dict_style_tasks(res["rows"])
        save()

    payload["alone"]["frozen"] = cae.score(backbone, "alone frozen", tasks_b, verifier, args)
    for s in ca.SEEDS22:
        run_arm("pair", f"{s}:saved", tasks, f"{s}:saved_a", f"{s}:saved_b")
        run_arm("pair", f"{s}:forward", tasks, "start", f"{s}:a", f"{s}:b")
        run_arm("pair", f"{s}:reversed", tasks, "start", f"{s}:b", f"{s}:a")
        run_arm("alone", f"{s}:saved_b", tasks_b, f"{s}:saved_b")
        run_arm("alone", f"{s}:b", tasks_b, "start", f"{s}:b")
        run_arm("alone_a", f"{s}:saved_a", tasks_a, f"{s}:saved_a")
        run_arm("alone_a", f"{s}:a", tasks_a, "start", f"{s}:a")
    run_arm("pair", "full:forward", tasks, "start", "full:a", "full:b")
    run_arm("pair", "full:reversed", tasks, "start", "full:b", "full:a")
    run_arm("alone", "full:b", tasks_b, "start", "full:b")
    # Descriptive: section 13's order reversed, B alone without the start
    # entry, section 21's shape compacted, and B compacted behind A itself.
    run_arm("pair", "s0:saved_reversed", tasks, "s0:saved_b", "s0:saved_a")
    run_arm("alone", "s0:b_no_start", tasks_b, "s0:b")
    run_arm("pair", "s0:saved_a_first", tasks, "s0:saved_a", "s0:b")
    run_arm("pair", "s0:behind_a", tasks, "s0:saved_a", "s0:b_behind_a")
    payload["verdict"] = ca.compacted_verdict(payload["pair"], payload["alone"])
    if drv.torch.cuda.is_available():
        payload["peak_vram_gb"] = drv.torch.cuda.max_memory_allocated() / 1e9
    save(finished=True)
    print(json.dumps(payload["verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
