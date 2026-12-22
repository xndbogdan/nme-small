"""Section 22: task set 4, the build behind a prefix and the decision rule."""

import sys
from pathlib import Path

import pytest
import torch
from test_kv_cartridge import _with_slots, env, pytestmark as needs_model  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prefixed_cartridges_eval as pe  # noqa: E402

from nme import cross_api as ca  # noqa: E402
from nme import kv_cartridge as kc  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    hidden_test_names, make_repo_api_extra_dev, make_repo_api_suite, verify_repo_api_solution,
)

TASKS = ca.make_store_only_tasks()
VERIFIER = RealPytestVerifier(timeout=60.0, hash_seeds=(0,))


def test_set_4_is_fresh_and_names_no_member():
    assert len({t.function_name for t in TASKS}) == len(TASKS) == 10
    old = [t for ts in make_repo_api_suite().values() for t in ts]
    old += [t for ts in make_repo_api_extra_dev().values() for t in ts]
    old += ca.make_cross_api_tasks() + ca.make_cross_api_tasks_2() + ca.make_cross_api_tasks_3()
    assert not {t.function_name for t in TASKS} & {t.function_name for t in old}
    for t in TASKS:
        assert len(hidden_test_names(t.hidden_tests)) == 4
        for name in ca.STORE_API - {"AdapterStore"}:
            assert name not in t.user_message()
        assert "imported name." in t.description
    # The sleep pairs come from the train split, which is never scored here.
    assert len(pe.stage_tasks(1)) == 6 and len(pe.stage_tasks(0)) == 10
    assert not any("train" in t.task_id for t in pe.stage_tasks(0) + pe.stage_tasks(1))
    assert all(not t.api_excerpt for t in pe.stage_tasks(1))


@pytest.mark.parametrize("task", TASKS, ids=[t.function_name for t in TASKS])
def test_every_check_needs_the_store(task):
    def score(code):
        return verify_repo_api_solution(code, task, verifier=VERIFIER)

    good = score(task.reference_code)
    assert good.passed and good.tests_total == 4, good.output
    _fields, store = ca.required_members(task)
    for method in store - {"AdapterStore"}:
        assert score(task.reference_code.replace(method, "get_" + method)).tests_passed == 0
    head = task.buggy_code.split("    raise")[0]
    for value in ("None", "0", "[]", "''", "{}"):
        assert score(head + f"    return {value}\n").tests_passed <= 1


def test_sleep_pairs_end_like_the_tuned_ones(tmp_path):
    import json

    (tmp_path / "idle_sleep_state").mkdir()
    episodes = [{"episode_id": i, "prompt": "p" + i, "completion": "c" + i} for i in "xyz"]
    (tmp_path / "sleep_episodes.jsonl").write_text("\n".join(map(json.dumps, episodes)))
    cycles = [{"stage": 0, "episode_ids": ["z", "x"], "tune_attempts": [{"train": {"slot": {"digest": "d"}}}]},
              {"stage": 0, "episode_ids": [], "tune_attempts": []}]
    (tmp_path / "idle_sleep_state" / "sleep_history.jsonl").write_text("\n".join(map(json.dumps, cycles)))
    assert pe.sleep_pairs(tmp_path, "<E>") == {0: ([("pz", "cz<E>"), ("px", "cx<E>")], "d")}


@needs_model
def test_without_a_prefix_the_build_is_the_tuned_one(env):
    bb = env.fresh(init="am", p=32, am_nnls_iters=60)
    bb.tune(env.pairs_a, stage=0, steps=0)
    slot, info = pe.build(env.fresh(init="am", p=32, am_nnls_iters=60), 0, [], env.pairs_a)
    assert slot.digest() == bb.slots[0].digest() and info["out_err_mean"] < 1


@needs_model
def test_a_prefix_changes_only_what_the_document_saw(env):
    bb = _with_slots(env, None)
    prefix, other = bb._ids("<|im_start|>system\nClocks keep time.<|im_end|>\n"), bb._ids("<|im_start|>user\nHello")
    inv_freq = kc._find_rotary(bb.model).inv_freq
    # Prefix, then the cartridge built behind it, is the two encoded in one pass.
    ids = bb.doc_ids(1)
    with torch.no_grad():
        keys, values = bb._capture_doc_kv([*prefix, *ids])
        pk, pv = bb._capture_doc_kv(prefix)
    slot, _ = pe.build(bb, 1, prefix)
    whole = kc.concat_slots([kc.CartridgeSlot(keys=pk, values=pv, logical_len=len(prefix)), slot], inv_freq)
    assert whole.logical_len == len(prefix) + len(ids)
    for got, want in zip(whole.keys + whole.values, keys + values):
        assert torch.allclose(got, want, atol=2e-3 * float(want.abs().max()))
    # The first token's entry is the same for every text and keeps the prefix's positions.
    start = pe.start_entry(bb, prefix)
    assert (start.p, start.logical_len) == (1, len(prefix))
    assert pe.relative_difference(start, pe.start_entry(bb, other)) < 1e-4
    # Compacted: same size and span as without a prefix, but other contents.
    am = env.fresh(init="am", p=32, am_nnls_iters=60)
    behind, _ = pe.build(am, 1, prefix, env.pairs_b)
    alone, _ = pe.build(am, 1, [], env.pairs_b)
    assert (behind.p, behind.logical_len) == (alone.p, alone.logical_len) == (32, len(ids))
    assert behind.digest() != alone.digest()
    pair = kc.concat_slots([start, behind, alone], inv_freq)
    assert pair.p == 65 and pair.logical_len == len(prefix) + 2 * len(ids)
    assert all(float(b[:, 0].abs().max()) == 0 for b in pair.beta)


def test_verdict_rule():
    def got(fwd=(60, 60), rev=(60, 60), alone=(56, 56), ref=(56, 56), full=(64, 64, 60), frozen=8, saved=(28, 28)):
        def arm(n):
            return {"passed": n}
        pair = {"full:forward": arm(full[0]), "full:reversed": arm(full[1])}
        one = {"full:b": arm(full[2]), "frozen": arm(frozen)}
        for i, s in enumerate(ca.SEEDS22):
            pair |= {f"{s}:forward": arm(fwd[i]), f"{s}:reversed": arm(rev[i]), f"{s}:saved": arm(saved[i])}
            one |= {f"{s}:b": arm(alone[i]), f"{s}:saved_b": arm(ref[i])}
        return ca.compacted_verdict(pair, one)

    v = got()
    assert v["verdict"] == "recipe" and not v["blame"] and v["gain_over_saved_pair"] == {"s0": 32, "s1": 32}
    assert got(fwd=(54, 54), alone=(48, 48))["verdict"] == "recipe"
    assert got(fwd=(54, 53))["levels"]["forward"] == "partial"
    v = got(rev=(36, 30))
    assert (v["verdict"], v["levels"]["reversed"], v["blame"]) == ("boundary", "fails", {"reversed": "compaction"})
    assert got(rev=(36, 30), full=(64, 50, 60))["blame"] == {"reversed": "not_compaction_alone"}
    v = got(alone=(40, 30))
    assert (v["levels"]["alone"], v["blame"]) == ("fails", {"alone": "compaction"})
    assert got(alone=(47, 56), full=(64, 64, 40))["blame"] == {"alone": "not_compaction_alone"}
    v = got(frozen=33)
    assert (v["verdict"], v["levels"]["alone"]) == ("boundary", "uninformative")


def test_the_committed_result_follows_the_rule():
    import json

    root = Path(__file__).resolve().parents[1]
    got = json.loads((root / "results/repo_api_v06/prefixed_cartridges/summary.json").read_text())
    assert got["finished"] and got["verdict"] == ca.compacted_verdict(got["pair"], got["alone"])
    assert got["tasks_b_sha256"] == ca.tasks_sha256(pe.stage_tasks(1) + TASKS)
    assert got["verdict"]["levels"] == {"forward": "partial", "reversed": "works", "alone": "works"}
