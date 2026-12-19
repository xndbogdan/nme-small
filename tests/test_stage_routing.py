"""CPU tests for rank masks (stage routing) on the LoRA wrapper and backbone."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from nme.hybrid_backbone import HybridLlmBackbone, LoraLinearWrapper
from nme.idle_sleep import IdleSleepConfig, IdleSleepRunner, append_episode
from test_stage_isolation import QA, STAGE_A, STAGE_B, _build, _episode, _task


def _wrapper(rank: int = 4) -> LoraLinearWrapper:
    torch.manual_seed(0)
    w = LoraLinearWrapper(nn.Linear(6, 5), "l", rank=rank, alpha=8.0, seed=3)
    with torch.no_grad():
        w.lora_B.copy_(torch.randn_like(w.lora_B))
    return w


def _out(w, x, mask):
    w.rank_mask = None if mask is None else torch.tensor(mask, dtype=torch.float32)
    try:
        with torch.no_grad():
            return w(x)
    finally:
        w.rank_mask = None


def test_wrapper_rank_mask_selects_components() -> None:
    w = _wrapper()
    x = torch.randn(3, 7, 6)
    base = w.base(x)
    full = _out(w, x, None)
    assert torch.allclose(_out(w, x, [1, 1, 1, 1]), full)
    assert torch.allclose(_out(w, x, [0, 0, 0, 0]), base)
    # Two disjoint masks add up to the full delta.
    lo = _out(w, x, [1, 1, 0, 0]) - base
    hi = _out(w, x, [0, 0, 1, 1]) - base
    assert torch.allclose(lo + hi, full - base, atol=1e-6)
    # Per-row masks equal one-row-at-a-time masks.
    rows = [[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]
    per_row = _out(w, x, rows)
    for i, m in enumerate(rows):
        assert torch.allclose(per_row[i], _out(w, x[i:i + 1], m)[0], atol=1e-6)
    with pytest.raises(RuntimeError, match="entries for rank"):
        _out(w, x, [1, 1, 1])
    with pytest.raises(RuntimeError, match="rows"):
        _out(w, x, [[1, 1, 1, 1]] * 2)


def test_fixed_rank_mask_context_nests_and_restores() -> None:
    bb = _build(rank=4)
    w = next(iter(bb.wrappers.values()))
    assert w.rank_mask is None
    with bb.fixed_rank_mask([0, 0, 1, 1]):
        assert w.rank_mask.tolist() == [0, 0, 1, 1]
        with bb.fixed_rank_mask([1, 0, 0, 0]):
            assert w.rank_mask.tolist() == [1, 0, 0, 0]
        assert w.rank_mask.tolist() == [0, 0, 1, 1]
        # Routing never overrides a fixed (training) mask.
        bb.rank_mask_fn = lambda prompt: [0, 0, 0, 0]
        assert bb.route_masks(["ab"]) is None
        bb.rank_mask_fn = None
    assert w.rank_mask is None
    with bb.fixed_rank_mask(None):
        assert w.rank_mask is None
    with pytest.raises(ValueError, match="entries for rank"):
        with bb.fixed_rank_mask([1, 1]):
            pass


def _make_weights(bb) -> None:
    torch.manual_seed(7)
    for w in bb.wrappers.values():
        with torch.no_grad():
            w.lora_B.copy_(0.3 * torch.randn_like(w.lora_B))


def test_routed_scoring_masks_each_row_by_its_prompt() -> None:
    bb = _build(rank=4)
    _make_weights(bb)
    routes = {"ab": [1, 1, 0, 0], "mn": [0, 0, 1, 1], "12": [0, 0, 0, 0]}
    pairs = [STAGE_A[0], STAGE_B[0], QA[0], STAGE_A[1]]

    def alone(pair):
        mask = routes.get(pair[0], [1, 1, 1, 1])
        with bb.fixed_rank_mask(mask):
            return bb.score_examples([pair], batch_size=1)["loss"]

    want = [alone(p) for p in pairs]
    bb.rank_mask_fn = lambda prompt: routes.get(prompt)
    got = [bb.score_examples([p], batch_size=1)["loss"] for p in pairs]
    assert got == pytest.approx(want, abs=1e-6)
    # Batched: each row keeps its own route (same tokens counted, same mean).
    batched = bb.score_examples(pairs, batch_size=2)["loss"]
    bb.rank_mask_fn = None
    unrouted = bb.score_examples(pairs, batch_size=2)["loss"]
    assert batched != pytest.approx(unrouted, abs=1e-6)
    # No route (None) means all components on.
    bb.rank_mask_fn = lambda prompt: None
    assert bb.route_masks(["ab", "mn"]) is None
    assert bb.score_examples(pairs, batch_size=2)["loss"] == pytest.approx(unrouted, abs=1e-7)
    bb.rank_mask_fn = None
    assert all(w.rank_mask is None for w in bb.wrappers.values())


def test_retention_forward_is_routed() -> None:
    from nme.hybrid_retention import per_pair_token_nll

    bb = _build(rank=4)
    _make_weights(bb)
    with bb.fixed_rank_mask([0, 0, 0, 0]):
        base = per_pair_token_nll(bb, QA, batch_size=2)
    full = per_pair_token_nll(bb, QA, batch_size=2)
    bb.rank_mask_fn = lambda prompt: [0, 0, 0, 0]
    routed = per_pair_token_nll(bb, QA, batch_size=2)
    bb.rank_mask_fn = None
    assert routed == pytest.approx(base, abs=1e-6)
    assert routed != pytest.approx(full, abs=1e-6)


def test_tune_under_a_mask_ignores_the_masked_block() -> None:
    """Training the new block with the old block masked is training it on the
    frozen base: the old block's values change nothing, and it stays put."""

    def run(old_b_scale: float):
        bb = _build(rank=2)
        torch.manual_seed(11)
        for w in bb.wrappers.values():
            with torch.no_grad():
                w.lora_B.copy_(old_b_scale * torch.randn_like(w.lora_B))
        bb.grow_rank(2, seed=4)
        before = {k: (w.lora_A.detach().clone(), w.lora_B.detach().clone()) for k, w in bb.wrappers.items()}
        res = bb.tune(
            STAGE_B, steps=4, lr=1e-2, retention_examples=QA, retention_weight=0.2,
            frozen_rank=2, seed=3, distill_examples=QA, distill_weight=0.5, distill_topk=8,
            train_rank_mask=[0, 0, 1, 1],
        )
        after = {k: (w.lora_A.detach().clone(), w.lora_B.detach().clone()) for k, w in bb.wrappers.items()}
        assert all(w.rank_mask is None for w in bb.wrappers.values())
        return before, after, res

    b1, a1, r1 = run(0.5)
    b0, a0, r0 = run(0.0)
    for key in a1:
        # Old block bit-identical (frozen and masked).
        assert torch.equal(a1[key][0][:2], b1[key][0][:2])
        assert torch.equal(a1[key][1][:, :2], b1[key][1][:, :2])
        # New block: identical whatever the old block held.
        assert torch.allclose(a1[key][0][2:], a0[key][0][2:], atol=1e-6)
        assert torch.allclose(a1[key][1][:, 2:], a0[key][1][:, 2:], atol=1e-6)
        assert not torch.equal(a1[key][1][:, 2:], b1[key][1][:, 2:])
    for field in ("task_loss_before", "task_loss_after", "distill_loss_before"):
        assert r1[field] == pytest.approx(r0[field], abs=1e-6)


def test_runner_grow_mask_on_real_adapter_learns_stage_b_on_the_base(tmp_path) -> None:
    """The stage-1 block a grow_mask runner promotes is the block it would
    have learned with no stage-0 weights at all; the promoted adapter sums
    both blocks (nothing stays masked after the tune)."""

    def gate_eval(backbone, tasks):
        rows = []
        for task in tasks:
            ok = backbone._step_counter >= (4 if task.task_id == "dev0" else 8)
            name = task.hidden_tests.split("def ", 1)[1].split("(", 1)[0]
            rows.append({"task_id": task.task_id, "outcomes": [[name, bool(ok)]]})
        return rows

    def run(name: str, stage_a_b_scale: float):
        bb = _build(rank=2)
        cfg = IdleSleepConfig(
            state_dir=tmp_path / name / "state", episodes_path=tmp_path / name / "ep.jsonl",
            tune_steps=4, tune_attempts=1, lr=2e-2, bootstrap_samples=200, max_seq_len=64,
            stage_isolation="grow_mask", old_stage_pairs="drop", isolation_rank=2,
            isolation_max_rank=8, distill_weight=1.0, distill_topk=8,
        )
        runner = IdleSleepRunner(
            bb, config=cfg, gate_eval=gate_eval,
            retention_eval=lambda _b: {"capability_error": 0.0, "capability_correct_nll": 0.05},
            gate_tasks_by_stage={0: [_task("dev0", "test_a")], 1: [_task("dev1", "test_b")]},
            replay_pairs=QA, resource_probe=None, general_distill_pairs=[STAGE_A[2]],
        )
        append_episode(cfg.episodes_path, _episode("s0", 0, STAGE_A[0]))
        assert runner.run_once(check_resources=False)["active_after"] == "v1"
        # Replace the promoted stage-0 block's B (same A) to vary what stage 1
        # would see if it were not masked.
        for w in bb.wrappers.values():
            with torch.no_grad():
                w.lora_B.mul_(stage_a_b_scale)
        bb.register_adapter("v1")
        append_episode(cfg.episodes_path, _episode("s1", 1, STAGE_B[0]))
        r1 = runner.run_once(check_resources=False)
        a1 = r1["tune_attempts"][0]
        assert a1["status"] == "promoted" and a1["isolation"]["train_rank_mask"] == {
            "masked": [0, 2], "trained": [2, 4], "train_losses_masked": True,
        }
        assert a1["distill"]["teacher"] == "base (masked v1)"
        assert all(w.rank_mask is None for w in bb.wrappers.values())
        # KL to the entry adapter under the same mask (the base): it starts at
        # 0 and the stage-0 block's values cannot reach it (checked below).
        assert a1["distill"]["applied"] and abs(a1["train"]["distill_loss_before"]) < 1e-6
        return HybridLlmBackbone.load_adapter_file(runner.store.adapter_path("v2"))

    v2_kept = run("kept", 1.0)
    v2_zero = run("zeroed", 0.0)
    for key in v2_kept.layers:
        a_k, b_k = v2_kept.layers[key]
        a_z, b_z = v2_zero.layers[key]
        assert torch.allclose(a_k[2:], a_z[2:], atol=1e-6)
        assert torch.allclose(b_k[:, 2:], b_z[:, 2:], atol=1e-6)
        assert float(b_k[:, 2:].abs().sum()) > 0.0
        # The stage-0 block is kept (rescaled by the function-preserving grow).
        assert float(b_k[:, :2].abs().sum()) > 0.0 and float(b_z[:, :2].abs().sum()) == 0.0


def test_tune_never_routes_and_restores_the_router() -> None:
    bb = _build(rank=4)
    _make_weights(bb)
    seen = []

    def router(prompt):
        seen.append(prompt)
        return [0, 0, 0, 0]

    bb.rank_mask_fn = router
    bb.tune(STAGE_B, steps=2, lr=1e-2, retention_examples=QA, seed=1)
    assert seen == [] and bb.rank_mask_fn is router
    bb.rank_mask_fn = None


def test_runner_grow_mask_refuses_unrecorded_trained_weights(tmp_path) -> None:
    """A trained adapter loaded by hand into a fresh state dir looks like an
    unpromoted v0; grow_mask must not tune unmasked on top of it."""
    bb = _build(rank=2)
    _make_weights(bb)
    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state", episodes_path=tmp_path / "ep.jsonl",
        tune_steps=2, tune_attempts=1, lr=1e-2, bootstrap_samples=200, max_seq_len=64,
        stage_isolation="grow_mask", old_stage_pairs="drop", isolation_rank=2,
    )
    runner = IdleSleepRunner(
        bb, config=cfg,
        gate_eval=lambda b, tasks: [
            {"task_id": t.task_id, "outcomes": [["test_b", False]]} for t in tasks
        ],
        retention_eval=lambda b: {"capability_error": 0.0, "capability_correct_nll": 0.05},
        gate_tasks_by_stage={1: [_task("dev1", "test_b")]}, resource_probe=None,
    )
    append_episode(cfg.episodes_path, _episode("s1", 1, STAGE_B[0]))
    before = {k: w.lora_B.detach().clone() for k, w in bb.wrappers.items()}
    with pytest.raises(RuntimeError, match="no promotion record"):
        runner.run_once(check_resources=False)
    for k, w in bb.wrappers.items():
        assert torch.equal(w.lora_B.detach(), before[k])
