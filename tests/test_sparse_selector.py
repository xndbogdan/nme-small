"""CPU tests of sparse mask selection, ``SparseDeltaBackbone._tune`` and the
runner opt-in (Gate-1 tests 17 [real-runner part], 20-28 of section 4 of
.claude/v07b_wip/step3_design_review.md).

Unit and selector tests use a tiny random ``Qwen2ForCausalLM`` (from a config:
no download) with non-reentrant gradient checkpointing, so capture runs as it
does on the 7B; the model-level tests (25, 28) load
Qwen/Qwen2.5-Coder-0.5B-Instruct in fp32 on the CPU (local files only; the
gate requires ``pytest -rs`` to show 0 skips).  Each test names the mutation
it must catch.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import nme.sparse_delta as sd
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone
from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, new_episode_id
from nme.sparse_delta import (
    SparseAdapterState,
    SparseConfig,
    SparseDeltaBackbone,
    SparseMaskSelector,
    SparseSlot,
    _replace_with_sparse_wrappers,
    overlap_count,
    stream_capped_topk,
)
from test_idle_sleep import FakeBackbone, StrictFakeBackbone, make_runner, make_task
from test_repo_api_experiment import _load_driver
from test_sparse_delta import MODEL_ID, _cached, _cfg, _Tok

TARGETS = tuple(HybridBackboneConfig().target_modules)
TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tiny(dtype=torch.float32, *, layers: int = 2, hidden: int = 32, inter: int = 48, seed: int = 0,
          max_seq_len: int = 256, checkpointing: bool = True, **scfg) -> SparseDeltaBackbone:
    """A tiny random Qwen2 with sparse wrappers on every LoRA target, loaded
    as ``_load_base_model`` leaves a model (frozen, checkpointing, input
    grads, no cache, eval)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=64, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg).to(dtype)
    for p in model.parameters():
        p.requires_grad_(False)
    if checkpointing:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.eval()
    name = {torch.float64: "float64", torch.float32: "float32"}[dtype]
    scfg.setdefault("delta_dtype", name)
    scfg.setdefault("store_dtype", "float64" if dtype == torch.float64 else "float32")
    sc = SparseConfig(**scfg)
    wrappers = _replace_with_sparse_wrappers(model, target_names=set(TARGETS), sparse_config=sc)
    return SparseDeltaBackbone(
        model, _Tok(),
        HybridBackboneConfig(adapter_rank=1, max_seq_len=max_seq_len, device="cpu", gradient_checkpointing=checkpointing),
        wrappers, device=torch.device("cpu"), sparse_config=sc,
    )


def _pairs(n: int, *, seed: int = 0, length: int = 40) -> list[tuple[str, str]]:
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        chars = torch.randint(0, 26, (length + 7 * i,), generator=gen).tolist()
        text = "".join(chr(97 + c) for c in chars)
        out.append((f"prompt {i}: " + text[: len(text) // 2], text[len(text) // 2:] + "~"))
    return out


OWN = _pairs(3, seed=1)
OTHER = _pairs(3, seed=2, length=30)


def _with_cfg(bb: SparseDeltaBackbone, **kw) -> SparseConfig:
    bb.sparse_config = dataclasses.replace(bb.sparse_config, **kw)
    return bb.sparse_config


def _slot_state(bb: SparseDeltaBackbone, supports: list[dict[str, torch.Tensor] | None], *, seed: int = 0,
                scale: float = 0.05, meta=None) -> SparseAdapterState:
    """A state whose slot i has the given support (random values)."""
    gen = torch.Generator().manual_seed(seed)
    slots = []
    for i, sup in enumerate(supports):
        if sup is None:
            slots.append(None)
            continue
        idx = {k: v.to(torch.int32).sort().values for k, v in sup.items()}
        vals = {k: torch.randn(int(v.numel()), generator=gen) * scale for k, v in idx.items()}
        slots.append(SparseSlot(idx=idx, values=vals, meta=dict(meta or {"stage": i})))
    return SparseAdapterState(slots=slots, shapes=bb.shapes, name="state")


def _random_supports(bb, k: int, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {key: torch.randperm(o * i, generator=gen)[:k].sort().values for key, (o, i) in bb.shapes.items()}


def _greedy(scores: torch.Tensor, n_cols: int, cap: int, k: int) -> list[int]:
    """Sequential greedy capped top-k (review_capped_topk_vectorised.py)."""
    order = torch.sort(scores, descending=True, stable=True).indices
    out, counts = [], {}
    for e in order.tolist():
        if not math.isfinite(float(scores[e])):
            continue
        c = e % n_cols
        if cap <= 0 or counts.get(c, 0) < cap:
            counts[c] = counts.get(c, 0) + 1
            out.append(e)
            if len(out) == k:
                break
    return sorted(out)


def _slot_nonempty(bb, i: int) -> bool:
    return bb.rank > i and any(w.nonempty[i] for w in bb.wrappers.values())


def _grow_mask_layout_ok(bb: SparseDeltaBackbone, runner) -> None:
    """The driver's ``_check_sparse_slots`` (design 5.3) under grow_mask:
    pairwise disjoint; every non-empty slot has an int ``meta.stage``; an
    empty slot only as slot 0 before any promotion or as the not-yet-trained
    last slot.  Raises RuntimeError otherwise."""
    out = _load_driver()._check_sparse_slots(bb, runner)
    assert [r["index"] for r in out] == list(range(bb.rank))


# ---------------------------------------------------------------------------
# 17 (real-runner part). _promote passes no state
# ---------------------------------------------------------------------------
def test_17_real_runner_promotes_a_tuned_slot_via_promote_without_a_state(tmp_path) -> None:
    """Mutation caught: dropping the ``state is None`` branch of
    ``register_adapter`` (``_promote`` calls ``register_adapter(name)``:
    TypeError inside ``run_once``)."""
    bb = _tiny(select="grad")
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    runner = make_runner(
        tmp_path, bb, gate_tasks_by_stage={0: [dev0]}, tune_attempts=1, tune_steps=2,
        outcome_fn=lambda b, task, name: name != "test_new0" or _slot_nonempty(b, 0),
        max_seq_len=128,
    )
    for i, (p, c) in enumerate(OWN[:2]):
        append_episode(tmp_path / "episodes.jsonl", SleepEpisode(
            episode_id=new_episode_id(f"t{i}"), task_id=f"t{i}", stage=0, prompt=p, completion=c[:-1],
            diff=make_patch_diff("a", "b"), verifier_pass=True, verifier_score=1.0,
            verifier_tests_passed=1, verifier_tests_total=1, source="test",
        ))
    rec = runner.run_once(check_resources=False)
    (attempt,) = rec["tune_attempts"]
    assert attempt["status"] == "promoted" and rec["active_after"] == "v1"
    assert runner.store.active_info()["active"] == "v1"
    assert attempt["train"]["target_slot"] == 0 and attempt["other_pairs"]["n_pairs"] == 0
    on_disk = SparseDeltaBackbone.load_adapter_file(runner.store.adapter_path("v1"))
    assert isinstance(on_disk, SparseAdapterState) and on_disk.rank == 1
    assert on_disk.slots[0].meta["stage"] == 0 and on_disk.slots[0].meta["select"] == "grad"
    assert on_disk.slots[0].digest() == bb.adapter_bank["v1"].slots[0].digest()
    assert bb.adapter_parameters() == [] and bb.slot_meta[0]["mask_digest"] == on_disk.slots[0].mask_digest()


# ---------------------------------------------------------------------------
# 20. Capture
# ---------------------------------------------------------------------------
def test_20_capture_is_exact_one_record_per_module_and_never_keyed_by_data_ptr(monkeypatch) -> None:
    """Train mode with non-reentrant checkpointing, fp64.  Mutation caught:
    deduplicating X by ``data_ptr`` (different layers' recomputed inputs
    reuse freed buffers within one backward)."""
    bb = _tiny(torch.float64, layers=4, hidden=64, inter=96, select="grad")
    pairs = _pairs(3, seed=5, length=110)
    sel = SparseMaskSelector(bb, max_length=512)
    ptrs: list[tuple[int, str, int]] = []
    orig = SparseMaskSelector._sink

    def spy(self, key, x, g):
        ptrs.append((self._cur_pair, key, x.data_ptr()))
        return orig(self, key, x, g)

    monkeypatch.setattr(SparseMaskSelector, "_sink", spy)
    inputs: dict[tuple[int, str], list[torch.Tensor]] = {}
    hooks = [
        w.register_forward_hook(
            lambda _m, inp, _out, k=k: inputs.setdefault((sel._cur_pair, k), []).append(inp[0].detach().clone())
        )
        for k, w in bb.wrappers.items()
    ]
    try:
        store = sel.capture(pairs)
    finally:
        for h in hooks:
            h.remove()
    assert not bb.model.training and bb._runtime.capture is None
    assert bool(getattr(bb.model, "is_gradient_checkpointing", False))
    # Precondition: within one pair's backward, two different layers' inputs
    # sit at the same address (so data_ptr cannot be an X key).
    layers_at: dict[tuple[int, int], set[int]] = {}
    for p, key, ptr in ptrs:
        layers_at.setdefault((p, ptr), set()).add(sd._layer_index(key))
    assert any(len(v) > 1 for v in layers_at.values()), "no cross-layer data_ptr reuse observed"
    # One backward record per module and pair.
    assert store.records == {k: len(pairs) for k in bb.wrappers}
    assert sorted(store.G) == sorted(bb.wrappers) and all(sorted(v) == [0, 1, 2] for v in store.G.values())
    # X per (layer, group): one entry per attention block / MLP group, equal
    # to every member's actual input (forward and checkpoint recompute).
    assert len(store.X) == 4 * 4
    # Forward + checkpoint recompute (which may stop early, after the last
    # saved tensor it needs: then a layer's last module runs once).
    assert sorted(inputs) == sorted((p, k) for p in range(3) for k in bb.wrappers)
    assert all(1 <= len(xs) <= 2 for xs in inputs.values())
    assert sum(len(xs) == 2 for xs in inputs.values()) >= len(inputs) // 2
    for (p, key), xs in inputs.items():
        for x in xs:
            assert torch.equal(store.x(key, p), x.reshape(-1, x.shape[-1])), (p, key)
    # G = sum_p g_p^T X_p equals autograd's gradient of a dense delta.
    deltas = {
        k: torch.zeros(w.out_features, w.in_features, dtype=torch.float64, requires_grad=True)
        for k, w in bb.wrappers.items()
    }
    hooks = [
        w.register_forward_hook(lambda _m, inp, out, d=deltas[k]: out + F.linear(inp[0], d))
        for k, w in bb.wrappers.items()
    ]
    bb.model.train()
    try:
        for pair in pairs:
            bb.model(**bb.collate_pairs([pair], max_length=512)).loss.backward()
    finally:
        bb.model.eval()
        for h in hooks:
            h.remove()
    for k in bb.wrappers:
        ref = deltas[k].grad
        assert torch.allclose(store.grad(k), ref, rtol=1e-9, atol=1e-13 * float(ref.abs().max())), k


def test_20_layer_group_mode_equals_single_pass() -> None:
    bb = _tiny(layers=3, select="contrast")
    single = SparseMaskSelector(bb, max_length=256)
    idx1, rec1 = single.select(OWN, other_pairs=OTHER, target=0)
    grouped = SparseMaskSelector(bb, dataclasses.replace(bb.sparse_config, host_store_gb=1e-9), max_length=256)
    idx2, rec2 = grouped.select(OWN, other_pairs=OTHER, target=0)
    assert rec1["layer_groups"] == 1 and rec2["layer_groups"] == 3
    assert all(torch.equal(idx1[k], idx2[k]) for k in bb.wrappers)
    assert rec1["mask_digest"] == rec2["mask_digest"]
    assert rec1["store_bytes"] == rec2["store_bytes"] == rec1["store_bytes_estimate"] > 0
    assert rec2["store_peak_bytes"] < rec1["store_peak_bytes"]
    assert rec1["capture_mode"] == "train_checkpointed"


# ---------------------------------------------------------------------------
# 21. Selection side effects
# ---------------------------------------------------------------------------
def test_21_selection_leaves_rng_and_eval_mode_and_refuses_dropout(monkeypatch) -> None:
    """Mutations caught: a draw from the global RNG during selection; the
    model left in train mode; the dropout refusal dropped."""
    bb = _tiny(select="contrast")
    for select in ("contrast", "fisher", "random"):
        sel = SparseMaskSelector(bb, dataclasses.replace(bb.sparse_config, select=select), max_length=256)
        torch.manual_seed(1234)
        state = torch.get_rng_state()
        sel.select(OWN, other_pairs=OTHER, target=0, seed=3)
        assert torch.equal(state, torch.get_rng_state()), select
        assert not bb.model.training and not any(m.training for m in bb.model.modules()), select
        assert bb._runtime.capture is None and bb._runtime.capture_keys is None
    sel = SparseMaskSelector(bb, max_length=256)
    # A dropout of p > 0 anywhere, or attention dropout, refuses selection.
    layer = bb.model.model.layers[0]
    layer.extra_dropout = nn.Dropout(0.1)
    with pytest.raises(RuntimeError, match="dropout"):
        sel.select(OWN, other_pairs=OTHER, target=0)
    layer.extra_dropout = nn.Dropout(0.0)  # p = 0 is no randomness
    sel.select(OWN, other_pairs=OTHER, target=0)
    del layer.extra_dropout
    bb.model.config.attention_dropout = 0.1
    try:
        with pytest.raises(RuntimeError, match="attention_dropout"):
            sel.select(OWN, other_pairs=OTHER, target=0)
    finally:
        bb.model.config.attention_dropout = 0.0
    # An exception mid-capture still leaves eval mode and no capture behind.
    def boom(self, key, x, g):
        raise RuntimeError("boom")

    monkeypatch.setattr(SparseMaskSelector, "_sink", boom)
    with pytest.raises(RuntimeError, match="boom"):
        SparseMaskSelector(bb, dataclasses.replace(bb.sparse_config, select="grad"), max_length=256).select(
            OWN, target=0
        )
    assert not bb.model.training and bb._runtime.capture is None


# ---------------------------------------------------------------------------
# 22. Selector
# ---------------------------------------------------------------------------
def test_22_streamed_pool_and_vectorised_cap_equal_sequential_greedy() -> None:
    """Mutations caught: the kthvalue prefilter dropping ties; an unstable
    sort; owned entries not excluded; the rank-in-column cap off by one."""
    g = torch.Generator().manual_seed(0)
    checked = raised = 0
    for trial in range(300):
        rows = int(torch.randint(2, 30, (1,), generator=g))
        n_cols = int(torch.randint(2, 30, (1,), generator=g))
        n = rows * n_cols
        scores = torch.randint(0, 6, (n,), generator=g).float()  # heavy ties
        owned_mask = torch.rand(n, generator=g) < 0.2
        if trial % 3 == 0:
            scores[torch.rand(n, generator=g) < 0.05] = float("nan")
        cap = int(torch.randint(0, 4, (1,), generator=g))  # 0 = uncapped
        k_max = max(2, min(n // 2, cap * n_cols if cap else n // 2))
        k = int(torch.randint(1, k_max, (1,), generator=g))
        pool = [k, 2 * k, 4 * k, n][trial % 4]
        row_chunk = [1, 3, 7, 64][trial % 4]
        ref_scores = scores.clone()
        ref_scores[owned_mask] = float("-inf")
        ref = _greedy(ref_scores, n_cols, cap, k)
        owned = owned_mask.nonzero(as_tuple=True)[0]
        mat = scores.view(rows, n_cols)
        before = scores.clone()
        try:
            got, info = stream_capped_topk(
                lambda r0, r1: mat[r0:r1], rows, n_cols, k, cap, owned=owned, pool=pool, row_chunk=row_chunk,
            )
        except RuntimeError:
            # Only when infeasible, or when the capped greedy needs entries
            # beyond the twice-doubled pool.
            raised += 1
            n_finite = int((torch.isfinite(ref_scores)).sum())
            assert len(ref) < k or pool * 4 < n_finite, trial
            continue
        checked += 1
        assert got.tolist() == ref, trial
        assert not owned_mask[got].any() and torch.isfinite(scores[got]).all()
        # The score source is never modified (owned entries are masked on a copy).
        assert torch.allclose(scores, before, rtol=0, atol=0, equal_nan=True)
    assert checked >= 250, (checked, raised)


def test_22_pool_doubling_on_a_shortfall_then_raise() -> None:
    """Mutation caught: no pool doubling (the first pool's shortfall raises)."""
    scores = torch.empty(4, 4)
    for r in range(4):
        scores[r, 0] = 100.0 - r
        for c in range(1, 4):
            scores[r, c] = 50.0 - (3 * r + c)
    ref = _greedy(scores.reshape(-1), 4, 1, 4)
    got, info = stream_capped_topk(lambda a, b: scores[a:b], 4, 4, 4, 1, pool=4, row_chunk=2)
    assert got.tolist() == ref and info["retries"] == 1 and info["pool"] == 8
    # Infeasible (5 entries with at most 1 per column of 4): 2 doublings, then raise.
    with pytest.raises(RuntimeError, match="2 pool doublings"):
        stream_capped_topk(lambda a, b: scores[a:b], 4, 4, 5, 1, pool=5, row_chunk=2)
    # Through the selector: a pool of k on a matrix with a dominant column.
    bb = _tiny(select="grad", pool_factor=1, col_cap=1.0)
    _idx, rec = SparseMaskSelector(bb, max_length=256).select(OWN, target=0)
    assert sum(rec["pool_retries"].values()) > 0


def test_22_contrast_eps_floor() -> None:
    """Mutation caught: no fallback when the median is 0 (dead rows or
    columns, or no other-data signal, give inf scores)."""
    assert float(sd._contrast_eps(torch.zeros(10), 0.05)) == pytest.approx(0.05)
    half_dead = torch.tensor([0.0] * 6 + [1.0, 2.0, 3.0, 4.0])
    assert float(sd._contrast_eps(half_dead, 0.05)) == pytest.approx(0.05 * 1.0)
    assert float(sd._contrast_eps(torch.arange(1.0, 12.0), 0.05)) == pytest.approx(0.05 * 6.0)


def test_22_contrast_with_zero_other_stats_ranks_as_grad(monkeypatch) -> None:
    bb = _tiny(select="contrast", contrast_eps=0.25)  # sqrt(0.25) = 0.5: exact scaling
    grad_idx, _ = SparseMaskSelector(bb, dataclasses.replace(bb.sparse_config, select="grad"), max_length=256).select(
        OWN, target=0
    )
    real = SparseMaskSelector.other_stats

    def zero_stats(self, pairs):
        st = real(self, pairs)
        return {"msx": {k: torch.zeros_like(v) for k, v in st["msx"].items()},
                "msg": {k: torch.zeros_like(v) for k, v in st["msg"].items()}, "tokens": st["tokens"]}

    monkeypatch.setattr(SparseMaskSelector, "other_stats", zero_stats)
    idx, rec = SparseMaskSelector(bb, max_length=256).select(OWN, other_pairs=OTHER, target=0)
    assert all(torch.equal(idx[k], grad_idx[k]) for k in bb.wrappers)
    assert all(math.isfinite(v) for v in rec["score_threshold"].values())


def test_22_random_selector_is_seeded_uncapped_and_disjoint_from_owned() -> None:
    """Mutation caught: random draws not excluding owned entries."""
    bb = _tiny(select="random")
    owned_sup = _random_supports(bb, 40, seed=9)
    bb.load_adapter_state(_slot_state(bb, [owned_sup]))
    bb.grow_rank(1)
    sel = SparseMaskSelector(bb, max_length=256)
    with bb.fixed_rank_mask([0.0, 1.0]):
        a, rec = sel.select(OWN, target=1, seed=11)
        b, _ = sel.select(OWN, target=1, seed=11)
        c, _ = sel.select(OWN, target=1, seed=12)
    assert all(torch.equal(a[k], b[k]) for k in bb.wrappers)
    assert any(not torch.equal(a[k], c[k]) for k in bb.wrappers)
    cfg = bb.sparse_config
    for i, (key, w) in enumerate(bb.wrappers.items()):
        n_total = w.in_features * w.out_features
        k = cfg.budget(w.in_features, w.out_features, 40)
        assert a[key].dtype == torch.int32 and int(a[key].numel()) == k
        assert bool((a[key][1:] > a[key][:-1]).all())
        assert overlap_count(a[key], owned_sup[key]) == 0
        # The design's generator: tune seed + random_seed_offset + 1009 * wrapper index.
        gen = torch.Generator().manual_seed(11 + 7919 + 1009 * i)
        assert torch.equal(sd._random_support(n_total, k, owned_sup[key], gen).to(torch.int32), a[key])
    assert rec["overlap_with_owned"] == 0 and rec["layer_groups"] == 0 and rec["own_tokens"] > 0
    assert set(rec["col_cap_by_type"].values()) == {0}  # never capped
    assert all(0.0 <= v <= 1.0 for v in rec["counterfactual_overlap"].values())


def test_22_mask_cache_hits_on_identical_inputs_and_misses_on_changed_ones() -> None:
    """Mutations caught: a cache key without the other pairs or without the
    owned support."""
    bb = _tiny(select="contrast")
    cache: dict = {}
    sel = SparseMaskSelector(bb, max_length=256)
    a, ra = sel.select(OWN, other_pairs=OTHER, target=0, cache=cache)
    b, rb = sel.select(OWN, other_pairs=OTHER, target=0, cache=cache)
    assert ra["mask_cache_hit"] is False and rb["mask_cache_hit"] is True and len(cache) == 1
    assert all(torch.equal(a[k], b[k]) for k in bb.wrappers)
    assert rb["counterfactual_overlap"] == ra["counterfactual_overlap"] and rb["mask_digest"] == ra["mask_digest"]
    assert set(rb["seconds"]) == {"cache_lookup"}
    b[next(iter(b))][0] = -5  # a hit hands out copies
    again, _ = sel.select(OWN, other_pairs=OTHER, target=0, cache=cache)
    assert torch.equal(again[next(iter(again))], a[next(iter(a))])
    # Changed other pairs: a miss.
    _c, rc = sel.select(OWN, other_pairs=OTHER[:2], target=0, cache=cache)
    assert rc["mask_cache_hit"] is False and len(cache) == 2
    # Changed owned support (same shape, slot 0 loaded): a miss.
    bb.load_adapter_state(_slot_state(bb, [_random_supports(bb, 10, seed=1)]))
    bb.grow_rank(1)
    with bb.fixed_rank_mask([0.0, 1.0]):
        _d, rd = sel.select(OWN, other_pairs=OTHER, target=1, cache=cache)
        bb.load_adapter_state(_slot_state(bb, [_random_supports(bb, 10, seed=2), None]))
        _e, re_ = sel.select(OWN, other_pairs=OTHER, target=1, cache=cache)
        _f, rf = sel.select(OWN, other_pairs=OTHER, target=1, cache=cache)
    assert rd["mask_cache_hit"] is False and re_["mask_cache_hit"] is False and rf["mask_cache_hit"] is True
    assert rd["cache_key"] != re_["cache_key"]


def test_22_counterfactual_overlap_is_one_on_the_own_top_k_and_zero_at_stage_a() -> None:
    """Mutation caught: the counterfactual track excluding owned entries."""
    bb = _tiny(select="contrast")
    sel = SparseMaskSelector(bb, max_length=256)
    s_a, rec_a = sel.select(OWN, other_pairs=OTHER, target=0)
    assert rec_a["counterfactual_overlap"] == {t: 0.0 for t in TYPES} and rec_a["owned_values"] == 0
    # Slot 0 = exactly B's unconstrained top-k (same pairs, slot 0 masked).
    bb.load_adapter_state(_slot_state(bb, [s_a]))
    bb.grow_rank(1)
    with bb.fixed_rank_mask([0.0, 1.0]):
        s_b, rec_b = sel.select(OWN, other_pairs=OTHER, target=1)
    assert rec_b["counterfactual_overlap"] == {t: 1.0 for t in TYPES}
    assert rec_b["overlap_with_owned"] == 0 and rec_b["owned_values"] == sum(int(v.numel()) for v in s_a.values())
    assert all(overlap_count(s_a[k], s_b[k]) == 0 for k in bb.wrappers)
    assert rec_b["max_row_len_merged"]["q_proj"] >= rec_b["max_row_len"]["q_proj"]


def _ref_eps(v: torch.Tensor, rel: float) -> torch.Tensor:
    """Design 3.1's eps floor, re-derived: rel * median, else rel * mean,
    else rel (a unit floor)."""
    m = v.median()
    if float(m) > 0:
        return m * rel
    if float(v.mean()) > 0:
        return v.mean() * rel
    return torch.ones((), dtype=v.dtype) * rel


def _reference_supports(select: str, *, owned: dict[str, torch.Tensor] | None = None) -> dict[str, list[int]]:
    """An independent reference for grad / contrast / fisher (port of the
    review's ta_probe_selector_reference.py): fp64 tiny Qwen2 *without*
    checkpointing or the capture machinery; per-pair G_p from dense-delta
    autograd hooks on the OWN pairs; MSg / MSx of the OTHER pairs from
    per-token wrapper inputs and output gradients; scores |G| (grad),
    |G| / sqrt((MSg_r + eps_r)(MSx_c + eps_c)) (contrast), sum_p G_p^2
    (fisher); owned entries excluded; then a sequential greedy column-capped
    top-k with the owned-aware budget."""
    ref_bb = _tiny(torch.float64, layers=2, select=select, checkpointing=False)
    cfg = ref_bb.sparse_config
    keys = list(ref_bb.wrappers)
    deltas = {k: torch.zeros(w.out_features, w.in_features, dtype=torch.float64, requires_grad=True)
              for k, w in ref_bb.wrappers.items()}
    hooks = [w.register_forward_hook(lambda _m, inp, out, d=deltas[k]: out + F.linear(inp[0], d))
             for k, w in ref_bb.wrappers.items()]
    ref_bb.model.train()
    per_pair: list[dict[str, torch.Tensor]] = []
    try:
        for pair in OWN:
            for d in deltas.values():
                d.grad = None
            ref_bb.model(**ref_bb.collate_pairs([pair], max_length=256)).loss.backward()
            per_pair.append({k: deltas[k].grad.detach().clone() for k in keys})
    finally:
        for h in hooks:
            h.remove()
    sx = {k: 0.0 for k in keys}
    sg = {k: 0.0 for k in keys}
    n_tok = 0
    for pair in OTHER:
        outs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        def keep(_m, inp, out, k):
            out.retain_grad()
            outs[k] = (inp[0].detach(), out)
            return out

        hs = [w.register_forward_hook(lambda m, i, o, k=k: keep(m, i, o, k)) for k, w in ref_bb.wrappers.items()]
        try:
            batch = ref_bb.collate_pairs([pair], max_length=256)
            n_tok += int(batch["input_ids"].numel())
            ref_bb.model(**batch).loss.backward()
        finally:
            for h in hs:
                h.remove()
        for k, (x, out) in outs.items():
            sx[k] = sx[k] + x.reshape(-1, x.shape[-1]).pow(2).sum(0)
            sg[k] = sg[k] + out.grad.reshape(-1, out.shape[-1]).pow(2).sum(0)
    ref_bb.model.eval()
    out: dict[str, list[int]] = {}
    for k, w in ref_bb.wrappers.items():
        G = sum(p[k] for p in per_pair)
        if select == "fisher":
            score = sum(p[k] * p[k] for p in per_pair)
        else:
            score = G.abs()
        if select == "contrast":
            msx, msg = sx[k] / n_tok, sg[k] / n_tok
            den_r = torch.sqrt(msg + _ref_eps(msg, cfg.contrast_eps))
            den_c = torch.sqrt(msx + _ref_eps(msx, cfg.contrast_eps))
            score = score / den_r[:, None] / den_c[None, :]
        flat = score.reshape(-1).clone()
        n_owned = 0
        if owned is not None:
            flat[owned[k].long()] = float("-inf")
            n_owned = int(owned[k].numel())
        kk = cfg.budget(w.in_features, w.out_features, n_owned)
        out[k] = _greedy(flat, w.in_features, cfg.column_cap(kk, w.in_features), kk)
    return out


@pytest.mark.parametrize("layout", ["stage_a", "stage_b"])
@pytest.mark.parametrize("select", ["grad", "contrast", "fisher"])
def test_22_supports_equal_an_independent_reference_at_every_row_chunk(select, layout) -> None:
    """Review findings (nothing pinned *which* entries a score selects, and
    every test matrix fit one row chunk while the 7B's q/o/down and gate/up
    have 3,584 and 18,944 > 2,048 rows).  Mutations caught: |.| dropped from
    the score; the contrast scaling multiplied instead of divided; contrast
    statistics taken from the own pairs; a row chunk scoring the first
    chunk's gradient rows or row scale (row_chunk 5: many chunks)."""
    owned = None
    if layout == "stage_b":
        probe = _tiny(torch.float64, layers=2, select=select)
        owned = _random_supports(probe, 60, seed=21)
    ref = _reference_supports(select, owned=owned)
    results = {}
    for row_chunk in (2048, 5):
        bb = _tiny(torch.float64, layers=2, select=select, row_chunk=row_chunk)
        assert max(w.out_features for w in bb.wrappers.values()) > 5 * 9  # >= 10 chunks per matrix at 5
        target = 0
        if owned is not None:
            bb.load_adapter_state(_slot_state(bb, [owned], scale=0.5))
            bb.grow_rank(1)
            target = 1
        mask = [0.0, 1.0] if owned is not None else None
        with bb.fixed_rank_mask(mask):
            got, rec = SparseMaskSelector(bb, max_length=256).select(OWN, other_pairs=OTHER, target=target)
        bad = [k for k in ref if got[k].tolist() != ref[k]]
        assert not bad, (select, layout, row_chunk, bad[:3])
        results[row_chunk] = rec
    for t, thr in results[2048]["score_threshold"].items():
        assert results[5]["score_threshold"][t] == pytest.approx(thr, rel=1e-12, abs=0.0), t
    assert results[5]["mask_digest"] == results[2048]["mask_digest"]


def test_22_random_supports_do_not_depend_on_the_row_chunk() -> None:
    """The control for the row-chunk test (random draws no scores)."""
    digests = []
    for row_chunk in (2048, 5):
        bb = _tiny(select="random", row_chunk=row_chunk)
        digests.append(SparseMaskSelector(bb, max_length=256).select(OWN, target=0, seed=4)[1]["mask_digest"])
    assert digests[0] == digests[1]


class _Shape:
    def __init__(self, out_f: int, in_f: int):
        self.out_features, self.in_features = int(out_f), int(in_f)


def _bare_selector(**cfg) -> SparseMaskSelector:
    """A selector without a backbone, for ``_capped_one`` on a synthetic
    score matrix."""
    sel = SparseMaskSelector.__new__(SparseMaskSelector)
    sel.cfg = SparseConfig(delta_dtype="float32", store_dtype="float32", **cfg)
    return sel


def test_22_counterfactual_track_is_exact_when_its_pool_falls_short() -> None:
    """Review finding (port of probe p5): the counterfactual track stopped
    after 2 pool doublings and recorded the overlap over the entries it had
    found (here 9 of 20, overlap 1.0 against the exact 0.45), unflagged; the
    frozen e0_tax_report reads that overlap for its wording rule.  Mutation
    caught: a bounded, silent counterfactual track."""
    g = torch.Generator().manual_seed(0)
    out_f, in_f = 200, 10
    S = torch.rand(out_f, in_f, generator=g)
    S[:, :3] += 10.0 + torch.rand(out_f, 3, generator=g)   # the top scores sit in columns 0-2 ...
    owned = torch.arange(out_f * in_f).view(out_f, in_f)[:, :3].reshape(-1).sort().values  # ... which A owns
    sel = _bare_selector(select="grad", budget_rank=1, budget_scale=20 / 210, col_cap=1.5, pool_factor=4,
                         row_chunk=7)
    w = _Shape(out_f, in_f)
    k, cap, k0, cap0 = sel._budgets(w, int(owned.numel()))
    assert (k, cap, k0, cap0) == (20, 3, 20, 3)
    idx, info = sel._capped_one("model.layers.0.mlp.down_proj", w, lambda a, b: S[a:b].clone(), owned)
    flat = S.reshape(-1)
    main_ref = flat.clone()
    main_ref[owned] = float("-inf")
    assert idx.tolist() == _greedy(main_ref, in_f, cap, k)
    cf_ref = _greedy(flat, in_f, cap0, k0)
    exact = len(set(cf_ref) & set(owned.tolist())) / len(cf_ref)
    assert exact == pytest.approx(0.45)
    assert info["cf_n"] == k0 == info["cf_k0"] and info["cf_shortfall"] is False
    assert info["cf_overlap"] / info["cf_n"] == pytest.approx(exact)
    assert info["cf_retries"] > 2 and info["retries"] == 0


def test_22_pool_doublings_is_a_setting_with_a_margin_over_two() -> None:
    """Review finding: the pool doubled at most twice (hard-coded), so a grad
    selection needing a third doubling raised inside ``_tune`` and aborted
    the run.  Mutations caught: the limit not read from the config; a default
    below 3; the setting missing from the mask-cache key."""
    out_f, in_f = 30, 10
    # Column 0 holds the top 30 scores, column 1 the next 30, ...: with a cap
    # of 1 per column the greedy top-10 reaches position 9 * 30 + 1 = 271,
    # beyond a pool of 4 * 10 * 2**2 = 160 and within 4 * 10 * 2**3 = 320.
    S = torch.tensor([[(in_f - c) * 1000.0 + (out_f - r) for c in range(in_f)] for r in range(out_f)])
    w = _Shape(out_f, in_f)
    rows = lambda a, b: S[a:b].clone()  # noqa: E731
    none = torch.empty(0, dtype=torch.int64)
    cfg = dict(select="grad", budget_rank=1, budget_scale=0.25, col_cap=1.0, pool_factor=4, row_chunk=4)
    sel = _bare_selector(**cfg)
    assert sel._budgets(w, 0)[:2] == (10, 1) and sel.cfg.pool_doublings >= 3
    idx, info = sel._capped_one("model.layers.0.self_attn.o_proj", w, rows, none)
    assert idx.tolist() == _greedy(S.reshape(-1), in_f, 1, 10) and info["retries"] == 3
    with pytest.raises(RuntimeError, match="2 pool doublings"):
        _bare_selector(pool_doublings=2, **cfg)._capped_one("model.layers.0.self_attn.o_proj", w, rows, none)
    # Part of the mask-cache key (through the config).
    bb = _tiny(select="grad")
    keys = []
    for doublings in (4, 3):
        rec = SparseMaskSelector(bb, dataclasses.replace(bb.sparse_config, pool_doublings=doublings),
                                 max_length=256).select(OWN, target=0)[1]
        keys.append(rec["cache_key"])
        assert rec["config"]["pool_doublings"] == doublings
    assert keys[0] != keys[1]


def test_22_counterfactual_record_carries_n_k0_and_shortfall(monkeypatch) -> None:
    """Review finding: ``cf_shortfall`` never reached the record.  Mutation
    caught: the per-type shortfall count, Σ cf_n or Σ k0 dropped."""
    bb = _tiny(select="contrast")
    sel = SparseMaskSelector(bb, max_length=256)
    s_a, rec_a = sel.select(OWN, other_pairs=OTHER, target=0)
    assert rec_a["counterfactual_shortfall"] == {t: 0 for t in TYPES}
    assert rec_a["counterfactual_n"] == rec_a["counterfactual_k0"]
    bb.load_adapter_state(_slot_state(bb, [s_a]))
    bb.grow_rank(1)
    real = SparseMaskSelector._capped_one
    first = next(iter(bb.wrappers))

    def short_on_first(self, key, w, rows, owned):
        idx, info = real(self, key, w, rows, owned)
        if key == first:
            info = dict(info, cf_shortfall=True, cf_n=info["cf_n"] - 3, cf_overlap=info["cf_overlap"] - 3)
        return idx, info

    monkeypatch.setattr(SparseMaskSelector, "_capped_one", short_on_first)
    with bb.fixed_rank_mask([0.0, 1.0]):
        _s_b, rec_b = sel.select(OWN, other_pairs=OTHER, target=1)
    t0 = sd.module_type(first)
    assert rec_b["counterfactual_shortfall"] == {t: int(t == t0) for t in TYPES}
    assert rec_b["counterfactual_n"][t0] == rec_b["counterfactual_k0"][t0] - 3
    assert all(rec_b["counterfactual_n"][t] == rec_b["counterfactual_k0"][t] for t in TYPES if t != t0)
    assert set(rec_b["counterfactual_pool_retries"]) == set(TYPES)
    json.dumps(rec_b)


# ---------------------------------------------------------------------------
# 23. The B mask depends on A's support only
# ---------------------------------------------------------------------------
def test_23_b_mask_depends_on_the_a_support_not_its_values() -> None:
    """Mutation caught: capturing with the masked-off A slot switched on (the
    gradient then depends on A's values)."""
    bb = _tiny(select="contrast")
    sel = SparseMaskSelector(bb, max_length=256)
    s_a, _ = sel.select(OWN, other_pairs=OTHER, target=0)
    masks, keys = [], []
    for sup, seed in ((s_a, 1), (s_a, 2), (_random_supports(bb, 30, seed=4), 1)):
        bb.load_adapter_state(_slot_state(bb, [sup], seed=seed, scale=0.5))
        bb.grow_rank(1)
        with bb.fixed_rank_mask([0.0, 1.0]):
            idx, rec = sel.select(OWN, other_pairs=OTHER, target=1)
        masks.append(idx)
        keys.append(rec["cache_key"])
    v1 = bb.wrappers[next(iter(bb.wrappers))]
    assert v1.rank == 2
    assert all(torch.equal(masks[0][k], masks[1][k]) for k in bb.wrappers)
    assert keys[0] == keys[1] and keys[0] != keys[2]
    assert any(not torch.equal(masks[0][k], masks[2][k]) for k in bb.wrappers)


# ---------------------------------------------------------------------------
# 24. Target rule and argument checks
# ---------------------------------------------------------------------------
def test_24_target_rule_and_argument_checks() -> None:
    """Mutations caught: a target that is not empty, or below
    ``frozen_rank``; any of the argument checks dropped."""
    bb = _tiny(select="contrast")
    kw = dict(steps=1, lr=1e-3, max_length=256, other_pairs=OTHER)

    def unchanged(rank: int) -> None:
        assert bb.rank == rank and bb.adapter_parameters() == [] and len(bb.slot_meta) == rank

    for bad, exc, match in (
        (dict(lora_b_lr_scale=2.0, stage=0), ValueError, "lora_b_lr_scale"),
        (dict(stage=None), ValueError, "stage="),
        (dict(stage=0, other_pairs=None), ValueError, "other_pairs"),
        (dict(stage=0, other_pairs=[]), ValueError, "other_pairs"),
    ):
        with pytest.raises(exc, match=match):
            bb.tune(OWN, **{**kw, **bad})
        unchanged(1)
    with pytest.raises(ValueError, match="non-empty"):
        bb.tune([], stage=0, **kw)
    # A trained slot 0 with nothing promoted: no empty slot to train.
    sup = _random_supports(bb, 8, seed=3)
    bb.load_adapter_state(_slot_state(bb, [sup]))
    with pytest.raises(RuntimeError, match="exactly one empty slot"):
        bb.tune(OWN, stage=0, **kw)
    unchanged(1)
    bb.grow_rank(1)
    # Slot 1 empty but below frozen_rank.
    with pytest.raises(RuntimeError, match="exactly one empty slot"):
        bb.tune(OWN, stage=1, frozen_rank=2, train_rank_mask=[0.0, 1.0], **kw)
    # Mask switches only the trained slot on.
    with pytest.raises(RuntimeError, match="exactly one empty slot"):
        bb.tune(OWN, stage=1, frozen_rank=1, train_rank_mask=[1.0, 0.0], **kw)
    unchanged(2)
    bb.grow_rank(1)
    # Two empty on-slots: ambiguous.
    with pytest.raises(RuntimeError, match="exactly one empty slot"):
        bb.tune(OWN, stage=1, frozen_rank=1, train_rank_mask=[0.0, 1.0, 1.0], **kw)
    unchanged(3)
    # The unique empty on-slot >= frozen_rank is trained; a non-empty on-slot
    # (a revisited route stage) stays on and frozen.
    res = bb.tune(OWN, stage=1, frozen_rank=2, train_rank_mask=[1.0, 0.0, 1.0], **kw)
    assert res["target_slot"] == 2 and bb.slot_meta[2]["stage"] == 1 and bb.slot_meta[1] is None
    assert res["sparse"]["frozen_slots"] == [0] and bb.adapter_parameters() == []


# ---------------------------------------------------------------------------
# 26. Tune invariants
# ---------------------------------------------------------------------------
def test_26_tune_invariants(monkeypatch) -> None:
    """Mutations caught: an anchor that is not 0 at step 0; a tensor in the
    result (json.dumps fails); an exception after install leaving the slot
    installed; a diverged tune leaving a trainable slot."""
    bb = _tiny(select="contrast")
    common = dict(other_pairs=OTHER, max_length=256, retention_examples=OTHER[:1], retention_weight=0.2,
                  distill_examples=OTHER[1:], distill_weight=1.0, anchor_weight=0.5, lr=1e-2)
    r0 = bb.tune(OWN, stage=0, steps=3, seed=3, anchor_state=bb.snapshot_adapter(), **common)
    assert r0["target_slot"] == 0 and r0["sparse"]["counterfactual_overlap"] == {t: 0.0 for t in TYPES}
    bb.register_adapter("v1")
    bb.grow_rank(1)
    grown = bb.snapshot_adapter(name="grown")
    d0 = grown.slots[0].digest()
    res = bb.tune(OWN[1:], stage=1, steps=3, seed=4, frozen_rank=1, train_rank_mask=[0.0, 1.0],
                  anchor_state=grown, **common)
    after = bb.snapshot_adapter(name="after")
    assert after.slots[0].digest() == d0 and after.slots[0].meta == grown.slots[0].meta
    sp = res["sparse"]
    assert sp["frozen_slot_digests_unchanged"] is True and sp["frozen_slots"] == [0]
    assert sp["anchor_applied"] is True and len(sp["anchor_penalty_history"]) == 3
    assert sp["anchor_penalty_history"][0] == 0.0 < sp["anchor_penalty_history"][-1]
    text = json.dumps(res)  # no custom encoder
    assert json.loads(text)["sparse"]["mask_digest"] == sp["mask_digest"]
    assert sp["overlap_with_owned"] == 0 and sp["owned_values"] == grown.slots[0].n_values()
    assert set(sp["counterfactual_overlap"]) == set(TYPES)
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in sp["counterfactual_overlap"].values())
    assert set(sp["max_row_len"]) == set(TYPES) and sp["capture_mode"] == "train_checkpointed"
    assert "peak_vram_gb" in res and res["peak_vram_gb"] == 0.0 and sp["selection_peak_vram_gb"] == 0.0
    for key in ("steps", "diverged", "n_params", "task_loss_before", "task_loss_after", "retention_loss_before",
                "retention_loss_after", "loss_history", "seconds", "frozen_rank", "distill_loss_before",
                "distill_loss_after", "distill_loss_history", "target_slot"):
        assert key in res, key
    assert res["target_slot"] == 1 and res["frozen_rank"] == 1 and res["steps"] == 3
    assert res["n_params"] == bb.n_adapter_params() == after.n_params()
    assert bb.slot_meta[1] == {
        "stage": 1, "select": "contrast", "seed": 4, "lr": 1e-2, "steps": 3,
        "mask_digest": after.slots[1].mask_digest(), "budget": after.slots[1].n_values(),
    }
    assert sp["mask_digest"] == after.slots[1].mask_digest() and sp["slot_digest"] == after.slots[1].digest()
    assert sp["values_abs_max"] > 0.0 and bb.adapter_parameters() == []
    # An anchor state of another rank disables the anchor (as LoRA's shape check).
    bb.grow_rank(1)
    r2 = bb.tune(OWN[:1], stage=2, steps=1, seed=5, frozen_rank=2, train_rank_mask=[0.0, 0.0, 1.0],
                 anchor_state=grown, **common)
    assert r2["sparse"]["anchor_applied"] is False and r2["sparse"]["frozen_slots"] == [0, 1]
    # A diverged tune returns normally with the slot frozen (the runner rolls back).
    bb.load_adapter_state(after, activate_name="v1")
    bb.grow_rank(1)
    real_step = torch.optim.AdamW.step

    def nan_step(self, *a, **k):
        out = real_step(self, *a, **k)
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.fill_(float("nan"))
        return out

    monkeypatch.setattr(torch.optim.AdamW, "step", nan_step)
    rd = bb.tune(OWN, stage=2, steps=3, seed=6, frozen_rank=2, train_rank_mask=[0.0, 0.0, 1.0], **common)
    monkeypatch.setattr(torch.optim.AdamW, "step", real_step)
    assert rd["diverged"] is True and rd["steps"] == 1 and bb.adapter_parameters() == []
    assert set(rd["sparse"]["counterfactual_overlap"]) == set(TYPES)
    json.dumps(rd)
    # An exception after install discards the slot (never left trainable).
    bb.load_adapter_state(after, activate_name="v1")
    bb.grow_rank(1)
    calls = {"n": 0}
    real_score = SparseDeltaBackbone.score_examples

    def failing_score(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 3:  # the first after-score (task, retention before)
            raise RuntimeError("scoring failed")
        return real_score(self, *a, **k)

    monkeypatch.setattr(SparseDeltaBackbone, "score_examples", failing_score)
    with pytest.raises(RuntimeError, match="scoring failed"):
        bb.tune(OWN, stage=2, steps=1, seed=6, frozen_rank=2, train_rank_mask=[0.0, 0.0, 1.0], **common)
    assert bb.rank == 3 and all(w.slots[2] is None for w in bb.wrappers.values())
    assert bb.adapter_parameters() == [] and bb.slot_meta[2] is None and not bb.model.training


def test_26_selection_scores_the_task_pairs_against_the_other_pairs(monkeypatch) -> None:
    """Review finding (design 3.1: L_own is the task step's loss, over the
    task pairs only).  Mutation caught: the own pairs widened with the
    retention / replay pairs (which are also in the contrast "other" set),
    so own and other overlap and grad leans towards replay data."""
    bb = _tiny(select="contrast")
    seen: list[dict] = []
    real = SparseMaskSelector.select

    def spy(self, own_pairs, *, other_pairs=None, target, seed=0, cache=None):
        seen.append({"own": list(own_pairs), "other": list(other_pairs or []), "target": target, "seed": seed})
        return real(self, own_pairs, other_pairs=other_pairs, target=target, seed=seed, cache=cache)

    monkeypatch.setattr(SparseMaskSelector, "select", spy)
    task = OWN[:2]
    retention = [OTHER[0], OWN[2]]  # distinct from the task pairs
    distill = OTHER[1:]
    res = bb.tune(task, stage=0, steps=1, seed=7, other_pairs=OTHER, max_length=256,
                  retention_examples=retention, retention_weight=0.2, distill_examples=distill, distill_weight=1.0)
    (call,) = seen
    assert call["own"] == bb._resolve_example_pairs(task) == [tuple(p) for p in task]
    assert call["other"] == bb._resolve_example_pairs(OTHER)
    assert call["target"] == 0 and call["seed"] == 7
    assert res["sparse"]["own_pairs"] == len(task) and res["sparse"]["other_pairs"] == len(OTHER)
    # Stage B: the stage-B task pairs only, never stage A's or the replay.
    bb.grow_rank(1)
    res_b = bb.tune(OWN[2:], stage=1, steps=1, seed=8, frozen_rank=1, train_rank_mask=[0.0, 1.0],
                    other_pairs=task + OTHER, max_length=256, retention_examples=retention, retention_weight=0.2)
    assert seen[-1]["own"] == [tuple(p) for p in OWN[2:]] and seen[-1]["target"] == 1
    assert seen[-1]["other"] == [tuple(p) for p in task + OTHER]
    assert res_b["sparse"]["own_pairs"] == 1


# ---------------------------------------------------------------------------
# 27. Runner opt-in
# ---------------------------------------------------------------------------
class OtherPairsFake(FakeBackbone):
    """A non-LoRA mechanism that wants ``stage`` and ``other_pairs``; ``tune``
    accepts only the keywords the runner may pass."""

    mechanism = "sparse_delta"
    tune_wants_stage = True
    tune_wants_other_pairs = True
    _OPTIONAL = {"frozen_rank", "train_rank_mask", "distill_examples", "distill_weight", "distill_topk",
                 "distill_positions"}

    def __init__(self, **kw):
        super().__init__(**kw)
        self.other_calls: list[dict] = []

    def tune(self, task_examples, *, steps, lr, batch_size, retention_examples, retention_weight,
             anchor_state, anchor_weight, weight_decay, max_length, score_batch_size, seed, stage,
             other_pairs, **opt):
        assert set(opt) <= self._OPTIONAL, sorted(opt)
        self.other_calls.append({"stage": int(stage), "other_pairs": list(other_pairs),
                                 "task": list(task_examples)})
        return super().tune(task_examples, steps=steps, lr=lr, batch_size=batch_size,
                            retention_examples=retention_examples, retention_weight=retention_weight,
                            anchor_state=anchor_state, anchor_weight=anchor_weight,
                            weight_decay=weight_decay, max_length=max_length, seed=seed)

    def grow_rank(self, k: int = 1, *, seed=None) -> int:
        self._rank += int(k)
        return int(k)


def _ep(task_id: str, stage: int, *, verified: bool = True, source: str = "repo_api_stream") -> SleepEpisode:
    return SleepEpisode(
        episode_id=new_episode_id(task_id), task_id=task_id, stage=int(stage), prompt=f"P::{task_id}",
        completion=f"C::{task_id}", diff=make_patch_diff("a", "b"), verifier_pass=bool(verified),
        verifier_score=1.0 if verified else 0.0, verifier_tests_passed=1, verifier_tests_total=1,
        source=source,
    )


def test_27_runner_passes_other_stage_pairs_only_to_a_backbone_that_wants_them(tmp_path) -> None:
    """Mutations caught: the opt-in block removed (TypeError: missing
    ``other_pairs``); no deduplication; this stage's own promoted pairs not
    excluded; the opt-in applied to every backbone (the LoRA-style strict
    fake rejects the keyword; tests/test_idle_sleep.py:997 too)."""
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))
    prob1 = make_task("prob1", ("test_p1",))
    held_out = set()
    for t in (dev0, dev1, prob1):
        t.prompt = f"HELDOUT::{t.task_id}"
        held_out.add(t.prompt)

    def outcome(bb, task, name):
        if name == "test_new0":
            return bb.weight >= 1.0
        if name == "test_new1":
            return bb.weight >= 2.0
        return True

    eps = tmp_path / "episodes.jsonl"
    general = [("gen-p", "gen-c"), ("qa-p", "qa-c")]  # the second is also a replay pair
    replay = [("qa-p", "qa-c"), ("qa2-p", "qa2-c")]
    for ep in (_ep("s0a", 0), _ep("s0b", 0, verified=False), _ep("s0pr", 0, source="practice"),
               _ep("s1a", 1), _ep("s1b", 1, verified=False)):
        append_episode(eps, ep)
    bb = OtherPairsFake(rank=2)
    runner = make_runner(
        tmp_path, bb, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, probation_tasks_by_stage={1: [prob1]},
        outcome_fn=outcome, replay_pairs=replay, stage_isolation="grow_mask", old_stage_pairs="drop",
        isolation_rank=1, isolation_lr_compensation=False, distill_weight=1.0, tune_attempts=1, seed=3,
    )
    runner.general_distill_pairs = list(general)
    # Unattributed promoted pairs (as --init-promoted-pairs); one duplicates a general pair.
    runner.store.append_promoted_pairs([("init-p", "init-c<eos>"), ("gen-p", "gen-c")])
    eos = "<eos>"

    # Stage 0: other = stage-1 verified episodes, unattributed promoted
    # pairs, general, replay; deduplicated in that order.
    r0 = runner.run_once(check_resources=False)
    (a0,) = r0["tune_attempts"]
    assert a0["status"] == "promoted"
    assert bb.other_calls[0]["stage"] == 0
    assert bb.other_calls[0]["other_pairs"] == [
        ("P::s1a", "C::s1a" + eos), ("init-p", "init-c<eos>"), ("gen-p", "gen-c"), ("qa-p", "qa-c"),
        ("qa2-p", "qa2-c"),
    ]
    assert a0["other_pairs"] == {
        "n_pairs": 5, "by_source": {"episodes": 1, "promoted": 2, "general": 1, "replay": 1},
        "n_duplicates": 2, "n_own_promoted_excluded": 0,
    }
    # Stage 1 (grown, slot-masked): stage-0 verified episodes (stream and
    # practice), the promoted pairs (stage 0's duplicate those episodes),
    # general, replay.
    r1 = runner.run_once(check_resources=False)
    (a1,) = r1["tune_attempts"]
    assert a1["status"] == "promoted"
    expect1 = [("P::s0a", "C::s0a" + eos), ("P::s0pr", "C::s0pr" + eos), ("init-p", "init-c<eos>"),
               ("gen-p", "gen-c"), ("qa-p", "qa-c"), ("qa2-p", "qa2-c")]
    assert bb.other_calls[1]["stage"] == 1 and bb.other_calls[1]["other_pairs"] == expect1
    assert a1["other_pairs"] == {
        "n_pairs": 6, "by_source": {"episodes": 2, "promoted": 2, "general": 1, "replay": 1},
        "n_duplicates": 4, "n_own_promoted_excluded": 0,
    }
    # The mechanism's isolation record: the lr only (no LoRA scale keys).
    assert a1["isolation"]["applied"] is True and a1["isolation"]["lr"] == pytest.approx(1e-3)
    assert not any(k.startswith("lora") or k == "effective_step_ratio" for k in a1["isolation"])
    # Revisit stage 1: the pair stage 1 promoted (its span) is excluded.
    assert runner.store.load_promoted_pairs()[-1] == ("P::s1a", "C::s1a" + eos)
    append_episode(eps, _ep("s1c", 1))
    r2 = runner.run_once(check_resources=False)
    assert bb.other_calls[2]["stage"] == 1 and bb.other_calls[2]["other_pairs"] == expect1
    assert r2["tune_attempts"][0]["other_pairs"]["n_own_promoted_excluded"] == 1
    # Never a held-out prompt, an unverified episode or this tune's own pairs.
    for call in bb.other_calls:
        prompts = {p for p, _c in call["other_pairs"]}
        assert not prompts & (held_out | {"P::s0b", "P::s1b"})
        assert not set(call["other_pairs"]) & set(call["task"])

    # A LoRA-style backbone (no opt-in) gets no new keyword in the same setup.
    strict = StrictFakeBackbone(rank=2)
    lora_runner = make_runner(
        tmp_path / "lora", strict, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, outcome_fn=outcome,
        replay_pairs=replay,
    )
    lora_runner.general_distill_pairs = list(general)
    for ep in (_ep("s0a", 0), _ep("s1a", 1)):
        append_episode(tmp_path / "lora" / "episodes.jsonl", ep)
    for _ in range(2):
        rec = lora_runner.run_once(check_resources=False)
        assert rec["tune_attempts"][0]["status"] == "promoted"
        assert "other_pairs" not in rec["tune_attempts"][0]
    assert len(strict.tune_calls) == 2


# ---------------------------------------------------------------------------
# Real 0.5B: RNG parity (25) and grow_mask end to end (28)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real05():
    if not _cached(MODEL_ID):
        pytest.skip(f"{MODEL_ID} is not in the local HF cache")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    bb = SparseDeltaBackbone.load(_cfg(), SparseConfig(delta_dtype="float32"))
    users = [
        ("Write `add(a, b)` returning the sum of a and b.", "```python\ndef add(a, b):\n    return a + b\n```"),
        ("Write `neg(x)` returning minus x.", "```python\ndef neg(x):\n    return -x\n```"),
        ("Write `sq(x)` returning x squared.", "```python\ndef sq(x):\n    return x * x\n```"),
        ("What is the capital of France?", "Paris."),
        ("Write `ident(x)` returning x.", "```python\ndef ident(x):\n    return x\n```"),
    ]
    pairs = [(bb.format_prompt(u), c + bb.tokenizer.eos_token) for u, c in users]
    return SimpleNamespace(bb=bb, pairs=pairs, users=users)


def _reset(bb: SparseDeltaBackbone, **cfg) -> None:
    empty = SparseAdapterState(slots=[None], shapes=bb.shapes, name="v0")
    bb.load_adapter_state(empty, activate_name="v0")
    bb.adapter_bank = {"v0": empty.clone(name="v0")}
    bb._step_counter = 0
    bb.rank_mask_fn = None
    bb._mask_cache.clear()
    bb._runtime.trace = None
    bb.sparse_config = SparseConfig(delta_dtype="float32", **cfg)


@pytest.mark.skipif(not _cached(MODEL_ID), reason=f"{MODEL_ID} is not in the local HF cache")
def test_25_rng_parity_lora_and_sparse_tune(real05, monkeypatch) -> None:
    """A recorder wraps ``torch.randint``: LoRA ``_tune`` and sparse ``_tune``
    (contrast and random) with the same pairs, seed, replay and distill draw
    the same (high, size, generator seed, values) sequence from ``rng`` and
    ``distill_rng`` (seed + 7907), and nothing from the global RNG.
    Mutation caught: any selector or install draw from ``rng``."""
    bb = real05.bb
    task, ret, dist = real05.pairs[:2], real05.pairs[3:4], real05.pairs[2:4]
    seed = 17
    kw = dict(steps=3, lr=1e-3, retention_examples=ret, retention_weight=0.2, distill_examples=dist,
              distill_weight=1.0, seed=seed, max_length=256, score_batch_size=1)
    calls: list[tuple] = []
    real_randint = torch.randint

    def recorder(*args, **kwargs):
        out = real_randint(*args, **kwargs)
        gen = kwargs.get("generator")
        shape = tuple(tuple(a) if isinstance(a, (tuple, list, torch.Size)) else a for a in args)
        calls.append((shape, None, None, None if gen is None else gen.initial_seed(), out.tolist()))
        return out

    lora = HybridLlmBackbone.load(_cfg())
    monkeypatch.setattr(torch, "randint", recorder)
    lora.tune(task, **kw)
    lora_calls = list(calls)
    del lora
    assert {c[3] for c in lora_calls} == {seed, seed + 7907}
    assert len([c for c in lora_calls if c[3] == seed]) == 6  # 3 task + 3 replay draws
    for select in ("contrast", "random"):
        _reset(bb, select=select)
        calls.clear()
        res = bb.tune(task, stage=0, other_pairs=real05.pairs[2:], **kw)
        assert res["steps"] == 3 and res["target_slot"] == 0
        assert all(c[3] is not None for c in calls), select  # no global-RNG draws
        assert [c for c in calls if c[3] in (seed, seed + 7907)] == lora_calls, select
        if select == "random":
            assert any(c[3] == seed + 7919 for c in calls)  # its own generators
    _reset(bb)


@pytest.mark.skipif(not _cached(MODEL_ID), reason=f"{MODEL_ID} is not in the local HF cache")
def test_28_grow_mask_end_to_end_two_stages(real05, tmp_path) -> None:
    """Stage 0 trains slot 0; stage 1 grows slot 1 and trains it with slot 0
    masked (KL teacher = the base); inference sums both slots; a rejected
    attempt rolls back to rank 1; evaluate-only leaves rank and store
    unchanged; the grow_mask slot layout holds throughout.  Mutation caught:
    the tune selecting under the stage mask but training the wrong slot /
    leaving it trainable (snapshot raises at promotion)."""
    bb = real05.bb
    _reset(bb, select="contrast")
    bb._runtime.trace = None
    users = real05.users
    stage_pairs = {0: users[:2], 1: users[2:3] + users[4:5]}
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))
    state = {"rejected": 0}

    def outcome(b, task, name):
        if name == "test_new0":
            return _slot_nonempty(b, 0)
        if name == "test_new1":
            ok = _slot_nonempty(b, 1)
            if ok and state["rejected"] == 0:
                state["rejected"] = 1  # the first stage-1 candidate fails its new check
                return False
            return ok
        return True

    common = dict(
        stage_isolation="grow_mask", old_stage_pairs="drop", isolation_rank=1, isolation_lr_compensation=False,
        tune_steps=2, distill_weight=1.0, max_seq_len=256, score_batch_size=1, seed=7,
        replay_pairs=[real05.pairs[3]],
    )
    runner = make_runner(tmp_path, bb, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, outcome_fn=outcome,
                         tune_attempts=2, **common)
    runner.general_distill_pairs = [real05.pairs[3]]
    eps = tmp_path / "episodes.jsonl"
    for stage in (0, 1):
        for i, (u, c) in enumerate(stage_pairs[stage]):
            append_episode(eps, SleepEpisode(
                episode_id=new_episode_id(f"s{stage}_{i}"), task_id=f"s{stage}_{i}", stage=stage,
                prompt=bb.format_prompt(u), completion=c, diff=make_patch_diff("a", "b"), verifier_pass=True,
                verifier_score=1.0, verifier_tests_passed=1, verifier_tests_total=1, source="repo_api_stream",
            ))

    # Stage 0: a plain tune of slot 0 (nothing promoted, no mask).
    r0 = runner.run_once(check_resources=False)
    a0 = r0["tune_attempts"][0]
    assert a0["status"] == "promoted" and r0["active_after"] == "v1" and len(r0["tune_attempts"]) == 1
    assert a0["isolation"]["applied"] is False and a0["isolation"]["reason"] == "no_promoted_weights"
    assert a0["train"]["target_slot"] == 0 and a0["train"]["sparse"]["owned_values"] == 0
    assert a0["train"]["sparse"]["counterfactual_overlap"] == {t: 0.0 for t in TYPES}
    assert a0["other_pairs"]["n_pairs"] >= 1 and a0["train"]["sparse"]["other_pairs"] == a0["other_pairs"]["n_pairs"]
    assert bb.rank == 1 and bb.slot_meta[0]["stage"] == 0
    _grow_mask_layout_ok(bb, runner)
    v1 = SparseDeltaBackbone.load_adapter_file(runner.store.adapter_path("v1"))
    slot0 = v1.slots[0].digest()

    # Stage 1: attempt 0 grows slot 1, trains it with slot 0 masked, and is
    # rejected (rolled back to rank 1); attempt 1 grows again and promotes.
    r1 = runner.run_once(check_resources=False)
    t0, t1 = r1["tune_attempts"]
    assert t0["status"] != "promoted" and t1["status"] == "promoted" and r1["active_after"] == "v2"
    assert t0["rank_before"] == 1 and t1["rank_before"] == 1  # the rejection rolled the grow back
    for t in (t0, t1):
        assert t["isolation"]["applied"] is True and t["isolation"]["rank_tuned"] == 2
        assert t["isolation"]["train_rank_mask"]["masked"] == [0, 1]
        assert t["isolation"]["train_rank_mask"]["trained"] == [1, 2]
        assert t["isolation"]["lr"] == pytest.approx(runner.config.lr)
        assert t["distill"]["teacher"] == "base (masked v1)"
        sp = t["train"]["sparse"]
        assert t["train"]["target_slot"] == 1 and t["train"]["frozen_rank"] == 1
        assert sp["overlap_with_owned"] == 0 and sp["owned_values"] == v1.n_params()
        assert sp["frozen_slots"] == [0] and sp["frozen_slot_digests_unchanged"] is True
        assert set(sp["counterfactual_overlap"]) == set(TYPES)
    # The second attempt's mask comes from the cache, with the same record.
    assert t0["train"]["sparse"]["mask_cache_hit"] is False and t1["train"]["sparse"]["mask_cache_hit"] is True
    assert t1["train"]["sparse"]["mask_digest"] == t0["train"]["sparse"]["mask_digest"]
    assert t1["train"]["sparse"]["counterfactual_overlap"] == t0["train"]["sparse"]["counterfactual_overlap"]
    assert bb.rank == 2 and [m["stage"] for m in bb.slot_meta] == [0, 1]
    _grow_mask_layout_ok(bb, runner)
    v2 = SparseDeltaBackbone.load_adapter_file(runner.store.adapter_path("v2"))
    assert v2.slots[0].digest() == slot0 and v2.rank == 2
    assert runner.store.active_info()["active"] == "v2"
    # No router: every forward sums both slots.
    batch = bb.collate_pairs(real05.pairs[:2], max_length=256)
    bb._runtime.trace = []
    with torch.no_grad():
        summed = bb.model(**batch).logits
        sets = {tuple(s) for _k, path, s in bb._runtime.trace}
        bb._runtime.trace = None
        with bb.fixed_rank_mask([1.0, 0.0]):
            only0 = bb.model(**batch).logits
        with bb.fixed_rank_mask([0.0, 0.0]):
            base = bb.model(**batch).logits
    bb._runtime.trace = None
    assert sets == {((0, 1), (0, 1))}
    assert not torch.equal(summed, only0) and not torch.equal(only0, base)

    # Evaluate-only (a new process on the same state): every attempt is
    # gated and rolled back; rank, active adapter and store stay put.
    adapters = sorted(p.name for p in Path(runner.store.adapter_path("v0")).parent.iterdir())
    promoted_pairs = runner.store.load_promoted_pairs()
    append_episode(eps, SleepEpisode(
        episode_id=new_episode_id("s1_extra"), task_id="s1_extra", stage=1, prompt=real05.pairs[1][0],
        completion="```python\ndef neg(x):\n    return 0 - x\n```", diff=make_patch_diff("a", "b"),
        verifier_pass=True, verifier_score=1.0, verifier_tests_passed=1, verifier_tests_total=1,
        source="repo_api_stream",
    ))
    eval_runner = make_runner(tmp_path, bb, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, outcome_fn=outcome,
                              tune_attempts=1, evaluate_only=True, **common)
    eval_runner.general_distill_pairs = [real05.pairs[3]]
    r2 = eval_runner.run_once(check_resources=False)
    (e0,) = r2["tune_attempts"]
    assert e0["train"]["target_slot"] == 2 and e0["isolation"]["train_rank_mask"]["masked"] == [0, 2]
    assert bb.rank == 2 and eval_runner.store.active_info()["active"] == "v2"
    assert sorted(p.name for p in Path(runner.store.adapter_path("v0")).parent.iterdir()) == adapters
    assert eval_runner.store.load_promoted_pairs() == promoted_pairs
    assert bb.snapshot_adapter(name="final").slots[0].digest() == slot0
    _grow_mask_layout_ok(bb, eval_runner)
    _reset(bb)
