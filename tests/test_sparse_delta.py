"""CPU tests of the sparse-delta core (nme/sparse_delta.py).

Numbers refer to the Gate-1 list in section 4 of
.claude/v07b_wip/step3_design_review.md (tests 10-19 here; 20-32 belong to the
selector / _tune / driver work).  Unit tests use toy linears and a toy LM;
the model-level tests load Qwen/Qwen2.5-Coder-0.5B-Instruct in fp32 on the
CPU (local files only, skipped when it is not cached -- the gate requires
``pytest -rs`` to show 0 skips here).  Each test names the mutation it must
catch.
"""

from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import nme.sparse_delta as sd
from nme.hybrid_backbone import (
    AdapterState,
    HybridBackboneConfig,
    HybridLlmBackbone,
    _replace_with_lora_wrappers,
)
from nme.idle_sleep import IdleSleepConfig, IdleSleepRunner
from nme.sparse_delta import (
    SPARSE_DECODES,
    SPARSE_KIND,
    SparseAdapterState,
    SparseConfig,
    SparseDeltaBackbone,
    SparseDeltaLinearWrapper,
    SparseMaskSelector,
    SparseSlot,
    _replace_with_sparse_wrappers,
    _SparseDeltaFn,
    overlap_count,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MODEL_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
TARGETS = tuple(HybridBackboneConfig().target_modules)


def _cached(model_id: str, names=("config.json", "model.safetensors", "tokenizer.json")) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(isinstance(try_to_load_from_cache(model_id, n), str) for n in names)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    # Never touch a GPU from these tests, even if one is visible.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _supports(n_total: int, sizes, seed: int) -> list[torch.Tensor]:
    """Disjoint sorted int32 supports of the given sizes in [0, n_total)."""
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(int(n_total), generator=gen)
    out, start = [], 0
    for k in sizes:
        out.append(perm[start:start + int(k)].sort().values.to(torch.int32))
        start += int(k)
    return out


def _dense(out_f: int, in_f: int, entries, dtype=torch.float64) -> torch.Tensor:
    """Reference dense delta [out, in] from (idx, values) pairs."""
    d = torch.zeros(out_f * in_f, dtype=dtype)
    for idx, vals in entries:
        d[idx.long()] = vals.to(dtype)
    return d.view(out_f, in_f)


def _wrapper(out_f, in_f, *, dtype=torch.float64, slots=(), seed=0, bias=True, **kw):
    torch.manual_seed(seed)
    base = nn.Linear(in_f, out_f, bias=bias).to(dtype)
    kw.setdefault("delta_dtype", {torch.float64: "float64", torch.float32: "float32"}.get(dtype, "float32"))
    w = SparseDeltaLinearWrapper(base, "toy.q_proj", rank=max(1, len(slots)), **kw)
    if slots:
        w.set_slots(list(slots))
    return w


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern (distinguishes -0.0 from +0.0, unlike torch.equal)."""
    view = {torch.float32: torch.int32, torch.float64: torch.int64, torch.bfloat16: torch.int16,
            torch.float16: torch.int16}[t.dtype]
    return t.contiguous().view(view)


VOCAB = 32


class _Tok:
    pad_token_id = 0
    eos_token = "~"
    eos_token_id = 1
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[2 + (ord(c) % 30) for c in text])


class _ToyLM(nn.Module):
    """Causal-LM stand-in with two wrapped linears of different shapes."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 8)
        self.q_proj = nn.Linear(8, 12, bias=False)
        self.v_proj = nn.Linear(12, 8, bias=True)
        self.head = nn.Linear(8, VOCAB, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        e = self.emb(input_ids)
        h = e + torch.tanh(self.v_proj(torch.tanh(self.q_proj(e))))
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return SimpleNamespace(loss=loss, logits=logits)


def _toy_backbone(seed: int = 21, **cfg_kw) -> SparseDeltaBackbone:
    torch.manual_seed(seed)
    model = _ToyLM()
    for p in model.parameters():
        p.requires_grad_(False)
    # As enable_input_require_grads: the graph reaches the wrappers.
    model.emb.register_forward_hook(lambda _m, _i, out: out.requires_grad_(True))
    model.eval()
    cfg_kw.setdefault("delta_dtype", "float32")
    scfg = SparseConfig(**cfg_kw)
    wrappers = _replace_with_sparse_wrappers(model, target_names={"q_proj", "v_proj"}, sparse_config=scfg)
    return SparseDeltaBackbone(
        model, _Tok(), HybridBackboneConfig(adapter_rank=1, max_seq_len=64, device="cpu"),
        wrappers, device=torch.device("cpu"), sparse_config=scfg,
    )


def _random_state(shapes, n_slots: int, *, k: int = 10, seed: int = 0, scale: float = 0.3,
                  empty=(), name: str = "s") -> SparseAdapterState:
    """Disjoint random slots (``empty``: slot indices left None) with meta."""
    gen = torch.Generator().manual_seed(seed + 1000)
    per_key = {
        key: _supports(o * i, [min(k, (o * i) // max(1, n_slots))] * n_slots, seed + j)
        for j, (key, (o, i)) in enumerate(sorted(shapes.items()))
    }
    slots = []
    for s in range(n_slots):
        if s in empty:
            slots.append(None)
            continue
        idx = {key: per_key[key][s] for key in shapes}
        vals = {key: torch.randn(int(idx[key].numel()), generator=gen) * scale for key in shapes}
        slots.append(SparseSlot(idx=idx, values=vals, meta={"stage": s, "select": "test", "seed": seed}))
    return SparseAdapterState(slots=slots, shapes=dict(shapes), step=3, name=name)


def _same_state(a: SparseAdapterState, b: SparseAdapterState) -> bool:
    if a.rank != b.rank or a.shapes != b.shapes:
        return False
    for sa, sb in zip(a.slots, b.slots):
        if (sa is None) != (sb is None):
            return False
        if sa is None:
            continue
        if sa.meta != sb.meta or set(sa.idx) != set(sb.idx):
            return False
        for key in sa.idx:
            if not (torch.equal(sa.idx[key], sb.idx[key]) and torch.equal(sa.values[key], sb.values[key])):
                return False
    return True


class _Boom:
    """Raises on any attribute access, truth test, length, iteration or
    conversion: a stand-in for a device mask that must never be read."""

    def __getattribute__(self, name):
        raise AssertionError(f"wrapper.rank_mask was read (.{name})")

    def __bool__(self):
        raise AssertionError("wrapper.rank_mask was read (bool)")

    def __len__(self):
        raise AssertionError("wrapper.rank_mask was read (len)")

    def __iter__(self):
        raise AssertionError("wrapper.rank_mask was read (iter)")

    def __getitem__(self, item):
        raise AssertionError("wrapper.rank_mask was read (getitem)")

    def __float__(self):
        raise AssertionError("wrapper.rank_mask was read (float)")

    def __mul__(self, other):
        raise AssertionError("wrapper.rank_mask was read (mul)")

    __rmul__ = __mul__


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_sparse_config_validation_and_to_dict() -> None:
    cfg = SparseConfig()
    d = cfg.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["decode"] == "csr" and d["delta_dtype"] == "float16" and d["gather_chunk_mb"] == 64.0
    assert set(d) == {f for f in SparseConfig.__dataclass_fields__}
    # Review finding: 2 pool doublings left the grad selector no margin (the
    # real 0.5B's down_proj needed 2); the default is 4, configurable.
    assert d["pool_doublings"] == 4 and SparseConfig(pool_doublings=0).pool_doublings == 0
    for bad in (
        dict(select="topk"), dict(decode="index_add"), dict(decode="dense"), dict(delta_dtype="int8"),
        dict(budget_rank=0), dict(budget_rank=1.5), dict(budget_rank=True), dict(budget_scale=0.0),
        dict(budget_scale=float("nan")), dict(col_cap=-1.0), dict(col_cap=float("inf")),
        dict(pool_factor=0), dict(contrast_eps=0.0), dict(sddmm_chunk_mb=0), dict(gather_chunk_mb=-1),
        dict(row_chunk=0), dict(store_dtype="int8"), dict(host_store_gb=float("nan")),
        dict(pool_doublings=-1), dict(pool_doublings=1.5), dict(pool_doublings=True),
    ):
        with pytest.raises(ValueError):
            SparseConfig(**bad)
    with pytest.raises(ValueError, match="test-only"):
        SparseConfig(decode="index_add")
    assert SPARSE_DECODES == ("csr", "segment", "ell")
    with pytest.raises(Exception):
        cfg.decode = "segment"  # frozen


def test_backbone_construction_checks() -> None:
    bb = _toy_backbone()
    with pytest.raises(ValueError, match="adapter_rank must be 1"):
        SparseDeltaBackbone(bb.model, _Tok(), HybridBackboneConfig(adapter_rank=4), bb.wrappers)
    with pytest.raises(TypeError):
        SparseDeltaBackbone(bb.model, _Tok(), HybridBackboneConfig(adapter_rank=1), {"q": nn.Linear(2, 2)})
    with pytest.raises(ValueError):
        SparseDeltaBackbone(bb.model, _Tok(), HybridBackboneConfig(adapter_rank=1), {})
    # A new backbone on the same wrappers starts from v0 (one empty slot) and
    # takes them over (its runtime and its sparse config).
    bb.load_adapter_state(_random_state(bb.shapes, 2, k=5, seed=1))
    again = SparseDeltaBackbone(
        bb.model, _Tok(), HybridBackboneConfig(adapter_rank=1), bb.wrappers,
        device=torch.device("cpu"), sparse_config=SparseConfig(delta_dtype="float64", decode="ell"),
    )
    assert again.rank == 1 and again.n_adapter_params() == 0 and again.adapter_bank["v0"].slots == [None]
    assert all(w.runtime is again._runtime and w.decode == "ell" and w.delta_dtype == torch.float64
               for w in again.wrappers.values())
    with pytest.raises(TypeError):
        SparseDeltaLinearWrapper(nn.Identity(), "x")


def test_backbone_opts_into_stage_and_other_pairs() -> None:
    # The selector and _tune are implemented (tests/test_sparse_selector.py);
    # here: the class flags the runner reads and the argument checks.
    with pytest.raises(TypeError):
        SparseMaskSelector()
    bb = _toy_backbone()
    with pytest.raises(ValueError, match="other_pairs"):
        bb.tune([("ab", "cd")], stage=0)
    with pytest.raises(ValueError, match="stage="):
        bb.tune([("ab", "cd")], other_pairs=[("ef", "gh")])
    assert bb.rank == 1 and bb.adapter_parameters() == []
    assert bb.mechanism == SPARSE_KIND and bb.supports_multi_slot_rows is True
    assert bb.tune_wants_stage is True and bb.tune_wants_other_pairs is True


# ---------------------------------------------------------------------------
# 10. No-slot identity
# ---------------------------------------------------------------------------
class _NegZeroLinear(nn.Linear):
    """A linear whose output on an all-zero token is -0.0 (a GEMM gives
    +0.0): any ``+ 0`` after it is visible in the bit pattern."""

    def forward(self, x):
        y = super().forward(x)
        zero_tok = (x == 0).all(dim=-1, keepdim=True)
        return torch.where(zero_tok, torch.zeros_like(y).neg(), y)


def test_10_no_active_slot_returns_base_bitwise() -> None:
    """Mutation caught: a zero delta added through a non-exact path (here
    ``base + 0`` turns the base's -0.0 into +0.0)."""
    out_f, in_f = 9, 12
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(3)
        base = _NegZeroLinear(in_f, out_f, bias=False).to(dtype)
        x = torch.randn(2, 5, in_f).to(dtype)
        x[0, 2] = 0.0
        ref = base(x)
        assert bool(torch.signbit(ref[0, 2, 0])) and float(ref[0, 2, 0].detach()) == 0.0  # precondition
        (s0, s1) = _supports(in_f * out_f, [7, 5], seed=1)
        cases = {
            "empty v0": (_wrapper(out_f, in_f, dtype=dtype, slots=()), None),
            "slots masked off": (None, (0.0, 0.0)),
            "per-row all off": (None, [(0.0, 0.0), (0.0, 0.0)]),
            "on slot empty here": (None, (0.0, 1.0)),
        }
        for label, (w, rows) in cases.items():
            if w is None:
                w = SparseDeltaLinearWrapper(base, "toy.q_proj", rank=2, delta_dtype="float32")
                second = None if label == "on slot empty here" else (s1, torch.randn(5))
                w.set_slots([(s0, torch.randn(7)), second])
            else:
                w.base = base
            w.runtime.rows = rows
            w.runtime.trace = []
            for xx in (x, x[:, :1]):  # seq > 1 and seq == 1
                want = base(xx)
                for ctx in (torch.no_grad, torch.enable_grad):
                    with ctx():
                        got = w(xx)
                    assert got.dtype == want.dtype
                    assert torch.equal(_bits(got), _bits(want)), (label, dtype, tuple(xx.shape))
            assert {path for _k, path, _s in w.runtime.trace} == {"base"}, label


@pytest.mark.skipif(not _cached(MODEL_ID), reason=f"{MODEL_ID} is not in the local HF cache")
def test_10_v0_is_the_plain_model_bitwise(real) -> None:
    bb = real.bb
    bb.load_adapter_state(bb.adapter_bank["v0"], activate_name="v0")
    v0 = bb.adapter_bank["v0"]
    assert isinstance(v0, SparseAdapterState) and v0.rank == 1 and v0.n_params() == 0
    assert v0.slots == [None] and bb.n_adapter_params() == 0 and bb.slot_meta == [None]
    batch = bb.collate_pairs(real.pairs)
    with torch.no_grad():
        want = real.plain(**batch).logits
        got = bb.model(**batch).logits
        assert torch.equal(_bits(got), _bits(want))
        # Two trained slots, both masked off: still the plain model.
        bb.load_adapter_state(real.state2, activate_name="two")
        with bb.fixed_rank_mask([0.0, 0.0]):
            got_off = bb.model(**batch).logits
        assert torch.equal(_bits(got_off), _bits(want))
        assert not torch.equal(bb.model(**batch).logits, want)  # the slots do act when on
    bb.load_adapter_state(bb.adapter_bank["v0"], activate_name="v0")


# ---------------------------------------------------------------------------
# 11. Dense forward and merge
# ---------------------------------------------------------------------------
def test_11_dense_forward_matches_fp64_and_merge_is_the_sum() -> None:
    out_f, in_f = 13, 17
    s0, s1 = _supports(out_f * in_f, [20, 15], seed=2)
    v0, v1 = torch.randn(20), torch.randn(15)
    w = _wrapper(out_f, in_f, slots=[(s0, v0), (s1, v1)])
    w.runtime.trace = []
    x = torch.randn(2, 6, in_f, dtype=torch.float64)
    base = w.base(x)
    deltas = {}
    for rows, entries in (
        (None, [(s0, v0), (s1, v1)]),
        ((1.0, 0.0), [(s0, v0)]),
        ((0.0, 1.0), [(s1, v1)]),
    ):
        w.runtime.rows = rows
        with torch.no_grad():
            d = w(x) - base
        ref = F.linear(x, _dense(out_f, in_f, entries))
        assert torch.allclose(d, ref, rtol=1e-12, atol=1e-12), rows
        deltas[rows] = d
    assert torch.allclose(deltas[None], deltas[(1.0, 0.0)] + deltas[(0.0, 1.0)], rtol=1e-12, atol=1e-12)
    assert {p for _k, p, _s in w.runtime.trace} == {"dense"}
    # fp32 activations with an fp32 delta GEMM against the fp64 reference.
    w32 = _wrapper(out_f, in_f, dtype=torch.float32, slots=[(s0, v0), (s1, v1)])
    x32 = x.float()
    with torch.no_grad():
        d32 = (w32(x32) - w32.base(x32)).double()
    ref = F.linear(x, _dense(out_f, in_f, [(s0, v0), (s1, v1)]))
    assert float((d32 - ref).abs().max() / ref.abs().max()) < 1e-5


# ---------------------------------------------------------------------------
# 12. Autograd
# ---------------------------------------------------------------------------
def test_12_autograd_gradcheck_value_grad_checkpointing_and_frozen_none(monkeypatch) -> None:
    """Mutations caught: a wrong SDDMM (e.g. rows/cols swapped or a dropped
    chunk), and value gradients computed for frozen slots."""
    out_f, in_f, T = 9, 11, 5
    s_train, s_frozen = _supports(out_f * in_f, [13, 10], seed=0)
    v_frozen = torch.randn(10, dtype=torch.float64)
    v_train = torch.randn(13, dtype=torch.float64, requires_grad=True)
    x = torch.randn(2, T, in_f, dtype=torch.float64, requires_grad=True)
    flat = torch.cat([s_train.long(), s_frozen.long()])
    chunk = 2 * T * 2 * 8 * 3  # 3 entries per chunk: exercises the chunk loop

    def f(xx, vv):
        return _SparseDeltaFn.apply(xx, flat, (out_f, in_f), torch.float64, chunk, vv, v_frozen)

    assert torch.autograd.gradcheck(f, (x, v_train))

    # Through the wrapper: frozen slot 0, trainable slot 1, tiny SDDMM chunks.
    w = _wrapper(out_f, in_f, slots=[(s_frozen, v_frozen), None], sddmm_chunk_mb=1e-5)
    p = w.install_slot(1, s_train, trainable=True)
    assert isinstance(p, nn.Parameter) and p.dtype == torch.float32 and not bool(p.any())
    with torch.no_grad():
        p.copy_(torch.randn(13))
    calls = []
    real_sddmm = sd._sddmm_values

    def spy(g2, x2, idx, in_features, chunk_bytes, acc):
        calls.append(int(idx.numel()))
        return real_sddmm(g2, x2, idx, in_features, chunk_bytes, acc)

    monkeypatch.setattr(sd, "_sddmm_values", spy)
    wt = torch.randn(2, T, out_f, dtype=torch.float64)
    xa = x.detach().clone().requires_grad_(True)
    (w(xa) * wt).sum().backward()
    g_sparse, gx_sparse = p.grad.detach().clone(), xa.grad.detach().clone()
    assert calls == [13]  # the trained slot only; the frozen slot gets None
    assert w.slots[0].values.grad is None and not w.slots[0].values.requires_grad

    dense = _dense(out_f, in_f, [(s_frozen, w.slots[0].values), (s_train, p.detach())]).reshape(-1).clone()
    dense.requires_grad_(True)
    xr = x.detach().clone().requires_grad_(True)
    ((w.base(xr) + F.linear(xr, dense.view(out_f, in_f))) * wt).sum().backward()
    assert torch.allclose(g_sparse.double(), dense.grad[s_train.long()], rtol=1e-6, atol=1e-12)
    assert torch.allclose(gx_sparse, xr.grad, rtol=1e-12, atol=1e-12)

    # Non-reentrant checkpointing: forward twice, backward once, same grads.
    p.grad = None
    calls.clear()
    xc = x.detach().clone().requires_grad_(True)
    (checkpoint(w, xc, use_reentrant=False) * wt).sum().backward()
    assert calls == [13]
    assert torch.equal(p.grad, g_sparse) and torch.equal(xc.grad, gx_sparse)

    # Frozen after training: no parameter, no SDDMM.
    w.freeze_slot(1)
    calls.clear()
    xf = x.detach().clone().requires_grad_(True)
    (w(xf) * wt).sum().backward()
    assert calls == [] and xf.grad is not None
    assert not any(isinstance(s.values, nn.Parameter) for s in w.slots if s is not None)


# ---------------------------------------------------------------------------
# 13. Dtype flow
# ---------------------------------------------------------------------------
def test_13_dtype_flow_bf16_output_gradient_reaches_the_function(monkeypatch) -> None:
    """Mutation caught: the cast to x.dtype moved outside the Function (its
    backward then gets an fp16 gy, which flushes 1e-8 to 0)."""
    out_f, in_f, T = 24, 16, 8
    torch.manual_seed(5)
    base = nn.Linear(in_f, out_f, bias=False).to(torch.bfloat16)
    w = SparseDeltaLinearWrapper(base, "toy.q_proj", rank=1, delta_dtype="float16")
    (idx,) = _supports(out_f * in_f, [60], seed=4)
    p = w.install_slot(0, idx, trainable=True)
    seen = []
    real_sddmm = sd._sddmm_values

    def spy(g2, x2, idx_, in_features, chunk_bytes, acc):
        seen.append((g2.dtype, x2.dtype, acc))
        return real_sddmm(g2, x2, idx_, in_features, chunk_bytes, acc)

    monkeypatch.setattr(sd, "_sddmm_values", spy)
    x = torch.randn(1, T, in_f).to(torch.bfloat16).requires_grad_(True)
    gen = torch.Generator().manual_seed(6)
    mag = torch.logspace(-8, -6, T * out_f).view(1, T, out_f)
    sign = torch.where(torch.rand(1, T, out_f, generator=gen) < 0.5, -1.0, 1.0)
    wt = (mag * sign).to(torch.bfloat16)
    y = w(x)
    assert y.dtype == torch.bfloat16
    (y * wt).sum().backward()
    assert seen == [(torch.bfloat16, torch.bfloat16, torch.float32)]
    assert x.grad.dtype == torch.bfloat16 and p.grad.dtype == torch.float32
    rows = idx.long() // in_f
    cols = idx.long() % in_f
    ref = (wt[0].double()[:, rows] * x.detach()[0].double()[:, cols]).sum(0)
    assert bool((ref != 0).all())  # precondition: no exact zero in the reference
    gv = p.grad.double()
    assert bool((gv != 0).all()), "flushed value-gradient entries"
    assert bool(((gv - ref).abs() <= 1e-2 * ref.abs()).all())


# ---------------------------------------------------------------------------
# 14. Decode kernels
# ---------------------------------------------------------------------------
# TODO(agent 3, test 14 argparse part): assert that
# `scripts/repo_api_experiment.py --sparse-decode index_add` (and compose's
# --sparse-decode) is an argparse error; the choices are SPARSE_DECODES only.
@pytest.mark.parametrize("decode", SPARSE_DECODES + ("index_add",))
def test_14_decode_kernels_match_dense_repeat_and_are_chunk_invariant(decode) -> None:
    out_f, in_f = 56, 40
    s0, s1 = _supports(out_f * in_f, [120, 90], seed=7)
    v0, v1 = torch.randn(120) * 0.1, torch.randn(90) * 0.1
    kw = dict(dtype=torch.float32, slots=[(s0, v0), (s1, v1)], decode=decode)
    if decode == "index_add":
        with pytest.raises(ValueError):
            _wrapper(out_f, in_f, **kw)
        kw["_allow_index_add"] = True
    w = _wrapper(out_f, in_f, gather_chunk_mb=1e3, **kw)
    w.runtime.trace = []
    x = torch.randn(4, 3, in_f)
    base = w.base(x)
    refs = {
        (): torch.zeros(4, 3, out_f, dtype=torch.float64),
        (0,): F.linear(x.double(), _dense(out_f, in_f, [(s0, v0)])),
        (1,): F.linear(x.double(), _dense(out_f, in_f, [(s1, v1)])),
        (0, 1): F.linear(x.double(), _dense(out_f, in_f, [(s0, v0), (s1, v1)])),
    }
    with torch.no_grad():
        # Uniform decode (seq 1): the gather path against fp64 and against
        # the wrapper's own dense path (the same tokens as one sequence).
        tokens = x.reshape(-1, 1, in_f)
        gathered = w(tokens)
        dense_path = w(x.reshape(1, -1, in_f))
        ref = refs[(0, 1)].reshape(-1, 1, out_f)
        assert float(((gathered - w.base(tokens)).double() - ref).abs().max()) < 1e-5
        assert torch.allclose(gathered.reshape(-1), dense_path.reshape(-1), rtol=1e-5, atol=1e-6)
        # Mixed rows at seq 3: each row is its own slot set; no-slot rows are base.
        rows = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)]
        sets = [(0,), (1,), (0, 1), ()]
        w.runtime.rows = rows
        mixed = w(x)
        mixed_again = w(x)
        for r, s in enumerate(sets):
            got = (mixed[r] - base[r]).double()
            assert float((got - refs[s][r]).abs().max()) < 1e-5, (decode, s)
        assert torch.equal(_bits(mixed[3]), _bits(base[3]))
        assert torch.equal(mixed, mixed_again)  # bitwise repeatable (cached struct)
        w.configure(delta_dtype="float32", decode=decode, sddmm_chunk_mb=64, gather_chunk_mb=1e3,
                    _allow_index_add=decode == "index_add")
        assert torch.equal(w(x), mixed)  # repeatable from a rebuilt struct
        # Chunked (one x row per chunk) == unchunked, bitwise.
        w.configure(delta_dtype="float32", decode=decode, sddmm_chunk_mb=64, gather_chunk_mb=1e-6,
                    _allow_index_add=decode == "index_add")
        assert torch.equal(w(x), mixed)
        w.runtime.rows = None
        assert torch.equal(w(tokens), gathered)
        assert len(w._cache) <= 2
    paths = [p for _k, p, _s in w.runtime.trace]
    assert paths.count("dense") == 1 and set(paths) == {"dense", "gather"}
    # Per-row masks never run with grad enabled.
    w.runtime.rows = rows
    with pytest.raises(RuntimeError, match="inference-only"):
        w(x)
    w.runtime.rows = None


def test_14_merged_cache_is_keyed_by_versions_and_bounded() -> None:
    out_f, in_f = 10, 8
    s0, s1, s2 = _supports(out_f * in_f, [6, 5, 4], seed=9)
    w = _wrapper(out_f, in_f, dtype=torch.float32, slots=[(s0, torch.ones(6)), (s1, torch.ones(5)),
                                                          (s2, torch.ones(4))])
    x = torch.randn(2, 1, in_f)
    with torch.no_grad():
        for rows in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 0.0)):
            w.runtime.rows = rows
            w(x)
            assert len(w._cache) <= 2
        versions = [s.version for s in w.slots]
        before = w(x)
        # A reload with new values: new versions, cache cleared, new output.
        w.set_slots([(s0, torch.full((6,), 2.0)), (s1, torch.ones(5)), (s2, torch.ones(4))])
        assert len(w._cache) == 0 and all(a != s.version for a, s in zip(versions, w.slots))
        after = w(x)
        assert not torch.equal(before, after)
        # A slot being trained is never cached: its values move without a version bump.
        w.clear_slot(2)
        p = w.install_slot(2, s2, trainable=True)
        w.runtime.rows = (0.0, 0.0, 1.0)
        first = w(x)
        p.add_(1.0)
        assert not torch.equal(w(x), first) and len(w._cache) == 0
    w.runtime.rows = None


def _skewed_slots(out_f: int, in_f: int, *, seed: int = 5):
    """Two disjoint slots whose merged support has two *full* output rows
    (the column-capped selector bounds entries per column only, so a 7B
    gate/up row can hold every one of its ``in`` columns) plus scattered
    short rows."""
    gen = torch.Generator().manual_seed(seed)
    full0 = torch.arange(3 * in_f, 4 * in_f)        # row 3, every column
    full1 = torch.arange(11 * in_f, 12 * in_f)      # row 11, every column
    rest = torch.randperm(out_f * in_f, generator=gen)
    rest = rest[(rest // in_f != 3) & (rest // in_f != 11)][:2 * out_f]
    s0 = torch.unique(torch.cat([full0, rest[:out_f]])).to(torch.int32)
    s1 = torch.unique(torch.cat([full1, rest[out_f:]])).to(torch.int32)
    v0 = torch.randn(int(s0.numel()), generator=gen) * 0.1
    v1 = torch.randn(int(s1.numel()), generator=gen) * 0.1
    return (s0, v0), (s1, v1)


@pytest.mark.parametrize("decode", SPARSE_DECODES + ("index_add",))
def test_14_skewed_rows_kernels_match_dense_and_ell_memory_is_bounded(decode) -> None:
    """Review finding (ELL width = the longest row): mutation caught -- a
    plain ``[out, longest row]`` ELL (its structure is ``out * in`` entries
    here, more than 5x the bound below).  Every kernel must stay exact on
    such skewed rows, chunked and unchunked."""
    out_f, in_f = 300, 200
    (s0, v0), (s1, v1) = _skewed_slots(out_f, in_f)
    kw = dict(dtype=torch.float32, slots=[(s0, v0), (s1, v1)], decode=decode,
              _allow_index_add=decode == "index_add")
    w = _wrapper(out_f, in_f, gather_chunk_mb=1e3, **kw)
    x = torch.randn(4, 3, in_f)
    sets = [(0,), (1,), (0, 1), ()]
    entries = {(0,): [(s0, v0)], (1,): [(s1, v1)], (0, 1): [(s0, v0), (s1, v1)], (): []}
    with torch.no_grad():
        got = w._gather(x, sets)
        for r, s in enumerate(sets):
            want = F.linear(x[r].double(), _dense(out_f, in_f, entries[s]))
            scale = float(want.abs().max()) or 1.0
            assert float((got[r].double() - want).abs().max()) / scale < 1e-5, (decode, s)
        assert torch.equal(w._gather(x, sets), got)  # repeatable
        w.configure(delta_dtype="float32", decode=decode, sddmm_chunk_mb=64, gather_chunk_mb=1e-6,
                    _allow_index_add=decode == "index_add")
        assert torch.equal(w._gather(x, sets), got)  # one x row per chunk, bitwise
    if decode != "ell":
        return
    w._cache.clear()
    struct = w._merged((0, 1), torch.float32)
    nnz = int(s0.numel() + s1.numel())
    longest = in_f
    plain_ell = out_f * longest * (8 + 4)
    root = math.isqrt(longest - 1) + 1
    bound = 12 * (2 * nnz + out_f * (root + 2)) + 8 * out_f * (root + 2)
    nbytes = sd.struct_bytes(struct)
    assert nbytes <= bound and nbytes * 5 < plain_ell, (nbytes, bound, plain_ell)
    assert struct["slices"] > 1 and struct["width"] < longest
    assert w.cache_bytes() == nbytes
    # Balanced rows keep a plain ELL: one slice per row, width = the longest row.
    bal = _wrapper(10, 8, dtype=torch.float32, decode="ell",
                   slots=[(torch.tensor([r * 8 + (r % 8) for r in range(10)] + [r * 8 + ((r + 3) % 8) for r in range(10)],
                                        dtype=torch.int32).sort().values, torch.ones(20))])
    s_bal = bal._merged((0,), torch.float32)
    assert s_bal["slices"] == 1 and s_bal["width"] == 2 and s_bal["virtual_rows"] == 10


def test_14_gather_error_is_an_independent_dense_check_that_catches_a_wrong_kernel(monkeypatch) -> None:
    """Review finding (the GPU smoke never compared the gather kernels with
    the dense path).  ``gather_error`` is what S4 runs per kernel; it must be
    ~0 for every real kernel and large for a wrong one.  Mutations caught: a
    transposed / mis-indexed kernel, a kernel that drops a slot, NaN output
    (never <= a threshold)."""
    out_f, in_f = 40, 24
    (s0, v0), (s1, v1) = _skewed_slots(out_f, in_f, seed=9)
    x_dec = torch.randn(4, 1, in_f).to(torch.bfloat16)
    x_pre = torch.randn(2, 5, in_f).to(torch.bfloat16)
    mixed = [(0,), (1,), (0, 1), ()]
    for decode in SPARSE_DECODES:
        w = _wrapper(out_f, in_f, dtype=torch.float32, slots=[(s0, v0), (s1, v1)], decode=decode)
        rd = sd.dense_slot_responses(w, x_dec)
        rp = sd.dense_slot_responses(w, x_pre)
        assert sorted(rd) == [0, 1] and rd[0].dtype == torch.float64 and rd[0].device.type == "cpu"
        for x, resp, sets in ((x_dec, rd, [(0, 1)] * 4), (x_dec, rd, mixed), (x_pre, rp, [(0, 1)] * 2),
                              (x_pre, rp, [(0,), (1,)])):
            err = sd.gather_error(w, x, sets, resp)
            assert err["rel"] < 1e-6 and err["max_abs_ref"] > 0, (decode, sets, err)
            assert sd.gather_error(w, x, sets)["rel"] == err["rel"]  # references built on the fly
        # An empty slot in the set is dropped (as active_sets does).
        w.clear_slot(1)
        assert sd.gather_error(w, x_dec, [(0, 1)] * 4)["rel"] < 1e-6
    w = _wrapper(out_f, in_f, dtype=torch.float32, slots=[(s0, v0), (s1, v1)], decode="csr")
    real_kernel = SparseDeltaLinearWrapper._kernel
    real_merged = SparseDeltaLinearWrapper._merged

    def transposed(struct, x2):  # the CSR read as its transpose (rows <-> cols mixed up)
        dense = struct["csr"].to_dense()
        return x2 @ dense.reshape(dense.shape[1], dense.shape[0])

    def first_slot_only(self, active, acc):
        return real_merged(self, active[:1], acc)

    def nan_kernel(struct, x2):
        return real_kernel(struct, x2) * float("nan")

    for bad, attr in ((staticmethod(transposed), "_kernel"), (first_slot_only, "_merged"),
                      (staticmethod(nan_kernel), "_kernel")):
        with monkeypatch.context() as m:
            m.setattr(SparseDeltaLinearWrapper, attr, bad)
            w._cache.clear()
            rel = sd.gather_error(w, x_dec, [(0, 1)] * 4)["rel"]
        assert not rel <= 1e-4, (attr, rel)


def test_wslot_keeps_only_int32_indices_on_the_device() -> None:
    """Review finding (each slot held int32 *and* int64 indices: 16 bytes per
    entry against design 1.4's 8).  Mutation caught: a cached int64 index copy
    on a slot."""
    bb = _toy_backbone()
    bb.load_adapter_state(_random_state(bb.shapes, 2, k=9, seed=6))
    for w in bb.wrappers.values():
        for s in w.slots:
            held = {a: getattr(s, a) for a in type(s).__slots__ if isinstance(getattr(s, a, None), torch.Tensor)}
            assert sorted(held) == ["idx", "values"], sorted(held)
            assert s.idx.dtype == torch.int32 and s.values.dtype == torch.float32
            assert s.nbytes() == 8 * len(s)
            assert s.idx64.dtype == torch.int64 and torch.equal(s.idx64, s.idx.long())
    assert bb.memory_bytes()["slots"] == 8 * bb.n_adapter_params()
    # Freezing a trained slot keeps the int32 indices only, too.
    bb.grow_rank(1)
    free = {k: torch.tensor([j for j in range(o * i) if j not in set(bb.wrappers[k].owned_idx().tolist())][:4],
                            dtype=torch.int32) for k, (o, i) in bb.shapes.items()}
    bb._install_slot(2, free)
    bb._freeze_slot(2, {"stage": 2})
    for w in bb.wrappers.values():
        s = w.slots[2]
        assert [a for a in type(s).__slots__ if isinstance(getattr(s, a, None), torch.Tensor)] == ["idx", "values"]
    # The kernels still see the same function (dense and gather paths).
    with torch.no_grad():
        w = next(iter(bb.wrappers.values()))
        x = torch.randn(2, 3, w.in_features)
        dense = w(x) - w.base(x)
        gathered = w._gather(x, [(0, 1, 2)] * 2)
    assert torch.allclose(dense, gathered, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="int32"):
        sd._WSlot(torch.zeros(2, dtype=torch.int64), torch.zeros(2))


# ---------------------------------------------------------------------------
# 15. Host-side masks
# ---------------------------------------------------------------------------
def test_15_host_side_masks_never_read_a_device_mask() -> None:
    """Mutations caught: the wrapper reading ``rank_mask`` (or the backbone
    writing one), a non-CPU mask accepted, non-binary masks accepted, and
    per-row masks run with grad enabled."""
    bb = _toy_backbone()
    state = _random_state(bb.shapes, 2, k=12, seed=1)
    bb.load_adapter_state(state, activate_name="two")
    boom = _Boom()
    for w in bb.wrappers.values():
        w.__dict__["rank_mask"] = boom  # planted without nn.Module.__setattr__'s isinstance checks
    trace: list = []
    bb._runtime.trace = trace
    ids = torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])

    def sets_of(entries):
        return {(k, p): s for k, p, s in entries}

    # fixed_rank_mask: one slot set for every row.
    with torch.no_grad():
        with bb.fixed_rank_mask([1.0, 0.0]):
            only0 = bb.model(input_ids=ids).logits
        assert bb._runtime.rows is None
        with bb.fixed_rank_mask([0.0, 1.0]):
            only1 = bb.model(input_ids=ids).logits
        both = bb.model(input_ids=ids).logits
    assert [s for _k, _p, s in trace[:2]] == [[(0,), (0,)]] * 2
    assert [s for _k, _p, s in trace[2:4]] == [[(1,), (1,)]] * 2
    assert [s for _k, _p, s in trace[4:6]] == [[(0, 1), (0, 1)]] * 2
    # Same logits as a state holding only that slot (no mask at all).
    ref = _toy_backbone()
    ref.load_adapter_state(SparseAdapterState(slots=[state.slots[0], None], shapes=state.shapes))
    with torch.no_grad():
        assert torch.equal(ref.model(input_ids=ids).logits, only0)

    # routed: per-row slots by prompt (gather path), matching the fixed-mask rows.
    masks = {"a": [1.0, 0.0], "b": [0.0, 1.0], "ab": [1.0, 1.0], "none": [0.0, 0.0]}
    bb.rank_mask_fn = lambda p: masks[p]
    trace.clear()
    with torch.no_grad(), bb.routed(["a", "b"]):
        assert bb._runtime.rows == [(1.0, 0.0), (0.0, 1.0)]
        mixed = bb.model(input_ids=ids).logits
    assert bb._runtime.rows is None
    assert [s for _k, _p, s in trace] == [[(0,), (1,)]] * 2
    assert {p for _k, p, _s in trace} == {"gather"}
    assert torch.allclose(mixed[0], only0[0], atol=1e-5) and torch.allclose(mixed[1], only1[1], atol=1e-5)
    with torch.no_grad(), bb.routed(["ab", "ab"]):
        assert torch.allclose(bb.model(input_ids=ids).logits, both, atol=1e-6)
    # fixed_rank_mask takes precedence over the router.
    with torch.no_grad(), bb.fixed_rank_mask([1.0, 0.0]), bb.routed(["b", "none"]):
        assert bb.route_masks(["b", "none"]) is None
        assert torch.equal(bb.model(input_ids=ids).logits, only0)

    # Per-row masks with grad enabled raise; non-binary masks raise.
    with torch.enable_grad(), bb.routed(["a", "b"]):
        with pytest.raises(RuntimeError, match="inference-only"):
            bb.model(input_ids=ids)
    with pytest.raises(ValueError):
        with bb.fixed_rank_mask([0.5, 1.0]):
            pass
    bb.rank_mask_fn = lambda p: [0.5, 0.0]
    with pytest.raises(ValueError, match="0/1"):
        with bb.routed(["a", "b"]):
            pass
    with pytest.raises(RuntimeError, match="host-side"):
        bb._set_wrapper_masks(torch.tensor([1.0, 0.0], device="meta"))
    assert bb._runtime.rows is None

    # Rank 1: every row stage A -> route_masks None -> slot 0 on; mixed rows.
    one = _toy_backbone()
    one.load_adapter_state(SparseAdapterState(slots=[state.slots[0]], shapes=state.shapes))
    for w in one.wrappers.values():
        w.__dict__["rank_mask"] = boom
    one._runtime.trace = []
    one.rank_mask_fn = lambda p: [1.0]
    assert one.route_masks(["a", "b"]) is None
    with torch.no_grad(), one.routed(["a", "b"]):
        one.model(input_ids=ids)
    assert [s for _k, _p, s in one._runtime.trace] == [[(0,), (0,)]] * 2
    one.rank_mask_fn = lambda p: [1.0] if p == "a" else [0.0]
    one._runtime.trace = []
    with torch.no_grad(), one.routed(["a", "b"]):
        one.model(input_ids=ids)
    assert [s for _k, _p, s in one._runtime.trace] == [[(0,), ()]] * 2
    # Rank 2 mixed rows (also checked above): [(0,), (1,)].
    bb.rank_mask_fn = lambda p: masks[p]
    trace.clear()
    with torch.no_grad(), bb.routed(["a", "b"]):
        bb.model(input_ids=ids)
    assert [s for _k, _p, s in trace] == [[(0,), (1,)]] * 2
    untouched = [w.__dict__.get("rank_mask") is boom for w in list(bb.wrappers.values()) + list(one.wrappers.values())]
    assert all(untouched), f"wrapper.rank_mask replaced: {untouched}"


# ---------------------------------------------------------------------------
# 16. Backbone state
# ---------------------------------------------------------------------------
def test_16_grow_snapshot_load_rollback_and_meta(tmp_path) -> None:
    """Mutations caught: aliased snapshots (``.cpu()`` without a copy),
    ``slot_meta`` lost in snapshot/save/load/rollback, a rollback that does
    not shrink, a LoRA state accepted."""
    bb = _toy_backbone()
    v0 = bb.adapter_bank["v0"]
    assert v0.rank == 1 and v0.n_params() == 0 and bb.slot_meta == [None] and bb.rank == 1
    with pytest.raises(ValueError):
        bb.grow_rank(2)
    with pytest.raises(NotImplementedError):
        bb.prune_rank(1)
    with pytest.raises(NotImplementedError):
        bb.rank_importance()
    assert bb.rank == 1

    state = _random_state(bb.shapes, 1, k=9, seed=2)
    meta0 = dict(state.slots[0].meta)
    bb.load_adapter_state(state, activate_name="v1")
    assert bb.slot_meta == [meta0] and bb._step_counter == 3 and bb.active_adapter_name == "v1"
    before = bb.snapshot_adapter(name="before")
    assert _same_state(before, state) and before.name == "before"
    digest_before = before.slots[0].digest()

    # Grow: an empty slot and a None meta.
    assert bb.grow_rank(1) == 1 and bb.rank == 2 and bb.slot_meta == [meta0, None]
    assert all(w.slots[1] is None and w.rank == 2 for w in bb.wrappers.values())
    grown = bb.snapshot_adapter(name="grown")
    assert grown.rank == 2 and grown.slots[1] is None and _same_state(
        SparseAdapterState(slots=grown.slots[:1], shapes=grown.shapes, step=grown.step), state
    )

    # A slot being trained cannot be snapshot; after freezing it can.
    owned = {k: bb.wrappers[k].owned_idx() for k in bb.shapes}
    sup = {k: torch.tensor([j for j in range(o * i) if j not in set(owned[k].tolist())][:5], dtype=torch.int32)
           for k, (o, i) in bb.shapes.items()}
    params = bb._install_slot(1, sup)
    assert len(params) == 2 and [id(p) for p in bb.adapter_parameters()] == [id(p) for p in params]
    with pytest.raises(RuntimeError, match="being trained"):
        bb.snapshot_adapter(name="mid")
    with torch.no_grad():
        for p in params:
            p.copy_(torch.randn(p.numel()))
    meta1 = {"stage": 1, "select": "test", "seed": 5, "lr": 1e-3, "steps": 2}
    bb._freeze_slot(1, meta1)
    assert bb.adapter_parameters() == [] and bb.slot_meta == [meta0, meta1]
    two = bb.snapshot_adapter(name="two")
    assert two.rank == 2 and two.slots[1].meta == meta1 and two.slots[0].meta == meta0
    two.check_disjoint()

    # Snapshots are not aliased with the live slots (and vice versa).
    key = next(iter(bb.wrappers))
    with torch.no_grad():
        bb.wrappers[key].slots[0].values.add_(1.0)
    assert before.slots[0].digest() == digest_before and two.slots[0].digest() == digest_before
    with torch.no_grad():
        bb.wrappers[key].slots[0].values.sub_(1.0)
    two.slots[1].values[key].add_(5.0)
    live = bb.wrappers[key].slots[1].values
    assert not torch.equal(live.cpu(), two.slots[1].values[key])
    two.slots[1].values[key].sub_(5.0)

    # Round trip snapshot -> save -> file -> load (another backbone) -> snapshot.
    path = tmp_path / "two.pt"
    bb.save_adapter(two, path)
    other = _toy_backbone(seed=99)
    loaded = SparseDeltaBackbone.load_adapter_file(path)
    other.load_adapter_state(loaded, activate_name="v2")
    again = other.snapshot_adapter(name="two")
    assert _same_state(again, two) and other.slot_meta == [meta0, meta1]
    # Loading copies: mutating the loaded state leaves the live slots intact.
    loaded.slots[0].values[key].add_(3.0)
    assert _same_state(other.snapshot_adapter(name="two"), two)

    # Rollback to the pre-grow snapshot: the rank shrinks, meta follows.
    versions = [s.version for s in bb.wrappers[key].slots if s is not None]
    bb.load_adapter_state(before, activate_name="v1")
    assert bb.rank == 1 and all(w.rank == 1 for w in bb.wrappers.values())
    assert bb.slot_meta == [meta0] and bb.adapter_bank["v1"].rank == 1
    assert _same_state(bb.snapshot_adapter(name="before"), before)
    assert bb.wrappers[key].slots[0].version not in versions
    # activate_adapter goes through load_adapter_state.
    bb.register_adapter("v2", two)
    bb.activate_adapter("v2")
    assert bb.rank == 2 and bb.slot_meta == [meta0, meta1] and bb.active_adapter_name == "v2"

    # LoRA states are refused.
    lora = AdapterState(rank=1, alpha=8.0, layers={})
    for fn in (bb.load_adapter_state, lambda s: bb.register_adapter("x", s), lambda s: bb.save_adapter(s, path)):
        with pytest.raises(TypeError):
            fn(lora)
    # Shape / key mismatches are refused before anything changes.
    bad = two.clone()
    bad.shapes = {k: (o + 1, i) for k, (o, i) in bad.shapes.items()}
    with pytest.raises(ValueError):
        bb.load_adapter_state(bad)
    with pytest.raises(ValueError):
        bb.load_adapter_state(SparseAdapterState(slots=[], shapes=bb.shapes))
    assert bb.rank == 2 and _same_state(bb.snapshot_adapter(name="two"), two)


# ---------------------------------------------------------------------------
# 17. Disjointness
# ---------------------------------------------------------------------------
def _overlapping(bb, seed: int = 3) -> SparseAdapterState:
    state = _random_state(bb.shapes, 2, k=8, seed=seed)
    key = sorted(bb.shapes)[0]
    a, b = state.slots[0], state.slots[1]
    shared = int(a.idx[key][2])
    merged = torch.unique(torch.cat([b.idx[key][1:], torch.tensor([shared], dtype=torch.int32)]))
    b.idx[key] = merged.to(torch.int32)
    b.values[key] = torch.randn(int(merged.numel()))
    return SparseAdapterState(slots=[a, SparseSlot(b.idx, b.values, b.meta)], shapes=state.shapes)


def test_17_disjointness_is_enforced_everywhere(tmp_path) -> None:
    """Mutation caught: dropping the ``state is None`` branch of
    ``register_adapter`` (``_promote`` passes no state: AttributeError)."""
    bb = _toy_backbone()
    bad = _overlapping(bb)
    key = sorted(bb.shapes)[0]
    with pytest.raises(ValueError, match=rf"slots 0 and 1 overlap on {key}: 1 shared"):
        bad.check_disjoint()
    assert overlap_count(bad.slots[0].idx[key], bad.slots[1].idx[key]) == 1
    good = _random_state(bb.shapes, 1, k=8, seed=4)
    bb.load_adapter_state(good, activate_name="v1")
    with pytest.raises(ValueError, match="overlap"):
        bb.load_adapter_state(bad, activate_name="bad")
    assert bb.rank == 1 and bb.active_adapter_name == "v1" and _same_state(bb.snapshot_adapter(name=good.name), good)
    with pytest.raises(ValueError, match="overlap"):
        bb.register_adapter("bad", bad)
    assert "bad" not in bb.adapter_bank

    # Install-time check: nothing is installed when one wrapper overlaps.
    bb.grow_rank(1)
    free = {}
    for k, (o, i) in bb.shapes.items():
        owned = set(bb.wrappers[k].owned_idx().tolist())
        free[k] = torch.tensor([j for j in range(o * i) if j not in owned][:6], dtype=torch.int32)
    clash = dict(free)
    clash[key] = torch.unique(torch.cat([free[key][1:], good.slots[0].idx[key][:1]])).to(torch.int32)
    with pytest.raises(ValueError, match="overlaps slot 0"):
        bb._install_slot(1, clash)
    assert all(w.slots[1] is None for w in bb.wrappers.values()) and bb.adapter_parameters() == []
    with pytest.raises(ValueError):
        bb._install_slot(1, {k: v.flip(0) for k, v in free.items()})  # unsorted
    params = bb._install_slot(1, free)
    with pytest.raises(RuntimeError, match="not empty"):
        bb._install_slot(1, free)
    with torch.no_grad():
        for p in params:
            p.fill_(0.25)
    bb._freeze_slot(1, {"stage": 1})

    # register_adapter without a state snapshots the live slots (the runner's _promote).
    reg = bb.register_adapter("v2")
    assert reg.rank == 2 and bb.adapter_bank["v2"] is reg and reg.slots[1].meta == {"stage": 1}
    assert _same_state(reg, bb.snapshot_adapter(name="v2"))

    # Through the real runner's _promote: active.json moves to the new generation.
    cfg = IdleSleepConfig(state_dir=tmp_path / "state", episodes_path=tmp_path / "ep.jsonl")
    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=lambda _b, _t: [], retention_eval=lambda _b: {},
        gate_tasks_by_stage={},
    )
    live = bb.snapshot_adapter(name="live")
    bb.load_adapter_state(bb.adapter_bank["v0"], activate_name="v0")
    assert runner._ensure_active_loaded() == "v0"
    bb.load_adapter_state(live, activate_name="v0")  # a tuned, not yet promoted candidate
    assert runner._promote({"why": "test"}) == "v1"
    assert runner.store.active_info()["active"] == "v1"
    on_disk = SparseDeltaBackbone.load_adapter_file(runner.store.adapter_path("v1"))
    assert isinstance(on_disk, SparseAdapterState) and _same_state(
        SparseAdapterState(slots=on_disk.slots, shapes=on_disk.shapes), SparseAdapterState(slots=live.slots, shapes=live.shapes)
    )
    # An overlap injected behind the checks fails the commit before active moves.
    w = bb.wrappers[key]
    s0 = w.slot_arrays(0)
    w.set_slots([s0, (s0[0][:2].clone(), torch.ones(2))])
    with pytest.raises(ValueError, match="overlap"):
        runner._promote({"why": "overlap"})
    assert runner.store.active_info()["active"] == "v1"
    assert not runner.store.adapter_path("v2").exists()


def test_17_check_disjoint_compares_every_pair_of_three_slots() -> None:
    """Review finding: mutation caught -- ``check_disjoint`` comparing only
    adjacent slots (slots 0 and 2 sharing an entry, slot 1 disjoint from
    both).  It is the only guard on states from disk or compose."""
    bb = _toy_backbone()
    state = _random_state(bb.shapes, 3, k=8, seed=12)
    key = sorted(bb.shapes)[-1]
    a, b, c = state.slots
    shared = int(a.idx[key][4])
    assert overlap_count(b.idx[key], torch.tensor([shared], dtype=torch.int32)) == 0
    merged = torch.unique(torch.cat([c.idx[key][1:], torch.tensor([shared], dtype=torch.int32)])).to(torch.int32)
    c_bad = SparseSlot(idx={**c.idx, key: merged}, values={**c.values, key: torch.randn(int(merged.numel()))},
                       meta=dict(c.meta))
    bad = SparseAdapterState(slots=[a, b, c_bad], shapes=state.shapes, name="bad")
    assert all(overlap_count(x.idx[k], y.idx[k]) == 0 for k in bb.shapes for x, y in ((a, b), (b, c_bad)))
    with pytest.raises(ValueError, match=rf"slots 0 and 2 overlap on {key}: 1 shared"):
        bad.check_disjoint()
    with pytest.raises(ValueError, match="slots 0 and 2 overlap"):
        bb.load_adapter_state(bad, activate_name="bad")
    assert bb.rank == 1 and bb.active_adapter_name != "bad"
    with pytest.raises(ValueError, match="slots 0 and 2 overlap"):
        bb.register_adapter("bad", bad)
    assert "bad" not in bb.adapter_bank
    # The disjoint 3-slot state passes everywhere.
    state.check_disjoint()
    bb.load_adapter_state(state, activate_name="three")
    assert bb.rank == 3 and bb.register_adapter("three", state) is not None


# ---------------------------------------------------------------------------
# 18. Save and load
# ---------------------------------------------------------------------------
def test_18_save_load_weights_only_and_dispatch(tmp_path) -> None:
    bb = _toy_backbone()
    state = _random_state(bb.shapes, 3, k=7, seed=8, empty=(1,), name="cand")
    state.metadata = {"note": "x", "n": 2}
    path = tmp_path / "sparse.pt"
    bb.save_adapter(state, path)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    assert payload["kind"] == "sparse_delta" and payload["format"] == 1 and payload["rank"] == 3
    assert payload["slots"][1] is None and payload["name"] == "cand" and payload["step"] == 3
    assert payload["shapes"] == {k: [o, i] for k, (o, i) in bb.shapes.items()}
    for s in (payload["slots"][0], payload["slots"][2]):
        assert set(s) == {"meta", "idx", "values"}
        assert all(t.dtype == torch.int32 for t in s["idx"].values())
        assert all(t.dtype == torch.float32 for t in s["values"].values())
    loaded = SparseDeltaBackbone.load_adapter_file(path)
    assert isinstance(loaded, SparseAdapterState) and _same_state(loaded, state)
    assert loaded.name == "cand" and loaded.step == 3 and loaded.metadata == {"note": "x", "n": 2}
    assert loaded.mask_digests()[1] is None and loaded.mask_digests()[0] == state.slots[0].mask_digest()
    assert loaded.n_params() == state.n_params() == 2 * sum(min(7, o * i // 3) for o, i in bb.shapes.values())
    summary = loaded.summary()
    json.dumps(summary)
    assert summary["kind"] == SPARSE_KIND and summary["slots"][1] == {"index": 1, "empty": True}
    assert summary["slots"][2]["stage"] == 2 and summary["slots"][2]["digest"] == state.slots[2].digest()
    # Digests: the values matter for digest(), not for mask_digest().
    moved = state.slots[0].clone()
    k0 = next(iter(moved.values))
    moved.values[k0] += 1.0
    assert moved.digest() != state.slots[0].digest() and moved.mask_digest() == state.slots[0].mask_digest()
    # By name from the bank.
    bb.register_adapter("cand", state)
    bb.save_adapter("cand", tmp_path / "byname.pt")
    assert _same_state(SparseDeltaBackbone.load_adapter_file(tmp_path / "byname.pt"), state)

    # A LoRA file dispatches to HybridLlmBackbone.load_adapter_file.
    lora_path = tmp_path / "lora.pt"
    lora = AdapterState(rank=1, alpha=8.0, layers={"q": (torch.ones(1, 3), torch.zeros(2, 1))})
    HybridLlmBackbone.save_adapter(None, lora, lora_path)
    got = SparseDeltaBackbone.load_adapter_file(lora_path)
    assert isinstance(got, AdapterState) and got.rank == 1 and torch.equal(got.layers["q"][0], torch.ones(1, 3))
    # Another mechanism's file is refused by kind.
    other = tmp_path / "cart.pt"
    torch.save({"kind": "kv_cartridge", "format_version": 1, "slots": []}, str(other))
    with pytest.raises(ValueError, match="kind='kv_cartridge'"):
        SparseDeltaBackbone.load_adapter_file(other)
    with pytest.raises(ValueError):
        SparseAdapterState.from_payload({**payload, "format": 2})
    # Malformed slots are refused on construction.
    s = state.slots[0]
    with pytest.raises(ValueError):
        SparseSlot(idx={k: v.flip(0) for k, v in s.idx.items()}, values=s.values)
    with pytest.raises(ValueError):
        SparseSlot(idx={k: v.long() for k, v in s.idx.items()}, values=s.values)
    with pytest.raises(ValueError):
        SparseSlot(idx=s.idx, values=s.values, meta={"bad": object()})
    with pytest.raises(ValueError):
        SparseAdapterState(slots=[s], shapes={k: (1, 1) for k in s.idx})


# ---------------------------------------------------------------------------
# 19. Budget
# ---------------------------------------------------------------------------
def _meta_model(model_id: str):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg), cfg


def test_19_budget_formula_and_clipping() -> None:
    cfg = SparseConfig()
    table = {  # (in, out): (k_m, column cap) from design 1.1
        (3584, 3584): (28672, 32),
        (3584, 512): (16384, 19),
        (3584, 18944): (90112, 101),
        (18944, 3584): (90112, 20),
    }
    for (in_f, out_f), (k, cap) in table.items():
        assert cfg.budget(in_f, out_f) == k
        assert cfg.column_cap(k, in_f) == cap
    # Clipping to the unowned entries (never negative).
    assert cfg.budget(3, 4) == 12 and cfg.budget(3, 4, n_owned=5) == 7 and cfg.budget(3, 4, n_owned=12) == 0
    with pytest.raises(ValueError):
        cfg.budget(3, 4, n_owned=13)
    # Exact rational arithmetic with round-half-even.
    half = SparseConfig(budget_rank=1, budget_scale=0.5)
    assert half.budget(2, 3) == 2 and half.budget(3, 4) == 4 and half.budget(5, 5) == 5
    assert SparseConfig(budget_rank=8, budget_scale=1.5).budget(100, 60) == 1920
    # Caps: 0 = uncapped, and random is never capped.
    assert SparseConfig(col_cap=0.0).column_cap(100, 10) == 0
    assert SparseConfig(select="random").column_cap(100, 10) == 0
    assert SparseConfig(col_cap=1.0).column_cap(25, 10) == 3


@pytest.mark.skipif(not _cached(MODEL_7B, ("config.json",)), reason=f"{MODEL_7B} config not cached")
def test_19_real_7b_shapes_give_lora_r4_parameter_count() -> None:
    """Pure computation from the 7B config (meta device: no weights)."""
    sparse_model, mcfg = _meta_model(MODEL_7B)
    wrappers = _replace_with_sparse_wrappers(sparse_model, target_names=set(TARGETS))
    shapes = {k: (w.out_features, w.in_features) for k, w in wrappers.items()}
    assert len(shapes) == 7 * int(mcfg.num_hidden_layers) == 196
    cfg = SparseConfig()
    total = sum(cfg.slot_budget(shapes).values())
    assert total == 10_092_544
    assert cfg.budget_by_type(shapes) == {
        "q_proj": 28672, "k_proj": 16384, "v_proj": 16384, "o_proj": 28672,
        "gate_proj": 90112, "up_proj": 90112, "down_proj": 90112,
    }
    # The same wrapper keys, in the same order, as the LoRA traversal; and
    # the same count as LoRA r4's parameters.
    lora_model, _ = _meta_model(MODEL_7B)
    lora = _replace_with_lora_wrappers(
        lora_model, target_names=set(TARGETS), adapter_dtype=torch.float32, rank=4, alpha=8.0, dropout=0.0,
    )
    assert list(lora) == list(wrappers)
    assert sum(w.n_params for w in lora.values()) == total
    assert {sd.input_group(k) for k in shapes} == {"attn_in", "o_in", "mlp_in", "down_in"}


@pytest.mark.skipif(not _cached(MODEL_ID, ("config.json",)), reason=f"{MODEL_ID} config not cached")
def test_wrapper_keys_match_lora_on_the_0p5b() -> None:
    sparse_model, _ = _meta_model(MODEL_ID)
    lora_model, _ = _meta_model(MODEL_ID)
    s = _replace_with_sparse_wrappers(sparse_model, target_names=set(TARGETS))
    lo = _replace_with_lora_wrappers(
        lora_model, target_names=set(TARGETS), adapter_dtype=torch.float32, rank=1, alpha=8.0, dropout=0.0,
    )
    assert list(s) == list(lo)
    assert all((s[k].in_features, s[k].out_features) == (lo[k].in_features, lo[k].out_features) for k in s)
    assert all(s[k].layer_name == k and s[k].rank == 1 and s[k].n_params == 0 for k in s)
    assert len({id(w.runtime) for w in s.values()}) == 1  # one shared runtime


# ---------------------------------------------------------------------------
# Capture hook (plumbing only; test 20 proper is the selector's)
# ---------------------------------------------------------------------------
def test_capture_records_x_and_g_on_base_and_dense_paths() -> None:
    bb = _toy_backbone()
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    labels = ids.clone()
    labels[:, :2] = -100
    for state in (None, _random_state(bb.shapes, 1, k=10, seed=5)):
        if state is not None:
            bb.load_adapter_state(state)
        store: dict[str, list] = {}
        bb._runtime.capture = lambda key, x, g: store.setdefault(key, []).append((x, g))
        bb.model.train()
        loss = bb.model(input_ids=ids, labels=labels).loss
        loss.backward()
        bb._runtime.capture = None
        bb.model.eval()
        assert sorted(store) == sorted(bb.wrappers) and all(len(v) == 1 for v in store.values())
        # Reference: autograd gradient of a dense delta parameter on each linear.
        deltas = {k: torch.zeros(w.out_features, w.in_features, requires_grad=True) for k, w in bb.wrappers.items()}
        hooks = [
            w.register_forward_hook(lambda m, inp, out, d=deltas[k]: out + F.linear(inp[0], d))
            for k, w in bb.wrappers.items()
        ]
        try:
            bb.model(input_ids=ids, labels=labels).loss.backward()
        finally:
            for h in hooks:
                h.remove()
        for k in bb.wrappers:
            (x, g), = store[k]
            G = g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1])
            assert torch.allclose(G, deltas[k].grad, rtol=1e-5, atol=1e-7), k
    # capture_keys filters wrappers; no grad -> no capture.
    store2: dict[str, list] = {}
    first = sorted(bb.wrappers)[0]
    bb._runtime.capture = lambda key, x, g: store2.setdefault(key, []).append(1)
    bb._runtime.capture_keys = {first}
    bb.model(input_ids=ids, labels=labels).loss.backward()
    with torch.no_grad():
        bb.model(input_ids=ids)
    bb._runtime.capture = None
    bb._runtime.capture_keys = None
    assert list(store2) == [first] and store2[first] == [1]


# ---------------------------------------------------------------------------
# Real 0.5B: v0 parity (test 10 above), dense vs gather on a real model
# ---------------------------------------------------------------------------
def _cfg() -> HybridBackboneConfig:
    return HybridBackboneConfig(
        model_id=MODEL_ID, load_in_4bit=False, compute_dtype="float32", device="cpu",
        local_files_only=True, adapter_rank=1, max_seq_len=1024, gradient_checkpointing=True,
        repetition_penalty=1.0,
    )


@pytest.fixture(scope="module")
def real():
    if not _cached(MODEL_ID):
        pytest.skip(f"{MODEL_ID} is not in the local HF cache")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    cfg = _cfg()
    bb = SparseDeltaBackbone.load(cfg, SparseConfig(delta_dtype="float32"))
    plain, _tok = HybridLlmBackbone._load_base_model(cfg)
    users = [
        ("Write `add(a, b)` returning the sum of two numbers.", "```python\ndef add(a, b):\n    return a + b\n```"),
        ("Write `neg(x)` returning minus x.", "```python\ndef neg(x):\n    return -x\n```"),
    ]
    pairs = [(bb.format_prompt(u), c + bb.tokenizer.eos_token) for u, c in users]
    state2 = _random_state(bb.shapes, 2, k=64, seed=12, scale=0.05, name="two")
    return SimpleNamespace(cfg=cfg, bb=bb, plain=plain, pairs=pairs, state2=state2)


@pytest.mark.skipif(not _cached(MODEL_ID), reason=f"{MODEL_ID} is not in the local HF cache")
def test_real_model_load_dense_vs_gather_and_routed_rows(real) -> None:
    bb = real.bb
    assert bb.model.config.use_cache is False and not bb.model.training
    assert list(bb.wrappers) == [k for k in bb.wrappers if k.rsplit(".", 1)[-1] in TARGETS]
    assert not any(p.requires_grad for p in bb.model.parameters())
    bb.load_adapter_state(real.state2, activate_name="two")
    assert bb.rank == 2 and bb.n_adapter_params() == real.state2.n_params()
    tok = bb.tokenizer
    prompts = [p for p, _c in real.pairs]
    # Greedy decode: the prefill is the dense path, each new token the gather
    # path; the teacher-forced full sequence (dense) gives the same logits.
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts[:1], return_tensors="pt", padding=True, add_special_tokens=False)
    finally:
        tok.padding_side = old
    bb._runtime.trace = []
    with torch.no_grad():
        out = bb.model.generate(
            **enc, max_new_tokens=5, do_sample=False, output_scores=True, return_dict_in_generate=True,
            pad_token_id=int(tok.pad_token_id), eos_token_id=int(tok.eos_token_id), use_cache=True,
            repetition_penalty=1.0,
        )
        paths = {p for _k, p, _s in bb._runtime.trace}
        assert paths == {"dense", "gather"}
        bb._runtime.trace = None
        seq = out.sequences
        full = bb.model(input_ids=seq, attention_mask=torch.ones_like(seq)).logits
    width = enc["input_ids"].shape[1]
    steps = torch.stack(out.scores, dim=1)[0]
    tf = full[0, width - 1:seq.shape[1] - 1]
    assert float((steps - tf).abs().max()) < 1e-3
    # Routed mixed rows equal each row run alone under its fixed mask.
    masks = {prompts[0]: [1.0, 0.0], prompts[1]: [0.0, 1.0]}
    bb.rank_mask_fn = lambda p: masks[p]
    try:
        batch = bb.collate_pairs(real.pairs)
        with torch.no_grad():
            with bb.routed(prompts):
                mixed = bb.model(**batch).logits
            for r, mask in enumerate(([1.0, 0.0], [0.0, 1.0])):
                with bb.fixed_rank_mask(mask):
                    alone = bb.model(**batch).logits[r]
                keep = batch["attention_mask"][r].bool()
                assert float((mixed[r][keep] - alone[keep]).abs().max()) < 1e-3
    finally:
        bb.rank_mask_fn = None
    bb.load_adapter_state(bb.adapter_bank["v0"], activate_name="v0")
