"""Per-stage disjoint sparse weight deltas behind the stage runner (step 3).

A sparse *slot* is, per wrapped linear (``W`` of shape ``[out, in]``), a set of
flat entry indices ``r * in + c`` (int32, sorted, unique) and their fp32 values.
The deployed weight is ``W + sum_s scatter(slot_s)``; the slots of one state
are pairwise disjoint, so every entry is touched by at most one slot.
``SparseDeltaBackbone`` plugs slots into the existing runner by reading one
rank component as one slot (``--isolation-rank 1``, ``--adapter-rank 1``): v0
is one empty slot, ``grow_rank(1)`` appends an empty slot, and the runner's
rank masks (``fixed_rank_mask`` / ``routed``) switch slots on and off.

Mechanics (plan: .claude/v07b_wip/step3_design_review.md section 3.1, which
overrides step3_design.md section 1.3):

* ``SparseDeltaLinearWrapper.forward`` resolves the active slots of each batch
  row from host-side state only (``_SparseRuntime.rows`` and the wrapper's
  ``nonempty`` list); it never reads a device mask and ``rank_mask`` stays
  None.  With no active slot on any row it returns ``base(x)`` unchanged, bit
  for bit (v0 is the plain model).  The same slot set on every row with
  ``seq > 1`` (or grad enabled) takes the dense path: ``_SparseDeltaFn``
  builds ``dW`` in ``delta_dtype`` by ``index_copy_`` and returns
  ``F.linear(x, dW)`` cast back to ``x.dtype`` *inside* the Function, so its
  backward receives the exact (bf16) output gradient.  Otherwise (decode
  steps, routed mixed rows) the gather path runs under no_grad with one of the
  deterministic kernels ``csr`` / ``segment`` / ``ell`` (``index_add`` is
  reachable only through a private wrapper argument, for tests), chunked over
  x rows to ``gather_chunk_mb``.  ``ell`` is a *sliced* ELL (long output rows
  are cut into slices, ``_ell_width``): the selector caps entries per column
  only, so a plain ``[out, longest row]`` ELL could reach ``out * in``
  entries (0.8 GB per 7B gate/up structure).  ``gather_error`` checks a
  kernel against an fp64 CPU dense reference (the GPU smoke runs it per
  kernel before choosing one).
* Only int32 indices and fp32 values are kept per slot on the device (8
  bytes per entry); kernels widen the indices to int64 on the fly.
* Mask precedence (per forward): ``fixed_rank_mask`` > routed rows > default
  (every non-empty slot on), exactly as for LoRA; ``route_masks`` and
  ``routed`` are inherited.
* Disjointness is enforced at install (``_install_slot``), commit
  (``register_adapter``), load (``load_adapter_state``) and in
  ``SparseAdapterState.check_disjoint``.

* ``SparseMaskSelector`` picks a slot's support (``grad`` / ``contrast`` /
  ``fisher`` / ``random``) from an exact train-mode (X, g) capture and a
  streamed, column-capped top-k per matrix that excludes every owned entry;
  ``SparseDeltaBackbone._tune`` selects, installs a zero slot and trains it
  with LoRA ``_tune``'s draws, in the order of plan 3.1.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import re
import time
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from nme.hybrid_backbone import (
    HybridBackboneConfig,
    HybridLlmBackbone,
    _is_quantized_linear,
)

SPARSE_KIND = "sparse_delta"
SPARSE_FORMAT = 1
SPARSE_SELECTS = ("contrast", "grad", "fisher", "random")
SPARSE_DECODES = ("csr", "segment", "ell")
# Test-only kernel (non-deterministic on GPU: atomics).  Never a config or CLI
# value; a wrapper accepts it only with ``_allow_index_add=True``.
_TEST_ONLY_DECODES = ("index_add",)
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}
SPARSE_DELTA_DTYPES = tuple(_DTYPES)
# float64: CPU tests of the exact capture only.
SPARSE_STORE_DTYPES = ("bfloat16", "float16", "float32", "float64")
_MB = 1 << 20
_INT32_LIMIT = 1 << 31
# Every _WSlot gets a fresh version (install, freeze, load): merged-kernel
# cache keys (slot index, version) can never be reused by a later slot.
_VERSIONS = itertools.count(1)
# Module type -> input group (the selector stores X once per (layer, group):
# q/k/v share the normed hidden states, gate/up share the MLP input).
INPUT_GROUPS = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "down_in",
}


def module_type(key: str) -> str:
    """``model.layers.3.mlp.down_proj`` -> ``down_proj``."""
    return str(key).rsplit(".", 1)[-1]


def input_group(key: str) -> str:
    """The input group of a wrapper key (``attn_in``, ``o_in``, ``mlp_in``,
    ``down_in``); unknown module types are their own group."""
    t = module_type(key)
    return INPUT_GROUPS.get(t, t)


def _dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown dtype {name!r}; expected one of {SPARSE_DELTA_DTYPES}") from exc


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """fp32 for half/bf16/fp32 inputs, fp64 for fp64 (gradcheck)."""
    return torch.promote_types(dtype, torch.float32)


def _int_field(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"sparse {name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"sparse {name} must be >= {minimum}, got {value}")
    return int(value)


def _float_field(name: str, value: Any, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"sparse {name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"sparse {name} must be finite, got {value!r}")
    if positive and not v > 0.0:
        raise ValueError(f"sparse {name} must be > 0, got {value!r}")
    if nonneg and not v >= 0.0:
        raise ValueError(f"sparse {name} must be >= 0, got {value!r}")
    return v


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SparseConfig:
    """How sparse slots are selected, trained and decoded.

    ``budget_rank`` / ``budget_scale``: per wrapped matrix
    ``k_m = round(budget_scale * budget_rank * (in + out))`` (exact rational
    arithmetic, round-half-even), clipped to the unowned entries -- LoRA r4's
    parameter count at the defaults.  ``col_cap``: at most
    ``ceil(col_cap * k_m / in)`` entries per input column (0 = uncapped;
    ``random`` is never capped).  ``delta_dtype``: the dense-path delta GEMM
    (``float16`` = the bnb compute dtype on the GPU; CPU tests use float32 or
    float64).  ``decode``: the gather kernel (decode steps, routed mixed rows).
    ``sddmm_chunk_mb`` bounds the value-gradient gather (T * E * 8 bytes) and
    ``gather_chunk_mb`` the per-x-row-chunk working set of the gather path.
    ``pool_factor`` / ``pool_doublings``: the selector's streamed pool starts
    at ``pool_factor * k_m`` entries and doubles at most ``pool_doublings``
    times before a short (column-capped) selection raises; 4 doublings is a
    pool of ``64 * k_m`` (5.8M entries for a 7B gate/up).  On the real 0.5B
    the grad and fisher selectors needed up to 2 doublings on down_proj (the
    review's probe p4b), so 2 left no margin.
    The other fields are the selector's (design 3.x).
    """

    select: str = "contrast"
    budget_rank: int = 4
    budget_scale: float = 1.0
    col_cap: float = 4.0
    pool_factor: int = 4
    pool_doublings: int = 4
    contrast_eps: float = 0.05
    row_chunk: int = 2048
    sddmm_chunk_mb: float = 64.0
    gather_chunk_mb: float = 64.0
    store_dtype: str = "bfloat16"
    host_store_gb: float = 24.0
    delta_dtype: str = "float16"
    decode: str = "csr"
    random_seed_offset: int = 7919

    def __post_init__(self) -> None:
        if self.select not in SPARSE_SELECTS:
            raise ValueError(f"unknown sparse select {self.select!r}; expected one of {SPARSE_SELECTS}")
        if self.decode not in SPARSE_DECODES:
            extra = (
                " (index_add is non-deterministic on GPU and test-only)"
                if self.decode in _TEST_ONLY_DECODES else ""
            )
            raise ValueError(
                f"unknown sparse decode {self.decode!r}; expected one of {SPARSE_DECODES}{extra}"
            )
        if self.delta_dtype not in SPARSE_DELTA_DTYPES:
            raise ValueError(
                f"unknown sparse delta_dtype {self.delta_dtype!r}; expected one of {SPARSE_DELTA_DTYPES}"
            )
        if self.store_dtype not in SPARSE_STORE_DTYPES:
            raise ValueError(
                f"unknown sparse store_dtype {self.store_dtype!r}; expected one of {SPARSE_STORE_DTYPES}"
            )
        _int_field("budget_rank", self.budget_rank, minimum=1)
        _int_field("pool_factor", self.pool_factor, minimum=1)
        _int_field("pool_doublings", self.pool_doublings, minimum=0)
        _int_field("row_chunk", self.row_chunk, minimum=1)
        _int_field("random_seed_offset", self.random_seed_offset)
        _float_field("budget_scale", self.budget_scale, positive=True)
        _float_field("col_cap", self.col_cap, nonneg=True)
        _float_field("contrast_eps", self.contrast_eps, positive=True)
        _float_field("sddmm_chunk_mb", self.sddmm_chunk_mb, positive=True)
        _float_field("gather_chunk_mb", self.gather_chunk_mb, positive=True)
        _float_field("host_store_gb", self.host_store_gb, positive=True)

    def to_dict(self) -> dict[str, Any]:
        """JSON-native settings (every field)."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = v if isinstance(v, (str, int)) and not isinstance(v, bool) else float(v)
        return out

    def budget(self, in_features: int, out_features: int, n_owned: int = 0) -> int:
        """``k_m = round(budget_scale * budget_rank * (in + out))`` clipped to
        the ``in * out - n_owned`` unowned entries (never negative)."""
        in_f, out_f, owned = int(in_features), int(out_features), int(n_owned)
        if in_f <= 0 or out_f <= 0:
            raise ValueError(f"sparse budget needs positive shapes, got in={in_f} out={out_f}")
        if not 0 <= owned <= in_f * out_f:
            raise ValueError(f"owned count {owned} outside [0, {in_f * out_f}]")
        k = round(Fraction(self.budget_scale) * int(self.budget_rank) * (in_f + out_f))
        return int(max(0, min(int(k), in_f * out_f - owned)))

    def column_cap(self, k: int, in_features: int) -> int:
        """Most entries per input column, ``ceil(col_cap * k / in)``; 0 = no cap
        (``col_cap == 0`` or the ``random`` selector)."""
        if float(self.col_cap) == 0.0 or self.select == "random":
            return 0
        return int(math.ceil(Fraction(self.col_cap) * int(k) / int(in_features)))

    def slot_budget(self, shapes: Mapping[str, tuple[int, int]]) -> dict[str, int]:
        """``{key: k_m}`` for ``{key: (out, in)}`` (nothing owned)."""
        return {key: self.budget(int(s[1]), int(s[0])) for key, s in shapes.items()}

    def budget_by_type(self, shapes: Mapping[str, tuple[int, int]]) -> dict[str, int]:
        """``{module_type: k_m}``; raises if one type has two shapes."""
        out: dict[str, int] = {}
        for key, k in self.slot_budget(shapes).items():
            t = module_type(key)
            if t in out and out[t] != k:
                raise ValueError(f"module type {t} has two budgets ({out[t]} and {k})")
            out[t] = k
        return out


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def overlap_count(a: torch.Tensor, b: torch.Tensor) -> int:
    """|a ∩ b| for sorted, unique 1-D integer tensors (a sorted merge via
    ``searchsorted``; any device)."""
    if a.numel() == 0 or b.numel() == 0:
        return 0
    big, small = (a, b) if a.numel() >= b.numel() else (b, a)
    big = big.to(torch.int64)
    small = small.to(device=big.device, dtype=torch.int64)
    pos = torch.searchsorted(big, small).clamp_(max=big.numel() - 1)
    return int((big[pos] == small).sum())


def _check_sorted_unique(idx: torch.Tensor, what: str) -> None:
    if idx.dim() != 1:
        raise ValueError(f"{what}: indices must be 1-D, got shape {tuple(idx.shape)}")
    if idx.numel() == 0:
        return
    if int(idx[0]) < 0:
        raise ValueError(f"{what}: negative index {int(idx[0])}")
    if idx.numel() > 1 and not bool((idx[1:] > idx[:-1]).all()):
        raise ValueError(f"{what}: indices must be sorted and unique")


def _json_native(meta: Any, what: str) -> None:
    try:
        json.dumps(meta, allow_nan=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be JSON-native: {exc}") from exc


def _cpu_copy(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # copy=True: ``.cpu()`` / ``.to(cpu)`` alias a CPU tensor of the same dtype.
    return t.detach().to(device="cpu", dtype=dtype, copy=True).contiguous()


@dataclass
class SparseSlot:
    """One stage's sparse delta: per wrapper key, sorted unique int32 flat
    indices ``r * in + c`` and their fp32 values (CPU tensors), plus a
    JSON-native ``meta`` (stage, select, seed, lr, steps, budget, mask_digest)."""

    idx: dict[str, torch.Tensor]
    values: dict[str, torch.Tensor]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.idx) != set(self.values):
            raise ValueError("sparse slot idx and values must have the same keys")
        for key, idx in self.idx.items():
            vals = self.values[key]
            if idx.dtype != torch.int32:
                raise ValueError(f"sparse slot {key}: idx must be int32, got {idx.dtype}")
            if vals.dtype != torch.float32:
                raise ValueError(f"sparse slot {key}: values must be float32, got {vals.dtype}")
            if vals.dim() != 1 or vals.numel() != idx.numel():
                raise ValueError(
                    f"sparse slot {key}: {idx.numel()} indices but values of shape {tuple(vals.shape)}"
                )
            _check_sorted_unique(idx, f"sparse slot {key}")
        if not isinstance(self.meta, dict):
            raise ValueError("sparse slot meta must be a dict")
        _json_native(self.meta, "sparse slot meta")

    def n_values(self) -> int:
        return int(sum(int(v.numel()) for v in self.values.values()))

    def clone(self) -> "SparseSlot":
        """Deep copy on the CPU; never shares storage with ``self``."""
        return SparseSlot(
            idx={k: _cpu_copy(v, torch.int32) for k, v in self.idx.items()},
            values={k: _cpu_copy(v, torch.float32) for k, v in self.values.items()},
            meta=copy.deepcopy(self.meta),
        )

    def digest(self) -> str:
        """sha256 over (key, idx, values) in sorted key order, 16 hex chars."""
        h = hashlib.sha256()
        for key in sorted(self.idx):
            idx = self.idx[key].detach().to("cpu", torch.int32).contiguous()
            vals = self.values[key].detach().to("cpu", torch.float32).contiguous()
            h.update(f"{key}:{idx.numel()}".encode())
            h.update(idx.numpy().tobytes())
            h.update(vals.numpy().tobytes())
        return h.hexdigest()[:16]

    def mask_digest(self) -> str:
        """sha256 over (key, idx) only: the support, not the values."""
        h = hashlib.sha256()
        for key in sorted(self.idx):
            idx = self.idx[key].detach().to("cpu", torch.int32).contiguous()
            h.update(f"{key}:{idx.numel()}".encode())
            h.update(idx.numpy().tobytes())
        return h.hexdigest()[:16]

    def to_payload(self) -> dict[str, Any]:
        return {
            "meta": copy.deepcopy(self.meta),
            "idx": {k: _cpu_copy(v, torch.int32) for k, v in self.idx.items()},
            "values": {k: _cpu_copy(v, torch.float32) for k, v in self.values.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SparseSlot":
        idx: dict[str, torch.Tensor] = {}
        for k, v in payload["idx"].items():
            t = torch.as_tensor(v)
            if t.numel() and int(t.max()) >= _INT32_LIMIT:
                raise ValueError(f"sparse slot {k}: index beyond int32")
            idx[str(k)] = t.to(torch.int32).clone()
        return cls(
            idx=idx,
            values={str(k): torch.as_tensor(v).to(torch.float32).clone() for k, v in payload["values"].items()},
            meta=dict(payload.get("meta") or {}),
        )


@dataclass
class SparseAdapterState:
    """CPU snapshot of a sparse backbone: one entry per rank component
    (``None`` = empty slot) and the wrapped shapes ``{key: (out, in)}``.
    Duck-types what the runner and driver read of ``AdapterState`` (``rank``,
    ``step``, ``name``, ``clone``, ``n_params``).  It has no ``layers``
    attribute, so ``_has_nonzero_lora_b`` is False for it."""

    slots: list[SparseSlot | None] = field(default_factory=list)
    shapes: dict[str, tuple[int, int]] = field(default_factory=dict)
    step: int = 0
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    kind = SPARSE_KIND

    def __post_init__(self) -> None:
        self.shapes = {str(k): (int(v[0]), int(v[1])) for k, v in self.shapes.items()}
        self.validate()

    def validate(self) -> None:
        """Slots cover exactly the shape keys, and every index is in range."""
        for key, (out_f, in_f) in self.shapes.items():
            if out_f <= 0 or in_f <= 0 or out_f * in_f >= _INT32_LIMIT:
                raise ValueError(f"sparse shape {key}: (out, in) = {(out_f, in_f)} not supported")
        for i, slot in enumerate(self.slots):
            if slot is None:
                continue
            if not isinstance(slot, SparseSlot):
                raise TypeError(f"sparse state slot {i} is a {type(slot).__name__}")
            if set(slot.idx) != set(self.shapes):
                missing = sorted(set(self.shapes) - set(slot.idx))[:3]
                extra = sorted(set(slot.idx) - set(self.shapes))[:3]
                raise ValueError(f"sparse slot {i} keys differ from the shapes: missing={missing} extra={extra}")
            for key, idx in slot.idx.items():
                out_f, in_f = self.shapes[key]
                if idx.numel() and int(idx[-1]) >= out_f * in_f:
                    raise ValueError(
                        f"sparse slot {i} {key}: index {int(idx[-1])} outside [0, {out_f * in_f})"
                    )

    @property
    def rank(self) -> int:
        return int(len(self.slots))

    def n_params(self) -> int:
        return int(sum(s.n_values() for s in self.slots if s is not None))

    def has_trained_weights(self) -> bool:
        return any(s is not None for s in self.slots)

    def clone(self, *, name: str | None = None) -> "SparseAdapterState":
        return SparseAdapterState(
            slots=[None if s is None else s.clone() for s in self.slots],
            shapes=dict(self.shapes),
            step=int(self.step),
            name=self.name if name is None else str(name),
            metadata=copy.deepcopy(self.metadata),
        )

    def check_disjoint(self) -> None:
        """Raise ValueError naming the key, both slots and the overlap count
        when two slots share an entry."""
        live = [(i, s) for i, s in enumerate(self.slots) if s is not None]
        for key in sorted(self.shapes):
            for a in range(len(live)):
                for b in range(a + 1, len(live)):
                    (i, si), (j, sj) = live[a], live[b]
                    n = overlap_count(si.idx[key], sj.idx[key])
                    if n:
                        raise ValueError(
                            f"sparse slots {i} and {j} overlap on {key}: {n} shared entries"
                        )

    def mask_digests(self) -> list[str | None]:
        """Per slot: the support digest (idx only), None for an empty slot."""
        return [None if s is None else s.mask_digest() for s in self.slots]

    def summary(self) -> dict[str, Any]:
        slots = []
        for i, s in enumerate(self.slots):
            if s is None:
                slots.append({"index": i, "empty": True})
                continue
            slots.append(
                {
                    "index": i,
                    "empty": False,
                    "stage": s.meta.get("stage"),
                    "select": s.meta.get("select"),
                    "n_values": int(s.n_values()),
                    "digest": s.digest(),
                    "mask_digest": s.mask_digest(),
                }
            )
        return {
            "kind": SPARSE_KIND,
            "name": str(self.name),
            "rank": int(self.rank),
            "step": int(self.step),
            "n_params": int(self.n_params()),
            "slots": slots,
        }

    def to_payload(self) -> dict[str, Any]:
        """``torch.save`` payload: dicts, lists, str, int, float, None and
        tensors only (loadable with ``weights_only=True``)."""
        return {
            "kind": SPARSE_KIND,
            "format": int(SPARSE_FORMAT),
            "rank": int(self.rank),
            "step": int(self.step),
            "name": str(self.name),
            "metadata": copy.deepcopy(self.metadata),
            "shapes": {k: [int(v[0]), int(v[1])] for k, v in self.shapes.items()},
            "slots": [None if s is None else s.to_payload() for s in self.slots],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "SparseAdapterState":
        if payload.get("kind") != SPARSE_KIND:
            raise ValueError(f"not a sparse_delta payload (kind={payload.get('kind')!r})")
        fmt = int(payload.get("format", 0))
        if fmt != SPARSE_FORMAT:
            raise ValueError(f"unsupported sparse_delta format {fmt}")
        slots = [None if s is None else SparseSlot.from_payload(s) for s in payload["slots"]]
        if int(payload.get("rank", len(slots))) != len(slots):
            raise ValueError(f"sparse payload rank {payload.get('rank')} != {len(slots)} slots")
        return cls(
            slots=slots,
            shapes={str(k): (int(v[0]), int(v[1])) for k, v in payload["shapes"].items()},
            step=int(payload.get("step", 0)),
            name=str(payload.get("name", "")),
            metadata=dict(payload.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# Autograd functions
# ---------------------------------------------------------------------------
def _build_delta(flat_idx: torch.Tensor, values, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Dense ``dW`` (flat) with the merged slot values at ``flat_idx``.  The
    indices are unique (disjoint slots), so ``index_copy_`` is deterministic."""
    dw = torch.zeros(int(numel), dtype=dtype, device=device)
    if flat_idx.numel():
        vals = torch.cat([v.detach().to(dtype) for v in values]) if len(values) > 1 else values[0].detach().to(dtype)
        dw.index_copy_(0, flat_idx, vals)
    return dw


def _sddmm_values(
    g2: torch.Tensor, x2: torch.Tensor, idx: torch.Tensor, in_features: int,
    chunk_bytes: int, acc: torch.dtype,
) -> torch.Tensor:
    """``gv[e] = sum_t g2[t, r_e] * x2[t, c_e]`` in ``acc`` for flat indices
    ``idx = r * in + c``: entry-chunked gather, multiply and sum over tokens
    (no atomics), with ``T * E * 2 * itemsize(acc) <= chunk_bytes`` per chunk
    (at least one entry)."""
    n = int(idx.numel())
    gv = torch.empty(n, dtype=acc, device=g2.device)
    if n == 0:
        return gv
    T = max(1, int(g2.shape[0]))
    per_entry = T * 2 * torch.empty((), dtype=acc).element_size()
    E = max(1, int(chunk_bytes) // per_entry)
    for e0 in range(0, n, E):
        seg = idx[e0:e0 + E]
        rows = torch.div(seg, int(in_features), rounding_mode="floor")
        cols = seg - rows * int(in_features)
        gv[e0:e0 + E] = (g2[:, rows].to(acc) * x2[:, cols].to(acc)).sum(0)
    return gv


class _SparseDeltaFn(torch.autograd.Function):
    """``y = F.linear(x, dW)`` with ``dW`` scattered from the active slots.

    forward(x, flat_idx, shape, delta_dtype, sddmm_chunk_bytes, *values):
    ``flat_idx`` is the int64 concatenation of the active slots' indices in
    slot order and ``values`` the matching per-slot value tensors.  ``dW`` is
    built in ``delta_dtype`` and ``y`` is returned **in x.dtype** (the cast is
    inside the Function, so backward receives the exact output gradient).
    Only references are saved; ``dW`` is rebuilt in backward.

    backward: ``grad_x = (gy.to(delta_dtype) @ dW).to(x.dtype)``; for each
    value tensor that requires grad (the trained slot) an entry-chunked SDDMM
    in fp32 (fp64 for fp64 inputs); None for frozen slots and the indices.
    """

    @staticmethod
    def forward(ctx, x, flat_idx, shape, delta_dtype, sddmm_chunk_bytes, *values):
        out_f, in_f = int(shape[0]), int(shape[1])
        dw = _build_delta(flat_idx, values, out_f * in_f, delta_dtype, x.device)
        y = F.linear(x.to(delta_dtype), dw.view(out_f, in_f))
        ctx.save_for_backward(x, flat_idx, *values)
        ctx.shape = (out_f, in_f)
        ctx.delta_dtype = delta_dtype
        ctx.chunk_bytes = int(sddmm_chunk_bytes)
        ctx.sizes = [int(v.numel()) for v in values]
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        x, flat_idx, *values = ctx.saved_tensors
        out_f, in_f = ctx.shape
        grad_x = None
        if ctx.needs_input_grad[0]:
            dw = _build_delta(flat_idx, values, out_f * in_f, ctx.delta_dtype, gy.device)
            grad_x = torch.matmul(gy.to(ctx.delta_dtype), dw.view(out_f, in_f)).to(x.dtype)
            del dw
        grads: list[torch.Tensor | None] = []
        start = 0
        g2 = x2 = None
        acc = _acc_dtype(x.dtype)
        for i, n in enumerate(ctx.sizes):
            if ctx.needs_input_grad[5 + i] and n > 0:
                if g2 is None:
                    g2 = gy.reshape(-1, out_f)
                    x2 = x.reshape(-1, in_f)
                gv = _sddmm_values(g2, x2, flat_idx[start:start + n], in_f, ctx.chunk_bytes, acc)
                grads.append(gv.to(values[i].dtype))
            elif ctx.needs_input_grad[5 + i]:
                grads.append(torch.zeros_like(values[i]))
            else:
                grads.append(None)
            start += n
        return (grad_x, None, None, None, None, *grads)


class _CaptureFn(torch.autograd.Function):
    """Identity on ``y`` that saves ``x`` and, in backward, calls
    ``sink(key, x, g)`` with the wrapper input and the gradient of the loss
    w.r.t. the wrapper output (detached, as they are).  ``G = g^T x`` is then
    the exact gradient w.r.t. a dense delta on that linear at its current
    value.  Under non-reentrant checkpointing the forward runs twice and the
    backward once."""

    @staticmethod
    def forward(ctx, y, x, key, sink):
        ctx.save_for_backward(x)
        ctx.key = key
        ctx.sink = sink
        return y.view_as(y)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        ctx.sink(ctx.key, x.detach(), g.detach())
        return g, None, None, None


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------
class _SparseRuntime:
    """Host-side state shared by every wrapper of one backbone.

    ``rows``: None (every non-empty slot on), a 1-D tuple of 0/1 floats (one
    slot mask for every row) or a list of such tuples (one per batch row).
    ``capture`` / ``capture_keys``: the selector's (x, g) sink and an optional
    key filter.  ``trace``: when a list, every wrapper forward appends
    ``(key, path, per_row_active_sets)`` (tests and diagnostics).  ``stats``
    counts wrapper forwards per path.
    """

    def __init__(self) -> None:
        self.rows: tuple[float, ...] | list[tuple[float, ...]] | None = None
        self.capture: Callable[[str, torch.Tensor, torch.Tensor], None] | None = None
        self.capture_keys: set[str] | None = None
        self.trace: list | None = None
        self.stats = {"base": 0, "dense": 0, "gather": 0, "gather_rows": 0}


class _WSlot:
    """One slot of one wrapper: device int32 ``idx``, ``values`` (fp32; an
    ``nn.Parameter`` only while trained) and a unique ``version``.

    Only the int32 indices live on the device (8 bytes per entry with the
    values, design 1.4's slot budget); the int64 indices the kernels need are
    widened on the fly (``idx64``): per dense-path forward (a transient the
    size of the slot) and once per cached merged structure on the gather
    path."""

    __slots__ = ("idx", "values", "version")

    def __init__(self, idx: torch.Tensor, values: torch.Tensor):
        if idx.dtype != torch.int32:
            raise ValueError(f"slot indices must be int32 on the device, got {idx.dtype}")
        self.idx = idx
        self.values = values
        self.version = next(_VERSIONS)

    @property
    def idx64(self) -> torch.Tensor:
        """A fresh int64 copy of ``idx`` (``index_copy_`` needs int64)."""
        return self.idx.to(torch.int64)

    @property
    def trainable(self) -> bool:
        return isinstance(self.values, nn.Parameter) or bool(self.values.requires_grad)

    def nbytes(self) -> int:
        """Device bytes this slot holds (its indices and values)."""
        return int(self.idx.numel() * self.idx.element_size() + self.values.numel() * self.values.element_size())

    def __len__(self) -> int:
        return int(self.idx.numel())


def _check_binary_row(row, rank: int, what: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in row)
    if len(values) != int(rank):
        raise ValueError(f"{what} has {len(values)} entries for rank {rank}")
    if any(v not in (0.0, 1.0) for v in values):
        raise ValueError(f"{what} must be 0/1 per sparse slot (a slot has no 'half on'), got {values}")
    return values


def _ell_width(counts: torch.Tensor, nnz: int, out_f: int) -> int:
    """Slice width of the sliced-ELL decode structure: the longest output row
    when rows are balanced (plain ELL, one slice per row), else
    ``max(2 * ceil(mean row), ceil(sqrt(longest row)))``.  The selector caps
    entries per *column* only, so one output row can hold up to ``in``
    entries; a plain ``[out, longest row]`` ELL is then ``out * in * 12`` bytes
    (0.8 GB for one 7B gate/up structure).  With this width the structure is
    ``O(nnz + out * sqrt(in))``: at most ``out * w + nnz`` padded entries and
    an ``[out, ceil(longest / w)]`` slice map."""
    if nnz <= 0:
        return 0
    longest = int(counts.max())
    mean_up = -(-int(nnz) // int(out_f))
    return int(min(longest, max(2 * mean_up, math.isqrt(longest - 1) + 1)))


def _sliced_ell(
    rows: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, counts: torch.Tensor,
    crow: torch.Tensor, out_f: int, acc: torch.dtype,
) -> dict[str, Any]:
    """The ``ell`` kernel's structure from row-sorted entries: every output
    row is cut into slices ("virtual rows") of at most ``width`` entries;
    ``cols`` / ``vals`` ``[V, width]`` (zero padded), ``vidx`` ``[out, slices]``
    (each row's virtual rows in order, padded with the sentinel ``V``)."""
    dev = rows.device
    nnz = int(rows.numel())
    w = _ell_width(counts, nnz, out_f)
    if w == 0:
        return {
            "cols": torch.zeros(0, 0, dtype=torch.int64, device=dev),
            "vals": torch.zeros(0, 0, dtype=acc, device=dev),
            "vidx": torch.zeros(out_f, 1, dtype=torch.int64, device=dev),
            "width": 0, "slices": 1, "virtual_rows": 0,
        }
    pos = torch.arange(nnz, device=dev) - crow[rows]          # position within the row
    n_slices = torch.div(counts + (w - 1), w, rounding_mode="floor")
    vstart = torch.zeros(out_f + 1, dtype=torch.int64, device=dev)
    vstart[1:] = torch.cumsum(n_slices, 0)
    v = int(vstart[-1])
    piece = torch.div(pos, w, rounding_mode="floor")
    vrow = vstart[rows] + piece
    lane = pos - piece * w
    ell_cols = torch.zeros(v, w, dtype=torch.int64, device=dev)
    ell_vals = torch.zeros(v, w, dtype=acc, device=dev)
    ell_cols[vrow, lane] = cols
    ell_vals[vrow, lane] = vals
    m = int(n_slices.max())
    j = torch.arange(m, device=dev)
    vidx = torch.where(
        j[None, :] < n_slices[:, None], vstart[:-1, None] + j[None, :],
        torch.full((), v, dtype=torch.int64, device=dev),
    )
    return {"cols": ell_cols, "vals": ell_vals, "vidx": vidx, "width": w, "slices": m, "virtual_rows": v}


def struct_bytes(struct: Mapping[str, Any]) -> int:
    """Bytes held by one merged decode structure (every tensor in it; a CSR
    tensor counts its crow, col and value arrays)."""
    n = 0
    for t in struct.values():
        if not isinstance(t, torch.Tensor):
            continue
        if t.layout == torch.sparse_csr:
            parts = (t.crow_indices(), t.col_indices(), t.values())
        else:
            parts = (t,)
        n += sum(int(p.numel()) * p.element_size() for p in parts)
    return int(n)


class SparseDeltaLinearWrapper(nn.Module):
    """Linear + per-stage disjoint sparse deltas: ``y = base(x) + x dW^T``.

    The same base freezing and ``in_features`` / ``out_features`` contract as
    ``LoraLinearWrapper``; ``rank = len(slots)``.  Slot masks come from the
    shared host-side ``_SparseRuntime`` (see ``forward``); ``rank_mask`` exists
    for interface parity and is never read.
    """

    def __init__(
        self,
        base: nn.Module,
        layer_name: str,
        *,
        rank: int = 1,
        delta_dtype: str = "float16",
        decode: str = "csr",
        sddmm_chunk_mb: float = 64.0,
        gather_chunk_mb: float = 64.0,
        runtime: _SparseRuntime | None = None,
        _allow_index_add: bool = False,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise TypeError("base must expose in_features/out_features")
        self.layer_name = str(layer_name)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        if self.in_features * self.out_features >= _INT32_LIMIT:
            raise ValueError(f"{self.layer_name}: in*out >= 2**31 does not fit int32 flat indices")
        if int(rank) < 0:
            raise ValueError(f"{self.layer_name}: rank must be >= 0")
        self.runtime = runtime if runtime is not None else _SparseRuntime()
        self.slots: list[_WSlot | None] = [None] * int(rank)
        self.nonempty: list[bool] = [False] * int(rank)
        self._cache: OrderedDict = OrderedDict()
        self._decode = "csr"
        self.configure(
            delta_dtype=delta_dtype, decode=decode, sddmm_chunk_mb=sddmm_chunk_mb,
            gather_chunk_mb=gather_chunk_mb, _allow_index_add=_allow_index_add,
        )
        # Interface parity with LoraLinearWrapper; never read (masks are host-side).
        self.rank_mask = None

    # -- configuration ------------------------------------------------------
    def configure(
        self, *, delta_dtype: str, decode: str, sddmm_chunk_mb: float, gather_chunk_mb: float,
        _allow_index_add: bool = False,
    ) -> None:
        allowed = SPARSE_DECODES + (_TEST_ONLY_DECODES if _allow_index_add else ())
        if decode not in allowed:
            raise ValueError(f"{self.layer_name}: decode {decode!r} not in {allowed}")
        self.delta_dtype = _dtype(delta_dtype)
        self._decode = str(decode)
        self.sddmm_chunk_bytes = max(1, int(_float_field("sddmm_chunk_mb", sddmm_chunk_mb, positive=True) * _MB))
        self.gather_chunk_bytes = max(1, int(_float_field("gather_chunk_mb", gather_chunk_mb, positive=True) * _MB))
        self._cache.clear()

    @property
    def decode(self) -> str:
        return self._decode

    @property
    def rank(self) -> int:
        return int(len(self.slots))

    @property
    def device(self) -> torch.device:
        weight = getattr(self.base, "weight", None)
        return weight.device if weight is not None else torch.device("cpu")

    @property
    def n_params(self) -> int:
        return int(sum(len(s) for s in self.slots if s is not None))

    # -- slot management ------------------------------------------------------
    def _changed(self) -> None:
        self.nonempty = [s is not None and len(s) > 0 for s in self.slots]
        self._cache.clear()

    def set_slots(self, entries: list[tuple[torch.Tensor, torch.Tensor] | None]) -> None:
        """Replace every slot with device copies of ``(idx int32, values
        fp32)`` (None or zero entries = empty); fresh versions."""
        dev = self.device
        n_total = self.in_features * self.out_features
        new: list[_WSlot | None] = []
        for entry in entries:
            if entry is None or int(entry[0].numel()) == 0:
                new.append(None)
                continue
            idx, vals = entry
            if idx.numel() != vals.numel():
                raise ValueError(f"{self.layer_name}: {idx.numel()} indices, {vals.numel()} values")
            _check_sorted_unique(idx, self.layer_name)
            if int(idx[-1]) >= n_total:
                raise ValueError(f"{self.layer_name}: index outside [0, {n_total})")
            new.append(
                _WSlot(
                    idx.detach().to(device=dev, dtype=torch.int32, copy=True),
                    vals.detach().to(device=dev, dtype=torch.float32, copy=True),
                )
            )
        self.slots = new
        self._changed()

    def append_slot(self) -> None:
        self.slots.append(None)
        self._changed()

    def install_slot(self, index: int, idx: torch.Tensor, *, trainable: bool = True) -> nn.Parameter | None:
        """Put a zero-valued slot with support ``idx`` (sorted unique) at the
        empty position ``index``; with ``trainable`` its values are an fp32
        ``nn.Parameter`` (returned).  No disjointness check here (the backbone's
        ``_install_slot`` checks every wrapper first)."""
        i = int(index)
        if self.slots[i] is not None:
            raise RuntimeError(f"{self.layer_name}: slot {i} is not empty")
        if int(idx.numel()) == 0:
            return None
        dev = self.device
        idx_d = idx.detach().to(device=dev, dtype=torch.int32, copy=True)
        zeros = torch.zeros(int(idx_d.numel()), dtype=torch.float32, device=dev)
        values = nn.Parameter(zeros) if trainable else zeros
        self.slots[i] = _WSlot(idx_d, values)
        self._changed()
        return values if trainable else None

    def freeze_slot(self, index: int) -> None:
        """Trained values -> a plain (detached, copied) tensor; new version."""
        s = self.slots[int(index)]
        if s is None:
            return
        self.slots[int(index)] = _WSlot(s.idx, s.values.detach().clone())
        self._changed()

    def clear_slot(self, index: int) -> None:
        self.slots[int(index)] = None
        self._changed()

    def slot_arrays(self, index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """CPU copies ``(idx int32, values fp32)`` of one slot (None if empty)."""
        s = self.slots[int(index)]
        if s is None:
            return None
        return _cpu_copy(s.idx, torch.int32), _cpu_copy(s.values, torch.float32)

    def owned_idx(self) -> torch.Tensor:
        """Sorted int64 union of every slot's indices (device)."""
        parts = [s.idx.to(torch.int64) for s in self.slots if s is not None]
        if not parts:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return torch.sort(torch.cat(parts)).values

    # -- forward ------------------------------------------------------------
    def active_sets(self, batch_size: int) -> list[tuple[int, ...]]:
        """Per batch row, the slots that act: on in the runtime rows and
        non-empty in this wrapper.  Host-side only."""
        rows = self.runtime.rows
        rank = self.rank
        b = int(batch_size)
        if rows is None:
            on = tuple(i for i in range(rank) if self.nonempty[i])
            return [on] * b
        if isinstance(rows, tuple):
            if len(rows) != rank:
                raise RuntimeError(
                    f"{self.layer_name}: rank mask has {len(rows)} entries for rank {rank}"
                )
            on = tuple(i for i in range(rank) if rows[i] != 0.0 and self.nonempty[i])
            return [on] * b
        if len(rows) != b:
            raise RuntimeError(
                f"{self.layer_name}: per-row rank mask for {len(rows)} rows, batch has {b}"
            )
        out = []
        for row in rows:
            if len(row) != rank:
                raise RuntimeError(
                    f"{self.layer_name}: rank mask has {len(row)} entries for rank {rank}"
                )
            out.append(tuple(i for i in range(rank) if row[i] != 0.0 and self.nonempty[i]))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if isinstance(base_out, tuple):
            base_out = base_out[0]
        rt = self.runtime
        batch = int(x.shape[0]) if x.dim() >= 2 else 1
        seq = int(x.shape[-2]) if x.dim() >= 3 else 1
        sets = self.active_sets(batch)
        if not any(sets):
            # No slot acts on any row: the base output itself, bit for bit.
            rt.stats["base"] += 1
            if rt.trace is not None:
                rt.trace.append((self.layer_name, "base", sets))
            out = base_out
        else:
            uniform = all(s == sets[0] for s in sets)
            grad = torch.is_grad_enabled()
            if uniform and (seq > 1 or grad):
                rt.stats["dense"] += 1
                if rt.trace is not None:
                    rt.trace.append((self.layer_name, "dense", sets))
                delta = self._dense(x, sets[0])
            else:
                if grad:
                    raise RuntimeError(
                        f"{self.layer_name}: per-row slot masks are inference-only "
                        "(run under torch.no_grad)"
                    )
                rt.stats["gather"] += 1
                rt.stats["gather_rows"] += int(x.numel() // max(1, self.in_features))
                if rt.trace is not None:
                    rt.trace.append((self.layer_name, "gather", sets))
                delta = self._gather(x, sets)
            out = base_out + (delta if delta.dtype == base_out.dtype else delta.to(base_out.dtype))
        if (
            rt.capture is not None
            and torch.is_grad_enabled()
            and (rt.capture_keys is None or self.layer_name in rt.capture_keys)
        ):
            out = _CaptureFn.apply(out, x, self.layer_name, rt.capture)
        return out

    def _dense(self, x: torch.Tensor, active: tuple[int, ...]) -> torch.Tensor:
        slots = [self.slots[i] for i in active]
        # int64 for index_copy_, widened here (a transient the size of the
        # active slots; only int32 indices are kept on the device).
        flat_idx = (
            slots[0].idx.to(torch.int64) if len(slots) == 1
            else torch.cat([s.idx.to(torch.int64) for s in slots])
        )
        return _SparseDeltaFn.apply(
            x, flat_idx, (self.out_features, self.in_features), self.delta_dtype,
            self.sddmm_chunk_bytes, *[s.values for s in slots],
        )

    # -- gather path ----------------------------------------------------------
    def _merged(self, active: tuple[int, ...], acc: torch.dtype) -> dict[str, Any]:
        """Merged kernel structure for one active-slot tuple, cached by
        (decode, (slot, version) pairs, dtype); at most 2 entries."""
        key = (self._decode, tuple((i, self.slots[i].version) for i in active), acc)
        # A slot being trained changes its values without a version bump:
        # never cache (or reuse) a structure built from it.
        cacheable = not any(self.slots[i].trainable for i in active)
        hit = self._cache.get(key) if cacheable else None
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        out_f, in_f = self.out_features, self.in_features
        with torch.no_grad():
            slots = [self.slots[i] for i in active]
            idx = torch.cat([s.idx64 for s in slots])
            vals = torch.cat([s.values.detach().to(acc) for s in slots])
            if len(slots) > 1:
                order = torch.sort(idx, stable=True).indices
                idx, vals = idx[order], vals[order]
            rows = torch.div(idx, in_f, rounding_mode="floor")
            cols = idx - rows * in_f
            counts = torch.bincount(rows, minlength=out_f)
            crow = torch.zeros(out_f + 1, dtype=torch.int64, device=idx.device)
            crow[1:] = torch.cumsum(counts, 0)
            nnz = int(idx.numel())
            struct: dict[str, Any] = {"kind": self._decode, "nnz": nnz, "out_f": out_f}
            if self._decode == "csr":
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*[Ss]parse CSR tensor support is in beta.*")
                    struct["csr"] = torch.sparse_csr_tensor(crow, cols, vals, size=(out_f, in_f))
            elif self._decode == "segment":
                struct.update(cols=cols, vals=vals, lengths=counts)
            elif self._decode == "ell":
                struct.update(_sliced_ell(rows, cols, vals, counts, crow, out_f, acc))
            else:  # index_add (tests only)
                struct.update(rows=rows, cols=cols, vals=vals)
        if cacheable:
            self._cache[key] = struct
            while len(self._cache) > 2:
                self._cache.popitem(last=False)
        return struct

    def cache_bytes(self) -> int:
        """Bytes held by the cached merged structures (at most 2)."""
        return int(sum(struct_bytes(s) for s in self._cache.values()))

    def _row_bytes(self, struct: dict[str, Any], itemsize: int) -> int:
        out_f, in_f, nnz = self.out_features, self.in_features, int(struct["nnz"])
        kind = struct["kind"]
        if kind == "csr":
            return (in_f + out_f) * itemsize
        if kind == "segment":
            return (2 * nnz + out_f) * itemsize
        if kind == "ell":
            # gather + product [V, w], the per-slice sums and the sentinel
            # column [V + 1] (twice), then the row gather [out, m] and its sum.
            v, w, m = int(struct["virtual_rows"]), int(struct["width"]), int(struct["slices"])
            return (2 * v * w + 2 * (v + 1) + out_f * m + out_f) * itemsize
        return (nnz + out_f) * itemsize

    @staticmethod
    def _kernel(struct: dict[str, Any], x2: torch.Tensor) -> torch.Tensor:
        kind = struct["kind"]
        if kind == "csr":
            return torch.sparse.mm(struct["csr"], x2.t()).t()
        n = int(x2.shape[0])
        if kind == "segment":
            contrib = x2[:, struct["cols"]] * struct["vals"]
            lengths = struct["lengths"].unsqueeze(0).expand(n, -1).contiguous()
            return torch.segment_reduce(contrib, "sum", lengths=lengths, axis=1, initial=0.0)
        if kind == "ell":
            if int(struct["width"]) == 0:
                return x2.new_zeros(n, int(struct["out_f"]))
            # Sliced ELL: per virtual row (a slice of at most `width` entries
            # of one output row) a padded gather + sum, then per output row a
            # fixed-order sum over its slices through `vidx` (the sentinel
            # column V is 0: rows with fewer slices, or no entry at all).
            # Gathers and dense sums only: no atomics, no sparse library.
            yv = (x2[:, struct["cols"]] * struct["vals"]).sum(-1)
            yv = torch.cat([yv, yv.new_zeros(n, 1)], dim=1)
            vidx = struct["vidx"]
            if int(struct["slices"]) == 1:
                return yv[:, vidx[:, 0]]
            return yv[:, vidx].sum(-1)
        # index_add (tests only): atomics on GPU, never a config value.
        contrib = x2[:, struct["cols"]] * struct["vals"]
        return x2.new_zeros(n, int(struct["out_f"])).index_add_(1, struct["rows"], contrib)

    def _apply_chunked(self, struct: dict[str, Any], x2: torch.Tensor) -> torch.Tensor:
        n = int(x2.shape[0])
        per_row = max(1, self._row_bytes(struct, x2.element_size()))
        step = max(1, int(self.gather_chunk_bytes // per_row))
        if step >= n:
            return self._kernel(struct, x2)
        return torch.cat([self._kernel(struct, x2[i:i + step]) for i in range(0, n, step)], dim=0)

    def _gather(self, x: torch.Tensor, sets: list[tuple[int, ...]]) -> torch.Tensor:
        """Per-row slot sets under no_grad: group rows by set, one merged
        kernel per group, written into a zero delta (rows with no slot stay an
        exact 0).  Computed in fp32 (fp64 for fp64 inputs)."""
        out_f, in_f = self.out_features, self.in_features
        acc = _acc_dtype(x.dtype)
        b = len(sets)
        xb = x.reshape(b, -1, in_f)
        t = int(xb.shape[1])
        groups: dict[tuple[int, ...], list[int]] = {}
        for r, s in enumerate(sets):
            if s:
                groups.setdefault(s, []).append(r)
        if len(groups) == 1 and len(next(iter(groups.values()))) == b:
            (active,) = groups
            delta = self._apply_chunked(self._merged(active, acc), xb.reshape(-1, in_f).to(acc))
            return delta.reshape(*x.shape[:-1], out_f)
        delta = torch.zeros(b * t, out_f, dtype=acc, device=x.device)
        for active, rows in groups.items():
            struct = self._merged(active, acc)
            ridx = torch.tensor(rows, dtype=torch.int64, device=x.device)
            xr = xb.index_select(0, ridx).reshape(-1, in_f).to(acc)
            tok = (ridx[:, None] * t + torch.arange(t, device=x.device)[None, :]).reshape(-1)
            delta.index_copy_(0, tok, self._apply_chunked(struct, xr))
        return delta.reshape(*x.shape[:-1], out_f)


def dense_slot_responses(wrapper: SparseDeltaLinearWrapper, x: torch.Tensor) -> dict[int, torch.Tensor]:
    """The gather check's reference, independent of every device kernel: per
    non-empty slot ``i``, ``x @ scatter(slot_i)^T`` in fp64 on the CPU, from
    the slot's CPU copy through a dense ``[out, in]`` delta (one slot at a
    time).  Rows are those of ``x.reshape(-1, in)`` (``x`` as the wrapper
    sees it, i.e. already in the activation dtype)."""
    out_f, in_f = int(wrapper.out_features), int(wrapper.in_features)
    x64 = x.detach().to(device="cpu", dtype=torch.float64).reshape(-1, in_f)
    out: dict[int, torch.Tensor] = {}
    for i in range(wrapper.rank):
        arrays = wrapper.slot_arrays(i)
        if arrays is None:
            continue
        idx, vals = arrays
        dw = torch.zeros(out_f * in_f, dtype=torch.float64)
        dw[idx.to(torch.int64)] = vals.to(torch.float64)
        out[i] = x64 @ dw.view(out_f, in_f).t()
        del dw
    return out


def gather_error(
    wrapper: SparseDeltaLinearWrapper, x: torch.Tensor, sets, responses: Mapping[int, torch.Tensor] | None = None,
) -> dict[str, float]:
    """The wrapper's gather kernel (its configured ``decode``) on ``x``
    (``[b, t, in]``) with per-row slot sets ``sets`` (one per row; slots that
    are empty in this wrapper are dropped, as ``active_sets`` does) against
    ``dense_slot_responses`` (pass them in to reuse them across kernels):
    ``{"max_abs_diff", "max_abs_ref", "rel"}`` with ``rel = max|got - ref| /
    max|ref|`` (inf for a nonzero error on a zero reference, nan propagates).
    The GPU smoke (S4) fails a kernel whose ``rel`` exceeds its threshold."""
    out_f = int(wrapper.out_features)
    b = len(sets)
    sets = [tuple(int(i) for i in s if wrapper.nonempty[int(i)]) for s in sets]
    resp = responses if responses is not None else dense_slot_responses(wrapper, x)
    with torch.no_grad():
        got = wrapper._gather(x, sets).detach().to(device="cpu", dtype=torch.float64).reshape(b, -1, out_f)
    ref = torch.zeros_like(got)
    for row, s in enumerate(sets):
        for i in s:
            ref[row] += resp[i].reshape(b, -1, out_f)[row]
    diff = float((got - ref).abs().max()) if got.numel() else 0.0
    scale = float(ref.abs().max()) if ref.numel() else 0.0
    if scale > 0.0:
        rel = diff / scale
    else:
        rel = 0.0 if diff == 0.0 else (diff if math.isnan(diff) else float("inf"))
    return {"max_abs_diff": diff, "max_abs_ref": scale, "rel": float(rel)}


def _replace_with_sparse_wrappers(
    model: nn.Module,
    *,
    target_names: set[str],
    sparse_config: SparseConfig | None = None,
    rank: int = 1,
    runtime: _SparseRuntime | None = None,
) -> dict[str, SparseDeltaLinearWrapper]:
    """``_replace_with_lora_wrappers``' traversal and key names exactly, with
    sparse wrappers (each starting with ``rank`` empty slots)."""
    cfg = sparse_config or SparseConfig()
    targets: list[tuple[nn.Module, str, str, nn.Module]] = []
    for parent_name, parent in model.named_modules():
        if isinstance(parent, SparseDeltaLinearWrapper):
            continue
        for child_name, child in parent.named_children():
            if child_name not in target_names:
                continue
            if not (
                isinstance(child, nn.Linear)
                or _is_quantized_linear(child)
            ):
                continue
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            targets.append((parent, child_name, full, child))
    wrappers: dict[str, SparseDeltaLinearWrapper] = {}
    shared = runtime if runtime is not None else _SparseRuntime()
    for parent, child_name, full, child in targets:
        wrapper = SparseDeltaLinearWrapper(
            child,
            full,
            rank=rank,
            delta_dtype=cfg.delta_dtype,
            decode=cfg.decode,
            sddmm_chunk_mb=cfg.sddmm_chunk_mb,
            gather_chunk_mb=cfg.gather_chunk_mb,
            runtime=shared,
        )
        setattr(parent, child_name, wrapper)
        wrappers[full] = wrapper
    if not wrappers:
        raise RuntimeError(
            f"no target linear modules found for target_names={sorted(target_names)}"
        )
    return wrappers


# ---------------------------------------------------------------------------
# Selector
# ---------------------------------------------------------------------------
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_GB = 1e9
_MASK_CACHE_MAX = 4


def _layer_index(key: str) -> int:
    """``model.layers.3.mlp.down_proj`` -> 3; -1 without a ``layers.N``."""
    m = _LAYER_RE.search(str(key))
    return int(m.group(1)) if m else -1


def _x_key(key: str) -> tuple[str, str]:
    """Where a wrapper's input X is stored: (parent module path, input group).
    q/k/v of one attention block share it, as do gate/up of one MLP.  Never a
    ``data_ptr``: under checkpointing, different layers' inputs are recomputed
    into the same freed buffers within one backward."""
    k = str(key)
    return (k.rsplit(".", 1)[0] if "." in k else ""), input_group(k)


def mask_digest_of(idx_by_key: Mapping[str, torch.Tensor]) -> str:
    """``SparseSlot.mask_digest`` of a support given as ``{key: idx}``."""
    h = hashlib.sha256()
    for key in sorted(idx_by_key):
        idx = idx_by_key[key].detach().to("cpu", torch.int32).contiguous()
        h.update(f"{key}:{idx.numel()}".encode())
        h.update(idx.numpy().tobytes())
    return h.hexdigest()[:16]


def _rank_in_column(cols: torch.Tensor) -> torch.Tensor:
    """Rank of each entry within its column, entries taken in the given order.
    Ported exactly from .claude/v07b_wip/step3_probes/
    review_capped_topk_vectorised.py (0 mismatches against sequential greedy
    in 300 trials with ties and -inf)."""
    n = int(cols.numel())
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=cols.device)
    # rank within column in `order`: stable sort by column keeps `order` positions
    by_col = torch.sort(cols, stable=True).indices
    sorted_cols = cols[by_col]
    starts = torch.ones_like(sorted_cols, dtype=torch.bool)
    starts[1:] = sorted_cols[1:] != sorted_cols[:-1]
    pos = torch.arange(n, device=cols.device)
    group_start = torch.cummax(torch.where(starts, pos, torch.zeros_like(pos)), 0).values
    rank_sorted = pos - group_start
    rank = torch.empty_like(rank_sorted)
    rank[by_col] = rank_sorted
    return rank


def capped_take(order_idx: torch.Tensor, in_features: int, cap: int, k: int) -> tuple[torch.Tensor, int]:
    """Greedy column-capped top-k, vectorised.  ``order_idx``: flat indices in
    acceptance order (score desc, flat index asc; finite scores only).  An
    entry is accepted when fewer than ``cap`` entries of its column precede it
    (``cap`` 0: no cap).  Returns (positions of the first ``k`` accepted
    entries in ``order_idx``, number of acceptable entries)."""
    if int(cap) > 0:
        ok = _rank_in_column(order_idx % int(in_features)) < int(cap)
        accepted = ok.nonzero(as_tuple=True)[0]
    else:
        accepted = torch.arange(int(order_idx.numel()), device=order_idx.device)
    return accepted[: int(k)], int(accepted.numel())


def _pool_update(
    pool_i: torch.Tensor, pool_s: torch.Tensor, s: torch.Tensor, base: int, M: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Running exact top-``M`` of pool + chunk on the order (score desc, flat
    index asc).  ``pool_i`` is ascending and every chunk index (``base + j``)
    is larger, so a stable descending sort keeps the lower flat index first
    among ties; the kept entries are re-sorted by flat index.  A ``kthvalue``
    prefilter (keeping every tie) bounds the chunk part to ~M entries."""
    n = int(s.numel())
    if n > M:
        thr = torch.kthvalue(s, n - M + 1).values
        pos = (s >= thr).nonzero(as_tuple=True)[0]
    else:
        pos = torch.arange(n, device=s.device)
    cand_i = torch.cat([pool_i, pos + int(base)])
    cand_s = torch.cat([pool_s, s[pos]])
    total = int(cand_s.numel())
    if total <= M:
        return cand_i, cand_s
    thr = torch.kthvalue(cand_s, total - M + 1).values
    keep = (cand_s >= thr).nonzero(as_tuple=True)[0]
    order = torch.sort(cand_s[keep], descending=True, stable=True).indices[:M]
    sel = torch.sort(keep[order]).values
    return cand_i[sel], cand_s[sel]


class _PoolTrack:
    """One streamed column-capped top-k: budget ``k``, column cap ``cap``,
    excluded (owned) entries ``owned`` (sorted int64, or None) and pool size
    ``M``.  ``max_retries``: at most that many pool doublings; None = exact,
    doubling until the pool holds every finite candidate (then a shortfall
    means fewer than ``k`` acceptable entries exist at all).  ``strict``: a
    shortfall raises; otherwise ``shortfall`` is set and the entries found
    are the result."""

    def __init__(
        self, k: int, cap: int, owned: torch.Tensor | None, M: int, *, strict: bool = True,
        max_retries: int | None = 2,
    ):
        self.k = int(k)
        self.cap = int(cap)
        self.owned = owned if owned is not None and owned.numel() else None
        self.M = max(1, int(M))
        self.strict = bool(strict)
        self.max_retries = None if max_retries is None else int(max_retries)
        self.retries = 0
        self.shortfall = False
        self.result: tuple[torch.Tensor, float | None] | None = None
        self.reset()

    def reset(self) -> None:
        self.pool_i = torch.empty(0, dtype=torch.int64)
        self.pool_s = torch.empty(0)
        self.n_finite = 0

    def update(self, s: torch.Tensor, base: int, end: int) -> None:
        if self.pool_i.device != s.device or self.pool_s.dtype != s.dtype:
            self.pool_i = self.pool_i.to(s.device)
            self.pool_s = self.pool_s.to(device=s.device, dtype=s.dtype)
        if self.owned is not None:
            bounds = torch.searchsorted(
                self.owned, torch.tensor([int(base), int(end)], dtype=torch.int64, device=self.owned.device)
            ).tolist()
            if bounds[1] > bounds[0]:
                s = s.clone()
                s[(self.owned[bounds[0]:bounds[1]] - int(base)).to(s.device)] = float("-inf")
        self.n_finite += int(torch.isfinite(s).sum())
        self.pool_i, self.pool_s = _pool_update(self.pool_i, self.pool_s, s, base, self.M)

    def finish(self, in_features: int) -> tuple[torch.Tensor, float | None, int]:
        """(chosen flat indices sorted ascending, the lowest chosen score,
        number of acceptable entries in the pool)."""
        order = torch.sort(self.pool_s, descending=True, stable=True).indices
        scores = self.pool_s[order]
        finite = torch.isfinite(scores)
        order, scores = order[finite], scores[finite]
        idx_ord = self.pool_i[order]
        take, n_ok = capped_take(idx_ord, in_features, self.cap, self.k)
        chosen = idx_ord[take]
        thr = float(scores[take][-1]) if int(take.numel()) else None
        return torch.sort(chosen).values, thr, n_ok


def _select_tracks(
    score_rows: Callable[[int, int], torch.Tensor], out_features: int, in_features: int,
    row_chunk: int, tracks: list[_PoolTrack],
) -> None:
    """Stream ``score_rows(r0, r1)`` (rows ``[r0, r1)``, shape ``[r1-r0, in]``)
    once for all ``tracks``; non-finite scores (and each track's owned
    entries) become -inf and are never chosen.  A track whose capped pool
    falls short of ``k`` doubles its pool and is streamed again (at most its
    ``max_retries`` times; without a limit until the pool holds every finite
    candidate); then a strict track raises."""
    out_f, in_f = int(out_features), int(in_features)
    pending = [t for t in tracks if t.k > 0]
    for t in tracks:
        if t.k <= 0:
            t.result = (torch.empty(0, dtype=torch.int64), None)
    while pending:
        for t in pending:
            t.reset()
        for r0 in range(0, out_f, int(row_chunk)):
            r1 = min(out_f, r0 + int(row_chunk))
            s = score_rows(r0, r1).reshape(-1)
            s = s.masked_fill(~torch.isfinite(s), float("-inf"))
            for t in pending:
                t.update(s, r0 * in_f, r1 * in_f)
            del s
        again: list[_PoolTrack] = []
        for t in pending:
            chosen, thr, n_ok = t.finish(in_f)
            if int(chosen.numel()) >= t.k:
                t.result = (chosen, thr)
                continue
            if t.n_finite > t.M and (t.max_retries is None or t.retries < t.max_retries):
                t.M *= 2
                t.retries += 1
                again.append(t)
                continue
            if t.strict:
                raise RuntimeError(
                    f"column-capped top-k found {int(chosen.numel())} of {t.k} entries "
                    f"(cap {t.cap}, {n_ok} acceptable in a pool of {t.M}, {t.n_finite} finite "
                    f"candidates, {t.retries} pool doublings)"
                )
            t.shortfall = True
            t.result = (chosen, thr)
        pending = again


def stream_capped_topk(
    score_rows: Callable[[int, int], torch.Tensor], out_features: int, in_features: int, k: int, cap: int,
    *, owned: torch.Tensor | None = None, pool: int | None = None, row_chunk: int = 2048, max_retries: int = 2,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The selector's streamed column-capped top-k on one matrix: sorted int64
    flat indices of the greedy capped top-``k`` (score desc, flat index asc)
    over the finite, unowned entries, and ``{"retries", "pool",
    "threshold"}``.  Raises after ``max_retries`` pool doublings."""
    t = _PoolTrack(k, cap, owned, int(pool) if pool is not None else 4 * int(k), max_retries=max_retries)
    _select_tracks(score_rows, out_features, in_features, row_chunk, [t])
    chosen, thr = t.result
    return chosen, {"retries": int(t.retries), "pool": int(t.M), "threshold": thr}


def _random_support(n_total: int, k: int, owned: torch.Tensor | None, gen: torch.Generator) -> torch.Tensor:
    """Uniform flat indices from ``gen`` (CPU) in batches: the first ``k``
    distinct, unowned draws in draw order, sorted (int64, CPU)."""
    n_total, k = int(n_total), int(k)
    taken = torch.zeros(n_total, dtype=torch.bool)
    if owned is not None and owned.numel():
        taken[owned.to("cpu", torch.int64)] = True
    if k > n_total - int(taken.sum()):
        raise ValueError(f"random support of {k} from {n_total - int(taken.sum())} free entries")
    parts: list[torch.Tensor] = []
    have = 0
    while have < k:
        need = k - have
        draw = torch.randint(0, n_total, (max(1024, 2 * need),), generator=gen)
        _uniq, inv = torch.unique(draw, return_inverse=True)
        pos = torch.arange(int(draw.numel()))
        first = torch.full((int(_uniq.numel()),), int(draw.numel()), dtype=torch.int64)
        first.scatter_reduce_(0, inv, pos, reduce="amin")
        fresh = draw[(first[inv] == pos) & ~taken[draw]][:need]
        taken[fresh] = True
        parts.append(fresh)
        have += int(fresh.numel())
    if not parts:
        return torch.empty(0, dtype=torch.int64)
    return torch.sort(torch.cat(parts)).values


def _contrast_eps(v: torch.Tensor, rel: float) -> torch.Tensor:
    """``rel * median(v)``; when the median is 0 (more than half the rows or
    columns dead), ``rel * mean(v)``; when every entry is 0, ``rel`` (a unit
    floor: the denominator is then constant and contrast ranks as grad)."""
    m = v.median()
    if float(m) > 0.0:
        return m * float(rel)
    mean = v.mean()
    if float(mean) > 0.0:
        return mean * float(rel)
    return torch.ones((), dtype=v.dtype, device=v.device) * float(rel)


class _CaptureStore:
    """Host copies of one capture pass: ``X[(parent, group)][pair]`` (the
    wrapper input, ``[T, in]``) and ``G[key][pair]`` (the gradient of the
    pair's loss w.r.t. the wrapper output, ``[T, out]``), in ``dtype``."""

    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype
        self.X: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
        self.G: dict[str, dict[int, torch.Tensor]] = {}
        self.records: dict[str, int] = {}
        self.tokens: list[int] = []

    def nbytes(self) -> int:
        n = 0
        for d in list(self.X.values()) + list(self.G.values()):
            n += sum(int(t.numel()) * t.element_size() for t in d.values())
        return int(n)

    def x(self, key: str, pair: int) -> torch.Tensor:
        return self.X[_x_key(key)][int(pair)]

    def grad(self, key: str) -> torch.Tensor:
        """``G = sum_p g_p^T X_p`` (CPU, fp32 or fp64): the exact gradient of
        the summed pair losses w.r.t. a dense delta on this wrapper."""
        acc = _acc_dtype(self.dtype)
        out = None
        for p in sorted(self.G[key]):
            term = self.G[key][p].to(acc).t() @ self.x(key, p).to(acc)
            out = term if out is None else out + term
        return out


class SparseMaskSelector:
    """Per-stage support selection (plan 3.1; design 3.x).

    ``select(own_pairs, other_pairs=, target=, seed=, cache=)`` returns
    ``({key: sorted int32 CPU indices}, record)`` for the empty slot
    ``target``, excluding every entry any slot of the backbone owns.

    * **Capture** runs in ``model.train()`` (gradient checkpointing applies),
      one own pair per forward/backward, under whatever slot mask is fixed
      (inside ``tune()``: the training mask, so the gradient is taken at the
      masked entry adapter).  ``_CaptureFn`` hands each wrapper's input X and
      output gradient g to ``_sink``, which stores X once per (parent module,
      input group) and pair -- the first member writes, the others must have
      the same shape -- and g per (wrapper, pair), in ``store_dtype`` on the
      host.  Above ``host_store_gb`` the own pass runs per layer group.
    * **Scores** per wrapper (``G = sum_p g_p^T X_p`` in fp32, output-row
      chunks of ``row_chunk``): ``grad`` |G|; ``contrast`` |G| /
      sqrt((MSg_other[r] + eps_r)(MSx_other[c] + eps_c)) with the other-data
      mean squares from a train-mode stats pass; ``fisher`` sum_p G_p^2;
      ``random`` uniform draws from a generator of its own
      (``seed + random_seed_offset + 1009 * wrapper_index``), never capped.
    * **Top-k**: a running pool of ``pool_factor * k`` (kthvalue prefilter,
      stable descending sort, truncate, re-sort by flat index), non-finite
      dropped, then the vectorised rank-in-column cap takes the first ``k``
      accepted; up to ``pool_doublings`` pool doublings, then raise.
    * The counterfactual track (owned entries *not* excluded, same budget and
      cap; exact: its pool doubles until it holds every finite candidate if
      need be) gives ``counterfactual_overlap`` per module type, with
      ``counterfactual_n`` / ``counterfactual_k0`` / ``counterfactual_shortfall``
      beside it.
    * Refuses to run with an ``nn.Dropout`` of p > 0 or a nonzero
      ``config.attention_dropout``; never draws from the global RNG (checked)
      and leaves the model in eval mode.
    * The mask cache (``cache``) is keyed by the sha256 of every input.
    """

    def __init__(self, backbone: "SparseDeltaBackbone", config: SparseConfig | None = None,
                 *, max_length: int | None = None):
        self.bb = backbone
        self.cfg = config if config is not None else backbone.sparse_config
        self.max_length = max_length
        self.store_dtype = _dtype(self.cfg.store_dtype)
        self._store: _CaptureStore | None = None
        self._stats: dict[str, Any] | None = None
        self._cur_pair = -1

    # -- checks ---------------------------------------------------------------
    def check_model(self) -> None:
        """Selection runs in train mode: refuse anything random in it."""
        model = self.bb.model
        for name, m in model.named_modules():
            if isinstance(m, nn.modules.dropout._DropoutNd) and float(m.p) > 0.0:
                raise RuntimeError(
                    f"sparse mask selection runs in train mode: {name or 'model'} is a dropout "
                    f"with p={float(m.p)}"
                )
        attn = getattr(getattr(model, "config", None), "attention_dropout", 0.0)
        if attn is not None and float(attn) != 0.0:
            raise RuntimeError(
                f"sparse mask selection runs in train mode: config.attention_dropout={float(attn)}"
            )

    # -- capture --------------------------------------------------------------
    def _sink(self, key: str, x: torch.Tensor, g: torch.Tensor) -> None:
        store = self._store
        p = int(self._cur_pair)
        x2 = x.reshape(-1, x.shape[-1])
        g2 = g.reshape(-1, g.shape[-1])
        xs = store.X.setdefault(_x_key(key), {})
        if p not in xs:
            xs[p] = x2.detach().to(device="cpu", dtype=store.dtype, copy=True)
        elif tuple(xs[p].shape) != tuple(x2.shape):
            raise RuntimeError(
                f"{key}: input of shape {tuple(x2.shape)} but its group {_x_key(key)} stored "
                f"{tuple(xs[p].shape)}"
            )
        gs = store.G.setdefault(key, {})
        if p in gs:
            raise RuntimeError(f"{key}: two backward records for pair {p}")
        gs[p] = g2.detach().to(device="cpu", dtype=store.dtype, copy=True)
        store.records[key] = store.records.get(key, 0) + 1

    def _stats_sink(self, key: str, x: torch.Tensor, g: torch.Tensor) -> None:
        st = self._stats
        xk = _x_key(key)
        acc = _acc_dtype(x.dtype)
        x2 = x.detach().reshape(-1, x.shape[-1])
        tag = (int(self._cur_pair), xk)
        if tag not in st["seen"]:
            st["seen"].add(tag)
            v = x2.to(acc).pow(2).sum(0)
            cur = st["x"].get(xk)
            st["x"][xk] = v if cur is None else cur + v
        elif int(st["x"][xk].numel()) != int(x2.shape[-1]):
            raise RuntimeError(f"{key}: input width {x2.shape[-1]} differs within its group {xk}")
        gv = g.detach().reshape(-1, g.shape[-1]).to(acc).pow(2).sum(0)
        cur = st["g"].get(key)
        st["g"][key] = gv if cur is None else cur + gv

    def _run_pairs(self, pairs, sink, keys) -> list[int]:
        """One pair per forward/backward in train mode with ``sink`` hooked
        into every wrapper (or ``keys``); the capture stays set until that
        pair's backward has finished.  Back to eval mode after."""
        bb = self.bb
        rt = bb._runtime
        model = bb.model
        if rt.capture is not None:
            raise RuntimeError("a sparse capture is already active")
        tokens: list[int] = []
        rt.capture = sink
        rt.capture_keys = None if keys is None else set(keys)
        model.train()
        try:
            for p, pair in enumerate(pairs):
                self._cur_pair = p
                batch = bb.collate_pairs([pair], max_length=self.max_length)
                tokens.append(int(batch["input_ids"].numel()))
                out = model(**batch)
                loss = out.loss
                del out
                if loss is None or not loss.requires_grad:
                    raise RuntimeError(
                        "selection capture: the loss has no graph (enable_input_require_grads?)"
                    )
                loss.backward()
                del loss
        finally:
            rt.capture = None
            rt.capture_keys = None
            self._cur_pair = -1
            model.eval()
        return tokens

    def capture(self, pairs, keys=None) -> _CaptureStore:
        """Exact (X, g) of ``pairs`` for ``keys`` (default: every wrapper)."""
        pairs = self.bb._resolve_example_pairs(pairs)
        store = _CaptureStore(self.store_dtype)
        self._store = store
        try:
            store.tokens = self._run_pairs(pairs, self._sink, keys)
        finally:
            self._store = None
        want = list(self.bb.wrappers) if keys is None else list(keys)
        bad = [k for k in want if store.records.get(k, 0) != len(pairs)]
        if bad:
            raise RuntimeError(
                f"selection capture: {len(bad)} wrappers without exactly one backward record per "
                f"pair (first {bad[0]}: {store.records.get(bad[0], 0)} for {len(pairs)} pairs)"
            )
        return store

    def other_stats(self, pairs) -> dict[str, Any]:
        """Mean squares over the other-data tokens: ``msx[(parent, group)]``
        (wrapper input columns) and ``msg[key]`` (output-gradient rows)."""
        pairs = self.bb._resolve_example_pairs(pairs)
        self._stats = {"x": {}, "g": {}, "seen": set()}
        try:
            tokens = self._run_pairs(pairs, self._stats_sink, None)
            st = self._stats
        finally:
            self._stats = None
        n = max(1, int(sum(tokens)))
        return {
            "msx": {k: v / n for k, v in st["x"].items()},
            "msg": {k: v / n for k, v in st["g"].items()},
            "tokens": int(sum(tokens)),
        }

    # -- scoring ----------------------------------------------------------------
    def _score_rows(self, key, w, store, stats, dev_x: dict) -> Callable[[int, int], torch.Tensor]:
        method = self.cfg.select
        dev = w.device
        acc = _acc_dtype(self.store_dtype)
        xk = _x_key(key)
        n = len(store.tokens)
        gs = [store.G[key][p] for p in range(n)]
        if dev_x.get("key") != xk:
            dev_x.clear()
            xs = [store.X[xk][p] for p in range(n)]
            dev_x["key"] = xk
            if method == "fisher":
                dev_x["X"] = [x.to(dev).to(acc) for x in xs]
            else:
                dev_x["X"] = torch.cat(xs).to(dev).to(acc)
        X = dev_x["X"]
        if method == "fisher":
            gd = [g.to(dev) for g in gs]

            def rows(r0: int, r1: int) -> torch.Tensor:
                s = None
                for gp, xp in zip(gd, X):
                    G = gp[:, r0:r1].to(acc).t() @ xp
                    G.mul_(G)
                    s = G if s is None else s.add_(G)
                return s

            return rows
        g = torch.cat(gs).to(dev)
        den_r = den_c = None
        if method == "contrast":
            msg = stats["msg"][key].to(device=dev, dtype=acc)
            msx = stats["msx"][xk].to(device=dev, dtype=acc)
            den_r = torch.sqrt(msg + _contrast_eps(msg, self.cfg.contrast_eps))
            den_c = torch.sqrt(msx + _contrast_eps(msx, self.cfg.contrast_eps))

        def rows(r0: int, r1: int) -> torch.Tensor:
            s = (g[:, r0:r1].to(acc).t() @ X).abs_()
            if den_r is not None:
                s.div_(den_r[r0:r1, None]).div_(den_c[None, :])
            return s

        return rows

    def _layer_groups(self, own_tokens: int) -> tuple[list[list[str]], int]:
        """Wrapper keys in layer groups whose host store fits ``host_store_gb``
        (whole layers, wrapper order), and the full-model store estimate."""
        item = torch.empty((), dtype=self.store_dtype).element_size()
        layers: OrderedDict[int, list[str]] = OrderedDict()
        for key in self.bb.wrappers:
            layers.setdefault(_layer_index(key), []).append(key)
        per_layer: dict[int, int] = {}
        for layer, keys in layers.items():
            widths: dict[tuple[str, str], int] = {}
            outs = 0
            for key in keys:
                w = self.bb.wrappers[key]
                widths[_x_key(key)] = int(w.in_features)
                outs += int(w.out_features)
            per_layer[layer] = int(own_tokens) * item * (sum(widths.values()) + outs)
        total = int(sum(per_layer.values()))
        limit = float(self.cfg.host_store_gb) * _GB
        groups: list[list[str]] = []
        cur: list[str] = []
        cur_b = 0
        for layer, keys in layers.items():
            b = per_layer[layer]
            if cur and cur_b + b > limit:
                groups.append(cur)
                cur, cur_b = [], 0
            cur.extend(keys)
            cur_b += b
        if cur:
            groups.append(cur)
        return groups, total

    # -- cache --------------------------------------------------------------------
    def _cache_key(self, own, other, owned, target: int, seed: int) -> str:
        bb, cfg = self.bb, self.cfg
        rank = int(bb.rank)
        mask = tuple(bb._fixed_rank_mask) if bb._fixed_rank_mask is not None else (1.0,) * rank
        h = hashlib.sha256()

        def put(obj) -> None:
            h.update(json.dumps(obj, sort_keys=True).encode())
            h.update(b"\0")

        put({
            "v": 1, "config": cfg.to_dict(), "max_length": self.max_length, "target": int(target),
            "rank": rank, "mask": [float(v) for v in mask],
            "shapes": [[k, int(w.out_features), int(w.in_features)] for k, w in bb.wrappers.items()],
        })
        put([list(p) for p in own])
        put([list(p) for p in other] if cfg.select == "contrast" else None)
        put(int(seed) if cfg.select == "random" else None)
        for key, idx in owned.items():
            h.update(f"owned:{key}:{int(idx.numel())}".encode())
            h.update(idx.detach().to("cpu", torch.int64).contiguous().numpy().tobytes())
        # The function the gradient is taken at: every slot on during capture
        # (the target is empty).  Under grow_mask none is, so the mask
        # depends on the other slots' support only, not on their values.
        for i in range(rank):
            if i == int(target) or float(mask[i]) == 0.0:
                continue
            for key, w in bb.wrappers.items():
                s = w.slots[i]
                if s is None:
                    continue
                h.update(f"on:{i}:{key}:{len(s)}".encode())
                h.update(s.values.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
        return h.hexdigest()

    # -- selection ------------------------------------------------------------------
    def select(
        self, own_pairs, *, other_pairs=None, target: int, seed: int = 0,
        cache: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """The support of slot ``target`` and its selection record."""
        t_all = time.perf_counter()
        bb, cfg = self.bb, self.cfg
        method = cfg.select
        own = bb._resolve_example_pairs(own_pairs)
        other = bb._resolve_example_pairs(other_pairs or [])
        if not own:
            raise ValueError("sparse mask selection needs own (task) pairs")
        if method == "contrast" and not other:
            raise ValueError("sparse contrast selection needs other_pairs")
        self.check_model()
        rng_state = torch.get_rng_state()
        owned = {key: w.owned_idx() for key, w in bb.wrappers.items()}
        cache_key = self._cache_key(own, other, owned, int(target), int(seed))
        if cache is not None and cache_key in cache:
            idx_c, rec_c = cache[cache_key]
            cache[cache_key] = cache.pop(cache_key)  # most recently used last
            record = copy.deepcopy(rec_c)
            record["mask_cache_hit"] = True
            record["seconds"] = {"cache_lookup": float(time.perf_counter() - t_all)}
            record["selection_peak_vram_gb"] = self._peak_gb()
            self._check_rng(rng_state)
            return {k: v.clone() for k, v in idx_c.items()}, record

        times = {"capture": 0.0, "other": 0.0, "score": 0.0}
        own_tokens = int(sum(
            len(bb.tokenize_pair(p, c, max_length=self.max_length)["input_ids"]) for p, c in own
        ))
        per_key: dict[str, dict[str, Any]] = {}
        chosen: dict[str, torch.Tensor] = {}
        stats = None
        other_tokens = 0
        groups: list[list[str]] = [list(bb.wrappers)]
        estimate = 0
        store_bytes = store_peak = 0
        if method == "random":
            for i, (key, w) in enumerate(bb.wrappers.items()):
                t0 = time.perf_counter()
                chosen[key], per_key[key] = self._random_one(i, key, w, owned[key], int(seed))
                times["score"] += time.perf_counter() - t0
        else:
            if method == "contrast":
                t0 = time.perf_counter()
                stats = self.other_stats(other)
                other_tokens = int(stats["tokens"])
                times["other"] += time.perf_counter() - t0
            groups, estimate = self._layer_groups(own_tokens)
            for keys in groups:
                t0 = time.perf_counter()
                store = self.capture(own, keys=keys)
                times["capture"] += time.perf_counter() - t0
                nb = store.nbytes()
                store_bytes += nb
                store_peak = max(store_peak, nb)
                t0 = time.perf_counter()
                dev_x: dict[str, Any] = {}
                with torch.no_grad():
                    for key in keys:
                        w = bb.wrappers[key]
                        rows = self._score_rows(key, w, store, stats, dev_x)
                        chosen[key], per_key[key] = self._capped_one(key, w, rows, owned[key])
                del store, dev_x
                times["score"] += time.perf_counter() - t0
        idx_by_key = {
            key: chosen[key].to(device="cpu", dtype=torch.int32) for key in bb.wrappers
        }
        overlap = int(sum(overlap_count(chosen[k], owned[k]) for k in bb.wrappers))
        record = self._record(
            per_key, idx_by_key, owned, overlap=overlap, own=own, own_tokens=own_tokens,
            other=other, other_tokens=other_tokens, groups=groups, estimate=estimate,
            store_bytes=store_bytes, store_peak=store_peak, times=times, cache_key=cache_key,
            target=int(target), seed=int(seed),
        )
        record["seconds"]["total"] = float(time.perf_counter() - t_all)
        if overlap:
            raise RuntimeError(f"sparse selection chose {overlap} owned entries")
        self._check_rng(rng_state)
        if cache is not None:
            cache[cache_key] = ({k: v.clone() for k, v in idx_by_key.items()}, copy.deepcopy(record))
            while len(cache) > _MASK_CACHE_MAX:
                cache.pop(next(iter(cache)))
        return idx_by_key, record

    @staticmethod
    def _check_rng(state: torch.Tensor) -> None:
        if not torch.equal(state, torch.get_rng_state()):
            raise RuntimeError("sparse mask selection consumed the global torch RNG")

    def _peak_gb(self) -> float:
        return float(self.bb.vram_report()["model_peak_gb"])

    def _budgets(self, w, n_owned: int) -> tuple[int, int, int, int]:
        cfg = self.cfg
        in_f, out_f = int(w.in_features), int(w.out_features)
        k = cfg.budget(in_f, out_f, n_owned)
        k0 = cfg.budget(in_f, out_f, 0)
        return k, cfg.column_cap(k, in_f), k0, cfg.column_cap(k0, in_f)

    def _capped_one(self, key, w, rows, owned) -> tuple[torch.Tensor, dict[str, Any]]:
        """The main track (owned entries excluded, at most ``pool_doublings``
        pool doublings, then raise) and, with owned entries, the
        counterfactual track (owned entries *not* excluded, budget ``k0``):
        exact -- its pool doubles until it holds every finite candidate if
        need be (at most ~2 * in * out pool entries of 12 bytes, i.e. the
        whole matrix; recorded as ``counterfactual_pool_retries``) -- so
        ``counterfactual_overlap`` is always the greedy capped top-``k0``'s;
        a shortfall (fewer than ``k0`` acceptable entries in the whole
        matrix) is recorded, never silent."""
        k, cap, k0, cap0 = self._budgets(w, int(owned.numel()))
        pf = int(self.cfg.pool_factor)
        main = _PoolTrack(k, cap, owned, pf * k, strict=True, max_retries=int(self.cfg.pool_doublings))
        tracks = [main]
        cf = None
        if int(owned.numel()):
            cf = _PoolTrack(k0, cap0, None, pf * k0, strict=False, max_retries=None)
            tracks.append(cf)
        _select_tracks(rows, int(w.out_features), int(w.in_features), int(self.cfg.row_chunk), tracks)
        idx, thr = main.result
        info = {"k": k, "cap": cap, "k0": k0, "threshold": thr, "retries": main.retries,
                "cf_k0": int(k0), "cf_shortfall": False, "cf_retries": 0}
        if cf is not None:
            cf_idx, _ = cf.result
            info["cf_n"] = int(cf_idx.numel())
            info["cf_overlap"] = int(overlap_count(cf_idx, owned))
            info["cf_shortfall"] = bool(cf.shortfall)
            info["cf_retries"] = int(cf.retries)
        else:
            info["cf_n"] = int(k0)
            info["cf_overlap"] = 0
        return idx, info

    def _random_one(self, i, key, w, owned, seed: int) -> tuple[torch.Tensor, dict[str, Any]]:
        k, cap, k0, _cap0 = self._budgets(w, int(owned.numel()))
        n_total = int(w.in_features) * int(w.out_features)
        s = int(seed) + int(self.cfg.random_seed_offset) + 1009 * int(i)
        owned_cpu = owned.to("cpu")
        idx = _random_support(n_total, k, owned_cpu, torch.Generator().manual_seed(s))
        info = {"k": k, "cap": 0, "k0": k0, "threshold": None, "retries": 0,
                "cf_k0": int(k0), "cf_shortfall": False, "cf_retries": 0}
        if int(owned.numel()):
            cf_idx = _random_support(n_total, k0, None, torch.Generator().manual_seed(s))
            info["cf_n"] = int(cf_idx.numel())
            info["cf_overlap"] = int(overlap_count(cf_idx, owned_cpu))
        else:
            info["cf_n"] = int(k0)
            info["cf_overlap"] = 0
        return idx.to(w.device), info

    def _record(self, per_key, idx_by_key, owned, *, overlap, own, own_tokens, other, other_tokens,
                groups, estimate, store_bytes, store_peak, times, cache_key, target, seed) -> dict[str, Any]:
        bb, cfg = self.bb, self.cfg
        by_type: dict[str, dict[str, list]] = {}
        for key, w in bb.wrappers.items():
            idx = idx_by_key[key].to(torch.int64)
            in_f = int(w.in_features)
            n = int(idx.numel())
            info = per_key[key]
            t = by_type.setdefault(module_type(key), {
                "n": [], "k0": [], "cap": [], "top5": [], "rows": [], "cols": [], "thr": [],
                "retries": [], "max_row": [], "max_row_merged": [], "cf_n": [], "cf_overlap": [],
                "cf_k0": [], "cf_shortfall": [], "cf_retries": [],
            })
            t["n"].append(n)
            t["k0"].append(int(info["k0"]))
            t["cap"].append(int(info["cap"]))
            t["retries"].append(int(info["retries"]))
            t["cf_n"].append(int(info["cf_n"]))
            t["cf_overlap"].append(int(info["cf_overlap"]))
            t["cf_k0"].append(int(info["cf_k0"]))
            t["cf_shortfall"].append(bool(info["cf_shortfall"]))
            t["cf_retries"].append(int(info["cf_retries"]))
            if info["threshold"] is not None:
                t["thr"].append(float(info["threshold"]))
            if n:
                cols = torch.bincount(idx % in_f, minlength=in_f)
                t["top5"].append(float(cols.topk(min(5, in_f)).values.sum()) / n)
                rows = torch.div(idx, in_f, rounding_mode="floor")
                t["rows"].append(int(torch.unique(rows).numel()))
                t["cols"].append(int((cols > 0).sum()))
                t["max_row"].append(int(torch.bincount(rows).max()))
                merged = torch.cat([idx, owned[key].to("cpu", torch.int64)])
                t["max_row_merged"].append(
                    int(torch.bincount(torch.div(merged, in_f, rounding_mode="floor")).max())
                )

        def per_type(fn) -> dict[str, Any]:
            return {name: fn(v) for name, v in by_type.items()}

        def mean(xs) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        def median(xs):
            if not xs:
                return None
            ys = sorted(xs)
            return float(ys[(len(ys) - 1) // 2])

        return {
            "select": cfg.select,
            "stage_target_slot": int(target),
            "seed": int(seed),
            "config": cfg.to_dict(),
            "capture_mode": (
                "train_checkpointed" if bool(getattr(bb.model, "is_gradient_checkpointing", False))
                else "train"
            ),
            "n_values": int(sum(int(v.numel()) for v in idx_by_key.values())),
            "n_values_by_type": per_type(lambda v: int(sum(v["n"]))),
            "budget": per_type(lambda v: int(max(v["k0"]))),
            "budget_clipped": bool(any(n < k0 for v in by_type.values() for n, k0 in zip(v["n"], v["k0"]))),
            "col_cap_by_type": per_type(lambda v: int(max(v["cap"]))),
            "mask_digest": mask_digest_of(idx_by_key),
            "mask_cache_hit": False,
            "cache_key": cache_key[:16],
            "owned_values": int(sum(int(o.numel()) for o in owned.values())),
            "overlap_with_owned": int(overlap),
            "counterfactual_overlap": per_type(
                lambda v: float(sum(v["cf_overlap"]) / sum(v["cf_n"])) if sum(v["cf_n"]) else 0.0
            ),
            # The overlap's support: entries the counterfactual top-k0 holds
            # (sum over the type's wrappers) against the budget, the wrappers
            # whose matrix has fewer than k0 acceptable entries at all, and the
            # counterfactual pool doublings.
            "counterfactual_n": per_type(lambda v: int(sum(v["cf_n"]))),
            "counterfactual_k0": per_type(lambda v: int(sum(v["cf_k0"]))),
            "counterfactual_shortfall": per_type(lambda v: int(sum(v["cf_shortfall"]))),
            "counterfactual_pool_retries": per_type(lambda v: int(sum(v["cf_retries"]))),
            "max_row_len": per_type(lambda v: int(max(v["max_row"])) if v["max_row"] else 0),
            "max_row_len_merged": per_type(
                lambda v: int(max(v["max_row_merged"])) if v["max_row_merged"] else 0
            ),
            "top5_col_share": per_type(lambda v: float(max(v["top5"])) if v["top5"] else 0.0),
            "top5_col_share_mean": per_type(lambda v: mean(v["top5"])),
            "distinct_rows": per_type(lambda v: mean(v["rows"])),
            "distinct_cols": per_type(lambda v: mean(v["cols"])),
            "score_threshold": per_type(lambda v: median(v["thr"])),
            "pool_retries": per_type(lambda v: int(sum(v["retries"]))),
            "own_pairs": int(len(own)),
            "own_tokens": int(own_tokens),
            "other_pairs": int(len(other)) if cfg.select == "contrast" else 0,
            "other_tokens": int(other_tokens),
            "store_bytes": int(store_bytes),
            "store_peak_bytes": int(store_peak),
            "store_bytes_estimate": int(estimate),
            "layer_groups": int(len(groups)) if cfg.select != "random" else 0,
            "seconds": {k: float(v) for k, v in times.items()},
            "selection_peak_vram_gb": self._peak_gb(),
        }


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
class SparseDeltaBackbone(HybridLlmBackbone):
    """Frozen base + per-stage disjoint sparse delta slots, one slot per rank
    component (``rank == len(slots)``).  v0 is one empty slot, so every
    forward of v0 is the plain model.  See the module docstring.

    The slot data lives in the wrappers (part of the model); constructing a
    backbone resets every wrapper to one empty slot and binds them to this
    backbone's runtime.
    """

    mechanism = SPARSE_KIND
    supports_multi_slot_rows = True
    tune_wants_stage = True
    tune_wants_other_pairs = True

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: HybridBackboneConfig,
        wrappers: dict[str, SparseDeltaLinearWrapper],
        *,
        device: torch.device | None = None,
        sparse_config: SparseConfig | None = None,
    ):
        if int(config.adapter_rank) != 1:
            raise ValueError(
                f"SparseDeltaBackbone: v0 is one empty slot; adapter_rank must be 1, "
                f"got {config.adapter_rank}"
            )
        if not wrappers:
            raise ValueError("SparseDeltaBackbone needs sparse wrappers")
        bad = [k for k, w in wrappers.items() if not isinstance(w, SparseDeltaLinearWrapper)]
        if bad:
            raise TypeError(f"not SparseDeltaLinearWrapper: {bad[:3]}")
        # Set before the base __init__, which snapshots v0.
        self.sparse_config = sparse_config or SparseConfig()
        self._runtime = _SparseRuntime()
        self.slot_meta: list[dict[str, Any] | None] = [None]
        self._mask_cache: dict[str, Any] = {}
        cfg = self.sparse_config
        for w in wrappers.values():
            w.runtime = self._runtime
            w.configure(
                delta_dtype=cfg.delta_dtype, decode=cfg.decode,
                sddmm_chunk_mb=cfg.sddmm_chunk_mb, gather_chunk_mb=cfg.gather_chunk_mb,
            )
            w.set_slots([None])
        super().__init__(model, tokenizer, config, wrappers, device=device)

    # ------------------------------------------------------------------
    # loading
    @classmethod
    def load(
        cls, config: HybridBackboneConfig, sparse_config: SparseConfig | None = None
    ) -> "SparseDeltaBackbone":
        """Base load (frozen, checkpointing, ``use_cache=False``) plus sparse
        wrappers on ``config.target_modules`` (LoRA's keys)."""
        cfg = sparse_config or SparseConfig()
        model, tokenizer = cls._load_base_model(config)
        wrappers = _replace_with_sparse_wrappers(
            model, target_names=set(config.target_modules), sparse_config=cfg,
        )
        return cls(model, tokenizer, config, wrappers, sparse_config=cfg)

    # ------------------------------------------------------------------
    # adapter state
    @property
    def shapes(self) -> dict[str, tuple[int, int]]:
        return {k: (int(w.out_features), int(w.in_features)) for k, w in self.wrappers.items()}

    def _check_rank(self) -> int:
        rank = int(self.rank)
        if len(self.slot_meta) != rank:
            raise RuntimeError(f"slot_meta has {len(self.slot_meta)} entries for rank {rank}")
        return rank

    def adapter_parameters(self) -> list[nn.Parameter]:
        """The trained slot's value Parameters (wrapper order) during a tune;
        [] otherwise (frozen slots are plain tensors)."""
        out: list[nn.Parameter] = []
        for w in self.wrappers.values():
            for s in w.slots:
                if s is not None and isinstance(s.values, nn.Parameter):
                    out.append(s.values)
        return out

    def n_adapter_params(self) -> int:
        return int(sum(w.n_params for w in self.wrappers.values()))

    def grow_rank(self, k: int = 1, *, seed: int | None = None) -> int:
        """Append one empty slot (``seed`` unused: nothing is initialised)."""
        if int(k) != 1:
            raise ValueError(
                f"SparseDeltaBackbone grows one slot per stage (isolation_rank 1), got k={k}"
            )
        self._check_rank()
        for w in self.wrappers.values():
            w.append_slot()
        self.slot_meta.append(None)
        return 1

    def prune_rank(self, k: int = 1, *, min_rank: int = 1) -> int:
        raise NotImplementedError("sparse slots are never pruned")

    def rank_importance(self) -> dict[str, list[float]]:
        raise NotImplementedError("sparse slots have no rank importance")

    def snapshot_adapter(
        self, *, name: str | None = None, metadata: dict[str, Any] | None = None
    ) -> SparseAdapterState:
        """CPU copies (``copy=True``) of every slot plus ``slot_meta``.  Raises
        while a slot is being trained."""
        name = self.active_adapter_name if name is None else str(name)
        rank = self._check_rank()
        slots: list[SparseSlot | None] = []
        for i in range(rank):
            idx: dict[str, torch.Tensor] = {}
            vals: dict[str, torch.Tensor] = {}
            any_entries = False
            for key, w in self.wrappers.items():
                s = w.slots[i]
                if s is not None and s.trainable:
                    raise RuntimeError("snapshot taken while a slot is being trained")
                arrays = w.slot_arrays(i)
                if arrays is None:
                    idx[key] = torch.empty(0, dtype=torch.int32)
                    vals[key] = torch.empty(0, dtype=torch.float32)
                else:
                    idx[key], vals[key] = arrays
                    any_entries = True
            if not any_entries:
                slots.append(None)
                continue
            slots.append(SparseSlot(idx=idx, values=vals, meta=copy.deepcopy(self.slot_meta[i] or {})))
        return SparseAdapterState(
            slots=slots,
            shapes=self.shapes,
            step=int(self._step_counter),
            name=name,
            metadata=dict(metadata or {}),
        )

    def register_adapter(
        self, name: str, state: SparseAdapterState | None = None
    ) -> SparseAdapterState:
        """Commit-time disjointness check.  ``state=None`` (the runner's
        ``_promote``) registers a snapshot of the live slots."""
        if state is None:
            snap = self.snapshot_adapter(name=str(name))
            snap.check_disjoint()
            self.adapter_bank[str(name)] = snap
            return snap
        if not isinstance(state, SparseAdapterState):
            raise TypeError(f"expected a SparseAdapterState, got {type(state).__name__}")
        state.check_disjoint()
        return super().register_adapter(name, state)

    def load_adapter_state(
        self, state: SparseAdapterState, *, activate_name: str | None = None
    ) -> None:
        """Replace every wrapper's slot list with device copies (the rank may
        shrink: a rollback undoes a grow) and ``slot_meta``; fresh versions,
        caches cleared.  Every check runs before anything changes."""
        if not isinstance(state, SparseAdapterState):
            raise TypeError(f"expected a SparseAdapterState, got {type(state).__name__}")
        if not state.slots:
            raise ValueError("a sparse state needs at least one slot")
        missing = set(self.wrappers) - set(state.shapes)
        extra = set(state.shapes) - set(self.wrappers)
        if missing or extra:
            raise ValueError(
                f"sparse adapter layer mismatch: missing={sorted(missing)[:3]} extra={sorted(extra)[:3]}"
            )
        for key, (out_f, in_f) in state.shapes.items():
            w = self.wrappers[key]
            if (out_f, in_f) != (w.out_features, w.in_features):
                raise ValueError(
                    f"sparse shape mismatch for {key}: state {(out_f, in_f)}, "
                    f"wrapper {(w.out_features, w.in_features)}"
                )
        state.validate()
        state.check_disjoint()
        for key, w in self.wrappers.items():
            w.set_slots([None if s is None else (s.idx[key], s.values[key]) for s in state.slots])
        self.slot_meta = [None if s is None else copy.deepcopy(s.meta) for s in state.slots]
        self._step_counter = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name: SparseAdapterState | str, path: str | Path) -> None:
        state = (
            self.adapter_bank[state_or_name]
            if isinstance(state_or_name, str) else state_or_name
        )
        if not isinstance(state, SparseAdapterState):
            raise TypeError(f"expected a SparseAdapterState, got {type(state).__name__}")
        torch.save(state.to_payload(), str(path))

    @staticmethod
    def load_adapter_file(path: str | Path):
        """A ``SparseAdapterState`` for ``"kind": "sparse_delta"`` files, the
        LoRA ``AdapterState`` (``HybridLlmBackbone.load_adapter_file``) for
        files without a kind; any other kind raises ValueError."""
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        kind = payload.get("kind") if isinstance(payload, dict) else None
        if kind == SPARSE_KIND:
            return SparseAdapterState.from_payload(payload)
        if kind is not None:
            raise ValueError(f"{path}: not a sparse_delta or LoRA adapter file (kind={kind!r})")
        return HybridLlmBackbone.load_adapter_file(path)

    # ------------------------------------------------------------------
    # install / freeze (used by _tune)
    def _install_slot(self, target: int, idx_by_key: Mapping[str, torch.Tensor]) -> list[nn.Parameter]:
        """Install-time disjointness check (every wrapper, before anything
        changes), then a zero fp32 Parameter per wrapper with entries, in
        wrapper order.  ``target`` must be empty in every wrapper."""
        rank = self._check_rank()
        t = int(target)
        if not 0 <= t < rank:
            raise IndexError(f"slot {t} outside rank {rank}")
        if set(idx_by_key) != set(self.wrappers):
            missing = sorted(set(self.wrappers) - set(idx_by_key))[:3]
            extra = sorted(set(idx_by_key) - set(self.wrappers))[:3]
            raise ValueError(f"install keys differ from the wrappers: missing={missing} extra={extra}")
        for key, w in self.wrappers.items():
            if w.slots[t] is not None:
                raise RuntimeError(f"slot {t} is not empty in {key}")
            idx = idx_by_key[key]
            if idx.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"install {key}: indices must be int32/int64, got {idx.dtype}")
            _check_sorted_unique(idx, f"install {key}")
            if idx.numel() and int(idx[-1]) >= w.in_features * w.out_features:
                raise ValueError(f"install {key}: index outside the matrix")
            for j, s in enumerate(w.slots):
                if s is None:
                    continue
                n = overlap_count(s.idx, idx)
                if n:
                    raise ValueError(
                        f"install of slot {t} overlaps slot {j} on {key}: {n} shared entries"
                    )
        params: list[nn.Parameter] = []
        for key, w in self.wrappers.items():
            p = w.install_slot(t, idx_by_key[key], trainable=True)
            if p is not None:
                params.append(p)
        return params

    def _freeze_slot(self, target: int, meta: Mapping[str, Any] | None = None) -> None:
        """Trained values -> plain tensors (new versions); set the slot meta."""
        t = int(target)
        for w in self.wrappers.values():
            w.freeze_slot(t)
        if meta is not None:
            meta = dict(meta)
            _json_native(meta, "slot meta")
            self.slot_meta[t] = meta

    def _discard_slot(self, target: int) -> None:
        """Empty slot ``target`` in every wrapper (undo an install)."""
        t = int(target)
        for w in self.wrappers.values():
            w.clear_slot(t)
        self.slot_meta[t] = None

    # ------------------------------------------------------------------
    # masks / routing
    def _set_wrapper_masks(self, mask: torch.Tensor | None) -> None:
        """Host-side slot masks: a CPU tensor (``fixed_rank_mask`` and
        ``routed`` build it from Python floats) becomes ``_runtime.rows``;
        ``wrapper.rank_mask`` is never touched."""
        if mask is None:
            self._runtime.rows = None
            return
        if not isinstance(mask, torch.Tensor) or mask.device.type != "cpu":
            where = mask.device if isinstance(mask, torch.Tensor) else type(mask).__name__
            raise RuntimeError(f"sparse slot masks are host-side; got a mask on {where}")
        rank = int(self.rank)
        if mask.dim() == 1:
            self._runtime.rows = _check_binary_row(mask.tolist(), rank, "rank mask")
        elif mask.dim() == 2:
            self._runtime.rows = [_check_binary_row(r, rank, "route mask") for r in mask.tolist()]
        else:
            raise ValueError(f"slot mask must be [rank] or [batch, rank], got {tuple(mask.shape)}")

    @contextmanager
    def fixed_rank_mask(self, mask):
        """One slot set for every row inside the block (None: no-op)."""
        if mask is not None:
            mask = _check_binary_row(mask, self.rank, "rank mask")
        with super().fixed_rank_mask(mask):
            yield

    def sparse_stats(self) -> dict[str, int]:
        """Wrapper forwards since load, per path (base / dense / gather)."""
        return {k: int(v) for k, v in self._runtime.stats.items()}

    def memory_bytes(self) -> dict[str, int]:
        """Device bytes of the slots (int32 indices + fp32 values) and of the
        cached merged decode structures, summed over the wrappers."""
        slots = sum(s.nbytes() for w in self.wrappers.values() for s in w.slots if s is not None)
        cache = sum(w.cache_bytes() for w in self.wrappers.values())
        return {"slots": int(slots), "decode_cache": int(cache)}

    # ------------------------------------------------------------------
    # training
    def _tune(
        self,
        task_examples,
        *,
        stage: int | None = None,
        other_pairs=None,
        steps: int = 8,
        lr: float = 1e-3,
        batch_size: int = 1,
        retention_examples=None,
        retention_weight: float = 0.2,
        anchor_state=None,
        anchor_weight: float = 0.0,
        weight_decay: float = 0.0,
        grad_clip: float = 1.0,
        max_length: int | None = None,
        score_batch_size: int = 2,
        seed: int = 0,
        frozen_rank: int = 0,
        distill_examples=None,
        distill_weight: float = 0.0,
        distill_topk: int = 64,
        distill_positions: str = "completion",
        lora_b_lr_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Select this stage's support and train the one empty on-slot.

        Order (plan 3.1, overriding design 4.2): (1) pairs and argument checks;
        (2) the target: the unique slot that the training mask switches on, at
        index >= ``frozen_rank``, and that is empty in every wrapper, else
        RuntimeError; (3) ``rng``; (4) the frozen slots' digests; (5)
        ``empty_cache`` + ``reset_peak_memory_stats`` where LoRA does; (6) the
        KL distill cache (teacher = the entry adapter under the mask, the
        target still empty) and ``distill_rng``; (7) before-scores; (8)
        ``SparseMaskSelector`` (train mode, then eval; own = the task pairs,
        other = ``other_pairs``); (9) install (disjointness check, a zero fp32
        Parameter per wrapper: the function is unchanged); (10) AdamW (one
        group) and the anchor ``sum_w mean(v_w^2)`` (the anchor state's
        target slot is empty) when the anchor state's rank equals the current
        rank; (11) LoRA's step loop: the same ``rng`` / ``distill_rng`` draws
        in the same order; (12) eval, after-scores, freeze (plain tensors,
        new versions, ``slot_meta[target]``), frozen digests and disjointness
        re-checked; (13) LoRA's result keys plus ``"sparse"`` (the selection
        record and training extras, JSON-native) and ``"target_slot"``.

        Nothing in selection or install draws from ``rng``, ``distill_rng``
        or the global RNG.  On an exception after install the slot is
        discarded (never left trainable); a divergence returns normally, the
        slot frozen, and the runner rolls back.
        """
        cfg = self.sparse_config
        # 1. pairs and argument checks
        task_pairs = self._resolve_example_pairs(task_examples)
        retention_pairs = self._resolve_example_pairs(retention_examples or [])
        if not task_pairs:
            raise ValueError("task_examples must be non-empty")
        if float(lora_b_lr_scale) != 1.0:
            raise ValueError(
                f"sparse slots have no lora_B to rescale (lora_b_lr_scale={lora_b_lr_scale}); "
                "run with isolation_lr_compensation off (--no-isolation-lr-compensation)"
            )
        if stage is None:
            raise ValueError(
                "SparseDeltaBackbone._tune needs stage= (the runner passes it when the "
                "backbone sets tune_wants_stage)"
            )
        stage = int(stage)
        other = self._resolve_example_pairs(other_pairs or [])
        if cfg.select == "contrast" and not other:
            raise ValueError(
                "sparse contrast selection needs other_pairs (the runner passes them when the "
                "backbone sets tune_wants_other_pairs)"
            )
        # 2. target
        rank = self._check_rank()
        train_mask = (
            tuple(float(v) for v in self._fixed_rank_mask)
            if self._fixed_rank_mask is not None else (1.0,) * rank
        )
        if len(train_mask) != rank:
            raise RuntimeError(f"training mask has {len(train_mask)} entries for rank {rank}")
        on = [i for i in range(rank) if train_mask[i] != 0.0]
        empty = [i for i in range(rank) if all(w.slots[i] is None for w in self.wrappers.values())]
        targets = [i for i in on if i >= int(frozen_rank) and i in empty]
        if len(targets) != 1:
            raise RuntimeError(
                f"sparse tune needs exactly one empty slot switched on at index >= "
                f"frozen_rank={int(frozen_rank)}; found {targets} (slots on: {on}, empty: {empty})"
            )
        target = int(targets[0])
        # 3. the training generator (LoRA's)
        rng = torch.Generator().manual_seed(int(seed))
        # 4. frozen slots (snapshot raises while a slot is being trained)
        entry_state = self.snapshot_adapter(name="_tune_entry")
        frozen_digests = {i: s.digest() for i, s in enumerate(entry_state.slots) if s is not None}
        del entry_state
        # 5. the peak-memory window starts where LoRA's does
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        # 6. KL distill cache (teacher: the entry adapter, the target empty)
        distill_pairs = self._resolve_example_pairs(distill_examples or [])
        distill_cache: list[dict[str, Any]] = []
        distill_before: dict[str, float] = {}
        if distill_pairs:
            distill_cache, distill_before = self._build_distill_cache(
                distill_pairs, topk=int(distill_topk),
                positions=str(distill_positions), max_length=max_length,
            )
        distill_on = bool(distill_cache) and float(distill_weight) > 0.0
        distill_rng = (
            torch.Generator().manual_seed(int(seed) + 7907) if distill_on else None
        )
        distill_history: list[float] = []
        # 7. before-scores (eval)
        score_bs = max(1, int(score_batch_size))
        before_task = self.score_examples(
            task_pairs, batch_size=score_bs, max_length=max_length
        )["loss"]
        before_ret = (
            self.score_examples(
                retention_pairs, batch_size=score_bs, max_length=max_length
            )["loss"]
            if retention_pairs else float("nan")
        )
        # 8. selection (train mode, then eval), its own peak-memory phase
        peak_pre = float(self.vram_report()["model_peak_gb"])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        selector = SparseMaskSelector(self, cfg, max_length=max_length)
        idx_by_key, sel = selector.select(
            task_pairs, other_pairs=other, target=target, seed=int(seed), cache=self._mask_cache,
        )
        peak_sel = float(sel.get("selection_peak_vram_gb", 0.0))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # 9. install (the install-time disjointness check)
        params = self._install_slot(target, idx_by_key)
        anchor_history: list[float] = []
        try:
            if not params:
                raise RuntimeError("sparse selection chose no entries")
            # 10. optimizer and anchor
            optimizer = torch.optim.AdamW(
                params, lr=float(lr), weight_decay=float(weight_decay)
            )
            anchor_on = (
                anchor_state is not None
                and float(anchor_weight) > 0.0
                and isinstance(anchor_state, SparseAdapterState)
                and int(anchor_state.rank) == rank
            )
            # 11. LoRA's step loop (minus the frozen-rank handling: frozen
            # slots are plain tensors and get no gradient)
            self.model.train()
            history: list[float] = []
            steps_done = 0
            diverged = False
            t0 = time.perf_counter()
            for step in range(int(steps)):
                optimizer.zero_grad(set_to_none=True)
                idx = torch.randint(
                    0, len(task_pairs), (min(int(batch_size), len(task_pairs)),),
                    generator=rng,
                ).tolist()
                task_batch_pairs = [task_pairs[i] for i in idx]
                task_batch = self.collate_pairs(task_batch_pairs, max_length=max_length)
                out = self.model(**task_batch)
                task_loss = out.loss
                history.append(float(task_loss.detach().cpu()))
                if not math.isfinite(history[-1]):
                    diverged = True
                    del out, task_loss
                    break
                task_loss.backward()
                del out, task_loss
                if retention_pairs and float(retention_weight) > 0.0:
                    r_idx = torch.randint(
                        0, len(retention_pairs),
                        (min(int(batch_size), len(retention_pairs)),),
                        generator=rng,
                    ).tolist()
                    r_batch = self.collate_pairs(
                        [retention_pairs[i] for i in r_idx], max_length=max_length
                    )
                    r_out = self.model(**r_batch)
                    (float(retention_weight) * r_out.loss).backward()
                    del r_out
                if distill_on:
                    d_idx = int(
                        torch.randint(
                            0, len(distill_cache), (1,), generator=distill_rng
                        ).item()
                    )
                    d_loss = self._distill_forward(distill_cache[d_idx])
                    distill_history.append(float(d_loss.detach().cpu()))
                    if not math.isfinite(distill_history[-1]):
                        diverged = True
                        del d_loss
                        break
                    (float(distill_weight) * d_loss).backward()
                    del d_loss
                if anchor_on:
                    # v0 = 0: the anchor state's target slot is empty.
                    penalty = 0.0
                    for p in params:
                        penalty = penalty + torch.mean(p ** 2)
                    anchor_history.append(float(penalty.detach().cpu()))
                    (float(anchor_weight) * penalty).backward()
                if float(grad_clip) > 0:
                    nn.utils.clip_grad_norm_(params, float(grad_clip))
                optimizer.step()
                steps_done = step + 1
            # 12. eval and after-scores
            self.model.eval()
            seconds = float(time.perf_counter() - t0)
            optimizer.zero_grad(set_to_none=True)
            after_task = self.score_examples(
                task_pairs, batch_size=score_bs, max_length=max_length
            )["loss"]
            after_ret = (
                self.score_examples(
                    retention_pairs, batch_size=score_bs, max_length=max_length
                )["loss"]
                if retention_pairs else float("nan")
            )
            distill_after = (
                self._score_distill_cache(distill_cache) if distill_cache else {}
            )
        except BaseException:
            self.model.eval()
            self._discard_slot(target)
            raise
        with torch.no_grad():
            flat = torch.cat([p.detach().reshape(-1).abs().float() for p in params])
            values_abs_mean = float(flat.mean()) if int(flat.numel()) else 0.0
            values_abs_max = float(flat.max()) if int(flat.numel()) else 0.0
            del flat
        self._step_counter += int(steps_done)
        # Freeze: plain tensors, new versions, the slot's meta.
        self._freeze_slot(
            target,
            {
                "stage": int(stage),
                "select": str(cfg.select),
                "seed": int(seed),
                "lr": float(lr),
                "steps": int(steps_done),
                "mask_digest": str(sel["mask_digest"]),
                "budget": int(sel["n_values"]),
            },
        )
        after_state = self.snapshot_adapter(name="_tune_after")
        changed = [
            i for i, d in frozen_digests.items()
            if after_state.slots[i] is None or after_state.slots[i].digest() != d
        ]
        if changed:
            raise RuntimeError(f"sparse tune changed frozen slots {changed}")
        after_state.check_disjoint()
        trained = after_state.slots[target]
        if trained is None or trained.mask_digest() != sel["mask_digest"]:
            raise RuntimeError("the trained slot's support differs from the selected one")
        report = self.vram_report()
        peak_train = float(report["model_peak_gb"])
        sparse = dict(sel)
        sparse.update(
            {
                "stage": int(stage),
                "values_abs_mean": values_abs_mean,
                "values_abs_max": values_abs_max,
                "frozen_slot_digests_unchanged": True,
                "frozen_slots": sorted(int(i) for i in frozen_digests),
                "slot_digest": trained.digest(),
                "anchor_applied": bool(anchor_on),
                "anchor_penalty_history": [float(v) for v in anchor_history],
                "phase_peak_vram_gb": {
                    "pre_selection": peak_pre, "selection": peak_sel, "train": peak_train,
                },
            }
        )
        extra: dict[str, Any] = {}
        if int(frozen_rank) > 0:
            extra["frozen_rank"] = int(frozen_rank)
        if distill_pairs:
            nan = float("nan")
            extra.update(
                {
                    "distill_pairs": int(len(distill_cache)),
                    "distill_weight": float(distill_weight),
                    "distill_topk": int(distill_topk),
                    "distill_positions": str(distill_positions),
                    "distill_n_positions": int(distill_after.get("n_positions", 0)),
                    "distill_n_prompt_positions": int(
                        distill_after.get("n_prompt_positions", 0)
                    ),
                    "distill_loss_before": float(distill_before.get("mean", nan)),
                    "distill_loss_after": float(distill_after.get("mean", nan)),
                    "distill_loss_after_prompt": float(distill_after.get("prompt", nan)),
                    "distill_loss_after_completion": float(
                        distill_after.get("completion", nan)
                    ),
                    "distill_loss_history": distill_history,
                }
            )
        return {
            **extra,
            "steps": int(steps_done),
            "diverged": bool(diverged),
            "n_params": int(self.n_adapter_params()),
            "task_loss_before": float(before_task),
            "task_loss_after": float(after_task),
            "retention_loss_before": float(before_ret),
            "retention_loss_after": float(after_ret),
            "loss_history": history,
            "seconds": seconds,
            # The LoRA window's peak (reset at step 5), taken over the phases.
            "peak_vram_gb": float(max(peak_pre, peak_sel, peak_train)),
            "sparse": sparse,
            "target_slot": target,
        }


__all__ = [
    "SPARSE_KIND",
    "SPARSE_FORMAT",
    "SPARSE_SELECTS",
    "SPARSE_DECODES",
    "SparseConfig",
    "SparseSlot",
    "SparseAdapterState",
    "SparseDeltaLinearWrapper",
    "SparseMaskSelector",
    "SparseDeltaBackbone",
    "overlap_count",
    "module_type",
    "input_group",
    "mask_digest_of",
    "capped_take",
    "stream_capped_topk",
    "struct_bytes",
    "dense_slot_responses",
    "gather_error",
]
