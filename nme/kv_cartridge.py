"""Per-stage KV-cache cartridges behind the stage-routed runner (zero weight updates).

A cartridge *slot* is a per-layer prefix of post-RoPE keys and values (plus an
optional Attention-Matching bias ``beta``) that every attention layer of the
frozen base reads in front of the prompt.  ``KvCartridgeBackbone`` plugs slots
into the existing ``stage_isolation="route"`` runner by reading one rank
component as one slot (``--isolation-rank 1``): the runner's rank masks, router,
``stage_blocks.json``, pending block, snapshot/rollback and gates are unchanged.

Mechanics (transformers 5.27):

* ``register_cartridge_attention`` registers the attention function *and*
  ``sdpa_mask`` under ``"cartridge_sdpa"`` (without the mask registration
  masking_utils hands a custom name ``attention_mask=None`` and silently drops
  left padding).  It must run before ``from_pretrained``.
* ``cartridge_attention_forward``: when no row of the batch has an active,
  non-empty slot it returns ``sdpa_attention_forward(...)`` unchanged, so the
  frozen path (v0 = one empty slot, general-routed batches) is the plain sdpa
  model bit for bit.  Otherwise it prepends each row's prefix (cast to the key
  dtype), materialises the causal mask when HF passes None, and masks the
  prefix columns a row does not own.  Rows with an AM ``beta`` get a float mask
  in the query dtype, one SDPA call per KV-head group (mask head dim 1, never
  ``num_key_value_heads``).  A row with two active slots raises
  (``supports_multi_slot_rows = False``) unless ``enable_multi_slot`` was
  called: then the row reads one slot concatenated from them
  (``concat_slots``), so the attention function never sees two.
* A hook on ``model.model.rotary_emb.forward`` adds the row's slot
  ``logical_len`` to its RoPE positions (bypassed when no slot is active).

Mask precedence (per forward): ``fixed_rank_mask`` > routed rows
(``route_masks`` always returns rows when a router is installed) > default
(every non-empty slot on).

``doc_gate`` (default off) switches a slot off in every routed row whose
prompt already contains that slot's own API excerpt verbatim: the model then
reads the document from the prompt only.  Slots of other documents stay on.
It never applies under ``fixed_rank_mask``.

A slot's recorded ``doc_sha256`` is checked against its stage's current
document when the slot is loaded and whenever it is active in a routed row,
whether or not ``doc_gate`` is on.  A stale slot raises instead of being
served silently; slots that record no document are left alone.

``_tune`` builds the one empty slot the training mask turns on (index >=
``frozen_rank``) from the stage's doc (``api_excerpt(stage)`` in a leading
system turn): ``kv_full`` (whole doc), ``kv_trunc`` (first p doc tokens) or
``am`` (Attention Matching compaction to p keys per layer and KV head), then
optionally trains it with top-k KL against the doc teacher (the frozen base
reading doc + prompt, every slot off).  The runner passes ``stage=`` because
``tune_wants_stage`` is set.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from nme.hybrid_backbone import (
    HybridBackboneConfig,
    HybridLlmBackbone,
    chunked_topk_kl_loss,
)

CARTRIDGE_ATTN = "cartridge_sdpa"
CARTRIDGE_KIND = "kv_cartridge"
CARTRIDGE_FORMAT_VERSION = 1
CARTRIDGE_INITS = ("kv_full", "kv_trunc", "am")
CARTRIDGE_TRAIN_MODES = ("none", "kl")
CARTRIDGE_DISTILL_POSITIONS = ("completion", "all")
DOC_HEADER = "Repository API you must use (real code from this repo):"
# The held-out KL probe's user turn (repeat-prefill: answered with the doc).
HELDOUT_REQUEST = "Repeat the previous context exactly."
_RUNTIME_ATTR = "_nme_cartridge_runtime"
_ROPE_HOOKED_ATTR = "_nme_cartridge_rope_hooked"
_MIN_LOGP = -100.0
_AM_W_MIN = 1e-12


# ---------------------------------------------------------------------------
# Config / state
# ---------------------------------------------------------------------------
@dataclass
class CartridgeConfig:
    """How ``_tune`` builds (and optionally trains) a stage's slot.

    ``p`` is the slot length for ``kv_trunc``/``am`` (clamped to the doc
    length; ``kv_full`` always uses the whole doc).  ``max_queries`` caps the
    AM reference queries per KV head.  ``doc_text`` maps a stage to its API
    excerpt (default ``nme.hybrid_repo_api.api_excerpt``; tests pass short
    docs).  ``measure_kl`` builds the teacher cache for untrained slots too,
    to report ``kl_blind``/``kl_before``.
    """

    init: str = "am"
    p: int = 352
    train: str = "none"
    max_queries: int = 8192
    distill_topk: int = 64
    distill_positions: str = "all"
    n_frozen: int = 1
    am_nnls_iters: int = 500
    query_seed: int = 0
    measure_kl: bool = True
    doc_text: Callable[[int], str] | None = None

    def __post_init__(self) -> None:
        if self.init not in CARTRIDGE_INITS:
            raise ValueError(f"unknown cartridge init {self.init!r}; expected one of {CARTRIDGE_INITS}")
        if self.train not in CARTRIDGE_TRAIN_MODES:
            raise ValueError(
                f"unknown cartridge train {self.train!r}; expected one of {CARTRIDGE_TRAIN_MODES}"
            )
        if self.distill_positions not in CARTRIDGE_DISTILL_POSITIONS:
            raise ValueError(
                f"unknown cartridge distill positions {self.distill_positions!r}; "
                f"expected one of {CARTRIDGE_DISTILL_POSITIONS}"
            )
        if int(self.p) < 1 or int(self.n_frozen) < 0 or int(self.max_queries) < 1:
            raise ValueError("cartridge p and max_queries must be >= 1, n_frozen >= 0")
        if int(self.distill_topk) < 1:
            raise ValueError("cartridge distill_topk must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """JSON-native settings (the ``doc_text`` override is reported as a flag)."""
        return {
            "init": str(self.init),
            "p": int(self.p),
            "train": str(self.train),
            "max_queries": int(self.max_queries),
            "distill_topk": int(self.distill_topk),
            "distill_positions": str(self.distill_positions),
            "n_frozen": int(self.n_frozen),
            "am_nnls_iters": int(self.am_nnls_iters),
            "query_seed": int(self.query_seed),
            "measure_kl": bool(self.measure_kl),
            "custom_doc_text": self.doc_text is not None,
        }


def _tensor_digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        x = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()[:16]


@dataclass
class CartridgeSlot:
    """One cartridge: per-layer keys/values ``[Hkv, p, head_dim]`` (post-RoPE,
    fp32), optional AM bias ``beta`` ``[Hkv, p]``, and the RoPE offset
    ``logical_len`` it gives the prompt (fixed at init: kv_full -> T,
    kv_trunc -> p, am -> T; training never changes it).  The first
    ``n_frozen`` entries (the attention sink) are never trained."""

    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    beta: list[torch.Tensor] | None = None
    logical_len: int = 0
    n_frozen: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.keys or len(self.keys) != len(self.values):
            raise ValueError("cartridge slot needs one key and one value tensor per layer")
        shape = tuple(self.keys[0].shape)
        if len(shape) != 3:
            raise ValueError(f"cartridge keys must be [Hkv, p, head_dim], got {shape}")
        for k, v in zip(self.keys, self.values):
            if tuple(k.shape) != shape or tuple(v.shape) != shape:
                raise ValueError(
                    f"cartridge slot layers disagree: {tuple(k.shape)} / {tuple(v.shape)} vs {shape}"
                )
        if self.beta is not None:
            if len(self.beta) != len(self.keys):
                raise ValueError("cartridge beta needs one tensor per layer")
            for b in self.beta:
                if tuple(b.shape) != shape[:2]:
                    raise ValueError(f"cartridge beta must be [Hkv, p] = {shape[:2]}, got {tuple(b.shape)}")
        self.logical_len = int(self.logical_len)
        self.n_frozen = int(self.n_frozen)
        if self.logical_len < self.p:
            raise ValueError(
                f"cartridge logical_len {self.logical_len} < p {self.p}: the prompt would "
                "overlap the slot's key positions"
            )
        if not 0 <= self.n_frozen <= self.p:
            raise ValueError(f"cartridge n_frozen {self.n_frozen} outside [0, p={self.p}]")

    @property
    def p(self) -> int:
        return int(self.keys[0].shape[1])

    @property
    def n_layers(self) -> int:
        return int(len(self.keys))

    @property
    def n_kv_heads(self) -> int:
        return int(self.keys[0].shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.keys[0].shape[2])

    @property
    def has_beta(self) -> bool:
        return self.beta is not None

    def layer_kv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return (
            self.keys[layer],
            self.values[layer],
            None if self.beta is None else self.beta[layer],
        )

    def n_values(self) -> int:
        n = sum(int(k.numel()) + int(v.numel()) for k, v in zip(self.keys, self.values))
        if self.beta is not None:
            n += sum(int(b.numel()) for b in self.beta)
        return int(n)

    def clone(self, *, device: Any = "cpu") -> "CartridgeSlot":
        """Deep copy (fp32, on ``device``); never shares storage with ``self``."""

        def cp(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to(device=device, dtype=torch.float32, copy=True)

        return CartridgeSlot(
            keys=[cp(k) for k in self.keys],
            values=[cp(v) for v in self.values],
            beta=None if self.beta is None else [cp(b) for b in self.beta],
            logical_len=int(self.logical_len),
            n_frozen=int(self.n_frozen),
            meta=copy.deepcopy(self.meta),
        )

    def digest(self) -> str:
        parts = list(self.keys) + list(self.values) + list(self.beta or [])
        return _tensor_digest(parts)

    def summary(self) -> dict[str, Any]:
        """JSON-native description (meta plus shapes and a content digest)."""
        out = copy.deepcopy(self.meta)
        out.update(
            {
                "p": int(self.p),
                "logical_len": int(self.logical_len),
                "n_frozen": int(self.n_frozen),
                "n_layers": int(self.n_layers),
                "n_kv_heads": int(self.n_kv_heads),
                "head_dim": int(self.head_dim),
                "has_beta": bool(self.has_beta),
                "n_values": int(self.n_values()),
                "digest": self.digest(),
            }
        )
        return out

    def to_payload(self) -> dict[str, Any]:
        return {
            "keys": [k.detach().to("cpu", torch.float32).contiguous() for k in self.keys],
            "values": [v.detach().to("cpu", torch.float32).contiguous() for v in self.values],
            "beta": None if self.beta is None else [
                b.detach().to("cpu", torch.float32).contiguous() for b in self.beta
            ],
            "logical_len": int(self.logical_len),
            "n_frozen": int(self.n_frozen),
            "meta": copy.deepcopy(self.meta),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "CartridgeSlot":
        beta = payload.get("beta")
        return cls(
            keys=[torch.as_tensor(k, dtype=torch.float32).clone() for k in payload["keys"]],
            values=[torch.as_tensor(v, dtype=torch.float32).clone() for v in payload["values"]],
            beta=None if beta is None else [torch.as_tensor(b, dtype=torch.float32).clone() for b in beta],
            logical_len=int(payload["logical_len"]),
            n_frozen=int(payload.get("n_frozen", 1)),
            meta=dict(payload.get("meta", {})),
        )


def shift_keys(keys: torch.Tensor, inv_freq: torch.Tensor, delta: int) -> torch.Tensor:
    """Post-RoPE keys ``[..., head_dim]`` moved ``delta`` positions later
    (transformers' half-split rotary layout)."""
    if int(delta) == 0:
        return keys
    angle = float(delta) * inv_freq.to(device=keys.device, dtype=torch.float64)
    angle = torch.cat([angle, angle])
    cos, sin = angle.cos().to(keys.dtype), angle.sin().to(keys.dtype)
    a, b = keys.chunk(2, dim=-1)
    return keys * cos + torch.cat([-b, a], dim=-1) * sin


def concat_slots(slots, inv_freq: torch.Tensor, *, drop_later_sinks: bool = False) -> CartridgeSlot:
    """One slot that reads as the given slots back to back.

    Slot ``i``'s keys move past the ``logical_len`` of the slots before it, so
    the last slot keeps its distance to the prompt and earlier ones sit
    further away, as consecutive documents would.  A slot without ``beta``
    gets a zero bias when another has one.  ``drop_later_sinks`` leaves out
    the ``n_frozen`` leading (attention sink) entries of every slot but the
    first, which each slot otherwise brings along.
    """
    slots = list(slots)
    if not slots:
        raise ValueError("concat_slots needs at least one slot")
    any_beta = any(s.has_beta for s in slots)
    offsets, total = [], 0
    for s in slots:
        offsets.append(total)
        total += int(s.logical_len)
    skip = [int(s.n_frozen) if drop_later_sinks and i else 0 for i, s in enumerate(slots)]
    keys, values, beta = [], [], []
    for layer in range(slots[0].n_layers):
        kk, vv, bb = [], [], []
        for s, off, cut in zip(slots, offsets, skip):
            k, v, b = s.layer_kv(layer)
            kk.append(shift_keys(k, inv_freq, off)[:, cut:])
            vv.append(v[:, cut:])
            if any_beta:
                bb.append((k.new_zeros(k.shape[:2]) if b is None else b)[:, cut:])
        keys.append(torch.cat(kk, dim=1))
        values.append(torch.cat(vv, dim=1))
        if any_beta:
            beta.append(torch.cat(bb, dim=1))
    return CartridgeSlot(
        keys=keys, values=values, beta=beta if any_beta else None, logical_len=total,
        n_frozen=int(slots[0].n_frozen),
        meta={"concat_of": [s.digest() for s in slots], "drop_later_sinks": bool(drop_later_sinks)},
    )


@dataclass
class CartridgeState:
    """CPU snapshot of a cartridge backbone: one entry per rank component
    (``None`` = empty slot).  Duck-types the parts of ``AdapterState`` the
    runner and driver read (``rank``, ``step``, ``name``, ``clone``,
    ``n_params``)."""

    name: str = ""
    slots: list[CartridgeSlot | None] = field(default_factory=list)
    step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    kind = CARTRIDGE_KIND

    @property
    def rank(self) -> int:
        return int(len(self.slots))

    def clone(self, *, name: str | None = None) -> "CartridgeState":
        return CartridgeState(
            name=self.name if name is None else str(name),
            slots=[None if s is None else s.clone(device="cpu") for s in self.slots],
            step=int(self.step),
            metadata=copy.deepcopy(self.metadata),
        )

    def n_params(self) -> int:
        return int(sum(s.n_values() for s in self.slots if s is not None))

    def has_trained_weights(self) -> bool:
        """True when any slot is non-empty (built from a doc and/or trained)."""
        return any(s is not None for s in self.slots)

    def summary(self) -> dict[str, Any]:
        return {
            "kind": CARTRIDGE_KIND,
            "name": str(self.name),
            "rank": int(self.rank),
            "step": int(self.step),
            "n_params": int(self.n_params()),
            "slots": [None if s is None else s.summary() for s in self.slots],
        }

    def to_payload(self) -> dict[str, Any]:
        """``torch.save`` payload; tensors and primitives only (``weights_only``)."""
        return {
            "kind": CARTRIDGE_KIND,
            "format_version": int(CARTRIDGE_FORMAT_VERSION),
            "name": str(self.name),
            "step": int(self.step),
            "metadata": copy.deepcopy(self.metadata),
            "slots": [None if s is None else s.to_payload() for s in self.slots],
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "CartridgeState":
        if payload.get("kind") != CARTRIDGE_KIND:
            raise ValueError(f"not a cartridge payload (kind={payload.get('kind')!r})")
        version = int(payload.get("format_version", 0))
        if version != CARTRIDGE_FORMAT_VERSION:
            raise ValueError(f"unsupported cartridge format_version {version}")
        return cls(
            name=str(payload.get("name", "")),
            slots=[None if s is None else CartridgeSlot.from_payload(s) for s in payload["slots"]],
            step=int(payload.get("step", 0)),
            metadata=dict(payload.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Attention function + RoPE hook
# ---------------------------------------------------------------------------
def _sdpa(module, query, key, value, attention_mask, **kwargs):
    """transformers' ``sdpa_attention_forward`` (module-level indirection so
    tests can observe the masks it receives)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def register_cartridge_attention() -> None:
    """Register ``"cartridge_sdpa"`` with transformers (idempotent).

    Both the attention function and ``sdpa_mask`` are registered: a custom
    attention name missing from ``AttentionMaskInterface`` gets
    ``attention_mask=None`` (left padding silently dropped).  Call before
    ``from_pretrained(attn_implementation="cartridge_sdpa")``, which raises
    ``KeyError`` for unregistered names.
    """
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(CARTRIDGE_ATTN, cartridge_attention_forward)
    AttentionMaskInterface.register(CARTRIDGE_ATTN, sdpa_mask)


class _CartridgeRuntime:
    """Per-model state the attention function and the RoPE hook read: which
    slot each batch row uses (asked of the owning backbone at call time), an
    optional capture callback, and counters."""

    def __init__(self, owner: "KvCartridgeBackbone"):
        self._owner = weakref.ref(owner)
        self.capture: Callable[..., None] | None = None
        self.stats = {"forwards": 0, "forwards_with_slots": 0, "mixed_forwards": 0}

    def rows(self, batch_size: int):
        owner = self._owner()
        if owner is None:
            return None
        return owner._active_slot_rows(int(batch_size))

    def offsets(self, batch_size: int) -> list[int] | None:
        rows = self.rows(batch_size)
        self.stats["forwards"] += 1
        if rows is None:
            return None
        self.stats["forwards_with_slots"] += 1
        if any(r is None for r in rows):
            self.stats["mixed_forwards"] += 1
        return [0 if r is None else int(r.logical_len) for r in rows]


def cartridge_attention_forward(module, query, key, value, attention_mask, **kwargs):
    """``"cartridge_sdpa"``: sdpa with each batch row's cartridge prefix."""
    runtime = getattr(module, _RUNTIME_ATTR, None)
    rows = runtime.rows(int(query.shape[0])) if runtime is not None else None
    if runtime is not None and runtime.capture is not None:
        if rows is not None:
            raise RuntimeError("cartridge capture forward ran with a slot active")
        runtime.capture(module, query, key, value)
    if rows is None:
        return _sdpa(module, query, key, value, attention_mask, **kwargs)
    return _prefixed_attention(module, query, key, value, attention_mask, rows, **kwargs)


def _prefixed_attention(module, query, key, value, attention_mask, rows, **kwargs):
    bsz, n_q_heads, q_len, head_dim = (int(x) for x in query.shape)
    n_kv_heads = int(key.shape[1])
    kv_len = int(key.shape[2])
    if n_q_heads % n_kv_heads:
        raise RuntimeError(f"query heads {n_q_heads} not a multiple of KV heads {n_kv_heads}")
    group = n_q_heads // n_kv_heads
    layer = int(module.layer_idx)
    device = query.device
    active = [(i, s) for i, s in enumerate(rows) if s is not None]
    prefix_len = max(int(s.p) for _i, s in active)
    by_slot: dict[int, tuple] = {}

    def slot_kv(slot):
        got = by_slot.get(id(slot))
        if got is None:
            k, v, b = slot.layer_kv(layer)
            if int(k.shape[0]) != n_kv_heads or int(k.shape[2]) != head_dim:
                raise RuntimeError(
                    f"cartridge slot shape {tuple(k.shape)} does not fit layer {layer} "
                    f"({n_kv_heads} KV heads, head_dim {head_dim})"
                )
            got = (
                k.to(device=device, dtype=key.dtype),
                v.to(device=device, dtype=value.dtype),
                None if b is None else b.to(device=device, dtype=torch.float32),
            )
            by_slot[id(slot)] = got
        return got

    any_beta = any(s.has_beta for _i, s in active)
    uniform = len(active) == bsz and all(s is active[0][1] for _i, s in active)
    if uniform:
        k0, v0, b0 = slot_kv(active[0][1])
        pk = k0.unsqueeze(0).expand(bsz, -1, -1, -1)
        pv = v0.unsqueeze(0).expand(bsz, -1, -1, -1)
        visible = torch.ones(bsz, prefix_len, dtype=torch.bool, device=device)
        beta = None if b0 is None else b0.unsqueeze(0).expand(bsz, -1, -1)
    else:
        pk = key.new_zeros(bsz, n_kv_heads, prefix_len, head_dim)
        pv = value.new_zeros(bsz, n_kv_heads, prefix_len, head_dim)
        visible = torch.zeros(bsz, prefix_len, dtype=torch.bool, device=device)
        beta = (
            torch.zeros(bsz, n_kv_heads, prefix_len, dtype=torch.float32, device=device)
            if any_beta else None
        )
        for i, slot in active:
            k, v, b = slot_kv(slot)
            p = int(slot.p)
            pk[i, :, :p] = k
            pv[i, :, :p] = v
            visible[i, :p] = True
            if b is not None:
                beta[i, :, :p] = b
    if attention_mask is None:
        # HF skips the mask for an unpadded causal batch; with a prefix it
        # must exist (lower-right aligned: prefill q == kv, decode q == 1).
        base = torch.ones(q_len, kv_len, dtype=torch.bool, device=device).tril(kv_len - q_len)
        base = base[None, None].expand(bsz, 1, q_len, kv_len)
    else:
        if attention_mask.dtype != torch.bool:
            raise TypeError(
                f"cartridge attention expects a bool mask (sdpa_mask), got {attention_mask.dtype}"
            )
        base = attention_mask.expand(bsz, -1, q_len, kv_len)
    heads = int(base.shape[1])
    pre = visible[:, None, None, :].expand(bsz, heads, q_len, prefix_len)
    mask = torch.cat([pre, base], dim=-1)
    full_k = torch.cat([pk, key], dim=2)
    full_v = torch.cat([pv, value], dim=2)
    kwargs["is_causal"] = False
    if beta is None:
        return _sdpa(module, query, full_k, full_v, mask, **kwargs)
    if heads != 1:
        raise RuntimeError("cartridge beta needs a head-shared base mask")
    # AM bias: an additive float mask in the query dtype.  One SDPA call per
    # KV-head group (query heads h*group .. h*group+group-1 read KV head h, the
    # repeat_kv order) with a [B, 1, q, P+kv] mask, so no [B, Hkv, ...] mask
    # ever reaches sdpa and the transient stays 1/Hkv of a per-head mask.
    neg = torch.finfo(query.dtype).min
    outs = []
    for h in range(n_kv_heads):
        fmask = torch.zeros(bsz, 1, q_len, prefix_len + kv_len, dtype=query.dtype, device=device)
        fmask[..., :prefix_len] = beta[:, h, None, None, :].to(query.dtype)
        fmask = fmask.masked_fill(~mask, neg)
        out_h, _ = _sdpa(
            module,
            query[:, h * group:(h + 1) * group],
            full_k[:, h:h + 1],
            full_v[:, h:h + 1],
            fmask,
            **kwargs,
        )
        outs.append(out_h)
    return torch.cat(outs, dim=2), None


def _find_rotary(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", None)
    rot = getattr(inner, "rotary_emb", None) if inner is not None else None
    if rot is not None:
        return rot
    found = [m for name, m in model.named_modules() if name.endswith("rotary_emb")]
    if len(found) != 1:
        raise RuntimeError(f"expected one rotary_emb module, found {len(found)}")
    return found[0]


def _install_rope_offset(model: nn.Module, runtime: _CartridgeRuntime) -> None:
    """Add each row's slot ``logical_len`` to its RoPE positions (idempotent;
    the hook reads the runtime attached to the rotary module at call time)."""
    rot = _find_rotary(model)
    setattr(rot, _RUNTIME_ATTR, runtime)
    if getattr(rot, _ROPE_HOOKED_ATTR, False):
        return
    orig = rot.forward

    def forward(x, position_ids, *args, **kwargs):
        rt = getattr(rot, _RUNTIME_ATTR, None)
        offsets = rt.offsets(int(x.shape[0])) if rt is not None else None
        if offsets is None:
            return orig(x, position_ids, *args, **kwargs)
        off = torch.as_tensor(offsets, dtype=position_ids.dtype, device=position_ids.device)
        return orig(x, position_ids + off[:, None], *args, **kwargs)

    rot.forward = forward
    setattr(rot, _ROPE_HOOKED_ATTR, True)


def _attach_runtime(model: nn.Module, runtime: _CartridgeRuntime) -> int:
    register_cartridge_attention()
    cfg = getattr(model, "config", None)
    if getattr(cfg, "_attn_implementation", None) != CARTRIDGE_ATTN:
        model.set_attn_implementation(CARTRIDGE_ATTN)
    n = 0
    for module in model.modules():
        if hasattr(module, "layer_idx") and hasattr(module, "num_key_value_groups"):
            setattr(module, _RUNTIME_ATTR, runtime)
            n += 1
    expected = int(getattr(cfg, "num_hidden_layers", n))
    if n != expected or n == 0:
        raise RuntimeError(f"found {n} attention modules for {expected} layers")
    _install_rope_offset(model, runtime)
    return n


# ---------------------------------------------------------------------------
# Attention Matching (closed form, CPU fp32)
# ---------------------------------------------------------------------------
def _nnls_mu(M: torch.Tensor, target: torch.Tensor, iters: int) -> torch.Tensor:
    """``min ||M w - target||, w >= 0`` by multiplicative updates (M, target >= 0)."""
    mtt = M.T @ target
    mtm = M.T @ M
    w = torch.full(
        (int(M.shape[1]),),
        float(target.sum()) / max(float(M.sum()), float(torch.finfo(torch.float32).tiny)),
        dtype=M.dtype,
    )
    for _ in range(int(iters)):
        w = w * mtt / (mtm @ w).clamp_min(1e-30)
    return w


def am_compact_head(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    p: int,
    *,
    scaling: float,
    n_frozen: int = 1,
    nnls_iters: int = 500,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compact one (layer, KV head) block of ``T`` keys to ``p``.

    ``queries`` ``[n, d]`` (post-RoPE reference queries of the KV head's query
    group), ``keys``/``values`` ``[T, d]``.  Keys: the ``p`` highest by RMS
    attention over the queries (the first ``n_frozen`` always kept); ``beta =
    log w`` with ``w >= 1e-12`` from NNLS on the attention mass; values ``C_v``
    by least squares (``gelsd``) on the block's local attention output.
    Everything on CPU in fp32.  Returns ``(keys_p, values_p, beta, stats)``.
    """
    Q = queries.detach().to("cpu", torch.float32)
    K = keys.detach().to("cpu", torch.float32)
    V = values.detach().to("cpu", torch.float32)
    T = int(K.shape[0])
    p = min(int(p), T)
    S = (Q @ K.T) * float(scaling)
    E = torch.exp(S - S.amax(dim=1, keepdim=True))
    target = E.sum(dim=1)
    A = E / target[:, None]
    score = A.pow(2).mean(dim=0).sqrt()
    if n_frozen > 0:
        score[: int(n_frozen)] = float("inf")
    idx = torch.topk(score, p).indices.sort().values
    M = E[:, idx]
    w = _nnls_mu(M, target, nnls_iters).clamp_min(_AM_W_MIN)
    Mw = M * w
    X = Mw / Mw.sum(dim=1, keepdim=True)
    Y = (E @ V) / target[:, None]
    cv = torch.linalg.lstsq(X, Y, driver="gelsd").solution
    beta = torch.log(w)
    if not bool(torch.isfinite(cv).all()):
        raise FloatingPointError("AM least squares gave non-finite values")
    if not bool(torch.isfinite(beta).all()):
        raise FloatingPointError("AM NNLS gave non-finite beta")
    mass_err = float(((M @ w - target).abs() / target).mean())
    out_err = float(((X @ cv - Y).norm(dim=1) / Y.norm(dim=1).clamp_min(1e-30)).mean())
    return K[idx].clone(), cv, beta, {"mass_err": mass_err, "out_err": out_err}


# ---------------------------------------------------------------------------
# Training view
# ---------------------------------------------------------------------------
class _TrainView:
    """A slot whose non-sink keys/values are fp32 ``nn.Parameter``s.  The
    prefix is assembled inside the attention function, so a gradient
    checkpoint recompute rebuilds it from the same parameters."""

    def __init__(self, slot: CartridgeSlot):
        nf = int(slot.n_frozen)
        self.base = slot
        self.n_frozen = nf
        self.logical_len = int(slot.logical_len)
        self.has_beta = slot.has_beta
        self.sink_k = [k[:, :nf].detach() for k in slot.keys]
        self.sink_v = [v[:, :nf].detach() for v in slot.values]
        self.k_params = [nn.Parameter(k[:, nf:].detach().clone()) for k in slot.keys]
        self.v_params = [nn.Parameter(v[:, nf:].detach().clone()) for v in slot.values]

    @property
    def p(self) -> int:
        return int(self.base.p)

    def parameters(self) -> list[nn.Parameter]:
        return list(self.k_params) + list(self.v_params)

    def layer_kv(self, layer: int):
        k = torch.cat([self.sink_k[layer], self.k_params[layer]], dim=1)
        v = torch.cat([self.sink_v[layer], self.v_params[layer]], dim=1)
        beta = None if self.base.beta is None else self.base.beta[layer]
        return k, v, beta

    def export(self, *, meta: dict[str, Any] | None = None) -> CartridgeSlot:
        with torch.no_grad():
            keys = [torch.cat([s, p.detach()], dim=1).clone() for s, p in zip(self.sink_k, self.k_params)]
            values = [torch.cat([s, p.detach()], dim=1).clone() for s, p in zip(self.sink_v, self.v_params)]
        return CartridgeSlot(
            keys=keys,
            values=values,
            beta=None if self.base.beta is None else [b.detach().clone() for b in self.base.beta],
            logical_len=self.logical_len,
            n_frozen=self.n_frozen,
            meta=copy.deepcopy(self.base.meta if meta is None else meta),
        )


def _default_excerpt(stage: int) -> str:
    from nme.hybrid_repo_api import api_excerpt

    return api_excerpt(int(stage))


def _check_binary(mask, rank: int, what: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in mask)
    if len(values) != int(rank):
        raise ValueError(f"{what} has {len(values)} entries for rank {rank}")
    bad = [v for v in values if v not in (0.0, 1.0)]
    if bad:
        raise ValueError(f"{what} must be 0/1 per cartridge slot, got {values}")
    return values


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
class KvCartridgeBackbone(HybridLlmBackbone):
    """Frozen base + per-stage KV cartridge slots, one slot per rank component.

    No LoRA wrappers exist; ``rank == len(slots)``.  v0 is one empty slot, so
    every forward of v0 is the plain sdpa model.  See the module docstring.
    """

    mechanism = CARTRIDGE_KIND
    supports_multi_slot_rows = False

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: HybridBackboneConfig,
        wrappers: dict | None = None,
        *,
        device: torch.device | None = None,
        cart_config: CartridgeConfig | None = None,
    ):
        if wrappers:
            raise ValueError("KvCartridgeBackbone takes no LoRA wrappers")
        if int(config.adapter_rank) != 1:
            raise ValueError(
                f"KvCartridgeBackbone: v0 is one empty slot; adapter_rank must be 1, "
                f"got {config.adapter_rank}"
            )
        # Set before the base __init__, which snapshots v0.
        self.slots: list[CartridgeSlot | None] = [None]
        self._row_slots: list[tuple[float, ...]] | None = None
        self.doc_gate = False
        self._multi_slot: dict[str, bool] | None = None
        self._concat_cache: dict[tuple[int, ...], tuple[list, CartridgeSlot]] = {}
        self.tune_wants_stage = True
        self.cart_config = cart_config or CartridgeConfig()
        self._runtime = _CartridgeRuntime(self)
        super().__init__(model, tokenizer, config, {}, device=device)
        _attach_runtime(self.model, self._runtime)
        mcfg = self.model.config
        self.n_layers = int(mcfg.num_hidden_layers)
        self.n_q_heads = int(mcfg.num_attention_heads)
        self.n_kv_heads = int(mcfg.num_key_value_heads)
        self.head_dim = int(
            getattr(mcfg, "head_dim", None) or int(mcfg.hidden_size) // self.n_q_heads
        )

    # ------------------------------------------------------------------
    # loading
    @classmethod
    def load(
        cls, config: HybridBackboneConfig, cart_config: CartridgeConfig | None = None
    ) -> "KvCartridgeBackbone":
        """Base load (frozen, checkpointing, ``use_cache=False``) with the
        cartridge attention; no wrappers."""
        register_cartridge_attention()
        model, tokenizer = cls._load_base_model(config, attn_implementation=CARTRIDGE_ATTN)
        return cls(model, tokenizer, config, cart_config=cart_config)

    # ------------------------------------------------------------------
    # adapter state
    @property
    def rank(self) -> int:
        return int(len(self.slots))

    def adapter_parameters(self) -> list[nn.Parameter]:
        """None outside a tune: slots are plain tensors; ``_tune`` creates the
        parameters of the slot it trains."""
        return []

    def n_adapter_params(self) -> int:
        return int(sum(s.n_values() for s in self.slots if isinstance(s, CartridgeSlot)))

    def cartridge_stats(self) -> dict[str, int]:
        """Model forwards since load: all, with a slot active, and mixing rows
        with and without a slot (inexact vs frozen on GPU kernels)."""
        return {k: int(v) for k, v in self._runtime.stats.items()}

    def grow_rank(self, k: int = 1, *, seed: int | None = None) -> int:
        if int(k) != 1:
            raise ValueError(
                f"KvCartridgeBackbone grows one slot per stage (isolation_rank 1), got k={k}"
            )
        self.slots.append(None)
        return 1

    def prune_rank(self, k: int = 1, *, min_rank: int = 1) -> int:
        raise NotImplementedError("cartridge slots are never pruned")

    def snapshot_adapter(
        self, *, name: str | None = None, metadata: dict[str, Any] | None = None
    ) -> CartridgeState:
        name = self.active_adapter_name if name is None else str(name)
        slots: list[CartridgeSlot | None] = []
        for s in self.slots:
            if s is not None and not isinstance(s, CartridgeSlot):
                raise RuntimeError("snapshot taken while a slot is being trained")
            slots.append(None if s is None else s.clone(device="cpu"))
        return CartridgeState(
            name=name,
            slots=slots,
            step=int(self._step_counter),
            metadata=dict(metadata or {}),
        )

    def register_adapter(self, name: str, state: CartridgeState | None = None) -> CartridgeState:
        if state is not None and not isinstance(state, CartridgeState):
            raise TypeError(f"expected a CartridgeState, got {type(state).__name__}")
        return super().register_adapter(name, state)

    def load_adapter_state(
        self, state: CartridgeState, *, activate_name: str | None = None
    ) -> None:
        """Replace the slot list (it may shrink: a rollback undoes a grow)."""
        if not isinstance(state, CartridgeState):
            raise TypeError(f"expected a CartridgeState, got {type(state).__name__}")
        if not state.slots:
            raise ValueError("a cartridge state needs at least one slot")
        for i, s in enumerate(state.slots):
            if s is None:
                continue
            if (s.n_layers, s.n_kv_heads, s.head_dim) != (self.n_layers, self.n_kv_heads, self.head_dim):
                raise ValueError(
                    f"cartridge slot shape (layers, kv heads, head_dim) = "
                    f"{(s.n_layers, s.n_kv_heads, s.head_dim)} does not fit this model "
                    f"{(self.n_layers, self.n_kv_heads, self.head_dim)}"
                )
            self._verify_slot_doc(s, i, prefix="cartridge ")
        self.slots = [None if s is None else s.clone(device=self.device) for s in state.slots]
        self._concat_cache = {}
        self._step_counter = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name: CartridgeState | str, path: str | Path) -> None:
        state = (
            self.adapter_bank[state_or_name]
            if isinstance(state_or_name, str) else state_or_name
        )
        if not isinstance(state, CartridgeState):
            raise TypeError(f"expected a CartridgeState, got {type(state).__name__}")
        torch.save(state.to_payload(), str(path))

    @staticmethod
    def load_adapter_file(path: str | Path):
        """A cartridge state for ``"kind": "kv_cartridge"`` files, else the
        LoRA ``AdapterState`` (``HybridLlmBackbone.load_adapter_file``)."""
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and payload.get("kind") == CARTRIDGE_KIND:
            return CartridgeState.from_payload(payload)
        return HybridLlmBackbone.load_adapter_file(path)

    # ------------------------------------------------------------------
    # masks / routing
    @contextmanager
    def fixed_rank_mask(self, mask):
        """One slot set for every row inside the block (None: no-op)."""
        if mask is not None:
            mask = _check_binary(mask, self.rank, "rank mask")
        with super().fixed_rank_mask(mask):
            yield

    def route_masks(self, prompts) -> list[tuple[float, ...]] | None:
        """Per-prompt slot masks; always rows when a router is installed (a
        router's None means every slot on).  None only without a router or
        under a fixed mask."""
        if self.rank_mask_fn is None or self._fixed_rank_mask is not None:
            return None
        rank = int(self.rank)
        rows: list[tuple[float, ...]] = []
        for prompt in prompts:
            mask = self.rank_mask_fn(str(prompt))
            if mask is None:
                rows.append((1.0,) * rank)
                continue
            rows.append(_check_binary(mask, rank, "route mask"))
        if self.doc_gate:
            rows = [self._gate_row(str(p), row) for p, row in zip(prompts, rows)]
        else:
            # Never serve a slot built from another version of its document.
            for row in rows:
                for i in self._on_slots(row):
                    self._verify_slot_doc(self.slots[i], i, prefix="cartridge ")
        return rows

    def _verify_slot_doc(
        self, slot: CartridgeSlot, index: int, *, require: bool = False, prefix: str = ""
    ) -> int | None:
        """The slot's stage after checking its recorded document hash.
        Slots without ``stage``/``doc_sha256`` are skipped unless ``require``."""
        meta = slot.meta
        if "stage" not in meta or "doc_sha256" not in meta:
            if require:
                raise RuntimeError(f"{prefix}slot {index} does not record its document")
            return None
        stage = int(meta["stage"])
        sha = hashlib.sha256(self.doc_text(stage).encode("utf-8")).hexdigest()
        if sha != meta["doc_sha256"]:
            raise RuntimeError(
                f"{prefix}slot {index} was built from another version of stage {stage}'s document"
            )
        return stage

    def _gate_row(self, prompt: str, row: tuple[float, ...]) -> tuple[float, ...]:
        """``row`` without the slots whose own API excerpt is in ``prompt``."""
        out = list(row)
        for i in self._on_slots(row):
            stage = self._verify_slot_doc(
                self.slots[i], i, require=True, prefix="doc gate: "
            )
            assert stage is not None
            if self._excerpt(stage) in prompt:
                out[i] = 0.0
        return tuple(out)

    def enable_multi_slot(self, *, reverse: bool = False, drop_later_sinks: bool = False) -> None:
        """Let a row read several slots, concatenated in slot order (or
        reversed: the first stage's slot nearest the prompt)."""
        self._multi_slot = {"reverse": bool(reverse), "drop_later_sinks": bool(drop_later_sinks)}
        self._concat_cache = {}
        self.supports_multi_slot_rows = True

    def disable_multi_slot(self) -> None:
        self._multi_slot = None
        self._concat_cache = {}
        self.supports_multi_slot_rows = False

    def _concat_row(self, on: list[int]) -> CartridgeSlot:
        parts = [self.slots[i] for i in on]
        key = tuple(id(s) for s in parts)
        got = self._concat_cache.get(key)
        if got is None:
            if not all(isinstance(s, CartridgeSlot) for s in parts):
                raise RuntimeError("a slot being trained cannot be concatenated")
            rot = _find_rotary(self.model)
            if float(getattr(rot, "attention_scaling", 1.0)) != 1.0:
                raise RuntimeError("concat_slots supports the default rotary embedding only")
            order = parts[::-1] if self._multi_slot["reverse"] else parts
            slot = concat_slots(
                order, rot.inv_freq, drop_later_sinks=self._multi_slot["drop_later_sinks"]
            )
            # The parts are kept with the entry, so their ids stay theirs.
            got = self._concat_cache[key] = (parts, slot)
        return got[1]

    @contextmanager
    def routed(self, prompts):
        """Per-row slots by prompt for one forward batch; restores on exit."""
        rows = self.route_masks(prompts)
        if rows is None:
            yield
            return
        previous = self._row_slots
        self._row_slots = rows
        try:
            yield
        finally:
            self._row_slots = previous

    def _on_slots(self, mask) -> list[int]:
        if len(mask) != len(self.slots):
            raise RuntimeError(f"slot mask has {len(mask)} entries for {len(self.slots)} slots")
        return [i for i, v in enumerate(mask) if float(v) != 0.0 and self.slots[i] is not None]

    def _active_slot_rows(self, batch_size: int):
        """Per-row active slot (or None) for the next forward; None when no
        row has one.  Precedence: fixed mask > routed rows > all non-empty."""
        bsz = int(batch_size)
        if self._fixed_rank_mask is not None:
            per_row = [self._on_slots(self._fixed_rank_mask)] * bsz
        elif self._row_slots is not None:
            if len(self._row_slots) != bsz:
                raise RuntimeError(
                    f"routed slot rows for {len(self._row_slots)} prompts, batch has {bsz} rows"
                )
            per_row = [self._on_slots(row) for row in self._row_slots]
        else:
            on = [i for i, s in enumerate(self.slots) if s is not None]
            per_row = [on] * bsz
        if not any(per_row):
            return None
        out = []
        for on in per_row:
            if len(on) > 1 and self._multi_slot is not None:
                out.append(self._concat_row(on))
                continue
            if len(on) > 1:
                raise RuntimeError(
                    f"a batch row has {len(on)} active cartridge slots {on}; "
                    "multi-slot rows are not supported (supports_multi_slot_rows=False)"
                )
            out.append(self.slots[on[0]] if on else None)
        return out

    # ------------------------------------------------------------------
    # doc / tokenisation
    def _excerpt(self, stage: int) -> str:
        fn = self.cart_config.doc_text or _default_excerpt
        return str(fn(int(stage))).strip()

    def doc_text(self, stage: int) -> str:
        """The doc block a stage's slot is built from (also the teacher's
        context): the API excerpt as a leading system turn."""
        excerpt = self._excerpt(stage)
        return self.format_prompt(
            [{"role": "system", "content": f"{DOC_HEADER}\n```python\n{excerpt}\n```"}],
            add_generation_prompt=False,
        )

    def doc_ids(self, stage: int) -> list[int]:
        return list(self.tokenizer(self.doc_text(stage), add_special_tokens=False).input_ids)

    def _ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    def _encode_teacher_pair(
        self, prompt: str, completion: str, doc_ids: list[int], max_len: int
    ) -> dict[str, Any]:
        """Student ids (``tokenize_pair``, untruncated) and teacher ids = doc
        ids + student ids, checked: no truncation, exact suffix."""
        enc = self.tokenize_pair(prompt, completion, max_length=10**9)
        student = list(enc["input_ids"])
        n_prompt = int(sum(1 for x in enc["labels"] if x == -100))
        T = len(doc_ids)
        if T + len(student) > int(max_len):
            raise ValueError(
                f"cartridge teacher sequence (doc {T} + pair {len(student)} tokens) exceeds "
                f"max_seq_len {max_len}; raise --max-seq-len"
            )
        if self.tokenize_pair(prompt, completion, max_length=max_len)["input_ids"] != student:
            raise RuntimeError("student pair was truncated at max_seq_len")
        teacher = list(doc_ids) + student
        if teacher[T:] != student:
            raise RuntimeError("student ids are not an exact suffix of the teacher ids")
        return {"student": student, "teacher": teacher, "n_prompt": n_prompt, "prompt": str(prompt)}

    def _heldout_probe(
        self, stage: int, doc_ids: list[int], max_len: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """The held-out KL probe, built from the doc alone (no task data): a
        sleep-style chat prompt asking to repeat the context, answered with
        the stage's API excerpt (repeat-prefill).  KL is read on its
        completion rows.  The completion is cut to fit ``max_len`` (doc +
        probe); returns ``(None, info)`` when nothing fits."""
        from nme.hybrid_repo_api import REPO_API_SYSTEM_PROMPT

        prompt = self.format_prompt(
            [
                {"role": "system", "content": REPO_API_SYSTEM_PROMPT},
                {"role": "user", "content": HELDOUT_REQUEST},
            ]
        )
        completion = f"```python\n{self._excerpt(stage)}\n```" + str(self.tokenizer.eos_token or "")
        p_ids, c_ids = self._ids(prompt), self._ids(completion)
        T = len(doc_ids)
        room = int(max_len) - T - len(p_ids)
        info: dict[str, Any] = {
            "kind": "repeat_doc",
            "request": HELDOUT_REQUEST,
            "completion_tokens": int(len(c_ids)),
        }
        if room < 2:
            info["skipped"] = f"doc {T} + probe prompt {len(p_ids)} tokens leave no room in {max_len}"
            return None, info
        info["truncated"] = bool(len(c_ids) > room)
        c_ids = c_ids[:room]
        student = p_ids + c_ids
        enc = {
            "student": student,
            "teacher": list(doc_ids) + student,
            "n_prompt": int(len(p_ids)),
            "prompt": prompt,
        }
        return enc, info

    def _template_marks(self) -> dict[str, str]:
        """Chat-template text around a system turn and a user turn, read off
        a sentinel rendering: ``sys_open`` + system + ``sys_to_user`` + user
        + ``gen_tail`` (end of the user turn and the generation prompt);
        ``user_open`` from a user-only rendering."""
        cached = getattr(self, "_template_marks_cache", None)
        if cached is not None:
            return cached
        sys_s, usr_s = "\u2063NME7SYS\u2063", "\u2063NME7USR\u2063"
        marks: dict[str, str] = {}
        both = self.format_prompt(
            [{"role": "system", "content": sys_s}, {"role": "user", "content": usr_s}]
        )
        if both.count(sys_s) == 1 and both.count(usr_s) == 1 and both.index(sys_s) < both.index(usr_s):
            i, j = both.index(sys_s), both.index(usr_s)
            marks["sys_open"] = both[:i]
            marks["sys_to_user"] = both[i + len(sys_s):j]
            marks["gen_tail"] = both[j + len(usr_s):]
        only = self.format_prompt([{"role": "user", "content": usr_s}])
        if only.count(usr_s) == 1:
            marks["user_open"] = only[: only.index(usr_s)]
            marks.setdefault("gen_tail", only[only.index(usr_s) + len(usr_s):])
        self._template_marks_cache = marks
        return marks

    def _template_token_spans(self, prompt: str, prompt_ids: list[int]) -> tuple[int, int]:
        """(head, tail) token counts of ``prompt_ids`` that are chat template,
        not content: head = through the user-turn header (any system turn
        included), tail = the end of the user turn and the generation prompt."""
        marks = self._template_marks()
        head = ""
        sys_open, sys_to_user = marks.get("sys_open"), marks.get("sys_to_user")
        if sys_open is not None and sys_to_user and prompt.startswith(sys_open):
            j = prompt.find(sys_to_user, len(sys_open))
            if j >= 0:
                head = prompt[: j + len(sys_to_user)]
        if not head and marks.get("user_open") and prompt.startswith(marks["user_open"]):
            head = marks["user_open"]
        tail = marks.get("gen_tail") or ""
        if not (tail and prompt.endswith(tail) and len(head) + len(tail) <= len(prompt)):
            tail = ""
        n_head = _common_prefix_len([self._ids(head), prompt_ids]) if head else 0
        n_tail = _common_suffix_len([self._ids(tail), prompt_ids]) if tail else 0
        n_tail = min(n_tail, max(0, len(prompt_ids) - n_head))
        return int(n_head), int(n_tail)

    # ------------------------------------------------------------------
    # captures (eval, no_grad, every slot off)
    @contextmanager
    def _capturing(self, fn):
        if self._runtime.capture is not None:
            raise RuntimeError("nested cartridge capture")
        self._runtime.capture = fn
        try:
            yield
        finally:
            self._runtime.capture = None

    def _capture_doc_kv(self, doc_ids: list[int]):
        store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def cap(module, query, key, value):
            store[int(module.layer_idx)] = (
                key[0].detach().to("cpu", torch.float32).clone(),
                value[0].detach().to("cpu", torch.float32).clone(),
            )

        ids = torch.tensor([doc_ids], dtype=torch.long, device=self.device)
        with self._capturing(cap):
            self.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        if sorted(store) != list(range(self.n_layers)):
            raise RuntimeError(f"doc KV capture saw layers {sorted(store)}")
        return [store[i][0] for i in range(self.n_layers)], [store[i][1] for i in range(self.n_layers)]

    def _query_positions(self, encoded: list[dict[str, Any]]) -> tuple[list[list[int]], dict[str, Any]]:
        """Student positions whose teacher queries feed AM, per pair: the
        prompt content and the whole completion.  Dropped: the chat template
        (system turn and user header; end of the user turn and the
        generation prompt, read off the tokenizer's chat template, so also
        with a single pair) and, with two or more pairs, the prompt prefix
        and suffix every pair shares (boilerplate such as the stub line)."""
        prompts = [list(e["student"][: int(e["n_prompt"])]) for e in encoded]
        n_pre = n_suf = 0
        if len(prompts) >= 2:
            n_pre = _common_prefix_len(prompts)
            n_suf = min(_common_suffix_len(prompts), min(len(p) for p in prompts) - n_pre)
        positions: list[list[int]] = []
        heads: list[int] = []
        tails: list[int] = []
        for e, p_ids in zip(encoded, prompts):
            t_head, t_tail = self._template_token_spans(str(e.get("prompt", "")), p_ids)
            n_prompt = len(p_ids)
            head = min(max(n_pre, t_head), n_prompt)
            tail = min(max(n_suf, t_tail), n_prompt - head)
            positions.append(
                list(range(head, n_prompt - tail)) + list(range(n_prompt, len(e["student"])))
            )
            heads.append(int(head))
            tails.append(int(tail))
        info = {
            "n_shared_prefix": int(n_pre),
            "n_shared_suffix": int(n_suf),
            "n_dropped_prefix": heads,
            "n_dropped_suffix": tails,
        }
        return positions, info

    def _teacher_pass(
        self,
        encoded: list[dict[str, Any]],
        T: int,
        *,
        want_cache: bool,
        want_queries: bool,
        stage: int,
        positions: str | None = None,
    ):
        """One doc-teacher forward per pair: top-k targets (CPU; rows by
        ``positions``, default the config's ``distill_positions``) and/or AM
        reference queries (post-RoPE, at teacher positions T + the
        ``_query_positions`` of each pair, KV head h <- query heads
        h*G..h*G+G-1, subsampled to ``max_queries`` per KV head, moved to
        CPU as captured)."""
        cfg = self.cart_config
        row_positions = str(positions or cfg.distill_positions)
        if row_positions not in CARTRIDGE_DISTILL_POSITIONS:
            raise ValueError(f"unknown teacher row positions {row_positions!r}")
        group = self.n_q_heads // self.n_kv_heads
        q_positions: list[list[int]] = [[] for _ in encoded]
        q_pos_info: dict[str, Any] = {}
        if want_queries:
            q_positions, q_pos_info = self._query_positions(encoded)
        spans = [len(qp) for qp in q_positions]
        sel_per_pair: list[torch.Tensor | None] = [None] * len(encoded)
        n_queries = 0
        if want_queries:
            total = int(group * sum(spans))
            gen = torch.Generator().manual_seed(int(cfg.query_seed) + 1009 * int(stage))
            if total > int(cfg.max_queries):
                sel = torch.randperm(total, generator=gen)[: int(cfg.max_queries)].sort().values
            else:
                sel = torch.arange(total)
            n_queries = int(sel.numel())
            off = 0
            for i, m in enumerate(spans):
                width = group * m
                local = sel[(sel >= off) & (sel < off + width)] - off
                sel_per_pair[i] = local
                off += width
        q_store: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        scaling = [None]
        cache: list[dict[str, Any]] = []
        for i, e in enumerate(encoded):
            student = e["student"]
            n = len(student)
            local = sel_per_pair[i]
            teacher_pos = torch.tensor([T + j for j in q_positions[i]], dtype=torch.long)

            def cap(module, query, key, value, _local=local, _m=spans[i], _pos=teacher_pos):
                q = query[0].index_select(1, _pos.to(query.device))
                q = q.reshape(self.n_kv_heads, group, _m, int(q.shape[-1]))
                q = q.reshape(self.n_kv_heads, group * _m, int(q.shape[-1]))
                q_store[int(module.layer_idx)].append(
                    q.index_select(1, _local.to(q.device)).detach().to("cpu", torch.float32)
                )
                scaling[0] = float(getattr(module, "scaling", int(q.shape[-1]) ** -0.5))

            ids = torch.tensor([e["teacher"]], dtype=torch.long, device=self.device)
            keep = n if want_cache else 1
            ctx = self._capturing(cap) if (want_queries and local is not None and local.numel()) else _null()
            with ctx:
                out = self.model(input_ids=ids, use_cache=False, logits_to_keep=keep)
            if want_cache:
                # Kept row j is teacher position T + j, which predicts student
                # token j + 1: the same target as student row j.
                if row_positions == "all":
                    first = 0
                else:
                    first = max(0, int(e["n_prompt"]) - 1)
                pos = torch.arange(first, n - 1)
                rows = out.logits[0].index_select(0, pos.to(out.logits.device))
                ids_, logp_, tail_ = _topk_targets(rows, int(cfg.distill_topk))
                cache.append(
                    {
                        "student_ids": torch.tensor([student], dtype=torch.long),
                        "pos": pos,
                        "n_prompt_rows": int(max(0, int(e["n_prompt"]) - 1 - first)),
                        "topk_ids": ids_,
                        "topk_logp": logp_,
                        "tail_logp": tail_,
                    }
                )
            del out
        queries = None
        if want_queries:
            queries = [torch.cat(q_store[layer], dim=1) for layer in range(self.n_layers)]
        info = {
            **q_pos_info,
            "n_query_positions": int(sum(spans)) if want_queries else 0,
            "n_queries_per_kv_head": int(n_queries),
            "scaling": scaling[0],
        }
        return cache, queries, info

    # ------------------------------------------------------------------
    # slot construction
    def _slot_meta(self, *, stage: int, init: str, p: int, T: int, doc_text: str) -> dict[str, Any]:
        cfg = self.config
        return {
            "stage": int(stage),
            "init": str(init),
            "p": int(p),
            "T": int(T),
            "doc_sha256": hashlib.sha256(doc_text.encode("utf-8")).hexdigest(),
            "model_id": str(cfg.model_id),
            "quant_config": {
                "load_in_4bit": bool(cfg.load_in_4bit),
                "bnb_quant_type": str(cfg.bnb_quant_type),
                "bnb_double_quant": bool(cfg.bnb_double_quant),
                "compute_dtype": str(cfg.compute_dtype),
            },
            "trained": False,
            "train_steps": 0,
        }

    def _init_slot(self, *, stage, doc_text, doc_k, doc_v, queries, q_info):
        cfg = self.cart_config
        T = int(doc_k[0].shape[1])
        nf = int(cfg.n_frozen)
        am_info: dict[str, Any] | None = None
        if cfg.init == "kv_full":
            p, logical = T, T
            keys, values, beta = doc_k, doc_v, None
        elif cfg.init == "kv_trunc":
            p = min(int(cfg.p), T)
            logical = p
            keys = [k[:, :p] for k in doc_k]
            values = [v[:, :p] for v in doc_v]
            beta = None
        else:
            p = min(int(cfg.p), T)
            logical = T
            keys, values, beta = [], [], []
            per_layer: list[list[list[float]]] = []
            scaling = q_info.get("scaling") or self.head_dim ** -0.5
            for layer in range(self.n_layers):
                kk, vv, bb, rows = [], [], [], []
                for h in range(self.n_kv_heads):
                    k_h, v_h, b_h, st = am_compact_head(
                        queries[layer][h], doc_k[layer][h], doc_v[layer][h], p,
                        scaling=float(scaling), n_frozen=nf, nnls_iters=int(cfg.am_nnls_iters),
                    )
                    kk.append(k_h)
                    vv.append(v_h)
                    bb.append(b_h)
                    rows.append([float(st["mass_err"]), float(st["out_err"])])
                keys.append(torch.stack(kk))
                values.append(torch.stack(vv))
                beta.append(torch.stack(bb))
                per_layer.append(rows)
            flat = [r for layer_rows in per_layer for r in layer_rows]
            am_info = {
                "mass_err_mean": float(sum(r[0] for r in flat) / len(flat)),
                "mass_err_max": float(max(r[0] for r in flat)),
                "out_err_mean": float(sum(r[1] for r in flat) / len(flat)),
                "out_err_max": float(max(r[1] for r in flat)),
                "per_layer_head_mass_out_err": per_layer,
                **{k: v for k, v in q_info.items() if k != "scaling"},
            }
        slot = CartridgeSlot(
            keys=list(keys),
            values=list(values),
            beta=beta,
            logical_len=int(logical),
            n_frozen=min(nf, int(p)),
            meta=self._slot_meta(stage=stage, init=cfg.init, p=p, T=T, doc_text=doc_text),
        )
        return slot.clone(device=self.device), am_info

    @contextmanager
    def _trainable_slot(self, index: int):
        """Swap slot ``index`` for a training view; on exit the trained values
        are written back as a plain slot.  Yields ``(view, parameters)``."""
        slot = self.slots[int(index)]
        if not isinstance(slot, CartridgeSlot):
            raise RuntimeError(f"slot {index} is empty or already being trained")
        view = _TrainView(slot)
        self.slots[int(index)] = view
        try:
            yield view, view.parameters()
        finally:
            self.slots[int(index)] = view.export()

    def _kl_forward(self, entry: dict[str, Any], *, reduction: str = "mean") -> torch.Tensor:
        ids = entry["student_ids"].to(self.device)
        out = self.model(input_ids=ids, use_cache=False)
        rows = self._distill_rows(out.logits, entry["pos"])
        return chunked_topk_kl_loss(
            rows, entry["topk_ids"], entry["topk_logp"], entry["tail_logp"], reduction=reduction
        )

    def _kl_eval(self, cache: list[dict[str, Any]]) -> float:
        if not cache:
            return float("nan")
        self.model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for entry in cache:
                total += float(self._kl_forward(entry, reduction="sum").cpu())
                n += int(entry["pos"].numel())
        return float(total / max(1, n))

    def tune(self, task_examples, *, train_rank_mask=None, **kwargs) -> dict[str, Any]:
        """Build (and optionally train) this stage's slot; router off, the
        training mask fixed (see ``HybridLlmBackbone.tune``)."""
        return super().tune(task_examples, train_rank_mask=train_rank_mask, **kwargs)

    def _tune(
        self,
        task_examples,
        *,
        stage: int | None = None,
        steps: int = 8,
        lr: float = 2e-2,
        batch_size: int = 1,
        seed: int = 0,
        frozen_rank: int = 0,
        max_length: int | None = None,
        score_batch_size: int = 2,
        retention_examples=None,
        retention_weight: float = 0.0,
        grad_clip: float = 1.0,
        **ignored,
    ) -> dict[str, Any]:
        """Build the one empty slot the training mask turns on (index >=
        ``frozen_rank``) from ``doc_text(stage)``; with ``train="kl"`` train
        its non-sink keys/values with Adam on top-k KL against the doc
        teacher (``steps`` steps at ``lr``, batch ``batch_size``).

        The task order is drawn exactly as LoRA ``_tune`` draws it (one task
        draw per step from ``torch.Generator().manual_seed(seed)``, then one
        replay draw from the same generator when replay pairs exist and
        ``retention_weight > 0``); replay pairs are never trained on.  Every
        teacher, KV-init and AM-query forward runs in eval/no_grad with every
        slot off.  LoRA-only keywords are accepted and listed in
        ``ignored_kwargs``.  Returns JSON-native values only.

        With a teacher cache (``train="kl"`` or ``measure_kl``) the KL to the
        doc teacher is reported on the pairs (``kl_blind`` / ``kl_before`` /
        ``kl_after``: the training objective) and on a held-out probe built
        from the doc alone (``kl_heldout_*``; see ``_heldout_probe``), never
        trained on: a pair KL that falls while the held-out KL rises is an
        over-fit, not a better slot.
        """
        t_start = time.perf_counter()
        cfg = self.cart_config
        if stage is None:
            raise ValueError(
                "KvCartridgeBackbone._tune needs stage= (the runner passes it when the "
                "backbone sets tune_wants_stage)"
            )
        stage = int(stage)
        task_pairs = self._resolve_example_pairs(task_examples)
        if not task_pairs:
            raise ValueError("task_examples must be non-empty")
        retention_pairs = self._resolve_example_pairs(retention_examples or [])
        rank = int(self.rank)
        train_mask = (
            tuple(self._fixed_rank_mask) if self._fixed_rank_mask is not None else (1.0,) * rank
        )
        if len(train_mask) != rank:
            raise RuntimeError(f"training mask has {len(train_mask)} entries for rank {rank}")
        on = [i for i in range(rank) if float(train_mask[i]) != 0.0]
        targets = [i for i in on if i >= int(frozen_rank) and self.slots[i] is None]
        if len(targets) != 1:
            raise RuntimeError(
                f"cartridge tune needs exactly one empty slot switched on at index >= "
                f"frozen_rank={int(frozen_rank)}; found {targets} (slots on: {on})"
            )
        target = targets[0]
        others = [i for i in on if i != target and self.slots[i] is not None]
        if others:
            raise NotImplementedError(
                f"slots {others} stay on while slot {target} is built (a revisited stage); "
                "multi-slot rows are not supported"
            )
        max_len = int(max_length or self.config.max_seq_len)
        doc_text = self.doc_text(stage)
        doc_ids = self.doc_ids(stage)
        T = len(doc_ids)
        encoded = [self._encode_teacher_pair(p, c, doc_ids, max_len) for p, c in task_pairs]
        want_cache = cfg.train == "kl" or bool(cfg.measure_kl)
        want_queries = cfg.init == "am"
        # Held-out KL (review section 5): a probe built from the doc alone,
        # never trained on, so over-fitting the sleep pairs shows up here.
        heldout_enc, heldout_info = (
            self._heldout_probe(stage, doc_ids, max_len) if want_cache else (None, {})
        )
        score_bs = max(1, int(score_batch_size))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        # Entry loss under the training mask (the target slot is still empty).
        before_task = self.score_examples(task_pairs, batch_size=score_bs, max_length=max_length)["loss"]
        self.model.eval()
        heldout_cache: list[dict[str, Any]] = []
        with torch.no_grad(), self.fixed_rank_mask([0.0] * rank):
            doc_k, doc_v = self._capture_doc_kv(doc_ids)
            cache, queries, q_info = self._teacher_pass(
                encoded, T, want_cache=want_cache, want_queries=want_queries, stage=stage
            )
            if heldout_enc is not None:
                heldout_cache, _q, _i = self._teacher_pass(
                    [heldout_enc], T, want_cache=True, want_queries=False, stage=stage,
                    positions="completion",
                )
        teacher_digest = _tensor_digest(
            [e["topk_ids"].float() for e in cache] + [e["topk_logp"] for e in cache]
        ) if cache else None
        kl_blind = self._kl_eval(cache) if want_cache else float("nan")
        kl_heldout_blind = self._kl_eval(heldout_cache)
        slot, am_info = self._init_slot(
            stage=stage, doc_text=doc_text, doc_k=doc_k, doc_v=doc_v, queries=queries, q_info=q_info
        )
        del doc_k, doc_v, queries
        logical_init = int(slot.logical_len)
        self.slots[target] = slot
        init_seconds = float(time.perf_counter() - t_start)
        kl_before = self._kl_eval(cache) if want_cache else float("nan")
        kl_heldout_before = self._kl_eval(heldout_cache)
        history: list[float] = []
        task_order: list[int] = []
        steps_done = 0
        diverged = False
        train_seconds = 0.0
        task_loss_init = float("nan")
        retention_draws = bool(retention_pairs) and float(retention_weight) > 0.0
        if cfg.train == "kl" and int(steps) > 0:
            task_loss_init = self.score_examples(
                task_pairs, batch_size=score_bs, max_length=max_length
            )["loss"]
            t_train = time.perf_counter()
            rng = torch.Generator().manual_seed(int(seed))
            with self._trainable_slot(target) as (_view, params):
                optimizer = torch.optim.Adam(params, lr=float(lr))
                self.model.train()
                try:
                    for step in range(int(steps)):
                        optimizer.zero_grad(set_to_none=True)
                        idx = torch.randint(
                            0, len(task_pairs), (min(int(batch_size), len(task_pairs)),),
                            generator=rng,
                        ).tolist()
                        task_order.extend(int(i) for i in idx)
                        step_loss = 0.0
                        for i in idx:
                            # Backward inside the same mask context as the
                            # forward (checkpoint recompute reads the slots).
                            loss = self._kl_forward(cache[i]) / float(len(idx))
                            value = float(loss.detach().cpu())
                            if not math.isfinite(value):
                                diverged = True
                                del loss
                                break
                            loss.backward()
                            step_loss += value
                            del loss
                        if diverged:
                            history.append(float("nan"))
                            break
                        history.append(step_loss)
                        if retention_draws:
                            # Drawn (never trained on) to keep LoRA's task order.
                            torch.randint(
                                0, len(retention_pairs),
                                (min(int(batch_size), len(retention_pairs)),),
                                generator=rng,
                            )
                        if float(grad_clip) > 0:
                            nn.utils.clip_grad_norm_(params, float(grad_clip))
                        optimizer.step()
                        steps_done = step + 1
                finally:
                    self.model.eval()
                    optimizer.zero_grad(set_to_none=True)
            train_seconds = float(time.perf_counter() - t_train)
            trained = self.slots[target]
            trained.meta["trained"] = True
            trained.meta["train_steps"] = int(steps_done)
            if int(trained.logical_len) != logical_init:
                raise RuntimeError("training changed the slot's logical_len")
            kl_after = self._kl_eval(cache) if want_cache else float("nan")
            kl_heldout_after = self._kl_eval(heldout_cache)
        else:
            kl_after = kl_before
            kl_heldout_after = kl_heldout_before
        after_task = self.score_examples(task_pairs, batch_size=score_bs, max_length=max_length)["loss"]
        self._step_counter += int(steps_done)
        final = self.slots[target]
        n_prompt_rows = int(sum(int(e["n_prompt_rows"]) for e in cache))
        n_positions = int(sum(int(e["pos"].numel()) for e in cache))
        out: dict[str, Any] = {
            "mechanism": CARTRIDGE_KIND,
            "stage": int(stage),
            "slot_index": int(target),
            "cartridge": cfg.to_dict(),
            "slot": final.summary(),
            "doc_tokens": int(T),
            "steps": int(steps_done),
            "diverged": bool(diverged),
            "lr": float(lr),
            "n_params": int(self.n_adapter_params()),
            "task_loss_before": float(before_task),
            "task_loss_init": float(task_loss_init),
            "task_loss_after": float(after_task),
            "kl_blind": float(kl_blind),
            "kl_before": float(kl_before),
            "kl_after": float(kl_after),
            "kl_positions": int(n_positions),
            "kl_prompt_positions": int(n_prompt_rows),
            # The same KL on the held-out probe (no task data; completion rows).
            "kl_heldout_blind": float(kl_heldout_blind),
            "kl_heldout_before": float(kl_heldout_before),
            "kl_heldout_after": float(kl_heldout_after),
            "kl_heldout_positions": int(sum(int(e["pos"].numel()) for e in heldout_cache)),
            "heldout_probe": heldout_info or None,
            "teacher_digest": teacher_digest,
            "loss_history": [float(x) for x in history],
            "task_order": [int(i) for i in task_order],
            "retention_draws_only": bool(retention_draws),
            "ignored_kwargs": sorted(str(k) for k in ignored),
            "init_seconds": float(init_seconds),
            "train_seconds": float(train_seconds),
            "seconds": float(time.perf_counter() - t_start),
            "peak_vram_gb": float(self.vram_report()["model_peak_gb"]),
        }
        if am_info is not None:
            out["am"] = am_info
        return out


@contextmanager
def _null():
    yield


def _common_prefix_len(seqs: list[list[int]]) -> int:
    """Length of the token prefix every sequence shares."""
    if not seqs:
        return 0
    n, limit = 0, min(len(s) for s in seqs)
    while n < limit and all(s[n] == seqs[0][n] for s in seqs):
        n += 1
    return n


def _common_suffix_len(seqs: list[list[int]]) -> int:
    """Length of the token suffix every sequence shares."""
    return _common_prefix_len([list(reversed(s)) for s in seqs])


def _topk_targets(rows: torch.Tensor, topk: int, chunk: int = 256):
    """Teacher top-k ids / log-probs and log tail mass per row (CPU, clamped)."""
    k = max(1, min(int(topk), int(rows.shape[-1])))
    use_tail = k < int(rows.shape[-1])
    ids_parts, logp_parts, tail_parts = [], [], []
    for start in range(0, int(rows.shape[0]), int(chunk)):
        logp = torch.log_softmax(rows[start:start + chunk].float(), dim=-1)
        vals, ids = torch.topk(logp, k, dim=-1)
        if use_tail:
            tail = torch.logsumexp(logp.scatter_(1, ids, float("-inf")), dim=1)
        else:
            tail = torch.full_like(vals[:, 0], _MIN_LOGP)
        ids_parts.append(ids.cpu())
        logp_parts.append(vals.clamp_min(_MIN_LOGP).cpu())
        tail_parts.append(tail.clamp_min(_MIN_LOGP).cpu())
    if not ids_parts:
        empty_i = torch.zeros(0, k, dtype=torch.long)
        empty_f = torch.zeros(0, k)
        return empty_i, empty_f, torch.zeros(0)
    return torch.cat(ids_parts), torch.cat(logp_parts), torch.cat(tail_parts)
