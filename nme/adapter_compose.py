"""Compose LoRA adapters from per-stage rank blocks (diagnostic helpers).

A promoted grow-and-freeze adapter is a stack of rank blocks, one per stage:
``[0, r)`` from stage A, ``[r, 2r)`` from stage B, and so on, all at the
adapter's single scale ``alpha / rank``.  An adapter tuned from the frozen
base is a single block at its own scale.  These helpers cut blocks out of
saved adapters and stack any subset of them into one adapter whose function
is exactly the sum of the chosen blocks' deltas, so one loaded model can be
scored with "stage A only", "stage B only", "both summed", or no adapter.

Nothing here touches ``AdapterStore`` or the files a run writes.

``function_digest`` names what a block computes (per layer ``A`` and
``scale * B``), so the same block cut from a grown adapter (whose old ``B``
``grow_rank`` multiplied by ``new_rank / old_rank`` while the scale dropped by
the same factor) has the digest of the adapter it was grown from;
``raw_digest`` names the stored tensors.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch

from nme.hybrid_backbone import AdapterState


def block_scale(state: AdapterState) -> float:
    """LoRA scale of every rank component of ``state`` (``alpha / rank``)."""
    return float(state.alpha) / float(state.rank) if int(state.rank) > 0 else 0.0


def slice_block(
    state: AdapterState, start: int, end: int, *, name: str | None = None
) -> AdapterState:
    """Rank components ``[start, end)`` of ``state`` as their own adapter.

    The block keeps its exact contribution: ``alpha`` is set so the block's
    scale equals the source adapter's scale.
    """
    start, end = int(start), int(end)
    if not 0 <= start < end <= int(state.rank):
        raise ValueError(f"block [{start}, {end}) outside rank {state.rank}")
    k = end - start
    layers = {
        key: (a[start:end].clone(), b[:, start:end].clone())
        for key, (a, b) in state.layers.items()
    }
    return AdapterState(
        rank=k,
        alpha=block_scale(state) * k,
        layers=layers,
        step=int(state.step),
        name=name or f"{state.name}[{start}:{end}]",
        metadata={"source": state.name, "block": [start, end]},
    )


def stack_blocks(
    blocks: Sequence[AdapterState], *, template: AdapterState | None = None, name: str = "composed"
) -> AdapterState:
    """One adapter whose delta is the sum of the blocks' deltas.

    Blocks may have different scales: each block's ``B`` is folded with its
    own scale and the stacked adapter uses scale 1 (``alpha = rank``).  With
    no blocks the result is a rank-0 adapter (the frozen base); ``template``
    then supplies the layer keys and shapes.
    """
    blocks = list(blocks)
    ref = blocks[0] if blocks else template
    if ref is None:
        raise ValueError("stack_blocks needs at least one block or a template")
    keys = list(ref.layers)
    for blk in blocks:
        if list(blk.layers) != keys:
            raise ValueError(f"block {blk.name!r} has different layers")
    layers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key in keys:
        a_ref, b_ref = ref.layers[key]
        if blocks:
            a = torch.cat([blk.layers[key][0].float() for blk in blocks], dim=0)
            b = torch.cat(
                [blk.layers[key][1].float() * block_scale(blk) for blk in blocks], dim=1
            )
        else:
            a = a_ref.new_zeros((0, a_ref.shape[1]), dtype=torch.float32)
            b = b_ref.new_zeros((b_ref.shape[0], 0), dtype=torch.float32)
        layers[key] = (a, b)
    rank = int(sum(int(blk.rank) for blk in blocks))
    return AdapterState(
        rank=rank,
        alpha=float(rank),
        layers=layers,
        step=0,
        name=name,
        metadata={"blocks": [blk.name for blk in blocks]},
    )


def adapter_delta(state: AdapterState, key: str) -> torch.Tensor:
    """Dense ``scale * B @ A`` of one layer (tests and sanity checks)."""
    a, b = state.layers[key]
    if int(state.rank) == 0:
        return torch.zeros(b.shape[0], a.shape[1])
    return block_scale(state) * (b.float() @ a.float())


def _fp32_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()


def function_digest(state: AdapterState) -> str:
    """sha256 of the block's function: per layer ``A`` and ``scale * B`` (fp32).

    Exact for a ``grow_rank`` by a power-of-two ratio (``B * 2`` at half the
    scale is the same fp32 product as ``B`` at the old scale), which is what
    a rank-4 block grown to rank 8 is.  The rank-0 base has a digest too.
    """
    scale = block_scale(state)
    h = hashlib.sha256(b"lora-function-v1")
    for key in sorted(state.layers):
        a, b = state.layers[key]
        a = a.detach().float()
        b = b.detach().float() * scale
        h.update(f"|{key}|{tuple(a.shape)}|{tuple(b.shape)}|".encode())
        h.update(_fp32_bytes(a))
        h.update(_fp32_bytes(b))
    return h.hexdigest()


def raw_digest(state: AdapterState) -> str:
    """sha256 of the stored tensors (``A``, ``B``, rank, alpha), unscaled."""
    h = hashlib.sha256(b"lora-raw-v1")
    h.update(f"|rank={int(state.rank)}|alpha={float(state.alpha)!r}|".encode())
    for key in sorted(state.layers):
        a, b = state.layers[key]
        h.update(f"|{key}|{tuple(a.shape)}|{tuple(b.shape)}|".encode())
        h.update(_fp32_bytes(a))
        h.update(_fp32_bytes(b))
    return h.hexdigest()
