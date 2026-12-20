"""Frozen 4-bit LLM backbone + hot-swappable LoRA/bottleneck adapters.

This module is the NME adapter layer for a local coder/language backbone
(``Qwen2.5-Coder-14B-Instruct`` by default). The base model is frozen and
quantized to 4-bit NF4 with bitsandbytes; trainable LoRA-style bottleneck
adapters wrap selected linear projections. Adapters are tiny and held in
plain fp32 tensors so they can be:

* snapshot / restored / hot-swapped independently of the frozen backbone;
* grown in rank with a **function-preserving** zero-outgoing initialization;
* pruned in rank (sleep consolidation) with scale correction;
* tuned with gradient steps under a retention-replay + trust-region penalty.

Only the adapter layer participates in optimizers and snapshots; the frozen
4-bit backbone is loaded once and never modified.
"""

from __future__ import annotations

import copy
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class HybridBackboneConfig:
    model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct"
    load_in_4bit: bool = True
    bnb_quant_type: str = "nf4"
    bnb_double_quant: bool = True
    compute_dtype: str = "float16"
    device: str = "cuda:0"
    max_gpu_memory_gb: float | None = None
    cpu_memory_gb: float = 48.0
    trust_remote_code: bool = False
    local_files_only: bool = False
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    adapter_rank: int = 4
    adapter_alpha: float = 8.0
    adapter_dropout: float = 0.0
    adapter_dtype: str = "float32"
    gradient_checkpointing: bool = True
    disable_allocator_warmup: bool = True
    disable_hub_kernels: bool = True
    max_seq_len: int = 1024
    # Passed to every ``generate`` call when set.  None keeps the model's own
    # generation_config value (Qwen2.5-Coder-14B-Instruct ships 1.05, 7B 1.1),
    # which penalises copying identifiers from the prompt.
    repetition_penalty: float | None = None


def _adapter_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[str(name).lower()]


def _is_quantized_linear(module: nn.Module) -> bool:
    return type(module).__name__ in ("Linear4bit", "Linear8bitLt", "Params4bit")


def chunked_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    chunk_size: int = 256,
    **kwargs,
) -> torch.Tensor:
    """Memory-efficient drop-in for transformers' ``ForCausalLMLoss``.

    Long real-world prompts (up to ~2.6k tokens) make the default loss upcast
    the whole ``(batch, seq, vocab)`` logits tensor to fp32 and materialise the
    full softmax buffers, which OOMs a 16 GB card during tuning.  This computes
    token cross-entropy in checkpointed chunks so only one chunk's fp32 logits
    and softmax exist at a time; gradients recompute each chunk in backward.
    Numerically equivalent to ``ForCausalLMLoss`` (mean over non-ignored
    tokens; ``shift_labels`` is derived from ``labels`` when omitted).
    """
    if shift_labels is None:
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()
    flat_logits = logits.reshape(-1, int(vocab_size))
    flat_labels = shift_labels.reshape(-1).to(logits.device)
    n = int(flat_labels.numel())
    if n == 0:
        return logits.sum() * 0.0
    chunk = max(1, int(chunk_size))
    total = logits.new_zeros((), dtype=torch.float32)
    count = 0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        l_chunk = flat_logits[start:end]
        y_chunk = flat_labels[start:end]
        valid = int((y_chunk != ignore_index).sum().item())
        if valid == 0:
            continue
        count += valid

        def _ce(logits_part: torch.Tensor, labels_part: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.cross_entropy(
                logits_part.float(),
                labels_part,
                ignore_index=ignore_index,
                reduction="sum",
            )

        # torch.utils.checkpoint is imported lazily so the module still imports
        # on PyTorch builds without it (it is core torch).
        from torch.utils.checkpoint import checkpoint

        total = total + checkpoint(_ce, l_chunk, y_chunk, use_reentrant=False)
    if num_items_in_batch is not None:
        denom = num_items_in_batch
        if torch.is_tensor(denom):
            denom = denom.to(device=total.device, dtype=total.dtype)
        return total / denom
    return total / max(1, count)


def _topk_kl_chunk(
    logits_part: torch.Tensor,
    ids: torch.Tensor,
    t_logp: torch.Tensor,
    t_tail: torch.Tensor,
    use_tail: bool,
    *,
    want_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Summed top-k(+tail) KL of one position chunk and, optionally, d/dlogits.

    Everything happens in place on a single fp32 ``(chunk, vocab)`` copy of the
    logits (never on the caller's tensor): shift by the row max, read the
    top-k entries, exponentiate, zero the top-k entries and sum what is left
    for the tail bucket.  With ``want_grad`` the same buffer is then turned
    into the analytic gradient, so neither pass holds a second vocab-wide
    tensor.  Must be called under ``torch.no_grad()``.
    """
    x = logits_part.to(torch.float32, copy=True)
    x.sub_(x.amax(dim=1, keepdim=True))
    top = x.gather(1, ids)  # shifted top-k logits
    x.exp_()
    top_exp = top.exp()
    z = top_exp.sum(dim=1)
    p_top = t_logp.exp()
    tiny = torch.finfo(torch.float32).tiny
    if use_tail:
        x.scatter_(1, ids, 0.0)
        tail_sum = x.sum(dim=1).clamp_min(tiny)
        z = z + tail_sum
        p_tail = t_tail.exp()
    log_z = z.log()
    value = (p_top * (t_logp - (top - log_z[:, None]))).sum()
    if use_tail:
        value = value + (p_tail * (t_tail - (tail_sum.log() - log_z))).sum()
    if not want_grad:
        return value, None
    # d/dlogit_v of -sum_j p_j log q_j - p_tail log q_tail (q = softmax):
    #   top-k token v:  mass * q_v - p_v
    #   tail token v:   q_v * (mass - p_tail / q_tail)
    mass = p_top.sum(dim=1)
    if use_tail:
        mass = mass + p_tail
        x.mul_(((mass / z) - (p_tail / tail_sum))[:, None])
    else:
        x.zero_()
    x.scatter_(1, ids, top_exp * (mass / z)[:, None] - p_top)
    return value, x


class _TopkKlChunk(torch.autograd.Function):
    """Checkpoint-style chunk KL: forward keeps no graph, backward recomputes.

    Plays the role ``torch.utils.checkpoint`` plays in
    ``chunked_causal_lm_loss`` but with an analytic gradient, so a chunk peaks
    at one fp32 ``(chunk, vocab)`` buffer instead of the two that autograd
    needs for ``log_softmax`` + a masked ``logsumexp``.
    """

    @staticmethod
    def forward(ctx, logits_part, ids, t_logp, t_tail, use_tail):
        ctx.save_for_backward(logits_part, ids, t_logp, t_tail)
        ctx.use_tail = bool(use_tail)
        value, _ = _topk_kl_chunk(
            logits_part, ids, t_logp, t_tail, bool(use_tail), want_grad=False
        )
        return value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits_part, ids, t_logp, t_tail = ctx.saved_tensors
        _, grad = _topk_kl_chunk(
            logits_part, ids, t_logp, t_tail, ctx.use_tail, want_grad=True
        )
        grad.mul_(grad_output.to(grad.dtype))
        return grad.to(logits_part.dtype), None, None, None, None


def chunked_topk_kl_loss(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp: torch.Tensor,
    tail_logp: torch.Tensor,
    *,
    chunk_size: int = 256,
    reduction: str = "mean",
) -> torch.Tensor:
    """``KL(teacher || student)`` on the teacher's top-k tokens + one tail bucket.

    ``logits`` is the student's ``(positions, vocab)`` slice (any dtype);
    ``topk_ids`` / ``topk_logp`` are the cached teacher top-k token ids and
    log-probs per position and ``tail_logp`` the log of the teacher's remaining
    mass.  Both distributions are coarsened to ``k + 1`` outcomes, so the
    result is a proper (non-negative) KL.  Like ``chunked_causal_lm_loss`` it
    works in position chunks whose gradient is recomputed in backward: only
    one chunk's fp32 ``(chunk, vocab)`` buffer exists at a time (a smaller
    transient footprint than a cross-entropy chunk), so the full fp32
    ``(seq, vocab)`` buffer is never materialised.  The tail bucket is dropped
    when ``k`` covers the whole vocabulary.
    """
    n = int(topk_ids.shape[0])
    if n == 0:
        return logits.sum() * 0.0
    if int(logits.shape[0]) != n:
        raise ValueError(
            f"logits rows ({int(logits.shape[0])}) != cached positions ({n})"
        )
    use_tail = int(topk_ids.shape[1]) < int(logits.shape[-1])
    chunk = max(1, int(chunk_size))
    total = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        ids = topk_ids[start:end].to(logits.device)
        t_logp = topk_logp[start:end].to(device=logits.device, dtype=torch.float32)
        t_tail = tail_logp[start:end].to(device=logits.device, dtype=torch.float32)
        total = total + _TopkKlChunk.apply(
            logits[start:end], ids, t_logp, t_tail, use_tail
        )
    if reduction == "sum":
        return total
    return total / n


@dataclass
class AdapterState:
    """CPU snapshot of all active LoRA layers (hot-swappable, rank-aware)."""

    rank: int
    alpha: float
    layers: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    step: int = 0
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def clone(self, *, name: str | None = None) -> "AdapterState":
        return AdapterState(
            rank=int(self.rank),
            alpha=float(self.alpha),
            layers={
                key: (a.detach().cpu().clone(), b.detach().cpu().clone())
                for key, (a, b) in self.layers.items()
            },
            step=int(self.step),
            name=self.name if name is None else name,
            metadata=copy.deepcopy(self.metadata),
        )

    def to(self, device, dtype: torch.dtype) -> "AdapterState":
        return AdapterState(
            rank=int(self.rank),
            alpha=float(self.alpha),
            layers={
                key: (
                    a.detach().to(device=device, dtype=dtype),
                    b.detach().to(device=device, dtype=dtype),
                )
                for key, (a, b) in self.layers.items()
            },
            step=int(self.step),
            name=self.name,
            metadata=copy.deepcopy(self.metadata),
        )

    def n_params(self) -> int:
        return int(sum(a.numel() + b.numel() for a, b in self.layers.values()))


class LoraLinearWrapper(nn.Module):
    """Linear + low-rank bottleneck delta: ``y = base(x) + scale * B A x``.

    Supports hidden-width rank growth (``B`` new columns zero) and pruning of
    low-importance rank components, with exact scale correction for preserved
    components. A zero ``B`` with any nonzero ``A`` is function-preserving.
    """

    def __init__(
        self,
        base: nn.Module,
        layer_name: str,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
        adapter_dtype: torch.dtype = torch.float32,
        seed: int = 0,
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
        self.alpha = float(alpha)
        self._rank = int(rank)
        self.adapter_dtype = adapter_dtype
        self.dropout_p = float(dropout)
        if self.dropout_p > 0:
            self.lora_dropout = nn.Dropout(self.dropout_p)
        else:
            self.lora_dropout = nn.Identity()
        device = base.weight.device if hasattr(base, "weight") else torch.device("cpu")
        self.lora_A = nn.Parameter(
            torch.empty(0, self.in_features, dtype=adapter_dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.empty(self.out_features, 0, dtype=adapter_dtype, device=device)
        )
        self._init_rank(int(rank), seed=seed)
        # Optional rank-component mask (stage routing): shape [rank] for every
        # row, or [batch, rank] for one mask per batch row.  None = all on.
        # Set and cleared by HybridLlmBackbone (fixed_rank_mask / routed).
        self.rank_mask: torch.Tensor | None = None

    @property
    def rank(self) -> int:
        return int(self._rank)

    @property
    def scale(self) -> float:
        return self.alpha / self._rank if self._rank > 0 else 0.0

    @property
    def n_params(self) -> int:
        return int(self.lora_A.numel() + self.lora_B.numel())

    def _new_A(self, rows: int, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            A = torch.empty(rows, self.in_features, dtype=self.adapter_dtype)
            nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
            return A.to(self.lora_A.device)
        A = torch.empty(rows, self.in_features, dtype=self.adapter_dtype, device=self.lora_A.device)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        return A

    def _init_rank(self, rank: int, seed: int = 0) -> None:
        device = self.lora_A.device
        if rank <= 0:
            self.lora_A = nn.Parameter(
                torch.empty(0, self.in_features, dtype=self.adapter_dtype, device=device)
            )
            self.lora_B = nn.Parameter(
                torch.empty(self.out_features, 0, dtype=self.adapter_dtype, device=device)
            )
            self._rank = 0
            return
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        A = torch.empty(rank, self.in_features, dtype=self.adapter_dtype)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(A.to(device))
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, dtype=self.adapter_dtype, device=device)
        )
        self._rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if isinstance(base_out, tuple):
            base_out = base_out[0]
        if self._rank <= 0:
            return base_out
        x_float = self.lora_dropout(x.float())
        hidden = x_float @ self.lora_A.t()
        mask = self.rank_mask
        if mask is not None:
            if int(mask.shape[-1]) != self._rank:
                raise RuntimeError(
                    f"{self.layer_name}: rank mask has {int(mask.shape[-1])} entries "
                    f"for rank {self._rank}"
                )
            if mask.dim() == 2:
                if int(mask.shape[0]) != int(hidden.shape[0]):
                    raise RuntimeError(
                        f"{self.layer_name}: per-row rank mask for {int(mask.shape[0])} "
                        f"rows, batch has {int(hidden.shape[0])}"
                    )
                mask = mask.view((mask.shape[0],) + (1,) * (hidden.dim() - 2) + (mask.shape[1],))
            hidden = hidden * mask
        delta = (hidden @ self.lora_B.t()) * self.scale
        return base_out + delta.to(base_out.dtype)

    def get_adapter(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.lora_A.detach().cpu().float().clone(),
            self.lora_B.detach().cpu().float().clone(),
        )

    def set_adapter(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        alpha: float | None = None,
    ) -> None:
        A = torch.as_tensor(A, dtype=self.adapter_dtype, device=self.lora_A.device).clone()
        B = torch.as_tensor(B, dtype=self.adapter_dtype, device=self.lora_B.device).clone()
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("adapter A/B must be 2-D")
        rank = int(A.shape[0])
        if A.shape[1] != self.in_features or B.shape[1] != rank or B.shape[0] != self.out_features:
            raise ValueError(
                f"adapter shape mismatch for {self.layer_name}: "
                f"A={tuple(A.shape)}, B={tuple(B.shape)}"
            )
        self.lora_A = nn.Parameter(A)
        self.lora_B = nn.Parameter(B)
        self._rank = rank
        if alpha is not None:
            self.alpha = float(alpha)

    def grow_rank(self, k: int, seed: int = 0) -> int:
        """Function-preserving rank expansion with zero outgoing weights."""
        k = int(k)
        if k <= 0:
            return 0
        old_rank = self._rank
        new_rank = old_rank + k
        old_A = self.lora_A.data
        old_B = self.lora_B.data
        new_A = torch.empty(
            new_rank, self.in_features, dtype=self.adapter_dtype, device=old_A.device
        )
        if old_rank > 0:
            new_A[:old_rank] = old_A
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        extra = torch.empty(k, self.in_features, dtype=self.adapter_dtype)
        nn.init.kaiming_uniform_(extra, a=math.sqrt(5), generator=gen)
        new_A[old_rank:] = extra.to(old_A.device)
        new_B = torch.zeros(
            self.out_features, new_rank, dtype=self.adapter_dtype, device=old_B.device
        )
        if old_rank > 0:
            # scale_old = alpha/old_rank, scale_new = alpha/new_rank;
            # multiply old B by (scale_old/scale_new)=new_rank/old_rank.
            new_B[:, :old_rank] = old_B * (float(new_rank) / float(old_rank))
        self.lora_A = nn.Parameter(new_A)
        self.lora_B = nn.Parameter(new_B)
        self._rank = new_rank
        return k

    def rank_importance(self) -> torch.Tensor:
        if self._rank <= 0:
            return torch.zeros(0, dtype=torch.float64)
        a_norm = torch.linalg.vector_norm(self.lora_A.detach().float(), dim=1)
        b_norm = torch.linalg.vector_norm(self.lora_B.detach().float(), dim=0)
        return (a_norm * b_norm).cpu()

    def prune_rank(self, k: int = 1, *, min_rank: int = 0) -> int:
        """Drop lowest-importance rank components with scale correction."""
        k = int(k)
        drop = min(k, max(0, self._rank - int(min_rank)))
        if drop <= 0:
            return 0
        imp = self.rank_importance()
        keep_idx = sorted(
            torch.topk(imp, k=int(self._rank - drop)).indices.tolist()
        )
        keep = torch.tensor(keep_idx, dtype=torch.long, device=self.lora_A.device)
        old_rank = self._rank
        new_rank = len(keep_idx)
        new_A = self.lora_A.data.index_select(0, keep).clone()
        new_B = self.lora_B.data.index_select(1, keep).clone()
        if new_rank > 0:
            new_B *= float(new_rank) / float(old_rank)
        self.lora_A = nn.Parameter(new_A)
        self.lora_B = nn.Parameter(new_B)
        self._rank = new_rank
        return drop


class HybridLlmBackbone:
    """Frozen 4-bit causal LM with hot-swappable adapter bank and NME edits."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: HybridBackboneConfig,
        wrappers: dict[str, LoraLinearWrapper],
        *,
        device: torch.device | None = None,
    ):
        self.model = model
        # Chunked causal-LM loss keeps long real-world sequences inside 16 GB.
        try:
            self.model.loss_function = chunked_causal_lm_loss
        except Exception:
            pass
        self.tokenizer = tokenizer
        self.config = config
        self.wrappers = wrappers
        self.device = device or next(model.parameters()).device
        self.adapter_dtype = _adapter_dtype(config.adapter_dtype)
        self.adapter_bank: dict[str, AdapterState] = {}
        self.active_adapter_name = "v0"
        self._step_counter = 0
        # Stage routing (opt-in): ``rank_mask_fn(prompt) -> mask over the
        # current rank`` (1 = component on) or None (all on).  When set, every
        # generate / score_examples / ``routed`` forward masks each batch row
        # by its own prompt; batching itself is unchanged.  A
        # ``fixed_rank_mask`` (training) takes precedence.
        self.rank_mask_fn: Any = None
        self._fixed_rank_mask: tuple[float, ...] | None = None
        initial = self.snapshot_adapter(name="v0")
        self.adapter_bank["v0"] = initial
        # Make generation/tokenization predictable for decoder-only padding.
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    # ------------------------------------------------------------------
    # loading
    @classmethod
    def load(cls, config: HybridBackboneConfig) -> "HybridLlmBackbone":
        model, tokenizer = cls._load_base_model(config)
        wrappers = _replace_with_lora_wrappers(
            model,
            target_names=set(config.target_modules),
            adapter_dtype=_adapter_dtype(config.adapter_dtype),
            rank=int(config.adapter_rank),
            alpha=float(config.adapter_alpha),
            dropout=float(config.adapter_dropout),
        )
        return cls(model, tokenizer, config, wrappers)

    @staticmethod
    def _load_base_model(
        config: HybridBackboneConfig, *, attn_implementation: str | None = None
    ) -> tuple[nn.Module, Any]:
        """Frozen base model + tokenizer, before any adapter is attached.

        Every parameter is frozen, gradient checkpointing is on when
        configured, ``use_cache`` is off and the model is in eval mode.
        ``attn_implementation`` (default None: the model's own choice, i.e.
        the LoRA path's load is unchanged) is passed to ``from_pretrained``;
        a custom name must be registered with transformers first.
        """
        if config.disable_hub_kernels:
            os.environ["USE_HUB_KERNELS"] = "NO"
        try:
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "transformers and bitsandbytes are required for HybridLlmBackbone.load"
            ) from exc
        try:
            compute_dtype = _adapter_dtype(config.compute_dtype)
        except KeyError as exc:
            raise ValueError(f"unknown compute_dtype: {config.compute_dtype!r}") from exc
        quant_config = None
        if config.load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.bnb_quant_type,
                bnb_4bit_use_double_quant=bool(config.bnb_double_quant),
                bnb_4bit_compute_dtype=compute_dtype,
                llm_int8_enable_fp32_cpu_offload=bool(
                    config.max_gpu_memory_gb is not None
                ),
            )
        kwargs: dict[str, Any] = {
            "trust_remote_code": bool(config.trust_remote_code),
            "local_files_only": bool(config.local_files_only),
        }
        if quant_config is not None:
            kwargs["quantization_config"] = quant_config
        else:
            kwargs["torch_dtype"] = compute_dtype
        if config.max_gpu_memory_gb is not None:
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {
                0: f"{float(config.max_gpu_memory_gb)}GiB",
                "cpu": f"{float(config.cpu_memory_gb)}GiB",
            }
        else:
            kwargs["device_map"] = {"": config.device}
        if attn_implementation is not None:
            kwargs["attn_implementation"] = str(attn_implementation)
        warmup_patch = None
        if config.disable_allocator_warmup:
            try:
                import transformers.modeling_utils as _mu
                if hasattr(_mu, "caching_allocator_warmup"):
                    warmup_patch = (_mu, _mu.caching_allocator_warmup)
                    _mu.caching_allocator_warmup = lambda *a, **k: None
            except Exception:
                warmup_patch = None
        try:
            model = AutoModelForCausalLM.from_pretrained(config.model_id, **kwargs)
        finally:
            if warmup_patch is not None:
                warmup_patch[0].caching_allocator_warmup = warmup_patch[1]
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            trust_remote_code=bool(config.trust_remote_code),
            local_files_only=bool(config.local_files_only),
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        for p in model.parameters():
            p.requires_grad_(False)
        if config.gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.eval()
        return model, tokenizer

    # ------------------------------------------------------------------
    # adapter management / hot-swap
    @property
    def rank(self) -> int:
        if not self.wrappers:
            return 0
        ranks = {w.rank for w in self.wrappers.values()}
        if len(ranks) != 1:
            raise RuntimeError(f"inconsistent wrapper ranks: {sorted(ranks)}")
        return next(iter(ranks))

    def adapter_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for wrapper in self.wrappers.values():
            if wrapper.rank > 0:
                params.append(wrapper.lora_A)
                params.append(wrapper.lora_B)
        return params

    def n_adapter_params(self) -> int:
        return int(sum(w.n_params for w in self.wrappers.values()))

    # ------------------------------------------------------------------
    # rank masks (stage routing)
    def _set_wrapper_masks(self, mask: torch.Tensor | None) -> None:
        by_device: dict[Any, torch.Tensor] = {}
        for wrapper in self.wrappers.values():
            if mask is None:
                wrapper.rank_mask = None
                continue
            dev = wrapper.lora_A.device
            if dev not in by_device:
                by_device[dev] = mask.to(device=dev, dtype=torch.float32)
            wrapper.rank_mask = by_device[dev]

    @contextmanager
    def fixed_rank_mask(self, mask):
        """One rank mask for every forward inside the block (None: no-op)."""
        if mask is None:
            yield
            return
        values = tuple(float(v) for v in mask)
        if len(values) != int(self.rank):
            raise ValueError(f"rank mask has {len(values)} entries for rank {self.rank}")
        previous = self._fixed_rank_mask
        self._fixed_rank_mask = values
        self._set_wrapper_masks(torch.tensor(values, dtype=torch.float32))
        try:
            yield
        finally:
            self._fixed_rank_mask = previous
            self._set_wrapper_masks(
                None if previous is None else torch.tensor(previous, dtype=torch.float32)
            )

    def route_masks(self, prompts) -> list[tuple[float, ...]] | None:
        """Per-prompt masks from ``rank_mask_fn``; None when nothing is masked."""
        if self.rank_mask_fn is None or self._fixed_rank_mask is not None:
            return None
        rank = int(self.rank)
        rows: list[tuple[float, ...]] = []
        masked = False
        for prompt in prompts:
            mask = self.rank_mask_fn(str(prompt))
            if mask is None:
                rows.append((1.0,) * rank)
                continue
            row = tuple(float(v) for v in mask)
            if len(row) != rank:
                raise ValueError(f"route mask has {len(row)} entries for rank {rank}")
            masked = masked or any(v != 1.0 for v in row)
            rows.append(row)
        return rows if masked else None

    @contextmanager
    def routed(self, prompts):
        """Mask each batch row by its prompt's route for one forward batch."""
        rows = self.route_masks(prompts)
        if rows is None:
            yield
            return
        self._set_wrapper_masks(torch.tensor(rows, dtype=torch.float32))
        try:
            yield
        finally:
            self._set_wrapper_masks(None)

    def snapshot_adapter(
        self, *, name: str | None = None, metadata: dict[str, Any] | None = None
    ) -> AdapterState:
        name = self.active_adapter_name if name is None else str(name)
        layers = {
            key: wrapper.get_adapter()
            for key, wrapper in self.wrappers.items()
        }
        alpha = next(iter(self.wrappers.values())).alpha if self.wrappers else 0.0
        return AdapterState(
            rank=self.rank,
            alpha=float(alpha),
            layers=layers,
            step=int(self._step_counter),
            name=name,
            metadata=dict(metadata or {}),
        )

    def register_adapter(
        self, name: str, state: AdapterState | None = None
    ) -> AdapterState:
        state = self.snapshot_adapter(name=name) if state is None else state.clone(name=name)
        self.adapter_bank[str(name)] = state
        return state

    def load_adapter_state(self, state: AdapterState, *, activate_name: str | None = None) -> None:
        if not self.wrappers:
            raise RuntimeError("no LoRA wrappers registered on this backbone")
        missing = set(self.wrappers) - set(state.layers)
        extra = set(state.layers) - set(self.wrappers)
        if missing or extra:
            raise ValueError(
                f"adapter layer mismatch: missing={sorted(missing)[:3]} extra={sorted(extra)[:3]}"
            )
        for key, wrapper in self.wrappers.items():
            A, B = state.layers[key]
            wrapper.set_adapter(A, B, alpha=float(state.alpha))
        self._step_counter = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(
            name=self.active_adapter_name
        )

    def activate_adapter(self, name: str) -> float:
        """Hot-swap the active adapter from the in-memory bank; return seconds."""
        if name not in self.adapter_bank:
            raise KeyError(f"unknown adapter {name!r}")
        t0 = time.perf_counter()
        self.load_adapter_state(self.adapter_bank[name], activate_name=name)
        return float(time.perf_counter() - t0)

    def save_adapter(self, state_or_name: AdapterState | str, path: str | Path) -> None:
        state = (
            self.adapter_bank[state_or_name]
            if isinstance(state_or_name, str) else state_or_name
        )
        payload = {
            "rank": int(state.rank),
            "alpha": float(state.alpha),
            "step": int(state.step),
            "name": state.name,
            "metadata": dict(state.metadata),
            "layers": {
                key: {"A": a, "B": b} for key, (a, b) in state.layers.items()
            },
        }
        torch.save(payload, str(path))

    @staticmethod
    def load_adapter_file(path: str | Path) -> AdapterState:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        layers = {
            key: (torch.as_tensor(v["A"], dtype=torch.float32).clone(),
                  torch.as_tensor(v["B"], dtype=torch.float32).clone())
            for key, v in payload["layers"].items()
        }
        return AdapterState(
            rank=int(payload["rank"]),
            alpha=float(payload["alpha"]),
            layers=layers,
            step=int(payload.get("step", 0)),
            name=str(payload.get("name", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    # ------------------------------------------------------------------
    # NME adapter primitives
    def grow_rank(self, k: int = 2, *, seed: int | None = None) -> int:
        if not self.wrappers:
            raise RuntimeError("no LoRA wrappers to grow")
        added = 0
        for idx, (key, wrapper) in enumerate(sorted(self.wrappers.items())):
            base_seed = 0 if seed is None else int(seed)
            added = wrapper.grow_rank(int(k), seed=base_seed + idx * 131)
        self._refresh_wrappers_cache()
        return int(added)

    def prune_rank(self, k: int = 1, *, min_rank: int = 1) -> int:
        if not self.wrappers:
            raise RuntimeError("no LoRA wrappers to prune")
        dropped = 0
        for wrapper in self.wrappers.values():
            dropped = wrapper.prune_rank(int(k), min_rank=int(min_rank))
        self._refresh_wrappers_cache()
        return int(dropped)

    def rank_importance(self) -> dict[str, list[float]]:
        return {
            key: [float(v) for v in wrapper.rank_importance().tolist()]
            for key, wrapper in self.wrappers.items()
        }

    def _refresh_wrappers_cache(self) -> None:
        # wrappers dict already holds live wrapper modules; nothing to rebuild.
        return None

    # ------------------------------------------------------------------
    # prompts / tokenization
    def format_prompt(
        self,
        messages: list[dict[str, str]] | str,
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if getattr(self.tokenizer, "chat_template", None):
            msgs = [
                {"role": m["role"], "content": m["content"]}
                for m in messages
            ]
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        parts = [
            "You are a concise Python programming assistant. Answer only with the requested code or text."
        ]
        for m in messages:
            parts.append(f"### {m['role'].capitalize()}:\n{m['content']}")
        if add_generation_prompt:
            parts.append("### Response:")
        return "\n".join(parts)

    def format_sft_pair(
        self,
        messages: list[dict[str, str]],
        completion: str,
    ) -> tuple[str, str]:
        """Return ``(prompt_text, completion_text)`` for completion-only SFT.

        Uses the tokenizer chat template when available; completion is exactly
        the assistant target plus the EOS token.
        """
        prompt_text = self.format_prompt(messages, add_generation_prompt=True)
        completion_text = str(completion)
        eos = getattr(self.tokenizer, "eos_token", None)
        if eos and not completion_text.endswith(eos):
            completion_text = completion_text + eos
        return prompt_text, completion_text

    def tokenize_pair(
        self,
        prompt_text: str,
        completion_text: str,
        *,
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        max_len = int(max_length or self.config.max_seq_len)
        prompt_ids = self.tokenizer(
            prompt_text, add_special_tokens=False
        ).input_ids
        completion_ids = self.tokenizer(
            completion_text, add_special_tokens=False
        ).input_ids
        if not completion_ids:
            completion_ids = [self.tokenizer.eos_token_id]
        # Leave at least one completion token.
        if len(prompt_ids) + len(completion_ids) > max_len:
            if len(prompt_ids) >= max_len:
                keep_prompt = max(1, max_len - min(len(completion_ids), max_len // 4))
                prompt_ids = prompt_ids[-keep_prompt:]
            room = max(1, max_len - len(prompt_ids))
            completion_ids = completion_ids[:room]
        input_ids = list(prompt_ids) + list(completion_ids)
        labels = [-100] * len(prompt_ids) + list(completion_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }

    def collate_pairs(
        self,
        pairs: list[tuple[str, str]],
        *,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        encoded = [
            self.tokenize_pair(p, c, max_length=max_length) for p, c in pairs
        ]
        if not encoded:
            raise ValueError("pairs must be non-empty")
        max_len = max(len(x["input_ids"]) for x in encoded)
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids, attention, labels = [], [], []
        for x in encoded:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attention.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(attention, dtype=torch.long, device=self.device),
            "labels": torch.tensor(labels, dtype=torch.long, device=self.device),
        }

    # ------------------------------------------------------------------
    # VRAM / memory
    def vram_report(self, *, reset_peak: bool = False) -> dict[str, float]:
        stats: dict[str, float] = {
            "model_allocated_gb": 0.0,
            "model_reserved_gb": 0.0,
            "model_peak_gb": 0.0,
            "gpu_free_gb": 0.0,
            "gpu_total_gb": 0.0,
            "gpu_other_used_gb": 0.0,
            "gpu_used_gb": 0.0,
        }
        if not torch.cuda.is_available():
            return stats
        dev = self.device
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats(idx)
        free, total = torch.cuda.mem_get_info(idx)
        allocated = torch.cuda.memory_allocated(idx)
        reserved = torch.cuda.memory_reserved(idx)
        peak = torch.cuda.max_memory_allocated(idx)
        stats.update(
            {
                "model_allocated_gb": float(allocated / 1e9),
                "model_reserved_gb": float(reserved / 1e9),
                "model_peak_gb": float(peak / 1e9),
                "gpu_free_gb": float(free / 1e9),
                "gpu_total_gb": float(total / 1e9),
                "gpu_other_used_gb": float((total - free - allocated) / 1e9),
                "gpu_used_gb": float((total - free) / 1e9),
            }
        )
        return stats

    # ------------------------------------------------------------------
    # scoring / generation / tuning
    def _resolve_example_pairs(self, examples) -> list[tuple[str, str]]:
        out = []
        for item in examples:
            if isinstance(item, dict):
                out.append((str(item["prompt"]), str(item["completion"])))
            else:
                out.append((str(item[0]), str(item[1])))
        return out

    def score_examples(
        self,
        examples,
        *,
        batch_size: int = 2,
        max_length: int | None = None,
    ) -> dict[str, float]:
        """Mean token NLL on ``(prompt, completion)`` pairs (no generation)."""
        pairs = self._resolve_example_pairs(examples)
        if not pairs:
            return {"loss": 0.0, "tokens": 0.0, "perplexity": 1.0}
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for start in range(0, len(pairs), int(batch_size)):
                batch_pairs = pairs[start:start + int(batch_size)]
                batch = self.collate_pairs(batch_pairs, max_length=max_length)
                with self.routed([p for p, _c in batch_pairs]):
                    out = self.model(**batch)
                n_tokens = int((batch["labels"] != -100).sum().item())
                total_loss += float(out.loss.detach().cpu()) * max(1, n_tokens)
                total_tokens += max(1, n_tokens)
        mean_loss = total_loss / max(1, total_tokens)
        return {
            "loss": float(mean_loss),
            "tokens": float(total_tokens),
            "perplexity": float(math.exp(min(mean_loss, 50.0))),
        }

    # Teacher log-probs are clamped here so a (numerically) empty top-k entry
    # or tail bucket contributes 0 instead of ``0 * -inf = nan``.
    _DISTILL_MIN_LOGP = -100.0

    DISTILL_POSITIONS = ("completion", "prompt", "all")

    def _build_distill_cache(
        self,
        pairs: list[tuple[str, str]],
        *,
        topk: int,
        positions: str = "completion",
        max_length: int | None = None,
        chunk_size: int = 256,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Run the *current* adapter as teacher and cache its top-k targets.

        One entry per ``(prompt, completion)`` pair, all tensors on CPU: the
        token ids, the logit rows that are distilled, and per row the
        teacher's top-k ids / log-probs plus the log tail mass.  ``positions``
        picks the rows: those predicting ``"completion"`` tokens (the
        teacher-forced targets that hard-target replay already pins),
        ``"prompt"`` tokens (the teacher's next-token distribution while
        reading the prompt, which no replay loss constrains) or ``"all"``.
        Also returns the mean per-position KL of the teacher logits against
        their own cache (``_distill_summary`` keys; a ~0 sanity value reported
        as ``distill_loss_before``).
        """
        if positions not in self.DISTILL_POSITIONS:
            raise ValueError(
                f"unknown distill positions {positions!r}; "
                f"expected one of {self.DISTILL_POSITIONS}"
            )
        cache: list[dict[str, Any]] = []
        sums = [0.0, 0.0]
        chunk = max(1, int(chunk_size))
        self.model.eval()
        with torch.no_grad():
            for pair in pairs:
                batch = self.collate_pairs([pair], max_length=max_length)
                # Row t predicts token t+1, so a row belongs to the completion
                # when its *next* label is a completion token and to the
                # prompt otherwise (prompt rows come first).
                is_completion = batch["labels"][0, 1:] != -100
                attended = batch["attention_mask"][0, 1:] != 0
                if positions == "completion":
                    keep = is_completion
                elif positions == "prompt":
                    keep = attended & ~is_completion
                else:
                    keep = attended | is_completion
                pos = keep.nonzero(as_tuple=True)[0]
                if int(pos.numel()) == 0:
                    continue
                n_prompt = int((keep & ~is_completion).sum().item())
                out = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                rows = self._distill_rows(out.logits, pos)
                k = max(1, min(int(topk), int(rows.shape[-1])))
                use_tail = k < int(rows.shape[-1])
                ids_parts, logp_parts, tail_parts = [], [], []
                for start in range(0, int(rows.shape[0]), chunk):
                    logp = torch.log_softmax(rows[start:start + chunk].float(), dim=-1)
                    vals, ids = torch.topk(logp, k, dim=-1)
                    if use_tail:
                        # ``vals`` already holds the top-k log-probs, so the
                        # buffer can be masked in place (no second copy).
                        tail = torch.logsumexp(
                            logp.scatter_(1, ids, float("-inf")), dim=1
                        )
                    else:
                        tail = torch.full_like(vals[:, 0], self._DISTILL_MIN_LOGP)
                    ids_parts.append(ids.cpu())
                    logp_parts.append(vals.clamp_min(self._DISTILL_MIN_LOGP).cpu())
                    tail_parts.append(tail.clamp_min(self._DISTILL_MIN_LOGP).cpu())
                    del logp, vals, ids, tail
                entry = {
                    "input_ids": batch["input_ids"].cpu(),
                    "attention_mask": batch["attention_mask"].cpu(),
                    "pos": pos.cpu(),
                    "n_prompt": n_prompt,
                    "topk_ids": torch.cat(ids_parts),
                    "topk_logp": torch.cat(logp_parts),
                    "tail_logp": torch.cat(tail_parts),
                }
                for i, part in enumerate(self._distill_region_sums(rows, entry, chunk)):
                    sums[i] += part
                cache.append(entry)
                del out, rows
        return cache, self._distill_summary(cache, sums)

    @staticmethod
    def _distill_rows(logits: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Select the ``(positions, vocab)`` logit rows of a batch-of-one."""
        pos = pos.to(logits.device)
        first, last = int(pos[0]), int(pos[-1])
        if last - first + 1 == int(pos.numel()):
            return logits[0, first:last + 1]  # contiguous: a view, no copy
        return logits[0].index_select(0, pos)

    @staticmethod
    def _distill_region_sums(
        rows: torch.Tensor, entry: dict[str, Any], chunk_size: int = 256
    ) -> tuple[float, float]:
        """Summed KL of ``rows`` vs the cached teacher: (prompt, completion)."""
        n_prompt = int(entry["n_prompt"])
        out = []
        for sl in (slice(0, n_prompt), slice(n_prompt, None)):
            out.append(
                float(
                    chunked_topk_kl_loss(
                        rows[sl], entry["topk_ids"][sl], entry["topk_logp"][sl],
                        entry["tail_logp"][sl], chunk_size=chunk_size, reduction="sum",
                    ).cpu()
                )
            )
        return out[0], out[1]

    @staticmethod
    def _distill_summary(
        cache: list[dict[str, Any]], sums: list[float]
    ) -> dict[str, float]:
        """Mean per-position KL overall and per region (nan for an empty one)."""
        n_prompt = sum(int(e["n_prompt"]) for e in cache)
        n_total = sum(int(e["pos"].numel()) for e in cache)
        n_completion = n_total - n_prompt
        nan = float("nan")
        return {
            "mean": float((sums[0] + sums[1]) / n_total) if n_total else nan,
            "prompt": float(sums[0] / n_prompt) if n_prompt else nan,
            "completion": float(sums[1] / n_completion) if n_completion else nan,
            "n_positions": int(n_total),
            "n_prompt_positions": int(n_prompt),
        }

    def _distill_forward(
        self, entry: dict[str, Any], *, reduction: str = "mean"
    ) -> torch.Tensor:
        """Student forward on one cached distill pair -> KL vs the teacher."""
        out = self.model(
            input_ids=entry["input_ids"].to(self.device),
            attention_mask=entry["attention_mask"].to(self.device),
        )
        rows = self._distill_rows(out.logits, entry["pos"])
        return chunked_topk_kl_loss(
            rows, entry["topk_ids"], entry["topk_logp"], entry["tail_logp"],
            reduction=reduction,
        )

    def _score_distill_cache(self, cache: list[dict[str, Any]]) -> dict[str, float]:
        """Per-position KL of the current adapter vs the cached teacher."""
        self.model.eval()
        sums = [0.0, 0.0]
        with torch.no_grad():
            for entry in cache:
                out = self.model(
                    input_ids=entry["input_ids"].to(self.device),
                    attention_mask=entry["attention_mask"].to(self.device),
                )
                rows = self._distill_rows(out.logits, entry["pos"])
                for i, part in enumerate(self._distill_region_sums(rows, entry)):
                    sums[i] += part
                del out, rows
        return self._distill_summary(cache, sums)

    def tune(self, task_examples, *, train_rank_mask=None, **kwargs) -> dict[str, Any]:
        """Gradient steps on the active adapter (see ``_tune``).

        ``train_rank_mask`` (opt-in, stage isolation): every forward of the
        tune -- the KL teacher cache taken on entry, the before/after scoring
        and every step -- runs with this one rank mask, so masked components
        neither act nor get gradients.  Weight decay would still shrink them:
        pair the mask with ``frozen_rank`` covering the masked prefix (the
        runner does).  None (default) changes nothing.  A ``rank_mask_fn``
        router never applies inside a tune: without a training mask every
        forward of the tune uses the full adapter.
        """
        router, self.rank_mask_fn = self.rank_mask_fn, None
        try:
            with self.fixed_rank_mask(train_rank_mask):
                return self._tune(task_examples, **kwargs)
        finally:
            self.rank_mask_fn = router

    def _tune(
        self,
        task_examples,
        *,
        steps: int = 8,
        lr: float = 2e-4,
        batch_size: int = 1,
        retention_examples=None,
        retention_weight: float = 0.2,
        anchor_state: AdapterState | None = None,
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
        """Gradient steps on active adapter with retention replay + anchor penalty.

        ``score_batch_size`` controls only the before/after loss scoring batches;
        long real-world prompts can pass ``1`` to halve the logits memory spike.

        Opt-in extras (defaults leave the update and RNG draws unchanged):

        * ``frozen_rank=k`` keeps rank components ``[0, k)`` of every wrapper
          (rows ``lora_A[:k]``, columns ``lora_B[:, :k]``) bit-identical: their
          gradients are zeroed before clipping and their values are restored
          after each optimizer step (so weight decay cannot move them either).
        * ``distill_examples`` + ``distill_weight`` add
          ``distill_weight * KL(teacher || student)`` where the teacher is the
          adapter exactly as it is on entry.  Its top-``distill_topk`` targets
          are cached on CPU before the first step; each step draws one pair
          from a generator of its own, so the task and replay batches are the
          same, step for step, with and without distillation.
          ``distill_positions`` selects the distilled rows: ``"completion"``
          (default), ``"prompt"`` or ``"all"`` (see ``_build_distill_cache``).
          With ``distill_examples`` but ``distill_weight == 0`` the KL is only
          measured (``distill_loss_before`` / ``distill_loss_after`` and the
          per-region ``distill_loss_after_prompt`` / ``_completion``) and the
          update stays that of the default path.
        * ``lora_b_lr_scale=c`` trains every ``lora_B`` with ``c * lr``.  After
          a ``grow_rank`` from ``r`` to ``r'`` the LoRA scale drops from
          ``alpha/r`` to ``alpha/r'``; with ``c = r'/r`` (and the old
          components frozen) the new components move the function like a
          fresh adapter at the original scale would, AdamW's step being
          independent of the gradient's scale.
        """
        task_pairs = self._resolve_example_pairs(task_examples)
        retention_pairs = self._resolve_example_pairs(retention_examples or [])
        params = self.adapter_parameters()
        if not task_pairs:
            raise ValueError("task_examples must be non-empty")
        if not params:
            return {
                "steps": 0, "n_params": 0, "task_loss_before": float("nan"),
                "task_loss_after": float("nan"), "retention_loss_before": float("nan"),
                "retention_loss_after": float("nan"), "loss_history": [],
                "seconds": 0.0, "peak_vram_gb": self.vram_report()["model_peak_gb"],
            }
        rng = torch.Generator().manual_seed(int(seed))
        params = self.adapter_parameters()
        if float(lora_b_lr_scale) != 1.0:
            b_ids = {id(w.lora_B) for w in self.wrappers.values()}
            optimizer = torch.optim.AdamW(
                [
                    {"params": [p for p in params if id(p) not in b_ids]},
                    {
                        "params": [p for p in params if id(p) in b_ids],
                        "lr": float(lr) * float(lora_b_lr_scale),
                    },
                ],
                lr=float(lr),
                weight_decay=float(weight_decay),
            )
        else:
            optimizer = torch.optim.AdamW(
                params, lr=float(lr), weight_decay=float(weight_decay)
            )
        anchor = None
        if anchor_state is not None and float(anchor_weight) > 0.0:
            # Mapping preserving wrapper order.
            anchor = {}
            for key, wrapper in self.wrappers.items():
                if wrapper.rank <= 0:
                    continue
                A, B = anchor_state.layers[key]
                if tuple(A.shape) != tuple(wrapper.lora_A.shape):
                    anchor = None
                    break
                anchor[key] = (
                    A.to(device=wrapper.lora_A.device, dtype=wrapper.lora_A.dtype),
                    B.to(device=wrapper.lora_B.device, dtype=wrapper.lora_B.dtype),
                )
        frozen: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        if int(frozen_rank) > 0:
            for key, wrapper in self.wrappers.items():
                k = min(int(frozen_rank), int(wrapper.rank))
                if k <= 0:
                    continue
                frozen[key] = (
                    k,
                    wrapper.lora_A.detach()[:k].clone(),
                    wrapper.lora_B.detach()[:, :k].clone(),
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        distill_pairs = self._resolve_example_pairs(distill_examples or [])
        distill_cache: list[dict[str, Any]] = []
        distill_before: dict[str, float] = {}
        if distill_pairs:
            # Teacher = the adapter as it is right now (before any step).
            distill_cache, distill_before = self._build_distill_cache(
                distill_pairs, topk=int(distill_topk),
                positions=str(distill_positions), max_length=max_length,
            )
        distill_on = bool(distill_cache) and float(distill_weight) > 0.0
        # Own generator: drawing distill pairs from ``rng`` would shift every
        # later task/replay draw and unpair the distilled run from its
        # undistilled twin.
        distill_rng = (
            torch.Generator().manual_seed(int(seed) + 7907) if distill_on else None
        )
        distill_history: list[float] = []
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
                # The adapter has blown up; further steps only burn time.  The
                # caller is expected to discard the candidate.
                diverged = True
                del out, task_loss
                break
            # Backpropagate the task loss first and release its graph before
            # the retention forward, so long real-world prompts never hold the
            # task and replay graphs in VRAM at the same time.  Gradients
            # accumulate, so the update equals (task + w*retention + a*anchor).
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
                # Third separate backward: the distill graph is built only
                # after the task and replay graphs have been released.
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
            if anchor is not None:
                penalty = 0.0
                for key, wrapper in self.wrappers.items():
                    if wrapper.rank <= 0:
                        continue
                    a0, b0 = anchor[key]
                    penalty = penalty + torch.mean((wrapper.lora_A - a0) ** 2)
                    penalty = penalty + torch.mean((wrapper.lora_B - b0) ** 2)
                (float(anchor_weight) * penalty).backward()
            if frozen:
                # Zero before clipping so frozen components neither move nor
                # eat into the clip norm of the trainable ones.
                for key, (k, _a0, _b0) in frozen.items():
                    wrapper = self.wrappers[key]
                    if wrapper.lora_A.grad is not None:
                        wrapper.lora_A.grad[:k].zero_()
                    if wrapper.lora_B.grad is not None:
                        wrapper.lora_B.grad[:, :k].zero_()
            if float(grad_clip) > 0:
                nn.utils.clip_grad_norm_(params, float(grad_clip))
            optimizer.step()
            if frozen:
                # A fresh AdamW with zero gradient leaves them untouched, but
                # decoupled weight decay would still shrink them: restore.
                with torch.no_grad():
                    for key, (k, a0, b0) in frozen.items():
                        wrapper = self.wrappers[key]
                        wrapper.lora_A[:k].copy_(a0)
                        wrapper.lora_B[:, :k].copy_(b0)
            steps_done = step + 1
        self.model.eval()
        seconds = float(time.perf_counter() - t0)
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
        self._step_counter += int(steps_done)
        report = self.vram_report()
        extra: dict[str, Any] = {}
        if int(frozen_rank) > 0:
            extra["frozen_rank"] = int(frozen_rank)
        if float(lora_b_lr_scale) != 1.0:
            extra["lora_b_lr_scale"] = float(lora_b_lr_scale)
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
            "peak_vram_gb": float(report["model_peak_gb"]),
        }

    def generate(
        self,
        prompts: list[str] | str,
        *,
        max_new_tokens: int = 160,
        batch_size: int = 4,
        do_sample: bool = False,
        temperature: float = 1.0,
        max_length: int | None = None,
        seed: int | None = None,
        stop_on_code_block: bool = False,
    ) -> list[str] | str:
        single = isinstance(prompts, str)
        prompt_list = [prompts] if single else [str(p) for p in prompts]
        max_len = int(max_length or self.config.max_seq_len)
        if seed is not None:
            torch.manual_seed(int(seed))
        self.model.eval()
        old_padding = self.tokenizer.padding_side
        old_use_cache = getattr(self.model.config, "use_cache", None)
        if old_use_cache is not None:
            self.model.config.use_cache = True
        stopping_criteria = None
        if stop_on_code_block:
            try:
                from transformers import StoppingCriteria, StoppingCriteriaList
            except ImportError:
                StoppingCriteria = None
            if StoppingCriteria is not None:
                tokenizer_ref = self.tokenizer

                class _CodeFenceStopping(StoppingCriteria):
                    def __init__(self, prompt_width: int):
                        super().__init__()
                        self.prompt_width = int(prompt_width)

                    def __call__(self, input_ids, scores, **kwargs) -> bool:
                        finished = 0
                        for row in input_ids:
                            text = tokenizer_ref.decode(
                                row[self.prompt_width:], skip_special_tokens=True
                            )
                            if text.count("```") >= 2:
                                finished += 1
                        return finished == int(input_ids.shape[0])

                stopping_criteria = StoppingCriteriaList()
        self.tokenizer.padding_side = "left"
        outputs_text: list[str] = []
        try:
            with torch.no_grad():
                for start in range(0, len(prompt_list), int(batch_size)):
                    batch_prompts = prompt_list[start:start + int(batch_size)]
                    enc = self.tokenizer(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_len,
                        add_special_tokens=False,
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    input_width = enc["input_ids"].shape[1]
                    if stop_on_code_block and stopping_criteria is not None:
                        stopping_criteria = StoppingCriteriaList([
                            _CodeFenceStopping(input_width)
                        ])
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": int(max_new_tokens),
                        "do_sample": bool(do_sample),
                        "pad_token_id": int(self.tokenizer.pad_token_id),
                        "eos_token_id": int(self.tokenizer.eos_token_id),
                        "use_cache": True,
                    }
                    if stopping_criteria is not None:
                        gen_kwargs["stopping_criteria"] = stopping_criteria
                    penalty = getattr(self.config, "repetition_penalty", None)
                    if penalty is not None:
                        gen_kwargs["repetition_penalty"] = float(penalty)
                    if do_sample:
                        gen_kwargs["temperature"] = float(temperature)
                    with self.routed(batch_prompts):
                        generated = self.model.generate(**enc, **gen_kwargs)
                    for row in generated:
                        new_tokens = row[input_width:]
                        outputs_text.append(
                            self.tokenizer.decode(
                                new_tokens, skip_special_tokens=True
                            )
                        )
        finally:
            self.tokenizer.padding_side = old_padding
            if old_use_cache is not None:
                self.model.config.use_cache = old_use_cache
        return outputs_text[0] if single else outputs_text


def _replace_with_lora_wrappers(
    model: nn.Module,
    *,
    target_names: set[str],
    adapter_dtype: torch.dtype,
    rank: int,
    alpha: float,
    dropout: float,
) -> dict[str, LoraLinearWrapper]:
    targets: list[tuple[nn.Module, str, str, nn.Module]] = []
    for parent_name, parent in model.named_modules():
        if isinstance(parent, LoraLinearWrapper):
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
    wrappers: dict[str, LoraLinearWrapper] = {}
    for idx, (parent, child_name, full, child) in enumerate(targets):
        wrapper = LoraLinearWrapper(
            child,
            full,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            adapter_dtype=adapter_dtype,
            seed=17 + idx * 31,
        )
        setattr(parent, child_name, wrapper)
        wrappers[full] = wrapper
    if not wrappers:
        raise RuntimeError(
            f"no target linear modules found for target_names={sorted(target_names)}"
        )
    return wrappers
