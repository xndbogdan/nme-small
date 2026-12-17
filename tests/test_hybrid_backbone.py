"""Unit tests for hot-swappable LoRA adapter primitives (no LLM download)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from nme.hybrid_backbone import (
    AdapterState,
    HybridBackboneConfig,
    HybridLlmBackbone,
    LoraLinearWrapper,
)


def _wrapper(rank=2, alpha=4.0, in_f=8, out_f=6):
    base = nn.Linear(in_f, out_f)
    w = LoraLinearWrapper(base, "test.proj", rank=rank, alpha=alpha, seed=3)
    return base, w


def test_lora_zero_init_function_preserving_growth_prune_and_swap() -> None:
    torch.manual_seed(10)
    base, w = _wrapper(rank=2, alpha=4.0)
    x = torch.randn(3, 5, 8)
    base_out = base(x)
    torch.testing.assert_close(w(x), base_out)
    assert w.rank == 2 and w.n_params == 2 * (8 + 6)

    # Deterministic nonzero low-rank update; growth must preserve output exactly.
    with torch.no_grad():
        w.lora_A.copy_(torch.randn_like(w.lora_A))
        w.lora_B.copy_(torch.randn_like(w.lora_B))
    y_before = w(x).detach().clone()
    old_state = w.get_adapter()
    assert w.grow_rank(3, seed=7) == 3
    assert w.rank == 5 and w.n_params == 5 * (8 + 6)
    torch.testing.assert_close(w(x).detach(), y_before, atol=1e-5, rtol=1e-5)
    grown_state = w.get_adapter()
    assert grown_state[0].shape == (5, 8) and grown_state[1].shape == (6, 5)
    # New outgoing weights are zero; scale correction preserves old contribution.
    assert torch.allclose(grown_state[1][:, 2:], torch.zeros(6, 3))

    # Pruning removes low-importance components and changes rank cleanly.
    assert w.prune_rank(2, min_rank=1) == 2
    assert w.rank == 3
    assert torch.isfinite(w(x)).all()

    # Snapshot restore + hot-swap bank.
    w.set_adapter(*grown_state, alpha=4.0)
    torch.testing.assert_close(w(x).detach(), y_before, atol=1e-5, rtol=1e-5)
    w.set_adapter(*old_state, alpha=4.0)
    assert w.rank == 2
    assert w.n_params == 2 * (8 + 6)


def test_hybrid_backbone_snapshot_bank_save_load_and_rank_ops(tmp_path) -> None:
    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)

    class _Tok:
        pad_token_id = 0
        eos_token = "</s>"
        eos_token_id = 0
        chat_template = None

    torch.manual_seed(11)
    model = _Tiny()
    w = LoraLinearWrapper(model.q_proj, "q_proj", rank=2, alpha=8.0, seed=5)
    model.q_proj = w
    bb = HybridLlmBackbone(
        model, _Tok(), HybridBackboneConfig(adapter_rank=2, adapter_alpha=8.0),
        {"q_proj": w}, device=torch.device("cpu"),
    )
    assert bb.rank == 2 and bb.n_adapter_params() == 2 * (8 + 8)
    with torch.no_grad():
        w.lora_A.copy_(torch.randn_like(w.lora_A))
        w.lora_B.copy_(torch.randn_like(w.lora_B))
    state_v1 = bb.snapshot_adapter(name="v1")
    assert state_v1.n_params() == 32
    # Mutate adapter, then hot-swap back to snapshot.
    with torch.no_grad():
        w.lora_B.zero_()
    bb.adapter_bank["v1"] = state_v1
    dt = bb.activate_adapter("v1")
    assert dt >= 0.0
    assert torch.allclose(w.lora_B, state_v1.layers["q_proj"][1].to(w.lora_B.dtype))
    # Grow/prune through backbone updates rank/params.
    assert bb.grow_rank(2, seed=9) == 2
    assert bb.rank == 4 and bb.n_adapter_params() == 4 * (8 + 8)
    assert bb.prune_rank(1, min_rank=1) == 1
    assert bb.rank == 3
    # Save and reload adapter file.
    path = tmp_path / "adapter.npz"
    bb.save_adapter("v1", path)
    loaded = HybridLlmBackbone.load_adapter_file(path)
    assert isinstance(loaded, AdapterState)
    assert loaded.rank == 2 and loaded.alpha == 8.0
    assert loaded.metadata == {}
    assert loaded.layers["q_proj"][0].shape == (2, 8)
    # Load saved state back into wrappers of matching rank.
    bb.load_adapter_state(loaded, activate_name="v1_loaded")
    assert bb.rank == 2
    assert bb.active_adapter_name == "v1_loaded"
    # VRAM report is safe on CPU.
    rep = bb.vram_report()
    assert rep["model_allocated_gb"] == 0.0


def test_chunked_causal_lm_loss_matches_reference_and_grads() -> None:
    import torch.nn.functional as F

    from nme.hybrid_backbone import chunked_causal_lm_loss

    torch.manual_seed(0)
    vocab, batch, seq = 41, 2, 29
    logits = torch.randn(batch, seq, vocab, dtype=torch.float16, requires_grad=True)
    labels = torch.full((batch, seq), -100, dtype=torch.long)
    labels[0, 4:] = torch.randint(0, vocab, (seq - 4,))
    labels[1, 9:] = torch.randint(0, vocab, (seq - 9,))
    out = chunked_causal_lm_loss(logits, labels, vocab, chunk_size=7)
    out.backward()
    grad = logits.grad.detach().clone().float()
    ref_logits = logits.detach().clone().float().requires_grad_(True)
    shifted = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous().view(-1)
    ref = F.cross_entropy(ref_logits.view(-1, vocab), shifted, ignore_index=-100)
    ref.backward()
    assert out.item() == pytest.approx(ref.item(), rel=1e-4, abs=1e-4)
    torch.testing.assert_close(grad, ref_logits.grad.float(), atol=2e-3, rtol=2e-2)
    zero = chunked_causal_lm_loss(
        logits.detach().requires_grad_(True), torch.full((batch, seq), -100), vocab
    )
    assert zero.item() == 0.0
    shift = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    out2 = chunked_causal_lm_loss(
        logits.detach().requires_grad_(True), labels, vocab, shift_labels=shift, chunk_size=11
    )
    assert out2.item() == pytest.approx(out.item(), rel=1e-5)


def test_tune_stops_on_non_finite_loss() -> None:
    from types import SimpleNamespace

    class _Tok:
        pad_token_id = 0
        eos_token = "~"
        eos_token_id = 1
        chat_template = None

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[2 + (ord(c) % 30) for c in text])

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.q_proj = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 32, bias=False)
            self.poison_after = None
            self.train_calls = 0

        def forward(self, input_ids, attention_mask=None, labels=None):
            logits = self.head(torch.tanh(self.q_proj(self.emb(input_ids))))
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100
            )
            if self.training:
                self.train_calls += 1
                if self.poison_after is not None and self.train_calls > self.poison_after:
                    loss = loss * float("nan")
            return SimpleNamespace(loss=loss, logits=logits)

    def build():
        torch.manual_seed(21)
        model = _LM()
        for p in model.parameters():
            p.requires_grad_(False)
        w = LoraLinearWrapper(model.q_proj, "q_proj", rank=2, alpha=8.0, seed=5)
        model.q_proj = w
        bb = HybridLlmBackbone(
            model, _Tok(), HybridBackboneConfig(adapter_rank=2, adapter_alpha=8.0, max_seq_len=64),
            {"q_proj": w}, device=torch.device("cpu"),
        )
        return bb, model

    pairs = [("ab", "cdcd"), ("ef", "ghgh")]
    bb, _ = build()
    ok = bb.tune(pairs, steps=6, lr=1e-2, seed=4)
    assert ok["steps"] == 6 and not ok["diverged"] and len(ok["loss_history"]) == 6

    bb, model = build()
    model.poison_after = 3
    bad = bb.tune(pairs, steps=6, lr=1e-2, seed=4)
    # Three finite steps were applied; the fourth loss was non-finite and no
    # further step ran.
    assert bad["diverged"] and bad["steps"] == 3
    assert len(bad["loss_history"]) == 4 and np.isnan(bad["loss_history"][-1])
    assert bad["loss_history"][:3] == ok["loss_history"][:3]
    assert bb._step_counter == 3
    assert all(torch.isfinite(p).all() for p in bb.adapter_parameters())
