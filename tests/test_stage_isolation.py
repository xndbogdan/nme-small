"""CPU tests for opt-in stage isolation (frozen rank) and KL distillation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nme.hybrid_backbone import (
    HybridBackboneConfig,
    HybridLlmBackbone,
    LoraLinearWrapper,
    chunked_topk_kl_loss,
)
from nme.idle_sleep import (
    IdleSleepConfig,
    IdleSleepRunner,
    SleepEpisode,
    append_episode,
    new_episode_id,
)

VOCAB = 32


class _Tok:
    pad_token_id = 0
    eos_token = "~"
    eos_token_id = 1
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[2 + (ord(c) % 30) for c in text])


class _LM(nn.Module):
    """Tiny causal-LM stand-in: returns logits, and a loss when given labels."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 8)
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, VOCAB, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        h = torch.tanh(self.q_proj(self.emb(input_ids)))
        h = h + torch.tanh(self.v_proj(h))
        logits = self.head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return SimpleNamespace(loss=loss, logits=logits)


def _build(rank: int = 2) -> HybridLlmBackbone:
    torch.manual_seed(21)
    model = _LM()
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = {}
    for idx, name in enumerate(("q_proj", "v_proj")):
        w = LoraLinearWrapper(getattr(model, name), name, rank=rank, alpha=8.0, seed=5 + idx)
        setattr(model, name, w)
        wrappers[name] = w
    return HybridLlmBackbone(
        model, _Tok(), HybridBackboneConfig(adapter_rank=rank, adapter_alpha=8.0, max_seq_len=64),
        wrappers, device=torch.device("cpu"),
    )


STAGE_A = [("ab", "cdcdcd"), ("ef", "ghghgh"), ("ij", "klklkl")]
STAGE_B = [("mn", "opopop"), ("qr", "ststst"), ("uv", "wxwxwx")]
QA = [("12", "3434"), ("56", "7878")]


def _stage_a_backbone() -> HybridLlmBackbone:
    """Backbone whose rank-2 adapter has already learned stage A."""
    bb = _build(rank=2)
    res = bb.tune(STAGE_A, steps=30, lr=2e-2, seed=1)
    assert res["task_loss_after"] < res["task_loss_before"]
    return bb


# ---------------------------------------------------------------------------
# chunked top-k KL
# ---------------------------------------------------------------------------
def _teacher_cache(t_logits: torch.Tensor, k: int):
    logp = torch.log_softmax(t_logits.float(), dim=-1)
    vals, ids = torch.topk(logp, k, dim=-1)
    if k < t_logits.shape[-1]:
        tail = torch.logsumexp(logp.scatter(1, ids, float("-inf")), dim=1)
    else:
        tail = torch.full((t_logits.shape[0],), -100.0)
    return ids, vals, tail


def test_chunked_topk_kl_matches_reference_and_grads() -> None:
    torch.manual_seed(0)
    n, vocab, k = 23, 41, 6
    t_logits = torch.randn(n, vocab) * 2.0
    s_logits = (torch.randn(n, vocab) * 2.0).to(torch.float16).requires_grad_(True)
    ids, t_logp, t_tail = _teacher_cache(t_logits, k)

    out = chunked_topk_kl_loss(s_logits, ids, t_logp, t_tail, chunk_size=5)
    out.backward()
    grad = s_logits.grad.detach().clone().float()

    # Reference: coarsen both distributions to (k + 1) buckets, plain KL.
    ref_in = s_logits.detach().clone().float().requires_grad_(True)
    q = torch.softmax(ref_in, dim=-1)
    q_top = q.gather(1, ids)
    q_all = torch.cat([q_top, 1.0 - q_top.sum(1, keepdim=True)], dim=1)
    p_all = torch.cat([t_logp.exp(), t_tail.exp()[:, None]], dim=1)
    torch.testing.assert_close(p_all.sum(1), torch.ones(n), atol=1e-5, rtol=0)
    ref = (p_all * (p_all.log() - q_all.log())).sum() / n
    ref.backward()
    assert out.item() == pytest.approx(ref.item(), rel=1e-4, abs=1e-5)
    assert out.item() > 0.0
    torch.testing.assert_close(grad, ref_in.grad, atol=2e-3, rtol=2e-2)

    # Chunking does not change the value; "sum" is n times "mean".
    whole = chunked_topk_kl_loss(s_logits.detach(), ids, t_logp, t_tail, chunk_size=1000)
    assert whole.item() == pytest.approx(out.item(), rel=1e-5)
    total = chunked_topk_kl_loss(s_logits.detach(), ids, t_logp, t_tail, reduction="sum")
    assert total.item() == pytest.approx(out.item() * n, rel=1e-5)

    # Student == teacher gives ~0, and every per-position KL is non-negative.
    same = chunked_topk_kl_loss(t_logits, ids, t_logp, t_tail, chunk_size=4)
    assert abs(same.item()) < 1e-6
    for i in range(n):
        row = chunked_topk_kl_loss(
            s_logits.detach()[i:i + 1], ids[i:i + 1], t_logp[i:i + 1], t_tail[i:i + 1]
        )
        assert row.item() >= -1e-6

    # k == vocab drops the tail bucket and equals the full-vocabulary KL.
    ids_f, logp_f, tail_f = _teacher_cache(t_logits, vocab)
    full = chunked_topk_kl_loss(s_logits.detach().float(), ids_f, logp_f, tail_f, chunk_size=7)
    ref_full = F.kl_div(
        torch.log_softmax(s_logits.detach().float(), dim=-1),
        torch.log_softmax(t_logits, dim=-1),
        log_target=True,
        reduction="sum",
    ) / n
    assert full.item() == pytest.approx(ref_full.item(), rel=1e-4)
    assert torch.isfinite(full)

    empty = chunked_topk_kl_loss(s_logits[:0], ids[:0], t_logp[:0], t_tail[:0])
    assert empty.item() == 0.0
    with pytest.raises(ValueError):
        chunked_topk_kl_loss(s_logits[:3], ids, t_logp, t_tail)


# ---------------------------------------------------------------------------
# default path is unchanged
# ---------------------------------------------------------------------------
def _reference_tune(bb, task_pairs, *, steps, lr, retention_pairs, retention_weight,
                    anchor_state, anchor_weight, weight_decay, grad_clip, seed):
    """The pre-isolation tune loop: task + replay + anchor, three draws max."""
    rng = torch.Generator().manual_seed(int(seed))
    params = bb.adapter_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    anchor = {
        key: (anchor_state.layers[key][0].clone(), anchor_state.layers[key][1].clone())
        for key in bb.wrappers
    }
    bb.model.train()
    history = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(task_pairs), (1,), generator=rng).tolist()
        out = bb.model(**bb.collate_pairs([task_pairs[i] for i in idx]))
        history.append(float(out.loss.detach()))
        out.loss.backward()
        r_idx = torch.randint(0, len(retention_pairs), (1,), generator=rng).tolist()
        r_out = bb.model(**bb.collate_pairs([retention_pairs[i] for i in r_idx]))
        (retention_weight * r_out.loss).backward()
        penalty = 0.0
        for key, w in bb.wrappers.items():
            a0, b0 = anchor[key]
            penalty = penalty + torch.mean((w.lora_A - a0) ** 2)
            penalty = penalty + torch.mean((w.lora_B - b0) ** 2)
        (anchor_weight * penalty).backward()
        nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
    bb.model.eval()
    return history


def test_default_tune_matches_pre_isolation_semantics() -> None:
    kw = dict(steps=7, lr=1e-2, retention_weight=0.2, anchor_weight=0.01,
              weight_decay=0.01, grad_clip=1.0, seed=9)
    ref_bb = _stage_a_backbone()
    ref_hist = _reference_tune(
        ref_bb, STAGE_B, retention_pairs=QA, anchor_state=ref_bb.snapshot_adapter(), **kw
    )

    bb = _stage_a_backbone()
    res = bb.tune(
        STAGE_B, retention_examples=QA, anchor_state=bb.snapshot_adapter(), batch_size=1, **kw
    )
    assert res["loss_history"] == ref_hist
    for key in bb.wrappers:
        assert torch.equal(bb.wrappers[key].lora_A, ref_bb.wrappers[key].lora_A)
        assert torch.equal(bb.wrappers[key].lora_B, ref_bb.wrappers[key].lora_B)
    # No opt-in keys leak into the default result dict.
    assert sorted(res) == sorted([
        "steps", "diverged", "n_params", "task_loss_before", "task_loss_after",
        "retention_loss_before", "retention_loss_after", "loss_history", "seconds",
        "peak_vram_gb",
    ])

    # Explicit "off" values are the same code path.
    bb2 = _stage_a_backbone()
    res2 = bb2.tune(
        STAGE_B, retention_examples=QA, anchor_state=bb2.snapshot_adapter(), batch_size=1,
        frozen_rank=0, distill_examples=None, distill_weight=0.0, **kw
    )
    assert res2["loss_history"] == ref_hist and sorted(res2) == sorted(res)
    # A weight without a pool is also a no-op (nothing to distill from).
    bb3 = _stage_a_backbone()
    res3 = bb3.tune(
        STAGE_B, retention_examples=QA, anchor_state=bb3.snapshot_adapter(), batch_size=1,
        distill_examples=[], distill_weight=3.0, **kw
    )
    assert res3["loss_history"] == ref_hist and "distill_loss_after" not in res3


# ---------------------------------------------------------------------------
# frozen rank
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_frozen_rank_components_are_bit_identical(weight_decay) -> None:
    bb = _stage_a_backbone()
    probe = bb.collate_pairs([STAGE_A[0]])
    with torch.no_grad():
        logits_before_grow = bb.model(**probe).logits.clone()
    assert bb.grow_rank(2, seed=3) == 2 and bb.rank == 4
    with torch.no_grad():
        logits_after_grow = bb.model(**probe).logits.clone()
    # The grow is function-preserving, so the grown adapter is a valid teacher.
    torch.testing.assert_close(logits_after_grow, logits_before_grow, atol=1e-5, rtol=1e-5)
    grown = bb.snapshot_adapter(name="grown")

    res = bb.tune(
        STAGE_B, steps=12, lr=2e-2, retention_examples=QA, anchor_state=grown,
        anchor_weight=0.01, weight_decay=weight_decay, seed=2, frozen_rank=2,
    )
    assert res["frozen_rank"] == 2 and res["steps"] == 12
    assert res["task_loss_after"] < res["task_loss_before"]
    for key, wrapper in bb.wrappers.items():
        a0, b0 = grown.layers[key]
        assert torch.equal(wrapper.lora_A.detach()[:2], a0[:2])
        assert torch.equal(wrapper.lora_B.detach()[:, :2], b0[:, :2])
        assert not torch.equal(wrapper.lora_A.detach()[2:], a0[2:])
        assert not torch.equal(wrapper.lora_B.detach()[:, 2:], b0[:, 2:])

    # Control: without frozen_rank the same tune does overwrite the old rows.
    bb.load_adapter_state(grown)
    bb.tune(
        STAGE_B, steps=12, lr=2e-2, retention_examples=QA, anchor_state=grown,
        anchor_weight=0.01, weight_decay=weight_decay, seed=2,
    )
    for key, wrapper in bb.wrappers.items():
        a0, b0 = grown.layers[key]
        assert not torch.equal(wrapper.lora_A.detach()[:2], a0[:2])
        assert not torch.equal(wrapper.lora_B.detach()[:, :2], b0[:, :2])

    # frozen_rank >= rank freezes everything.
    bb.load_adapter_state(grown)
    bb.tune(STAGE_B, steps=3, lr=2e-2, weight_decay=weight_decay, seed=2, frozen_rank=99)
    for key, wrapper in bb.wrappers.items():
        a0, b0 = grown.layers[key]
        assert torch.equal(wrapper.lora_A.detach(), a0)
        assert torch.equal(wrapper.lora_B.detach(), b0)


# ---------------------------------------------------------------------------
# KL distillation
# ---------------------------------------------------------------------------
def test_distillation_reduces_drift_from_teacher() -> None:
    kw = dict(steps=25, lr=2e-2, retention_examples=QA, retention_weight=0.2, seed=6)

    plain_bb = _stage_a_backbone()
    plain = plain_bb.tune(STAGE_B, **kw)

    # Measurement only: weight 0 with a pool leaves the update untouched.
    meas_bb = _stage_a_backbone()
    meas = meas_bb.tune(STAGE_B, distill_examples=STAGE_A, distill_weight=0.0, distill_topk=8, **kw)
    assert meas["loss_history"] == plain["loss_history"]
    assert meas["distill_loss_history"] == []
    for key in meas_bb.wrappers:
        assert torch.equal(meas_bb.wrappers[key].lora_B, plain_bb.wrappers[key].lora_B)
    assert meas["distill_pairs"] == len(STAGE_A) and meas["distill_topk"] == 8
    assert abs(meas["distill_loss_before"]) < 1e-6
    assert meas["distill_loss_after"] > 1e-3

    dist_bb = _stage_a_backbone()
    dist = dist_bb.tune(STAGE_B, distill_examples=STAGE_A, distill_weight=5.0, distill_topk=8, **kw)
    assert abs(dist["distill_loss_before"]) < 1e-6
    assert len(dist["distill_loss_history"]) == dist["steps"] == 25
    assert dist["distill_loss_history"][0] == pytest.approx(0.0, abs=1e-6)
    assert all(math.isfinite(v) and v >= -1e-6 for v in dist["distill_loss_history"])
    assert 0.0 < dist["distill_loss_after"] < meas["distill_loss_after"]
    assert dist["distill_weight"] == 5.0
    # Distillation changes the update (so it must differ from the plain run)
    # but the task draws are the same, so step 0 sees the same task loss.
    assert dist["loss_history"][0] == plain["loss_history"][0]
    assert dist["loss_history"] != plain["loss_history"]
    # The stage-B task is still learned.
    assert dist["task_loss_after"] < dist["task_loss_before"]

    # Full-vocabulary top-k (no tail bucket) stays finite and ~0 before.
    full_bb = _stage_a_backbone()
    full = full_bb.tune(
        STAGE_B, distill_examples=STAGE_A, distill_weight=5.0, distill_topk=10_000, **kw
    )
    assert abs(full["distill_loss_before"]) < 1e-6
    assert math.isfinite(full["distill_loss_after"]) and full["distill_loss_after"] > 0.0

    # Cached teacher targets live on CPU.
    cache, before = dist_bb._build_distill_cache(STAGE_A, topk=8)
    assert abs(before["mean"]) < 1e-6 and len(cache) == len(STAGE_A)
    assert all(e["topk_ids"].device.type == "cpu" for e in cache)


def test_distill_cache_positions_align_with_completion_tokens() -> None:
    bb = _stage_a_backbone()
    cache, before = bb._build_distill_cache([("ab", "cdcdcd")], topk=4)
    (entry,) = cache
    batch = bb.collate_pairs([("ab", "cdcdcd")])
    n_completion = int((batch["labels"][0] != -100).sum())
    # One teacher row per completion token; row t predicts token t + 1.
    assert entry["pos"].tolist() == list(range(2 - 1, 2 - 1 + n_completion))
    assert entry["topk_ids"].shape == (n_completion, 4)
    assert entry["topk_logp"].shape == (n_completion, 4)
    assert entry["tail_logp"].shape == (n_completion,)
    with torch.no_grad():
        logp = torch.log_softmax(bb.model(**batch).logits[0].float(), dim=-1)
    vals, ids = torch.topk(logp[entry["pos"]], 4, dim=-1)
    assert torch.equal(ids, entry["topk_ids"])
    torch.testing.assert_close(vals, entry["topk_logp"])
    mass = entry["topk_logp"].exp().sum(1) + entry["tail_logp"].exp()
    torch.testing.assert_close(mass, torch.ones(n_completion), atol=1e-5, rtol=0)
    assert abs(before["mean"]) < 1e-6 and abs(before["completion"]) < 1e-6
    assert math.isnan(before["prompt"]) and entry["n_prompt"] == 0


def test_distill_and_frozen_rank_compose() -> None:
    bb = _stage_a_backbone()
    bb.grow_rank(2, seed=3)
    grown = bb.snapshot_adapter(name="grown")
    res = bb.tune(
        STAGE_B, steps=10, lr=2e-2, seed=6, frozen_rank=2, anchor_state=grown,
        anchor_weight=0.01, distill_examples=STAGE_A, distill_weight=2.0, distill_topk=8,
    )
    # Teacher is the grown (function-identical) adapter: KL starts at ~0.
    assert abs(res["distill_loss_before"]) < 1e-6 and res["frozen_rank"] == 2
    for key, wrapper in bb.wrappers.items():
        a0, b0 = grown.layers[key]
        assert torch.equal(wrapper.lora_A.detach()[:2], a0[:2])
        assert torch.equal(wrapper.lora_B.detach()[:, :2], b0[:, :2])
        assert not torch.equal(wrapper.lora_B.detach()[:, 2:], b0[:, 2:])


# ---------------------------------------------------------------------------
# runner on a real (tiny) backbone: rank-changing rollback and promotion
# ---------------------------------------------------------------------------
def _task(task_id: str, name: str) -> SimpleNamespace:
    return SimpleNamespace(task_id=task_id, hidden_tests=f"def {name}():\n    assert True")


def _episode(task_id: str, stage: int, pair) -> SleepEpisode:
    return SleepEpisode(
        episode_id=new_episode_id(task_id), task_id=task_id, stage=stage,
        prompt=pair[0], completion=pair[1], diff="", verifier_pass=True,
    )


def test_runner_grow_freeze_rollback_and_promotion_on_real_adapter(tmp_path) -> None:
    bb = _build(rank=2)
    control = {"stage1_ok": False}
    logs: list[str] = []

    def gate_eval(backbone, tasks):
        rows = []
        for task in tasks:
            if task.task_id == "dev0":
                ok = backbone._step_counter >= 4
            else:
                ok = control["stage1_ok"] and backbone._step_counter >= 8
            name = task.hidden_tests.split("def ", 1)[1].split("(", 1)[0]
            rows.append({"task_id": task.task_id, "outcomes": [[name, bool(ok)]]})
        return rows

    def retention_eval(_backbone):
        return {"capability_error": 0.0, "capability_correct_nll": 0.05}

    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state", episodes_path=tmp_path / "episodes.jsonl",
        tune_steps=4, tune_attempts=2, lr=2e-2, bootstrap_samples=200, max_seq_len=64,
        stage_isolation="grow_freeze", isolation_rank=2, isolation_max_rank=4,
        distill_weight=1.0, distill_topk=8,
    )
    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=gate_eval, retention_eval=retention_eval,
        gate_tasks_by_stage={0: [_task("dev0", "test_a")], 1: [_task("dev1", "test_b")]},
        replay_pairs=QA, resource_probe=None, logger=logs.append,
    )
    append_episode(cfg.episodes_path, _episode("s0", 0, STAGE_A[0]))

    # Stage 0 from the zero v0: nothing to protect, plain rank-2 tune.
    r0 = runner.run_once(check_resources=False)
    a0 = r0["tune_attempts"][0]
    assert a0["status"] == "promoted" and r0["active_after"] == "v1"
    assert a0["isolation"]["applied"] is False
    assert a0["isolation"]["reason"] == "no_promoted_weights"
    assert a0["rank_before"] == 2 and a0["rank_after"] == 2 and bb.rank == 2
    assert a0["distill"]["applied"] is False and "distill_loss_after" not in a0["train"]
    assert "frozen_rank" not in a0["train"]
    v1 = HybridLlmBackbone.load_adapter_file(runner.store.adapter_path("v1"))
    assert v1.rank == 2

    # Stage 1, gate refuses: both attempts grew to rank 4 and were rolled back
    # to the rank-2 v1 weights exactly.
    append_episode(cfg.episodes_path, _episode("s1", 1, STAGE_B[0]))
    r1 = runner.run_once(check_resources=False)
    assert [a["status"] for a in r1["tune_attempts"]] == ["edit_rejected", "edit_rejected"]
    for a in r1["tune_attempts"]:
        assert a["isolation"]["applied"] and a["isolation"]["frozen_rank"] == 2
        assert a["isolation"]["added_rank"] == 2 and a["isolation"]["rank_tuned"] == 4
        assert a["rank_before"] == 2 and a["rank_after"] == 2
        assert a["train"]["frozen_rank"] == 2 and a["train"]["n_params"] == 4 * 16 * 2
        assert a["distill"] == {
            "weight": 1.0, "topk": 8, "positions": "completion", "n_pairs": 1,
            "applied": True, "measured": True, "teacher": "v1",
        }
        # Rank 2 -> 4 halves the LoRA scale; lora_B trains at twice the lr.
        assert a["isolation"]["lora_scale_ratio"] == 0.5
        assert a["isolation"]["lora_b_lr_scale"] == 2.0
        assert a["isolation"]["effective_step_ratio"] == 1.0
        assert a["train"]["lora_b_lr_scale"] == 2.0
        assert abs(a["train"]["distill_loss_before"]) < 1e-6
        assert a["train"]["distill_loss_after"] > 0.0
    assert r1["active_after"] == "v1" and r1["rank_after"] == 2 and bb.rank == 2
    assert bb.active_adapter_name == "v1"
    for key, wrapper in bb.wrappers.items():
        assert wrapper.lora_A.shape == (2, 8) and wrapper.lora_B.shape == (8, 2)
        assert torch.equal(wrapper.lora_A.detach(), v1.layers[key][0])
        assert torch.equal(wrapper.lora_B.detach(), v1.layers[key][1])
    assert (runner.store.active_info() or {})["active"] == "v1"

    # Stage 1 again, gate accepts: the grown rank-4 adapter is what is saved,
    # with v1's components intact (B rescaled by the function-preserving grow).
    control["stage1_ok"] = True
    append_episode(cfg.episodes_path, _episode("s1b", 1, STAGE_B[1]))
    r2 = runner.run_once(check_resources=False)
    a2 = r2["tune_attempts"][0]
    assert a2["status"] == "promoted" and r2["active_after"] == "v2"
    assert a2["rank_before"] == 2 and a2["rank_after"] == 4 and r2["rank_after"] == 4
    v2 = HybridLlmBackbone.load_adapter_file(runner.store.adapter_path("v2"))
    assert v2.rank == 4
    for key in bb.wrappers:
        a_new, b_new = v2.layers[key]
        assert a_new.shape == (4, 8) and b_new.shape == (8, 4)
        assert torch.equal(a_new[:2], v1.layers[key][0])
        assert torch.equal(b_new[:, :2], v1.layers[key][1] * 2.0)
        assert float(b_new[:, 2:].abs().sum()) > 0.0

    # At the cap (4 + 2 > 4) the next stage-1 tune falls back to the shared
    # subspace, says so, and keeps the rank.
    append_episode(cfg.episodes_path, _episode("s1c", 1, STAGE_B[2]))
    r3 = runner.run_once(check_resources=False)
    for a in r3["tune_attempts"]:
        assert a["isolation"]["applied"] is False
        assert a["isolation"]["reason"] == "isolation_max_rank_reached"
        assert a["rank_before"] == 4 and a["rank_after"] == 4
        assert "frozen_rank" not in a["train"]
        assert a["distill"]["n_pairs"] == 2 and a["distill"]["teacher"] == "v2"
    assert any("isolation_max_rank_reached" in m and "falling back" in m for m in logs)
    assert bb.rank == 4

    # A fresh process reloads the rank-4 promoted adapter into rank-2 wrappers.
    bb_new = _build(rank=2)
    runner_new = IdleSleepRunner(
        bb_new, config=cfg, gate_eval=gate_eval, retention_eval=retention_eval,
        gate_tasks_by_stage={0: [_task("dev0", "test_a")]}, logger=logs.append,
    )
    active = runner_new._ensure_active_loaded()
    assert active == (runner.store.active_info() or {})["active"]
    assert bb_new.rank == 4


# ---------------------------------------------------------------------------
# review fixes: KL chunk memory, paired sampling, scale compensation, positions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [5, 17])  # 17 == vocab: no tail bucket
def test_topk_kl_analytic_gradient_matches_autograd(k) -> None:
    torch.manual_seed(3)
    n, vocab = 11, 17
    t_logits = torch.randn(n, vocab) * 3.0
    ids, t_logp, t_tail = _teacher_cache(t_logits, k)
    # A clamped teacher (mass != 1) must still get the exact gradient.
    t_logp = t_logp.clamp_min(-2.5)
    s_logits = (torch.randn(n, vocab) * 3.0).requires_grad_(True)
    keep = s_logits.detach().clone()

    out = chunked_topk_kl_loss(s_logits, ids, t_logp, t_tail, chunk_size=4, reduction="sum")
    out.backward()
    # The in-place chunk buffer is a private copy: fp32 input is untouched.
    assert torch.equal(s_logits.detach(), keep)

    ref_in = keep.clone().requires_grad_(True)
    logq = torch.log_softmax(ref_in, dim=-1)
    ref = (t_logp.exp() * (t_logp - logq.gather(1, ids))).sum()
    if k < vocab:
        q_tail = torch.logsumexp(logq.scatter(1, ids, float("-inf")), dim=1)
        ref = ref + (t_tail.exp() * (t_tail - q_tail)).sum()
    ref.backward()
    assert out.item() == pytest.approx(ref.item(), rel=1e-5, abs=1e-6)
    torch.testing.assert_close(s_logits.grad, ref_in.grad, atol=1e-6, rtol=1e-4)

    # Extreme student logits (top-k mass ~1, tail ~0) stay finite.
    sharp = torch.full((2, vocab), -60.0)
    sharp[:, 0] = 60.0
    sharp.requires_grad_(True)
    val = chunked_topk_kl_loss(sharp, ids[:2], t_logp[:2], t_tail[:2])
    val.backward()
    assert math.isfinite(val.item()) and bool(torch.isfinite(sharp.grad).all())


_PEAK_RSS_SCRIPT = """
import sys, torch
from nme.hybrid_backbone import chunked_causal_lm_loss, chunked_topk_kl_loss


def peak_rss_kb():
    # This process's own peak RSS (VmHWM, reset at exec).  Not ru_maxrss:
    # Linux carries the parent's peak RSS into it across (v)fork + exec, so a
    # large test process (one holding a real model) would hide the chunk's peak.
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("no VmHWM in /proc/self/status")


torch.set_num_threads(1)
torch.manual_seed(0)
mode, n, vocab, k = sys.argv[1], 128, 151936, 64
logits = torch.randn(1, n + 1, vocab, dtype=torch.float16).requires_grad_(True)
ids = (torch.arange(k)[None] + torch.randint(0, vocab, (n, 1))) % vocab
labels = torch.randint(0, vocab, (1, n + 1))
base = peak_rss_kb()
if mode == "kl":
    chunked_topk_kl_loss(
        logits[0, :n], ids, torch.full((n, k), -5.0), torch.full((n,), -0.5), chunk_size=n
    ).backward()
else:
    chunked_causal_lm_loss(logits, labels, vocab, chunk_size=n + 1).backward()
print(peak_rss_kb() - base)
"""


def test_topk_kl_chunk_peaks_no_higher_than_a_ce_chunk() -> None:
    """One real-vocabulary chunk, forward + backward, peak RSS above baseline.

    The distill backward runs on top of the same activations as a task
    backward, so a KL chunk must not need more transient memory than the
    cross-entropy chunk the 16 GB budget was tuned around.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def peak_kb(mode: str) -> int:
        out = subprocess.run(
            [sys.executable, "-c", _PEAK_RSS_SCRIPT, mode],
            cwd=root, capture_output=True, text=True, check=True,
        )
        return int(out.stdout.strip().splitlines()[-1])

    kl, ce = peak_kb("kl"), peak_kb("ce")
    assert ce > 100_000  # the measurement is live (CE needs > 100 MB here)
    assert kl <= ce, (kl, ce)


def _record_train_batches(bb) -> list:
    """Record the pairs collated while the model is in train mode (the step loop)."""
    seen: list = []
    real = bb.collate_pairs

    def spy(pairs, *, max_length=None):
        if bb.model.training:
            seen.append(tuple(pairs))
        return real(pairs, max_length=max_length)

    bb.collate_pairs = spy
    return seen


def test_distillation_keeps_task_and_replay_sampling_paired() -> None:
    kw = dict(steps=20, lr=2e-2, retention_examples=QA, retention_weight=0.2, seed=6)
    plain_bb = _stage_a_backbone()
    plain_seen = _record_train_batches(plain_bb)
    plain_bb.tune(STAGE_B, **kw)

    dist_bb = _stage_a_backbone()
    dist_seen = _record_train_batches(dist_bb)
    dist = dist_bb.tune(STAGE_B, distill_examples=STAGE_A, distill_weight=5.0, distill_topk=8, **kw)

    # 20 task + 20 replay batches, identical step for step in both arms: the
    # distill pair is drawn from its own generator.
    assert len(plain_seen) == 40 and dist_seen == plain_seen
    assert len({b for b in plain_seen[0::2]}) > 1  # the draws do vary
    assert len(dist["distill_loss_history"]) == 20
    # The updates differ, so this is the only thing that separates the arms.
    assert not torch.equal(
        dist_bb.wrappers["q_proj"].lora_B, plain_bb.wrappers["q_proj"].lora_B
    )

    # The distill draws themselves depend on the tune seed.
    other_bb = _stage_a_backbone()
    other = other_bb.tune(
        STAGE_B, distill_examples=STAGE_A, distill_weight=5.0, distill_topk=8,
        **{**kw, "seed": 7},
    )
    assert other["distill_loss_history"] != dist["distill_loss_history"]


def _delta_weight(wrapper, cols: slice) -> torch.Tensor:
    return (wrapper.lora_B.detach()[:, cols] @ wrapper.lora_A.detach()[cols]) * wrapper.scale


def test_lora_b_lr_scale_undoes_the_grow_scale_drop() -> None:
    """New components at half the LoRA scale + 2x lora_B lr == a fresh adapter."""
    kw = dict(steps=30, lr=1e-2, seed=4, grad_clip=0.0)
    fresh = _build(rank=2)
    fresh_res = fresh.tune(STAGE_B, **kw)
    assert "lora_b_lr_scale" not in fresh_res

    def grown_like_fresh():
        # Rank 4 whose frozen components [0, 2) contribute nothing and whose
        # new components [2, 4) start exactly like ``fresh`` (B = 0).
        bb = _build(rank=2)
        state = bb.snapshot_adapter()
        for key, (a, b) in state.layers.items():
            filler = torch.randn(2, a.shape[1], generator=torch.Generator().manual_seed(1))
            state.layers[key] = (torch.cat([filler, a]), torch.zeros(b.shape[0], 4))
        state.rank = 4
        bb.load_adapter_state(state)
        assert bb.rank == 4 and bb.wrappers["q_proj"].scale == pytest.approx(2.0)
        return bb

    assert fresh.wrappers["q_proj"].scale == pytest.approx(4.0)
    comp = grown_like_fresh()
    comp_res = comp.tune(STAGE_B, frozen_rank=2, lora_b_lr_scale=2.0, **kw)
    assert comp_res["lora_b_lr_scale"] == 2.0
    torch.testing.assert_close(
        torch.tensor(comp_res["loss_history"]), torch.tensor(fresh_res["loss_history"]),
        rtol=2e-3, atol=2e-4,
    )
    plain = grown_like_fresh()
    plain_res = plain.tune(STAGE_B, frozen_rank=2, **kw)
    for key in fresh.wrappers:
        target = _delta_weight(fresh.wrappers[key], slice(0, 2))
        torch.testing.assert_close(
            _delta_weight(comp.wrappers[key], slice(2, 4)), target, rtol=2e-2, atol=2e-4
        )
        # Without compensation the same 30 steps move the function less.
        assert float(_delta_weight(plain.wrappers[key], slice(2, 4)).norm()) < 0.8 * float(
            target.norm()
        )
        assert float(comp.wrappers[key].lora_B.detach()[:, :2].abs().sum()) == 0.0
    assert plain_res["task_loss_after"] > comp_res["task_loss_after"]


def test_distill_positions_cover_prompt_tokens() -> None:
    pair = ("abcde", "cdcdcd")  # 5 prompt + 6 completion tokens -> 10 rows
    bb = _stage_a_backbone()
    with pytest.raises(ValueError, match="distill positions"):
        bb._build_distill_cache([pair], topk=4, positions="everything")
    layouts = {}
    for mode in ("completion", "prompt", "all"):
        (entry,), before = bb._build_distill_cache([pair], topk=4, positions=mode)
        layouts[mode] = (entry["pos"].tolist(), entry["n_prompt"])
        assert abs(before["mean"]) < 1e-6
    assert layouts["completion"] == ([4, 5, 6, 7, 8, 9], 0)
    assert layouts["prompt"] == ([0, 1, 2, 3], 4)
    assert layouts["all"] == (list(range(10)), 4)

    kw = dict(steps=25, lr=2e-2, retention_examples=QA + STAGE_A, retention_weight=0.2, seed=6)
    pool = [(p + "abc", c) for p, c in STAGE_A]
    meas = _stage_a_backbone().tune(
        STAGE_B, distill_examples=pool, distill_weight=0.0, distill_topk=8,
        distill_positions="all", **kw
    )
    assert meas["distill_positions"] == "all"
    n_prompt = meas["distill_n_prompt_positions"]
    n_all = meas["distill_n_positions"]
    assert (n_prompt, n_all) == (3 * 4, 3 * 10)
    assert meas["distill_loss_after_prompt"] > 0.0 and meas["distill_loss_after_completion"] > 0.0
    mixed = (
        n_prompt * meas["distill_loss_after_prompt"]
        + (n_all - n_prompt) * meas["distill_loss_after_completion"]
    ) / n_all
    assert meas["distill_loss_after"] == pytest.approx(mixed, rel=1e-5)

    # Distilling on the prompt rows pulls *their* KL down (same paired draws).
    dist = _stage_a_backbone().tune(
        STAGE_B, distill_examples=pool, distill_weight=5.0, distill_topk=8,
        distill_positions="prompt", **kw
    )
    assert dist["distill_n_positions"] == n_prompt
    assert math.isnan(dist["distill_loss_after_completion"])
    assert 0.0 < dist["distill_loss_after"] < meas["distill_loss_after_prompt"]
    # Default positions report no prompt region.
    comp = _stage_a_backbone().tune(
        STAGE_B, distill_examples=pool, distill_weight=0.0, distill_topk=8, **kw
    )
    assert comp["distill_positions"] == "completion" and comp["distill_n_prompt_positions"] == 0
    assert math.isnan(comp["distill_loss_after_prompt"])
    assert comp["distill_loss_after"] == pytest.approx(meas["distill_loss_after_completion"], rel=1e-5)
