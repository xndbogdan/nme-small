"""CPU tests of the KV-cartridge mechanism (nme/kv_cartridge.py) on the real
Qwen2.5-Coder-0.5B-Instruct in fp32 (loaded once per module; skipped when the
model is not in the local HF cache).  Numbers refer to section 4 of
.claude/v07b_wip/step2_design_review.md."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nme.hybrid_backbone import AdapterState, HybridBackboneConfig, HybridLlmBackbone
from nme.hybrid_repo_api import REPO_API_SYSTEM_PROMPT, _extract_defs, api_excerpt
from nme.idle_sleep import IdleSleepConfig, IdleSleepRunner, SleepEpisode, append_episode, new_episode_id
from nme import kv_cartridge as kc
from nme.kv_cartridge import (
    CARTRIDGE_ATTN,
    CartridgeConfig,
    CartridgeSlot,
    CartridgeState,
    KvCartridgeBackbone,
    am_compact_head,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(
        isinstance(try_to_load_from_cache(MODEL_ID, name), str)
        for name in ("config.json", "model.safetensors", "tokenizer.json")
    )


pytestmark = pytest.mark.skipif(
    not _model_cached(), reason=f"{MODEL_ID} is not in the local HF cache"
)

# Short real-code docs keep each forward small (~190 tokens per doc block).
DOCS = {
    0: _extract_defs("nme/idle_sleep.py", ("new_episode_id", "read_episodes")),
    1: _extract_defs("nme/idle_sleep.py", ("_atomic_write_json", "_append_jsonl")),
}
USER_A = [
    ("Write `count_verified(path)` returning how many logged episodes passed the verifier.",
     "```python\ndef count_verified(path):\n    return sum(e.verified for e in read_episodes(path))\n```"),
    ("Write `first_task(path)` returning the task id of the first logged episode, or None.",
     "```python\ndef first_task(path):\n    eps = read_episodes(path)\n    return eps[0].task_id if eps else None\n```"),
    ("Write `stage_ids(path, stage)` listing the episode ids logged for one stage.",
     "```python\ndef stage_ids(path, stage):\n    return [e.episode_id for e in read_episodes(path) if e.stage == stage]\n```"),
]
HELD_A = [
    ("Write `last_episode(path)` returning the newest logged episode, or None for an empty log.",
     "```python\ndef last_episode(path):\n    eps = read_episodes(path)\n    return eps[-1] if eps else None\n```"),
    ("Write `episode_count(path)` returning how many episodes the log at path holds.",
     "```python\ndef episode_count(path):\n    return len(read_episodes(path))\n```"),
]
USER_B = [
    ("Write `save_state(path, state)` that writes a dict to path atomically as JSON.",
     "```python\ndef save_state(path, state):\n    _atomic_write_json(Path(path), state)\n```"),
    ("Write `log_event(path, event)` appending one record to a JSONL log file.",
     "```python\ndef log_event(path, event):\n    _append_jsonl(Path(path), event)\n```"),
]
USER_GENERAL = ("Write `add(a, b)` returning the sum of two numbers.",
                "```python\ndef add(a, b):\n    return a + b\n```")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    # Never touch a GPU from these tests, even if one is visible.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _cfg() -> HybridBackboneConfig:
    return HybridBackboneConfig(
        model_id=MODEL_ID, load_in_4bit=False, compute_dtype="float32", device="cpu",
        local_files_only=True, adapter_rank=1, max_seq_len=1024, gradient_checkpointing=True,
        repetition_penalty=1.0,
    )


def _cart(**kw) -> CartridgeConfig:
    kw.setdefault("doc_text", DOCS.__getitem__)
    kw.setdefault("measure_kl", False)
    return CartridgeConfig(**kw)


@pytest.fixture(scope="module")
def env():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    cfg = _cfg()
    bb = KvCartridgeBackbone.load(cfg, _cart())
    plain_model, plain_tok = HybridLlmBackbone._load_base_model(cfg)
    plain = HybridLlmBackbone(plain_model, plain_tok, cfg, {})

    def chat(user: str) -> str:
        return bb.format_prompt(
            [{"role": "system", "content": REPO_API_SYSTEM_PROMPT}, {"role": "user", "content": user}]
        )

    def pairs(users):
        return [(chat(u), c + bb.tokenizer.eos_token) for u, c in users]

    e = SimpleNamespace(
        cfg=cfg, bb0=bb, model=bb.model, tok=bb.tokenizer, plain=plain, chat=chat,
        pairs_a=pairs(USER_A), held_a=pairs(HELD_A), pairs_b=pairs(USER_B),
        general=pairs([USER_GENERAL])[0],
    )
    e.fresh = lambda **kw: KvCartridgeBackbone(e.model, e.tok, e.cfg, cart_config=_cart(**kw))
    return e


def _build(bb, pairs, stage, **kw):
    kw.setdefault("steps", 0)
    kw.setdefault("seed", 0)
    kw.setdefault("max_length", 1024)
    kw.setdefault("score_batch_size", 2)
    return bb.tune(pairs, stage=stage, **kw)


@pytest.fixture(scope="module")
def built(env):
    """Slots built once through ``tune``: kv_full / AM for stage 0, kv_trunc /
    AM for stage 1 (CPU clones)."""
    out = {}
    for name, stage, kw in (
        ("kvA", 0, dict(init="kv_full", measure_kl=True)),
        ("amA", 0, dict(init="am", p=32, measure_kl=True)),
        ("truncB", 1, dict(init="kv_trunc", p=40)),
        ("amB", 1, dict(init="am", p=24)),
    ):
        bb = env.fresh(**kw)
        res = _build(bb, env.pairs_a if stage == 0 else env.pairs_b, stage)
        json.dumps(res)
        out[name] = bb.slots[0].clone()
        out[name + "_res"] = res
    return out


def _with_slots(env, *slots, **kw):
    bb = env.fresh(**kw)
    bb.load_adapter_state(CartridgeState(name="t", slots=[s for s in slots]), activate_name="t")
    return bb


def _gen(backbone, prompts, *, n=6):
    """Left-padded greedy generate with per-step scores, as ``generate`` batches."""
    tok = backbone.tokenizer
    old = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    finally:
        tok.padding_side = old
    with torch.no_grad(), backbone.routed(prompts):
        out = backbone.model.generate(
            **enc, max_new_tokens=n, do_sample=False, output_scores=True,
            return_dict_in_generate=True, pad_token_id=int(tok.pad_token_id),
            eos_token_id=int(tok.eos_token_id), use_cache=True, repetition_penalty=1.0,
        )
    width = enc["input_ids"].shape[1]
    return out.sequences[:, width:], torch.stack(out.scores, dim=1), enc


def _logits(backbone, pairs):
    batch = backbone.collate_pairs(pairs)
    with torch.no_grad(), backbone.routed([p for p, _ in pairs]):
        return backbone.model(**batch).logits, batch


def _count_prefixed_calls(monkeypatch) -> list:
    """Count calls of the slot (prefixed) attention path from here on: a
    forward with no active slot must fall through to plain sdpa instead."""
    calls: list = []
    real = kc._prefixed_attention

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(kc, "_prefixed_attention", counting)
    return calls


# ---------------------------------------------------------------------------
# 1. Frozen exactness
# ---------------------------------------------------------------------------
def test_v0_is_the_plain_sdpa_model_bitwise(env, monkeypatch) -> None:
    prefixed = _count_prefixed_calls(monkeypatch)
    bb = env.fresh()
    assert bb.rank == 1 and bb.slots == [None] and bb.adapter_bank["v0"].slots == [None]
    assert env.model.config._attn_implementation == CARTRIDGE_ATTN
    prompts = [p for p, _ in env.pairs_a[:2]] + [env.general[0]]
    pairs = env.pairs_a[:2] + [env.general]
    start = bb.cartridge_stats()["forwards_with_slots"]
    for router in (None, lambda p: [1.0] if "episode" in p else [0.0]):
        bb.rank_mask_fn = router
        seq, scores, _ = _gen(bb, prompts)
        seq_ref, scores_ref, _ = _gen(env.plain, prompts)
        assert torch.equal(seq, seq_ref) and torch.equal(scores, scores_ref)
        assert bb.generate(prompts, max_new_tokens=6, batch_size=3) == env.plain.generate(
            prompts, max_new_tokens=6, batch_size=3
        )
        logits, _ = _logits(bb, pairs)
        logits_ref, _ = _logits(env.plain, pairs)
        assert torch.equal(logits, logits_ref)
        assert bb.score_examples(pairs, batch_size=3) == env.plain.score_examples(pairs, batch_size=3)
    bb.rank_mask_fn = None
    # Every forward fell through to sdpa_attention_forward: the slot path
    # never ran (on GPU it would use other kernels than the frozen model).
    assert bb.cartridge_stats()["forwards_with_slots"] == start
    assert prefixed == []


# ---------------------------------------------------------------------------
# 2. Rank-1 routing: an all-stage-A batch keeps its slot on
# ---------------------------------------------------------------------------
def test_rank1_router_rows_keep_the_slot_on(env, built) -> None:
    bb = _with_slots(env, built["kvA"])
    prompts = [p for p, _ in env.pairs_a[:2]]
    pairs = env.pairs_a[:2]
    bb.rank_mask_fn = lambda p: [1.0]  # both rows route to stage A (block [0, 1))
    assert bb.route_masks(prompts) == [(1.0,), (1.0,)]  # rows, never None
    routed_loss = bb.score_examples(pairs, batch_size=2)["loss"]
    routed_gen = bb.generate(prompts, max_new_tokens=6, batch_size=2)
    with bb.fixed_rank_mask([1.0]):
        assert bb.route_masks(prompts) is None  # a fixed mask wins
        on_loss = bb.score_examples(pairs, batch_size=2)["loss"]
        on_gen = bb.generate(prompts, max_new_tokens=6, batch_size=2)
    with bb.fixed_rank_mask([0.0]):
        off_loss = bb.score_examples(pairs, batch_size=2)["loss"]
    assert routed_loss == on_loss and routed_gen == on_gen
    assert abs(routed_loss - off_loss) > 1e-3
    # No router: the default is every non-empty slot on.
    bb.rank_mask_fn = None
    assert bb.score_examples(pairs, batch_size=2)["loss"] == on_loss


# ---------------------------------------------------------------------------
# 3. kv_full equals the teacher (doc + prompt)
# ---------------------------------------------------------------------------
def test_kv_full_slot_equals_the_doc_teacher(env, built) -> None:
    bb = _with_slots(env, built["kvA"])
    doc_ids = bb.doc_ids(0)
    T = len(doc_ids)
    assert built["kvA"].logical_len == T == built["kvA"].p
    assert built["kvA"].meta["stage"] == 0 and built["kvA"].meta["init"] == "kv_full"
    # Against the cached teacher targets (the KL objective): the kv_full slot
    # is the teacher, on the sleep pairs and on the held-out probe, while the
    # empty slot is far from it.  A teacher built with the slot visible, or
    # rows shifted by one, breaks this.
    res = built["kvA_res"]
    assert res["kl_before"] < 1e-3 and res["kl_blind"] > 0.1
    assert res["kl_heldout_before"] < 1e-3 and res["kl_heldout_blind"] > 0.1
    assert res["kl_heldout_positions"] > 0 and res["heldout_probe"]["kind"] == "repeat_doc"
    assert res["heldout_probe"]["truncated"] is False
    for prompt, completion in env.pairs_a[:2]:
        ids = bb.tokenize_pair(prompt, completion)["input_ids"]
        with torch.no_grad():
            with bb.fixed_rank_mask([0.0]):
                teacher = bb.model(input_ids=torch.tensor([doc_ids + ids])).logits[0, T:]
            student = bb.model(input_ids=torch.tensor([ids])).logits[0]
        assert (teacher - student).abs().max().item() < 1e-3
    prompt = env.pairs_a[0][0]
    doc_text = bb.doc_text(0)
    assert bb.tokenizer(doc_text + prompt, add_special_tokens=False).input_ids == (
        doc_ids + bb.tokenizer(prompt, add_special_tokens=False).input_ids
    )
    with bb.fixed_rank_mask([0.0]):
        t_seq, t_scores, _ = _gen(bb, [doc_text + prompt], n=8)
    s_seq, s_scores, _ = _gen(bb, [prompt], n=8)
    assert torch.equal(t_seq, s_seq)
    assert (t_scores - s_scores).abs().max().item() < 1e-3


# ---------------------------------------------------------------------------
# 4. Per-row batches; 5. padding regression
# ---------------------------------------------------------------------------
def test_per_row_slots_match_single_rows_and_all_general_is_frozen(env, built, monkeypatch) -> None:
    prefixed = _count_prefixed_calls(monkeypatch)
    bb = _with_slots(env, built["kvA"], built["amB"])
    pa, pn, pb = env.pairs_a[0], env.general, env.pairs_b[0]
    routes = {pa[0]: [1.0, 0.0], pn[0]: [0.0, 0.0], pb[0]: [0.0, 1.0]}
    bb.rank_mask_fn = lambda p: routes[p]
    prompts = [pa[0], pn[0], pb[0]]
    seq, scores, enc = _gen(bb, prompts)
    stats0 = bb.cartridge_stats()
    for i, prompt in enumerate(prompts):
        seq_i, scores_i, _ = _gen(bb, [prompt])
        assert torch.equal(seq[i], seq_i[0])
        assert (scores[i] - scores_i[0]).abs().max().item() < 1e-3
    assert bb.cartridge_stats()["mixed_forwards"] == stats0["mixed_forwards"]  # singles never mix
    pairs = [pa, pn, pb]
    logits, batch = _logits(bb, pairs)
    for i, pair in enumerate(pairs):
        single, _ = _logits(bb, [pair])
        n = int(batch["attention_mask"][i].sum())
        assert (logits[i, :n] - single[0, :n]).abs().max().item() < 1e-3
    # An all-general batch is the frozen model bit for bit, through plain sdpa.
    assert prefixed  # the slot rows above used the prefixed path
    prefixed.clear()
    gen_prompts = [pn[0], env.pairs_a[1][0]]
    routes[env.pairs_a[1][0]] = [0.0, 0.0]
    seq_g, scores_g, _ = _gen(bb, gen_prompts)
    seq_ref, scores_ref, _ = _gen(env.plain, gen_prompts)
    assert torch.equal(seq_g, seq_ref) and torch.equal(scores_g, scores_ref)
    lg, _ = _logits(bb, [pn, env.pairs_a[1]])
    lg_ref, _ = _logits(env.plain, [pn, env.pairs_a[1]])
    assert torch.equal(lg, lg_ref)
    assert prefixed == []
    bb.rank_mask_fn = None


def test_left_padded_slot_row_equals_the_unpadded_row(env, built) -> None:
    from transformers.masking_utils import AttentionMaskInterface

    assert CARTRIDGE_ATTN in AttentionMaskInterface._global_mapping
    bb = _with_slots(env, built["kvA"])
    short, long = env.pairs_a[2][0], env.pairs_a[1][0] + " Also handle missing files."
    seq, scores, enc = _gen(bb, [short, long])
    assert int((enc["attention_mask"][0] == 0).sum()) > 0  # row 0 is left-padded
    seq1, scores1, _ = _gen(bb, [short])
    assert torch.equal(seq[0], seq1[0])
    assert (scores[0] - scores1[0]).abs().max().item() < 1e-3
    # Without the mask registration the padded row silently changes.
    saved = AttentionMaskInterface._global_mapping.pop(CARTRIDGE_ATTN)
    try:
        _seq, bad, _ = _gen(bb, [short, long], n=2)
    finally:
        AttentionMaskInterface._global_mapping[CARTRIDGE_ATTN] = saved
    assert (bad[0, 0] - scores1[0, 0]).abs().max().item() > 1e-2


# ---------------------------------------------------------------------------
# 6. Attention Matching
# ---------------------------------------------------------------------------
def _heldout_kl(bb, pairs, stage, mask_on):
    """Mean KL(doc teacher || student) on completion rows of ``pairs``."""
    doc_ids = bb.doc_ids(stage)
    T = len(doc_ids)
    total, n = 0.0, 0
    with torch.no_grad():
        for prompt, completion in pairs:
            enc = bb.tokenize_pair(prompt, completion)
            ids = enc["input_ids"]
            first = sum(1 for x in enc["labels"] if x == -100) - 1
            with bb.fixed_rank_mask([0.0] * bb.rank):
                t = bb.model(input_ids=torch.tensor([doc_ids + ids])).logits[0, T + first:T + len(ids) - 1]
            with bb.fixed_rank_mask(mask_on):
                s = bb.model(input_ids=torch.tensor([ids])).logits[0, first:len(ids) - 1]
            t, s = torch.log_softmax(t.float(), -1), torch.log_softmax(s.float(), -1)
            total += float((t.exp() * (t - s)).sum())
            n += int(t.shape[0])
    return total / n


def test_am_slot_needs_logical_len_T(env, built) -> None:
    am = built["amA"]
    res = built["amA_res"]
    T = len(env.bb0.doc_ids(0))
    assert am.p == 32 and am.has_beta and am.meta["init"] == "am"
    assert am.logical_len == am.meta["T"] == T
    assert res["am"]["n_queries_per_kv_head"] > 0 and res["am"]["n_shared_prefix"] > 0
    assert len(res["am"]["per_layer_head_mass_out_err"]) == env.model.config.num_hidden_layers
    assert math.isfinite(res["kl_before"]) and res["kl_before"] < res["kl_blind"]
    # Not just better than nothing: AM recovers most of the doc (queries from
    # the doc positions, or from the wrong heads, land far above this).
    assert res["kl_before"] < 0.25 * res["kl_blind"]
    assert res["kl_heldout_before"] < res["kl_heldout_blind"]
    wrong = am.clone()
    wrong.logical_len = am.p
    bb = _with_slots(env, am)
    kl_t = _heldout_kl(bb, env.held_a, 0, [1.0])
    kl_off = _heldout_kl(bb, env.held_a, 0, [0.0])
    bb.load_adapter_state(CartridgeState(name="w", slots=[wrong]))
    kl_p = _heldout_kl(bb, env.held_a, 0, [1.0])
    assert kl_t < kl_p and kl_t < kl_off


def _expected_query_positions(bb, encoded) -> list[list[int]]:
    """AM query positions per pair, worked out here from the Qwen chat
    template: prompt content (after the system turn and user header, before
    ``<|im_end|>\\n<|im_start|>assistant\\n``; with several pairs also minus the
    prompt prefix and suffix they all share) plus the whole completion."""
    tok = bb.tokenizer
    user_hdr = tok("<|im_start|>user\n", add_special_tokens=False).input_ids
    gen_tail = tok("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids
    prompts = [e["student"][: e["n_prompt"]] for e in encoded]
    shared_pre = shared_suf = 0
    if len(prompts) > 1:
        shared_pre = len(os.path.commonprefix(prompts))
        shared_suf = len(os.path.commonprefix([p[::-1] for p in prompts]))
        shared_suf = min(shared_suf, min(len(p) for p in prompts) - shared_pre)
    out = []
    for e, ids in zip(encoded, prompts):
        starts = [i for i in range(len(ids)) if ids[i:i + len(user_hdr)] == user_hdr]
        head = max(shared_pre, starts[0] + len(user_hdr))
        assert ids[-len(gen_tail):] == gen_tail
        tail = max(shared_suf, len(gen_tail))
        out.append(list(range(head, len(ids) - tail)) + list(range(len(ids), len(e["student"]))))
    return out


def _check_am_queries(bb, pairs, stage, monkeypatch) -> dict:
    """AM reference queries == the teacher's post-RoPE query heads h*G..h*G+G-1
    (the ones sdpa receives for KV head h) at teacher positions T + the
    expected positions, every query kept (max_queries above the total)."""
    doc_ids = bb.doc_ids(stage)
    T = len(doc_ids)
    n_kv = bb.n_kv_heads
    group = bb.n_q_heads // n_kv
    encoded = [bb._encode_teacher_pair(p, c, doc_ids, 1024) for p, c in pairs]
    want = _expected_query_positions(bb, encoded)
    seen: dict[int, list[torch.Tensor]] = {}
    real = kc._sdpa

    def spy(module, query, key, value, mask, **kw):
        seen.setdefault(int(module.layer_idx), []).append(query.detach().clone())
        return real(module, query, key, value, mask, **kw)

    monkeypatch.setattr(kc, "_sdpa", spy)
    try:
        with torch.no_grad(), bb.fixed_rank_mask([0.0] * bb.rank):
            _c, queries, info = bb._teacher_pass(
                encoded, T, want_cache=False, want_queries=True, stage=stage
            )
    finally:
        monkeypatch.setattr(kc, "_sdpa", real)
    assert info["n_query_positions"] == sum(len(w) for w in want)
    assert info["n_queries_per_kv_head"] == group * info["n_query_positions"]
    assert len(queries) == bb.n_layers
    for layer in range(bb.n_layers):
        assert len(seen[layer]) == len(encoded)  # one teacher forward per pair
        expected = torch.stack([
            torch.cat([
                q[0, h * group:(h + 1) * group][:, [T + j for j in pos]].reshape(group * len(pos), -1)
                for q, pos in zip(seen[layer], want)
            ])
            for h in range(n_kv)
        ])
        assert queries[layer].shape == expected.shape and torch.equal(queries[layer], expected)
    return info


def test_am_reference_queries_are_the_teachers_query_groups_at_content_positions(env, monkeypatch) -> None:
    bb = env.fresh(init="am", p=24, max_queries=10**7)
    # One pair: only the chat template (system turn, user header, generation
    # prompt) is dropped; several pairs: also the prompt boilerplate they share.
    one = _check_am_queries(bb, env.pairs_a[:1], 0, monkeypatch)
    assert one["n_shared_prefix"] == one["n_shared_suffix"] == 0
    assert one["n_dropped_prefix"][0] > 0 and one["n_dropped_suffix"] == [5]
    many = _check_am_queries(bb, env.pairs_a, 0, monkeypatch)
    assert many["n_shared_prefix"] >= one["n_dropped_prefix"][0] and many["n_shared_suffix"] >= 5


def test_am_beta_log2_equals_a_duplicated_key(env, built, monkeypatch) -> None:
    kv = built["kvA"]
    p, j = 40, 7
    dup = CartridgeSlot(
        keys=[torch.cat([k[:, :p], k[:, j:j + 1]], 1) for k in kv.keys],
        values=[torch.cat([v[:, :p], v[:, j:j + 1]], 1) for v in kv.values],
        logical_len=p + 1,
    )
    betas = []
    for k in kv.keys:
        b = torch.zeros(k.shape[0], p)
        b[:, j] = math.log(2.0)
        betas.append(b)
    with_beta = CartridgeSlot(
        keys=[k[:, :p].clone() for k in kv.keys], values=[v[:, :p].clone() for v in kv.values],
        beta=betas, logical_len=p + 1,
    )
    prompts = [env.pairs_a[0][0], env.pairs_a[1][0] + " Please be brief."]
    out = {}
    for name, slot in (("dup", dup), ("beta", with_beta)):
        bb = _with_slots(env, slot)
        out[name] = _gen(bb, prompts, n=6)
    assert torch.equal(out["dup"][0], out["beta"][0])
    assert (out["dup"][1] - out["beta"][1]).abs().max().item() < 3e-5
    # The beta path never hands sdpa a mask with one head per KV head.
    seen = []
    real = kc._sdpa

    def spy(module, query, key, value, mask, **kw):
        if mask is not None and mask.dtype != torch.bool:
            seen.append((tuple(query.shape), tuple(mask.shape)))
        return real(module, query, key, value, mask, **kw)

    monkeypatch.setattr(kc, "_sdpa", spy)
    bb = _with_slots(env, with_beta)
    _gen(bb, prompts, n=2)
    assert seen  # prefill and decode calls
    n_kv = env.model.config.num_key_value_heads
    group = env.model.config.num_attention_heads // n_kv
    for q_shape, m_shape in seen:
        assert m_shape[1] == 1 and q_shape[1] == group
    assert {q[2] for q, _m in seen} >= {1}  # decode steps went through it too


def test_am_solves_use_gelsd_on_cpu_with_w_clamp_and_finite_checks(monkeypatch) -> None:
    g = torch.Generator().manual_seed(0)
    T, d, n, p = 30, 8, 50, 6
    K = torch.randn(T, d, generator=g)
    V = torch.randn(T, d, generator=g)
    Q = torch.randn(n, d, generator=g)
    calls = []
    real = torch.linalg.lstsq

    def spy(A, B, *a, **kw):
        calls.append((kw.get("driver"), A.device.type, A.dtype))
        return real(A, B, *a, **kw)

    monkeypatch.setattr(torch.linalg, "lstsq", spy)
    k_p, v_p, beta, stats = am_compact_head(Q, K, V, p, scaling=d ** -0.5, n_frozen=1)
    assert calls == [("gelsd", "cpu", torch.float32)]
    assert k_p.shape == (p, d) and v_p.shape == (p, d) and beta.shape == (p,)
    assert torch.equal(k_p[0], K[0])  # the sink is always kept
    assert torch.isfinite(beta).all() and stats["mass_err"] >= 0.0
    # A selected key with no attention mass (the forced sink, pointing away
    # from every query): w clamps at 1e-12 and beta stays finite.
    u = torch.zeros(d)
    u[0] = 1.0
    Q2 = 0.1 * torch.randn(n, d, generator=g) + 5.0 * u
    K2 = K.clone()
    K2[0] = -100.0 * u
    _k, _v, beta2, _s = am_compact_head(Q2, K2, V, p, scaling=1.0, n_frozen=1)
    assert torch.isfinite(beta2).all()
    assert float(beta2[0]) == pytest.approx(math.log(1e-12), abs=1e-3)
    # Non-finite least-squares output is refused.
    monkeypatch.setattr(
        torch.linalg, "lstsq",
        lambda A, B, **kw: SimpleNamespace(solution=torch.full((A.shape[1], B.shape[1]), float("nan"))),
    )
    with pytest.raises(FloatingPointError):
        am_compact_head(Q, K, V, p, scaling=d ** -0.5)


# ---------------------------------------------------------------------------
# Head-count genericity: a tiny random Qwen2 with query-head group 3 (the
# 0.5B and the 7B both have group 7, so a hard-coded group would pass above)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(env):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    kc.register_cartridge_attention()
    torch.manual_seed(0)
    mcfg = Qwen2Config(
        vocab_size=int(env.model.config.vocab_size), hidden_size=48, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=6, num_key_value_heads=2,
        max_position_embeddings=4096, tie_word_embeddings=True,
    )
    mcfg._attn_implementation = CARTRIDGE_ATTN
    model = Qwen2ForCausalLM(mcfg).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.config.use_cache = False

    def fresh(**kw):
        return KvCartridgeBackbone(model, env.tok, env.cfg, cart_config=_cart(**kw))

    bb = fresh(init="kv_full")
    assert (bb.n_q_heads, bb.n_kv_heads, bb.head_dim) == (6, 2, 8)
    assert bb.n_q_heads // bb.n_kv_heads not in (
        env.bb0.n_q_heads // env.bb0.n_kv_heads, 7
    )
    return SimpleNamespace(model=model, fresh=fresh)


def test_mechanics_are_generic_over_the_query_head_group(env, tiny, monkeypatch) -> None:
    # kv_full equals the doc teacher.
    bb = tiny.fresh(init="kv_full", measure_kl=True)
    res = _build(bb, env.pairs_a[:2], 0)
    assert res["kl_before"] < 1e-4 and res["kl_heldout_before"] < 1e-4
    kv = bb.slots[0].clone()
    assert kv.keys[0].shape == (2, len(bb.doc_ids(0)), 8)
    doc_ids = bb.doc_ids(0)
    T = len(doc_ids)
    ids = bb.tokenize_pair(*env.pairs_a[0])["input_ids"]
    with torch.no_grad():
        with bb.fixed_rank_mask([0.0]):
            teacher = bb.model(input_ids=torch.tensor([doc_ids + ids])).logits[0, T:]
        student = bb.model(input_ids=torch.tensor([ids])).logits[0]
    assert (teacher - student).abs().max().item() < 1e-4
    # beta = log 2 on a key equals that key duplicated (the per-KV-group
    # beta path reads query heads h*G..h*G+G-1 for KV head h).  Each KV head
    # doubles a different key, so a beta or query read from the wrong head shows.
    p = 40
    heads = torch.arange(kv.n_kv_heads)
    j = (7 + 13 * heads) % p
    betas = []
    for k in kv.keys:
        b = torch.zeros(k.shape[0], p)
        b[heads, j] = math.log(2.0)
        betas.append(b)
    dup = CartridgeSlot(
        keys=[torch.cat([k[:, :p], k[heads, j][:, None]], 1) for k in kv.keys],
        values=[torch.cat([v[:, :p], v[heads, j][:, None]], 1) for v in kv.values],
        logical_len=p + 1,
    )
    with_beta = CartridgeSlot(
        keys=[k[:, :p].clone() for k in kv.keys], values=[v[:, :p].clone() for v in kv.values],
        beta=betas, logical_len=p + 1,
    )
    pairs = env.pairs_a[:2]
    out = {}
    for name, slot in (("dup", dup), ("beta", with_beta)):
        sbb = tiny.fresh()
        sbb.load_adapter_state(CartridgeState(name="t", slots=[slot]))
        out[name] = _logits(sbb, pairs)[0]
    assert (out["dup"] - out["beta"]).abs().max().item() < 1e-4
    # AM reference queries: KV head h gets query heads h*3..h*3+2.
    _check_am_queries(tiny.fresh(init="am", p=16, max_queries=10**7), env.pairs_a, 0, monkeypatch)
    am = tiny.fresh(init="am", p=16, measure_kl=True)
    res = _build(am, env.pairs_a, 0)
    assert am.slots[0].has_beta and am.slots[0].beta[0].shape == (2, 16)
    assert math.isfinite(res["kl_before"]) and res["kl_before"] < res["kl_blind"]


# ---------------------------------------------------------------------------
# 7. Multiple slots in one row
# ---------------------------------------------------------------------------
def test_two_active_slots_in_a_row_raise(env, built) -> None:
    assert KvCartridgeBackbone.supports_multi_slot_rows is False
    bb = _with_slots(env, built["kvA"], built["truncB"])
    pair = [env.pairs_a[0]]
    with pytest.raises(RuntimeError, match="multi-slot rows"):
        bb.score_examples(pair)  # default: every non-empty slot on
    with bb.fixed_rank_mask([1.0, 1.0]), pytest.raises(RuntimeError, match="multi-slot rows"):
        bb.score_examples(pair)
    bb.rank_mask_fn = lambda p: [1.0, 1.0]
    with pytest.raises(RuntimeError, match="multi-slot rows"):
        bb.score_examples(pair)
    bb.rank_mask_fn = lambda p: [0.0, 1.0]
    assert math.isfinite(bb.score_examples(pair)["loss"])
    bb.rank_mask_fn = None
    with pytest.raises(ValueError, match="0/1"):
        with bb.fixed_rank_mask([0.5, 0.0]):
            pass


def test_shifted_slot_reads_the_same(env, built) -> None:
    """RoPE is relative: moving a slot and the prompt together changes nothing."""
    bb = _with_slots(env, built["amB"])
    ref, batch = _logits(bb, env.pairs_b)
    s = built["amB"].clone()
    inv = kc._find_rotary(env.model).inv_freq
    s.keys = [kc.shift_keys(k, inv, 700) for k in s.keys]
    s.logical_len += 700
    got, _ = _logits(_with_slots(env, s), env.pairs_b)
    m = batch["attention_mask"].bool()
    assert torch.allclose(got[m], ref[m], atol=2e-2)
    s.logical_len -= 700  # the prompt alone does not move with it
    off, _ = _logits(_with_slots(env, s), env.pairs_b)
    assert (off[m] - ref[m]).abs().max() > 0.5


def test_concatenated_slots(env, built) -> None:
    A, B = built["amA"], built["truncB"]
    bb = _with_slots(env, A, B)
    bb.enable_multi_slot()
    assert bb.supports_multi_slot_rows and not KvCartridgeBackbone.supports_multi_slot_rows
    both = bb._active_slot_rows(1)[0]
    assert (both.p, both.logical_len) == (A.p + B.p, A.logical_len + B.logical_len)
    assert torch.equal(both.keys[3][:, :A.p], A.keys[3])
    assert torch.equal(both.values[3], torch.cat([A.values[3], B.values[3]], 1))
    assert torch.equal(both.beta[0][:, A.p:], torch.zeros(2, B.p))
    assert bb._active_slot_rows(1)[0] is both  # cached
    # Serving both slots equals serving the concatenation as one slot.
    two, _ = _logits(bb, env.pairs_a[:2])
    one, _ = _logits(_with_slots(env, both), env.pairs_a[:2])
    assert torch.equal(one, two)
    bb = _with_slots(env, A, B)  # the newest backbone owns the shared model's hooks
    bb.enable_multi_slot()
    # One prompt with both, one with A, one with none, in one batch.
    masks = {env.pairs_a[0][0]: [1, 1], env.pairs_a[1][0]: [1, 0], env.general[0]: [0, 0]}
    bb.rank_mask_fn = masks.__getitem__
    pairs = [env.pairs_a[0], env.pairs_a[1], env.general]
    mixed, batch = _logits(bb, pairs)
    for i, pair in enumerate(pairs):
        n = int(batch["attention_mask"][i].sum())
        alone, _ = _logits(bb, [pair])
        assert torch.allclose(mixed[i, batch["attention_mask"][i].bool()], alone[0, :n], atol=2e-2)
    # Loading new slots drops the cached concatenation.
    bb.rank_mask_fn = None
    bb.load_adapter_state(CartridgeState(name="u", slots=[B, A]), activate_name="u")
    assert torch.equal(bb._active_slot_rows(1)[0].values[0][:, :B.p], B.values[0])
    bb.enable_multi_slot(reverse=True, drop_later_sinks=True)
    rev = bb._active_slot_rows(1)[0]
    assert rev.p == A.p + B.p - 1 and torch.equal(rev.values[0][:, A.p:], B.values[0][:, 1:])
    bb.disable_multi_slot()
    with pytest.raises(RuntimeError, match="multi-slot rows"):
        bb._active_slot_rows(1)


def test_joint_prefix_is_the_two_documents_read_as_text(env, built) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import joint_prefix_eval as jp

    bb = _with_slots(env, None)
    slot, text = jp.joint_slot(bb), jp.joint_text(bb)
    ids_a, ids_b = bb.doc_ids(0), bb.doc_ids(1)
    assert slot.p == slot.logical_len == len(ids_a) + len(ids_b)
    # Encoded apart and concatenated: A's part is the same, B's is not.
    parts = []
    for ids in (ids_a, ids_b):
        k, v = bb._capture_doc_kv(ids)
        parts.append(CartridgeSlot(keys=k, values=v, beta=None, logical_len=len(ids)))
    diff = jp.compare(slot, kc.concat_slots(parts, kc._find_rotary(bb.model).inv_freq), len(ids_a))
    assert diff["A_keys"]["max"] < 1e-3 and diff["A_values"]["max"] < 1e-3
    assert diff["B_values"]["max"] > 0.05
    # Generating behind the joint prefix equals generating with the text in front.
    prompt = env.pairs_a[0][0]
    with jp.text_in_front(bb, text):
        assert bb.format_prompt("x").startswith(text)
    assert not bb.format_prompt("x").startswith(text)
    want, want_scores, _ = _gen(bb, [text + prompt])
    got, got_scores, _ = _gen(_with_slots(env, slot), [prompt])
    assert torch.equal(got, want) and torch.allclose(got_scores, want_scores, atol=2e-2)


def test_shared_prefix_arms_change_only_what_b_saw(env, built) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import joint_prefix_eval as jp
    import shared_prefix_eval as sp

    bb = _with_slots(env, None)
    ids_a, ids_b, turn = bb.doc_ids(0), bb.doc_ids(1), sp.shared_ids(bb)
    a, b = sp.encode_behind(bb, [], ids_a), sp.encode_behind(bb, [], ids_b)
    inv_freq = kc._find_rotary(bb.model).inv_freq
    # Nothing cut is the ordinary concatenation.
    plain, joined = sp.append_rest(a, b, 0, inv_freq), kc.concat_slots([a, b], inv_freq)
    assert plain.logical_len == joined.logical_len
    assert all(torch.equal(x, y) for x, y in zip(plain.keys + plain.values, joined.keys + joined.values))
    # Encoding B behind A and cutting A off gives the joint prefix back.
    again = sp.append_rest(a, sp.encode_behind(bb, ids_a, ids_b), len(ids_a), inv_freq)
    diff = jp.compare(again, jp.joint_slot(bb), len(ids_a))
    assert max(d["max"] for d in diff.values()) < 1e-3
    arms = sp.build_arms(bb, CartridgeState(name="s", slots=[a, b]))
    n, cut = len(ids_a), arms["stripped"].meta["cut"]
    assert ids_a[:cut] == ids_b[:cut] and ids_a[cut] != ids_b[cut] and cut > 1
    assert arms["shared"].p == arms["shared"].logical_len == n + len(ids_b)
    assert arms["shared_both"].p == len(turn) + n + len(ids_b)
    assert arms["stripped"].p == n + len(ids_b) - cut
    for name in ("shared", "stripped"):
        assert torch.equal(arms[name].keys[0][:, :n], a.keys[0]) and torch.equal(arms[name].values[-1][:, :n], a.values[-1])
    assert torch.equal(arms["stripped"].values[2][:, n:], b.values[2][:, cut:])
    # B's own first entry is no longer computed as the start of a sequence.
    assert not torch.allclose(arms["shared"].values[-1][:, n], b.values[-1][:, 0], atol=1e-2)
    with pytest.raises(ValueError, match="uncompressed"):
        sp.append_rest(a, built["amA"], 1, inv_freq)


def test_standin_arms_replace_only_what_b_was_encoded_behind(env, built) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import joint_prefix_eval as jp
    import shared_prefix_eval as sp
    import standin_prefix_eval as st

    bb = _with_slots(env, None)
    ids_a, ids_b = bb.doc_ids(0), bb.doc_ids(1)
    n = len(ids_a)
    for source in st.standin_sources().values():
        ids = st.standin_ids(bb, source, n)
        text = bb.tokenizer.decode(ids)
        assert len(ids) == n and ids != ids_a
        assert text.startswith(bb.doc_text(0).split("```python")[0]) and text.endswith("\n```<|im_end|>\n")
    with pytest.raises(ValueError, match="are needed"):
        st.standin_ids(bb, "x = 1", n)
    a = sp.encode_behind(bb, [], ids_a)
    arms = st.build_arms(bb, a)
    joint = jp.joint_slot(bb)
    assert list(arms) == ["behind_a", "standin", "standin_physics"]
    for slot in arms.values():
        assert slot.p == slot.logical_len == joint.p == n + len(ids_b)
        assert torch.equal(slot.keys[0][:, :n], a.keys[0]) and torch.equal(slot.values[-1][:, :n], a.values[-1])
    assert max(d["max"] for d in jp.compare(arms["behind_a"], joint, n).values()) < 1e-3
    assert jp.compare(arms["standin"], joint, n)["B_values"]["max"] > 0.05


def test_doc_gate_switches_off_only_the_slot_whose_document_is_shown(env, built) -> None:
    bb = _with_slots(env, built["amA"], built["amB"])
    bb.enable_multi_slot()
    bb.rank_mask_fn = lambda p: [1.0, 1.0]
    show = {k: env.chat(f"API:\n```python\n{DOCS[k].strip()}\n```\nWrite f.") for k in DOCS}
    both = env.chat(DOCS[0] + "\n" + DOCS[1])
    cut = env.chat(DOCS[0].strip()[:-20])
    prompts = [env.pairs_a[0][0], show[0], show[1], both, cut]
    assert bb.route_masks(prompts) == [(1.0, 1.0)] * 5  # off by default
    bb.doc_gate = True
    assert bb.route_masks(prompts) == [
        (1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (1.0, 1.0)]
    bb.rank_mask_fn = lambda p: [1.0, 0.0]  # never switches a slot on
    assert bb.route_masks([show[1], show[0]]) == [(1.0, 0.0), (0.0, 0.0)]
    assert _gen(bb, [show[0]])[0].tolist() == _gen(env.plain, [show[0]])[0].tolist()
    with bb.fixed_rank_mask([1.0, 0.0]):
        assert bb._active_slot_rows(1)[0] is bb.slots[0]
    bb.slots[0].meta["doc_sha256"] = "stale"
    with pytest.raises(RuntimeError, match="another version"):
        bb.route_masks([show[0]])


def test_stale_document_is_refused_without_doc_gate(env, built) -> None:
    bb = _with_slots(env, built["amA"], built["amB"])
    bb.enable_multi_slot()
    bb.rank_mask_fn = lambda p: [1.0, 1.0]
    prompt = env.pairs_a[0][0]
    assert bb.doc_gate is False
    assert bb.route_masks([prompt]) == [(1.0, 1.0)]
    bb.slots[0].meta["doc_sha256"] = "stale"
    with pytest.raises(RuntimeError, match="another version"):
        bb.route_masks([prompt])
    # A row that does not use the stale slot is left alone.
    bb.rank_mask_fn = lambda p: [0.0, 1.0]
    assert bb.route_masks([prompt]) == [(0.0, 1.0)]
    # Loading a stale slot is refused before it can be activated.
    stale = CartridgeState(slots=[bb.slots[0], None], name="stale")
    with pytest.raises(RuntimeError, match="another version"):
        bb.load_adapter_state(stale, activate_name="stale")
    # A changed document text invalidates a previously built slot the same way.
    other = env.fresh(doc_text=lambda stage: DOCS[stage] + "\n# edited\n")
    with pytest.raises(RuntimeError, match="another version"):
        other.load_adapter_state(CartridgeState(slots=[built["amA"], None]))
    # Slots without a recorded document hash are still accepted.
    legacy = CartridgeState(
        slots=[CartridgeSlot(
            keys=bb.slots[1].keys, values=bb.slots[1].values, beta=bb.slots[1].beta,
            logical_len=bb.slots[1].logical_len, n_frozen=bb.slots[1].n_frozen,
            meta={"stage": 1},
        )],
        name="legacy",
    )
    bb.load_adapter_state(legacy, activate_name="legacy")
    assert bb.slots[0].meta == {"stage": 1}


# ---------------------------------------------------------------------------
# 8. Gradients
# ---------------------------------------------------------------------------
def test_gradients_reach_only_the_slot_and_match_with_checkpointing(env, built) -> None:
    bb = _with_slots(env, built["truncB"])
    ids = torch.tensor([bb.tokenize_pair(*env.pairs_b[0])["input_ids"]])
    grads = {}
    try:
        for ckpt in (True, False):
            if ckpt:
                env.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                env.model.gradient_checkpointing_disable()
            with bb._trainable_slot(0) as (view, params):
                bb.model.train()
                try:
                    assert env.model.is_gradient_checkpointing == ckpt
                    out = bb.model(input_ids=ids, use_cache=False)
                    out.logits.float().logsumexp(-1).mean().backward()
                finally:
                    bb.model.eval()
                assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in params)
                assert all(not s.requires_grad and s.grad is None for s in view.sink_k + view.sink_v)
                assert len(params) == 2 * env.model.config.num_hidden_layers
                assert params[0].shape[1] == built["truncB"].p - built["truncB"].n_frozen
                grads[ckpt] = [p.grad.clone() for p in params]
            assert [n for n, p in env.model.named_parameters() if p.grad is not None] == []
    finally:
        env.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    diff = max(float((a - b).abs().max()) for a, b in zip(grads[True], grads[False]))
    assert diff < 1e-6
    # The training view wrote the (unchanged) values back as a plain slot.
    assert isinstance(bb.slots[0], CartridgeSlot) and bb.slots[0].digest() == built["truncB"].digest()


# ---------------------------------------------------------------------------
# The KL teacher cache is the frozen model reading doc + pair
# ---------------------------------------------------------------------------
def _check_teacher_cache(env, bb, stage, passes) -> None:
    """Every recorded teacher pass ran with every slot off, and its cached
    top-k targets equal an independent plain-sdpa forward over doc ids +
    student ids, at the rows that predict the student's next tokens."""
    doc_ids = bb.doc_ids(stage)
    T = len(doc_ids)
    k = bb.cart_config.distill_topk
    for rec in passes:
        assert rec["mask"] == (0.0,) * bb.rank and rec["rows"] is None
        cache = rec["out"][0]
        assert len(cache) == len(rec["encoded"]) > 0
        for e, entry in zip(rec["encoded"], cache):
            ids = entry["student_ids"][0].tolist()
            assert ids == e["student"] and e["teacher"] == doc_ids + ids
            first = 0 if rec["positions"] == "all" else e["n_prompt"] - 1
            assert entry["pos"].tolist() == list(range(first, len(ids) - 1))
            with torch.no_grad():
                logits = env.plain.model(input_ids=torch.tensor([doc_ids + ids])).logits[0]
            rows = torch.log_softmax(logits.float(), -1)[T + entry["pos"]]
            got = rows.gather(1, entry["topk_ids"]).clamp_min(-100.0)
            assert (got - entry["topk_logp"]).abs().max().item() < 1e-4
            assert (rows.topk(k).values.clamp_min(-100.0) - entry["topk_logp"]).abs().max().item() < 1e-4
            tail = torch.logsumexp(rows.scatter(1, entry["topk_ids"], float("-inf")), 1).clamp_min(-100.0)
            assert (tail - entry["tail_logp"]).abs().max().item() < 1e-4


def _spy_teacher(bb) -> list:
    passes: list = []
    real_pass, real_doc = bb._teacher_pass, bb._capture_doc_kv

    def teacher_pass(encoded, T, **kw):
        rec = {"mask": bb._fixed_rank_mask, "rows": bb._active_slot_rows(1), "encoded": encoded,
               "positions": kw.get("positions") or bb.cart_config.distill_positions}
        rec["out"] = real_pass(encoded, T, **kw)
        if kw.get("want_cache"):
            passes.append(rec)
        return rec["out"]

    def capture_doc_kv(doc_ids):
        assert bb._fixed_rank_mask == (0.0,) * bb.rank and bb._active_slot_rows(1) is None
        return real_doc(doc_ids)

    bb._teacher_pass, bb._capture_doc_kv = teacher_pass, capture_doc_kv
    return passes


def test_kl_teacher_cache_is_the_frozen_doc_teacher_with_every_slot_off(env, built) -> None:
    # Stage A: one empty slot, no training mask; kv_full reproduces the teacher.
    bb = env.fresh(init="kv_full", train="kl", measure_kl=True)
    passes = _spy_teacher(bb)
    res = _build(bb, env.pairs_a[:2], 0)
    assert [p["positions"] for p in passes] == ["all", "completion"]  # pairs, held-out probe
    _check_teacher_cache(env, bb, 0, passes)
    assert res["kl_before"] < 1e-3 and res["kl_heldout_before"] < 1e-3
    # Stage B as the runner builds it: promoted slot A present (off under the
    # training mask), AM init, the new slot installed after the teacher pass.
    bb = _with_slots(env, built["kvA"], None, init="am", p=24, train="kl", measure_kl=True)
    passes = _spy_teacher(bb)
    res = _build(bb, env.pairs_b, 1, train_rank_mask=[0.0, 1.0], frozen_rank=1)
    assert [p["positions"] for p in passes] == ["all", "completion"]
    _check_teacher_cache(env, bb, 1, passes)
    assert res["slot_index"] == 1 and bb.slots[1].meta["stage"] == 1
    assert res["kl_before"] < res["kl_blind"] and res["kl_heldout_before"] < res["kl_heldout_blind"]


# ---------------------------------------------------------------------------
# 9. State round trips
# ---------------------------------------------------------------------------
def _same_slot(a: CartridgeSlot, b: CartridgeSlot) -> bool:
    return (
        a.logical_len == b.logical_len and a.n_frozen == b.n_frozen and a.meta == b.meta
        and all(torch.equal(x, y) for x, y in zip(a.keys + a.values, b.keys + b.values))
        and (a.beta is None) == (b.beta is None)
        and (a.beta is None or all(torch.equal(x, y) for x, y in zip(a.beta, b.beta)))
    )


def test_state_save_load_snapshot_grow_rollback(env, built, tmp_path) -> None:
    bb = _with_slots(env, built["amA"], train="kl", init="kv_trunc", p=16)
    path = tmp_path / "cart.pt"
    state = bb.snapshot_adapter(name="s1")
    bb.save_adapter(state, path)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    assert payload["kind"] == "kv_cartridge"
    loaded = KvCartridgeBackbone.load_adapter_file(path)
    assert isinstance(loaded, CartridgeState) and loaded.rank == 1 and loaded.name == "s1"
    assert _same_slot(loaded.slots[0], built["amA"]) and loaded.slots[0].logical_len == built["amA"].meta["T"]
    assert loaded.n_params() == built["amA"].n_values() == bb.n_adapter_params()
    assert loaded.has_trained_weights() and not CartridgeState(slots=[None]).has_trained_weights()
    # LoRA files still load as AdapterState through the cartridge class.
    lora_path = tmp_path / "lora.pt"
    HybridLlmBackbone.save_adapter(None, AdapterState(rank=1, alpha=8.0, layers={}), lora_path)
    assert isinstance(KvCartridgeBackbone.load_adapter_file(lora_path), AdapterState)
    # The live slot never aliases a snapshot.
    before = bb.snapshot_adapter(name="before")
    with torch.no_grad():
        bb.slots[0].keys[0].add_(1.0)
    assert _same_slot(before.slots[0], built["amA"])
    bb.load_adapter_state(before, activate_name="v1")
    assert _same_slot(bb.slots[0], built["amA"])
    # Grow, train the new slot with Adam (slot 0 frozen and off), roll back.
    with pytest.raises(ValueError):
        bb.grow_rank(2)
    with pytest.raises(NotImplementedError):
        bb.prune_rank(1)
    assert bb.grow_rank(1) == 1 and bb.rank == 2 and bb.slots[1] is None
    res = bb.tune(
        env.pairs_b, stage=1, train_rank_mask=[0.0, 1.0], frozen_rank=1, steps=2, lr=1e-2,
        seed=3, max_length=1024, score_batch_size=2,
    )
    json.dumps(res)
    assert res["steps"] == 2 and res["slot_index"] == 1 and res["slot"]["trained"] is True
    assert bb.slots[1].meta["stage"] == 1 and bb.slots[1].meta["train_steps"] == 2
    assert bb.slots[1].logical_len == bb.slots[1].p == 16  # kv_trunc: logical_len = p
    assert all(math.isfinite(x) for x in res["loss_history"])
    # Two Adam steps on the KL objective lower it (a sign error raises it).
    assert res["kl_after"] < res["kl_before"] - 1e-3
    assert all(math.isfinite(res[k]) for k in ("kl_heldout_blind", "kl_heldout_before", "kl_heldout_after"))
    assert res["kl_heldout_after"] != res["kl_heldout_before"]
    assert _same_slot(bb.slots[0], built["amA"]) and _same_slot(before.slots[0], built["amA"])
    assert bb.adapter_bank["v1"].rank == 1
    bb.load_adapter_state(before, activate_name="v1")
    assert bb.rank == 1 and _same_slot(bb.slots[0], built["amA"])
    # A trained AM slot keeps logical_len = T.
    bb2 = env.fresh(init="am", p=16, train="kl")
    res2 = _build(bb2, env.pairs_a, 0, steps=2, lr=1e-2)
    assert res2["slot"]["logical_len"] == res2["doc_tokens"] == bb2.slots[0].logical_len
    assert bb2.slots[0].meta["trained"] is True and bb2.slots[0].has_beta


# ---------------------------------------------------------------------------
# 10. Runner, two stages, real backbone with the real cartridge flags
# ---------------------------------------------------------------------------
LORA_STEP_FIELDS = {"lora_scale_ratio", "lora_b_lr_scale", "lora_b_lr", "effective_step_ratio"}
# Words only one class's keys contain (the chat template and "Write" are in all).
PROBE_WORDS = ["episode logged episodes", "atomically JSON", "numbers sum"]


def _route_run(env, tmp_path, name, *, reject_stage_a: bool):
    bb = env.fresh(init="am", p=24, train="kl", measure_kl=True)
    seen: list = []
    tune_kwargs: list = []
    real_tune = bb._tune

    def spy_tune(task_examples, **kw):
        tune_kwargs.append(sorted(kw))
        return real_tune(task_examples, **kw)

    bb._tune = spy_tune

    def gate_eval(backbone, tasks):
        seen.append(backbone.route_masks(PROBE_WORDS))
        backbone.score_examples([env.pairs_a[0], env.pairs_b[0]], batch_size=2)  # routed forward
        rows = []
        for task in tasks:
            stage = int(task.task_id[-1])
            ok = any(s is not None and s.meta["stage"] == stage for s in backbone.slots)
            ok = ok and not (reject_stage_a and stage == 0)
            rows.append({"task_id": task.task_id, "outcomes": [[f"test_{task.task_id}", bool(ok)]]})
        return rows

    cfg = IdleSleepConfig(
        state_dir=tmp_path / name / "state", episodes_path=tmp_path / name / "ep.jsonl",
        tune_steps=2, tune_attempts=1, lr=2e-2, bootstrap_samples=200, max_seq_len=1024,
        score_batch_size=2, stage_isolation="route", old_stage_pairs="drop", isolation_rank=1,
        isolation_max_rank=16, distill_weight=0.0, isolation_lr_compensation=False,
    )

    def task(tid):
        return SimpleNamespace(task_id=tid, hidden_tests=f"def test_{tid}():\n    assert True")

    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=gate_eval,
        retention_eval=lambda _b: {"capability_error": 0.0, "capability_correct_nll": 0.05},
        gate_tasks_by_stage={0: [task("dev0")], 1: [task("dev1")]},
        replay_pairs=[env.general], resource_probe=None, general_distill_pairs=[env.general],
    )

    def episode(tid, stage, pair):
        prompt, completion = pair
        return SleepEpisode(
            episode_id=new_episode_id(tid), task_id=tid, stage=stage, prompt=prompt,
            completion=completion[: -len(env.tok.eos_token)], diff="", verifier_pass=True,
        )

    for i, pair in enumerate(env.pairs_a[:2]):
        append_episode(cfg.episodes_path, episode(f"a{i}", 0, pair))
    r0 = runner.run_once(check_resources=False)
    for i, pair in enumerate(env.pairs_b):
        append_episode(cfg.episodes_path, episode(f"b{i}", 1, pair))
    r1 = runner.run_once(check_resources=False)
    return SimpleNamespace(bb=bb, runner=runner, cfg=cfg, r0=r0, r1=r1, seen=seen, tune_kwargs=tune_kwargs)


def test_runner_two_stages_with_the_real_cartridge_backbone(env, tmp_path) -> None:
    rej = _route_run(env, tmp_path, "reject_a", reject_stage_a=True)
    acc = _route_run(env, tmp_path, "accept_a", reject_stage_a=False)
    for run in (rej, acc):
        for rec in (run.r0, run.r1):
            json.dumps(rec)
            (attempt,) = rec["tune_attempts"]
            assert "distill" not in attempt
            train = attempt["train"]
            assert "lora_b_lr_scale" not in train and "lora_b_lr_scale" not in train["ignored_kwargs"]
            assert train["stage"] == rec["stage"] and train["mechanism"] == "kv_cartridge"
            assert train["steps"] == 2 and train["retention_draws_only"] is True
            assert {"anchor_state", "anchor_weight", "weight_decay"} <= set(train["ignored_kwargs"])
            assert train["teacher_digest"] and math.isfinite(train["kl_after"])
        # The stage arrives through the tune kwargs (runner opt-in).
        assert all("stage" in kw for kw in run.tune_kwargs) and len(run.tune_kwargs) == 2
        history = run.runner.store.read_history()
        assert [h["stage"] for h in history] == [0, 1]

    # Stage A rejected: stage B builds slot 0 from the stage-B doc.
    a0 = rej.r0["tune_attempts"][0]
    assert a0["status"] == "edit_rejected" and a0["isolation"]["reason"] == "no_promoted_weights"
    b0 = rej.r1["tune_attempts"][0]
    assert b0["status"] == "promoted" and b0["isolation"]["block"] == {"stage": 1, "start": 0, "end": 1}
    assert b0["train"]["slot_index"] == 0 and rej.bb.rank == 1
    slot = rej.bb.slots[0]
    assert slot.meta["stage"] == 1
    assert slot.meta["doc_sha256"] == hashlib.sha256(rej.bb.doc_text(1).encode()).hexdigest()
    blocks = json.loads((rej.cfg.state_dir / "stage_blocks.json").read_text())
    assert [(b["stage"], b["start"], b["end"]) for b in blocks] == [(1, 0, 1)]

    # Stage A promoted: stage B grows slot 1, trains it with slot 0 off.
    assert acc.r0["tune_attempts"][0]["status"] == "promoted"
    b1 = acc.r1["tune_attempts"][0]
    assert b1["status"] == "promoted" and b1["isolation"]["block"] == {"stage": 1, "start": 1, "end": 2}
    # A slot has no LoRA scale or lora_B lr: the history records none of it.
    assert b1["isolation"]["applied"] is True and b1["isolation"]["lr"] == 2e-2
    for run in (rej, acc):
        for rec in (run.r0, run.r1):
            isolation = rec["tune_attempts"][0].get("isolation") or {}
            assert not LORA_STEP_FIELDS & set(isolation)
        history = json.dumps(run.runner.store.read_history())
        assert '"distill":' not in history and "lora_b_lr_scale" not in history
    assert b1["train"]["slot_index"] == 1 and acc.bb.rank == 2
    assert [s.meta["stage"] for s in acc.bb.slots] == [0, 1]
    # While the stage-A candidate was scored, only stage-A prompts got its slot.
    assert acc.seen[1] == [(1.0,), (0.0,), (0.0,)]
    assert acc.bb.route_masks(PROBE_WORDS) == [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
    # The teacher (and the whole stage-B build) never saw the promoted slot 0.
    assert b1["train"]["teacher_digest"] == b0["train"]["teacher_digest"]
    assert b1["train"]["kl_blind"] == b0["train"]["kl_blind"]
    assert acc.bb.slots[1].digest() == rej.bb.slots[0].digest()
    # The promoted file round-trips.
    v2 = KvCartridgeBackbone.load_adapter_file(acc.runner.store.adapter_path("v2"))
    assert isinstance(v2, CartridgeState) and v2.rank == 2 and v2.slots[1].digest() == acc.bb.slots[1].digest()


# ---------------------------------------------------------------------------
# 12. RNG parity with LoRA
# ---------------------------------------------------------------------------
def test_cartridge_task_order_matches_lora(env) -> None:
    from test_stage_isolation import _build as build_lora

    task_pairs = env.pairs_a
    replay = [env.general, env.pairs_b[0]]
    for retention_weight in (0.2, 0.0):
        lora = build_lora(rank=2)
        calls = []
        real = lora.collate_pairs

        def spy(pairs, **kw):
            calls.append((bool(lora.model.training), list(pairs)))
            return real(pairs, **kw)

        lora.collate_pairs = spy
        lora.tune(task_pairs, steps=5, lr=1e-2, seed=11, retention_examples=replay,
                  retention_weight=retention_weight, batch_size=1)
        want = [task_pairs.index(pairs[0]) for training, pairs in calls if training and pairs[0] in task_pairs]
        n_replay = sum(1 for training, pairs in calls if training and pairs[0] in replay)
        assert len(want) == 5 and n_replay == (5 if retention_weight > 0 else 0)
        bb = env.fresh(init="kv_trunc", p=16, train="kl")
        res = _build(bb, task_pairs, 0, steps=5, lr=1e-2, seed=11, retention_examples=replay,
                     retention_weight=retention_weight)
        assert res["task_order"] == want
        assert res["retention_draws_only"] is (retention_weight > 0)


# ---------------------------------------------------------------------------
# 13. Excerpt guard
# ---------------------------------------------------------------------------
def test_api_excerpts_unchanged_by_the_runner_opt_in() -> None:
    digests = {s: hashlib.sha256(api_excerpt(s).encode()).hexdigest() for s in (0, 1)}
    assert digests == {
        0: "23558a4c0a1d664caa2d3f30b26fc0e1345b20fa074dbc9c53cb9fab4695c2b9",
        1: "44ea33d92a6d0aaaaa96d13e8f7acb3d418235b69c60aa21c52850a13a66c3c4",
    }


# ---------------------------------------------------------------------------
# The LoRA load path after the _load_base_model refactor
# ---------------------------------------------------------------------------
def test_lora_load_is_unchanged_by_the_loader_split(env) -> None:
    lora = HybridLlmBackbone.load(env.cfg)
    try:
        assert lora.model.config._attn_implementation == "sdpa"  # the model's own default
        assert len(lora.wrappers) > 0 and lora.rank == 1
        assert lora.model.config.use_cache is False and not lora.model.training
        base = [p for n, p in lora.model.named_parameters() if "lora_" not in n]
        assert base and not any(p.requires_grad for p in base)
        pairs = env.pairs_a[:2]
        got = lora.score_examples(pairs, batch_size=2)["loss"]
        assert abs(got - env.plain.score_examples(pairs, batch_size=2)["loss"]) < 1e-6
    finally:
        del lora


# ---------------------------------------------------------------------------
# Construction / config checks
# ---------------------------------------------------------------------------
def test_construction_and_config_checks(env) -> None:
    from transformers import AttentionInterface

    assert AttentionInterface._global_mapping[CARTRIDGE_ATTN] is kc.cartridge_attention_forward
    bad = HybridBackboneConfig(**{**env.cfg.__dict__, "adapter_rank": 4})
    with pytest.raises(ValueError, match="adapter_rank must be 1"):
        KvCartridgeBackbone(env.model, env.tok, bad)
    with pytest.raises(ValueError):
        CartridgeConfig(init="nope")
    with pytest.raises(ValueError):
        CartridgeConfig(train="sft")
    assert json.dumps(_cart().to_dict())
    bb = env.fresh()
    with pytest.raises(ValueError, match="needs stage"):
        bb.tune(env.pairs_a[:1], steps=0)
    bb.grow_rank(1)
    with pytest.raises(RuntimeError, match="exactly one empty slot"):
        bb.tune(env.pairs_a[:1], stage=0, steps=0)  # two empty slots on
    # The default doc is the stage's API excerpt in a leading system turn.
    plain = KvCartridgeBackbone(env.model, env.tok, env.cfg)
    text = plain.doc_text(1)
    assert text.startswith("<|im_start|>system\n") and api_excerpt(1).strip() in text
    long_bb = env.fresh()
    long_bb.cart_config = CartridgeConfig(init="kv_full")  # real excerpt, ~1.2k tokens
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        long_bb.tune(env.pairs_a[:1], stage=0, steps=0, max_length=512)
