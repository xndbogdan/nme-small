"""Tests for the continual bug-fix suite, retention audit, and transfer metrics."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from nme.hybrid_bugfix import FAMILIES, RealPytestVerifier, make_retention_examples
from nme.hybrid_continual import (
    CONTINUAL_FAMILIES,
    STAGE_OF_FAMILY,
    STAGE_SPECS,
    make_capability_probe,
    make_continual_bugfix_suite,
    make_heldout_qa_probe,
    rename_function_in_code,
)
from nme.hybrid_nme import edit_gate, promotion_gate
from nme.hybrid_retention import (
    format_mc_prompt,
    retention_fingerprint,
    select_mc_choice,
)


def _load_experiment_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "hybrid_continual_experiment.py"
    spec = importlib.util.spec_from_file_location("hybrid_continual_experiment", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_continual_suite_structure_and_disjoint_masks() -> None:
    suite = make_continual_bugfix_suite()
    assert {k: len(v) for k, v in suite.items()} == {
        "train": 16,
        "dev": 16,
        "probation": 16,
        "locked": 32,
    }
    assert len(STAGE_SPECS) == 4
    assert set(CONTINUAL_FAMILIES) == set(FAMILIES)
    assert len({t.task_id for tasks in suite.values() for t in tasks}) == 80
    names_by_split = {
        split: {t.function_name for t in tasks} for split, tasks in suite.items()
    }
    assert all(
        names_by_split["train"].isdisjoint(names_by_split[other])
        for other in ("dev", "probation", "locked")
    )
    # Every family appears in every split and every stage has two families.
    for split, tasks in suite.items():
        assert {t.family for t in tasks} == set(FAMILIES)
        assert sorted({t.stage for t in tasks}) == [0, 1, 2, 3]
    # Locked tasks use unseen two-bug combinations, never masks assigned to
    # train/dev/probation, and every family has four distinct locked masks.
    locked_masks = {
        family: {t.variant for t in suite["locked"] if t.family == family}
        for family in FAMILIES
    }
    for family in FAMILIES:
        assert len(locked_masks[family]) == 4
        assert all(bin(m).count("1") == 2 for m in locked_masks[family])
        assert locked_masks[family].isdisjoint(
            {t.variant for split in ("train", "dev", "probation") for t in suite[split] if t.family == family}
        )
    # Stream/dev/probation/locked tasks are ordered by stage.
    for split, tasks in suite.items():
        stages = [t.stage for t in tasks]
        assert stages == sorted(stages)
    # Prompt shows visible tests only.
    for task in suite["locked"]:
        msg = task.user_message()
        assert task.function_name in msg
        assert task.hidden_tests not in msg


def test_continual_references_pass_and_buggy_variants_fail_real_pytest() -> None:
    suite = make_continual_bugfix_suite()
    verifier = RealPytestVerifier(timeout=10.0)
    # One reference per family must pass both visible and hidden tests.
    seen_ref = set()
    for split in ("train", "dev", "probation", "locked"):
        for task in suite[split]:
            if task.family in seen_ref:
                continue
            seen_ref.add(task.family)
            assert verifier.verify_task(task.reference_code, task, hidden=False).passed, task.family
            assert verifier.verify_task(task.reference_code, task, hidden=True).passed, task.family
    assert seen_ref == set(FAMILIES)
    # Single-bug train/dev/probation variants fail visible pytest; unseen
    # two-bug locked combinations fail hidden pytest.
    for task in suite["train"] + suite["dev"] + suite["probation"]:
        assert not verifier.verify_task(task.buggy_code, task, hidden=False).passed, (
            task.family,
            task.variant,
        )
    for task in suite["locked"]:
        assert not verifier.verify_task(task.buggy_code, task, hidden=True).passed, (
            task.family,
            task.variant,
        )


def test_capability_probe_balance_and_disjoint_from_replay() -> None:
    probe = make_capability_probe()
    assert len(probe) == 48
    domains = sorted({item.domain for item in probe})
    assert len(domains) == 4
    assert len({item.item_id for item in probe}) == 48
    for domain in domains:
        items = [item for item in probe if item.domain == domain]
        assert len(items) == 12
        assert sorted(item.answer_index for item in items) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    for item in probe:
        assert len(item.options) == 4
        assert len(set(item.options)) == 4
        assert 0 <= item.answer_index < 4
        assert item.question.strip()
    heldout = make_heldout_qa_probe()
    replay = make_retention_examples()
    assert len(heldout) == 12 and len(replay) == 12
    replay_questions = {msgs[0]["content"] for msgs, _ in replay}
    assert {q for q, _ in heldout}.isdisjoint(replay_questions)


def test_mc_helpers_and_retention_fingerprint() -> None:
    probe = make_capability_probe()
    assert select_mc_choice([1.2, 0.3, 0.9, 2.0]) == 1
    assert select_mc_choice([0.5, 0.5]) == 0
    assert select_mc_choice([]) == -1

    class DummyBackbone:
        def format_prompt(self, messages, add_generation_prompt=True):
            assert add_generation_prompt
            return "\n".join(m["content"] for m in messages)

    prompt = format_mc_prompt(DummyBackbone(), probe[0])
    for letter in ("A.", "B.", "C.", "D."):
        assert letter in prompt
    assert "Answer with only one letter" in prompt
    metrics = {
        "capability_accuracy": 0.9,
        "capability_error": 0.1,
        "capability_correct": 43,
        "capability_total": 48,
        "capability_correct_nll": 0.4,
        "capability_margin": 1.0,
        "capability_by_domain": {},
        "replay_qa_loss": 1.0,
        "legacy_retention_loss": 1.0,
        "heldout_qa_loss": 2.0,
        "trained_on_capability_probe": False,
        "mc_records": [{"x": 1}],
    }
    fp = retention_fingerprint(metrics)
    assert "mc_records" not in fp
    assert fp["capability_error"] == 0.1
    assert fp["trained_on_capability_probe"] is False


def test_backward_transfer_metrics_synthetic() -> None:
    mod = _load_experiment_module()
    # Stage 0 = clamp_value, Stage 1 = parse_duration.
    row = lambda tid, fam, passed, score: {
        "task_id": tid,
        "family": fam,
        "passed": passed,
        "score": score,
        "tests_passed": int(round(score * 4)),
        "tests_total": 4,
    }
    stage_rows = {
        0: [row("a", "clamp_value", True, 1.0)],
        1: [row("a", "clamp_value", False, 0.5), row("b", "parse_duration", True, 1.0)],
    }
    metrics = mod.backward_transfer_metrics(stage_rows)
    stage0 = metrics["stages"]["0"]
    assert stage0["after_learning"]["pass"] == 1.0
    assert stage0["final"]["pass"] == 0.0
    assert stage0["bwt"]["pass"] == -1.0
    assert stage0["forgetting"]["pass"] == 1.0
    assert stage0["bwt"]["score"] == -0.5
    assert metrics["mean_bwt"]["pass"] == -1.0
    assert metrics["mean_forgetting"]["pass"] == 1.0
    # Final stage is excluded from averages.
    assert metrics["stages"]["1"]["bwt"]["pass"] == 0.0


def test_rename_function_and_retrieval_example_helper() -> None:
    code = "import re\n\ndef old_name(x):\n    return old_name(x - 1) if x else 0\n"
    renamed = rename_function_in_code(code, "old_name", "new_name")
    assert "def new_name(x):" in renamed
    assert "return new_name(x - 1)" in renamed
    assert "old_name" not in renamed
    assert "import re" in renamed
    assert rename_function_in_code(code, "missing", "new_name") == code

    mod = _load_experiment_module()
    suite = make_continual_bugfix_suite()
    memory = mod._seed_memory(suite["train"])
    assert set(memory) == set(FAMILIES)
    target = suite["locked"][0]
    entry = memory[target.family]
    text = mod._retrieval_example_text(entry, target)
    assert target.function_name in text
    assert entry[0].function_name not in text
    # The experiment is dense-only Qwen2.5-Coder-14B.
    assert mod.MODEL_ID == "Qwen/Qwen2.5-Coder-14B-Instruct"
    assert set(mod.TARGET_MODULES) == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    }
    assert STAGE_OF_FAMILY["clamp_value"] == 0
    assert STAGE_OF_FAMILY["flatten_dict"] == 3


def test_edit_and_promotion_gate_nll_guard() -> None:
    cur = [1.0, 0.0, 0.0, 1.0]
    cand = [1.0, 1.0, 0.0, 1.0]
    dec = edit_gate(
        cur, cand, mode="strict", margin=0.05, n_boot=500, seed=0,
        current_retention=0.1, candidate_retention=0.1, retention_tolerance=0.05,
        current_retention_nll=0.4, candidate_retention_nll=0.8,
        retention_nll_tolerance=0.15,
    )
    assert not dec.accepted
    assert dec.reason.startswith("retention_nll_drop")
    promo = promotion_gate(
        cur, cand, margin=0.05, n_boot=500, seed=0,
        current_retention=0.1, candidate_retention=0.1, retention_tolerance=0.05,
        current_retention_nll=0.4, candidate_retention_nll=0.8,
        retention_nll_tolerance=0.15,
    )
    assert not promo.accepted
    assert promo.reason.startswith("retention_nll_drop")
    ok = edit_gate(
        cur, cand, mode="strict", margin=0.05, n_boot=500, seed=0,
        current_retention=0.1, candidate_retention=0.12, retention_tolerance=0.05,
        current_retention_nll=0.4, candidate_retention_nll=0.42,
        retention_nll_tolerance=0.15,
    )
    assert ok.accepted


def test_stage_split_edit_gate_requires_new_improvement_and_old_non_inferiority() -> None:
    from types import SimpleNamespace

    mod = _load_experiment_module()

    def make_task(task_id: str, n_checks: int):
        tests = "\n".join(f"def test_{i}():\n    pass" for i in range(n_checks))
        return SimpleNamespace(task_id=task_id, hidden_tests=tests)

    def make_rows(task, passed: list[bool]):
        return {
            "task_id": task.task_id,
            "outcomes": [[f"test_{i}", bool(ok)] for i, ok in enumerate(passed)],
        }

    old_task = make_task("old", 4)
    new_task = make_task("new", 4)
    tasks = [old_task, new_task]
    args = SimpleNamespace(
        edit_margin=0.05,
        old_stage_margin=0.15,
        bootstrap_samples=2000,
        retention_tolerance=0.0625,
        retention_nll_tolerance=0.15,
    )
    ret = {"capability_error": 0.0417, "capability_correct_nll": 0.06}
    # New stage improves 2 checks; old stage unchanged -> accepted.
    active = [make_rows(old_task, [True] * 4), make_rows(new_task, [True, True, False, False])]
    cand = [make_rows(old_task, [True] * 4), make_rows(new_task, [True] * 4)]
    dec = mod._edit_gate_stage_split(
        active, cand, tasks, [new_task], ret, ret, args, seed=0
    )
    assert dec.accepted
    assert dec.reason == "stage_improvement_and_old_non_inferior"
    assert dec.stats["new_stage"]["mean_delta"] == 0.5
    assert dec.stats["previous_stages"]["mean_delta"] == 0.0

    # New stage ties while old stage improves -> rejected (no new evidence).
    active = [make_rows(old_task, [True, True, False, False]), make_rows(new_task, [True] * 4)]
    cand = [make_rows(old_task, [True] * 4), make_rows(new_task, [True] * 4)]
    dec = mod._edit_gate_stage_split(
        active, cand, tasks, [new_task], ret, ret, args, seed=0
    )
    assert not dec.accepted
    assert dec.reason.startswith("new_stage:no_verifier_improvement")

    # New stage improves while old stage collapses -> rejected on old stages.
    active = [make_rows(old_task, [True] * 4), make_rows(new_task, [False] * 4)]
    cand = [make_rows(old_task, [False] * 4), make_rows(new_task, [True] * 4)]
    dec = mod._edit_gate_stage_split(
        active, cand, tasks, [new_task], ret, ret, args, seed=0
    )
    assert not dec.accepted
    assert dec.reason.startswith("old_stage:")

    # One old check lost out of 24 (ci_low=-0.125): allowed by the 0.15
    # old-stage margin, rejected by a 0.10 margin, while new stage improves
    # 2/20 checks.
    old_big = make_task("old_big", 24)
    new_big = make_task("new_big", 20)
    tasks_big = [old_big, new_big]
    active = [
        make_rows(old_big, [True] * 24),
        make_rows(new_big, [True] * 18 + [False] * 2),
    ]
    cand = [
        make_rows(old_big, [False] + [True] * 23),
        make_rows(new_big, [True] * 20),
    ]
    dec_loose = mod._edit_gate_stage_split(
        active, cand, tasks_big, [new_big], ret, ret, args, seed=7
    )
    assert dec_loose.accepted
    args_tight = SimpleNamespace(**{**vars(args), "old_stage_margin": 0.10})
    dec_tight = mod._edit_gate_stage_split(
        active, cand, tasks_big, [new_big], ret, ret, args_tight, seed=7
    )
    assert not dec_tight.accepted
    assert dec_tight.reason.startswith("old_stage:")


def test_stage_tune_examples_focus_new_stage_and_replay_old_code_and_qa() -> None:
    mod = _load_experiment_module()
    pairs = {
        0: [("s0-p0", "s0-c0"), ("s0-p1", "s0-c1")],
        1: [("s1-p0", "s1-c0")],
        2: [],
    }
    qa = [("qa-p", "qa-c")]
    task, replay = mod._stage_tune_examples(pairs, 1, qa)
    assert task == [("s1-p0", "s1-c0")]
    assert replay == [("qa-p", "qa-c"), ("s0-p0", "s0-c0"), ("s0-p1", "s0-c1")]
    # Current-stage pairs are not duplicated into replay; future/empty stages
    # contribute nothing.
    assert all(p not in replay for p in task)
    task0, replay0 = mod._stage_tune_examples(pairs, 0, qa)
    assert task0 == pairs[0]
    assert replay0 == qa
    task2, replay2 = mod._stage_tune_examples(pairs, 2, qa)
    assert task2 == []
    assert replay2 == qa + pairs[0] + pairs[1]


def test_retention_evaluator_completion_nll_and_capability_metrics() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from types import SimpleNamespace

    from nme.hybrid_continual import CapabilityItem
    from nme.hybrid_retention import evaluate_retention, per_pair_token_nll

    class TinyLM(nn.Module):
        def __init__(self, vocab: int = 16, dim: int = 6):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab)

        def forward(self, input_ids, attention_mask=None, labels=None):
            logits = self.head(self.emb(input_ids))
            loss = None
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return SimpleNamespace(logits=logits, loss=loss)

    class StubBackbone:
        def __init__(self):
            torch.manual_seed(0)
            self.model = TinyLM()
            self.device = torch.device("cpu")

        def format_prompt(self, messages, add_generation_prompt=True):
            assert add_generation_prompt
            return "\n".join(m["content"] for m in messages)

        def _encode(self, text, max_length=None):
            ids = [1 + (ord(ch) % 14) for ch in text] or [1]
            if max_length is not None:
                ids = ids[-max(1, int(max_length) - 1):]
            return ids

        def collate_pairs(self, pairs, max_length=None):
            encoded = []
            for prompt, completion in pairs:
                p_ids = self._encode(prompt, max_length)
                c_ids = self._encode(completion, max_length)
                if len(p_ids) + len(c_ids) > int(max_length or 128):
                    p_ids = p_ids[: max(1, int(max_length or 128) - len(c_ids))]
                encoded.append(
                    (p_ids + c_ids, [-100] * len(p_ids) + c_ids)
                )
            width = max(len(x[0]) for x in encoded)
            pad_id = 0
            input_ids, attention, labels = [], [], []
            for ids, labs in encoded:
                pad = width - len(ids)
                input_ids.append(ids + [pad_id] * pad)
                attention.append([1] * len(ids) + [0] * pad)
                labels.append(labs + [-100] * pad)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

        def score_examples(self, pairs, batch_size=4, max_length=None):
            losses = per_pair_token_nll(
                self, pairs, batch_size=batch_size, max_length=max_length
            )
            return {"loss": sum(losses) / max(1, len(losses))}

    backbone = StubBackbone()
    pairs = [("prompt one", "A"), ("other prompt", "BB"), ("xy", "C")]
    losses_b1 = per_pair_token_nll(backbone, pairs, batch_size=1, max_length=32)
    losses_b3 = per_pair_token_nll(backbone, pairs, batch_size=3, max_length=32)
    assert len(losses_b1) == len(pairs) == len(losses_b3)
    assert all(loss > 0 for loss in losses_b1)
    assert all(abs(a - b) < 1e-4 for a, b in zip(losses_b1, losses_b3))

    items = [
        CapabilityItem("t1", "dom_a", "Q1", ("x", "y", "z", "w"), 1),
        CapabilityItem("t2", "dom_a", "Q2", ("x", "y", "z", "w"), 3),
        CapabilityItem("t3", "dom_b", "Q3", ("x", "y", "z", "w"), 0),
    ]
    metrics = evaluate_retention(
        backbone,
        items,
        [("replay q", "replay a")],
        [("heldout q", "heldout a")],
        max_length=64,
        batch_size=2,
    )
    assert metrics["capability_total"] == 3
    assert metrics["capability_correct"] == sum(
        1 for r in metrics["mc_records"] if r["correct"]
    )
    assert abs(metrics["capability_error"] - (1.0 - metrics["capability_accuracy"])) < 1e-12
    assert set(metrics["capability_by_domain"]) == {"dom_a", "dom_b"}
    assert metrics["capability_by_domain"]["dom_a"]["total"] == 2
    assert metrics["capability_by_domain"]["dom_b"]["total"] == 1
    assert len(metrics["mc_records"]) == 3
    assert metrics["replay_qa_loss"] == metrics["legacy_retention_loss"]
    assert metrics["replay_qa_loss"] > 0 and metrics["heldout_qa_loss"] > 0
    assert metrics["trained_on_capability_probe"] is False
