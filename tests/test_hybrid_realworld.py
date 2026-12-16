"""Tests for the repo-slice real-world repair suite."""

from __future__ import annotations

import ast
import hashlib
from types import SimpleNamespace

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_realworld import (
    REALWORLD_FAMILIES,
    REALWORLD_SYSTEM_PROMPT,
    REPO_ROOT,
    SOURCE_COMMIT,
    STAGE_NAMES,
    SPLIT_MASKS,
    _FAMILY_FILES,
    _FAMILY_NAMES,
    _extract_real_defs,
    build_realworld_prompt,
    evaluate_realworld_tasks,
    extract_realworld_solution,
    format_retrieval_example,
    has_entry_points,
    hidden_test_names,
    make_realworld_suite,
    make_realworld_task,
    realworld_check_vector,
    solve_realworld_tasks,
    summarize_realworld_rows,
    suite_fingerprint,
    verify_realworld_solution,
)


@pytest.fixture(scope="module")
def suite():
    return make_realworld_suite()


def test_realworld_suite_structure_and_real_source_provenance(suite) -> None:
    assert {k: len(v) for k, v in suite.items()} == {
        "train": 8,
        "dev": 4,
        "probation": 4,
        "locked": 8,
    }
    assert len(STAGE_NAMES) == 4
    assert len(REALWORLD_FAMILIES) == 4
    all_tasks = [t for tasks in suite.values() for t in tasks]
    assert len({t.task_id for t in all_tasks}) == 24
    # Every fault site (0..4) is exercised by at least one split task.
    for family in REALWORLD_FAMILIES:
        covered = 0
        for task in all_tasks:
            if task.family == family:
                covered |= int(task.variant)
        assert covered == 0b11111, family
    # Every locked task is an unseen two-fault combination.
    for task in suite["locked"]:
        assert bin(task.variant).count("1") == 2
        for other in ("train", "dev", "probation"):
            assert task.variant not in {t.variant for t in suite[other] if t.family == task.family}
    # One family per stage; stages are ordered; every split has every family.
    for split, tasks in suite.items():
        assert [t.stage for t in tasks] == sorted(t.stage for t in tasks)
        assert {t.family for t in tasks} == set(REALWORLD_FAMILIES)
    for family in REALWORLD_FAMILIES:
        masks = {
            split: {t.variant for t in suite[split] if t.family == family}
            for split in ("train", "dev", "probation", "locked")
        }
        assert all(len(masks[s]) == len(SPLIT_MASKS[s]) for s in masks)
        assert masks["train"].isdisjoint(masks["dev"])
        assert masks["train"].isdisjoint(masks["probation"])
        assert masks["train"].isdisjoint(masks["locked"])
        assert masks["dev"].isdisjoint(masks["probation"])
        assert masks["dev"].isdisjoint(masks["locked"])
        assert masks["probation"].isdisjoint(masks["locked"])
    # Provenance: each reference slice is extracted verbatim (plus a small
    # import/constant header) from a real repo module and the source hash matches.
    for family in REALWORLD_FAMILIES:
        rel = _FAMILY_FILES[family]
        src_path = REPO_ROOT / rel
        assert src_path.exists()
        assert hashlib.sha256(src_path.read_bytes()).hexdigest() == (
            [t for t in suite["train"] if t.family == family][0].source_sha256
        )
        source = src_path.read_text()
        tree = ast.parse(source)
        source_defs = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }
        assert set(_FAMILY_NAMES[family]) <= source_defs
        task = [t for t in suite["train"] if t.family == family][0]
        assert task.entry_points == _FAMILY_NAMES[family]
        assert task.source_path == rel
        assert task.source_commit == SOURCE_COMMIT
        assert _extract_real_defs(rel, _FAMILY_NAMES[family]) in task.reference_code
        assert len(task.reference_code.splitlines()) >= 30


def test_realworld_fault_masks_change_reference_and_keep_entry_points(suite) -> None:
    for tasks in suite.values():
        for task in tasks:
            assert task.buggy_code != task.reference_code
            assert task.buggy_code.strip() != task.reference_code.strip()
            assert has_entry_points(task.buggy_code, task.entry_points)
            assert has_entry_points(task.reference_code, task.entry_points)
            # Masks are five-bit and the number of set bits equals the injected
            # fault count; every buggy slice still parses as Python.
            assert 0 < task.variant < 32
            ast.parse(task.buggy_code)
    with pytest.raises(ValueError):
        make_realworld_task("retention_probe", "train", 0, 0)
    with pytest.raises(ValueError):
        make_realworld_task("retention_probe", "train", 0, 32)
    with pytest.raises(ValueError):
        make_realworld_task("not_a_family", "train", 0, 1)
    with pytest.raises(ValueError):
        make_realworld_task("retention_probe", "not_a_split", 0, 1)


def test_realworld_reference_passes_and_buggy_fails_real_pytest(suite) -> None:
    verifier = RealPytestVerifier(timeout=15.0)
    for family in REALWORLD_FAMILIES:
        task = [t for t in suite["train"] if t.family == family][0]
        ref_vis = verify_realworld_solution(
            task.reference_code, task, hidden=False, verifier=verifier
        )
        ref_hid = verify_realworld_solution(
            task.reference_code, task, hidden=True, verifier=verifier
        )
        assert ref_vis.passed, (family, ref_vis.output[-800:])
        assert ref_hid.passed, (family, ref_hid.output[-800:])
        assert ref_vis.tests_total >= 3 and ref_hid.tests_total >= 3
    # Stream/dev/probation bugs must be caught by the visible tests shown to
    # the model; locked bugs (unseen fault combinations) must fail hidden tests.
    for split in ("train", "dev", "probation"):
        for task in suite[split]:
            res = verify_realworld_solution(
                task.buggy_code, task, hidden=False, verifier=verifier
            )
            assert not res.passed, (split, task.family, bin(task.variant))
            assert res.tests_passed < res.tests_total
    for task in suite["locked"]:
        res = verify_realworld_solution(
            task.buggy_code, task, hidden=True, verifier=verifier
        )
        assert not res.passed, (task.family, bin(task.variant))


def test_realworld_prompts_hide_hidden_tests(suite) -> None:
    for split_tasks in suite.values():
        for task in split_tasks:
            msg = task.user_message()
            assert task.buggy_code.strip() in msg
            assert task.visible_tests.strip() in msg
            for name in task.entry_points:
                assert name in msg
            assert task.hidden_tests.strip() not in msg
            assert "def test_hidden_" not in msg
            assert "Visible tests" in msg
    task = suite["train"][0]
    custom = task.user_message(retrieved_example="RETRIEVED-EXAMPLE", feedback="FEEDBACK-TEXT")
    assert "RETRIEVED-EXAMPLE" in custom and "FEEDBACK-TEXT" in custom
    assert "Previously verified repair" in custom


def test_realworld_extraction_and_fail_fast_verification(suite) -> None:
    task = [t for t in suite["train"] if t.family == "retention_probe"][0]
    fenced = f"Here is the fix:\n```python\n{task.reference_code}\n```\nDone."
    assert extract_realworld_solution(fenced, task.entry_points) == task.reference_code.strip()
    # A first block with only one helper is skipped in favour of the complete block.
    multi = (
        "```python\ndef unused():\n    return 1\n```\n"
        f"```python\n{task.reference_code}\n```"
    )
    assert extract_realworld_solution(multi, task.entry_points) == task.reference_code.strip()
    unclosed = f"```python\n{task.reference_code}"
    assert extract_realworld_solution(unclosed, task.entry_points) == task.reference_code.strip()
    assert extract_realworld_solution("", task.entry_points) == ""
    assert not has_entry_points("def other():\n    pass", task.entry_points)

    empty = verify_realworld_solution("", task, hidden=False)
    assert not empty.passed and empty.returncode == 2 and "empty solution" in empty.output
    partial = verify_realworld_solution(
        "def select_mc_choice(option_losses):\n    return 0\n", task, hidden=False
    )
    assert not partial.passed and partial.returncode == 2
    assert "missing required definitions" in partial.output
    # The extracted real solution passes the real visible pytest verifier.
    ok = verify_realworld_solution(
        extract_realworld_solution(fenced, task.entry_points), task, hidden=False
    )
    assert ok.passed


def test_realworld_suite_fingerprint(suite) -> None:
    fp = suite_fingerprint(suite)
    assert fp["n_train"] == 8 and fp["n_dev"] == 4
    assert fp["n_probation"] == 4 and fp["n_locked"] == 8
    assert set(fp["source_files"]) == set(REALWORLD_FAMILIES)
    for family, info in fp["source_files"].items():
        assert info["path"] == _FAMILY_FILES[family]
        assert len(info["sha256"]) == 64
        assert info["entry_points"] == list(_FAMILY_NAMES[family])


class _ScriptedBackbone:
    """Fake backbone returning scripted outputs per task (first attempt fails)."""

    def __init__(self, suite_tasks, *, fail_first: set[str], prompt_log=None):
        self.tasks = list(suite_tasks)
        self.fail_first = set(fail_first)
        self.calls: dict[str, int] = {}
        self.prompts: list[list[str]] = []
        self.tokenizer = SimpleNamespace(eos_token="<eos>")

    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def vram_report(self, *, reset_peak=False):
        return {"model_peak_gb": 1.25}

    def _find_task(self, prompt: str):
        matches = [t for t in self.tasks if t.buggy_code.strip() in prompt]
        assert len(matches) == 1, (len(matches), prompt[:200])
        return matches[0]

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.append(prompts)
        outputs = []
        for prompt in prompts:
            task = self._find_task(prompt)
            n = self.calls.get(task.task_id, 0) + 1
            self.calls[task.task_id] = n
            if task.task_id in self.fail_first and n == 1:
                code = task.buggy_code
            else:
                code = task.reference_code
            outputs.append(f"```python\n{code}\n```")
        return outputs


def test_realworld_prompt_and_retrieval_helpers(suite) -> None:
    task = suite["train"][0]
    backbone = _ScriptedBackbone([task], fail_first=set())
    prompt = build_realworld_prompt(backbone, task, retrieved="RETRIEVED", feedback="FEEDBACK")
    assert prompt.startswith(f"system: {REALWORLD_SYSTEM_PROMPT}")
    assert "RETRIEVED" in prompt and "FEEDBACK" in prompt
    assert task.reference_code not in prompt
    example = format_retrieval_example("x = 1\n" * 400, max_chars=100)
    assert example.startswith("```python\n") and "(truncated)" in example
    assert len(example) < 200
    assert format_retrieval_example("short") == "```python\nshort\n```"


def test_realworld_evaluate_and_solve_with_retries(suite) -> None:
    verifier = RealPytestVerifier(timeout=15.0)
    tasks = suite["train"]
    first_stage = [t for t in tasks if t.stage == 0]
    second_stage = [t for t in tasks if t.stage == 1]

    # Evaluate helper: scripted reference outputs pass hidden tests.
    bb = _ScriptedBackbone(tasks, fail_first=set())
    rows, gen_s, peak = evaluate_realworld_tasks(bb, first_stage, verifier, max_new_tokens=64, batch_size=2)
    assert len(rows) == 2 and all(r["passed"] for r in rows)
    assert gen_s >= 0.0 and peak == pytest.approx(1.25)
    assert [r["tests_total"] for r in rows] == [len(hidden_test_names(t.hidden_tests)) for t in first_stage]
    summary = summarize_realworld_rows(rows)
    assert summary["task_pass_rate"] == 1.0 and summary["test_check_pass_rate"] == 1.0
    assert summary["total_checks"] == summary["passed_checks"] == sum(r["tests_total"] for r in rows)
    checks = realworld_check_vector(rows, first_stage)
    assert checks == [1.0] * summary["total_checks"]
    # Missing rows / outcomes count as failed and keep canonical length.
    missing = realworld_check_vector([], first_stage)
    assert missing == [0.0] * summary["total_checks"]
    assert summarize_realworld_rows([])["task_pass_rate"] == 0.0

    # Solve helper: stage-0 task passes first try; a stage-1 task fails its
    # first visible pytest run and is repaired on retry with feedback.  The
    # stage-1 prompt sees only the earlier stage's style reference.
    task0 = [t for t in first_stage if t.variant == 0b00010][0]
    task1 = [t for t in second_stage if t.variant == 0b00001][0]
    bb2 = _ScriptedBackbone([task0, task1], fail_first={task1.task_id})
    records, gen_s, peak = solve_realworld_tasks(
        bb2,
        [task0, task1],
        verifier,
        max_new_tokens=64,
        batch_size=2,
        retry_attempts=1,
        retrieval_examples={0: "STAGE0-STYLE-REFERENCE"},
    )
    by_id = {r["task_id"]: r for r in records}
    r0, r1 = by_id[task0.task_id], by_id[task1.task_id]
    assert r0["attempts"] == 1 and r0["visible_history"] == [True]
    assert r0["visible_passed"] and r0["passed"] and r0["retrieved_stage"] is None
    assert r1["attempts"] == 2 and r1["visible_history"] == [False, True]
    assert r1["visible_passed"] and r1["passed"] and r1["retrieved_stage"] == 0
    assert gen_s >= 0.0 and peak == pytest.approx(1.25)
    # Round 1: both tasks; round 2: only the failed stage-1 task, with feedback
    # and the prior-stage reference still in its prompt.
    assert len(bb2.prompts) == 2
    assert len(bb2.prompts[0]) == 2 and len(bb2.prompts[1]) == 1
    assert "STAGE0-STYLE-REFERENCE" in bb2.prompts[0][1]
    assert "STAGE0-STYLE-REFERENCE" not in bb2.prompts[0][0]
    retry_prompt = bb2.prompts[1][0]
    assert "Previous attempt failed the visible pytest tests" in retry_prompt
    assert "STAGE0-STYLE-REFERENCE" in retry_prompt
    # No retry budget: buggy output fails both visible and hidden tests.
    bb3 = _ScriptedBackbone([task1], fail_first={task1.task_id})
    failed, _, _ = solve_realworld_tasks(
        bb3, [task1], verifier, max_new_tokens=64, batch_size=1, retry_attempts=0
    )
    assert failed[0]["attempts"] == 1 and failed[0]["visible_history"] == [False]
    assert not failed[0]["visible_passed"] and not failed[0]["passed"]
    assert failed[0]["tests_passed"] < failed[0]["tests_total"]
