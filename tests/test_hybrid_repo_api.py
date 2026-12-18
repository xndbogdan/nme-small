"""Tests for the repo-API adaptation suite (real internal API, unseen by base model)."""

from __future__ import annotations

import dataclasses
import re
from types import SimpleNamespace

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    REPO_API_FAMILIES,
    STAGE_NAMES,
    api_excerpt,
    build_repo_api_prompt,
    build_repo_api_sleep_prompt,
    extract_repo_api_solution,
    has_function,
    hidden_test_names,
    make_repo_api_suite,
    solve_repo_api_tasks,
    suite_fingerprint,
    verify_repo_api_solution,
)


@pytest.fixture(scope="module")
def suite():
    return make_repo_api_suite()


def test_repo_api_suite_structure_and_api_visibility(suite) -> None:
    assert {k: len(v) for k, v in suite.items()} == {
        "train": 8, "dev": 4, "probation": 2, "locked": 6,
    }
    all_tasks = [t for tasks in suite.values() for t in tasks]
    assert len({t.task_id for t in all_tasks}) == 20
    assert len({t.function_name for t in all_tasks}) == 20
    assert len(REPO_API_FAMILIES) == 2 and len(STAGE_NAMES) == 2
    for split, tasks in suite.items():
        assert {t.family for t in tasks} == set(REPO_API_FAMILIES)
        assert [t.stage for t in tasks] == sorted(t.stage for t in tasks)
    for task in suite["train"]:
        assert task.api_excerpt and (
            "class SleepEpisode" in task.api_excerpt or "class AdapterStore" in task.api_excerpt
        )
        assert task.visible_tests.strip()
        msg = task.user_message()
        assert "Repository API you must use" in msg
        assert "Visible tests (these currently fail)" in msg
        assert task.hidden_tests.strip() not in msg
    for split in ("dev", "probation", "locked"):
        for task in suite[split]:
            assert task.api_excerpt == ""
            assert task.visible_tests == ""
            msg = task.user_message()
            assert "Repository API you must use" not in msg
            assert "Visible tests" not in msg
            assert "NotImplementedError" in msg
            assert task.hidden_tests.strip() not in msg
    fp = suite_fingerprint(suite)
    assert fp["n_train"] == 8 and fp["n_dev"] == 4
    assert fp["n_probation"] == 2 and fp["n_locked"] == 6
    assert fp["locked_hidden_checks"] == 24
    for t in all_tasks:
        assert len(hidden_test_names(t.hidden_tests)) == 4


def test_repo_api_excerpt_is_real_and_self_contained() -> None:
    for stage, names in (
        (0, ("SleepEpisode", "read_episodes", "append_episode", "make_patch_diff", "new_episode_id")),
        (1, ("AdapterStore",)),
    ):
        ns: dict = {}
        exec(compile(api_excerpt(stage), f"<excerpt{stage}>", "exec"), ns)
        for name in names:
            assert name in ns
    # excerpt comes from the real repo file: the class source is in it
    src = (suite_root() / "nme" / "idle_sleep.py").read_text()
    assert "class AdapterStore:" in api_excerpt(1)
    assert "class SleepEpisode:" in api_excerpt(0)
    assert "def append_episode(" in src


def suite_root():
    from nme.hybrid_repo_api import REPO_ROOT

    return REPO_ROOT


def test_repo_api_references_pass_and_bugs_fail_real_pytest(suite) -> None:
    verifier = RealPytestVerifier(timeout=20.0)
    for split, tasks in suite.items():
        for task in tasks:
            hid = verify_repo_api_solution(task.reference_code, task, hidden=True, verifier=verifier)
            assert hid.passed, (split, task.function_name, hid.output[-600:])
            assert hid.tests_passed == hid.tests_total == 4
            if task.visible_tests.strip():
                vis = verify_repo_api_solution(task.reference_code, task, hidden=False, verifier=verifier)
                assert vis.passed, (task.function_name, vis.output[-600:])
                buggy = verify_repo_api_solution(task.buggy_code, task, hidden=False, verifier=verifier)
                assert not buggy.passed, task.function_name
            else:
                stub = verify_repo_api_solution(task.buggy_code, task, hidden=True, verifier=verifier)
                assert not stub.passed, task.function_name


class _ScriptedBackbone:
    def __init__(self, suite_tasks, *, fail_first: set[str]):
        self.tasks = list(suite_tasks)
        self.fail_first = set(fail_first)
        self.calls: dict[str, int] = {}
        self.prompts: list[list[str]] = []
        self.tokenizer = SimpleNamespace(eos_token="<eos>")

    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def vram_report(self, *, reset_peak=False):
        return {"model_peak_gb": 0.5}

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.append(prompts)
        outputs = []
        for prompt in prompts:
            matches = [t for t in self.tasks if t.buggy_code.strip() in prompt]
            assert len(matches) == 1
            task = matches[0]
            n = self.calls.get(task.task_id, 0) + 1
            self.calls[task.task_id] = n
            code = task.buggy_code if (task.task_id in self.fail_first and n == 1) else task.reference_code
            outputs.append(f"```python\n{code}\n```")
        return outputs


def test_repo_api_extraction_prompt_and_solve_retry(suite) -> None:
    task = [t for t in suite["train"] if t.function_name == "log_verified_repair"][0]
    fenced = f"Here you go:\n```python\n{task.reference_code}\n```"
    assert extract_repo_api_solution(fenced, task.function_name) == task.reference_code.strip()
    assert extract_repo_api_solution("", task.function_name) == ""
    assert not has_function("def other():\n    pass", task.function_name)
    assert has_function(task.reference_code, task.function_name)
    bb = _ScriptedBackbone([task], fail_first=set())
    prompt = build_repo_api_prompt(bb, task, retrieved="RETRIEVAL", feedback="FEEDBACK")
    assert "Repository API you must use" in prompt and "RETRIEVAL" in prompt and "FEEDBACK" in prompt

    # Retry: first attempt returns the buggy code (visible fails), second the reference.
    bb2 = _ScriptedBackbone([task], fail_first={task.task_id})
    verifier = RealPytestVerifier(timeout=20.0)
    records, gen_s, peak = solve_repo_api_tasks(
        bb2, [task], verifier, max_new_tokens=64, batch_size=1, retry_attempts=1
    )
    rec = records[0]
    assert rec["attempts"] == 2 and rec["visible_history"] == [False, True]
    assert rec["visible_passed"] and rec["passed"] and rec["score"] == 1.0
    assert rec["tests_passed"] == rec["tests_total"] == 4
    assert gen_s >= 0.0 and peak == 0.5
    assert len(bb2.prompts) == 2 and len(bb2.prompts[1]) == 1
    assert "Previous attempt failed the visible pytest tests" in bb2.prompts[1][0]

    # No retry budget: buggy code fails both visible and hidden.
    bb3 = _ScriptedBackbone([task], fail_first={task.task_id})
    failed, _, _ = solve_repo_api_tasks(
        bb3, [task], verifier, max_new_tokens=64, batch_size=1, retry_attempts=0
    )
    assert failed[0]["attempts"] == 1 and failed[0]["visible_history"] == [False]
    assert not failed[0]["visible_passed"] and not failed[0]["passed"]


def test_repo_api_context_distillation_strips_api_and_tests_from_sleep_prompt(suite) -> None:
    train_task = [t for t in suite["train"] if t.function_name == "pending_verified_episodes"][0]
    bb = _ScriptedBackbone([train_task], fail_first=set())
    wake = build_repo_api_prompt(bb, train_task)
    sleep = build_repo_api_sleep_prompt(bb, train_task)
    assert "Repository API you must use" in wake and "Visible tests" in wake
    assert "class SleepEpisode" in wake and "def read_episodes(" in wake
    assert "Repository API you must use" not in sleep
    assert "Visible tests" not in sleep
    assert "class SleepEpisode" not in sleep and "def append_episode(" not in sleep
    assert "def pending_verified_episodes(" in sleep
    assert "raise NotImplementedError" in sleep
    assert "episodes.sort(key=lambda" not in sleep  # buggy body replaced by stub
    assert train_task.description in sleep
    assert "Required function: pending_verified_episodes" in sleep
    dev_task = suite["dev"][0]
    assert build_repo_api_sleep_prompt(bb, dev_task) == build_repo_api_prompt(bb, dev_task)
    assert "raise NotImplementedError" in sleep and "Blocking" not in sleep


def test_unimportable_solution_keeps_its_checks_in_the_denominator(suite) -> None:
    """Code with a syntax error collects no tests; the row must still count them."""
    from nme.hybrid_repo_api import evaluate_repo_api_tasks, summarize_repo_api_rows

    good, bad = suite["train"][0], suite["train"][1]

    class _Backbone(_ScriptedBackbone):
        def generate(self, prompts, **kwargs):
            outs = super().generate(prompts, **kwargs)
            return [
                "```python\ndef broken(:\n    return sorted(x for x in y, key=len)\n```"
                if bad.buggy_code.strip() in p else o
                for p, o in zip(prompts, outs)
            ]

    rows, _gen_s, _peak = evaluate_repo_api_tasks(
        _Backbone([good, bad], fail_first=set()), [good, bad],
        RealPytestVerifier(timeout=20.0), max_new_tokens=64, batch_size=2,
    )
    by_id = {r["task_id"]: r for r in rows}
    n_bad = len(hidden_test_names(bad.hidden_tests))
    assert n_bad > 0
    assert by_id[bad.task_id]["tests_collected"] == 0
    assert by_id[bad.task_id]["tests_passed"] == 0
    assert by_id[bad.task_id]["tests_total"] == n_bad
    summary = summarize_repo_api_rows(rows)
    n_good = by_id[good.task_id]["tests_total"]
    assert summary["total_checks"] == n_good + n_bad
    assert summary["test_check_pass_rate"] == pytest.approx(n_good / (n_good + n_bad))


def test_normalize_pytest_feedback_strips_run_to_run_noise() -> None:
    from nme.hybrid_bugfix import normalize_pytest_feedback

    a = (
        "E    +  where True = f(PosixPath('/tmp/pytest-of-alice/pytest-6042/test_x0'))\n"
        "/tmp/nme_hybrid_pytest_ab12_cd/solution.py:3: in f\n"
        "<Foo object at 0x7f3a2c1d9e50>\n"
        "1 failed, 1 passed in 0.15s\n"
    )
    b = (
        "E    +  where True = f(PosixPath('/tmp/pytest-of-bob/pytest-17/test_x0'))\n"
        "/tmp/nme_hybrid_pytest_zz99xy/solution.py:3: in f\n"
        "<Foo object at 0x7f00deadbeef>\n"
        "1 failed, 1 passed in 12.03s (0:00:12)\n"
    )
    assert a != b and normalize_pytest_feedback(a) == normalize_pytest_feedback(b)
    out = normalize_pytest_feedback(a)
    assert "1 failed, 1 passed in 0.00s" in out and "solution.py:3: in f" in out
    # Text without noise is left alone, including a bare "in" and short hex.
    plain = (
        "assert x in [1, 2]\nE   assert 0x1f == 31\nFAILED test_solution.py::test_a\n"
        "E   assert 'retry in 2seconds' == 'retry in 3seconds'\n"
        "E   expected wake in 30s but got 'in 5s'\n"
        "E   assert 0xdeadbeef == 0xdeadbee0\n"
        "test_solution.py:12: in 3stage_helper"
    )
    assert normalize_pytest_feedback(plain) == plain
    ruled = "===== 2 failed, 1 passed, 3 warnings in 1.50s =====\n"
    assert normalize_pytest_feedback(ruled) == "===== 2 failed, 1 passed, 3 warnings in 0.00s =====\n"
    with pytest.raises(ValueError, match="outside"):
        RealPytestVerifier(hash_seeds=(-1,))


def test_solve_retry_feedback_is_recorded_and_normalization_is_opt_in(suite, monkeypatch) -> None:
    import nme.hybrid_repo_api as mod

    task = [t for t in suite["train"] if t.function_name == "log_verified_repair"][0]
    verifier = RealPytestVerifier(timeout=20.0)
    real_verify = mod.verify_repo_api_solution
    durations = iter(["0.11s", "0.23s", "0.37s", "0.41s", "0.59s", "0.67s", "0.71s", "0.83s"])

    def noisy_verify(code, t, *, hidden, verifier):
        res = real_verify(code, t, hidden=hidden, verifier=verifier)
        if hidden or res.passed:
            return res
        out = re.sub(r"in \d+\.\d+s", f"in {next(durations)}", res.output)
        return dataclasses.replace(res, output=out)

    monkeypatch.setattr(mod, "verify_repo_api_solution", noisy_verify)

    def retry_prompt(**kw):
        bb = _ScriptedBackbone([task], fail_first={task.task_id})
        (rec,), _, _ = solve_repo_api_tasks(
            bb, [task], verifier, max_new_tokens=64, batch_size=1, retry_attempts=1, **kw
        )
        (feedback,) = rec["visible_feedback"]
        assert feedback.strip() in bb.prompts[1][0]
        return bb.prompts[1][0], rec

    raw_a, rec_a = retry_prompt()
    raw_b, _ = retry_prompt()
    assert raw_a != raw_b and rec_a["feedback_normalized"] is False
    assert "in 0.11s" in raw_a and "in 0.23s" in raw_b
    norm_a, rec_n = retry_prompt(normalize_feedback=True)
    norm_b, _ = retry_prompt(normalize_feedback=True)
    assert norm_a == norm_b and rec_n["feedback_normalized"] is True
    assert "in 0.00s" in norm_a


_ORDER_DEPENDENT = (
    "def tags():\n"
    "    return list({'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'})\n"
)
_ORDER_TEST = (
    "from solution import tags\n\n"
    "def test_order():\n"
    "    assert tags() == ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']\n"
)


def test_verifier_hash_seeds_make_order_dependent_verdicts_deterministic() -> None:
    def outputs(verifier, n=3):
        return [normalize(verifier.verify(_ORDER_DEPENDENT, _ORDER_TEST)) for _ in range(n)]

    def normalize(res):
        from nme.hybrid_bugfix import normalize_pytest_feedback

        return (res.passed, res.tests_passed, normalize_pytest_feedback(res.output))

    # One pinned seed: identical verdict and (normalized) output on every run.
    pinned = outputs(RealPytestVerifier(timeout=20.0, hash_seeds=(0,)))
    assert len(set(pinned)) == 1
    # Different seeds give different set orders, so the raw output differs ...
    by_seed = {
        seed: normalize(RealPytestVerifier(timeout=20.0, hash_seeds=(seed,)).verify(_ORDER_DEPENDENT, _ORDER_TEST))
        for seed in range(6)
    }
    assert len({out for _, _, out in by_seed.values()}) > 1
    # ... and several seeds together reject the order-dependent code (1 in 720
    # orders is sorted), returning the first failing seed's run every time.
    multi = outputs(RealPytestVerifier(timeout=20.0, hash_seeds=(0, 1, 2)))
    assert len(set(multi)) == 1 and multi[0][0] is False
    first_fail = next(by_seed[s] for s in (0, 1, 2) if not by_seed[s][0])
    assert multi[0] == first_fail
    # Order-independent code passes under every seed; the default stays unpinned.
    fixed = _ORDER_DEPENDENT.replace("list({", "sorted({").replace("})", "})")
    ok = RealPytestVerifier(timeout=20.0, hash_seeds=(0, 1, 2)).verify(
        fixed, _ORDER_TEST.replace("['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']",
                                   "sorted(['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'])")
    )
    assert ok.passed
    assert RealPytestVerifier().hash_seeds is None
