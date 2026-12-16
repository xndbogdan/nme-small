"""Tests for the real-pytest hybrid bug-fix benchmark."""

from __future__ import annotations

from nme.hybrid_bugfix import (
    FAMILIES,
    RealPytestVerifier,
    extract_code_from_response,
    make_bugfix_suite,
    make_retention_examples,
)


def test_generated_bugfix_tasks_reference_passes_and_buggy_fails_pytest() -> None:
    suite = make_bugfix_suite(n_train=8, n_dev=1, n_probation=1, n_locked=1)
    assert len(suite["train"]) == 8
    assert {t.family for t in suite["train"]} == set(FAMILIES)
    assert len({t.task_id for split in suite.values() for t in split}) == 11
    # Held-out function names must never collide with train function names.
    names_by_split = {
        split: {t.function_name for t in tasks} for split, tasks in suite.items()
    }
    assert all(
        names_by_split["train"].isdisjoint(names_by_split[other])
        for other in ("dev", "probation", "locked")
    )
    assert len(names_by_split["locked"]) == 1
    verifier = RealPytestVerifier(timeout=10.0)
    for task in suite["train"]:
        good_hidden = verifier.verify_task(task.reference_code, task, hidden=True)
        good_visible = verifier.verify_task(task.reference_code, task, hidden=False)
        assert good_hidden.passed, (task.family, good_hidden.output)
        assert good_visible.passed, (task.family, good_visible.output)
        assert good_hidden.tests_total >= 2 and good_hidden.tests_passed == good_hidden.tests_total
        bad_visible = verifier.verify_task(task.buggy_code, task, hidden=False)
        bad_hidden = verifier.verify_task(task.buggy_code, task, hidden=True)
        assert not bad_visible.passed, f"buggy visible unexpectedly passed: {task.family}"
        assert not bad_hidden.passed, f"buggy hidden unexpectedly passed: {task.family}"
    # Prompts expose visible tests, never hidden tests.
    for task in suite["locked"]:
        msg = task.user_message()
        assert task.function_name in msg
        assert "Hidden tests" not in msg and task.hidden_tests not in msg


def test_extract_code_from_response_and_retention_examples() -> None:
    fn = "clamp_value_001"
    code = f"def {fn}(x, lo, hi):\n    return min(max(x, lo), hi)\n"
    fenced = f"Here is a fix:\n```python\n{code}```\nDone."
    assert extract_code_from_response(fenced, fn).strip() == code.strip()
    raw = f"Explanation first.\n{code}"
    assert extract_code_from_response(raw, fn).strip() == code.strip()
    assert extract_code_from_response("", fn) == ""
    ret = make_retention_examples()
    assert len(ret) == 12
    assert all(isinstance(msgs, list) and msgs[0]["role"] == "user" for msgs, _ in ret)
