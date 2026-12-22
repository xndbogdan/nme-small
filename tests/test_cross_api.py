import ast
import re

import pytest

from nme.cross_api import (
    DECIDING, EPISODE_API, PHASE0_BLIND, STORE_API, make_cross_api_tasks, member_recall,
    phase0_decision, required_members, verdict, with_both_docs,
)
from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    api_excerpt, has_function, hidden_test_names, make_repo_api_suite, make_repo_api_extra_dev,
    verify_repo_api_solution,
)

TASKS = make_cross_api_tasks()
IDS = [t.function_name for t in TASKS]
VERIFIER = RealPytestVerifier(timeout=60.0, hash_seeds=(0,))


def score(code, task):
    return verify_repo_api_solution(code, task, verifier=VERIFIER)


def blind_to(task, members):
    """The reference with one API's members under names that do not exist,
    what a model that knows only the other API can write at best."""
    code = task.reference_code
    for name in members:
        code = re.sub(rf"\b{name}\b", f"guessed_{name}", code)
    # A wrong import would fail every check at once and prove nothing about
    # the checks: resolve the guessed names to something that fails on use.
    head, body = code.split("\n", 1)
    names = [n.strip() for n in head.split("import", 1)[1].split(",")]
    good = [n for n in names if not n.startswith("guessed_")]
    lines = [f"from nme.idle_sleep import {', '.join(good)}"] if good else []
    lines += [f"def {n}(*a, **k):\n    raise AttributeError('{n}')" for n in names if n not in good]
    return "\n".join(lines) + "\n" + body


def test_shape():
    assert len(TASKS) == 10 and len({t.task_id for t in TASKS}) == 10
    assert all(len(hidden_test_names(t.hidden_tests)) == 4 for t in TASKS)
    old = [t for ts in make_repo_api_suite().values() for t in ts]
    old += [t for ts in make_repo_api_extra_dev().values() for t in ts]
    assert not {t.function_name for t in old} & set(IDS)


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_reference_passes(task):
    verifier = RealPytestVerifier(timeout=60.0, hash_seeds=(0, 1, 2))
    res = verify_repo_api_solution(task.reference_code, task, verifier=verifier)
    assert res.passed and res.tests_total == 4, res.output


@pytest.mark.parametrize("side", ["episode_log", "adapter_store"])
@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_every_check_needs_both_apis(task, side):
    a, b = required_members(task)
    assert a and b
    # Entry points only: a member under a wrong name fails in the same place.
    entry = {"episode_log": a & {"read_episodes", "SleepEpisode", "append_episode", "new_episode_id", "make_patch_diff"},
             "adapter_store": {"AdapterStore"}}[side]
    res = score(blind_to(task, entry), task)
    assert (res.tests_passed, res.tests_total) == (0, 4), res.output


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_constant_answers_pass_nothing(task):
    params = re.search(r"\((.*?)\):", task.buggy_code).group(1)
    for value in ("None", "0", "1", "[]", "{}", "''", "(0, 0)"):
        res = score(f"def {task.function_name}({params}):\n    return {value}\n", task)
        assert (res.tests_passed, res.tests_total) == (0, 4), value


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_prompt_names_no_api_member(task):
    prompt = task.user_message()
    args = {a.arg for a in ast.walk(ast.parse(task.buggy_code)) if isinstance(a, ast.arg)}
    # Plain words (stage, prompt, diff, verified, ...) cannot be avoided in a
    # description, nor can the history record's own 'episode_id' key.
    telling = {n for n in EPISODE_API | STORE_API if "_" in n or n != n.lower()} - args
    if task.function_name == "diffs_in_history":
        telling.discard("episode_id")
    assert not [n for n in telling if re.search(rf"\b{n}\b", prompt)]
    assert "Repository API" not in prompt
    assert has_function(task.buggy_code, task.function_name)


def test_both_documents_are_shown_unchanged():
    for task in TASKS:
        prompt = with_both_docs(task).user_message()
        assert api_excerpt(0).strip() in prompt and api_excerpt(1).strip() in prompt
        assert task.description in prompt


def test_member_recall_counts_each_api_apart():
    task = TASKS[0]
    full = member_recall([{"task_id": task.task_id, "code": task.reference_code}], [task])
    a, b = required_members(task)
    assert full["episode_log"] == [len(a)] * 2 and full["adapter_store"] == [len(b)] * 2
    assert not full["missing"]
    half = member_recall([{"task_id": task.task_id, "code": "read_episodes(p)"}], [task])
    assert half["episode_log"][0] == 1 and half["adapter_store"][0] == 0
    broken = member_recall([{"task_id": task.task_id, "code": "def ("}], [task])
    assert broken["episode_log"][0] == 0
    log = next(t for t in TASKS if t.function_name == "log_repair")
    assert "task_id" not in required_members(log)[0]


def arm(passed, n_solved=None):
    n_solved = passed // 4 if n_solved is None else n_solved
    rest = passed - 4 * n_solved
    checks = {str(i): [4, 4] for i in range(n_solved)}
    for i in range(n_solved, 10):
        take = min(3, rest)
        rest -= take
        checks[str(i)] = [take, 4]
    assert rest == 0
    return {"passed": passed, "total": 40, "task_checks": checks}


def test_phase0_rule():
    arms = {"docs": arm(32, 7), **{n: arm(8, 1) for n in PHASE0_BLIND}}
    assert phase0_decision(arms)["go"]
    for bad in ({"docs": arm(31, 7)}, {"docs": arm(32 - 2, 6)}, {"frozen": arm(9, 1)}, {"am_seed2:B": arm(8, 2)}):
        assert not phase0_decision({**arms, **bad})["go"]


def test_verdict_rule():
    arms = {"docs": arm(36), **{n: arm(4) for n in PHASE0_BLIND}, **{n: arm(28) for n in DECIDING}}
    assert verdict(arms)["verdict"] == "pass"
    assert verdict({**arms, "am_seed2:both": arm(26, 6)})["verdict"] == "partial"
    assert verdict({**arms, "am_seed2:both": arm(15, 3)})["verdict"] == "fail"
    assert verdict({**arms, "am_seed2:A": arm(16)})["needed"]["gain"] == 28


def test_runner_refuses_without_a_matching_go():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import cross_api_eval as run

    assert set(run.PHASE0_ARMS) | {"frozen"} == set(PHASE0_BLIND)
    assert set(DECIDING) <= set(run.PHASE1_ARMS)
    go = {"go": True, "tasks_sha256": "t", "phase0_summary_sha256": "s"}
    phase0 = {"tasks_sha256": "t", "finished": True}
    run.check_go(go, phase0, "s", "t")
    for decision, summary, sha, tasks in (
        ({**go, "go": False}, phase0, "s", "t"), (go, phase0, "other", "t"),
        (go, phase0, "s", "edited"), (go, {**phase0, "finished": False}, "s", "t"),
    ):
        with pytest.raises(SystemExit):
            run.check_go(decision, summary, sha, tasks)
