"""CPU tests for the pytest-verified practice-task generator (real pytest runs)."""

from __future__ import annotations

import re

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    api_excerpt,
    build_repo_api_sleep_prompt,
    make_repo_api_suite,
)
from nme.practice_tasks import (
    PRACTICE_OUTCOMES,
    PRACTICE_PROMPT_MARKER,
    PracticeCandidate,
    api_member_kinds,
    api_member_kinds_from_source,
    api_surface,
    api_surface_from_source,
    build_practice_request_prompt,
    check_practice_candidate,
    format_practice_exercise,
    generate_practice_tasks,
    heldout_behaviour_score,
    heldout_tasks_of,
    member_usage_counts,
    normalize_solution,
    order_members_by_usage,
    parse_practice_reply,
    practice_episode,
    practice_red_stub,
    practice_sleep_pair,
    practice_stub,
    solution_similarity,
    solution_uses_member,
    trim_test_functions,
)

_IMPORTS = (
    "from pathlib import Path\n"
    "from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, read_episodes\n\n\n"
)
_TEST_HELPER = '''from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff


def _add(path, eid, before="x = 0\\n", after="x = 1\\n", source="local_use", passed=3):
    return append_episode(path, SleepEpisode(
        episode_id=eid, task_id="t", stage=0, prompt="P", completion="C",
        diff=make_patch_diff(before, after), verifier_pass=True,
        verifier_tests_passed=passed, verifier_tests_total=3, source=source,
    ))
'''

GOOD_DIFF = format_practice_exercise(
    "longest_diff_episode",
    "Return the episode_id of the episode with the longest diff text in the log, or None for an empty log.",
    _IMPORTS + '''def longest_diff_episode(episodes_path):
    best = None
    for ep in read_episodes(episodes_path):
        if best is None or len(ep.diff) > len(best.diff):
            best = ep
    return None if best is None else best.episode_id
''',
    _TEST_HELPER + '''from solution import longest_diff_episode


def test_empty_log_is_none(tmp_path):
    assert longest_diff_episode(tmp_path / "missing.jsonl") is None


def test_picks_longest_diff(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "short")
    _add(path, "long", before="a = 0\\nb = 0\\n", after="a = 1\\nb = 2\\nc = 3\\n")
    assert longest_diff_episode(path) == "long"


def test_first_wins_on_tie(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    _add(path, "e2")
    assert longest_diff_episode(path) == "e1"
''',
)

GOOD_TO_DICT = format_practice_exercise(
    "episode_field_values",
    "Return the list of values of one named field, read from each episode's to_dict() record, in file order.",
    _IMPORTS + '''def episode_field_values(episodes_path, field_name):
    return [ep.to_dict()[field_name] for ep in read_episodes(episodes_path)]
''',
    _TEST_HELPER + '''from solution import episode_field_values


def test_missing_log_is_empty(tmp_path):
    assert episode_field_values(tmp_path / "missing.jsonl", "source") == []


def test_reads_sources_in_order(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1", source="nightly")
    _add(path, "e2", source="manual")
    assert episode_field_values(path, "source") == ["nightly", "manual"]
    assert episode_field_values(path, "episode_id") == ["e1", "e2"]
''',
)

# Same body as GOOD_TO_DICT under another function name -> duplicate.
DUPLICATE_OF_TO_DICT = GOOD_TO_DICT.replace("episode_field_values", "field_values_from_log")

WRONG_REFERENCE = format_practice_exercise(
    "count_by_source",
    "Count the episodes in the log per source label.",
    _IMPORTS + '''def count_by_source(episodes_path):
    counts = {}
    for ep in read_episodes(episodes_path):
        counts[ep.source] = counts.get(ep.source, 0) + 2
    return counts
''',
    _TEST_HELPER + '''from solution import count_by_source


def test_empty(tmp_path):
    assert count_by_source(tmp_path / "missing.jsonl") == {}


def test_counts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1", source="a")
    _add(path, "e2", source="a")
    _add(path, "e3", source="b")
    assert count_by_source(path) == {"a": 2, "b": 1}
''',
)

STUB_PASSES = format_practice_exercise(
    "newest_created_at",
    "Return the largest created_at timestamp in the log, or 0.0 for an empty log.",
    _IMPORTS + '''def newest_created_at(episodes_path):
    return max((ep.created_at for ep in read_episodes(episodes_path)), default=0.0)
''',
    '''from solution import newest_created_at


def test_is_callable():
    assert callable(newest_created_at)


def test_has_name():
    assert newest_created_at.__name__ == "newest_created_at"
''',
)

LEAK_NAME = format_practice_exercise(
    "first_verified_id",  # function name of a locked stage-A task
    "Return the task_id of every episode in the log.",
    _IMPORTS + '''def first_verified_id(episodes_path):
    return [ep.task_id for ep in read_episodes(episodes_path)]
''',
    _TEST_HELPER + '''from solution import first_verified_id


def test_empty(tmp_path):
    assert first_verified_id(tmp_path / "missing.jsonl") == []


def test_ids(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    assert first_verified_id(path) == ["t"]
''',
)

# Body of the locked task total_verified_tests, reformatted, commented, with a
# docstring, another function name and every parameter / local renamed.
LEAK_SIMILAR = format_practice_exercise(
    "sum_passed_tests_of_verified",
    "Sum verifier_tests_passed over the verified episodes of the log.",
    _IMPORTS + '''def sum_passed_tests_of_verified(log_file):
    """Sum the passed test counts."""
    acc = 0  # running sum
    for item in read_episodes(log_file):

        if item.verified:
            acc += int(item.verifier_tests_passed)
    return acc
''',
    _TEST_HELPER + '''from solution import sum_passed_tests_of_verified


def test_empty(tmp_path):
    assert sum_passed_tests_of_verified(tmp_path / "missing.jsonl") == 0


def test_sum(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1", passed=2)
    _add(path, "e2", passed=3)
    assert sum_passed_tests_of_verified(path) == 5
''',
)

MALFORMED = "Sure! Here is a practice exercise about SleepEpisode.metadata, it reads the log."

ONE_TEST = format_practice_exercise(
    "prompts_in_log",
    "Return the prompt of every episode in the log, in file order.",
    _IMPORTS + '''def prompts_in_log(episodes_path):
    return [ep.prompt for ep in read_episodes(episodes_path)]
''',
    _TEST_HELPER + '''from solution import prompts_in_log


def test_prompts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    assert prompts_in_log(path) == ["P"]
''',
)

MEMBER_UNUSED = format_practice_exercise(
    "completions_in_log",
    "Return the completion of every episode in the log, in file order.",
    _IMPORTS + '''def completions_in_log(episodes_path):
    return [ep.completion for ep in read_episodes(episodes_path)]
''',
    _TEST_HELPER + '''from solution import completions_in_log


def test_empty(tmp_path):
    assert completions_in_log(tmp_path / "missing.jsonl") == []


def test_completions(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    assert completions_in_log(path) == ["C"]
''',
)

# Behaves exactly like the dev task verified_fraction but is written
# differently (source similarity well below the threshold).
LEAK_BEHAVIOUR = format_practice_exercise(
    "share_verified",
    "Return the share of episodes in the log that are verified (0.0 for an empty log).",
    _IMPORTS + '''def share_verified(log_file):
    good = 0
    n = 0
    for item in read_episodes(log_file):
        n += 1
        if item.verified:
            good += 1
    return good / n if n else 0.0
''',
    _TEST_HELPER + '''from solution import share_verified


def test_empty(tmp_path):
    assert share_verified(tmp_path / "missing.jsonl") == 0.0


def test_all(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    _add(path, "e2")
    assert share_verified(path) == 1.0
''',
)

# The tests call the function at import time: on the stub pytest dies with a
# collection error instead of failing tests -> not a genuine red run.
STUB_ERROR = format_practice_exercise(
    "count_raw_passes",
    "Count the episodes in the log whose raw verifier_pass flag is set.",
    _IMPORTS + '''def count_raw_passes(episodes_path):
    return sum(1 for ep in read_episodes(episodes_path) if ep.verifier_pass)
''',
    _TEST_HELPER + '''from solution import count_raw_passes

BASELINE = count_raw_passes("/nonexistent/practice/episodes.jsonl")


def test_baseline():
    assert BASELINE == 0


def test_counts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    assert count_raw_passes(path) == 1
''',
)

CANNED = {
    "SleepEpisode.diff": (GOOD_DIFF, "accepted"),
    "SleepEpisode.source": (WRONG_REFERENCE, "reference_failed"),
    "SleepEpisode.created_at": (STUB_PASSES, "stub_passed"),
    "read_episodes": (LEAK_NAME, "leak_name"),
    "SleepEpisode.verifier_tests_passed": (LEAK_SIMILAR, "leak_similarity"),
    "SleepEpisode.metadata": (MALFORMED, "parse_error"),
    "SleepEpisode.to_dict": (GOOD_TO_DICT, "accepted"),
    "SleepEpisode.task_id": (DUPLICATE_OF_TO_DICT, "duplicate"),
    "SleepEpisode.prompt": (ONE_TEST, "too_few_tests"),
    "SleepEpisode.verifier_score": (MEMBER_UNUSED, "member_unused"),
    "SleepEpisode.verified": (LEAK_BEHAVIOUR, "leak_behaviour"),
    "SleepEpisode.verifier_pass": (STUB_ERROR, "stub_error"),
}


class CannedBackbone:
    def __init__(self, canned):
        self.canned = dict(canned)
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, do_sample=False,
                 temperature=1.0, max_length=None, seed=None, stop_on_code_block=False):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.extend(prompts)
        self.calls.append(
            {"n": len(prompts), "max_new_tokens": max_new_tokens, "batch_size": batch_size,
             "do_sample": do_sample, "temperature": temperature, "seed": seed,
             "stop_on_code_block": stop_on_code_block}
        )
        out = []
        for prompt in prompts:
            assert PRACTICE_PROMPT_MARKER in prompt
            member = re.search(r"^Target API member: (\S+)$", prompt, flags=re.M).group(1)
            out.append(self.canned[member][0])
        return out


@pytest.fixture(scope="module")
def suite():
    return make_repo_api_suite()


@pytest.fixture(scope="module")
def verifier():
    return RealPytestVerifier(timeout=30.0)


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------
def test_api_surface_on_real_excerpts() -> None:
    s0, s1 = api_surface(0), api_surface(1)
    assert "class SleepEpisode" in api_excerpt(0) and "class AdapterStore" in api_excerpt(1)
    for name in ("SleepEpisode", "SleepEpisode.verified", "SleepEpisode.diff",
                 "SleepEpisode.verifier_tests_passed", "SleepEpisode.to_dict",
                 "SleepEpisode.from_dict", "read_episodes", "append_episode",
                 "make_patch_diff", "new_episode_id"):
        assert name in s0, name
    for name in ("AdapterStore", "AdapterStore.load_processed", "AdapterStore.mark_processed",
                 "AdapterStore.set_active", "AdapterStore.active_info",
                 "AdapterStore.load_promoted_pairs", "AdapterStore.read_history"):
        assert name in s1, name
    for surface in (s0, s1):
        assert len(surface) == len(set(surface))
        assert not any(part.startswith("_") for m in surface for part in m.split("."))
    assert "AdapterStore" not in s0 and "read_episodes" not in s1
    # deterministic, source order
    assert api_surface(0) == s0
    assert s0.index("SleepEpisode") < s0.index("SleepEpisode.episode_id") < s0.index("SleepEpisode.verified")
    assert s0.index("SleepEpisode.from_dict") < s0.index("make_patch_diff") < s0.index("read_episodes")


def test_api_surface_from_source_and_member_use() -> None:
    src = (
        "from dataclasses import dataclass\n\n"
        "def _private():\n    pass\n\n"
        "def helper(x):\n    return x\n\n"
        "@dataclass\nclass Box:\n    size: int\n    _hidden: int = 0\n    KIND = 'b'\n\n"
        "    def __post_init__(self):\n        pass\n\n"
        "    @property\n    def big(self):\n        return self.size > 3\n\n"
        "    def grow(self):\n        self.size += 1\n"
    )
    assert api_surface_from_source(src) == [
        "helper", "Box", "Box.size", "Box.KIND", "Box.big", "Box.grow",
    ]
    code = "from m import Box, helper\n\ndef f(b):\n    return b.big\n"
    assert solution_uses_member(code, "Box.big")
    assert not solution_uses_member(code, "Box.grow")
    assert not solution_uses_member(code, "helper")  # imported but never used
    assert not solution_uses_member(code, "Box")
    # writing a field (constructor keyword / assignment) is not reading it
    assert not solution_uses_member("def f():\n    return Box(size=2)\n", "Box.size")
    assert not solution_uses_member("def f(b):\n    b.size = 2\n", "Box.size")
    assert solution_uses_member("def f(b):\n    b.size += 2\n    return b.size\n", "Box.size")
    assert solution_uses_member("def f():\n    return Box(size=2)\n", "Box")
    assert api_member_kinds_from_source(src) == {
        "helper": "function", "Box": "class", "Box.size": "field", "Box.KIND": "field",
        "Box.big": "property", "Box.grow": "method",
    }
    assert solution_uses_member("import m\n\ndef f(x):\n    return m.helper(x)\n", "helper")
    assert not solution_uses_member("def f(:\n", "helper")
    assert order_members_by_usage(["helper", "Box.big", "Box.grow"], [code]) == [
        "helper", "Box.grow", "Box.big",
    ]
    members = ["Box.size", "helper", "Box.big", "Box.grow"]
    assert member_usage_counts(members, [code, code]) == {
        "Box.size": 0, "helper": 0, "Box.big": 2, "Box.grow": 0,
    }
    assert order_members_by_usage(members, [code]) == ["Box.size", "helper", "Box.grow", "Box.big"]
    kinds = api_member_kinds_from_source(src)
    assert order_members_by_usage(members, [code], kinds) == [
        "helper", "Box.grow", "Box.big", "Box.size",
    ]


def test_member_usage_on_real_suite_counts_reads_not_constructor_keywords(suite) -> None:
    kinds = api_member_kinds(0)
    assert kinds["SleepEpisode.verified"] == "property" and kinds["SleepEpisode.diff"] == "field"
    assert kinds["SleepEpisode.to_dict"] == "method" and kinds["read_episodes"] == "function"
    assert api_member_kinds(1)["AdapterStore.load_processed"] == "method"
    refs = [t.reference_code for t in suite["train"] if t.stage == 0]
    usage = member_usage_counts(api_surface(0), refs)
    # log_verified_repair builds SleepEpisode(diff=..., task_id=...): that is not
    # a READ of those fields, so they stay uncovered and are targeted first.
    assert any("diff=" in ref for ref in refs)
    assert usage["SleepEpisode.diff"] == 0 and usage["SleepEpisode.task_id"] == 0
    assert usage["SleepEpisode.verifier_tests_passed"] == 0
    assert usage["SleepEpisode"] == 1 and usage["read_episodes"] == 3
    order = order_members_by_usage(api_surface(0), refs)
    assert order[0] == "SleepEpisode.task_id"
    assert order.index("SleepEpisode.diff") < 5
    assert order.index("SleepEpisode.diff") < order.index("read_episodes")
    first_callables = order_members_by_usage(api_surface(0), refs, kinds)
    assert first_callables[:2] == ["SleepEpisode.to_dict", "SleepEpisode.from_dict"]
    assert first_callables.index("read_episodes") < first_callables.index("SleepEpisode.diff")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def test_request_prompt_shows_api_and_only_train_example(suite) -> None:
    bb = CannedBackbone({})
    train0 = [t for t in suite["train"] if t.stage == 0]
    prompt = build_practice_request_prompt(
        bb, 0, "SleepEpisode.diff", example_task=train0[0], avoid_names=["a_name", "b_name"]
    )
    assert prompt.startswith("system: ")
    assert "Target API member: SleepEpisode.diff" in prompt
    assert api_excerpt(0).strip() in prompt
    assert "a_name, b_name" in prompt
    # the format example is cut to the 3 tests the rules ask for
    assert train0[0].reference_code.strip() in prompt
    assert train0[0].hidden_tests.count("def test_") > 3
    assert trim_test_functions(train0[0].hidden_tests, 3).strip() in prompt
    assert prompt.count("def test_") == 3 and "exactly 3 short" in prompt
    assert len(prompt) < len(
        build_practice_request_prompt(bb, 0, "SleepEpisode.diff", example_task=train0[0],
                                      example_max_tests=99)
    )
    assert "from solution import" in prompt and "tmp_path" in prompt
    for task in heldout_tasks_of(suite):
        assert task.function_name not in prompt
        assert task.reference_code.strip() not in prompt
    for split in ("dev", "probation", "locked"):
        with pytest.raises(ValueError):
            build_practice_request_prompt(bb, 0, "read_episodes", example_task=suite[split][0])
    # the in-prompt example is itself parsable in the requested format
    cand, reason = parse_practice_reply(
        format_practice_exercise(
            train0[0].function_name, train0[0].description,
            train0[0].reference_code, train0[0].hidden_tests,
        )
    )
    assert reason == "" and cand.function_name == train0[0].function_name
    assert cand.solution == train0[0].reference_code.strip()
    assert cand.tests == train0[0].hidden_tests.strip()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def test_parser_strict_and_tolerant_formats() -> None:
    cand, reason = parse_practice_reply(GOOD_DIFF)
    assert reason == ""
    assert cand.function_name == "longest_diff_episode"
    assert cand.spec.startswith("Return the episode_id") and "\n" not in cand.spec
    assert cand.solution.startswith("from pathlib import Path") and "def test_" not in cand.solution
    assert cand.tests.rstrip().endswith('== "e1"') and "def test_first_wins_on_tie" in cand.tests

    sol = "def add_one(x):\n    return x + 1"
    tests = "from solution import add_one\n\ndef test_a():\n    assert add_one(1) == 2"
    markdown = (
        "Here you go!\n\n**Function:** `add_one(x)`\n**Description:** Adds one\nto a number.\n\n"
        f"### Solution:\n```py\n{sol}\n```\n\n### Tests:\n```python\n{tests}\n```\nHope it helps."
    )
    cand, reason = parse_practice_reply(markdown)
    assert reason == "" and cand == PracticeCandidate("add_one", "Adds one to a number.", sol, tests)

    # no labels at all: blocks classified by content, name from the import,
    # spec from the docstring; an unclosed last fence is tolerated
    sol_doc = 'def add_one(x):\n    """Add one to x."""\n    return x + 1'
    cand, reason = parse_practice_reply(f"```python\n{tests}\n```\n```python\n{sol_doc}\n```")
    assert reason == "" and cand.function_name == "add_one" and cand.spec == "Add one to x."
    assert cand.solution == sol_doc and cand.tests == tests
    assert cand.truncated is False
    # A reply cut inside the tests block (token limit): the last test may have
    # lost its assertions, so it is dropped and the candidate is flagged.
    cut = tests + "\n\n@some.marker\ndef test_b():\n    x = add_one(2)"
    cand, reason = parse_practice_reply(f"FUNCTION: add_one\nSPEC: s\nSOLUTION:\n```python\n{sol}\n```\nTESTS:\n```python\n{cut}\n")
    assert reason == "" and cand.tests == tests and cand.truncated is True
    # cut in the middle of a statement: still salvaged (the broken test is dropped)
    cand, reason = parse_practice_reply(f"FUNCTION: add_one\nSPEC: s\nSOLUTION:\n```python\n{sol}\n```\nTESTS:\n```python\n{tests}\n\ndef test_b():\n    assert add_one(")
    assert reason == "" and cand.tests == tests and cand.truncated is True
    # the same text with the fence closed is not truncated and keeps both tests
    cand, reason = parse_practice_reply(format_practice_exercise("add_one", "s", sol, cut.replace("@some.marker\n", "")))
    assert reason == "" and cand.truncated is False and "def test_b" in cand.tests

    # inline triple backticks inside a test string do not split the block
    tricky = tests + '\n\ndef test_b():\n    assert add_one(0) == 1, "```python\\nx\\n```"'
    cand, reason = parse_practice_reply(format_practice_exercise("add_one", "s", sol, tricky))
    assert reason == "" and cand.tests == tricky


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("", "empty reply"),
        (MALFORMED, "no fenced code blocks"),
        ("FUNCTION: f\nSPEC: s\nSOLUTION:\n```python\ndef f():\n    return 1\n```", "missing tests code block"),
        ("FUNCTION: f\nSPEC: s\nTESTS:\n```python\ndef test_f():\n    pass\n```", "missing solution code block"),
        ("FUNCTION: f\nSPEC: s\nSOLUTION:\n```python\ndef f(:\n```\nTESTS:\n```python\ndef test_f():\n    pass\n```", "solution is not valid Python"),
        ("FUNCTION: f\nSPEC: s\nSOLUTION:\n```python\ndef f():\n    return 1\n```\nTESTS:\n```python\ndef test_f(:\n```", "tests are not valid Python"),
        ("FUNCTION: g\nSPEC: s\nSOLUTION:\n```python\ndef f():\n    return 1\n```\nTESTS:\n```python\ndef test_f():\n    pass\n```", "solution does not define function 'g'"),
        ("FUNCTION: test_f\nSPEC: s\nSOLUTION:\n```python\ndef test_f():\n    return 1\n```\nTESTS:\n```python\ndef test_x():\n    pass\n```", "invalid function name"),
        ("FUNCTION: f\nSOLUTION:\n```python\ndef f():\n    return 1\n```\nTESTS:\n```python\ndef test_f():\n    pass\n```", "missing spec"),
        ("SPEC: s\nSOLUTION:\n```python\ndef f():\n    return 1\ndef g():\n    return 2\n```\nTESTS:\n```python\ndef test_f():\n    pass\n```", "missing function name"),
        # truncated replies
        ("FUNCTION: f\nSPEC: s\nSOLUTION:\n```python\ndef f():\n    return 1\n```\nTESTS:\n```python\nfrom solution import f\n\ndef test_f():\n    x = f()", "reply truncated inside the tests block"),
        ("FUNCTION: f\nSPEC: s\nTESTS:\n```python\ndef test_f():\n    pass\n```\nSOLUTION:\n```python\ndef f():\n    return 1", "reply truncated inside the solution block"),
    ],
)
def test_parser_rejects_malformed_replies_with_reason(reply, expected) -> None:
    cand, reason = parse_practice_reply(reply)
    assert cand is None and reason.startswith(expected), reason


# ---------------------------------------------------------------------------
# Normalisation / similarity
# ---------------------------------------------------------------------------
def test_normalize_and_similarity(suite) -> None:
    a = "import os\n\ndef f(x):\n    '''doc'''\n    # comment\n    return  x+1\n"
    b = "from os import path\ndef g(x):\n    return x + 1\n"
    assert normalize_solution(a, "f") == normalize_solution(b, "g")
    assert normalize_solution(a, "f") != normalize_solution(b, "other")
    assert solution_similarity(normalize_solution(a, "f"), normalize_solution(b, "g")) == 1.0
    assert solution_similarity("abc", "xyz") == 0.0
    # identifiers the code binds itself are alpha-renamed; API names are kept
    c = (
        "from api import load\n\n"
        "def f(path: str, flag=False):\n"
        "    out = {}\n"
        "    for ep in load(path, strict=flag):\n"
        "        out[ep.key] = [x for x in ep.items if x]\n"
        "    return out\n"
    )
    d = c.replace("path", "log").replace("out", "acc").replace("ep", "item").replace("x", "y")
    assert d != c and "item.items" in d
    assert normalize_solution(c, "f") == normalize_solution(d, "f")
    norm = normalize_solution(c, "f")
    assert "load(v0, strict=v1)" in norm and ".key" in norm and ".items" in norm
    assert "path" not in norm and "ep" not in norm
    assert normalize_solution(c, "f", rename_locals=False) != normalize_solution(d, "f", rename_locals=False)
    # a different API call is still a different solution
    assert normalize_solution(c, "f") != normalize_solution(c.replace("ep.key", "ep.name"), "f")
    helper_a = "def _h(e):\n    return e.a\n\ndef f(p):\n    return [_h(e) for e in p]\n"
    helper_b = "def _size(z):\n    return z.a\n\ndef g(q):\n    return [_size(w) for w in q]\n"
    assert normalize_solution(helper_a, "f") == normalize_solution(helper_b, "g")
    # No existing train task trips the default 0.9 leak threshold against held-out.
    held = [normalize_solution(t.reference_code, t.function_name) for t in heldout_tasks_of(suite)]
    assert len(held) == 12
    for t in suite["train"]:
        norm = normalize_solution(t.reference_code, t.function_name)
        assert max(solution_similarity(norm, h) for h in held) < 0.9


# ---------------------------------------------------------------------------
# Generation loop with real pytest verification
# ---------------------------------------------------------------------------
def test_generate_practice_tasks_outcomes_with_real_pytest(suite, verifier) -> None:
    bb = CannedBackbone(CANNED)
    members = list(CANNED)
    heldout = heldout_tasks_of(suite)
    assert {t.split for t in heldout} == {"dev", "probation", "locked"}
    assert {t.stage for t in heldout} == {0, 1}
    tasks, report = generate_practice_tasks(
        bb, 0, verifier,
        heldout_tasks=heldout, train_tasks=suite["train"],
        max_tasks=5, attempts_per_member=1, temperature=0.7, seed=11,
        max_new_tokens=321, batch_size=3, members=members,
    )
    by_member = {row["member"]: row for row in report["candidates"]}
    assert {m: by_member[m]["outcome"] for m in members} == {m: CANNED[m][1] for m in members}
    assert report["n_candidates"] == 12 and report["n_accepted"] == 2 and report["requested"] == 5
    assert report["stopped_by"] == "attempts_exhausted"
    assert set(report["outcomes"]) == set(PRACTICE_OUTCOMES)
    assert report["outcomes"] == {
        "accepted": 2, "parse_error": 1, "reference_failed": 1, "stub_passed": 1,
        "stub_error": 1, "too_few_tests": 1, "member_unused": 1, "leak_name": 1,
        "leak_similarity": 1, "leak_behaviour": 1, "duplicate": 1,
    }
    assert report["members"] == members
    assert report["members_covered"] == ["SleepEpisode.diff", "SleepEpisode.to_dict"]
    assert len(report["members_uncovered"]) == 10
    # per-member count of training completions (seen = train references here)
    usage = report["member_usage"]
    assert set(usage) == set(api_surface(0))
    assert usage["SleepEpisode.diff"] == {"kind": "field", "seen": 0, "practice": 1}
    assert usage["SleepEpisode.to_dict"] == {"kind": "method", "seen": 0, "practice": 1}
    assert usage["read_episodes"] == {"kind": "function", "seen": 3, "practice": 2}
    assert usage["SleepEpisode.episode_id"]["practice"] == 1  # used, not targeted
    assert all("reply_chars" in row and "reply_tokens" not in row for row in report["candidates"])
    assert all(row["truncated"] is False for row in report["candidates"] if "truncated" in row)
    for key in ("generation_seconds", "verify_seconds", "wall_seconds", "peak_vram_gb"):
        assert report[key] >= 0.0
    assert report["verify_seconds"] > 0.0

    # reasons / metadata
    assert by_member["SleepEpisode.metadata"]["reason"] == "no fenced code blocks"
    assert "1/2 tests passed" in by_member["SleepEpisode.source"]["reason"]
    assert by_member["SleepEpisode.created_at"]["stub_tests_passed"] == 2
    stub_err = by_member["SleepEpisode.verifier_pass"]
    assert "not a genuine test failure (returncode 2" in stub_err["reason"]
    assert stub_err["reference_tests_passed"] == 2 and stub_err["stub_returncode"] == 2
    behaviour = by_member["SleepEpisode.verified"]
    assert behaviour["max_heldout_similarity"] < 0.8  # the source guard alone misses it
    assert behaviour["max_heldout_test_pass_fraction"] == 1.0
    assert behaviour["nearest_heldout_behaviour_task_id"].startswith("dev_episode_log")
    assert "hidden tests of held-out dev_episode_log" in behaviour["reason"]
    assert "first_verified_id" in by_member["read_episodes"]["reason"]
    leak = by_member["SleepEpisode.verifier_tests_passed"]
    assert leak["max_heldout_similarity"] == 1.0 and "equals a held-out reference" in leak["reason"]
    assert leak["nearest_heldout_task_id"].startswith("locked_episode_log")
    assert "episode_field_values" not in by_member["SleepEpisode.task_id"]["reason"]
    assert by_member["SleepEpisode.task_id"]["max_known_similarity"] == 1.0
    for row in report["candidates"]:
        if row["outcome"] != "parse_error":
            assert 0.0 <= row["max_heldout_similarity"] <= 1.0
    assert all(0.0 < a["max_heldout_similarity"] < 0.9 for a in report["accepted"])
    assert all(0.0 <= a["max_heldout_test_pass_fraction"] < 1.0 for a in report["accepted"])

    # sampling arguments reach backbone.generate; one seed per call
    assert [c["n"] for c in bb.calls] == [3, 3, 3, 3]
    assert [c["seed"] for c in bb.calls] == [11, 12, 13, 14]
    assert all(c["do_sample"] is True and c["temperature"] == 0.7 for c in bb.calls)
    assert all(c["max_new_tokens"] == 321 and c["batch_size"] == 3 for c in bb.calls)
    assert all(c["stop_on_code_block"] is False for c in bb.calls)
    # held-out tasks never reach the prompt; earlier accepted names are avoided
    for prompt in bb.prompts:
        assert api_excerpt(0).strip() in prompt
        for task in heldout:
            assert task.function_name not in prompt
    assert "longest_diff_episode" not in bb.prompts[0]
    assert "longest_diff_episode" in bb.prompts[3]

    # accepted tasks: red -> green under the real verifier
    assert [t.function_name for t in tasks] == ["longest_diff_episode", "episode_field_values"]
    first = tasks[0]
    assert first.member == "SleepEpisode.diff" and first.stage == 0 and first.family == "episode_log"
    assert first.task.split == "practice" and first.task_id.startswith("practice_episode_log_000_")
    assert first.reference_result.passed and first.reference_result.tests_total == 3
    assert not first.stub_result.passed and first.stub_result.tests_passed == 0
    assert first.stub_result.returncode == 1 and first.stub_result.tests_total == 3
    assert first.metadata["stub_raised_not_implemented"] is True
    # prompt stub: imports + real signature + the stream's raise line, nothing else
    assert first.task.buggy_code == (
        "from pathlib import Path\n"
        "from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, read_episodes\n\n\n"
        "def longest_diff_episode(episodes_path):\n"
        '    raise NotImplementedError("implement using the repository nme.idle_sleep API")'
    )

    # sleep pair: same format as the stream's context-distilled pairs
    prompt, completion = practice_sleep_pair(bb, first)
    assert prompt == build_repo_api_sleep_prompt(bb, first.task)
    assert "Required function: longest_diff_episode\n" in prompt
    assert "Function to implement:" in prompt and "NotImplementedError" in prompt
    assert "Repository API you must use" not in prompt and "class SleepEpisode" not in prompt
    assert "Visible tests" not in prompt and "def test_" not in prompt
    assert "len(ep.diff)" not in prompt
    assert completion == f"```python\n{first.reference_code.strip()}\n```"
    stream_task = suite["train"][0]
    stream_prompt = build_repo_api_sleep_prompt(bb, stream_task)
    assert prompt.split("Task:")[0] == stream_prompt.split("Task:")[0]

    ep = practice_episode(bb, first)
    assert ep.source == "practice" and ep.verified and ep.stage == 0
    assert ep.task_id == first.task_id and ep.episode_id.startswith(first.task_id + "-")
    assert (ep.prompt, ep.completion) == (prompt, completion)
    assert ep.verifier_pass is True and ep.verifier_score == 1.0
    assert ep.verifier_tests_passed == 3 and ep.verifier_tests_total == 3
    assert ep.diff.startswith("--- a/longest_diff_episode.py") and "+    best = None" in ep.diff
    assert ep.metadata["member"] == "SleepEpisode.diff"
    assert ep.metadata["max_heldout_similarity"] == first.max_heldout_similarity
    assert ep.metadata["practice"] is True and ep.metadata["context_distilled"] is True
    assert ep.metadata["stub_tests_passed"] == 0 and ep.metadata["temperature"] == 0.7
    assert 0.0 <= ep.metadata["max_heldout_test_pass_fraction"] < 1.0
    assert ep.metadata["truncated"] is False
    assert "def test_picks_longest_diff" in ep.metadata["tests"]


def test_generate_stops_at_max_tasks_and_retries_uncovered_members(suite, verifier) -> None:
    class Flaky(CannedBackbone):
        """First reply for a member is malformed, later ones are good."""

        def generate(self, prompts, **kw):
            seen = len(self.prompts)
            out = super().generate(prompts, **kw)
            return [MALFORMED if seen == 0 else o for o in out]

    bb = Flaky({"SleepEpisode.diff": (GOOD_DIFF, "accepted")})
    tasks, report = generate_practice_tasks(
        bb, 0, verifier, heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
        max_tasks=1, attempts_per_member=3, temperature=0.0, seed=5, batch_size=2,
        members=["SleepEpisode.diff"],
    )
    assert [row["outcome"] for row in report["candidates"]] == ["parse_error", "accepted"]
    assert [row["attempt"] for row in report["candidates"]] == [0, 1]
    assert len(tasks) == 1 and len(bb.calls) == 2  # third attempt not needed
    assert all(c["do_sample"] is False for c in bb.calls)  # temperature 0 -> greedy

    # max_tasks=0 never calls the model
    bb0 = CannedBackbone(CANNED)
    tasks0, report0 = generate_practice_tasks(
        bb0, 0, verifier, heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
        max_tasks=0,
    )
    assert tasks0 == [] and bb0.calls == [] and report0["n_candidates"] == 0
    # default member order: least used by the stage's train references first
    assert report0["members"][0] == "SleepEpisode.task_id"
    assert report0["stopped_by"] == "max_tasks" and report0["config"]["max_new_tokens"] == 1400
    assert report0["config"]["member_order"] == "least_used"
    assert sorted(report0["members"]) == sorted(api_surface(0))
    with pytest.raises(ValueError):
        generate_practice_tasks(
            bb0, 0, verifier, heldout_tasks=[], train_tasks=suite["dev"], max_tasks=1,
        )


def test_near_identical_to_heldout_reference_is_rejected_by_threshold(suite, verifier) -> None:
    locked = next(t for t in suite["locked"] if t.function_name == "diff_line_counts")
    # Same algorithm: renamed function and locals plus one extra harmless statement.
    solution = (
        locked.reference_code.replace("diff_line_counts", "count_diff_lines")
        .replace("counts", "result").replace("ep.", "item.").replace("for ep in", "for item in")
        .replace("    return result", "    result = dict(result)\n    return result")
    )
    assert "result = dict(result)" in solution and "item.diff" in solution
    cand = PracticeCandidate(
        "count_diff_lines", "Count added and removed diff lines per episode.", solution,
        "from solution import count_diff_lines\n\n\ndef test_a(tmp_path):\n    assert count_diff_lines(tmp_path / 'x') == {}\n\n\ndef test_b(tmp_path):\n    assert count_diff_lines(tmp_path / 'y') == {}\n",
    )
    kwargs = dict(
        stage=0, member="SleepEpisode.diff", verifier=verifier,
        heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
    )
    outcome, reason, task, info = check_practice_candidate(cand, **kwargs)
    assert outcome == "leak_similarity" and task is None
    assert 0.9 < info["max_heldout_similarity"] < 1.0
    assert info["nearest_heldout_task_id"] == locked.task_id and "exceeds 0.90" in reason
    assert "reference_tests_total" not in info  # rejected before any pytest run
    # With a looser source threshold the behavioural guard still catches it:
    # it passes every hidden test of the locked task.
    outcome, reason, task, info = check_practice_candidate(cand, leak_threshold=0.999, **kwargs)
    assert outcome == "leak_behaviour" and task is None and locked.task_id in reason
    assert info["max_heldout_test_pass_fraction"] == 1.0
    assert info["nearest_heldout_behaviour_task_id"] == locked.task_id
    assert heldout_behaviour_score(cand, heldout_tasks_of(suite), verifier) == (1.0, locked.task_id)
    # Both guards off / loosened: it is an otherwise valid exercise.
    outcome, reason, task, info = check_practice_candidate(
        cand, leak_threshold=0.999, behaviour_guard=False, **kwargs
    )
    assert outcome == "accepted" and task.max_heldout_similarity == info["max_heldout_similarity"]
    assert "max_heldout_test_pass_fraction" not in info
    # Without the held-out set there is nothing to leak.
    outcome, _reason, _task, info = check_practice_candidate(
        cand, **{**kwargs, "heldout_tasks": []}
    )
    assert outcome == "accepted" and info["max_heldout_similarity"] == 0.0
    # A copy of a train-split task is a duplicate, not a leak.
    train = suite["train"][1]
    copy = PracticeCandidate(
        "pending_ok", "Same as a train task.",
        train.reference_code.replace(train.function_name, "pending_ok"), cand.tests,
    )
    outcome, reason, _task, _info = check_practice_candidate(copy, **{**kwargs, "member": "read_episodes"})
    assert outcome == "duplicate" and train.task_id in reason


def _alpha_rename(code: str, function_name: str, new_name: str) -> str:
    """The same function written with its own identifiers (name, params, locals)."""
    import ast

    pool = ["log_file", "item", "acc", "result_map", "tally", "rec", "bucket", "val", "num", "seq"]
    tree = ast.parse(code)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    names = [a.arg for a in fn.args.args]
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id not in names:
            names.append(node.id)
    assert len(names) <= len(pool)
    mapping = dict(zip(names, pool))
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in mapping:
            node.id = mapping[node.id]
        elif isinstance(node, ast.arg) and node.arg in mapping:
            node.arg = mapping[node.arg]
    fn.name = new_name
    return ast.unparse(tree)


def test_alpha_renamed_heldout_references_are_all_rejected(suite, verifier) -> None:
    """A held-out solution re-written with other identifiers must not get in.

    (Before identifiers were alpha-normalised these scored 0.78-0.85 < 0.9 and
    all 12 were accepted.)"""
    heldout = heldout_tasks_of(suite)
    assert len(heldout) == 12
    for task in heldout:
        new_name = "practice_" + task.function_name[::-1][:6] + "_fn"
        solution = _alpha_rename(task.reference_code, task.function_name, new_name)
        raw = solution_similarity(
            normalize_solution(solution, new_name, rename_locals=False),
            normalize_solution(task.reference_code, task.function_name, rename_locals=False),
        )
        assert raw < 0.9, task.function_name  # the old metric misses every one
        cand = PracticeCandidate(
            new_name, task.description, solution,
            task.hidden_tests.replace(task.function_name, new_name),
        )
        member = next(m for m in api_surface(task.stage) if solution_uses_member(solution, m))
        outcome, reason, practice, info = check_practice_candidate(
            cand, stage=task.stage, member=member, verifier=verifier,
            heldout_tasks=heldout, train_tasks=suite["train"],
        )
        assert outcome == "leak_similarity" and practice is None, (task.function_name, outcome)
        assert info["max_heldout_similarity"] == 1.0 and "equals a held-out reference" in reason
    # ... and independently of the source guard, by behaviour (one dev task, real pytest)
    dev = suite["dev"][0]
    new_name = "practice_dev_copy"
    cand = PracticeCandidate(
        new_name, dev.description, _alpha_rename(dev.reference_code, dev.function_name, new_name),
        dev.hidden_tests.replace(dev.function_name, new_name),
    )
    member = next(m for m in api_surface(dev.stage) if solution_uses_member(cand.solution, m))
    outcome, reason, _p, info = check_practice_candidate(
        cand, stage=dev.stage, member=member, verifier=verifier, heldout_tasks=heldout,
        train_tasks=suite["train"], leak_threshold=2.0,
    )
    assert outcome == "leak_similarity"  # exact normalised match ignores the threshold
    frac, frac_id = heldout_behaviour_score(cand, heldout, verifier)
    assert (frac, frac_id) == (1.0, dev.task_id)


# ---------------------------------------------------------------------------
# Stub / red-to-green proof
# ---------------------------------------------------------------------------
_READ = "from nme.idle_sleep import read_episodes\n"
_VACUOUS_TESTS = """from solution import {fn}
from nme.idle_sleep import read_episodes


def test_a(tmp_path):
    assert read_episodes(tmp_path / "none.jsonl") == []


def test_b(tmp_path):
    assert callable({fn})


def test_c(tmp_path):
    assert 1 + 1 == 2
"""
_RAISE = '    raise NotImplementedError("implement using the repository nme.idle_sleep API")'


def _check(suite, verifier, name, solution, tests, member):
    cand = PracticeCandidate(name, "spec text.", solution, tests)
    outcome, reason, practice, info = check_practice_candidate(
        cand, stage=0, member=member, verifier=verifier,
        heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
    )
    return cand, outcome, reason, practice, info


def test_stub_is_built_from_the_ast_not_from_lines(suite, verifier) -> None:
    # (a) def line with a trailing comment: the line heuristic swallowed body
    # lines, produced a SyntaxError stub and the 0/0 "red" run was accepted.
    sol = _READ + (
        "\n\ndef count_diff_chars(episodes_path):  # total diff size\n"
        "    total = 0\n"
        "    for ep in read_episodes(episodes_path):\n"
        "        total += len(ep.diff)\n"
        "    return total\n"
    )
    cand, outcome, reason, practice, info = _check(
        suite, verifier, "count_diff_chars", sol,
        _VACUOUS_TESTS.format(fn="count_diff_chars"), "SleepEpisode.diff",
    )
    assert practice_stub(cand) == _READ + "\n\ndef count_diff_chars(episodes_path):\n" + _RAISE
    assert outcome == "stub_passed" and practice is None
    assert info["stub_tests_passed"] == info["stub_tests_total"] == 3

    # one-line def: the old stub contained the whole solution line
    sol = _READ + "\n\ndef n_episodes(episodes_path): return len(read_episodes(episodes_path))\n"
    cand, outcome, reason, practice, info = _check(
        suite, verifier, "n_episodes", sol, _VACUOUS_TESTS.format(fn="n_episodes"), "read_episodes",
    )
    assert practice_stub(cand) == _READ + "\n\ndef n_episodes(episodes_path):\n" + _RAISE
    assert "len(" not in practice_stub(cand) and "len(" not in practice_red_stub(cand)
    assert outcome == "stub_passed" and info["stub_tests_total"] == 3

    # the same one-line def with tests that really call it is a valid exercise
    real_tests = (
        "from solution import n_episodes\n\n\n"
        "def test_missing(tmp_path):\n    assert n_episodes(tmp_path / 'm.jsonl') == 0\n\n\n"
        "def test_type(tmp_path):\n    assert isinstance(n_episodes(tmp_path / 'm.jsonl'), int)\n"
    )
    cand, outcome, reason, practice, info = _check(
        suite, verifier, "n_episodes", sol, real_tests, "read_episodes",
    )
    assert outcome == "accepted", reason
    assert practice.task.buggy_code == practice_stub(cand)
    assert info["stub_returncode"] == 1 and info["stub_tests_passed"] == 0
    assert info["stub_raised_not_implemented"] is True

    # decorators, defaults, annotations and multi-line signatures survive
    fancy = PracticeCandidate(
        "pick", "s",
        "import functools\nfrom nme.idle_sleep import (\n    read_episodes,\n)\n\nLIMIT = 3\n\n\n"
        "@functools.lru_cache(maxsize=None)\n"
        "def pick(\n    episodes_path,\n    *,\n    limit: int = LIMIT,  # how many\n) -> list:\n"
        '    """Doc."""\n    return read_episodes(episodes_path)[:limit]\n',
        "",
    )
    assert practice_stub(fancy) == (
        "import functools\nfrom nme.idle_sleep import read_episodes\n\n\n"
        "@functools.lru_cache(maxsize=None)\n"
        "def pick(episodes_path, *, limit: int=LIMIT) -> list:\n" + _RAISE
    )
    assert "LIMIT = 3" in practice_red_stub(fancy) and "[:limit]" not in practice_red_stub(fancy)
    with pytest.raises(ValueError):
        practice_stub(PracticeCandidate("missing", "s", "def other():\n    return 1\n", ""))


def test_red_run_must_be_a_genuine_test_failure(suite, verifier) -> None:
    # (b) the target is broken (_size is undefined) and never called; the tests
    # only exercise a second function.  The old stub dropped that function, the
    # stub run died with an ImportError and that counted as "red".
    sol = _READ + (
        "\n\ndef diff_sizes(episodes_path):\n"
        "    return [_size(ep) for ep in read_episodes(episodes_path)]\n\n\n"
        "def size_of(ep):\n    return len(ep.diff)\n"
    )
    tests = (
        "from solution import diff_sizes, size_of\n\n\nclass E:\n    diff = 'abc'\n\n\n"
        "def test_a(tmp_path):\n    assert size_of(E()) == 3\n\n\n"
        "def test_b(tmp_path):\n    assert size_of(E()) != 4\n"
    )
    cand, outcome, reason, practice, info = _check(
        suite, verifier, "diff_sizes", sol, tests, "SleepEpisode.diff"
    )
    assert "def size_of(ep):" in practice_red_stub(cand)  # helpers stay in the red run
    assert "def size_of" not in practice_stub(cand)       # ... but not in the prompt
    assert outcome == "stub_passed" and practice is None
    assert info["stub_tests_passed"] == info["stub_tests_total"] == 2


def test_helper_before_target_keeps_signature_and_imports_in_sleep_prompt(suite, verifier) -> None:
    sol = _READ + (
        "\n\ndef _size(ep):\n    return len(ep.diff)\n\n\n"
        "def diff_sizes2(episodes_path, min_size=0):\n"
        "    return [_size(ep) for ep in read_episodes(episodes_path) if _size(ep) >= min_size]\n"
    )
    tests = (
        "from solution import diff_sizes2\n\n\n"
        "def test_a(tmp_path):\n    assert diff_sizes2(tmp_path / 'x.jsonl') == []\n\n\n"
        "def test_b(tmp_path):\n    assert diff_sizes2(tmp_path / 'x.jsonl', min_size=3) == []\n"
    )
    cand, outcome, reason, practice, info = _check(
        suite, verifier, "diff_sizes2", sol, tests, "SleepEpisode.diff"
    )
    assert outcome == "accepted", reason
    expected_stub = _READ + "\n\ndef diff_sizes2(episodes_path, min_size=0):\n" + _RAISE
    assert practice.task.buggy_code == expected_stub
    bb = CannedBackbone({})
    prompt, completion = practice_sleep_pair(bb, practice)
    assert prompt.endswith("Function to implement:\n```python\n" + expected_stub + "\n```")
    assert "*args" not in prompt and "def _size" not in prompt and "ep.diff" not in prompt
    assert "def _size(ep):" in completion  # the helper is part of the answer
    # same stub shape as a stream pair of a train task: imports, signature, raise
    stream_prompt = build_repo_api_sleep_prompt(bb, suite["train"][0])
    stream_stub = stream_prompt.split("Function to implement:\n```python\n", 1)[1]
    assert stream_stub.startswith("from ") and stream_stub.rstrip("`\n").endswith(_RAISE.strip())
    assert prompt.rstrip("`\n").endswith(_RAISE.strip())


# ---------------------------------------------------------------------------
# Cost caps, truncation bookkeeping, format example
# ---------------------------------------------------------------------------
def test_sample_and_time_caps_and_reply_token_accounting(suite, verifier) -> None:
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

    class Malformed(CannedBackbone):
        tokenizer = Tok()

        def generate(self, prompts, **kw):
            self.calls.append(kw)
            return ["one two three"] * len(prompts)

    common = dict(heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"])
    bb = Malformed({})
    tasks, report = generate_practice_tasks(
        bb, 0, verifier, max_tasks=4, attempts_per_member=2, batch_size=2, max_samples=5,
        max_new_tokens=3, **common,
    )
    assert tasks == [] and report["n_candidates"] == 5 and report["stopped_by"] == "max_samples"
    assert len(bb.calls) == 3 and report["config"]["max_samples"] == 5
    assert all(r["reply_tokens"] == 3 and r["hit_token_limit"] is True for r in report["candidates"])
    assert all(r["reply_chars"] == 13 for r in report["candidates"])
    # without the cap: len(members) * attempts_per_member samples
    bb = Malformed({})
    _tasks, report = generate_practice_tasks(
        bb, 1, verifier, max_tasks=4, attempts_per_member=2, batch_size=4, **common,
    )
    assert report["n_candidates"] == 2 * len(api_surface(1))
    assert report["stopped_by"] == "attempts_exhausted" and report["config"]["max_samples"] is None
    assert all(r["hit_token_limit"] is False for r in report["candidates"])
    # wall-time cap is checked before every generate call
    bb = Malformed({})
    _tasks, report = generate_practice_tasks(
        bb, 0, verifier, max_tasks=4, max_seconds=1e-9, **common,
    )
    assert bb.calls == [] and report["stopped_by"] == "max_seconds"
    assert report["config"]["max_seconds"] == 1e-9
    with pytest.raises(ValueError):
        generate_practice_tasks(bb, 0, verifier, max_tasks=1, member_order="nope", **common)


def test_truncated_reply_is_flagged_and_its_cut_test_is_dropped(suite, verifier) -> None:
    # GOOD_DIFF cut inside its last test (no closing fence): the last test is
    # dropped, the remaining two still prove red -> green.
    cut = GOOD_DIFF[: GOOD_DIFF.index('    _add(path, "e2")\n    assert longest_diff_episode(path) == "e1"')]
    assert cut.rstrip().endswith('_add(path, "e1")') and not cut.rstrip().endswith("```")
    bb = CannedBackbone({"SleepEpisode.diff": (cut, "accepted")})
    tasks, report = generate_practice_tasks(
        bb, 0, verifier, heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
        max_tasks=1, attempts_per_member=1, members=["SleepEpisode.diff"],
    )
    row = report["candidates"][0]
    assert row["outcome"] == "accepted" and row["truncated"] is True
    assert row["reference_tests_total"] == 2  # not 3: the cut test does not count
    assert "test_first_wins_on_tie" not in tasks[0].hidden_tests
    assert report["accepted"][0]["truncated"] is True
    assert practice_episode(bb, tasks[0]).metadata["truncated"] is True
    assert report["config"]["explicit_members"] is True
    assert report["config"]["member_order"] == "explicit"


def test_format_example_is_trimmed_shortest_and_still_valid(suite, verifier) -> None:
    for stage in (0, 1):
        train = [t for t in suite["train"] if t.stage == stage]
        bb = CannedBackbone({})
        _tasks, report = generate_practice_tasks(
            bb, stage, verifier, heldout_tasks=heldout_tasks_of(suite),
            train_tasks=suite["train"], max_tasks=0,
        )
        example = next(t for t in train if t.task_id == report["config"]["format_example_task_id"])
        sizes = {
            t.task_id: len(format_practice_exercise(
                t.function_name, t.description, t.reference_code,
                trim_test_functions(t.hidden_tests, 3)))
            for t in train
        }
        assert sizes[example.task_id] == min(sizes.values())
        trimmed = trim_test_functions(example.hidden_tests, 3)
        assert trimmed.count("def test_") == 3 < example.hidden_tests.count("def test_")
        # the trimmed example is a working exercise in the requested format
        cand, reason = parse_practice_reply(
            format_practice_exercise(example.function_name, example.description,
                                     example.reference_code, trimmed)
        )
        assert reason == "" and cand.truncated is False
        res = verifier.verify(cand.solution, cand.tests)
        assert res.passed and res.tests_total == 3
    assert trim_test_functions("def test_a():\n    pass\n", 3) == "def test_a():\n    pass\n"
    assert trim_test_functions("def test_(:\n", 3) == "def test_(:\n"
    kept = trim_test_functions(
        "import x\n\n\ndef _h():\n    pass\n\n\ndef test_a():\n    pass\n\n\n"
        "@x.mark\ndef test_b():\n    pass\n\n\ndef _late():\n    pass\n", 1,
    )
    assert kept == "import x\n\n\ndef _h():\n    pass\n\n\ndef test_a():\n    pass\n\n\ndef _late():\n    pass\n"


def test_greedy_member_order_follows_accepted_practice_solutions(suite, verifier) -> None:
    """After an exercise is accepted, every member its solution reads moves back."""
    canned = {m: (MALFORMED, "parse_error") for m in api_surface(0)}
    # targets SleepEpisode.task_id but also reads .prompt and .completion
    reply = format_practice_exercise(
        "task_prompt_completion_rows",
        "Return one (task_id, prompt, completion) tuple per episode in the log, in file order.",
        _IMPORTS + '''def task_prompt_completion_rows(episodes_path):
    return [(ep.task_id, ep.prompt, ep.completion) for ep in read_episodes(episodes_path)]
''',
        _TEST_HELPER + '''from solution import task_prompt_completion_rows


def test_empty(tmp_path):
    assert task_prompt_completion_rows(tmp_path / "missing.jsonl") == []


def test_rows(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _add(path, "e1")
    assert task_prompt_completion_rows(path) == [("t", "P", "C")]
''',
    )
    canned["SleepEpisode.task_id"] = (reply, "accepted")
    bb = CannedBackbone(canned)
    tasks, report = generate_practice_tasks(
        bb, 0, verifier, heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
        max_tasks=2, attempts_per_member=1, batch_size=1, max_samples=3,
    )
    targeted = [row["member"] for row in report["candidates"]]
    # static order would be task_id, prompt, completion; prompt and completion
    # are now covered by the accepted exercise, so diff comes next.
    assert report["members"][:4] == [
        "SleepEpisode.task_id", "SleepEpisode.prompt", "SleepEpisode.completion", "SleepEpisode.diff",
    ]
    assert targeted == ["SleepEpisode.task_id", "SleepEpisode.diff", "SleepEpisode.verifier_pass"]
    assert report["member_usage"]["SleepEpisode.prompt"] == {"kind": "field", "seen": 0, "practice": 1}
    assert report["stopped_by"] == "max_samples" and len(tasks) == 1
    # callables_first: methods / functions / properties before plain fields
    bb = CannedBackbone(canned)
    _tasks, report = generate_practice_tasks(
        bb, 0, verifier, heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
        max_tasks=2, attempts_per_member=1, batch_size=1, max_samples=2,
        member_order="callables_first",
    )
    assert [row["member"] for row in report["candidates"]] == [
        "SleepEpisode.to_dict", "SleepEpisode.from_dict",
    ]
    assert report["config"]["member_order"] == "callables_first"


def test_repair_missing_imports_adds_only_unambiguous_names() -> None:
    from nme.practice_tasks import repair_missing_imports

    code = (
        '"""doc."""\n'
        "from __future__ import annotations\n"
        "def count(path: Path, since: float) -> int:\n"
        "    eps = [e for e in read_episodes(path) if e.verified]\n"
        "    return len(eps) + int(time.time() > since) + mystery(1)\n"
    )
    fixed, added = repair_missing_imports(code)
    assert added == ["from pathlib import Path", "from nme.idle_sleep import read_episodes", "import time"] or sorted(added) == sorted(
        ["from pathlib import Path", "from nme.idle_sleep import read_episodes", "import time"]
    )
    lines = fixed.split("\n")
    # Inserted after the docstring and the __future__ import; unknown names are left alone.
    assert lines[0] == '"""doc."""' and lines[1] == "from __future__ import annotations"
    assert set(lines[2:5]) == set(added) and "mystery" not in "\n".join(added)
    compile(fixed, "<fixed>", "exec")
    # Already-bound names and local variables are not touched.
    ok = "from pathlib import Path\nimport time\ndef f(p):\n    json = 1\n    return Path(p), time.time(), json\n"
    assert repair_missing_imports(ok) == (ok, [])
    # A bare ``time`` name (not ``time.x``) is not assumed to be the module.
    assert repair_missing_imports("def f():\n    return time\n")[1] == []
    # Tests get the solution import; datetime module vs class is told apart.
    tests, added = repair_missing_imports(
        "def test_a(tmp_path):\n    assert my_fn(tmp_path) == datetime.datetime(2020, 1, 1)\n",
        extra_from={"my_fn": "solution"},
    )
    assert sorted(added) == ["from solution import my_fn", "import datetime"]
    assert repair_missing_imports("x = datetime.now()\n")[1] == ["from datetime import datetime"]
    assert repair_missing_imports("def broken(:\n")[1] == []


def test_variation_mode_asks_for_a_variation_of_each_solved_stream_exercise(suite, verifier) -> None:
    train0 = [t for t in suite["train"] if t.stage == 0]
    solved = [(train0[1], "SOLVED_CODE_ONE = 1\n" + train0[1].reference_code),
              (train0[2], "SOLVED_CODE_TWO = 2\n" + train0[2].reference_code)]
    common = dict(heldout_tasks=heldout_tasks_of(suite), train_tasks=suite["train"],
                  attempts_per_member=1, batch_size=2,
                  members=["SleepEpisode.diff", "SleepEpisode.to_dict", "SleepEpisode.prompt"])
    canned = {"SleepEpisode.diff": (GOOD_DIFF, "accepted"),
              "SleepEpisode.to_dict": (GOOD_TO_DICT, "accepted"),
              "SleepEpisode.prompt": ("garbage", "parse_error")}

    # Default (member) mode: the fixed format example, no variation wording.
    bb0 = CannedBackbone(canned)
    _t, report0 = generate_practice_tasks(bb0, 0, verifier, max_tasks=3, **common)
    assert report0["config"]["mode"] == "member"
    assert report0["config"]["solved_example_task_ids"] == []
    assert report0["config"]["format_example_task_id"] is not None
    assert all("VARIATION of the solved exercise" not in p for p in bb0.prompts)
    assert all("Format example (an existing exercise" in p for p in bb0.prompts)
    assert all("solved_example_task_id" not in row for row in report0["candidates"])

    bb = CannedBackbone(canned)
    tasks, report = generate_practice_tasks(
        bb, 0, verifier, max_tasks=3, solved_examples=solved, **common
    )
    assert report["config"]["mode"] == "variation"
    assert report["config"]["solved_example_task_ids"] == [train0[1].task_id, train0[2].task_id]
    assert report["config"]["format_example_task_id"] is None
    assert len(bb.prompts) == 3 and len(tasks) == 2
    # Candidate k varies solved example k (round-robin), and the prompt shows
    # the model's own solution with the task's VISIBLE tests only.
    used = [row["solved_example_task_id"] for row in report["candidates"]]
    assert used == [train0[1].task_id, train0[2].task_id, train0[1].task_id]
    for prompt, (task, code) in zip(bb.prompts, [solved[0], solved[1], solved[0]]):
        assert "VARIATION of the solved exercise" in prompt
        assert "Solved exercise (invent a DIFFERENT one in this style):" in prompt
        assert "Format example (an existing exercise" not in prompt
        assert code.strip() in prompt and f"FUNCTION: {task.function_name}" in prompt
        visible = set(re.findall(r"def (test_\w+)", task.visible_tests))
        hidden_only = set(re.findall(r"def (test_\w+)", task.hidden_tests)) - visible
        assert visible and hidden_only
        assert all(f"def {name}(" in prompt for name in visible)
        assert not any(f"def {name}(" in prompt for name in hidden_only)
        assert "same helper functions the solved exercise's" in prompt
    # Acceptance checks are the same as in member mode.
    assert [r["outcome"] for r in report["candidates"]] == [
        r["outcome"] for r in report0["candidates"]
    ]

    # Only train tasks of the same stage can be solved examples.
    dev0 = [t for t in suite["dev"] if t.stage == 0][0]
    train1 = [t for t in suite["train"] if t.stage == 1][0]
    for bad in (dev0, train1):
        with pytest.raises(ValueError, match="solved_examples"):
            generate_practice_tasks(
                CannedBackbone(canned), 0, verifier, max_tasks=1,
                solved_examples=[(bad, bad.reference_code)], **common,
            )
