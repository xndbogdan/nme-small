"""Opt-in extra stage-A dev tasks (``make_repo_api_extra_dev``).

The extra tasks must leave the suite alone: same task ids, same task text,
same fingerprint.  Each one has to be a sound real-pytest task (reference
passes, stub fails, the same verdict under every hash seed) whose hidden
checks catch the over-copied solutions it was written for.
"""

from __future__ import annotations

import hashlib
import re

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    REPO_API_FAMILIES,
    REPO_ROOT,
    api_excerpt,
    hidden_test_names,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    suite_fingerprint,
    verify_repo_api_solution,
)
from nme.practice_tasks import normalize_solution, solution_similarity

# Captured from commit b20e555, before the extra dev tasks existed.
SUITE_TASK_IDS = [
    "dev_adapter_store_004_2821ffec",
    "dev_adapter_store_005_f47cac29",
    "dev_episode_log_004_3cae0e0f",
    "dev_episode_log_005_cbf3b43b",
    "locked_adapter_store_007_a4db6bee",
    "locked_adapter_store_008_a50ec483",
    "locked_adapter_store_009_0784f544",
    "locked_episode_log_007_7469d2ca",
    "locked_episode_log_008_c344c619",
    "locked_episode_log_009_58ffe737",
    "probation_adapter_store_006_0a4f88cb",
    "probation_episode_log_006_2794d16e",
    "train_adapter_store_000_4b123cec",
    "train_adapter_store_001_594ff684",
    "train_adapter_store_002_4ffbc9aa",
    "train_adapter_store_003_55083c41",
    "train_episode_log_000_aab135a5",
    "train_episode_log_001_a7ba312e",
    "train_episode_log_002_dc6ac273",
    "train_episode_log_003_725db92b",
]
# sha256 over (task_id, split, stage, function name, description, stub/buggy
# code, reference, visible tests, hidden tests) of every task of a split, and
# over the API source excerpt of each stage -- same commit.  A deliberate
# change to the suite has to update these on purpose.
SUITE_CONTENT_SHA256 = {
    "train": "d44603af99b789cd7b794e4f7850a35a41d8d8311f5840603e8227ef42fa6540",
    "dev": "e5767b91ac9f54332f2c029b1a9e684e6b8995cc3d4824057536e7fbfe5a52f7",
    "probation": "831791132fb7839bf1929dcc231a3ee3e69501eaebb6ed41890c13a21d577578",
    "locked": "c1ba6df9ca8017be910b19784c61340a721744619b18babc0c7ff0122e12241d",
}
API_EXCERPT_SHA256 = [
    "23558a4c0a1d664caa2d3f30b26fc0e1345b20fa074dbc9c53cb9fab4695c2b9",
    "44ea33d92a6d0aaaaa96d13e8f7acb3d418235b69c60aa21c52850a13a66c3c4",
]

EXTRA_FUNCTIONS = [
    "verified_count_by_source",
    "unverified_episode_ids",
    "verified_stage_span",
    "task_ids_with_unverified",
]
SEEDS = ((0,), (1,), (2,))


def _content_sha256(tasks) -> str:
    h = hashlib.sha256()
    for t in tasks:
        for part in (
            t.task_id, t.split, str(t.stage), t.function_name, t.description,
            t.buggy_code, t.reference_code, t.visible_tests, t.hidden_tests,
        ):
            h.update(part.encode())
            h.update(b"\x00")
    return h.hexdigest()


@pytest.fixture(scope="module")
def suite():
    return make_repo_api_suite()


@pytest.fixture(scope="module")
def extra():
    return make_repo_api_extra_dev()


def test_suite_ids_content_and_fingerprint_are_unchanged(suite) -> None:
    assert sorted(t.task_id for tasks in suite.values() for t in tasks) == SUITE_TASK_IDS
    assert {split: _content_sha256(tasks) for split, tasks in suite.items()} == SUITE_CONTENT_SHA256
    assert [
        hashlib.sha256(api_excerpt(stage).encode()).hexdigest() for stage in (0, 1)
    ] == API_EXCERPT_SHA256
    # ``api_sha256`` hashes the whole of nme/idle_sleep.py, so it follows every
    # edit to that file (the runner lives there too); the excerpts the prompts
    # are built from are pinned above instead.
    file_sha = hashlib.sha256((REPO_ROOT / "nme" / "idle_sleep.py").read_bytes()).hexdigest()
    assert suite_fingerprint(suite) == {
        "n_train": 8,
        "n_dev": 4,
        "n_probation": 2,
        "n_locked": 6,
        "stages": [
            {"stage": 0, "family": "episode_log", "api_source": "nme/idle_sleep.py",
             "api_sha256": file_sha},
            {"stage": 1, "family": "adapter_store", "api_source": "nme/idle_sleep.py",
             "api_sha256": file_sha},
        ],
        "source_commit": "4756d21",
        "locked_hidden_checks": 24,
    }


def test_extra_dev_tasks_have_the_dev_task_shape(suite, extra) -> None:
    assert sorted(extra) == list(range(len(REPO_API_FAMILIES)))
    assert [t.function_name for t in extra[0]] == EXTRA_FUNCTIONS
    assert extra[1] == []
    suite_tasks = [t for tasks in suite.values() for t in tasks]
    assert not {t.task_id for t in extra[0]} & {t.task_id for t in suite_tasks}
    assert not {t.function_name for t in extra[0]} & {t.function_name for t in suite_tasks}
    suite_dev = [t for t in suite["dev"] if t.stage == 0]
    stub_line = suite_dev[0].buggy_code.strip().splitlines()[-1]
    assert "NotImplementedError" in stub_line
    for idx, task in enumerate(extra[0]):
        digest = hashlib.sha1(
            f"dev:episode_log:{idx}:{task.function_name}".encode()
        ).hexdigest()[:8]
        assert task.task_id == f"devx_episode_log_{idx:03d}_{digest}"
        assert not task.task_id.startswith("dev_")
        assert (task.split, task.stage, task.family) == ("dev", 0, "episode_log")
        assert task.api_excerpt == "" and task.visible_tests == ""
        assert task.description.endswith("Use the repo's episode-log API.")
        # The attribute name is the API fact under test; a description that
        # spells it out (as verified_fraction's does) is solved without it.
        assert "property" not in task.description and "verifier_pass" not in task.description
        # same stub as the suite dev tasks: imports, signature, one raise
        assert task.buggy_code.strip().splitlines()[-1] == stub_line
        assert task.buggy_code.startswith(suite_dev[0].buggy_code.split("def ", 1)[0])
        names = hidden_test_names(task.hidden_tests)
        assert len(names) == 4 and all(n.startswith("test_hidden_") for n in names)
        # every task has a missing-log case and one unverifiable episode
        assert "missing.jsonl" in task.hidden_tests
        assert re.search(r'_raw_ep\([^)]*verifier_pass=True, prompt=""\)', task.hidden_tests)
        # the held-out prompt shows the description and the stub, nothing else
        msg = task.user_message()
        assert task.description in msg and "NotImplementedError" in msg
        assert "Repository API you must use" not in msg and "Visible tests" not in msg
        assert "def test_" not in msg and "class SleepEpisode" not in msg


def test_extra_dev_tasks_are_not_near_duplicates_of_suite_tasks(suite, extra) -> None:
    # 0.9 is the default --practice-leak-threshold for "same solution".
    refs = [
        (t.function_name, normalize_solution(t.reference_code, t.function_name))
        for tasks in suite.values() for t in tasks
    ]
    for task in extra[0]:
        norm = normalize_solution(task.reference_code, task.function_name)
        best = max((solution_similarity(norm, other), name) for name, other in refs)
        assert best[0] < 0.9, (task.function_name, best)
    norms = [normalize_solution(t.reference_code, t.function_name) for t in extra[0]]
    for i, a in enumerate(norms):
        for b in norms[i + 1:]:
            assert solution_similarity(a, b) < 0.9


@pytest.mark.parametrize("function_name", EXTRA_FUNCTIONS)
def test_extra_dev_reference_passes_stub_fails_under_every_hash_seed(extra, function_name) -> None:
    (task,) = [t for t in extra[0] if t.function_name == function_name]
    verdicts = []
    for seeds in SEEDS:
        verifier = RealPytestVerifier(timeout=20.0, hash_seeds=seeds)
        ref = verify_repo_api_solution(task.reference_code, task, hidden=True, verifier=verifier)
        assert ref.passed, (function_name, seeds, ref.output[-600:])
        assert ref.tests_passed == ref.tests_total == 4
        stub = verify_repo_api_solution(task.buggy_code, task, hidden=True, verifier=verifier)
        assert not stub.passed and stub.tests_passed == 0 and stub.tests_total == 4
        verdicts.append((ref.passed, ref.outcomes, stub.passed, stub.outcomes))
    assert verdicts[0] == verdicts[1] == verdicts[2]


# Plausible wrong solutions of an adapter that learned the API but over-copies
# a training idiom: (reference text, replacement, a hidden test that must fail).
_OVER_COPIED = {
    "verified_count_by_source": [
        ("counts[ep.source] = counts.get(ep.source, 0) + 1",
         "key = str(int(ep.source))\n            counts[key] = counts.get(key, 0) + 1",
         "test_hidden_counts_verified_episodes_per_named_source"),
        ("if ep.verified:", "if ep.verifier_pass:",
         "test_hidden_unverifiable_episode_is_not_counted"),
    ],
    "unverified_episode_ids": [
        ("[ep.episode_id for", "[str(int(ep.episode_id)) for",
         "test_hidden_ids_keep_file_order"),
        ("not ep.verified", "not ep.verifier_pass",
         "test_hidden_unverifiable_episode_is_included"),
        ("return [ep.episode_id for ep in read_episodes(episodes_path) if not ep.verified]",
         "return sorted(ep.episode_id for ep in read_episodes(episodes_path) if not ep.verified)",
         "test_hidden_ids_keep_file_order"),
    ],
    "verified_stage_span": [
        ("[int(ep.stage) for", "[str(int(ep.stage)) for",
         "test_hidden_stages_are_compared_and_returned_as_ints"),
        ("if ep.verified]", "if ep.verifier_pass]",
         "test_hidden_unverifiable_episode_does_not_count"),
    ],
    "task_ids_with_unverified": [
        ("{ep.task_id for", "{str(int(ep.task_id)) for",
         "test_hidden_task_ids_are_sorted_and_distinct"),
        ("not ep.verified", "not ep.verifier_pass",
         "test_hidden_unverifiable_episode_counts_as_unverified"),
        ("return sorted({ep.task_id for ep in read_episodes(episodes_path) if not ep.verified})",
         "return list(dict.fromkeys(ep.task_id for ep in read_episodes(episodes_path) if not ep.verified))",
         "test_hidden_task_ids_are_sorted_and_distinct"),
    ],
}


@pytest.mark.parametrize("function_name", EXTRA_FUNCTIONS)
def test_extra_dev_hidden_tests_catch_over_copied_solutions(extra, function_name) -> None:
    (task,) = [t for t in extra[0] if t.function_name == function_name]
    verifier = RealPytestVerifier(timeout=20.0, hash_seeds=(0,))
    for old, new, must_fail in _OVER_COPIED[function_name]:
        assert old in task.reference_code, (function_name, old)
        wrong = task.reference_code.replace(old, new)
        res = verify_repo_api_solution(wrong, task, hidden=True, verifier=verifier)
        outcomes = dict(res.outcomes)
        assert not res.passed and res.tests_total == 4, (function_name, new)
        assert outcomes[must_fail] is False, (function_name, new, outcomes)
        # graded, not all-or-nothing: the missing-log check still passes
        assert 0 < res.tests_passed < 4, (function_name, new, outcomes)
