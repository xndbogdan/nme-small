"""Tasks that need both repo APIs in one function (v0.6), with the decision rules.

Each task needs the episode log (stage A) and the adapter store (stage B), and
so does each of its hidden checks: with either API unknown, every check fails.
There are two task sets; the text below is about set 1 (set 2 has its own note).
Unlike the suite's held-out stubs, these show no import line.  The frozen 7B
guesses much of the episode-log API from ``read_episodes`` and its neighbours
there, which would let a stage-B cartridge pass on guesses.

Evaluation only: nothing here is a training task, and the suite and its
fingerprint are untouched.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import replace
from typing import Any, Mapping

from nme.hybrid_repo_api import _EP_HELPER, RepoApiTask, api_excerpt

FAMILY = "cross_api"
# Not a suite stage: no router or cartridge may match it.
CROSS_STAGE = -1

EPISODE_API = frozenset({
    "SleepEpisode", "read_episodes", "append_episode", "make_patch_diff", "new_episode_id",
    "episode_id", "task_id", "stage", "prompt", "completion", "diff", "verified", "verifier_pass",
    "verifier_score", "verifier_tests_passed", "verifier_tests_total", "source",
})
STORE_API = frozenset({
    "AdapterStore", "adapter_path", "active_info", "set_active", "mark_consolidation",
    "consolidation_done", "load_processed", "mark_processed", "append_history", "read_history",
    "append_promoted_pairs", "load_promoted_pairs",
})

_HINT = " Import what you need from nme.idle_sleep."
_HEAD = _EP_HELPER + "\n\nfrom nme.idle_sleep import AdapterStore\nfrom solution import {fn}\n\n\n"

# (function, arguments, description, reference body, hidden tests)
_SPECS: list[tuple[str, str, str, str, str]] = [
    (
        "unprocessed_verified_ids", "episodes_path, state_dir",
        "Return the sorted ids of the verified episodes in the episode log at episodes_path "
        "that the adapter store at state_dir has not recorded as processed yet.",
        '''    done = AdapterStore(state_dir).load_processed()
    return sorted(e.episode_id for e in read_episodes(episodes_path) if e.verified and e.episode_id not in done)
''',
        '''def test_hidden_processed_ids_are_left_out(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid in ("c", "a", "b"):
        _ep(log, eid)
    AdapterStore(tmp_path / "s").mark_processed(["a"])
    assert fn(log, tmp_path / "s") == ["b", "c"]


def test_hidden_fresh_store(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "y")
    _ep(log, "x")
    assert fn(log, tmp_path / "s") == ["x", "y"]


def test_hidden_failed_episodes_are_left_out(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", verifier_pass=False)
    _ep(log, "b")
    _ep(log, "d")
    AdapterStore(tmp_path / "s").mark_processed(["d", "zz"])
    assert fn(log, tmp_path / "s") == ["b"]


def test_hidden_unverifiable_episode_is_left_out(tmp_path):
    log = tmp_path / "e.jsonl"
    _raw_ep(log, "blank", completion=" ")
    _ep(log, "ok")
    _ep(log, "done")
    AdapterStore(tmp_path / "s").mark_processed(["done"])
    assert fn(log, tmp_path / "s") == ["ok"]
''',
    ),
    (
        "process_verified", "episodes_path, state_dir",
        "Record the ids of all verified episodes in the episode log at episodes_path as processed "
        "in the adapter store at state_dir, keeping the ids already recorded there. Return how many "
        "processed ids the store holds afterwards.",
        '''    store = AdapterStore(state_dir)
    store.mark_processed([e.episode_id for e in read_episodes(episodes_path) if e.verified])
    return len(store.load_processed())
''',
        '''def test_hidden_marks_verified_ids(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a")
    _ep(log, "b")
    assert fn(log, tmp_path / "s") == 2
    assert AdapterStore(tmp_path / "s").load_processed() == {"a", "b"}


def test_hidden_keeps_existing_ids(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a")
    AdapterStore(tmp_path / "s").mark_processed(["old1", "old2"])
    assert fn(log, tmp_path / "s") == 3
    assert AdapterStore(tmp_path / "s").load_processed() == {"a", "old1", "old2"}


def test_hidden_failed_episodes_are_not_marked(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "bad", verifier_pass=False)
    _ep(log, "good")
    assert fn(log, tmp_path / "s") == 1
    assert AdapterStore(tmp_path / "s").load_processed() == {"good"}


def test_hidden_overlap_is_counted_once(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a")
    _ep(log, "b")
    AdapterStore(tmp_path / "s").mark_processed(["b", "c"])
    assert fn(log, tmp_path / "s") == 3
    assert AdapterStore(tmp_path / "s").load_processed() == {"a", "b", "c"}
''',
    ),
    (
        "store_replay_pairs", "episodes_path, state_dir",
        "For every verified episode in the episode log at episodes_path, in file order, add its "
        "(prompt, completion) pair to the promoted replay pairs of the adapter store at state_dir. "
        "Return how many promoted pairs the store holds afterwards.",
        '''    store = AdapterStore(state_dir)
    store.append_promoted_pairs([(e.prompt, e.completion) for e in read_episodes(episodes_path) if e.verified])
    return len(store.load_promoted_pairs())
''',
        '''def test_hidden_pairs_in_file_order(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "b", prompt="p1", completion="c1")
    _ep(log, "a", prompt="p2", completion="c2")
    assert fn(log, tmp_path / "s") == 2
    assert AdapterStore(tmp_path / "s").load_promoted_pairs() == [("p1", "c1"), ("p2", "c2")]


def test_hidden_adds_to_existing_pairs(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", prompt="p", completion="c")
    AdapterStore(tmp_path / "s").append_promoted_pairs([("old", "pair")])
    assert fn(log, tmp_path / "s") == 2
    assert AdapterStore(tmp_path / "s").load_promoted_pairs() == [("old", "pair"), ("p", "c")]


def test_hidden_failed_episodes_are_not_stored(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "bad", prompt="x", verifier_pass=False)
    _ep(log, "ok", prompt="p", completion="c")
    assert fn(log, tmp_path / "s") == 1
    assert AdapterStore(tmp_path / "s").load_promoted_pairs() == [("p", "c")]


def test_hidden_repeated_pairs_are_kept(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", prompt="p", completion="c")
    _ep(log, "b", prompt="p", completion="c")
    assert fn(log, tmp_path / "s") == 2
    assert AdapterStore(tmp_path / "s").load_promoted_pairs() == [("p", "c")] * 2
''',
    ),
    (
        "record_test_total", "episodes_path, state_dir",
        "Add up the number of verifier tests passed over the verified episodes in the episode log at "
        "episodes_path. Append the record {'event': 'tests', 'passed': <that sum>} to the sleep "
        "history of the adapter store at state_dir and return the sum.",
        '''    total = sum(e.verifier_tests_passed for e in read_episodes(episodes_path) if e.verified)
    AdapterStore(state_dir).append_history({"event": "tests", "passed": total})
    return total
''',
        '''def test_hidden_sum_is_returned_and_recorded(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", passed=3, total=3)
    _ep(log, "b", passed=5, total=6)
    assert fn(log, tmp_path / "s") == 8
    assert AdapterStore(tmp_path / "s").read_history() == [{"event": "tests", "passed": 8}]


def test_hidden_failed_episodes_do_not_count(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", passed=2, verifier_pass=False)
    _ep(log, "b", passed=4, total=4)
    assert fn(log, tmp_path / "s") == 4
    assert AdapterStore(tmp_path / "s").read_history() == [{"event": "tests", "passed": 4}]


def test_hidden_history_is_appended_to(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", passed=1, total=1)
    AdapterStore(tmp_path / "s").append_history({"event": "old"})
    assert fn(log, tmp_path / "s") == 1
    assert AdapterStore(tmp_path / "s").read_history() == [{"event": "old"}, {"event": "tests", "passed": 1}]


def test_hidden_unverifiable_episode_does_not_count(tmp_path):
    log = tmp_path / "e.jsonl"
    _raw_ep(log, "blank", prompt="", passed=9, total=9)
    _ep(log, "b", passed=2, total=2)
    assert fn(log, tmp_path / "s") == 2
    assert AdapterStore(tmp_path / "s").read_history() == [{"event": "tests", "passed": 2}]
''',
    ),
    (
        "ids_at_active_generation", "episodes_path, state_dir",
        "Return the ids, in file order, of all episodes in the episode log at episodes_path whose stage "
        "number equals the generation of the active adapter in the adapter store at state_dir. "
        "Use generation 0 when the store has no active adapter yet.",
        '''    info = AdapterStore(state_dir).active_info() or {}
    generation = int(info.get("generation", 0))
    return [e.episode_id for e in read_episodes(episodes_path) if e.stage == generation]
''',
        '''def _log(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid, stage in (("d", 2), ("a", 0), ("c", 1), ("b", 2)):
        _ep(log, eid, stage=stage)
    return log


def test_hidden_active_generation_two(tmp_path):
    AdapterStore(tmp_path / "s").set_active("v2", generation=2)
    assert fn(_log(tmp_path), tmp_path / "s") == ["d", "b"]


def test_hidden_active_generation_one(tmp_path):
    AdapterStore(tmp_path / "s").set_active("x", generation=1)
    assert fn(_log(tmp_path), tmp_path / "s") == ["c"]


def test_hidden_no_active_adapter(tmp_path):
    assert fn(_log(tmp_path), tmp_path / "s") == ["a"]


def test_hidden_failed_episodes_are_included(tmp_path):
    log = _log(tmp_path)
    _ep(log, "e", stage=2, verifier_pass=False)
    AdapterStore(tmp_path / "s").set_active("v2", generation=2)
    assert fn(log, tmp_path / "s") == ["d", "b", "e"]
''',
    ),
    (
        "activate_with_count", "episodes_path, state_dir, name",
        "Make name the active adapter in the adapter store at state_dir. Its generation is the current "
        "active generation plus 1, or 0 when there is no active adapter yet, and its metadata is "
        "{'verified': <number of verified episodes in the episode log at episodes_path>}. "
        "Return the store's new active info.",
        '''    store = AdapterStore(state_dir)
    info = store.active_info()
    generation = int(info["generation"]) + 1 if info else 0
    count = sum(1 for e in read_episodes(episodes_path) if e.verified)
    return store.set_active(name, generation=generation, metadata={"verified": count})
''',
        '''def test_hidden_first_activation(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a")
    _ep(log, "b")
    info = fn(log, tmp_path / "s", "v1")
    assert (info["active"], info["generation"], info["metadata"]) == ("v1", 0, {"verified": 2})


def test_hidden_generation_increments(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a")
    AdapterStore(tmp_path / "s").set_active("v4", generation=4)
    info = fn(log, tmp_path / "s", "v5")
    assert (info["active"], info["generation"], info["metadata"]) == ("v5", 5, {"verified": 1})


def test_hidden_failed_episodes_do_not_count(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", verifier_pass=False)
    _ep(log, "b")
    assert fn(log, tmp_path / "s", "n")["metadata"] == {"verified": 1}


def test_hidden_is_stored(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid in "abc":
        _ep(log, eid)
    AdapterStore(tmp_path / "s").set_active("v0", generation=0)
    fn(log, tmp_path / "s", "v1")
    info = AdapterStore(tmp_path / "s").active_info()
    assert (info["active"], info["generation"], info["metadata"]) == ("v1", 1, {"verified": 3})
''',
    ),
    (
        "promoted_episode_ids", "episodes_path, state_dir",
        "Return the ids, in file order, of all episodes in the episode log at episodes_path whose "
        "(prompt, completion) pair is one of the promoted replay pairs in the adapter store at state_dir.",
        '''    pairs = set(AdapterStore(state_dir).load_promoted_pairs())
    return [e.episode_id for e in read_episodes(episodes_path) if (e.prompt, e.completion) in pairs]
''',
        '''def test_hidden_matching_pairs(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "b", prompt="p1", completion="c1")
    _ep(log, "x", prompt="p2", completion="c2")
    _ep(log, "a", prompt="p3", completion="c3")
    AdapterStore(tmp_path / "s").append_promoted_pairs([("p3", "c3"), ("p1", "c1")])
    assert fn(log, tmp_path / "s") == ["b", "a"]


def test_hidden_both_halves_must_match(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", prompt="p1", completion="c2")
    _ep(log, "b", prompt="p1", completion="c1")
    AdapterStore(tmp_path / "s").append_promoted_pairs([("p1", "c1"), ("p2", "c2")])
    assert fn(log, tmp_path / "s") == ["b"]


def test_hidden_two_episodes_share_a_pair(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid in ("z", "y"):
        _ep(log, eid, prompt="p", completion="c")
    _ep(log, "w", prompt="q", completion="c")
    AdapterStore(tmp_path / "s").append_promoted_pairs([("p", "c")])
    assert fn(log, tmp_path / "s") == ["z", "y"]


def test_hidden_failed_episodes_are_included(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", prompt="p", completion="c", verifier_pass=False)
    _ep(log, "b", prompt="q", completion="c")
    AdapterStore(tmp_path / "s").append_promoted_pairs([("p", "c")])
    assert fn(log, tmp_path / "s") == ["a"]
''',
    ),
    (
        "processed_test_counts", "episodes_path, state_dir",
        "Look at the episodes in the episode log at episodes_path whose ids the adapter store at "
        "state_dir has recorded as processed. Return the tuple (sum of their verifier tests passed, "
        "sum of their verifier tests in total).",
        '''    done = AdapterStore(state_dir).load_processed()
    episodes = [e for e in read_episodes(episodes_path) if e.episode_id in done]
    return sum(e.verifier_tests_passed for e in episodes), sum(e.verifier_tests_total for e in episodes)
''',
        '''def _log(tmp_path):
    log = tmp_path / "e.jsonl"
    _ep(log, "a", passed=2, total=5)
    _ep(log, "b", passed=3, total=4)
    _ep(log, "c", passed=7, total=9, verifier_pass=False)
    return log


def test_hidden_two_processed(tmp_path):
    AdapterStore(tmp_path / "s").mark_processed(["a", "b"])
    assert tuple(fn(_log(tmp_path), tmp_path / "s")) == (5, 9)


def test_hidden_one_processed(tmp_path):
    AdapterStore(tmp_path / "s").mark_processed(["b"])
    assert tuple(fn(_log(tmp_path), tmp_path / "s")) == (3, 4)


def test_hidden_failed_episodes_are_included(tmp_path):
    AdapterStore(tmp_path / "s").mark_processed(["a", "c"])
    assert tuple(fn(_log(tmp_path), tmp_path / "s")) == (9, 14)


def test_hidden_ids_missing_from_the_log(tmp_path):
    AdapterStore(tmp_path / "s").mark_processed(["gone", "a"])
    assert tuple(fn(_log(tmp_path), tmp_path / "s")) == (2, 5)
''',
    ),
    (
        "log_repair", "episodes_path, state_dir, task_id, prompt, completion, before_code, after_code",
        "Append one episode for a repair that passed the verifier to the episode log at episodes_path: "
        "with a newly generated episode id for task_id, the unified diff from before_code to after_code, "
        "and as its stage the generation of the active adapter in the adapter store at state_dir "
        "(0 when there is no active adapter). Then record the new episode's id as processed in that store "
        "and return the stored episode.",
        '''    store = AdapterStore(state_dir)
    info = store.active_info() or {}
    episode = append_episode(episodes_path, SleepEpisode(
        episode_id=new_episode_id(task_id), task_id=task_id, stage=int(info.get("generation", 0)),
        prompt=prompt, completion=completion, diff=make_patch_diff(before_code, after_code), verifier_pass=True,
    ))
    store.mark_processed([episode.episode_id])
    return episode
''',
        '''def _call(tmp_path, task="t1"):
    return fn(tmp_path / "e.jsonl", tmp_path / "s", task, "P", "C", "x = 0\\n", "x = 1\\n")


def test_hidden_episode_is_logged_and_processed(tmp_path):
    AdapterStore(tmp_path / "s").set_active("v3", generation=3)
    ep = _call(tmp_path)
    logged = read_episodes(tmp_path / "e.jsonl")
    assert [e.episode_id for e in logged] == [ep.episode_id]
    assert (logged[0].task_id, logged[0].stage, logged[0].prompt, logged[0].completion) == ("t1", 3, "P", "C")
    assert AdapterStore(tmp_path / "s").load_processed() == {ep.episode_id}


def test_hidden_no_active_adapter(tmp_path):
    ep = _call(tmp_path)
    assert ep.stage == 0 and ep.verified is True
    assert AdapterStore(tmp_path / "s").load_processed() == {ep.episode_id}


def test_hidden_diff_and_id(tmp_path):
    AdapterStore(tmp_path / "s").set_active("v1", generation=1)
    ep = _call(tmp_path, "abc")
    lines = read_episodes(tmp_path / "e.jsonl")[0].diff.splitlines()
    assert "-x = 0" in lines and "+x = 1" in lines
    assert ep.episode_id.startswith("abc-") and ep.stage == 1
    assert AdapterStore(tmp_path / "s").load_processed() == {ep.episode_id}


def test_hidden_second_call_adds_to_both(tmp_path):
    AdapterStore(tmp_path / "s").mark_processed(["old"])
    first, second = _call(tmp_path), _call(tmp_path)
    assert first.episode_id != second.episode_id
    assert len(read_episodes(tmp_path / "e.jsonl")) == 2
    assert AdapterStore(tmp_path / "s").load_processed() == {"old", first.episode_id, second.episode_id}
''',
    ),
    (
        "diffs_in_history", "episodes_path, state_dir",
        "Some sleep-history records of the adapter store at state_dir have an 'episode_id' field. "
        "Return the diffs, in log file order, of the episodes in the episode log at episodes_path "
        "whose id appears in that field of any history record.",
        '''    ids = {r["episode_id"] for r in AdapterStore(state_dir).read_history() if "episode_id" in r}
    return [e.diff for e in read_episodes(episodes_path) if e.episode_id in ids]
''',
        '''def _log(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid in ("c", "a", "b"):
        _ep(log, eid, before="x = 0\\n", after=f"{eid} = 1\\n")
    return log


def _diff(eid):
    return make_patch_diff("x = 0\\n", f"{eid} = 1\\n")


def test_hidden_file_order(tmp_path):
    store = AdapterStore(tmp_path / "s")
    for eid in ("b", "c"):
        store.append_history({"episode_id": eid})
    assert fn(_log(tmp_path), tmp_path / "s") == [_diff("c"), _diff("b")]


def test_hidden_records_without_the_field(tmp_path):
    store = AdapterStore(tmp_path / "s")
    store.append_history({"event": "cycle"})
    store.append_history({"episode_id": "a", "event": "x"})
    assert fn(_log(tmp_path), tmp_path / "s") == [_diff("a")]


def test_hidden_repeated_id_gives_one_diff(tmp_path):
    store = AdapterStore(tmp_path / "s")
    for _ in range(2):
        store.append_history({"episode_id": "b"})
    assert fn(_log(tmp_path), tmp_path / "s") == [_diff("b")]


def test_hidden_unknown_id_is_ignored(tmp_path):
    store = AdapterStore(tmp_path / "s")
    for eid in ("gone", "a"):
        store.append_history({"episode_id": eid})
    assert fn(_log(tmp_path), tmp_path / "s") == [_diff("a")]
''',
    ),
]


def make_cross_api_tasks() -> list[RepoApiTask]:
    tasks = []
    for i, (fn, params, description, body, hidden) in enumerate(_SPECS):
        used = sorted(_identifiers(body) & {"AdapterStore", "read_episodes", "append_episode",
                                            "SleepEpisode", "make_patch_diff", "new_episode_id"})
        tasks.append(RepoApiTask(
            task_id=f"cross_api_{i:03d}_{fn}", family=FAMILY, stage=CROSS_STAGE, split="cross",
            variant=i, function_name=fn, description=description + _HINT, api_excerpt="",
            buggy_code=f"def {fn}({params}):\n"
                       '    raise NotImplementedError("implement using the APIs in nme.idle_sleep")\n',
            reference_code=f"from nme.idle_sleep import {', '.join(used)}\n\n\ndef {fn}({params}):\n{body}",
            visible_tests="",
            hidden_tests=_HEAD.format(fn=fn) + f"fn = {fn}\n\n\n" + hidden,
        ))
    return tasks


# ---------------------------------------------------------------------------
# Task set 2: one read of each API and one short combining step
# ---------------------------------------------------------------------------
# Set 1 failed phase 0: the 7B could not do it from the documents.  Set 2 shows
# the import line, so each check rests on an episode field that the frozen 7B
# does not guess; the description names it in plain words only.
SET2_FIELDS = frozenset({"verifier_tests_passed", "verifier_tests_total", "verifier_score"})
_STUB2_IMPORT = "from nme.idle_sleep import AdapterStore, read_episodes"
_HINT2 = (
    " Complete only the body of this function with the two imported names. Answer with the import "
    "line and the completed function, nothing else; do not copy or redefine repository code."
)
_LOG2 = """def _log(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid, stage, passed, total, score in (
        ("d", 2, 4, 9, 0.5), ("a", 1, 7, 8, 0.25), ("c", 2, 1, 6, 0.75), ("b", 3, 2, 5, 0.125),
    ):
        append_episode(log, SleepEpisode(
            episode_id=eid, task_id="t", stage=stage, prompt="p-" + eid, completion="c-" + eid, diff="",
            verifier_pass=True, verifier_score=score, verifier_tests_passed=passed, verifier_tests_total=total,
        ))
    return log


def _store(tmp_path):
    return AdapterStore(tmp_path / "s")


"""


def _cases(setup: str, cases, wrap: str = "", log: str = _LOG2) -> str:
    """Hidden tests of one shape: ``setup`` with each case's input, then the result."""
    return log + "\n\n".join(
        f"def test_hidden_{name}(tmp_path):\n    {setup.format(value)}\n"
        f"    assert {wrap}(fn(_log(tmp_path), tmp_path / \"s\")) == {want}\n"
        for name, value, want in cases
    )


_PROCESSED = "_store(tmp_path).mark_processed({})"
_ACTIVE = '_store(tmp_path).set_active("v", generation={})'
_PAIRS = "_store(tmp_path).append_promoted_pairs({})"
_HISTORY = "[_store(tmp_path).append_history({{'n': i}}) for i in range({})]"

# (function, description, reference body, hidden tests); arguments are always
# episodes_path, state_dir
_SPECS2: list[tuple[str, str, str, str]] = [
    (
        "processed_tests_passed",
        "Add up how many tests each episode passed, over the episodes in the log at episodes_path whose "
        "id is among the processed ids of the adapter store at state_dir. Return the sum.",
        """    processed = AdapterStore(state_dir).load_processed()
    return sum(e.verifier_tests_passed for e in read_episodes(episodes_path) if e.episode_id in processed)
""",
        _cases(_PROCESSED, [("two", ["d", "a"], 11), ("one", ["d"], 4), ("unknown_id", ["zz", "b"], 2),
                            ("all", ["a", "b", "c", "d"], 14)]),
    ),
    (
        "unprocessed_tests_total",
        "Add up how many tests each episode was run against in total (passed or not), over the episodes in "
        "the log at episodes_path whose id is not among the processed ids of the adapter store at "
        "state_dir. Return the sum.",
        """    processed = AdapterStore(state_dir).load_processed()
    return sum(e.verifier_tests_total for e in read_episodes(episodes_path) if e.episode_id not in processed)
""",
        _cases(_PROCESSED, [("two_left", ["d", "a"], 11), ("three_left", ["c"], 22), ("unknown_id", ["zz", "b"], 23),
                            ("one_left", ["a", "b", "c"], 9)]),
    ),
    (
        "processed_scores",
        "Return the list of scores, in file order, of the episodes in the log at episodes_path whose id is "
        "among the processed ids of the adapter store at state_dir.",
        """    processed = AdapterStore(state_dir).load_processed()
    return [e.verifier_score for e in read_episodes(episodes_path) if e.episode_id in processed]
""",
        _cases(_PROCESSED, [("two", ["a", "d"], [0.5, 0.25]), ("one", ["c"], [0.75]),
                            ("unknown_id", ["zz", "b"], [0.125]), ("three", ["a", "b", "c"], [0.25, 0.75, 0.125])]),
    ),
    (
        "active_tests_passed",
        "Add up how many tests each episode passed, over the episodes in the log at episodes_path whose "
        "stage equals the generation of the active adapter in the adapter store at state_dir. The store "
        "always has an active adapter. Return the sum.",
        """    generation = AdapterStore(state_dir).active_info()["generation"]
    return sum(e.verifier_tests_passed for e in read_episodes(episodes_path) if e.stage == generation)
""",
        _cases(_ACTIVE, [("two", 2, 5), ("one", 1, 7), ("three", 3, 2)])
        + """

def test_hidden_replaced_active_adapter(tmp_path):
    _store(tmp_path).set_active("old", generation=1)
    _store(tmp_path).set_active("new", generation=2)
    assert fn(_log(tmp_path), tmp_path / "s") == 5
""",
    ),
    (
        "active_scores",
        "Return the list of scores, in file order, of the episodes in the log at episodes_path whose stage "
        "equals the generation of the active adapter in the adapter store at state_dir. The store always "
        "has an active adapter.",
        """    generation = AdapterStore(state_dir).active_info()["generation"]
    return [e.verifier_score for e in read_episodes(episodes_path) if e.stage == generation]
""",
        _cases(_ACTIVE, [("two", 2, [0.5, 0.75]), ("one", 1, [0.25]), ("three", 3, [0.125])])
        + """

def test_hidden_replaced_active_adapter(tmp_path):
    _store(tmp_path).set_active("old", generation=1)
    _store(tmp_path).set_active("new", generation=3)
    assert fn(_log(tmp_path), tmp_path / "s") == [0.125]
""",
    ),
    (
        "replayed_tests_passed",
        "Return the list, in file order, of how many tests each episode passed, for the episodes in the log "
        "at episodes_path whose (prompt, completion) tuple is among the promoted pairs of the adapter "
        "store at state_dir.",
        """    pairs = AdapterStore(state_dir).load_promoted_pairs()
    return [e.verifier_tests_passed for e in read_episodes(episodes_path) if (e.prompt, e.completion) in pairs]
""",
        _cases(_PAIRS, [("two", [("p-c", "c-c"), ("p-d", "c-d")], [4, 1]), ("one", [("p-a", "c-a")], [7]),
                        ("unknown_pair", [("x", "y"), ("p-b", "c-b")], [2]),
                        ("both_halves_must_match", [("p-a", "c-b"), ("p-c", "c-c")], [1])]),
    ),
    (
        "history_and_tests",
        "Return the tuple (number of sleep-history records in the adapter store at state_dir, sum over all "
        "episodes in the log at episodes_path of how many tests each was run against in total).",
        """    records = AdapterStore(state_dir).read_history()
    return len(records), sum(e.verifier_tests_total for e in read_episodes(episodes_path))
""",
        _cases(_HISTORY, [("one", 1, (1, 28)), ("three", 3, (3, 28)), ("five", 5, (5, 28))], "tuple")
        + """

def test_hidden_longer_log(tmp_path):
    _store(tmp_path).append_history({"event": "x"})
    _log(tmp_path)
    assert tuple(fn(_log(tmp_path), tmp_path / "s")) == (1, 56)
""",
    ),
    (
        "pairs_and_best_score",
        "Return the tuple (number of promoted pairs in the adapter store at state_dir, highest score of any "
        "episode in the log at episodes_path).",
        """    pairs = AdapterStore(state_dir).load_promoted_pairs()
    return len(pairs), max(e.verifier_score for e in read_episodes(episodes_path))
""",
        _cases(_PAIRS, [("one", [("p", "c")], (1, 0.75)), ("two", [("p", "c"), ("q", "d")], (2, 0.75)),
                        ("repeated_pair", [("p", "c")] * 3, (3, 0.75))], "tuple")
        + """

def test_hidden_other_best(tmp_path):
    _store(tmp_path).append_promoted_pairs([("p", "c")])
    log = _log(tmp_path)
    append_episode(log, SleepEpisode("z", "t", 0, "p", "c", "", True, verifier_score=0.875))
    assert tuple(fn(log, tmp_path / "s")) == (1, 0.875)
""",
    ),
    (
        "generation_report",
        "Return the dict {'generation': the generation of the active adapter in the adapter store at "
        "state_dir, 'scores': the list of scores of all episodes in the log at episodes_path, in file "
        "order}. The store always has an active adapter.",
        """    info = AdapterStore(state_dir).active_info()
    return {"generation": info["generation"], "scores": [e.verifier_score for e in read_episodes(episodes_path)]}
""",
        _cases(_ACTIVE, [(name, g, {"generation": g, "scores": [0.5, 0.25, 0.75, 0.125]})
                         for name, g in (("zero", 0), ("one", 1), ("six", 6))])
        + """

def test_hidden_other_log(tmp_path):
    _store(tmp_path).set_active("v", generation=4)
    log = tmp_path / "other.jsonl"
    append_episode(log, SleepEpisode("z", "t", 0, "p", "c", "", False, verifier_score=0.375))
    assert fn(log, tmp_path / "s") == {"generation": 4, "scores": [0.375]}
""",
    ),
    (
        "history_test_ratio",
        "Add up how many tests each episode passed, over all episodes in the log at episodes_path, and "
        "divide the sum by the number of sleep-history records in the adapter store at state_dir. The "
        "store always has at least one record. Return the quotient.",
        """    records = AdapterStore(state_dir).read_history()
    return sum(e.verifier_tests_passed for e in read_episodes(episodes_path)) / len(records)
""",
        _cases(_HISTORY, [("one", 1, 14), ("two", 2, 7), ("four", 4, 3.5), ("seven", 7, 2)]),
    ),
]


def make_cross_api_tasks_2() -> list[RepoApiTask]:
    tasks = []
    for i, (fn, description, body, hidden) in enumerate(_SPECS2):
        head = f"{_STUB2_IMPORT}\n\n\ndef {fn}(episodes_path, state_dir):\n"
        tasks.append(RepoApiTask(
            task_id=f"cross_api2_{i:03d}_{fn}", family=FAMILY, stage=CROSS_STAGE, split="cross",
            variant=i, function_name=fn, description=description + _HINT2, api_excerpt="",
            buggy_code=head + "    raise NotImplementedError\n", reference_code=head + body, visible_tests="",
            hidden_tests="from nme.idle_sleep import AdapterStore, SleepEpisode, append_episode\n"
                         f"from solution import {fn}\n\nfn = {fn}\n\n\n" + hidden,
        ))
    return tasks


TASK_SETS = {1: make_cross_api_tasks, 2: make_cross_api_tasks_2}


def with_both_docs(task: RepoApiTask) -> RepoApiTask:
    """The task with both API excerpts, unchanged and in stage order, in its prompt."""
    return replace(task, api_excerpt=api_excerpt(0) + "\n\n\n" + api_excerpt(1))


def tasks_sha256(tasks) -> str:
    payload = [[t.task_id, t.user_message(), t.hidden_tests, with_both_docs(t).user_message()] for t in tasks]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _identifiers(code: str) -> set[str]:
    """Names, attributes, imported names and call keywords in ``code``."""
    try:
        tree = ast.parse(code if not code.startswith(" ") else "def _():\n" + code)
    except SyntaxError:
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.alias):
            out.add(node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            out.add(node.arg)
    return out


def required_members(task: RepoApiTask) -> tuple[set[str], set[str]]:
    """The episode-log and store members the reference uses.  Its own argument
    names do not count: writing them recalls nothing."""
    args = {a.arg for a in ast.walk(ast.parse(task.buggy_code)) if isinstance(a, ast.arg)}
    used = _identifiers(task.reference_code) - args
    return used & EPISODE_API, used & STORE_API


def member_recall(rows, tasks) -> dict[str, Any]:
    """How many of the reference's API members the answers use, per API.

    Descriptive: another correct answer may use other members, and using a
    name says nothing about using it correctly.
    """
    code = {str(r["task_id"]): str(r["code"]) for r in rows}
    out: dict[str, Any] = {"episode_log": [0, 0], "adapter_store": [0, 0], "missing": {}}
    for task in tasks:
        got = _identifiers(code.get(task.task_id, ""))
        for key, want in zip(("episode_log", "adapter_store"), required_members(task)):
            out[key][0] += len(want & got)
            out[key][1] += len(want)
            if want - got:
                out["missing"].setdefault(task.task_id, []).extend(sorted(want - got))
    return out


# ---------------------------------------------------------------------------
# Decision rules, registered in docs/EXPERIMENTS.md section 17
# ---------------------------------------------------------------------------
CEILING_CHECKS, CEILING_TASKS = 32, 7  # both documents: at least, of 40 and 10
BLIND_CHECKS, BLIND_TASKS = 8, 1       # nothing, or one cartridge: at most
GAIN_CHECKS = 12                       # both cartridges above every blind arm
KEEP_OF_CEILING = 0.75                 # share of the both-documents checks

PHASE0_BLIND = ("frozen", "am_seed0:A", "am_seed0:B", "am_seed2:A", "am_seed2:B")
DECIDING = ("am_seed0:both", "am_seed2:both")


def solved(arm: Mapping[str, Any]) -> int:
    return sum(1 for passed, total in arm["task_checks"].values() if passed == total)


def phase0_decision(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    docs = arms["docs"]
    checks = {"docs": docs["passed"] >= CEILING_CHECKS and solved(docs) >= CEILING_TASKS}
    for name in PHASE0_BLIND:
        checks[name] = arms[name]["passed"] <= BLIND_CHECKS and solved(arms[name]) <= BLIND_TASKS
    return {
        "go": all(checks.values()), "checks": checks,
        "scores": {n: {"checks": [arms[n]["passed"], arms[n]["total"]], "tasks_solved": solved(arms[n])}
                   for n in ("docs", *PHASE0_BLIND)},
    }


def verdict(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``pass``, ``partial`` (composes, but well below the documents) or
    ``fail``; each needs both ``am`` pairs."""
    blind = max(arms[n]["passed"] for n in PHASE0_BLIND)
    gain = {n: arms[n]["passed"] - blind >= GAIN_CHECKS for n in DECIDING}
    keep = {n: arms[n]["passed"] >= KEEP_OF_CEILING * arms["docs"]["passed"] for n in DECIDING}
    composes, keeps = all(gain.values()), all(keep.values())
    return {
        "verdict": "pass" if composes and keeps else "partial" if composes else "fail",
        "best_blind": blind, "gain": gain, "keep": keep,
        "needed": {"gain": blind + GAIN_CHECKS, "keep": KEEP_OF_CEILING * arms["docs"]["passed"]},
    }


# Section 18: the joined kv_full pair scored 24 and the documents in the task
# message 40, a gap of 16.  A quarter of it is 4 checks, one task.
JOINING_AT_LEAST, NOT_JOINING_AT_MOST, TEXT_TOLERANCE = 36, 28, 4


def joint_reading(joint: Mapping[str, Any], text: Mapping[str, Any]) -> dict[str, Any]:
    """What the jointly encoded prefix says about the loss of the joined one."""
    passed = int(joint["passed"])
    if abs(passed - int(text["passed"])) > TEXT_TOLERANCE:
        reading = "invalid"  # the same tokens as KV and as text should agree
    elif passed >= JOINING_AT_LEAST:
        reading = "joining"
    elif passed <= NOT_JOINING_AT_MOST:
        reading = "not_joining"
    else:
        reading = "both"
    return {"reading": reading, "joint": passed, "joint_text": int(text["passed"])}


def shared_prefix_reading(shared: Mapping[str, Any]) -> dict[str, Any]:
    """Section 19, with section 18's bounds: B encoded behind a neutral turn
    instead of as the start of a sequence, still without seeing A."""
    passed = int(shared["passed"])
    if passed >= JOINING_AT_LEAST:
        reading = "sequence_start"
    elif passed <= NOT_JOINING_AT_MOST:
        reading = "not_seeing_a"
    else:
        reading = "both"
    return {"reading": reading, "shared": passed}


def standin_reading(standin: Mapping[str, Any]) -> dict[str, Any]:
    """Section 20, with section 18's bounds: B encoded behind an unrelated
    document of A's length."""
    passed = int(standin["passed"])
    if passed >= JOINING_AT_LEAST:
        reading = "any_document"
    elif passed <= NOT_JOINING_AT_MOST:
        reading = "needs_a"
    else:
        reading = "both"
    return {"reading": reading, "standin": passed}


# ---------------------------------------------------------------------------
# Section 21: task set 3 (20 fresh tasks) and the rules for six stand-ins
# ---------------------------------------------------------------------------
# Built like set 2, with other functions, other test data and two store
# methods set 2 does not use.  Not in TASK_SETS: the bounds above are for 40 checks.
_LOG3 = """def _log(tmp_path):
    log = tmp_path / "e.jsonl"
    for eid, stage, passed, total, score in (
        ("k", 1, 5, 5, 0.5), ("f", 2, 3, 7, 0.875), ("m", 2, 6, 6, 0.25), ("h", 3, 2, 4, 0.625), ("e", 1, 8, 9, 0.375),
    ):
        append_episode(log, SleepEpisode(
            episode_id=eid, task_id="t", stage=stage, prompt="p-" + eid, completion="c-" + eid, diff="",
            verifier_pass=True, verifier_score=score, verifier_tests_passed=passed, verifier_tests_total=total,
        ))
    return log


def _store(tmp_path):
    return AdapterStore(tmp_path / "s")


"""
_LIMIT = "[_store(tmp_path).append_history({{'limit': n}}) for n in {}]"
_EVENT = "[_store(tmp_path).append_history({{'event': n}}) for n in {}]"
_DONE = "[_store(tmp_path).set_active('v', generation=g) if a else _store(tmp_path).mark_consolidation(g) for a, g in {}]"


def _pairs(ids: str) -> list[tuple[str, str]]:
    return [("p-" + i, "c-" + i) for i in ids]


def _cases3(setup, cases, wrap=""):
    names = ("first", "second", "third", "fourth")
    return _cases(setup, [(n, v, w) for n, (v, w) in zip(names, cases, strict=True)], wrap, _LOG3)


_LOG_AT = "in the log at episodes_path"
_STORE_AT = "the adapter store at state_dir"
_HAS_ACTIVE = " The store always has an active adapter."

# (function, description, body after the two reads, hidden tests).  The body
# finds the log's episodes in ``episodes`` and the store in ``store``.
_SPECS3: list[tuple[str, str, str, str]] = [
    ("best_processed_score",
     f"Return the highest score among the episodes {_LOG_AT} whose id is among the processed ids of {_STORE_AT}. "
     "At least one episode is processed.",
     """    processed = store.load_processed()
    return max(e.verifier_score for e in episodes if e.episode_id in processed)
""", _cases3(_PROCESSED, [(["k", "m"], 0.5), (["h", "e"], 0.625), (["e"], 0.375), (["f", "k", "zz"], 0.875)])),
    ("unprocessed_passed_counts",
     f"Return the list, in file order, of how many tests each episode passed, for the episodes {_LOG_AT} whose id "
     f"is not among the processed ids of {_STORE_AT}.",
     """    processed = store.load_processed()
    return [e.verifier_tests_passed for e in episodes if e.episode_id not in processed]
""", _cases3(_PROCESSED, [(["k", "m"], [3, 2, 8]), (["h", "e"], [5, 3, 6]), (["f"], [5, 6, 2, 8]), (["k", "f", "m"], [2, 8])])),
    ("processed_totals_by_id",
     f"Return a dict from episode id to how many tests that episode was run against in total, for the episodes "
     f"{_LOG_AT} whose id is among the processed ids of {_STORE_AT}.",
     """    processed = store.load_processed()
    return {e.episode_id: e.verifier_tests_total for e in episodes if e.episode_id in processed}
""", _cases3(_PROCESSED, [(["f"], {"f": 7}), (["h", "e"], {"h": 4, "e": 9}), (["zz", "e"], {"e": 9}), (["f", "h"], {"f": 7, "h": 4})])),
    ("unprocessed_scores_by_id",
     f"Return a dict from episode id to the score of that episode, for the episodes {_LOG_AT} whose id is not among "
     f"the processed ids of {_STORE_AT}.",
     """    processed = store.load_processed()
    return {e.episode_id: e.verifier_score for e in episodes if e.episode_id not in processed}
""", _cases3(_PROCESSED, [(["k", "f", "m"], {"h": 0.625, "e": 0.375}), (["k", "f", "m", "h"], {"e": 0.375}),
                          (["f", "h", "e"], {"k": 0.5, "m": 0.25}), (["zz", "k", "m", "h", "e"], {"f": 0.875})])),
    ("active_passed_counts",
     f"Return the list, in file order, of how many tests each episode passed, for the episodes {_LOG_AT} whose stage "
     f"equals the generation of the active adapter in {_STORE_AT}.{_HAS_ACTIVE}",
     """    generation = store.active_info()["generation"]
    return [e.verifier_tests_passed for e in episodes if e.stage == generation]
""", _cases3(_ACTIVE, [(1, [5, 8]), (2, [3, 6]), (3, [2]), ("1, metadata={'x': 1}", [5, 8])])),
    ("active_tests_total",
     f"Add up how many tests each episode was run against in total, over the episodes {_LOG_AT} whose stage equals "
     f"the generation of the active adapter in {_STORE_AT}.{_HAS_ACTIVE} Return the sum.",
     """    generation = store.active_info()["generation"]
    return sum(e.verifier_tests_total for e in episodes if e.stage == generation)
""", _cases3(_ACTIVE, [(1, 14), (2, 13), (3, 4), ("2, metadata={'x': 1}", 13)])),
    ("best_active_score",
     f"Return the highest score among the episodes {_LOG_AT} whose stage equals the generation of the active adapter "
     f"in {_STORE_AT}.{_HAS_ACTIVE} At least one episode matches.",
     """    generation = store.active_info()["generation"]
    return max(e.verifier_score for e in episodes if e.stage == generation)
""", _cases3(_ACTIVE, [(1, 0.5), (2, 0.875), (3, 0.625), ("1, metadata={'x': 1}", 0.5)])),
    ("ids_above_generation",
     f"Return the ids, in file order, of the episodes {_LOG_AT} that passed more tests than the generation number of "
     f"the active adapter in {_STORE_AT}.{_HAS_ACTIVE}",
     """    generation = store.active_info()["generation"]
    return [e.episode_id for e in episodes if e.verifier_tests_passed > generation]
""", _cases3(_ACTIVE, [(5, ["m", "e"]), (4, ["k", "m", "e"]), (2, ["k", "f", "m", "e"]), (3, ["k", "m", "e"])])),
    ("generation_and_total",
     f"Return the tuple (generation of the active adapter in {_STORE_AT}, sum over all episodes {_LOG_AT} of how many "
     f"tests each was run against in total).{_HAS_ACTIVE}",
     """    return store.active_info()["generation"], sum(e.verifier_tests_total for e in episodes)
""", _cases3(_ACTIVE, [(1, (1, 31)), (4, (4, 31)), (9, (9, 31)), (0, (0, 31))], "tuple")),
    ("replayed_scores",
     f"Return the list of scores, in file order, of the episodes {_LOG_AT} whose (prompt, completion) tuple is among "
     f"the promoted pairs of {_STORE_AT}.",
     """    pairs = store.load_promoted_pairs()
    return [e.verifier_score for e in episodes if (e.prompt, e.completion) in pairs]
""", _cases3(_PAIRS, [(_pairs("mk"), [0.5, 0.25]), (_pairs("f"), [0.875]), (_pairs("ehz"), [0.625, 0.375]),
                      ([("p-k", "c-f"), ("p-e", "c-e")], [0.375])])),
    ("replayed_tests_total",
     f"Add up how many tests each episode was run against in total, over the episodes {_LOG_AT} whose (prompt, "
     f"completion) tuple is among the promoted pairs of {_STORE_AT}. Return the sum.",
     """    pairs = store.load_promoted_pairs()
    return sum(e.verifier_tests_total for e in episodes if (e.prompt, e.completion) in pairs)
""", _cases3(_PAIRS, [(_pairs("f"), 7), (_pairs("he"), 13), (_pairs("kf"), 12), ([("p-k", "c-f"), ("p-e", "c-e")], 9)])),
    ("pairs_and_passed",
     f"Return the dict {{'pairs': the number of promoted pairs in {_STORE_AT}, 'passed': the sum over all episodes "
     f"{_LOG_AT} of how many tests each passed}}.",
     """    return {"pairs": len(store.load_promoted_pairs()), "passed": sum(e.verifier_tests_passed for e in episodes)}
""", _cases3(_PAIRS, [(_pairs("a"), {"pairs": 1, "passed": 24}), (_pairs("abc"), {"pairs": 3, "passed": 24}),
                      (_pairs("aa"), {"pairs": 2, "passed": 24}), (_pairs("abcdk"), {"pairs": 5, "passed": 24})])),
    ("new_high_scorers",
     f"Return the ids, in file order, of the episodes {_LOG_AT} whose score is at least 0.5 and whose (prompt, "
     f"completion) tuple is not among the promoted pairs of {_STORE_AT}.",
     """    pairs = store.load_promoted_pairs()
    return [e.episode_id for e in episodes if e.verifier_score >= 0.5 and (e.prompt, e.completion) not in pairs]
""", _cases3(_PAIRS, [(_pairs("k"), ["f", "h"]), (_pairs("fe"), ["k", "h"]), (_pairs("hk"), ["f"]), (_pairs("m"), ["k", "f", "h"])])),
    ("history_and_best",
     f"Return the dict {{'records': the number of sleep-history records in {_STORE_AT}, 'best': the highest score of "
     f"any episode {_LOG_AT}}}.",
     """    return {"records": len(store.read_history()), "best": max(e.verifier_score for e in episodes)}
""", _cases3(_HISTORY, [(1, {"records": 1, "best": 0.875}), (2, {"records": 2, "best": 0.875}),
                        (4, {"records": 4, "best": 0.875}), (6, {"records": 6, "best": 0.875})])),
    ("totals_minus_history",
     f"Add up how many tests each episode {_LOG_AT} was run against in total, and subtract the number of "
     f"sleep-history records in {_STORE_AT}. Return the result.",
     """    return sum(e.verifier_tests_total for e in episodes) - len(store.read_history())
""", _cases3(_HISTORY, [(1, 30), (2, 29), (4, 27), (6, 25)])),
    ("ids_reaching_limit",
     f"The sleep-history records in {_STORE_AT} each have a 'limit' field. Return the ids, in file order, of the "
     f"episodes {_LOG_AT} that passed at least as many tests as the 'limit' of the last record.",
     """    limit = store.read_history()[-1]["limit"]
    return [e.episode_id for e in episodes if e.verifier_tests_passed >= limit]
""", _cases3(_LIMIT, [([9, 5], ["k", "m", "e"]), ([1, 6], ["m", "e"]), ([3], ["k", "f", "m", "e"]), ([2, 4, 7], ["e"])])),
    ("last_event_and_scores",
     f"The sleep-history records in {_STORE_AT} each have an 'event' field. Return the tuple ('event' of the last "
     f"record, list of the scores of all episodes {_LOG_AT} in file order).",
     """    return store.read_history()[-1]["event"], [e.verifier_score for e in episodes]
""", _cases3(_EVENT, [(ev, (ev[-1], [0.5, 0.875, 0.25, 0.625, 0.375])) for ev in (["a"], ["a", "b"], ["c", "b", "d"], ["d", "a"])], "tuple")),
    ("consolidated_and_passed",
     f"Return the tuple (True or False: whether consolidation is already done for the current generation of "
     f"{_STORE_AT}, sum over all episodes {_LOG_AT} of how many tests each passed).",
     """    return store.consolidation_done(), sum(e.verifier_tests_passed for e in episodes)
""", _cases3(_DONE, [([(1, 1), (0, 1)], (True, 24)), ([(1, 2)], (False, 24)), ([(1, 1), (0, 1), (1, 2)], (False, 24)),
                     ([(1, 3), (0, 3)], (True, 24))], "tuple")),
    ("scores_or_totals",
     f"If consolidation is already done for the current generation of {_STORE_AT}, return the list of scores of all "
     f"episodes {_LOG_AT}, in file order. Otherwise return the list of how many tests each was run against in total.",
     """    if store.consolidation_done():
        return [e.verifier_score for e in episodes]
    return [e.verifier_tests_total for e in episodes]
""", _cases3(_DONE, [([(1, 1), (0, 1)], [0.5, 0.875, 0.25, 0.625, 0.375]), ([(1, 2)], [5, 7, 6, 4, 9]),
                     ([(1, 1), (0, 1), (1, 2)], [5, 7, 6, 4, 9]), ([(1, 3), (0, 3)], [0.5, 0.875, 0.25, 0.625, 0.375])])),
    ("adapter_file_of_best",
     f"Find the episode {_LOG_AT} with the highest score. Return, as a string, the path that {_STORE_AT} uses for the "
     "file of the adapter whose name is that episode's id.",
     """    best = max(episodes, key=lambda e: e.verifier_score)
    return str(store.adapter_path(best.episode_id))
""", _LOG3 + "\n\n".join(
         f"def test_hidden_{name}(tmp_path):\n    log = _log(tmp_path)\n    for eid, score in {more}:\n"
         "        append_episode(log, SleepEpisode(eid, 't', 0, 'p', 'c', '', True, verifier_score=score))\n"
         f"    assert fn(log, tmp_path / 's') == str(tmp_path / 's' / 'adapters' / '{best}.pt')\n"
         for name, more, best in (("first", [], "f"), ("second", [("x", 0.9)], "x"),
                                  ("third", [("y", 0.95), ("z", 0.1)], "y"), ("fourth", [("y", 0.2)], "f")))),
]


def make_cross_api_tasks_3() -> list[RepoApiTask]:
    tasks = []
    for i, (fn, description, body, hidden) in enumerate(_SPECS3):
        head = f"{_STUB2_IMPORT}\n\n\ndef {fn}(episodes_path, state_dir):\n"
        reads = "    store = AdapterStore(state_dir)\n    episodes = read_episodes(episodes_path)\n"
        tasks.append(RepoApiTask(
            task_id=f"cross_api3_{i:03d}_{fn}", family=FAMILY, stage=CROSS_STAGE, split="cross",
            variant=i, function_name=fn, description=description + _HINT2, api_excerpt="",
            buggy_code=head + "    raise NotImplementedError\n", reference_code=head + reads + body, visible_tests="",
            hidden_tests="from nme.idle_sleep import AdapterStore, SleepEpisode, append_episode\n"
                         f"from solution import {fn}\n\nfn = {fn}\n\n\n" + hidden,
        ))
    return tasks


_EPISODE_FIELDS = frozenset({
    "episode_id", "task_id", "stage", "prompt", "completion", "diff", "verified", "verifier_pass",
    "verifier_score", "verifier_tests_passed", "verifier_tests_total", "source",
})


def dict_style_tasks(rows) -> list[str]:
    """Tasks whose answer reads an episode field by string key (``x["stage"]``
    or ``x.get("stage")``), as if episodes were dicts."""
    out = []
    for row in rows:
        try:
            tree = ast.parse(str(row["code"]))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            key = None
            if isinstance(node, ast.Subscript):
                key = node.slice
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "get" and node.args):
                key = node.args[0]
            if isinstance(key, ast.Constant) and key.value in _EPISODE_FIELDS:
                out.append(str(row["task_id"]))
                break
    return out


# Set 2's bounds as shares of 80 checks and 20 tasks.
GATE21 = {"docs_checks": 64, "docs_tasks": 14, "blind_checks": 16, "blind_tasks": 2}
RECOVERS_AT_LEAST, FAILS_AT_MOST = 72, 56
BLIND21 = ("frozen", "a_alone", "b_alone")
STANDIN_KINDS = {
    "neutral": ("prose", "math"), "plain_code": ("physics", "ast_tools"), "dict_code": ("idle_check", "gate_report"),
}


def standins_gate(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Phase 0: the tasks can be done, only with both APIs, and there is a
    joining loss that B encoded behind A makes good."""
    checks = {
        "docs": arms["docs"]["passed"] >= GATE21["docs_checks"] and solved(arms["docs"]) >= GATE21["docs_tasks"],
        "joined_loses": arms["joined"]["passed"] <= FAILS_AT_MOST,
        "behind_a_recovers": arms["behind_a"]["passed"] >= RECOVERS_AT_LEAST,
    }
    for name in BLIND21:
        checks[name] = (arms[name]["passed"] <= GATE21["blind_checks"]
                        and solved(arms[name]) <= GATE21["blind_tasks"])
    return {"go": all(checks.values()), "checks": checks,
            "scores": {n: [int(a["passed"]), int(a["total"]), solved(a)] for n, a in arms.items()}}


def standins_amendment(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The bars amended after phase 0 failed: three quarters and one quarter
    of the gap from ``joined`` to ``behind_a``, which is what section 18's
    bounds were.  The other phase-0 conditions stand; ``behind_a`` has no bar
    of its own any more, since it sets the scale."""
    checks = {k: v for k, v in standins_gate(arms)["checks"].items() if k != "behind_a_recovers"}
    low, high = int(arms["joined"]["passed"]), int(arms["behind_a"]["passed"])
    gap = high - low
    return {
        "go": all(checks.values()) and gap > 0, "checks": checks, "joined": low, "behind_a": high,
        "recovers_at_least": -(-(4 * low + 3 * gap) // 4), "fails_at_most": (4 * low + gap) // 4,
    }


def standins_verdict(
    arms: Mapping[str, Mapping[str, Any]], *,
    recovers_at_least: int = RECOVERS_AT_LEAST, fails_at_most: int = FAILS_AT_MOST,
) -> dict[str, Any]:
    """The branch for the compacted experiment rests on the two neutral
    stand-ins only; the code stand-ins test the dict-style explanation."""
    def level(name):
        passed = int(arms[name]["passed"])
        return "recovers" if passed >= recovers_at_least else "fails" if passed <= fails_at_most else "partial"

    levels = {n: level(n) for names in STANDIN_KINDS.values() for n in names}
    kinds = {k: levels[names[0]] if len({levels[n] for n in names}) == 1 else "mixed"
             for k, names in STANDIN_KINDS.items()}
    if kinds["plain_code"] == "recovers" and kinds["dict_code"] == "fails":
        style = "supported"
    elif kinds["plain_code"] == "recovers" and kinds["dict_code"] == "recovers" or kinds["plain_code"] == "fails":
        style = "contradicted"
    else:
        style = "open"
    return {"branch": "independent" if kinds["neutral"] == "recovers" else "couple_or_recompute",
            "levels": levels, "kinds": kinds, "dict_style_explanation": style}


# ---------------------------------------------------------------------------
# Section 22: compacted cartridges built behind the fixed prose text
# ---------------------------------------------------------------------------
# Task set 4 needs only the adapter store, for the stage-B cartridge on its own.
STORE_ONLY_FAMILY = "store_only"
_STORE_HEAD = "from nme.idle_sleep import AdapterStore\n"
_ACT4 = "_store(tmp_path).set_active({}, generation=3, metadata={{'lr': 2, 'tag': 'q'}})"
_DONE4 = ("[_store(tmp_path).set_active(n, generation=g) if n else _store(tmp_path).mark_consolidation(g) "
          "for n, g in {}]")
_TWO4 = ("[_store(tmp_path).mark_processed({0}[0]), "
         "[_store(tmp_path).append_history({{'n': i}}) for i in range({0}[1])]]")

# (function, extra parameters, description, body after ``store``, setup, (setup value, extra arguments, result) x 4)
_SPECS4: list[tuple[str, str, str, str, str, list]] = [
    ("adapter_files", ", names",
     f"Return the list, in the given order, of the paths (as strings) that {_STORE_AT} uses for the adapter files of "
     "the adapters called names.",
     "    return [str(store.adapter_path(name)) for name in names]\n", "None",
     [(None, f", {names!r}", names) for names in (["a"], ["v2", "v1"], ["x", "y", "z"], ["q", "q"])]),
    ("replay_completions", "",
     f"Return the list of the completions of all promoted pairs in {_STORE_AT}, in stored order.",
     "    return [completion for _prompt, completion in store.load_promoted_pairs()]\n", _PAIRS,
     [(_pairs("b"), "", ["c-b"]), (_pairs("db"), "", ["c-d", "c-b"]), (_pairs("aa"), "", ["c-a", "c-a"]),
      (_pairs("cab"), "", ["c-c", "c-a", "c-b"])]),
    ("latest_pairs", ", n",
     f"Return the list of the n most recently stored promoted pairs in {_STORE_AT}, oldest first. n is at least 1.",
     "    return store.load_promoted_pairs(limit=n)\n", _PAIRS,
     [(_pairs("abc"), ", 2", _pairs("bc")), (_pairs("abc"), ", 1", _pairs("c")), (_pairs("ab"), ", 5", _pairs("ab")),
      (_pairs("dcba"), ", 3", _pairs("cba"))]),
    ("not_yet_processed", ", ids",
     f"Return the list, in the given order, of those of the given ids that are not among the processed ids of {_STORE_AT}.",
     "    processed = store.load_processed()\n    return [i for i in ids if i not in processed]\n", _PROCESSED,
     [(["a"], ", ['b', 'a', 'c']", ["b", "c"]), (["b", "c"], ", ['c', 'b', 'a']", ["a"]),
      (["z"], ", ['z', 'y']", ["y"]), (["k", "m"], ", ['x', 'm', 'w', 'k']", ["x", "w"])]),
    ("count_events", ", event",
     f"The sleep-history records in {_STORE_AT} each have an 'event' field. Return how many of them have the given event.",
     "    return sum(record['event'] == event for record in store.read_history())\n", _EVENT,
     [(["a", "b", "a"], ", 'a'", 2), (["a", "b"], ", 'b'", 1), (["c"] * 4, ", 'c'", 4), (["c", "a", "c", "c"], ", 'c'", 3)]),
    ("latest_history_record", "",
     f"Return the last sleep-history record (a dict) in {_STORE_AT}. There is always at least one.",
     "    return store.read_history()[-1]\n", _LIMIT,
     [([1], "", {"limit": 1}), ([4, 2], "", {"limit": 2}), ([3, 5, 9], "", {"limit": 9}), ([7, 7, 6], "", {"limit": 6})]),
    ("active_name_upper", "",
     f"Return the name of the active adapter in {_STORE_AT} in upper case.{_HAS_ACTIVE}",
     "    return store.active_info()['active'].upper()\n", _ACT4,
     [("'v1'", "", "V1"), ("'night'", "", "NIGHT"), ("'b_2'", "", "B_2"), ("'x'", "", "X")]),
    ("active_metadata_value", ", key",
     f"Return the value stored under the given key in the metadata of the active adapter in {_STORE_AT}.{_HAS_ACTIVE} "
     "The key is always present.",
     "    return store.active_info()['metadata'][key]\n", _ACT4,
     [("'v1'", ", 'lr'", 2), ("'v1'", ", 'tag'", "q"), ("'w'", ", 'lr'", 2), ("'w'", ", 'tag'", "q")]),
    ("consolidated_and_name", "",
     f"Return the tuple (True or False: whether consolidation is already done for the current generation of {_STORE_AT}, "
     f"name of its active adapter).{_HAS_ACTIVE}",
     "    return store.consolidation_done(), store.active_info()['active']\n", _DONE4,
     [([("v", 1), ("", 1)], "", (True, "v")), ([("w", 2)], "", (False, "w")),
      ([("v", 1), ("", 1), ("w", 2)], "", (False, "w")), ([("u", 5), ("", 5)], "", (True, "u"))]),
    ("processed_and_history_counts", "",
     f"Return the tuple (number of processed ids, number of sleep-history records) of {_STORE_AT}.",
     "    return len(store.load_processed()), len(store.read_history())\n", _TWO4,
     [((["a"], 2), "", (1, 2)), ((["a", "b", "a"], 1), "", (2, 1)), ((["c", "d", "e"], 4), "", (3, 4)),
      ((["x", "y"], 3), "", (2, 3))]),
]


def make_store_only_tasks() -> list[RepoApiTask]:
    """Set 4.  ``stage`` is the store's own, as in the suite's stage-B tasks."""
    tasks = []
    for i, (fn, extra, description, body, setup, cases) in enumerate(_SPECS4):
        head = f"{_STORE_HEAD}\n\ndef {fn}(state_dir{extra}):\n"
        hidden = ["def _store(tmp_path):\n    return AdapterStore(tmp_path / 's')\n"]
        for name, (value, args, want) in zip(("first", "second", "third", "fourth"), cases, strict=True):
            result = repr(want)
            if fn == "adapter_files":
                result = f"[str(tmp_path / 's' / 'adapters' / f'{{n}}.pt') for n in {want!r}]"
            hidden.append(f"def test_hidden_{name}(tmp_path):\n    {setup.format(value)}\n"
                          f"    assert fn(tmp_path / 's'{args}) == {result}\n")
        tasks.append(RepoApiTask(
            task_id=f"store_only_{i:03d}_{fn}", family=STORE_ONLY_FAMILY, stage=1, split="cross",
            variant=i, function_name=fn, api_excerpt="", visible_tests="",
            description=description + _HINT2.replace("the two imported names", "the imported name"),
            buggy_code=head + "    raise NotImplementedError\n",
            reference_code=head + "    store = AdapterStore(state_dir)\n" + body,
            hidden_tests=f"{_STORE_HEAD}from solution import {fn}\n\nfn = {fn}\n\n\n" + "\n\n".join(hidden),
        ))
    return tasks


# The pair keeps section 21's amended bars (80 checks); the stage-B cartridge
# alone is measured against the saved one, built without a prefix (64 checks).
PAIR_WORKS, PAIR_FAILS = 54, 36
ALONE_WORKS_LOSS, ALONE_FAILS_LOSS, ALONE_NEEDS_GAIN = 8, 16, 24
SEEDS22 = ("s0", "s1")


def _both(works, fails) -> str:
    return "works" if all(works) else "fails" if all(fails) else "partial"


def compacted_verdict(pair: Mapping[str, Mapping[str, Any]], alone: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Section 22.  ``pair``: task set 3, ``alone``: the stage-B tasks.  Every
    level needs both seeds.  Where compaction does not work, the uncompressed
    arm of the same shape says whether compaction is to blame."""
    p = {n: int(a["passed"]) for n, a in pair.items()}
    b = {n: int(a["passed"]) for n, a in alone.items()}
    levels, blame = {}, {}
    for shape in ("forward", "reversed"):
        got = [p[f"{s}:{shape}"] for s in SEEDS22]
        levels[shape] = _both([x >= PAIR_WORKS for x in got], [x <= PAIR_FAILS for x in got])
        if levels[shape] != "works":
            blame[shape] = "compaction" if p[f"full:{shape}"] >= PAIR_WORKS else "not_compaction_alone"
    refs = [b[f"{s}:saved_b"] for s in SEEDS22]
    loss = [r - b[f"{s}:b"] for r, s in zip(refs, SEEDS22)]
    if min(refs) - b["frozen"] < ALONE_NEEDS_GAIN:
        levels["alone"] = "uninformative"
    else:
        levels["alone"] = _both([x <= ALONE_WORKS_LOSS for x in loss], [x >= ALONE_FAILS_LOSS for x in loss])
        if levels["alone"] != "works":
            blame["alone"] = ("compaction" if max(refs) - b["full:b"] <= ALONE_WORKS_LOSS else "not_compaction_alone")
    return {
        "verdict": "recipe" if set(levels.values()) == {"works"} else "boundary",
        "levels": levels, "blame": blame,
        "gain_over_saved_pair": {s: p[f"{s}:forward"] - p[f"{s}:saved"] for s in SEEDS22},
        "alone_loss": dict(zip(SEEDS22, loss)),
    }
