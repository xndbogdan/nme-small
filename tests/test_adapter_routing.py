"""Unit tests for the lexical stage router (nme.adapter_routing)."""

from __future__ import annotations

import pytest

from nme.adapter_routing import GENERAL, LexicalStageRouter, route_tokens


def test_route_tokens_keeps_identifiers_and_snake_case_parts() -> None:
    assert route_tokens("from nme.idle_sleep import AdapterStore, read_episodes(3)") == [
        "from", "nme", "idle_sleep", "idle", "sleep", "import", "adapterstore",
        "read_episodes", "read", "episodes",
    ]
    assert route_tokens("12 + 34 = ?") == []


KEYS = {
    "0": [
        "Write first_verified_id using read_episodes and SleepEpisode.verified",
        "Fix summarize_episode_log: count verified episodes from read_episodes",
    ],
    "1": [
        "Write next_generation using AdapterStore.active_info",
        "Fix apply_processed_batch: AdapterStore.load_processed and mark_processed",
    ],
    GENERAL: [
        "def has_close_elements(numbers, threshold): check if two numbers are closer",
        "What does Python's sorted() return for a list of tuples?",
    ],
}


def test_router_sends_unseen_prompts_to_the_stage_sharing_their_identifiers() -> None:
    router = LexicalStageRouter(KEYS)
    assert router.labels == ["0", "1", GENERAL]
    assert router.route("Implement total_verified_tests with read_episodes") == "0"
    assert router.route("Implement processed_snapshot with AdapterStore.load_processed") == "1"
    assert router.route("def below_zero(operations): detect when the numbers balance falls") == GENERAL
    # No known term at all: frozen base.
    assert router.route("zzz qqq") == GENERAL
    assert router.route("") == GENERAL
    scores = router.scores("AdapterStore")
    assert scores["1"] > 0.0 and scores["0"] == 0.0


def test_router_is_deterministic_and_fingerprints_its_keys() -> None:
    a, b = LexicalStageRouter(KEYS), LexicalStageRouter(dict(reversed(list(KEYS.items()))))
    prompts = ["read_episodes", "AdapterStore", "numbers", "verified AdapterStore"]
    assert [a.route(p) for p in prompts] == [b.route(p) for p in prompts]
    assert a.fingerprint() == b.fingerprint()
    more = dict(KEYS)
    more["1"] = KEYS["1"] + ["Write replay_pair_count using AdapterStore"]
    assert LexicalStageRouter(more).fingerprint() != a.fingerprint()
    assert a.describe()["classes"] == {"0": 2, "1": 2, GENERAL: 2}


def test_router_ties_go_to_the_first_label_and_empty_classes_are_dropped() -> None:
    router = LexicalStageRouter({"0": ["alpha"], "1": ["alpha"], "2": []})
    assert router.labels == ["0", "1"]
    assert router.route("alpha") == "0"
    # Matching nothing means the frozen base, even without a general class.
    assert router.route("beta") == GENERAL
    with pytest.raises(ValueError, match="at least one class"):
        LexicalStageRouter({"0": []})
