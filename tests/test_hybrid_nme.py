"""Tests for NME adapter edit controller and paired-bootstrap gates."""

from __future__ import annotations

import numpy as np
import pytest

from nme.hybrid_nme import (
    AdapterEditState,
    AdapterNmeController,
    edit_gate,
    paired_bootstrap_ci,
    promotion_gate,
)


def test_adapter_nme_controller_action_sequence_and_rejection_retry() -> None:
    ctrl = AdapterNmeController()
    state = AdapterEditState(rank=2, max_rank=4, min_rank=1, horizon=5)
    actions = []
    for _ in range(8):
        action = ctrl.choose(state)
        actions.append(action)
        if action == "stop":
            break
        state.step += 1
        state.last_action = action
        if action == "tune":
            state.tune_count += 1
            state.last_accepted = True
        elif action == "grow_rank":
            state.rank += 2
            state.grown = True
            state.last_accepted = True
        elif action == "prune_rank":
            state.rank = max(state.min_rank, state.rank - 1)
            state.pruned = True
            state.last_accepted = True
    assert actions == ["tune", "grow_rank", "tune", "prune_rank", "stop"]

    s2 = AdapterEditState(rank=2, max_rank=4, min_rank=1, horizon=4)
    assert ctrl.choose(s2) == "tune"
    s2.step = 1
    s2.last_action = "tune"
    s2.tune_count = 1
    s2.last_accepted = False
    assert ctrl.choose(s2) == "tune"  # one retry after rejected tune
    s2.step = 2
    s2.last_action = "tune"
    s2.tune_count = 2
    s2.last_accepted = False
    assert ctrl.choose(s2) == "stop"
    assert s2.features().shape == (9,)


def test_paired_bootstrap_and_edit_promotion_gates() -> None:
    same = paired_bootstrap_ci([0, 0, 0], [0, 0, 0], n_boot=200, seed=0)
    assert same["mean_delta"] == 0.0 and same["ci_low"] == 0.0 and same["ci_high"] == 0.0
    better = paired_bootstrap_ci([0, 0, 0, 0], [1, 1, 1, 1], n_boot=200, seed=1)
    assert better["mean_delta"] == 1.0 and better["ci_low"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [1.0, 2.0])

    strict = edit_gate([0.0, 0.25, 0.5, 0.5], [0.25, 0.25, 0.75, 0.5], seed=2)
    assert strict.accepted and strict.reason == "strict_verifier_improvement"
    tie = edit_gate([0.5, 0.5], [0.5, 0.5], mode="strict", seed=2)
    assert not tie.accepted and tie.reason == "no_verifier_improvement"
    noninf = edit_gate([0.5, 0.5], [0.5, 0.5], mode="non_inferior", seed=2)
    assert noninf.accepted
    worse = edit_gate(
        [0.5, 0.5], [0.25, 0.25], mode="non_inferior", margin=0.01, seed=2
    )
    assert not worse.accepted
    ret = edit_gate(
        [0.5, 0.5], [0.75, 0.75], seed=2,
        current_retention=1.0, candidate_retention=1.2,
        retention_tolerance=0.1,
    )
    assert not ret.accepted and "retention_drop" in ret.reason

    # Promotion gate tolerates a small non-inferiority dip within margin.
    promo_ok = promotion_gate(
        [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.25, 0.5],
        margin=0.2, n_boot=2000, seed=3,
        current_retention=1.0, candidate_retention=1.01,
    )
    assert promo_ok.accepted and promo_ok.reason == "non_inferiority_bootstrap_pass"
    promo_bad = promotion_gate(
        [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0],
        margin=0.05, n_boot=2000, seed=3,
    )
    assert not promo_bad.accepted


def test_gates_fail_closed_on_nan_retention() -> None:
    from nme.hybrid_nme import edit_gate, promotion_gate

    cur, cand = [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]
    nan = float("nan")
    for mode in ("strict", "non_inferior"):
        dec = edit_gate(cur, cand, mode=mode, current_retention=nan, candidate_retention=0.0)
        assert not dec.accepted and dec.reason == "retention_unavailable"
    dec = edit_gate(
        cur, cand, current_retention=0.0, candidate_retention=0.0,
        current_retention_nll=0.1, candidate_retention_nll=nan,
        retention_nll_tolerance=0.15,
    )
    assert not dec.accepted and dec.reason == "retention_nll_unavailable"
    dec = promotion_gate(cur, cand, current_retention=0.0, candidate_retention=nan)
    assert not dec.accepted and dec.reason == "retention_unavailable"
    # Guards that are simply not supplied still leave the gate usable.
    assert edit_gate(cur, cand).accepted
    assert promotion_gate(cur, cand).accepted
