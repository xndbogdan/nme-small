"""NME adapter-edit controller and paired-bootstrap promotion gate.

Provides:
  * ``AdapterNmeController``: edit-loop state machine over adapter primitives
    ``tune``, ``grow_rank``, ``prune_rank``, ``stop``.
  * ``paired_bootstrap_ci``: paired task/check bootstrap confidence interval.
  * ``edit_gate``: real-verifier gate for a candidate edit (strict improvement
    or non-inferiority for function-preserving/pruning edits).
  * ``promotion_gate``: larger paired-bootstrap non-inferiority gate used after
    edit acceptance/probation so valid adapter updates reliably survive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

ADAPTER_ACTIONS = ("tune", "grow_rank", "prune_rank", "stop")


@dataclass
class AdapterEditState:
    step: int = 0
    horizon: int = 5
    rank: int = 2
    max_rank: int = 4
    min_rank: int = 1
    tune_count: int = 0
    grown: bool = False
    pruned: bool = False
    last_action: str = ""
    last_accepted: bool = False
    dev_score: float = 0.0
    dev_pass_rate: float = 0.0
    retention_loss: float = 0.0
    retention_delta: float = 0.0

    def features(self) -> np.ndarray:
        return np.asarray(
            [
                self.step / max(1, self.horizon),
                self.rank / max(1, self.max_rank),
                min(1.0, self.tune_count / 2.0),
                1.0 if self.grown else 0.0,
                1.0 if self.pruned else 0.0,
                1.0 if self.last_accepted else 0.0,
                float(self.dev_score),
                float(self.dev_pass_rate),
                float(self.retention_delta),
            ],
            dtype=np.float64,
        )


class AdapterNmeController:
    """Small deterministic NME edit-loop controller for adapter streams.

    Sequence under accepted edits: ``tune -> grow_rank -> tune -> prune_rank ->
    stop``. If the first tune is rejected, it retries one tune before either
    growing and tuning or stopping; accepted edits are promoted by the caller
    only after the independent real-verifier/promotion gates pass.
    """

    name = "nme_adapter_edit_loop"

    def choose(self, state: AdapterEditState) -> str:
        if state.step >= state.horizon:
            return "stop"
        if state.last_action == "prune_rank":
            return "stop"
        if state.last_action == "grow_rank":
            return "tune"
        if state.last_action == "tune":
            if state.last_accepted and not state.grown and state.rank < state.max_rank:
                return "grow_rank"
            if state.tune_count >= 2:
                if (
                    not state.pruned
                    and state.rank > state.min_rank
                    and state.last_accepted
                ):
                    return "prune_rank"
                return "stop"
            return "tune"
        # Initial action (or reset state).
        if state.tune_count == 0:
            return "tune"
        if not state.grown and state.rank < state.max_rank:
            return "grow_rank"
        return "tune"


def paired_bootstrap_ci(
    current: Iterable[float],
    candidate: Iterable[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap CI for mean(candidate - current) over aligned checks."""
    cur = np.asarray(list(current), dtype=np.float64)
    cand = np.asarray(list(candidate), dtype=np.float64)
    if len(cur) != len(cand):
        raise ValueError("paired bootstrap requires equal-length arrays")
    n = len(cur)
    if n == 0:
        return {"n": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diff = cand - cur
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": int(n),
        "mean_delta": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


@dataclass
class GateDecision:
    accepted: bool
    reason: str
    stats: dict


def edit_gate(
    current_checks: Iterable[float],
    candidate_checks: Iterable[float],
    *,
    mode: str = "strict",
    margin: float = 0.0,
    n_boot: int = 2000,
    seed: int = 0,
    current_retention: float | None = None,
    candidate_retention: float | None = None,
    retention_tolerance: float = 0.05,
    current_retention_nll: float | None = None,
    candidate_retention_nll: float | None = None,
    retention_nll_tolerance: float | None = None,
) -> GateDecision:
    """Real-verifier edit gate.

    ``strict`` requires candidate mean check score > current and paired
    bootstrap lower bound >= -margin (default 0). ``non_inferior`` permits a
    tie (for function-preserving rank growth or pruning) while rejecting
    regressions beyond ``margin``. The primary retention metric (lower is
    better) may not rise more than ``retention_tolerance``; an optional second
    retention NLL guard may not rise more than ``retention_nll_tolerance``.
    A retention metric that is passed but NaN/inf rejects the edit.
    """
    stats = paired_bootstrap_ci(
        current_checks, candidate_checks, n_boot=n_boot, seed=seed
    )
    if current_retention is not None and candidate_retention is not None:
        ret_delta = float(candidate_retention - current_retention)
        stats["retention_delta"] = ret_delta
        if not np.isfinite(ret_delta):
            # A missing/NaN retention metric must fail closed, not pass.
            return GateDecision(False, "retention_unavailable", stats)
        if ret_delta > float(retention_tolerance):
            return GateDecision(
                False, f"retention_drop>{retention_tolerance:.3f}", stats
            )
    else:
        ret_delta = 0.0
    if (
        current_retention_nll is not None
        and candidate_retention_nll is not None
        and retention_nll_tolerance is not None
    ):
        ret_nll_delta = float(candidate_retention_nll - current_retention_nll)
        stats["retention_nll_delta"] = ret_nll_delta
        if not np.isfinite(ret_nll_delta):
            return GateDecision(False, "retention_nll_unavailable", stats)
        if ret_nll_delta > float(retention_nll_tolerance):
            return GateDecision(
                False, f"retention_nll_drop>{retention_nll_tolerance:.3f}", stats
            )
    if mode == "strict":
        if stats["mean_delta"] <= 0.0:
            return GateDecision(False, "no_verifier_improvement", stats)
        if stats["ci_low"] < -float(margin):
            return GateDecision(
                False, f"bootstrap_lower<{(-float(margin)):.3f}", stats
            )
        return GateDecision(True, "strict_verifier_improvement", stats)
    if mode == "non_inferior":
        if stats["mean_delta"] < -float(margin) - 1e-12:
            return GateDecision(False, "mean_regression", stats)
        if stats["ci_low"] < -float(margin):
            return GateDecision(
                False, f"bootstrap_lower<{(-float(margin)):.3f}", stats
            )
        return GateDecision(True, "non_inferior", stats)
    raise ValueError(f"unknown gate mode: {mode!r}")


def promotion_gate(
    current_checks: Iterable[float],
    candidate_checks: Iterable[float],
    *,
    margin: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    current_retention: float | None = None,
    candidate_retention: float | None = None,
    retention_tolerance: float = 0.05,
    current_retention_nll: float | None = None,
    candidate_retention_nll: float | None = None,
    retention_nll_tolerance: float | None = None,
) -> GateDecision:
    """Larger paired-bootstrap probation/promotion gate.

    Uses a non-inferiority margin (default .05) and paired bootstrap over all
    available checks so a valid adapter update is not rolled back to v0 because
    of small-sample noise, while genuine regressions still fail. An optional
    retention NLL guard rejects updates whose capability NLL rises too much.
    """
    stats = paired_bootstrap_ci(
        current_checks, candidate_checks, n_boot=n_boot, seed=seed
    )
    if current_retention is not None and candidate_retention is not None:
        ret_delta = float(candidate_retention - current_retention)
        stats["retention_delta"] = ret_delta
        if not np.isfinite(ret_delta):
            # A missing/NaN retention metric must fail closed, not pass.
            return GateDecision(False, "retention_unavailable", stats)
        if ret_delta > float(retention_tolerance):
            return GateDecision(
                False, f"retention_drop>{retention_tolerance:.3f}", stats
            )
    if (
        current_retention_nll is not None
        and candidate_retention_nll is not None
        and retention_nll_tolerance is not None
    ):
        ret_nll_delta = float(candidate_retention_nll - current_retention_nll)
        stats["retention_nll_delta"] = ret_nll_delta
        if not np.isfinite(ret_nll_delta):
            return GateDecision(False, "retention_nll_unavailable", stats)
        if ret_nll_delta > float(retention_nll_tolerance):
            return GateDecision(
                False, f"retention_nll_drop>{retention_nll_tolerance:.3f}", stats
            )
    if stats["ci_low"] < -float(margin):
        return GateDecision(
            False, f"bootstrap_lower<{(-float(margin)):.3f}", stats
        )
    if stats["mean_delta"] < -float(margin):
        return GateDecision(False, "mean_regression", stats)
    return GateDecision(True, "non_inferiority_bootstrap_pass", stats)
