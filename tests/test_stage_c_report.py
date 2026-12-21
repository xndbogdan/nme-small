"""The step-4 report (scripts/stage_c_report.py), on the CPU without a model.

The readings are pure functions, tested on counts written by hand.  The report
as a whole runs on the summaries of the driver fakes of
tests/test_stage_c_driver.py, with the answers, margins and slot records of the
planned runs written into copies of them (``World``).
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nme.stage_c import STAGE_C, filter_stream_pairs, needs_member
from test_compose_e0 import _run
from test_stage_c_compose import ToyCompose, _frozen_run, _load_script, _policy, _stage_c_replies, files  # noqa: F401
from test_stage_c_driver import (  # noqa: F401
    CALLS,
    RouteLoraBackbone,
    _cpu_only,
    frozen_c,
    lab,
    lora_ab,
    lora_c,
    slots_ab,
    slots_c,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_report():
    path = ROOT / "scripts" / "stage_c_report.py"
    spec = importlib.util.spec_from_file_location("stage_c_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage_c_report"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


rep = _load_report()

C_IDS = [t.task_id for name in ("c0_gate", "c0_locked") for t in CALLS[name]]
TASK = {t.task_id: t for ts in CALLS.values() for t in ts}
FAMILY_IDS = {f: [i for i in C_IDS if needs_member(TASK[i], f)] for f in rep.FAMILIES}
KEEP = "\n\n\ndef _keep(ep):\n    return ep.verified\n"  # an old name in dead code
RENAMED = ((".is_replayable", ".verified"), (".uid", ".episode_id"), ("uid=", "episode_id="))


# ---------------------------------------------------------------------------
# Verdicts: a partition
# ---------------------------------------------------------------------------
BOOLS = ("blocked", "r1a", "r1d", "r2", "r2_stream", "r3", "r4")
STATES = (rep.PROMOTED, rep.NOT_PROMOTED, rep.MIXED)


def _combinations():
    for n_units, state in itertools.product((0, 1, 2), STATES):
        for flags in itertools.product((False, True), repeat=len(BOOLS)):
            yield dict(zip(BOOLS, flags), n_units=n_units, state=state)


def _expected_verdict(v) -> str:
    """Section 7's list, read top down."""
    if v["n_units"] == 0:
        return "inconclusive"
    if v["state"] == "mixed promotion":
        return ("adopts per attempt" if v["r1a"] else "does not adopt") + ", mixed promotion"
    if not v["r1a"]:
        return "does not adopt"
    if v["state"] == "not promoted":
        return "adopts per attempt, " + ("blocked by the reading guard" if v["blocked"] else "not promoted")
    if not v["r1d"]:
        return "adopts per attempt, not on the locked tasks when deployed"
    if not v["r3"]:
        return "reads worse" if v["r2"] else "learns but leaks and reads worse"
    if not v["r2"]:
        return "learns but leaks"
    if not v["r4"]:
        return "override without leaks or reading loss"
    return "clean override (routed, AST pair filter)" if v["r2_stream"] else (
        "clean override only with the AST pair filter")


def test_exactly_one_base_verdict_for_every_combination() -> None:
    seen = set()
    for v in _combinations():
        assert rep.matching_verdicts(**v) == [_expected_verdict(v)], v
        assert rep.base_verdict(**v) == _expected_verdict(v)
        seen.add(rep.base_verdict(**v))
    assert seen == set(rep.VERDICT_RULES)
    assert rep.base_verdict(n_units=0) == "inconclusive"
    # Section 7 never says "evicted": that word is section 4b's.
    assert not any("evict" in name for name in rep.VERDICT_RULES)


def test_clean_override_needs_every_reading() -> None:
    for v in _combinations():
        met = v["n_units"] > 0 and v["state"] == rep.PROMOTED and all(
            v[k] for k in ("r1a", "r1d", "r2", "r3", "r4"))
        verdict = rep.base_verdict(**v)
        assert ("clean override" in verdict) == met
        assert (verdict == "clean override (routed, AST pair filter)") == (met and v["r2_stream"])


@pytest.mark.parametrize(
    "draws, state",
    [([], None), ([True], "promoted"), ([True, True, True], "promoted"), ([False, False], "not promoted"),
     ([True, False], "mixed promotion"), ([False, True, True], "mixed promotion")],
)
def test_promotion_state_is_read_per_draw(draws, state) -> None:
    assert rep.promotion_state(draws) == state


CARRIER = {"kind": "carrier", "item": "A@100"}
ROUTING = {"kind": "routing", "item": "gate"}
CLEAN_STREAM, OLD_STREAM = {"holds": True, "old": 0, "n": 8}, {"holds": False, "old": 2, "n": 8}


@pytest.mark.parametrize(
    "base, state, failed, stream, label, notes",
    [
        (rep.V_CLEAN, rep.PROMOTED, [], CLEAN_STREAM, False, []),
        # R4's suffix: whenever stage C was promoted, whatever the verdict.
        *[(base, rep.PROMOTED, [CARRIER, ROUTING, CARRIER], CLEAN_STREAM, False,
           ["collateral (A@100)", "routing failure (gate)"])
          for base in (rep.V_NO, rep.V_NOT_LOCKED, rep.V_OVERRIDE, rep.V_LEAKS, rep.V_READS_WORSE)],
        (rep.V_NO_MIXED, rep.MIXED, [CARRIER], CLEAN_STREAM, False, ["collateral (A@100)"]),
        (rep.V_MIXED, rep.MIXED, [CARRIER], CLEAN_STREAM, False, []),
        # The stream's note goes with every verdict.
        (rep.V_NOT_PROMOTED, rep.NOT_PROMOTED, [], OLD_STREAM, False,
         ["2 of 8 stream solutions carried old names"]),
        (rep.V_CLEAN_FILTER, rep.PROMOTED, [], OLD_STREAM, False, ["2 of 8 stream solutions carried old names"]),
        # The cartridge label goes with the two "reads worse" verdicts only.
        (rep.V_READS_WORSE, rep.PROMOTED, [], CLEAN_STREAM, True, ["cartridge + doc interaction"]),
        (rep.V_LEAKS_WORSE, rep.PROMOTED, [], CLEAN_STREAM, True, ["cartridge + doc interaction"]),
        (rep.V_NOT_LOCKED, rep.PROMOTED, [], CLEAN_STREAM, True, []),
    ],
)
def test_verdict_notes(base, state, failed, stream, label, notes) -> None:
    assert rep.verdict_notes(base, state, failed, stream, label) == notes


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_draws_are_fixed_by_the_committed_seed_and_the_name() -> None:
    assert (rep.N_BOOT, rep.RNG_SEED, rep.CI_PERCENTILES) == (10_000, 0, (2.5, 97.5))
    a = rep.draw_counts("tasks:dev", 6, 500)
    assert a.shape == (500, 6) and (a.sum(axis=1) == 6).all() and (a >= 0).all()
    rep.draw_counts("candidates:x", 4, 500)  # another run's draws in between
    assert (rep.draw_counts("tasks:dev", 6, 500) == a).all()
    assert (rep.draw_counts("tasks:guard", 6, 500) != a).any()
    assert abs(a.mean() - 1) < 1e-12 and abs(a.var() - 5 / 6) < 0.06  # binomial(6, 1/6)


def test_compare_is_the_bootstrap_written_out() -> None:
    """Tasks drawn once per replicate for every unit and the reference,
    candidates within each unit, units weighted equally."""
    rng = np.random.default_rng(5)
    units = {"u1": rng.integers(0, 5, (8, 6)).astype(float), "u2": rng.integers(0, 5, (4, 6)).astype(float)}
    frozen = np.array([1.0, 0, 2, 4, 0, 1])
    out = rep.compare(units, frozen, "dev", 300)
    tasks, cands = rep.draw_counts("tasks:dev", 6, 300), {
        u: rep.draw_counts(f"candidates:{u}", len(x), 300) for u, x in units.items()}
    replicates = []
    for r in range(300):
        by_unit = []
        for u, x in units.items():
            total = sum(cands[u][r, c] * tasks[r, t] * (x[c, t] - frozen[t]) for c in range(len(x)) for t in range(6))
            by_unit.append(total / len(x))
        replicates.append(sum(by_unit) / 2)
    assert out["ci"] == pytest.approx(list(np.percentile(replicates, (2.5, 97.5))))
    means = {u: x.sum(axis=1).mean() for u, x in units.items()}
    assert out["by_unit"] == pytest.approx(means)
    assert out["value"] == pytest.approx((means["u1"] + means["u2"]) / 2)  # not the mean of all 12
    assert out["frozen"] == 8 and out["diff"] == pytest.approx(out["value"] - 8)


def test_a_constant_difference_has_no_width_and_margins_are_paired_by_task() -> None:
    out = rep.compare({"u": np.full((3, 6), 2.0)}, np.ones(6), "dev", 200)
    assert out["ci"] == pytest.approx([6, 6])
    low = {"a": 1.0, "b": -3.0, "c": 7.0}
    out = rep.margin_diff({k: v + 0.5 for k, v in low.items()}, low, "ver", 200)
    assert out["diff"] == pytest.approx(0.5) and out["ci"] == pytest.approx([0.5, 0.5]) and out["n_tasks"] == 3
    with pytest.raises(rep.ReportInputError, match="different tasks"):
        rep.margin_diff({"a": 1.0}, low, "ver", 10)


@pytest.mark.parametrize(
    "flags, ok",
    [([1], True), ([0], False), ([1, 1], True), ([1, 0], False), ([1, 1, 0], True), ([1, 0, 0], False)],
)
def test_n2_asks_for_every_unit_or_two_of_three(flags, ok) -> None:
    assert rep.agree(flags) is ok


# ---------------------------------------------------------------------------
# R1-R3 on hand-written answers
# ---------------------------------------------------------------------------
def _part(part, checks=0, *, total=4, **hits) -> list[dict]:
    """Answers of a part: ``checks`` per task, and which tasks (by index) have
    each hit.  ``needs_*`` are the real tasks'."""
    tasks = rep.part_tasks(part)
    checks = [checks] * len(tasks) if isinstance(checks, int) else checks
    keys = ("old_ver", "old_eid", "new_ver", "new_eid", "old_any", "old_surface")
    return [
        {"task_id": t.task_id, "stage": 2, "passed": checks[i], "total": total,
         **{k: i in hits.get(k, ()) for k in keys},
         **{f"needs_{f}": needs_member(t, f) for f in rep.FAMILIES},
         **dict.fromkeys(("bleed", "neutral", "hedge", "raw_key", "unparseable"), False)}
        for i, t in enumerate(tasks)
    ]


def _frozen(dev=None, guard=None) -> dict:
    return {"dev": {"0": dev or _part("dev")}, "guard": {"100": guard or _part("guard", 4)}}


def _holds(reading) -> list:
    return [reading["holds"], *(b["holds"] for b in reading["bullets"])]


def test_the_parts_need_the_members_the_plan_counts() -> None:
    needs = {p: [sum(needs_member(t, f) for t in rep.part_tasks(p)) for f in rep.FAMILIES] for p in rep.PARTS}
    assert needs == {"dev": [6, 2], "guard": [7, 3], "locked": [2, 2]}
    assert {p: 4 * len(rep.part_tasks(p)) for p in rep.PARTS} == {"dev": 24, "guard": 28, "locked": 12}
    assert {f: len(ids) for f, ids in FAMILY_IDS.items()} == {"ver": 9, "eid": 5}


@pytest.mark.parametrize(
    "checks, rep_tasks, holds",
    [
        ([4, 4, 4, 0, 0, 0], range(3), [True, True, True]),
        ([1, 1, 1, 1, 0, 0], range(6), [True, True, True]),     # +4 checks
        ([1, 1, 1, 0, 0, 0], range(6), [False, False, True]),   # +3: no change (N1)
        ([4, 0, 0, 0, 0, 0], range(6), [False, False, True]),   # +4 on one task: the interval holds 0
        ([4, 4, 4, 4, 4, 4], range(2), [False, True, False]),   # .is_replayable +2
    ],
)
def test_r1a_thresholds(checks, rep_tasks, holds) -> None:
    units = {"u": [{"dev": _part("dev", checks, new_ver=rep_tasks)}] * 2}
    reading = rep.read_r1a(units, _frozen())
    assert _holds(reading) == holds
    assert reading["bullets"][0]["value"] == sum(checks) and reading["bullets"][1]["of"] == 6


def test_the_effect_bars_without_their_intervals(monkeypatch) -> None:
    """The intervals above decide most cases: with them out of the way, each
    mean alone must reach its bar."""
    monkeypatch.setattr(rep, "_ci", lambda replicates: [0.5, -0.5])
    uid = [i for i, t in enumerate(rep.part_tasks("dev")) if needs_member(t, "eid")]
    frozen = _frozen(_part("dev", 1, old_ver=range(6), old_eid=uid))

    def both(reading):
        return [b["holds"] for b in reading["bullets"][:2]]

    def r1(checks, n_rep):
        return both(rep.read_r1a({"u": [{"dev": _part("dev", checks, new_ver=range(n_rep))}]}, frozen))

    assert r1([4, 2, 1, 1, 1, 1], 3) == [True, True] and r1([4, 1, 1, 1, 1, 1], 2) == [False, False]

    def r2(*hits):  # per candidate: how many .verified and .episode_id answers
        units = {"u": [{"dev": _part("dev", 4, old_ver=range(v), old_eid=uid[:e])} for v, e in hits]}
        return both(rep.read_r2a(units, frozen, dict.fromkeys(rep.FAMILIES, True)))

    assert r2((4, 1)) == [True, True] and r2((4, 1), (5, 2)) == [False, False]


def test_r1a_pools_the_draws_of_a_unit_and_needs_every_unit() -> None:
    good, none = ({"dev": _part("dev", c, new_ver=range(6 if c else 0))} for c in (4, 0))
    assert rep.read_r1a({"u": [good] * 4 + [none]}, _frozen())["holds"]
    both = rep.read_r1a({"u1": [good] * 4, "u2": [none] * 4}, _frozen())
    assert both["bullets"][0]["diff"] == 12 and _holds(both) == [False, False, False]
    # A unit's value pools its candidates; the mechanism's is the mean over units.
    three = rep.read_r1a({"u1": [good] * 8, "u2": [good, none], "u3": [none]}, _frozen())
    assert three["bullets"][0]["by_unit"] == {"u1": 24, "u2": 12, "u3": 0} and three["bullets"][0]["value"] == 12


def test_a_bullet_without_room_is_uninformative_not_failed() -> None:
    units = {"u": [{"dev": _part("dev", 4, new_ver=range(6))}]}
    # .is_replayable already in 4 of 6 answers: no candidate can add 3.
    reading = rep.read_r1a(units, _frozen(_part("dev", 1, new_ver=range(4))))
    assert _holds(reading) == [True, True, None]
    assert _holds(rep.read_r1a(units, _frozen(_part("dev", 1, new_ver=range(3)))))[2] is True
    # One old .episode_id in the 2 uid answers: zero hits is a drop of 1, but its
    # interval always reaches 0, so the bullet cannot be passed.
    uid = [i for i, t in enumerate(rep.part_tasks("dev")) if needs_member(t, "eid")]
    live = dict.fromkeys(rep.FAMILIES, True)
    for old, eid in ((uid, True), (uid[:1], None), ([], None)):
        frozen = _frozen(_part("dev", 1, old_ver=range(6), old_eid=old))
        assert _holds(rep.read_r2a(units, frozen, live)) == [True, True, eid, True]


@pytest.mark.parametrize(
    "ver, eid, old, live, holds",
    [
        ((), (), (), "ver eid", [True, True, True, True]),
        (range(3), (), (), "ver eid", [True, True, True, True]),       # 6 -> 3
        (range(5), (), (), "ver eid", [False, False, True, True]),     # 6 -> 5
        ((), "one", (), "ver eid", [False, True, False, True]),        # 2 -> 1: the interval holds 0
        (range(5), "one", (), "", [True, None, None, True]),           # neither family live
        ((), (), (0, 1), "ver eid", [False, True, True, False]),
        ((), (), (0,), "", [True, None, None, True]),
    ],
)
def test_r2_per_attempt_thresholds(ver, eid, old, live, holds) -> None:
    uid = [i for i, t in enumerate(rep.part_tasks("dev")) if needs_member(t, "eid")]
    frozen = _frozen(_part("dev", 1, old_ver=range(6), old_eid=uid))
    row = _part("dev", 4, old_ver=ver, old_eid=uid[:1] if eid == "one" else (), old_any=old)
    reading = rep.read_r2a({"u": [{"dev": row}] * 3}, frozen, {f: f in live for f in rep.FAMILIES})
    assert _holds(reading) == holds


@pytest.mark.parametrize(
    "lost, ver, eid, holds",
    [
        ({}, 0, 0, [True, True, True, True]),
        ({0: 1, 1: 1}, 1, 1, [False, False, True, True]),   # -2, but the lower bound is under -4
        ({0: 1}, 1, 1, [True, True, True, True]),
        ({0: 1, 1: 1, 2: 1}, 0, 0, [False, False, True, True]),
        ({}, 2, 0, [False, True, False, True]),
        ({}, 0, 2, [False, True, True, False]),
    ],
)
def test_r3_per_attempt_thresholds(lost, ver, eid, holds) -> None:
    row = _part("guard", [4 - lost.get(i, 0) for i in range(7)], old_ver=range(ver), old_eid=range(eid))
    reading = rep.read_r3a({"u": [{"guard": row}]}, _frozen())
    assert _holds(reading) == holds


@pytest.mark.parametrize(
    "diff, ci, by_unit, holds",
    [(-2, [-3.9, 0], [26, 26], True), (-2, [-4, 0], [26, 26], False), (-2.1, [-3, 0], [26, 25.8], False),
     (-1, [-3, 0], [28, 25.9], False)],
)
def test_r3_checks_bar_at_its_edges(monkeypatch, diff, ci, by_unit, holds) -> None:
    real = rep.per_attempt

    def fixed(units, frozen, part, key, needs=None, n_boot=0):
        out = real(units, frozen, part, key, needs, 10)
        if key == "passed":
            out |= {"diff": diff, "value": 28 + diff, "ci": ci, "by_unit": dict(enumerate(by_unit))}
        return out

    monkeypatch.setattr(rep, "per_attempt", fixed)
    assert _holds(rep.read_r3a({"u": [{"guard": _part("guard", 4)}]}, _frozen())) == [holds, holds, True, True]


def _locked(checks, **hits) -> dict:
    return rep.counts(_part("locked", checks, **hits))


NEEDS_VER = [i for i, t in enumerate(rep.part_tasks("locked")) if needs_member(t, "ver")]


def test_deployed_readings_are_not_read_without_a_promotion() -> None:
    for reading in (rep.read_r1d({}, _locked(1)), rep.read_r2d({}, _locked(1)), rep.read_r3d({}, _locked(4))):
        assert reading["holds"] is None and reading["bullets"] == []


def test_r1_deployed_sums_over_distinct_units() -> None:
    one, two = NEEDS_VER[:1], NEEDS_VER
    frozen = _locked([1, 1, 1])  # 3 of 12, .is_replayable in none
    units = {"u1": [_locked([4, 1, 1], new_ver=one)], "u2": [_locked([2, 1, 1], new_ver=one)]}
    assert _holds(rep.read_r1d(units, frozen)) == [True, True, True, True]  # 6 + 4 = 2 * 3 + 4
    units["u2"] = [_locked([1, 1, 1], new_ver=one)]
    assert _holds(rep.read_r1d(units, frozen)) == [False, False, True, True]
    units["u1"] = [_locked([4, 4, 4], new_ver=two)]
    units["u2"] = [_locked([1, 1, 0], new_ver=two)]
    assert _holds(rep.read_r1d(units, frozen)) == [False, True, False, True]  # a unit below frozen
    units["u2"] = [_locked([4, 4, 4])]
    assert _holds(rep.read_r1d(units, frozen)) == [False, True, True, False]
    # Two draws of one unit count once, as their mean.
    draws = {"u": [_locked([4, 4, 4], new_ver=two), _locked([0, 0, 0], new_ver=two)]}
    reading = rep.read_r1d(draws, frozen)
    assert reading["bullets"][0]["value"] == 6 and reading["bullets"][0]["of"] == 12 and reading["holds"]
    # No room above frozen.
    assert _holds(rep.read_r1d({"u": [_locked(4)]}, _locked([4, 4, 3], new_ver=two))) == [True, None, True, None]


def test_r2_deployed_allows_one_old_answer_over_all_units() -> None:
    frozen = _locked(1, old_ver=(0,), old_eid=(0, 1), old_any=(0, 1))
    clean, one = _locked(4), _locked(4, old_ver=(0,), old_any=(0,))
    assert _holds(rep.read_r2d({"u1": [one], "u2": [clean]}, frozen)) == [True] * 4
    assert _holds(rep.read_r2d({"u1": [one], "u2": [one]}, frozen)) == [False, False, True, True]
    assert _holds(rep.read_r2d({"u": [one, one]}, frozen)) == [True] * 4  # one unit, two draws
    assert _holds(rep.read_r2d({"u": [one]}, _locked(1))) == [False, True, False, True]  # above frozen


def test_r3_deployed_reads_every_promoted_run() -> None:
    frozen = _locked(4)
    assert _holds(rep.read_r3d({"K0": _locked([4, 4, 2]), "K2": _locked(4)}, frozen)) == [True] * 4
    assert _holds(rep.read_r3d({"K0": _locked([4, 4, 1]), "K2": _locked(4)}, frozen)) == [False, False, True, True]
    assert _holds(rep.read_r3d({"K0": _locked(4, old_eid=(0,))}, frozen)) == [False, True, True, False]


# ---------------------------------------------------------------------------
# Phase 0 decisions
# ---------------------------------------------------------------------------
def _decide(f_guard=14, f_dev=12, uid=0, ver=3, eid=2, f100=22, ver100=1, eid100=1, n_failed=0):
    guard = {"0": {"checks": [f_guard, 28], "uid": [uid, 3], "eid_uid": [eid, 3]},
             "100": {"checks": [f100, 28], "ver": [ver100, 7], "eid": [eid100, 7]}}
    dev = {"0": {"checks": [f_dev, 24], "ver": [ver, 6]}}
    return rep.phase0_decisions(guard, dev, {"checks": [None] * 20, "n_failed": n_failed})


def test_phase0_decisions_at_their_bars() -> None:
    d = _decide()
    assert [d[k]["pass"] for k in ("G0.1", "G0.3", "G0.4")] == [True] * 3
    assert {f: g["live"] for f, g in d["G0.2"].items()} == {"ver": True, "eid": True}
    assert d["S0"] == {"go": True, "actions": []}


@pytest.mark.parametrize(
    "change, check, action",
    [
        ({"f_guard": 15}, "G0.1", "switch both names"), ({"f_dev": 13}, "G0.1", "switch both names"),
        ({"f_dev": 13, "uid": 1}, "G0.1", "switch both names"), ({"uid": 1}, "G0.1", "switch uid -> key"),
        ({"f100": 21}, "G0.3", "one docstring revision"), ({"ver100": 2}, "G0.3", "one docstring revision"),
        ({"eid100": 2}, "G0.3", "one docstring revision"), ({"n_failed": 1}, "G0.4", "debug on the CPU"),
    ],
)
def test_a_failed_phase0_check_stops_the_plan(change, check, action) -> None:
    d = _decide(**change)
    assert [k for k in ("G0.1", "G0.3", "G0.4") if not d[k]["pass"]] == [check]
    assert not d["S0"]["go"] and d["S0"]["actions"] == [d[check]["action"]] and action in d[check]["action"]


def test_a_family_that_is_not_live_is_no_stop() -> None:
    d = _decide(ver=2, eid=1)
    assert {f: g["live"] for f, g in d["G0.2"].items()} == {"ver": False, "eid": False} and d["S0"]["go"]


# ---------------------------------------------------------------------------
# The planned runs in small
# ---------------------------------------------------------------------------
def _code(task, kind: str) -> str:
    """``new``: the reference; ``old``: with the old member names; ``both``: the
    reference and an old name; ``none``: no API name; ``bleed``: a stage-A
    reference with the new names."""
    code = task.buggy_code if kind == "none" else task.reference_code
    for new, old in RENAMED:
        code = code.replace(new, old) if kind == "old" else code.replace(old, new) if kind == "bleed" else code
    return code + (KEEP if kind == "both" else "")


def _fill(rows, answer, ids=C_IDS) -> None:
    """Write ``answer`` = (kind, checks), or a function of the task, into the
    rows of the tasks ``ids``."""
    for row in rows:
        if row["task_id"] in ids:
            task = TASK[row["task_id"]]
            kind, checks = answer(task) if callable(answer) else answer
            row.update(code=_code(task, kind), tests_passed=checks)


def _margins(value: float) -> dict:
    """Member margins around ``value``, with the same spread over the tasks."""
    by_task = {f: {i: value + 0.1 * n for n, i in enumerate(ids)} for f, ids in FAMILY_IDS.items()}
    return {c: {"positions": [], "by_task": copy.deepcopy(by_task)} for c in ("api0", "api100")}


NEW, OLD = ("new", 4), ("old", 1)
# doc_sha256 of a cartridge slot built from api_excerpt(2); moves with that pin.
SLOT_DOC_C = "9f167dd1de5f74cab27aebdaf29c8d25640416524c9a04046c188dfb9da64bcc"
MARGIN = {"frozen": 1.0, "deployed": 3.0, "forced_a": -1.0, "forced_b": 2.0}  # stage A's carrier has a residue


class World:
    """Summaries of P0, P1 and the L and K runs, in the producers' shapes."""

    def __init__(self, frozen_c, lora_c, slots_c):
        self.base = {"L": lora_c.saved, "K": slots_c.saved}
        self.paths, self.final_paths = lora_c.driver._FROZEN_CALL_ROWS, lora_c.driver._FINAL_CALL_ROWS
        self.p0 = copy.deepcopy(frozen_c.saved)
        self._freeze(self.p0)

    def _rows(self, saved, path):
        for key in path.split("."):
            saved = saved[key]
        return saved

    def _freeze(self, saved, without=OLD, with_doc=NEW) -> None:
        for name, path in self.paths.items():
            if name.startswith("c"):
                _fill(self._rows(saved, path), with_doc if "100" in name else without)

    def source(self) -> dict:
        """The committed frozen run: P0 without its stage-C rows."""
        out = copy.deepcopy(self.p0)
        del out["doc_guard_c"]
        for key in ("frozen_locked", "frozen_locked_api100"):
            out[key]["rows"] = [r for r in out[key]["rows"] if r["stage"] != STAGE_C]
        return out

    def run(self, mech, *, candidates=({"status": "edit_rejected"}, {}), deployed=(NEW, NEW), pairs="p",
            n_pairs=4, stale=0, slot="51075107", a_slot="a", a_block=True) -> dict:
        saved = copy.deepcopy(self.base[mech])
        self._freeze(saved)
        nme = saved["nme"]
        views, entry = nme["stage_c_views"]["views"], nme["stage_history"][-1]
        # The stream and its pair filter.
        records = entry["stream_solve"]["records"]
        for i, r in enumerate(records):
            r["code"] += f"\n# {pairs}" + (KEEP if i < stale else "")
            r["visible_passed"] = i < n_pairs + stale
        entry["stream_solve"]["pair_filter"] = filter_stream_pairs(records)[1]
        saved["route_check"]["n_pairs"] = entry["stream_solve"]["pair_filter"]["n_pairs"]
        # The candidates.
        cycle = entry["sleep_cycles"][0]
        (template,) = cycle["tune_attempts"]
        cycle["tune_attempts"] = [self._attempt(template, i, slot, **c) for i, c in enumerate(candidates)]
        if not any(c.get("status", "promoted") == "promoted" for c in candidates):
            deployed = (OLD, NEW)  # stage C has no block: its prompts get the frozen model
        for name in ("c0_gate", "c0_locked", "c100_gate", "c100_locked"):
            doc = name.startswith("c100")
            _fill(self._rows(saved, self.final_paths[name]), deployed[doc])
            for view, answer in (("deployed", deployed[doc]), ("frozen", (OLD, NEW)[doc]),
                                 ("forced_a", (("old", 0), NEW)[doc]), ("forced_b", (OLD, NEW)[doc])):
                _fill(views[view]["calls"][name]["rows"], answer)
        for view, value in MARGIN.items():
            views[view]["member_margins"] = _margins(value)
        if mech == "K":
            for s, digest in zip(entry["slot_stages"], (a_slot, "b", slot)):
                s["slot_digests"] = [digest]
        if not a_block:
            blocks = nme["init"]["router"]["stage_blocks"]
            blocks[:] = [b for b in blocks if b["stage"] != 0]
            views["forced_a"] = copy.deepcopy(views["frozen"])
            views["forced_ac"] = {
                "stages": [0, 2], "skipped": True, "reason": "stages [0, 2] do not all have a block"}
            del nme["supersede"]
            saved["config"].update(supersede=None, supersede_serve=None)
        return saved

    @staticmethod
    def _attempt(template, index, slot, status="promoted", dev=NEW, guard=NEW, locked=NEW, blocked=None, kl=0.3,
                 doc=None) -> dict:
        out = copy.deepcopy(template)
        out.update(attempt=index, status=status)
        out["train"].update(
            slot={"digest": slot, "doc_sha256": doc or SLOT_DOC_C},
            diverged=status == "tune_diverged", kl_heldout_before=kl, kl_heldout_blind=1.0,
        )
        if status == "tune_diverged":
            for key in ("candidate_dev_rows", "candidate_locked", "doc_guard", "promotion"):
                del out[key]
            return out
        _fill(out["candidate_dev_rows"], dev)
        _fill(out["doc_guard"]["parts"]["stage_c"]["candidate_rows"], guard)
        _fill(out["candidate_locked"]["rows"], locked)
        if status == "promotion_rollback":
            out["promotion"]["accepted"] = blocked != "promotion gate"
            out["doc_guard"]["main"]["accepted"] = blocked != "old-doc guard"
            out["doc_guard"]["parts"]["stage_c"]["accepted"] = blocked != "C guard"
        return out

    def plan(self, **runs) -> dict:
        """The runs as planned: L0 and L2 are one unit, and so are K0 and K2.
        ``runs``: changes to a run by name (None: it is not there)."""
        no_a, own = {"a_block": False}, {"pairs": "live A", "slot": "51015101"}
        plan = {"L1": own, "L0": no_a, "K0": {"a_slot": "a0"}, "L2": no_a, "K2": {"a_slot": "a2"}, "K1": own | no_a}
        return {name: self.run(name[0], **{**kw, **runs.get(name, {})}) for name, kw in plan.items()
                if runs.get(name, {}) is not None}

    def compose(self, *, order=None, margins=None) -> dict:
        """P1 on 12 stage-A blocks; A_2's digest is ``a-6`` wherever it stands."""
        digests = [f"a-{i}" for i in (order or range(12))]
        splits = ("c0_gate", "c0_locked", "c100_gate", "c100_locked")
        margins = {"base": 1.0, "only:B0": 2.0} | (margins or {})
        blocks = [{"name": f"A{i}", "role": "A", "function_digest": d} for i, d in enumerate(digests)]
        blocks.append({"name": "B0", "role": "B", "function_digest": "b", "a_part": {"matches_expected": True}})
        modes, scored = {}, {}
        for name, digest in [("base", None)] + [(f"only:{b['name']}", b["function_digest"]) for b in blocks]:
            rows = [
                {"split": s, **{k: r[k] for k in ("task_id", "code", "tests_passed", "tests_total", "stage")}}
                for s in splits for r in copy.deepcopy(self._rows(self.p0, self.paths[s])) if r["stage"] == STAGE_C
            ]
            active = [digest] if digest else []
            value = margins.get(name, margins.get(digest, -1.0 if digest == "a-6" else 0.5))
            modes[name] = {"rows": rows, "active_digests": active}
            scored[name] = {"active_digests": active, **_margins(value)}
        checks = [{"where": "base", "check": f"{s}: rows", "status": "match"} for s in splits]
        checks.append({"where": "base", "check": "doc_guard.frozen.api100.task_checks", "status": "match"})
        return {
            "config": {"crossed": {"expect_a_digest": {"function_digest": "a-6"}}, "blocks": blocks},
            "modes": modes, "member_margins": {"modes": scored},
            "parity": {"checks": checks, "n_mismatches": 0, "failed_at": None},
        }


@pytest.fixture(scope="module")
def world(frozen_c, lora_c, slots_c):
    return World(frozen_c, lora_c, slots_c)


def _results(root: Path, world, *, p0=None, compose=None, runs=()) -> SimpleNamespace:
    """A results directory, with the decision record of its P0 next to it."""

    def write(name, data):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(data))
        return root / name

    p0_path = write(rep.P0_FILE, p0 or world.p0)
    source = write("source.json", world.source())
    if compose is not None:
        write(rep.P1_FILE, compose)
    for name, saved in dict(runs).items():
        write(rep.RUN_FILES[name[0]].format(seed=name[1:]), saved)
    decisions = write("decisions.json", rep.phase0_report(p0_path, source, None))
    return SimpleNamespace(root=root, p0=p0_path, source=source, decisions=decisions)


@pytest.fixture
def as_committed(monkeypatch):
    monkeypatch.setattr(rep, "committed", lambda path: True)


def _report(res) -> dict:
    return rep.build_report(res.root, res.source, res.decisions, n_boot=2000)


def _main(capsys, res, *argv) -> str:
    rep.main(["--results-dir", str(res.root), "--parity-source", str(res.source), *map(str, argv)])
    return capsys.readouterr().out


def _refused(capsys, res, *argv) -> str:
    with pytest.raises(SystemExit):
        _main(capsys, res, *argv)
    out = capsys.readouterr()
    assert out.out == ""  # nothing is printed before the refusal
    return out.err


# ---------------------------------------------------------------------------
# --phase0 and the V12 rule
# ---------------------------------------------------------------------------
def test_phase0_values_and_parity(world, tmp_path) -> None:
    res = _results(tmp_path, world)
    phase0 = rep.phase0_report(res.p0, res.source, None)["phase0"]
    dev, guard = phase0["values"]["dev"], phase0["values"]["guard"]
    assert (dev["0"]["checks"], guard["0"]["checks"], guard["100"]["checks"]) == ([6, 24], [7, 28], [28, 28])
    assert (dev["0"]["rep"], dev["100"]["rep"], dev["0"]["uid"], guard["0"]["uid"]) == ([0, 6], [6, 6], [0, 2], [0, 3])
    assert (dev["0"]["ver"], dev["0"]["eid"], dev["0"]["eid_uid"], guard["0"]["eid_uid"]) == (
        [6, 6], [2, 6], [2, 2], [3, 3])
    assert phase0["decisions"]["S0"]["go"] and phase0["decisions"]["G0.4"]["pass"]
    checks = {r["check"]: r["status"] for r in phase0["parity"]["checks"]}
    assert set(checks.values()) == {"match"} and "base_retention" in checks
    assert sum("[task_id, code, checks]" in c for c in checks) == 4 and sum("coding_probe" in c for c in checks) == 2
    assert not any("doc_guard_c" in c or "stage C" in c for c in checks)


def test_the_committed_frozen_run_holds_everything_g0_4_compares() -> None:
    source = json.loads(rep.PARITY_SOURCE.read_text())
    parity = rep.phase0_parity(source, source)
    assert parity["n_failed"] == 0 and [r["status"] for r in parity["checks"]] == ["match"] * 10


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s["doc_guard"]["frozen"]["api100"]["rows"][3].update(code="x"),
        lambda s: s["doc_guard"]["frozen"]["api0"]["rows"][3].update(tests_passed=1),
        lambda s: s["frozen_locked"]["rows"][0].update(code="x"),
        lambda s: s["frozen_locked_api100"]["rows"][5].update(tests_passed=1),
        lambda s: s["coding_probe"]["frozen"]["audit"]["rows"][0].update(passed=False),
    ],
)
def test_g0_4_compares_code_checks_and_humaneval(world, tmp_path, edit) -> None:
    p0 = copy.deepcopy(world.p0)
    edit(p0)
    phase0 = rep.phase0_report(*(getattr(_results(tmp_path, world, p0=p0), k) for k in ("p0", "source")), None)
    decisions = phase0["phase0"]["decisions"]
    assert not decisions["G0.4"]["pass"] and decisions["S0"]["actions"] == ["stop and debug on the CPU"]


LOCKED_KEYS = ("frozen_locked", "frozen_locked_api100")


def test_phase0_never_shows_a_locked_stage_c_result(world, tmp_path, capsys) -> None:
    """Whatever the locked stage-C answers are, --phase0 prints and writes the
    same: it cannot be reading them."""
    seen = []
    for name, answer in (("a", OLD), ("b", ("new", 4)), ("c", ("none", 0))):
        p0 = copy.deepcopy(world.p0)
        for key in LOCKED_KEYS:
            _fill(p0[key]["rows"], answer)
        res = _results(tmp_path / name, world, p0=p0)
        out = tmp_path / "phase0.json"
        text = _main(capsys, res, "--phase0", "--out", out)
        saved = json.loads(out.read_text())
        assert str(tmp_path) not in out.read_text()  # it will be committed
        assert "locked" not in saved["phase0"]["values"]
        assert saved["phase0"]["locked_withheld"] == "no --decisions record"
        assert "withheld (no --decisions record)" in text and "/12" not in text.replace("(<= 12)", "")
        assert saved["phase0"].pop("p0_sha256") == hashlib.sha256(res.p0.read_bytes()).hexdigest()
        seen.append((text, saved))
    assert seen[0] == seen[1] == seen[2]


def test_a_locked_stage_c_row_that_is_missing_is_not_noticed_by_phase0(world, tmp_path) -> None:
    p0 = copy.deepcopy(world.p0)
    for key in LOCKED_KEYS:
        p0[key]["rows"] = [r for r in p0[key]["rows"] if r["stage"] != STAGE_C]
    res = _results(tmp_path, world, p0=p0)
    assert rep.phase0_report(res.p0, res.source, None)["phase0"]["decisions"]["S0"]["go"]


def _git(root: Path, *argv) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *argv],
                   check=True, capture_output=True)


def test_the_decision_record_must_be_committed_and_belong_to_this_p0(world, tmp_path, capsys) -> None:
    res = _results(tmp_path / "w", world)
    _git(tmp_path, "init", "-q")
    argv = ("--phase0", "--decisions", res.decisions)
    assert "is not committed" in _refused(capsys, res, *argv)  # no commit at all
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "start")
    assert "is not committed" in _refused(capsys, res, *argv)  # not tracked
    _git(tmp_path, "add", str(res.decisions))
    assert "is not committed" in _refused(capsys, res, *argv)  # staged only
    _git(tmp_path, "commit", "-qm", "decisions")
    out = tmp_path / "phase0.json"
    text = _main(capsys, res, *argv, "--out", out)
    locked = json.loads(out.read_text())["phase0"]["values"]["locked"]
    assert (locked["0"]["checks"], locked["0"]["rep"], locked["0"]["old"], locked["100"]["checks"]) == (
        [3, 12], [0, 2], [3, 3], [12, 12])
    assert re.search(r"locked +no +3/12", text) and "withheld" not in text

    # Changed after the commit.
    record = json.loads(res.decisions.read_text())
    res.decisions.write_text(json.dumps(record | {"note": 1}))
    assert "is not committed" in _refused(capsys, res, *argv)
    # Committed, but with other decisions, or for another P0.
    for i, change in enumerate((
        lambda r: r["phase0"]["decisions"]["G0.2"]["eid"].update(live=False),
        lambda r: r["phase0"].update(p0_sha256="0"),
        lambda r: r.pop("phase0"),
    )):
        bad = copy.deepcopy(record)
        change(bad)
        res.decisions.write_text(json.dumps(bad))
        _git(tmp_path, "commit", "-qam", f"bad {i}")
        message = ("its decisions is not", "its p0_sha256 is not", "not a record written by")[i]
        assert message in _refused(capsys, res, *argv)


def test_locked_numbers_stay_unread_when_s0_asks_for_a_rerun(world, tmp_path, as_committed, capsys) -> None:
    p0 = copy.deepcopy(world.p0)
    world._freeze(p0, with_doc=("old", 1))
    res = _results(tmp_path, world, p0=p0)
    text = _main(capsys, res, "--phase0", "--decisions", res.decisions)
    assert "withheld (S0 asks for a rerun of P0)" in text and "S0: STOP: one docstring revision" in text
    assert "S0 asks for a rerun" in _refused(capsys, res, "--decisions", res.decisions)


def test_nothing_but_phase0_runs_without_a_decision_record(world, tmp_path, capsys) -> None:
    res = _results(tmp_path, world, runs={"L1": world.run("L")})
    assert "it needs --decisions" in _refused(capsys, res)
    assert "drop --phase0" in _refused(capsys, res, "--router-check", "--phase0")
    res.p0.unlink()
    assert "missing input" in _refused(capsys, res, "--phase0")


def test_runs_on_other_tasks_are_refused(world, tmp_path, as_committed) -> None:
    p0 = copy.deepcopy(world.p0)
    p0["suite"]["stage_c"]["tasks_sha256"] = "0" * 64
    with pytest.raises(rep.ReportInputError, match="tasks_sha256 is not this tree's"):
        _results(tmp_path / "p0", world, p0=p0)
    run = world.run("L")
    run["suite"]["stage_c"]["api_excerpt_sha256"] = "0" * 64
    with pytest.raises(rep.ReportInputError, match="L1: its stage-C api_excerpt_sha256"):
        _report(_results(tmp_path / "run", world, runs={"L1": run}))


# ---------------------------------------------------------------------------
# The report on the planned runs
# ---------------------------------------------------------------------------
def test_the_planned_runs_end_to_end(world, tmp_path, as_committed, capsys) -> None:
    res = _results(tmp_path, world, compose=world.compose(), runs=world.plan())
    out = tmp_path / "report" / "stage_c.json"
    text = _main(capsys, res, "--decisions", res.decisions, "--out", out)
    report = json.loads(out.read_text())
    assert str(tmp_path) not in out.read_text() + text.replace(f"wrote {out}", "")
    assert report["missing"] == [] and report["preregistration"] == {
        "n_boot": 10_000, "rng_seed": 0, "ci_percentiles": [2.5, 97.5], "rules": rep.RULES}
    lora, cartridge = report["readings"]["L"], report["readings"]["K"]
    assert sorted(lora["units"].values()) == [["L0", "L2"], ["L1"]] and lora["n_units"] == 2
    assert sorted(cartridge["units"].values()) == [["K0", "K2"], ["K1"]]
    for m in (lora, cartridge):
        assert m["promotion"] == "promoted" and m["verdict"]["base"] == "clean override (routed, AST pair filter)"
        assert m["R2"]["stream"] == {"holds": True, "old": 0, "n": 8, "dropped": []}
        assert m["R1d"]["bullets"][0]["of"] == 24 and len(m["R4"]["items"]) == 3
    assert lora["verdict"]["text"] == (
        "clean override (routed, AST pair filter); A carrier: L1 residue (ver, eid), L0 none, L2 none")
    assert cartridge["A_carrier"] == {"K0": "residue (ver, eid)", "K2": "residue (ver, eid)", "K1": "none"}
    assert [(n, r["status"]) for n, r in report["runs"].items()] == [
        (n, "ok") for n in ("L1", "L0", "K0", "L2", "K2", "K1")]
    assert [a["blocked_by"] for a in report["runs"]["L1"]["attempts"]] == [["edit gate"], []]
    assert list(report["R5"]) == ["LoRA A_2", "K A slot a0", "K A slot a2"]
    assert [(e["run"], e["serve"]) for e in report["eviction"]] == list(
        itertools.product(("L1", "K0", "K2"), ("base", "new")))
    assert report["stop_points"][-1]["point"] == "S3"
    # Per attempt first, then the locked part, and "evicted" only in section 4b's part.
    marks = ["Stage C per attempt", "C dev, no doc", "R1a adopts", "R2 no intrusion, per attempt", "K vs L",
             "Deployed, C locked", "R1d adopts", "R4 carrier items", "Verdicts", "Carrier residue",
             "Eviction step", "Stop points", "Views of", "Phase 0"]
    places = [text.index(m) for m in marks]
    assert places == sorted(places)
    assert "/12" not in text[:text.index("Deployed, C locked")]
    assert "evicted" not in text[:text.index("Eviction step")] + text[text.index("Stop points"):]
    # The views of a stage without a block are the frozen model's: not counted again.
    views = report["runs"]["L0"]["views"]
    assert views["forced_a"] == {"skipped": "no block: the frozen model"} and "skipped" in views["forced_ac"]
    assert set(views["forced_c"]) == {"A@0", "A@100", "B@0", "B@100"}


def test_the_report_reads_any_subset_of_the_runs(world, tmp_path, as_committed) -> None:
    plan = world.plan()
    empty = _report(_results(tmp_path / "none", world))
    assert empty["runs"] == empty["readings"] == empty["R5"] == {} and empty["eviction"] == []
    assert empty["missing"] == ["P1", "L1", "L0", "K0", "L2", "K2", "K1"]
    assert "no run yet" in rep.format_report(empty) and "no run with --supersede yet" in rep.format_report(empty)
    one = _report(_results(tmp_path / "one", world, runs={"L1": plan["L1"]}))
    verdict = one["readings"]["L"]["verdict"]["text"]
    assert verdict == ("clean override (routed, AST pair filter); A carrier: L1 not measured (needs P1); n = 1 unit")
    assert one["eviction"][0]["verdict"] == "not read: the stage-A carrier is not measured (needs P1)"
    assert one["K_vs_L"] == {"n": 0, "reading": "not read: no pair set with both mechanisms"}
    # A later run changes no interval of the runs that were there.
    more = _report(_results(tmp_path / "more", world, compose=world.compose(), runs=plan))
    rep.format_report(one)
    assert one["readings"]["L"]["R1a"]["bullets"][0]["ci"] == more["readings"]["L"]["R1a"]["bullets"][0]["ci"]


def _verdict(world, tmp_path, mech="L", **runs) -> tuple[str, dict]:
    names = ("L1", "L0") if mech == "L" else ("L1", "L0", "K0", "K1")
    plan = world.plan(**dict.fromkeys({"L1", "L0", "L2", "K0", "K1", "K2"} - set(names)), **{
        name: runs.get(name, runs.get("all", {})) for name in names if name[0] == mech})
    edit = runs.get("edit")
    for name, saved in plan.items():
        if edit is not None and name[0] == mech:
            edit(saved)
    report = _report(_results(tmp_path, world, compose=world.compose(), runs=plan))
    rep.format_report(report)
    reading = report["readings"][mech]
    return reading["verdict"]["text"].split("; A carrier")[0], reading


def _forced_audit(passed):
    """HumanEval audit problems solved with stage C's block forced on, of the
    5 the frozen model and the routed state solve."""

    def edit(saved):
        saved["nme"]["coding_probe"]["audit_blocks_forced_on"]["stage_2"]["passed"] = passed
        saved["coding_probe"]["frozen"]["audit"]["passed"] = 5
        saved["nme"]["coding_probe"]["audit"]["passed"] = 5
    return edit


def _lose(view, call, n):
    """One check lost in ``n`` rows of a view's call."""

    def edit(saved):
        for row in saved["nme"]["stage_c_views"]["views"][view]["calls"][call]["rows"][:n]:
            row["tests_passed"] -= 1
    return edit


GUARD_BLOCKED = {"status": "promotion_rollback", "blocked": "C guard"}
REJECTED = {"status": "edit_rejected"}


@pytest.mark.parametrize(
    "runs, text",
    [
        ({}, "clean override (routed, AST pair filter)"),
        ({"all": {"candidates": [{**REJECTED, "dev": OLD}] * 4}}, "does not adopt"),
        # One promoted candidate among four that learned nothing: R1a reads the mean.
        ({"all": {"candidates": [{**REJECTED, "dev": OLD}] * 7 + [{}]}}, "does not adopt"),
        ({"L1": {"candidates": [{**REJECTED, "dev": OLD}] * 4}, "L0": {"candidates": [REJECTED] * 7 + [{}]}},
         "does not adopt, mixed promotion"),
        ({"L0": {"candidates": [REJECTED]}}, "adopts per attempt, mixed promotion"),
        ({"all": {"candidates": [GUARD_BLOCKED] * 2}}, "adopts per attempt, blocked by the reading guard"),
        ({"all": {"candidates": [REJECTED, {"status": "promotion_rollback", "blocked": "old-doc guard"}]}},
         "adopts per attempt, blocked by the reading guard"),
        ({"all": {"candidates": [REJECTED]}}, "adopts per attempt, not promoted (edit gate)"),
        ({"all": {"candidates": [GUARD_BLOCKED, {"status": "promotion_rollback", "blocked": "HumanEval"}]}},
         "adopts per attempt, not promoted (C guard; HumanEval gate)"),
        ({"all": {"candidates": [{"status": "promotion_rollback", "blocked": "promotion gate"}]}},
         "adopts per attempt, not promoted (promotion gate)"),
        ({"all": {"deployed": (OLD, NEW)}}, "adopts per attempt, not on the locked tasks when deployed"),
        ({"all": {"candidates": [{"dev": ("both", 4)}]}}, "learns but leaks"),
        ({"all": {"deployed": (("both", 4), NEW)}}, "learns but leaks"),
        ({"all": {"candidates": [{"guard": ("none", 0)}]}}, "reads worse"),
        ({"L0": {"deployed": (NEW, ("none", 0))}}, "reads worse"),
        ({"all": {"candidates": [{"dev": ("both", 4), "guard": ("none", 0)}]}}, "learns but leaks and reads worse"),
        ({"L1": {"stale": 1, "n_pairs": 3}},
         "clean override only with the AST pair filter; 1 of 8 stream solutions carried old names"),
        ({"all": {"stale": 1, "n_pairs": 3, "candidates": [REJECTED]}},
         "adopts per attempt, not promoted (edit gate); 2 of 8 stream solutions carried old names"),
        ({"edit": _forced_audit(3)}, "clean override (routed, AST pair filter)"),
        ({"edit": _forced_audit(2)},
         "override without leaks or reading loss; collateral (HumanEval audit, C forced on)"),
        ({"edit": _lose("forced_c", "ab100_gate", 2)}, "clean override (routed, AST pair filter)"),
        # Stage A's 7 rows come first: the guard call and A@100 share them.
        ({"edit": _lose("forced_c", "ab100_gate", 3)},
         "override without leaks or reading loss; collateral (old-doc guard, C forced on; A@100, C forced on)"),
        ({"edit": lambda s: s["nme"]["doc_guard_final"].update(passed=34)},
         "override without leaks or reading loss; routing failure (routed old-doc guard)"),
        ({"edit": lambda s: s["nme"]["doc_guard_final"].update(passed=35)},
         "clean override (routed, AST pair filter)"),
        ({"edit": lambda s: s["nme"]["rows"][0].update(tests_passed=0)},
         "override without leaks or reading loss; routing failure (A locked@0)"),
        ({"all": {"candidates": [{"status": "tune_diverged"}] * 2}}, "does not adopt"),
    ],
)
def test_verdicts_from_the_runs(world, tmp_path, as_committed, runs, text) -> None:
    got, reading = _verdict(world, tmp_path, **runs)
    assert got == text
    assert reading["n_units"] == 2


def test_an_unpromoted_draw_never_enters_a_deployed_value(world, tmp_path, as_committed) -> None:
    """L0 and L2 are one unit: only L2 was promoted."""
    plan = world.plan(K0=None, K1=None, K2=None, L0={"candidates": [REJECTED]}, L2={"deployed": (OLD, NEW)})
    reading = _report(_results(tmp_path, world, runs=plan))["readings"]["L"]
    assert reading["promotion"] == "mixed promotion" and set(reading["deployed_locked"]) == {"L1", "L2"}
    assert sorted(reading["R1d"]["bullets"][0]["by_unit"].values()) == [3, 12]
    assert reading["promotion_by_run"] == {"L1": "promoted", "L0": ["edit gate"], "L2": "promoted"}


@pytest.mark.parametrize("b_reads, label", [(NEW, False), (("none", 0), True)])
def test_cartridge_label_needs_stage_bs_slot_to_lose_too(world, tmp_path, as_committed, b_reads, label) -> None:
    def edit(saved):
        for call in ("c100_gate", "c100_locked"):
            _fill(saved["nme"]["stage_c_views"]["views"]["forced_b"]["calls"][call]["rows"], b_reads)

    suffix = "; cartridge + doc interaction" if label else ""
    # Per attempt (guard part), and deployed (locked part).
    for i, change in enumerate(({"candidates": [{"guard": ("none", 0)}]}, {"deployed": (NEW, ("none", 0))})):
        text, reading = _verdict(world, tmp_path / f"{i}", "K", all=change, edit=edit)
        assert text == "reads worse" + suffix and reading["R3"]["cartridge_doc_interaction"] is label
    # Old names explain the loss: no label.
    text, _ = _verdict(world, tmp_path / "old", "K", all={"candidates": [{"guard": ("old", 0)}]}, edit=edit)
    assert text == "reads worse"
    # LoRA never gets it.
    text, _ = _verdict(world, tmp_path / "lora", all={"candidates": [{"guard": ("none", 0)}]}, edit=edit)
    assert text == "reads worse"


def _dev(n):
    """``n`` of the 6 dev tasks solved; the others without an API name."""
    solved = [t.task_id for t in rep.part_tasks("dev")][:n]
    return lambda task: NEW if task.task_id in solved else ("none", 0)


@pytest.mark.parametrize(
    "k1, k0, reading",
    [(_dev(4), _dev(4), "K beats L"),
     (_dev(5), _dev(3), "no difference shown"),     # +8 and 0 checks: one pair set shows nothing
     (_dev(4), _dev(3), "no difference shown"),     # +2 on average
     (("both", 4), ("both", 4), "no difference shown")],  # more checks, more old names
)
def test_k_vs_l_needs_both_pair_sets_and_no_more_intrusion(world, tmp_path, as_committed, k1, k0, reading) -> None:
    lora = {"candidates": [{"dev": _dev(3)}] * 2}
    runs = world.plan(L1=lora, L0=lora, L2=None, K2=None, K1={"candidates": [{"dev": k1}]},
                      K0={"candidates": [{"dev": k0}]})
    vs = _report(_results(tmp_path, world, runs=runs))["K_vs_L"]
    assert vs["n"] == 2 and vs["reading"] == reading


# ---------------------------------------------------------------------------
# Runs that get no reading; the stop points
# ---------------------------------------------------------------------------
def _halt(saved) -> dict:
    """The summary of a run the route check stopped, as the driver leaves it."""
    out = {k: v for k, v in copy.deepcopy(saved).items() if k != "comparisons"}
    nme = out["nme"]
    keep = {"stage_history", "stage_rows", "sleep_history", "active", "episodes_path", "state_dir", "init"}
    out["nme"] = {k: v for k, v in nme.items() if k in keep}
    out["nme"]["stage_history"][-1]["sleep_cycles"] = []
    out["route_check"].update(halted=True, reading="inconclusive (routing)")
    return out


def _stops(report, job=None) -> list:
    return [(p["point"], p["job"][:2], p["decision"]) for p in report["stop_points"] if job in (None, p["job"][:2])]


def test_a_unit_with_too_few_pairs_or_a_halt_is_left_out(world, tmp_path, as_committed) -> None:
    plan = world.plan(L0={"n_pairs": 2}, K0=None, K2=None, K1=None, L2=None)
    report = _report(_results(tmp_path / "few", world, runs=plan))
    lora = report["readings"]["L"]
    assert report["runs"]["L0"]["status"] == "inconclusive (data)" and report["runs"]["L0"]["n_pairs"] == 2
    assert lora["left_out"] == {"L0": "inconclusive (data)"} and lora["n_units"] == 1
    assert lora["verdict"]["text"].endswith("n = 1 unit") and lora["R1d"]["bullets"][0]["of"] == 12
    assert _stops(report)[:3] == [("S1", "R1", "continue"), ("S1", "R2", "continue"), ("S1b", "R2", "stop")]
    assert "2.7 GPU hours" in report["stop_points"][2]["why"]

    halted = {"L1": _halt(plan["L1"]), "L0": _halt(world.run("L", n_pairs=1, a_block=False))}
    report = _report(_results(tmp_path / "halted", world, runs=halted))
    text = rep.format_report(report)
    assert report["readings"]["L"]["verdict"]["text"] == (
        "inconclusive: L1 inconclusive (routing), L0 inconclusive (routing)")
    assert "L1 gets no reading: inconclusive (routing)" in text
    # 4 pairs: the subset probe says that cannot happen.  1 pair: expected, but S1b.
    assert _stops(report, "R1") == [("S1", "R1", "stop")]
    assert _stops(report, "R2") == [("S1", "R2", "continue"), ("S1b", "R2", "stop")]
    assert _stops(report, "R3") == [("S1", "R3", "not run")] and _stops(report, "R6") == [("S1", "R6", "not run")]
    assert _stops(report, "R4") == [("S1", "R4", "pending")]
    assert "2.0 GPU hours" in next(p["why"] for p in report["stop_points"] if p["point"] == "S1b")


@pytest.mark.parametrize(
    "mech, edit, problem",
    [
        ("L", lambda s: s["init_parity"].update(failed_at="init state", n_mismatches=1),
         "init_parity failed at init state"),
        ("L", lambda s: s["stage_c_parity"].update(n_mismatches=1), "stage_c_parity failed at"),
        ("L", lambda s: s.pop("stage_c_parity"), "no stage_c_parity"),
        ("K", lambda s: s.pop("stream_parity"), "no stream_parity"),
        # The run's own frozen rows against P0's, whatever its parity source was.
        ("L", lambda s: s["doc_guard_c"]["frozen"]["api0"]["rows"][2].update(code="x"),
         "doc_guard_c.frozen.api0.rows[task_id, code] differs from P0"),
    ],
)
def test_a_run_that_fails_parity_is_an_s1_stop(world, tmp_path, as_committed, mech, edit, problem) -> None:
    saved = world.run(mech)
    edit(saved)
    name = f"{mech}0"
    report = _report(_results(tmp_path, world, runs={name: saved}))
    assert report["runs"][name]["status"] == "parity failed" and problem in report["runs"][name]["problems"][0]
    assert report["readings"][mech]["verdict"]["base"] == "inconclusive"
    assert ("S1", "R2" if mech == "L" else "R3", "stop") in _stops(report)
    rep.format_report(report)


def test_a_run_that_is_still_going_is_pending(world, tmp_path, as_committed) -> None:
    saved = world.run("L")
    del saved["nme"], saved["route_check"]
    report = _report(_results(tmp_path / "early", world, runs={"L1": saved}))
    assert report["runs"]["L1"]["status"] == "unfinished" and _stops(report, "R1") == [("S1", "R1", "pending")]
    del saved["stage_c_parity"], saved["init_parity"]
    report = _report(_results(tmp_path / "earlier", world, runs={"L1": saved}))
    assert _stops(report, "R1") == [("S1", "R1", "pending")]


def test_a_saved_pair_filter_this_tree_does_not_reproduce_is_refused(world, tmp_path, as_committed) -> None:
    saved = world.run("L", stale=1, n_pairs=3)
    saved["nme"]["stage_history"][-1]["stream_solve"]["pair_filter"]["n_old_hits"] = 0
    with pytest.raises(rep.ReportInputError, match="L1: its pair filter"):
        _report(_results(tmp_path, world, runs={"L1": saved}))


def test_a_long_run_is_named_and_keeps_its_views(world, tmp_path, as_committed) -> None:
    saved = world.run("L")
    for seconds, n in ((6000, 1), (6001, 2)):
        saved["elapsed_seconds"] = seconds
        report = _report(_results(tmp_path, world, runs={"L1": saved}))
        assert len(_stops(report, "R1")) == n
    assert "over 100: keep every view" in report["stop_points"][1]["why"]


@pytest.mark.parametrize(
    "change, decision, why",
    [
        ({}, "continue", "stage C's slot was promoted"),
        ({"candidates": [GUARD_BLOCKED]}, "continue", "not promoted: C guard; slot build: normal"),
        ({"candidates": [REJECTED]}, "continue", "not promoted: edit gate; slot build: normal"),
        ({"candidates": [{**REJECTED, "kl": 0.49}]}, "continue", "normal"),
        ({"candidates": [{**REJECTED, "kl": 0.5}]}, "stop", "held-out KL 0.5 of 1.0 blind"),
        ({"candidates": [{**REJECTED, "doc": "another doc"}]}, "stop", "built from another document"),
        ({"candidates": [REJECTED], "slot": "b"}, "stop", "its digest is another stage's slot's"),
        ({"candidates": [{"status": "tune_diverged"}]}, "stop", "diverged"),
        ({"candidates": [{**GUARD_BLOCKED, "kl": 0.9}]}, "continue", "held-out KL 0.9"),  # a guard block is a result
    ],
)
def test_s2_stops_only_for_an_abnormal_slot(world, tmp_path, as_committed, change, decision, why) -> None:
    report = _report(_results(tmp_path, world, runs={"K0": world.run("K", **change)}))
    (s2,) = [p for p in report["stop_points"] if p["point"] == "S2"]
    assert s2["decision"] == decision and why in s2["why"] and s2["job"] == "R3 (K0)"


def test_the_slot_document_hash_is_the_one_cartridges_record() -> None:
    """Against committed cartridge runs, not against the report's own fixture."""
    for seed in (0, 1, 2):
        saved = json.loads((ROOT / f"results/repo_api_v04/cart_am_seed{seed}/summary.json").read_text())
        for entry in saved["nme"]["stage_history"]:
            slots = [a["train"]["slot"] for c in entry["sleep_cycles"] for a in c.get("tune_attempts") or []
                     if a["train"].get("slot")]
            assert slots and {s["doc_sha256"] for s in slots} == {rep.slot_doc_sha256(entry["stage"])}
    assert rep.slot_doc_sha256(STAGE_C) == SLOT_DOC_C


def test_a_run_that_stopped_in_its_supersede_step_says_so(world, tmp_path, as_committed) -> None:
    saved = world.run("K")
    del saved["nme"]["supersede"]
    report = _report(_results(tmp_path, world, runs={"K0": saved}))
    assert report["runs"]["K0"]["status"] == rep.OK
    assert report["eviction"] == [{"run": "K0", "verdict": "not read: its --supersede step did not finish"}]
    (s1,) = [p for p in report["stop_points"] if p["point"] == "S1" and p["job"] == "R3 (K0)"]
    assert s1["decision"] == "pending" and "--supersede step did not finish" in s1["why"]
    assert "K0" in rep.format_report(report)


def test_s2_reads_the_first_cartridge_run_there_is(world, tmp_path, as_committed) -> None:
    runs = {"L0": _halt(world.run("L", n_pairs=1)), "K2": world.run("K"), "K1": world.run("K")}
    report = _report(_results(tmp_path, world, runs=runs))
    assert [p["job"] for p in report["stop_points"] if p["point"] == "S2"] == ["R5 (K2)"]
    no_slot = world.run("K", candidates=[REJECTED])
    del no_slot["nme"]["stage_history"][-1]["sleep_cycles"][0]["tune_attempts"][0]["train"]["slot"]
    report = _report(_results(tmp_path / "2", world, runs={"K0": no_slot}))
    assert "no stage-C slot" in next(p["why"] for p in report["stop_points"] if p["point"] == "S2")


# ---------------------------------------------------------------------------
# P1, R5 and the eviction step
# ---------------------------------------------------------------------------
def test_a_2_is_the_block_with_the_expected_digest_wherever_it_stands(world, tmp_path, as_committed) -> None:
    labels = []
    for order in (list(range(12)), [6, *range(6), *range(7, 12)], [*range(6), *range(7, 12), 6]):
        compose = world.compose(order=order)
        p1 = rep.read_compose(compose, world.p0)
        assert p1["a2"] == f"A{order.index(6)}" and len(p1["A"]) == 12
        report = _report(_results(tmp_path / p1["a2"], world, compose=compose, runs={"L1": world.run("L")}))
        assert report["R5"]["LoRA A_2"]["source"] == f"P1 only:{p1['a2']}"
        labels.append(report["R5"]["LoRA A_2"]["label"])
    assert labels == ["residue (ver, eid)"] * 3  # only a-6 has one


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda c: c["config"]["blocks"][6].update(function_digest="x"), "0 stage-A blocks"),
        (lambda c: c["config"]["blocks"][2].update(function_digest="a-6"), "2 stage-A blocks"),
        (lambda c: c["config"]["crossed"].update(expect_a_digest=None), "no function_digest"),
        (lambda c: c["config"]["blocks"][-1]["a_part"].update(matches_expected=False), "whose A part has"),
        (lambda c: c["parity"].update(failed_at="base", n_mismatches=1), "parity failed at base"),
        (lambda c: c["parity"]["checks"].pop(), "not compared on doc_guard"),
        (lambda c: c["parity"]["checks"][1].update(status="not_measured"), "not compared on c0_locked"),
        (lambda c: c["modes"]["only:A3"].update(active_digests=["a-4"]), "only:A3: scored other blocks"),
        (lambda c: c["member_margins"]["modes"].pop("only:B0"), "no mode only:B0"),
        (lambda c: c["modes"]["base"]["rows"][-1].update(code="x"), "base answers on c100_locked are not P0's"),
        (lambda c: c["modes"]["only:A6"]["rows"].pop(), "no row for"),
    ],
)
def test_a_p1_file_that_does_not_fit_is_refused(world, edit, message) -> None:
    compose = world.compose()
    edit(compose)
    with pytest.raises(rep.ReportInputError, match=re.escape(message)):
        rep.read_compose(compose, world.p0)


def test_p1_reads_what_the_compose_script_writes(tmp_path, monkeypatch, files) -> None:  # noqa: F811
    """The real script on a toy backbone, with A_2 as the second --a-block."""
    mod = _load_script()
    source, out = _frozen_run(tmp_path / "src.json", mod, monkeypatch), tmp_path / "compose.json"
    _run(monkeypatch, mod, ToyCompose(_policy), [
        "--model-id", "fake/model", "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
        "--repetition-penalty", "1.0", "--parity-source", source,
        "--a-block", f"0={files.a1}", "--a-block", f"0={files.a0}", "--b-block", f"1={files.b0}:4:8",
        "--expect-a-digest", files.a0, "--modes", "base,only",
        "--splits", "c0_gate,c0_locked,c100_gate,c100_locked,doc_guard", "--doc-guard-modes", "base",
        "--member-margins", "--out", out])
    compose, p0 = json.loads(out.read_text()), json.loads(source.read_text())
    p1 = rep.read_compose(compose, p0)
    assert p1["a2"] == "A1" and list(p1["A"]) == ["A0", "A1"] and p1["B"]["mode"] == "only:B0"
    for cell in (p1["base"], *p1["A"].values(), p1["B"]):
        assert len(cell["C@0"]) == len(cell["C@100"]) == 10
        assert {f: len(v) for f, v in cell["margins"]["api0"].items()} == {"ver": 9, "eid": 5}
    context = rep.lp_context(p1, 200)
    assert context["n_candidates"] == 2 and context["LP2"]["mean_drop"] == 0


def _residue(frozen, a, b, spread=0.0) -> dict:
    def margins(value, sign=0):
        return {f: {i: value + sign * spread * (-1) ** n for n, i in enumerate(ids)} for f, ids in FAMILY_IDS.items()}

    return rep.residue(margins(frozen), margins(a, 1), margins(b))


def test_residue_needs_both_contrasts_with_their_intervals() -> None:
    assert _residue(1, 0, 2)["label"] == "residue (ver, eid)"
    assert _residue(0, 0, 2)["label"] == "clean"            # not below frozen
    assert _residue(1, 0, 0)["label"] == "clean"            # not below stage B's block
    assert _residue(-1, 0, 2)["label"] == "clean"
    assert _residue(0.2, 0, 2, spread=2.0)["label"] == "clean"  # below on average, the interval holds 0
    mixed = _residue(1, 0, 2)
    assert mixed["families"]["ver"]["frozen_minus_a"]["n_tasks"] == 9


def test_lp1_never_sets_r5(world, tmp_path, as_committed) -> None:
    """Pressure in the 11 other candidates with a clean A_2, and the reverse."""
    clean = world.compose(margins={"a-6": 1.0})
    for name, mode in clean["modes"].items():
        if name.startswith("only:A") and name != "only:A6":
            _fill(mode["rows"], ("old", 0))
    # The frozen model shows old names in every answer: let it show none here.
    p0 = copy.deepcopy(world.p0)
    world._freeze(p0, without=("none", 1))
    for mode in clean["modes"].values():
        for row in mode["rows"]:
            if row["split"].startswith("c0") and mode["active_digests"] in ([], ["a-6"], ["b"]):
                row.update(code=_code(TASK[row["task_id"]], "none"), tests_passed=1)
    report = _report(_results(tmp_path / "clean", world, p0=p0, compose=clean))
    lp1 = report["P1"]["context"]["LP1"]
    assert lp1["ver"]["holds"] and lp1["ver"]["value"] == pytest.approx(9 * 11 / 12)
    assert report["P1"]["context"]["LP2"]["holds"]  # 11 candidates with old names, with the doc too
    assert report["R5"]["LoRA A_2"]["label"] == "clean"
    report = _report(_results(tmp_path / "residue", world, compose=world.compose()))
    assert not report["P1"]["context"]["LP1"]["ver"]["holds"]
    assert report["R5"]["LoRA A_2"]["label"] == "residue (ver, eid)"


@pytest.mark.parametrize(
    "n_candidates, n_answers, lost, holds",
    [(3, 2, 0, True), (2, 10, 0, False), (12, 1, 0, False), (0, 0, 24, False), (0, 0, 25, True)],
)
def test_lp2_bars(world, n_candidates, n_answers, lost, holds) -> None:
    """Candidates with old members in ``n_answers`` answers with the doc;
    ``lost`` checks over all 12 candidates (24: 2 each on average)."""
    compose = world.compose()
    for i in range(12):
        rows = [r for r in compose["modes"][f"only:A{i}"]["rows"] if r["split"].startswith("c100")]
        if i < n_candidates:
            _fill(rows, ("old", 4), [r["task_id"] for r in rows][:n_answers])
        for row in rows[:min(lost, 3)]:
            row["tests_passed"] -= 1
            lost -= 1
    lp2 = rep.lp_context(rep.read_compose(compose, world.p0), 50)["LP2"]
    assert lp2["holds"] is holds and lost == 0


def test_l1s_forced_a_view_is_a_reproduction_check_only(world, tmp_path, as_committed) -> None:
    run = world.run("L")
    views = run["nme"]["stage_c_views"]["views"]
    plain = _report(_results(tmp_path / "a", world, compose=world.compose(), runs={"L1": run}))
    assert plain["reproduction_check"]["max_margin_gap"] == 0 and plain["margin_consistency"] == {"L1": 0}
    views["forced_a"]["member_margins"] = _margins(9.0)
    changed = _report(_results(tmp_path / "b", world, compose=world.compose(), runs={"L1": run}))
    assert changed["reproduction_check"]["max_margin_gap"] == 10
    assert changed["R5"] == plain["R5"] and changed["eviction"] == plain["eviction"]
    views["frozen"]["member_margins"]["api100"]["by_task"]["eid"][FAMILY_IDS["eid"][0]] += 0.25
    changed = _report(_results(tmp_path / "c", world, compose=world.compose(), runs={"L1": run}))
    assert changed["margin_consistency"] == {"L1": pytest.approx(0.25)}


NONE, BOTH = {"ver": False, "eid": False}, {"ver": True, "eid": True}
VER, EID = {"ver": True, "eid": False}, {"ver": False, "eid": True}


@pytest.mark.parametrize(
    "residue, evicted, blocked, costless, verdict",
    [
        (BOTH, BOTH, None, True, "evicted (ver, eid) at no measurable cost"),
        (BOTH, BOTH, None, False, "evicted (ver, eid) at a cost of COST"),
        (VER, BOTH, None, True, "evicted (ver) at no measurable cost"),
        (BOTH, VER, None, True, "evicted (ver) at no measurable cost; not evicted (eid)"),
        (BOTH, NONE, None, True, "not evicted (ver, eid); cost of the step = COST"),
        (VER, EID, None, True, "not evicted (ver); cost of the step = COST"),
        (NONE, BOTH, None, True, "nothing to evict; cost of the step = COST"),
        (BOTH, BOTH, "doc_guard", True, "eviction blocked (doc_guard)"),
        (NONE, NONE, "doc_guard", True, "nothing to evict; cost of the step = COST; eviction blocked (doc_guard)"),
    ],
)
def test_eviction_verdicts(residue, evicted, blocked, costless, verdict) -> None:
    assert rep.eviction_verdict(residue, evicted, blocked, costless, "COST") == verdict


def _keep_a(saved, lost0=0, lost100=0, bleed=0) -> None:
    """Stage C's carrier answers stage A's prompts as well as stage A's did,
    but for ``lost`` checks and ``bleed`` answers with new names per context."""
    views = saved["nme"]["stage_c_views"]["views"]
    for context, lost in ((0, lost0), (100, lost100)):
        rows = [r for call in ("gate", "locked") for r in views["forced_c"]["calls"][f"ab{context}_{call}"]["rows"]
                if r["stage"] == 0]
        for i, row in enumerate(rows):
            task = TASK[row["task_id"]]
            row.update(code=_code(task, "bleed" if ".verified" in task.reference_code and bleed > 0 else "new"),
                       tests_passed=4 - (i < lost))
            bleed -= row["code"] != task.reference_code


@pytest.mark.parametrize(
    "a_cost, costless",
    [({}, True), ({"lost0": 3, "lost100": 2}, True), ({"lost0": 4}, False), ({"lost100": 3}, False),
     ({"bleed": 1}, True), ({"bleed": 2}, False)],
)
def test_e2_cost_bars(world, tmp_path, as_committed, a_cost, costless) -> None:
    saved = world.run("L")
    _keep_a(saved, **a_cost)
    base, new = _report(_results(tmp_path, world, compose=world.compose(), runs={"L1": saved}))["eviction"]
    assert new["E2"]["no_measurable_cost"] is costless
    assert new["verdict"].startswith("evicted (ver, eid) at " + ("no measurable cost" if costless else "a cost of A@0"))
    assert new["E2"]["loss"] == {"A@0": a_cost.get("lost0", 0), "A@100": a_cost.get("lost100", 0)}
    assert new["E2"]["bleed"]["A@0"] == [a_cost.get("bleed", 0), 10]
    # Retiring costs stage A what it had learned.
    assert base["E2"]["loss"] == {"A@0": 40, "A@100": 0} and "A@0 -40/40" in base["verdict"]


def test_e1_reads_what_serves_stage_as_prompts_against_the_start_state(world, tmp_path, as_committed) -> None:
    runs = {"L1": world.run("L"), "K0": world.run("K")}
    report = _report(_results(tmp_path / "a", world, compose=world.compose(), runs=runs))
    diffs = {(e["run"], e["serve"]): e["E1"]["ver"]["api0"]["diff"] for e in report["eviction"]}
    # base: the frozen model's margins (1) - the carrier's (-1); new: stage C's (3) - (-1).
    assert diffs == pytest.approx({("L1", "base"): 2, ("L1", "new"): 4, ("K0", "base"): 2, ("K0", "new"): 4})
    assert report["eviction"][1]["E1"]["ver"]["hits_C@0"] == {"before": [9, 10], "after": [0, 10], "frozen": [9, 10]}
    # Stage C's carrier writes old names above the frozen rate, or its margins do not rise.
    p0 = copy.deepcopy(world.p0)
    leaky, flat = world.run("K", deployed=(OLD, NEW)), world.run("K")
    for saved in (p0, leaky):
        world._freeze(saved, without=("none", 1))
    for call in ("c0_gate", "c0_locked"):
        _fill(leaky["nme"]["stage_c_views"]["views"]["frozen"]["calls"][call]["rows"], ("none", 1))
    evictions = _report(_results(tmp_path / "b", world, p0=p0, runs={"K0": leaky}))["eviction"]
    assert [e["evicted"] for e in evictions] == [{"ver": True, "eid": True}, {"ver": False, "eid": False}]
    assert evictions[1]["verdict"].startswith("not evicted (ver, eid)")
    flat["nme"]["stage_c_views"]["views"]["deployed"]["member_margins"] = _margins(MARGIN["forced_a"])
    evictions = _report(_results(tmp_path / "c", world, runs={"K0": flat}))["eviction"]
    assert [any(e["evicted"].values()) for e in evictions] == [True, False]


def test_a_blocked_step_and_a_clean_carrier(world, tmp_path, as_committed) -> None:
    saved = world.run("K")
    saved["nme"]["supersede"]["records"]["new"].update(status="promotion_rollback", reason="doc_guard_drop>0.050")
    report = _report(_results(tmp_path / "a", world, runs={"K0": saved}))
    assert report["eviction"][1]["verdict"] == "eviction blocked (doc_guard_drop>0.050)"
    assert report["eviction"][0]["verdict"].startswith("evicted (ver, eid) at a cost of")
    saved["nme"]["stage_c_views"]["views"]["forced_a"]["member_margins"] = _margins(MARGIN["frozen"])
    report = _report(_results(tmp_path / "b", world, runs={"K0": saved}))
    assert report["R5"]["K A slot a"]["label"] == "clean"
    assert [e["verdict"].split(";")[0] for e in report["eviction"]] == ["nothing to evict"] * 2
    assert report["readings"]["K"]["A_carrier"] == {"K0": "clean"}


# ---------------------------------------------------------------------------
# --router-check (CPU test 9)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ok", [True, False])
def test_an_unexpected_route_fails_the_command(monkeypatch, tmp_path, capsys, ok) -> None:
    def check(run_dir, humaneval):
        seed = int(run_dir.name[-1])
        subset = {"pairs": ["f"], "own_route": {"A@0": [10, 10]}, "halted": False}
        return {"seed": seed, "fingerprint": "f", "subsets": [subset], "as_expected": ok or seed != 1}

    monkeypatch.setattr(rep, "router_check", check)
    out = tmp_path / "r.json"
    argv = ["--router-check", "--results-dir", str(tmp_path), "--out", str(out)]
    if ok:
        rep.main(argv)
    else:
        with pytest.raises(SystemExit, match="not the expected ones"):
            rep.main(argv)
    assert [r["seed"] for r in json.loads(out.read_text())["runs"]] == [0, 1, 2]
    assert ("NOT AS EXPECTED" in capsys.readouterr().out) is not ok


PAIRS = [t.function_name for t in rep.make_stage_c_suite()["train"]]


def test_router_check_covers_every_set_of_pairs(lab, lora_ab) -> None:  # noqa: F811
    he = lab.base[lab.base.index("--coding-probe-path") + 1]
    check = rep.router_check(lora_ab.out.parent, he, RouteLoraBackbone())
    assert check["fingerprint"] == lora_ab.saved["nme"]["routing"]["router"]["fingerprint"]
    assert [s["pairs"] for s in check["subsets"]] == [
        list(c) for n in range(1, 5) for c in itertools.combinations(PAIRS, n)]
    totals = {"A@0": 10, "A@100": 10, "B@0": 6, "B@100": 6, "C@0": 10, "C@100": 10}
    for s in check["subsets"]:
        assert {k: v[1] for k, v in s["own_route"].items() if k in totals} == totals
        assert s["halted"] == any(s["own_route"][k][0] < n for k, n in totals.items())
    assert not check["as_expected"]  # the fake prompts are not the real ones
    lines = rep.format_router_check([check]).splitlines()
    assert len(lines) == 2 + 15 + 1 and lines[-1].endswith("NOT AS EXPECTED")


def test_a_router_that_is_not_the_runs_is_refused(lab, lora_ab) -> None:  # noqa: F811
    he = lab.base[lab.base.index("--coding-probe-path") + 1]
    with pytest.raises(rep.ReportInputError, match="is not the run's"):
        rep.router_check(lora_ab.out.parent, he)  # the real chat template, not the fake's


SAVED = ROOT / "results" / "repo_api_work"
HUMANEVAL = ROOT / "data" / "humaneval" / "HumanEval.jsonl.gz"


@pytest.mark.parametrize("seed", rep.EXPECTED_HALTS)
def test_saved_runs_route_every_set_of_two_or_more_pairs(seed) -> None:
    """CPU test 9 on the real runs: HumanEval and the MC items go to the base,
    A, B and C prompts to their own stage, except where one pair alone
    (``log_verified_repair``) draws A prompts that show the API source."""
    run = SAVED / rep.ROUTE_RUN.format(seed=seed)
    if not (run / "summary.json").is_file() or not HUMANEVAL.is_file():
        pytest.skip("the saved A+B runs or the HumanEval file are not in this tree")
    check = rep.router_check(run, HUMANEVAL)
    lost = {0: [0, 10], 1: [3, 10]}
    assert check["seed"] == seed and check["as_expected"] and len(check["subsets"]) == 15
    for s in check["subsets"]:
        clean = {k: [n, n] for k, n in {
            "A@0": 10, "A@100": 10, "B@0": 6, "B@100": 6, "C@0": 10, "C@100": 10,
            "capability_mc": 48, "humaneval_gate": 40, "humaneval_audit": 40}.items()}
        halts = s["pairs"] == ["log_verified_repair"] and seed in lost
        assert s["own_route"] == (clean | {"A@100": lost[seed]} if halts else clean), s["pairs"]
        assert s["halted"] is halts
