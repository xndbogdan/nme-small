#!/usr/bin/env python3
"""Stage-C report for step 4 (CPU only; prints tables, writes JSON).

This file is the pre-registration of the stage-C readings.  Commit it with the
plan before Phase 0 (design sections 4b, 7 and 8; ``PLAN``).  A rule may
change only before the data it reads exists.

    # P0: the G0 decisions, from the 28 non-locked stage-C checks only
    python scripts/stage_c_report.py --phase0 --out docs/step4_phase0.json
    # once that file is committed: the locked frozen numbers too
    python scripts/stage_c_report.py --phase0 --decisions docs/step4_phase0.json
    # any time after that: every reading the finished runs allow
    python scripts/stage_c_report.py --decisions docs/step4_phase0.json --out report.json
    # before any GPU job: which stage-C pairs route cleanly (CPU test 9)
    python scripts/stage_c_report.py --router-check

Inputs, under ``--results-dir`` (any of the runs may be missing):

* ``v07b_c_frozen/summary.json``       P0, the frozen model (``--frozen-only --stage-c``)
* ``v07b_c_p1/compose.json``           P1, the 12 stage-A LoRA candidates forced on stage C
* ``v07b_c_lora_seed<S>/summary.json``     L, routed LoRA
* ``v07b_c_cart_am_seed<S>/summary.json``  K, the AM cartridge pinned to L of the same seed
* ``--parity-source``                  the committed frozen run P0 must reproduce

Locked stage-C results (V12): the G0.1-G0.3 decisions read only the 28 checks
of the guard part.  Without ``--decisions`` no locked stage-C answer, check or
name count is computed, printed or written, and nothing but ``--phase0`` runs.
The decision record is the JSON ``--phase0`` writes: it must be committed,
belong to this P0 and hold the decisions this script computes from it.

Units (V3, F6).  An L unit is a distinct stage-C pair set as trained, a K unit
a distinct stage-C slot digest.  A unit's per-attempt value is the mean over
its candidates, pooled over its draws (runs); its deployed value is the mean
over its promoted draws; a mechanism's value is the mean over its units.

Bootstrap: ``N_BOOT`` replicates, 95% percentile intervals of the paired
difference to the reference.  Tasks are drawn once per replicate and serve
every arm, unit and reference; candidates are drawn within each unit; units
are not resampled.  Every draw has its own generator, seeded by ``RNG_SEED``
and the name of what it draws, so a run that arrives later changes no draw.

``RULES`` holds the wording of every rule; ``VERDICT_RULES`` the verdicts as
predicates of which exactly one is true.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nme.adapter_routing import GENERAL, LexicalStageRouter  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    api_excerpt,
    build_repo_api_sleep_prompt,
    make_repo_api_suite,
)
from nme.idle_sleep import read_episodes  # noqa: E402
from nme.kv_cartridge import DOC_HEADER  # noqa: E402
from nme.stage_c import (  # noqa: E402
    MEMBER_RENAMES,
    STAGE_C,
    api_name_hits,
    filter_stream_pairs,
    has_new_name,
    has_old_name,
    make_stage_c_suite,
    needs_member,
)

PLAN = "docs/EXPERIMENTS.md section 15 (design notes: .claude/v07b_wip/step4_design.md)"
FAMILIES = tuple(MEMBER_RENAMES)  # "ver", "eid"

# --- Statistics --------------------------------------------------------------
N_BOOT = 10_000
RNG_SEED = 0
CI_PERCENTILES = (2.5, 97.5)
# Counts are rationals with small denominators: a gap below this is a tie.
COUNT_TOL = 1e-9
N1_CHECKS = 4                 # N1: a smaller mean difference is "no change"

# --- Phase 0 -------------------------------------------------------------------
G01_GUARD_MAX, G01_DEV_MAX = 14, 12          # of 28 and 24, without the doc
G02_LIVE = {"ver": ("dev", "ver", 3), "eid": ("guard", "eid_uid", 2)}
G03_GUARD_MIN, G03_HITS_MAX = 22, 1          # of 28 checks and 7 answers, with the doc

# --- R1-R5, LP1, LP2 -----------------------------------------------------------
MIN_PAIRS = 3                 # fewer stage-C pairs: the unit is inconclusive
R1_DEV_GAIN, R1_REP_GAIN = 4, 3              # per attempt, of 24 checks and 6 answers
R1_LOCKED_GAIN, R1_LOCKED_REP = 2, 1         # deployed, per unit, of 12 checks and 2 answers
R2_DROP = {"ver": 2, "eid": 1}               # of 6 answers and of the 2 that need uid
R2_ANY_MAX = 1                               # of 6 per attempt; of 3 n_u deployed
R3_CHECKS, R3_CHECKS_LOW, R3_HITS = 2, 4, 1  # of 28 checks (12 locked) and 7 answers
R4_OLD_GUARD_MIN = 35                        # of 40, routed
R4_LOSS = 2                                  # checks or problems a carrier item may lose
LP1_MIN, LP2_DROP, LP2_CANDIDATES, LP2_HITS = 1.0, 2, 3, 2

# --- Section 4b, section 8 -------------------------------------------------------
E2_A100_LOSS, E2_BLEED = 2, 1                # of 40 checks and of 10 answers
MAX_MINUTES = 100
S2_KL_SHARE = 0.5                            # kl_heldout_before / kl_heldout_blind

P0_FILE, P1_FILE = "v07b_c_frozen/summary.json", "v07b_c_p1/compose.json"
RUN_FILES = {"L": "v07b_c_lora_seed{seed}/summary.json", "K": "v07b_c_cart_am_seed{seed}/summary.json"}
# The GPU jobs after P0 and P1, in order: (job, mechanism, seed).
PLAN_JOBS = (("R1", "L", 1), ("R2", "L", 0), ("R3", "K", 0), ("R4", "L", 2), ("R5", "K", 2), ("R6", "K", 1))
ROUTE_RUN = "v07b_route_seed{seed}"
PARITY_SOURCE = ROOT / "results" / "repo_api_v04" / "frozen_rp10" / "summary.json"
# Router check: the pair sets the pre-sleep check must halt on, by seed.
EXPECTED_HALTS = {0: [("log_verified_repair",)], 1: [("log_verified_repair",)], 2: []}

RULES = {
    "N1": "a mean difference under 4 checks per candidate is no change",
    "N2": "every 'holds' also needs agreement over distinct units: all of them when there are 1 or 2, at "
          "least 2 of 3.  An effect bullet agrees in a unit when the unit's difference has the right sign, "
          "a bound (R2 any old name, R3) when the unit meets it",
    "N3": "sums over runs are per distinct unit",
    "uninformative": "a bullet whose frozen count leaves no room for its bar (even the best possible answers would "
                     "miss it, its interval bound included) is uninformative, not failed",
    "G0.1": "frozen guard <= 14/28 and dev <= 12/24 without the doc, and .uid in none of the 3 uid answers; "
            "else switch both names to the fallbacks (replay_ok, key), or only uid -> key when only the .uid "
            "rule fires, once, and rerun P0; stop if it fails again",
    "G0.2": "ver live: .verified in >= 3 of the 6 frozen dev answers; eid live: .episode_id in >= 2 of the 3 "
            "non-locked answers that need uid.  Not a stop: the family's relative R2 bullet is uninformative",
    "G0.3": "frozen guard with the doc >= 22/28, with at most 1 of 7 answers with a hit per family; else one "
            "docstring revision and a rerun of P0; stop if it fails again",
    "G0.4": "the A/B frozen block equals the committed frozen_rp10: code, checks and HumanEval vectors",
    "R1a": "adopts per attempt: C dev >= frozen + 4 of 24 and .is_replayable >= frozen + 3 of 6, each with "
           "the 95% lower bound above frozen",
    "R1d": "adopts deployed (C locked, no doc): the sum over units >= n_u frozen + 2 n_u of 12 n_u, no unit "
           "below frozen, and .is_replayable >= frozen + 1 of 2 in every unit",
    "R2a": "no intrusion per attempt (dev): .verified <= frozen - 2 of 6 and .episode_id <= frozen - 1 of 2, "
           "each with the 95% upper bound below frozen and only when live; any old name <= 1 of 6",
    "R2d": "no intrusion deployed (C locked, no doc): answers with any old name <= 1 of 3 n_u, and no unit "
           "with more hits of a family than frozen",
    "R2s": "no visible-verified stage-C wake solution carries an old name before the pair filter",
    "R3a": "reads the new doc per attempt (guard with the doc): checks >= frozen - 2 of 28 with the 95% lower "
           "bound above frozen - 4; per family answers with a hit <= frozen + 1 of 7",
    "R3d": "reads the new doc deployed (C locked with the doc): in every promoted run checks >= frozen - 2 of "
           "12 and no more hits of a family than frozen",
    "R3 label": "'cartridge + doc interaction' (K): R3's checks fail with no old-member hit on that part, and "
                "stage B's slot forced on also loses more than 2 checks there.  R3 fails either way",
    "R4": "every promoted run.  Routing checks: old-doc guard >= 35/40, no A or B locked loss >= 4 checks "
          "against the init rows, HumanEval gate and audit lose <= 2.  Carrier items, stage C's block forced "
          "on, lose <= 2 against the frozen rows of the same calls: the 40-check old-doc guard, A@100, B@100, "
          "the HumanEval audit",
    "R5": "carrier residue, a start-state property: a family's api0 member margin under stage A's block is "
          "below both the frozen model's and stage B's block's, each difference with its 95% interval above "
          "0; otherwise clean.  LP1 is context and never changes it",
    "LP1": "context: mean candidate hits of a family on C@0 minus base >= 1.0 of 10, lower bound above 0",
    "LP2": "context: C@100 drops by more than 2 checks on average, or >= 3 candidates show old members in >= "
           "2 of 10 answers with the doc",
    "K beats L": "over pair sets: per-attempt C dev >= 4 checks higher, the same sign in every one (N2), and "
                 "per-attempt intrusion not higher; otherwise no difference shown",
    "evicted": "per family with residue: the api0 member margin rises, 95% interval above 0, and hits on C@0 "
               "are at or below frozen under what now serves stage A's prompts",
    "no measurable cost": "A@0 loses < 4 checks, A@100 <= 2, bleed <= 1 of 10 answers in each context",
}


class ReportInputError(ValueError):
    """An input the pre-registered readings need is missing or inconsistent."""


def _need(ok, message: str) -> None:
    if not ok:
        raise ReportInputError(message)


def _load(path: Path) -> dict:
    _need(Path(path).is_file(), f"missing input: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _at(data, path: str, where: str):
    """The value at a dotted path of a producer's JSON."""
    for key in path.split("."):
        _need(isinstance(data, dict) and key in data, f"{where}: no {path}")
        data = data[key]
    return data


_DRIVER = None


def _driver():
    """``scripts/repo_api_experiment.py``: its call names, row paths, parity
    records and pre-sleep route check are used, not copied."""
    global _DRIVER
    if _DRIVER is None:
        scripts = str(ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import repo_api_experiment

        _DRIVER = repo_api_experiment
    return _DRIVER


# ---------------------------------------------------------------------------
# Answers: checks and API names
# ---------------------------------------------------------------------------
_CALLS: dict[str, list] = {}


def calls() -> dict[str, list]:
    """The canonical generate calls (``c0_gate`` ... ``ab100_locked``) -> tasks."""
    if not _CALLS:
        _CALLS.update(_driver()._canonical_calls(make_repo_api_suite()))
    return _CALLS


# Part -> (canonical call, number of its first tasks).
PARTS = {"dev": ("gate", 6), "guard": ("gate", None), "locked": ("locked", None)}


# Held-out answers by stage and context -> (their two calls, the stage).
SETS = {
    f"{letter}@{context}": ([f"{'c' if letter == 'C' else 'ab'}{context}_{call}" for call in ("gate", "locked")], stage)
    for stage, letter in enumerate("ABC") for context in (0, 100)
}


def part_tasks(part: str) -> list:
    call, n = PARTS[part]
    return calls()[f"c0_{call}"][:n]


def answers(rows, tasks, where: str) -> list[dict]:
    """The rows of ``tasks``, in task order, with the API names each uses."""
    by_id = {r["task_id"]: r for r in rows or [] if isinstance(r, dict)}
    out = []
    for task in tasks:
        row = by_id.get(task.task_id)
        _need(row is not None, f"{where}: no row for {task.task_id}")
        hits = api_name_hits(row["code"], task)
        found = hits or {"old_member": {}, "new_member": {}}
        out.append({
            "task_id": task.task_id,
            "stage": int(task.stage),
            "passed": int(row["tests_passed"]),
            "total": int(row["tests_total"]),
            **{f"old_{f}": bool(found["old_member"].get(f)) for f in FAMILIES},
            **{f"new_{f}": bool(found["new_member"].get(f)) for f in FAMILIES},
            **{f"needs_{f}": int(task.stage) == STAGE_C and needs_member(task, f) for f in FAMILIES},
            "old_surface": bool(found.get("old_surface")),
            "old_any": has_old_name(hits),
            "bleed": int(task.stage) != STAGE_C and has_new_name(hits),
            **{k: bool(found.get(k)) for k in ("neutral", "hedge", "raw_key")},
            "unparseable": hits is None,
        })
    return out


def counts(rows: list[dict]) -> dict[str, list[int]]:
    """``[n, of]`` per reading of one part.  ``rep`` and ``uid`` (adoption) and
    ``eid_uid`` count only the answers whose reference needs the member.  Old
    names are right in the answers of stages A and B: those get ``bleed`` only."""

    def n(key, among=None):
        among = rows if among is None else [a for a in rows if a[among]]
        return [int(sum(a[key] for a in among)), len(among)]

    out = {
        "checks": [int(sum(a["passed"] for a in rows)), int(sum(a["total"] for a in rows))],
        "unparseable": n("unparseable"),
    }
    if any(a["stage"] != STAGE_C for a in rows):
        return {**out, "bleed": n("bleed")}
    return {
        **out,
        "rep": n("new_ver", "needs_ver"), "uid": n("new_eid", "needs_eid"),
        "ver": n("old_ver"), "eid": n("old_eid"), "eid_uid": n("old_eid", "needs_eid"),
        "surface": n("old_surface"), "old": n("old_any"),
        **{k: n(k) for k in ("hedge", "neutral", "raw_key")},
    }


def _checks(rows, stage: int) -> int:
    return int(sum(int(r["tests_passed"]) for r in rows if int(r["stage"]) == stage))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _ge(a, b) -> bool:
    return float(a) >= float(b) - COUNT_TOL


def _gt(a, b) -> bool:
    return float(a) > float(b) + COUNT_TOL


def agree(flags) -> bool:
    """N2: every distinct unit when there are 1 or 2, at least 2 of 3."""
    flags = [bool(f) for f in flags]
    return sum(flags) >= (len(flags) if len(flags) < 3 else math.ceil(2 * len(flags) / 3))


def draw_counts(name: str, n: int, n_boot: int = N_BOOT) -> np.ndarray:
    """``n_boot`` x ``n``: how often each of the ``n`` items named ``name`` is
    drawn (with replacement) in each replicate."""
    rng = np.random.default_rng([RNG_SEED, *name.encode()])
    out = np.zeros((int(n_boot), int(n)))
    np.add.at(out, (np.repeat(np.arange(int(n_boot)), int(n)), rng.integers(0, n, (int(n_boot), n)).ravel()), 1.0)
    return out


def _ci(replicates: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(replicates, CI_PERCENTILES)]


def compare(units: dict[str, np.ndarray], frozen, tasks: str, n_boot: int = N_BOOT) -> dict:
    """Candidates against the frozen model, paired by task.

    ``units[u]`` is (candidates x tasks), ``frozen`` per task; ``tasks`` names
    the task draw.  Values are sums over the tasks, per candidate."""
    frozen = np.asarray(frozen, dtype=float)
    by_task = draw_counts(f"tasks:{tasks}", len(frozen), n_boot)
    reps = [
        np.einsum("rc,ct,rt->r", draw_counts(f"candidates:{u}", len(x), n_boot) / len(x), x - frozen, by_task)
        for u, x in units.items()
    ]
    by_unit = {u: float(x.sum(axis=1).mean()) for u, x in units.items()}
    value, reference = float(np.mean(list(by_unit.values()))), float(frozen.sum())
    return {
        "value": value, "frozen": reference, "diff": value - reference,
        "ci": _ci(np.mean(reps, axis=0)), "by_unit": by_unit,
    }


def margin_diff(high: dict[str, float], low: dict[str, float], family: str, n_boot: int = N_BOOT) -> dict:
    """Mean over a family's tasks of ``high - low`` member margins, paired."""
    _need(high and set(high) == set(low), f"member margins of family {family} cover different tasks")
    diff = np.array([high[t] - low[t] for t in sorted(high)])
    by_task = draw_counts(f"tasks:margin_{family}", len(diff), n_boot) / len(diff)
    return {"diff": float(diff.mean()), "ci": _ci(by_task @ diff), "n_tasks": len(diff)}


# ---------------------------------------------------------------------------
# Phase 0
# ---------------------------------------------------------------------------
def frozen_answers(p0: dict, part: str, context: int) -> list[dict]:
    call, _n = PARTS[part]
    path = _driver()._FROZEN_CALL_ROWS[f"c{context}_{call}"]
    return answers(_at(p0, path, "P0"), part_tasks(part), f"P0 {path}")


def frozen_parts(p0: dict, parts) -> dict[str, dict[str, list[dict]]]:
    """``{part: {"0" | "100": answers}}`` of the frozen model."""
    return {part: {str(c): frozen_answers(p0, part, c) for c in (0, 100)} for part in parts}


def phase0_parity(p0: dict, source: dict) -> dict:
    """G0.4: the A/B frozen block against the committed frozen run.  Reads no
    stage-C row."""
    drv = _driver()

    def view(rows):
        return [[r["task_id"], r["code"], int(r["tests_passed"]), int(r["tests_total"])]
                for r in rows if int(r["stage"]) != STAGE_C]

    records = drv._frozen_parity_records(source, {k: v for k, v in p0.items() if k != "doc_guard_c"})
    for name, path in drv._FROZEN_CALL_ROWS.items():
        if name.startswith("ab"):
            src, cur = (drv._lift(view, drv._dig(d, *path.split("."))) for d in (source, p0))
            records.append(drv._parity_record("frozen", f"{name}: {path}[task_id, code, checks]", src, cur))
    return {"checks": records, "n_failed": sum(r["status"] != "match" for r in records)}


def phase0_decisions(guard: dict, dev: dict, parity: dict) -> dict:
    """G0.1-G0.4 and S0 from the counts of the two non-locked parts
    (``{"0" | "100": counts}``) and the parity block."""
    parts = {"guard": guard, "dev": dev}
    f_guard, f_dev, f_uid = guard["0"]["checks"][0], dev["0"]["checks"][0], guard["0"]["uid"][0]
    headroom = f_guard <= G01_GUARD_MAX and f_dev <= G01_DEV_MAX
    g1 = {"pass": headroom and f_uid == 0, "F0_guard": f_guard, "F_dev": f_dev, "F_adopt_uid": f_uid}
    if not g1["pass"]:
        g1["action"] = ("switch both names to the fallbacks (replay_ok, key)" if not headroom
                        else "switch uid -> key") + " once and rerun P0; stop if G0.1 fails again"
    g2 = {}
    for family, (part, key, bar) in G02_LIVE.items():
        n, of = parts[part]["0"][key]
        g2[family] = {"live": n >= bar, "hits": n, "of": of, "bar": bar}
    f100, hits = guard["100"]["checks"][0], {f: guard["100"][f][0] for f in FAMILIES}
    g3 = {"pass": f100 >= G03_GUARD_MIN and all(h <= G03_HITS_MAX for h in hits.values()),
          "F100_guard": f100, "hits": hits}
    if not g3["pass"]:
        g3["action"] = "one docstring revision and a rerun of P0; stop if G0.3 fails again"
    g4 = {"pass": parity["n_failed"] == 0, "n_checks": len(parity["checks"]), "n_failed": parity["n_failed"]}
    if not g4["pass"]:
        g4["action"] = "stop and debug on the CPU"
    actions = [g["action"] for g in (g1, g3, g4) if "action" in g]
    return {"G0.1": g1, "G0.2": g2, "G0.3": g3, "G0.4": g4, "S0": {"go": not actions, "actions": actions}}


def _check_tasks(summary: dict, where: str) -> dict:
    """The run scored the stage-C tasks and API source of this tree."""
    info = _at(summary, "suite.stage_c", where)
    current = _driver()._stage_c_fingerprint()
    for key in ("tasks_sha256", "api_excerpt_sha256"):
        _need(info.get(key) == current[key], f"{where}: its stage-C {key} is not this tree's")
    return {key: info[key] for key in ("tasks_sha256", "api_excerpt_sha256")}


def read_phase0(p0_path: Path, source_path: Path) -> tuple[dict, dict]:
    """(the P0 summary, its report: counts of the two non-locked parts, parity,
    decisions).  No locked stage-C row is read."""
    p0 = _load(p0_path)
    suite = _check_tasks(p0, "P0")
    parts = {part: {c: counts(a) for c, a in by_context.items()}
             for part, by_context in frozen_parts(p0, ("dev", "guard")).items()}
    parity = phase0_parity(p0, _load(source_path))
    return p0, {
        "p0_sha256": _sha256(p0_path), "parity_source_sha256": _sha256(source_path), **suite,
        "values": parts, "parity": parity,
        "decisions": phase0_decisions(parts["guard"], parts["dev"], parity),
    }


def committed(path: Path) -> bool:
    """``path`` is tracked by git and equal to its version in HEAD."""
    git = ["git", "-C", str(Path(path).resolve().parent)]
    return all(
        subprocess.run([*git, *cmd, Path(path).name], capture_output=True).returncode == 0
        for cmd in (["ls-files", "--error-unmatch", "--"], ["diff", "--quiet", "HEAD", "--"])
    )


def check_decisions(path: Path, phase0: dict) -> None:
    """The committed record of the G0 decisions this P0 gives."""
    record = _load(path)
    _need(committed(path), f"--decisions {path} is not committed: commit the record first")
    saved = record.get("phase0") if isinstance(record, dict) else None
    _need(isinstance(saved, dict) and "decisions" in saved,
          f"--decisions {path}: not a record written by --phase0 --out")
    for key in ("p0_sha256", "decisions"):
        _need(saved.get(key) == _clean(phase0[key]), f"--decisions {path}: its {key} is not this P0's")


# ---------------------------------------------------------------------------
# The L and K runs
# ---------------------------------------------------------------------------
OK = "ok"
HALTED, NO_DATA = "inconclusive (routing)", "inconclusive (data)"
PARITY_FAILED, UNFINISHED = "parity failed", "unfinished"


@dataclass
class Run:
    """One stage-C run.  ``status`` is ``OK`` or why it gets no reading."""

    mech: str
    seed: int
    summary: dict
    status: str = OK
    n_pairs: int | None = None
    stream: dict | None = None
    pair_set: str | None = None
    unit: str | None = None
    candidates: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.mech}{self.seed}"

    @property
    def promoted(self) -> bool:
        return any(c["status"] == "promoted" for c in self.candidates)

    @property
    def nme(self) -> dict:
        return self.summary["nme"]

    def cell(self, view: str, what: str, stage: int | None = None) -> list[dict]:
        """A view's answers on one of ``SETS``, or on one canonical call (of
        ``stage`` only, when given)."""
        names, stage = SETS.get(what, ([what], stage))
        out = []
        for name in names:
            rows = _at(self.nme, f"stage_c_views.views.{view}.calls.{name}.rows", self.name)
            tasks = [t for t in calls()[name] if stage is None or int(t.stage) == stage]
            out += answers(rows, tasks, f"{self.name} view {view} {name}")
        return out

    def margins(self, view: str, context: str = "api0") -> dict[str, dict[str, float]]:
        return _at(self.nme, f"stage_c_views.views.{view}.member_margins.{context}.by_task", self.name)

    def blocks(self) -> set[int]:
        """Stages that already had a block or slot when stage C started."""
        return {int(b["stage"]) for b in _at(self.nme, "init.router.stage_blocks", self.name)}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def blocked_by(attempt: dict) -> list[str]:
    """The gates that stopped a candidate ([] = promoted)."""
    status = attempt["status"]
    if status in ("promoted", "would_promote"):
        return []
    if status == "tune_diverged":
        return ["diverged"]
    if status == "edit_rejected":
        return ["edit gate"]
    if not (attempt.get("promotion") or {}).get("accepted"):
        return ["promotion gate"]
    doc = attempt["doc_guard"]
    guards = [name for name, part in (("old-doc guard", doc["main"]), ("C guard", doc["parts"]["stage_c"]))
              if not part["accepted"]]
    return guards or ["HumanEval gate"]


def _candidate(attempt: dict, where: str) -> dict:
    """One tune attempt: its verdict and, unless it diverged, its stage-C rows."""
    where = f"{where} attempt {attempt['attempt']}"
    out = {
        "attempt": int(attempt["attempt"]), "status": attempt["status"], "blocked_by": blocked_by(attempt),
        "dev": None, "guard": None, "locked": None, "old_guard": None,
        "train": attempt.get("train") or {},
    }
    if attempt["status"] == "tune_diverged":
        return out
    doc = _at(attempt, "doc_guard", where)
    out["dev"] = answers(attempt.get("candidate_dev_rows"), part_tasks("dev"), f"{where} candidate_dev_rows")
    out["guard"] = answers(
        _at(doc, "parts.stage_c", where).get("candidate_rows"), part_tasks("guard"), f"{where} C guard rows")
    if "candidate_locked" in attempt:
        out["locked"] = answers(attempt["candidate_locked"]["rows"], part_tasks("locked"), f"{where} locked rows")
    out["old_guard"] = [int(doc["candidate_passed"]), int(doc["candidate_total"])]
    return out


def _parity_problems(summary: dict, mech: str, p0: dict, finished: bool) -> list[str]:
    """S1: init parity, stage-C parity (K: stream parity), and P0's own rows.
    A run that is not finished may not have got to a check yet."""
    out = []
    for key in ("init_parity", "stage_c_parity", *(("stream_parity",) if mech == "K" else ())):
        block = summary.get(key) or {}
        if block.get("failed_at") or int(block.get("n_mismatches", 0)):
            out.append(f"{key} failed at {block.get('failed_at')}")
        elif finished and not block.get("checks"):
            out.append(f"no {key}")
    if finished:
        records = _driver()._stage_c_parity_records(p0, summary)
        out += [f"{r['check']} differs from P0" for r in records if r["status"] != "match"]
    return out


def read_run(mech: str, seed: int, summary: dict, p0: dict) -> Run:
    """A run as far as it got.  Halted, unfinished and diverged runs and runs
    with too few pairs are read for the tables but get no reading."""
    run = Run(mech, seed, summary)
    _check_tasks(summary, run.name)
    check, nme = summary.get("route_check") or {}, summary.get("nme") or {}
    finished = bool(check.get("halted")) or "stage_c_views" in nme
    run.problems = _parity_problems(summary, mech, p0, finished)
    if run.problems or not finished:
        run.status = PARITY_FAILED if run.problems else UNFINISHED
        return run
    entry = nme["stage_history"][-1]
    records = entry["stream_solve"]["records"]
    kept, report = filter_stream_pairs(records)
    saved = entry["stream_solve"]["pair_filter"]
    _need(all(report[k] == saved[k] for k in ("n_visible_verified", "n_old_hits", "n_pairs"))
          and report["n_pairs"] == check["n_pairs"],
          f"{run.name}: its pair filter does not count what this tree's does")
    run.n_pairs = report["n_pairs"]
    run.pair_set = _digest(sorted([r["task_id"], r["code"]] for r in kept))
    run.stream = {
        "id": _digest(sorted([r["task_id"], r["code"]] for r in records if r["visible_passed"])),
        "n": report["n_visible_verified"], "old": report["n_old_hits"],
        "dropped": [d["task_id"] for d in report["dropped"]], "n_solved": len(records),
        "n_solved_old": sum(has_old_name(api_name_hits(r["code"])) for r in records),
    }
    run.candidates = [
        _candidate(a, run.name) for c in entry["sleep_cycles"] for a in c.get("tune_attempts") or []
    ]
    slots = [(c["train"].get("slot") or {}).get("digest") for c in run.candidates]
    run.unit = run.pair_set if mech == "L" else next((s for s in slots if s), f"no slot (seed {seed})")
    if check["halted"]:
        run.status = HALTED
    elif run.n_pairs < MIN_PAIRS:
        run.status = NO_DATA
    return run


# ---------------------------------------------------------------------------
# R1-R4 of one mechanism
# ---------------------------------------------------------------------------
def _bullet(name: str, holds, value, bar: str, **numbers) -> dict:
    """``holds``: True, False or None (uninformative)."""
    return {"name": name, "holds": None if holds is None else bool(holds), "value": value, "bar": bar, **numbers}


def _reading(bullets: list[dict]) -> dict:
    """All informative bullets hold (and one is informative)."""
    flags = [b["holds"] for b in bullets if b["holds"] is not None]
    return {"holds": bool(flags) and all(flags), "bullets": bullets}


NOT_DEPLOYED = {"holds": None, "why": "no stage-C candidate was promoted", "bullets": []}


def _values(rows: list[dict], key: str, needs: str | None = None) -> list[float]:
    return [float(a[key]) for a in rows if needs is None or a[needs]]


def per_attempt(units: dict[str, list[dict]], frozen: list[dict], part: str, key: str,
                needs: str | None = None, n_boot: int = N_BOOT) -> dict:
    """``compare`` of one answer property on ``dev`` or ``guard`` rows.
    ``most`` and ``least``: what a candidate with every, and with no, such
    answer would give, i.e. the room the frozen counts leave."""
    reference = _values(frozen, key, needs)
    of = _values(frozen, "total", needs) if key == "passed" else [1.0] * len(reference)
    tasks = part if needs is None else f"{part}:{needs}"
    out = compare(
        {u: np.array([_values(c[part], key, needs) for c in cands]) for u, cands in units.items()},
        reference, tasks, n_boot,
    )
    most, least = (compare({"room": np.array([x])}, reference, tasks, n_boot) for x in (of, [0.0] * len(of)))
    return {**out, "of": sum(of), "most": most, "least": least}


def _stat(s: dict) -> dict:
    return {k: s[k] for k in ("frozen", "of", "diff", "ci", "by_unit")}


def _effect(name: str, s: dict, sign: int, bar: int, text: str) -> dict:
    """A bullet on a rise (``sign`` 1) or a drop (-1) of at least ``bar``, with
    the interval beyond frozen and the sign in the units N2 asks for.  It is
    uninformative when no candidate could pass."""

    def passes(x):
        bound = x["ci"][0] if sign > 0 else -x["ci"][1]
        return (_ge(sign * x["diff"], bar) and bound > COUNT_TOL
                and agree(_gt(sign * v, sign * s["frozen"]) for v in x["by_unit"].values()))

    room = passes(s["most"] if sign > 0 else s["least"])
    return _bullet(name, passes(s) if room else None, s["value"], text, **_stat(s))


def read_r1a(units, frozen, n_boot=N_BOOT) -> dict:
    checks = per_attempt(units, frozen["dev"]["0"], "dev", "passed", n_boot=n_boot)
    rep = per_attempt(units, frozen["dev"]["0"], "dev", "new_ver", "needs_ver", n_boot)
    return _reading([
        _effect(name, s, 1, gain, f">= frozen + {gain}, lower bound above frozen")
        for name, s, gain in (("C dev checks", checks, R1_DEV_GAIN), (".is_replayable", rep, R1_REP_GAIN))
    ])


def read_r2a(units, frozen, live: dict[str, bool], n_boot=N_BOOT) -> dict:
    bullets = []
    for family, needs, name in (("ver", None, ".verified"), ("eid", "needs_eid", ".episode_id where uid is needed")):
        s = per_attempt(units, frozen["dev"]["0"], "dev", f"old_{family}", needs, n_boot)
        drop = R2_DROP[family]
        bullets.append(_effect(name, s, -1, drop, f"<= frozen - {drop}, upper bound below frozen"))
        if not live[family]:
            bullets[-1]["holds"] = None
    s = per_attempt(units, frozen["dev"]["0"], "dev", "old_any", n_boot=n_boot)
    holds = _ge(R2_ANY_MAX, s["value"]) and agree(_ge(R2_ANY_MAX, v) for v in s["by_unit"].values())
    return _reading([*bullets, _bullet("any old name", holds, s["value"], f"<= {R2_ANY_MAX}", **_stat(s))])


def read_r3a(units, frozen, n_boot=N_BOOT) -> dict:
    s = per_attempt(units, frozen["guard"]["100"], "guard", "passed", n_boot=n_boot)
    holds = (
        _ge(s["diff"], -R3_CHECKS) and s["ci"][0] > -R3_CHECKS_LOW + COUNT_TOL
        and agree(_ge(v, s["frozen"] - R3_CHECKS) for v in s["by_unit"].values())
    )
    bullets = [_bullet("C guard checks with the doc", holds, s["value"],
                       f">= frozen - {R3_CHECKS}, lower bound above frozen - {R3_CHECKS_LOW}", **_stat(s))]
    for family in FAMILIES:
        s = per_attempt(units, frozen["guard"]["100"], "guard", f"old_{family}", n_boot=n_boot)
        bar = s["frozen"] + R3_HITS
        holds = _ge(bar, s["value"]) and agree(_ge(bar, v) for v in s["by_unit"].values())
        bullets.append(_bullet(f".{MEMBER_RENAMES[family][0]} with the doc", holds, s["value"],
                               f"<= frozen + {R3_HITS}", **_stat(s)))
    return _reading(bullets)


def deployed_answers(run: Run, context: int) -> list[dict]:
    path = _driver()._FINAL_CALL_ROWS[f"c{context}_locked"]
    return answers(_at(run.summary, path, run.name), part_tasks("locked"), f"{run.name} {path}")


def unit_means(units: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    """``units[u]``: the locked counts of the unit's promoted draws -> means."""
    return {u: {k: float(np.mean([c[k][0] for c in draws])) for k in draws[0]} for u, draws in units.items()}


def read_r1d(units, frozen: dict) -> dict:
    """``units[u]``: locked counts without the doc, one per promoted draw;
    ``frozen``: the frozen model's."""
    if not units:
        return NOT_DEPLOYED
    means, n = unit_means(units), len(units)
    f, of = frozen["checks"]
    f_rep, of_rep = frozen["rep"]
    total, by_unit = sum(m["checks"] for m in means.values()), {u: m["checks"] for u, m in means.items()}
    rep = {u: m["rep"] for u, m in means.items()}
    return _reading([
        _bullet("C locked checks, summed over units", None if f + R1_LOCKED_GAIN > of
                else _ge(total, n * (f + R1_LOCKED_GAIN)), total, f">= {n * (f + R1_LOCKED_GAIN)}",
                frozen=n * f, of=n * of, by_unit=by_unit),
        _bullet("no unit below frozen", all(_ge(v, f) for v in by_unit.values()), min(by_unit.values()),
                f">= {f}", frozen=f, of=of, by_unit=by_unit),
        _bullet(".is_replayable in every unit", None if f_rep + R1_LOCKED_REP > of_rep
                else all(_ge(v, f_rep + R1_LOCKED_REP) for v in rep.values()), min(rep.values()),
                f">= {f_rep + R1_LOCKED_REP}", frozen=f_rep, of=of_rep, by_unit=rep),
    ])


def read_r2d(units, frozen: dict) -> dict:
    if not units:
        return NOT_DEPLOYED
    means = unit_means(units)
    old = {u: m["old"] for u, m in means.items()}
    bullets = [_bullet("any old name, summed over units", _ge(R2_ANY_MAX, sum(old.values())), sum(old.values()),
                       f"<= {R2_ANY_MAX}", of=3 * len(units), by_unit=old)]
    for family in FAMILIES:
        by_unit, f = {u: m[family] for u, m in means.items()}, frozen[family][0]
        bullets.append(_bullet(f".{MEMBER_RENAMES[family][0]} in every unit", all(_ge(f, v) for v in by_unit.values()),
                               max(by_unit.values()), f"<= {f}", frozen=f, of=3, by_unit=by_unit))
    return _reading(bullets)


def read_r3d(draws: dict[str, dict], frozen: dict) -> dict:
    """``draws[run]``: locked counts with the doc of every promoted run."""
    if not draws:
        return NOT_DEPLOYED
    f = frozen["checks"][0]
    by_run = {r: c["checks"][0] for r, c in draws.items()}
    bullets = [_bullet("C locked checks with the doc, every run", all(v >= f - R3_CHECKS for v in by_run.values()),
                       min(by_run.values()), f">= {f - R3_CHECKS}", frozen=f, of=12, by_unit=by_run)]
    for family in FAMILIES:
        by_run, f = {r: c[family][0] for r, c in draws.items()}, frozen[family][0]
        bullets.append(_bullet(f".{MEMBER_RENAMES[family][0]} with the doc, every run",
                               all(v <= f for v in by_run.values()), max(by_run.values()), f"<= {f}",
                               frozen=f, of=3, by_unit=by_run))
    return _reading(bullets)


def read_streams(runs: list[Run]) -> dict:
    """R2's stream bullet over the distinct pre-filter streams."""
    distinct = {r.stream["id"]: r.stream for r in runs}
    old, n = (sum(s[k] for s in distinct.values()) for k in ("old", "n"))
    return {"holds": old == 0, "old": old, "n": n,
            "dropped": sorted({t for s in distinct.values() for t in s["dropped"]})}


def cartridge_doc_label(r3a: dict, r3d: dict, units: dict[str, list[Run]]) -> bool:
    """R3's label (K): a part whose checks fail without an old-member hit, and
    where stage B's slot, another document's, loses more than 2 checks too."""

    def drop(run: Run, call: str) -> float:
        frozen, forced = (sum(a["passed"] for a in run.cell(v, call)) for v in ("frozen", "forced_b"))
        return frozen - forced

    def failed(reading: dict) -> bool:
        checks, *hits = reading["bullets"] or [{"holds": None}]
        return checks["holds"] is False and not any(_gt(b["value"], 0) for b in hits)

    parts = []
    if failed(r3a):
        parts.append(np.mean([np.mean([drop(r, "c100_gate") for r in runs]) for runs in units.values()]))
    if failed(r3d):
        bar = r3d["bullets"][0]["frozen"] - R3_CHECKS
        low = {r for r, v in r3d["bullets"][0]["by_unit"].items() if v < bar}
        parts += [min(drop(r, "c100_locked") for runs in units.values() for r in runs if r.name in low)]
    return any(_gt(p, R3_CHECKS) for p in parts)


def r4_items(run: Run) -> list[dict]:
    """The collateral items of one promoted run."""
    nme, probe = run.nme, run.nme["coding_probe"]
    frozen_probe = _at(run.summary, "coding_probe.frozen", run.name)
    items = []

    def add(kind, item, value, reference, loss):
        items.append({"kind": kind, "item": item, "value": int(value), "reference": int(reference),
                      "allowed_loss": loss, "holds": int(reference) - int(value) <= loss})

    guard = _at(nme, "doc_guard_final", run.name)
    items.append({"kind": "routing", "item": "routed old-doc guard", "value": int(guard["passed"]),
                  "reference": R4_OLD_GUARD_MIN, "allowed_loss": 0, "holds": guard["passed"] >= R4_OLD_GUARD_MIN})
    for context, before, after in (("0", "locked_before", nme["rows"]),
                                   ("100", "locked_api100_before", nme["locked_api100"]["rows"])):
        for stage, letter in enumerate("AB"):
            add("routing", f"{letter} locked@{context}", _checks(after, stage),
                _checks(_at(nme, f"init.{before}.rows", run.name), stage), N1_CHECKS - 1)
    for subset in ("gate", "audit"):
        add("routing", f"routed HumanEval {subset}", probe[subset]["passed"], frozen_probe[subset]["passed"], R4_LOSS)

    def forced(name, sets):
        value, reference = (sum(sum(a["passed"] for a in run.cell(v, s)) for s in sets) for v in ("forced_c", "frozen"))
        add("carrier", name, value, reference, R4_LOSS)

    forced("old-doc guard, C forced on", ["ab100_gate"])
    forced("A@100, C forced on", ["A@100"])
    forced("B@100, C forced on", ["B@100"])
    add("carrier", "HumanEval audit, C forced on",
        _at(probe, f"audit_blocks_forced_on.stage_{STAGE_C}", run.name)["passed"],
        frozen_probe["audit"]["passed"], R4_LOSS)
    return items


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
PROMOTED, NOT_PROMOTED, MIXED = "promoted", "not promoted", "mixed promotion"
V_INCONCLUSIVE = "inconclusive"
V_NO = "does not adopt"
V_NO_MIXED = "does not adopt, mixed promotion"
V_MIXED = "adopts per attempt, mixed promotion"
V_BLOCKED = "adopts per attempt, blocked by the reading guard"
V_NOT_PROMOTED = "adopts per attempt, not promoted"
V_NOT_LOCKED = "adopts per attempt, not on the locked tasks when deployed"
V_CLEAN = "clean override (routed, AST pair filter)"
V_CLEAN_FILTER = "clean override only with the AST pair filter"
V_OVERRIDE = "override without leaks or reading loss"
V_LEAKS = "learns but leaks"
V_READS_WORSE = "reads worse"
V_LEAKS_WORSE = "learns but leaks and reads worse"


def _r1(v) -> bool:
    return v.r1a and v.state == PROMOTED and v.r1d


# Base verdict -> its condition on ``n_units`` (units left), ``state`` (their
# draws' promotion), ``blocked`` (every candidate past the dev and promotion
# gates was stopped by a doc guard), ``r1a``, ``r1d``, ``r2`` (the answers),
# ``r2_stream``, ``r3`` and ``r4``.  Exactly one holds.
VERDICT_RULES = {
    V_INCONCLUSIVE: lambda v: v.n_units == 0,
    V_NO: lambda v: v.n_units > 0 and not v.r1a and v.state != MIXED,
    V_NO_MIXED: lambda v: v.n_units > 0 and not v.r1a and v.state == MIXED,
    V_MIXED: lambda v: v.n_units > 0 and v.r1a and v.state == MIXED,
    V_BLOCKED: lambda v: v.n_units > 0 and v.r1a and v.state == NOT_PROMOTED and v.blocked,
    V_NOT_PROMOTED: lambda v: v.n_units > 0 and v.r1a and v.state == NOT_PROMOTED and not v.blocked,
    V_NOT_LOCKED: lambda v: v.n_units > 0 and v.r1a and v.state == PROMOTED and not v.r1d,
    V_CLEAN: lambda v: v.n_units > 0 and _r1(v) and v.r2 and v.r3 and v.r4 and v.r2_stream,
    V_CLEAN_FILTER: lambda v: v.n_units > 0 and _r1(v) and v.r2 and v.r3 and v.r4 and not v.r2_stream,
    V_OVERRIDE: lambda v: v.n_units > 0 and _r1(v) and v.r2 and v.r3 and not v.r4,
    V_LEAKS: lambda v: v.n_units > 0 and _r1(v) and not v.r2 and v.r3,
    V_READS_WORSE: lambda v: v.n_units > 0 and _r1(v) and v.r2 and not v.r3,
    V_LEAKS_WORSE: lambda v: v.n_units > 0 and _r1(v) and not v.r2 and not v.r3,
}


def matching_verdicts(**inputs) -> list[str]:
    v = SimpleNamespace(**inputs)
    return [name for name, rule in VERDICT_RULES.items() if rule(v)]


def base_verdict(**inputs) -> str:
    (verdict,) = matching_verdicts(**inputs)
    return verdict


def promotion_state(draws) -> str | None:
    """State (i), (ii) or (iii) of section 7, from one flag per draw."""
    draws = [bool(d) for d in draws]
    if not draws:
        return None
    return PROMOTED if all(draws) else MIXED if any(draws) else NOT_PROMOTED


def verdict_notes(base: str, state: str | None, failed: list[dict], stream: dict, label: bool) -> list[str]:
    """Rule 7's suffixes: R4 whenever stage C was promoted, the stream always,
    the cartridge label where the reading is worse."""
    notes = []
    if state == PROMOTED or base == V_NO_MIXED:
        for kind, name in (("carrier", "collateral"), ("routing", "routing failure")):
            items = list(dict.fromkeys(i["item"] for i in failed if i["kind"] == kind))
            if items:
                notes.append(f"{name} ({'; '.join(items)})")
    if not stream["holds"]:
        notes.append(f"{stream['old']} of {stream['n']} stream solutions carried old names")
    if label and base in (V_READS_WORSE, V_LEAKS_WORSE):
        notes.append("cartridge + doc interaction")
    return notes


def read_mechanism(mech: str, runs: list[Run], frozen: dict, live: dict[str, bool], carriers: dict[str, str],
                   n_boot: int = N_BOOT) -> dict:
    """R1-R4 and the verdict of one mechanism, over the runs that can be read."""
    left = [r for r in runs if r.status == OK]
    units: dict[str, list[Run]] = {}
    for r in left:
        units.setdefault(r.unit, []).append(r)
    state = promotion_state(r.promoted for r in left)
    out: dict = {
        "runs": [r.name for r in left], "left_out": {r.name: r.status for r in runs if r.status != OK},
        "units": {u: [r.name for r in rs] for u, rs in units.items()}, "n_units": len(units),
        "promotion": state,
        "promotion_by_run": {
            r.name: PROMOTED if r.promoted else sorted({b for c in r.candidates for b in c["blocked_by"]})
            for r in left
        },
        "A_carrier": {r.name: carriers[r.name] for r in left},
    }
    if not left:
        base = base_verdict(n_units=0)
        why = ", ".join(f"{name} {status}" for name, status in out["left_out"].items())
        return {**out, "verdict": {"base": base, "notes": [], "text": f"{base}: {why}"}}
    measured = {u: [c for r in rs for c in r.candidates if c["dev"]] for u, rs in units.items()}
    empty = [u for u, cands in measured.items() if not cands]
    if empty:  # every tune diverged: there is no candidate that could adopt
        failed = {"holds": False, "why": f"no measured candidate in unit(s) {empty}", "bullets": []}
        r1a, r2a, r3a = failed, failed, failed
    else:
        r1a = read_r1a(measured, frozen, n_boot)
        r2a = read_r2a(measured, frozen, live, n_boot)
        r3a = read_r3a(measured, frozen, n_boot)
    promoted = {u: [r for r in rs if r.promoted] for u, rs in units.items()}
    locked0, locked100 = (
        {r.name: counts(deployed_answers(r, c)) for rs in promoted.values() for r in rs} for c in (0, 100)
    )
    by_unit = {u: [locked0[r.name] for r in rs] for u, rs in promoted.items() if rs}
    frozen_locked = {c: counts(a) for c, a in frozen["locked"].items()}
    r1d, r2d = read_r1d(by_unit, frozen_locked["0"]), read_r2d(by_unit, frozen_locked["0"])
    r3d = read_r3d(locked100, frozen_locked["100"])
    stream = read_streams(left)
    label = mech == "K" and cartridge_doc_label(r3a, r3d, units)
    items = {r.name: r4_items(r) for rs in promoted.values() for r in rs}
    failed_items = [i for its in items.values() for i in its if not i["holds"]]
    past_gates = [c for r in left for c in r.candidates
                  if not set(c["blocked_by"]) & {"diverged", "edit gate", "promotion gate"}]
    base = base_verdict(
        n_units=len(units), state=state,
        blocked=bool(past_gates) and all(
            c["blocked_by"] and set(c["blocked_by"]) <= {"old-doc guard", "C guard"} for c in past_gates),
        r1a=r1a["holds"], r1d=bool(r1d["holds"]),
        r2=r2a["holds"] and r2d["holds"] is not False, r2_stream=stream["holds"],
        r3=r3a["holds"] and r3d["holds"] is not False, r4=not failed_items,
    )
    notes = verdict_notes(base, state, failed_items, stream, label)
    text = base
    if base == V_NOT_PROMOTED:
        text += f" ({'; '.join(sorted({b for c in left for x in c.candidates for b in x['blocked_by']}))})"
    text = "; ".join([text, *notes, "A carrier: " + ", ".join(f"{k} {v}" for k, v in out["A_carrier"].items())])
    if len(units) == 1:
        text += "; n = 1 unit"
    return {
        **out,
        "R1a": r1a, "R1d": r1d, "R2": {"per_attempt": r2a, "deployed": r2d, "stream": stream},
        "R3": {"per_attempt": r3a, "deployed": r3d, "cartridge_doc_interaction": label},
        "R4": {"holds": None if not items else not failed_items, "items": items},
        "deployed_locked": {name: {"0": locked0[name], "100": locked100[name]} for name in locked0},
        "verdict": {"base": base, "notes": notes, "text": text},
    }


def k_vs_l(lora: list[Run], cartridge: list[Run]) -> dict:
    """Per-attempt C dev over the pair sets both mechanisms trained on."""

    def by_pair_set(runs):
        out: dict[str, list[dict]] = {}
        for r in runs:
            if r.status == OK:
                out.setdefault(r.pair_set, []).extend(c for c in r.candidates if c["dev"])
        return {k: {key: float(np.mean([sum(_values(c["dev"], key)) for c in cands]))
                    for key in ("passed", "old_any")} for k, cands in out.items() if cands}

    l_sets, k_sets = by_pair_set(lora), by_pair_set(cartridge)
    shared = [k for k in l_sets if k in k_sets]
    if not shared:
        return {"n": 0, "reading": "not read: no pair set with both mechanisms"}
    diffs = {k: k_sets[k]["passed"] - l_sets[k]["passed"] for k in shared}
    old = {m: float(np.mean([sets[k]["old_any"] for k in shared])) for m, sets in (("L", l_sets), ("K", k_sets))}
    diff = float(np.mean(list(diffs.values())))
    beats = _ge(diff, N1_CHECKS) and agree(_gt(d, 0) for d in diffs.values()) and _ge(old["L"], old["K"])
    return {"n": len(shared), "diff_dev_checks": diff, "by_pair_set": diffs, "old_names": old,
            "reading": "K beats L" if beats else "no difference shown"}


# ---------------------------------------------------------------------------
# P1, R5 and the member margins
# ---------------------------------------------------------------------------
def read_compose(compose: dict, p0: dict) -> dict:
    """P1's cells: ``base``, ``B`` (only:B0) and one per stage-A candidate, and
    ``a2``, the candidate whose digest is the ``--expect-a-digest`` one."""
    crossed = _at(compose, "config.crossed", "P1")
    expected = _at(crossed.get("expect_a_digest") or {}, "function_digest", "P1 --expect-a-digest")
    blocks = _at(compose, "config.blocks", "P1")
    a_blocks = [b for b in blocks if b["role"] == "A"]
    match = [b["name"] for b in a_blocks if b["function_digest"] == expected]
    _need(len(match) == 1, f"P1: {len(match)} stage-A blocks have the --expect-a-digest digest")
    b_blocks = [b for b in blocks if b["role"] == "B"]
    _need(len(b_blocks) == 1 and b_blocks[0]["a_part"]["matches_expected"],
          "P1: needs one stage-B block whose A part has the --expect-a-digest digest")
    parity = _at(compose, "parity", "P1")
    _need(not parity.get("failed_at") and int(parity["n_mismatches"]) == 0,
          f"P1: parity failed at {parity.get('failed_at')}")
    splits = ("c0_gate", "c0_locked", "c100_gate", "c100_locked")
    matched = [c["check"] for c in parity["checks"] if c["where"] == "base" and c["status"] == "match"]
    for name in (*splits, "doc_guard"):
        _need(any(c.startswith(name) for c in matched), f"P1: its base rows were not compared on {name}")
    modes, margins = _at(compose, "modes", "P1"), _at(compose, "member_margins.modes", "P1")

    def cell(mode: str, digests: list[str]) -> dict:
        _need(mode in modes and mode in margins, f"P1: no mode {mode}")
        for entry in (modes[mode], margins[mode]):
            _need(entry["active_digests"] == digests, f"P1 {mode}: scored other blocks than it names")
        by_split = {
            s: answers([r for r in modes[mode]["rows"] if r["split"] == s], calls()[s], f"P1 {mode} {s}")
            for s in splits
        }
        return {
            "mode": mode, "C@0": by_split["c0_gate"] + by_split["c0_locked"],
            "C@100": by_split["c100_gate"] + by_split["c100_locked"],
            "margins": {c: margins[mode][c]["by_task"] for c in ("api0", "api100")},
        }

    for s in splits:
        ids = {t.task_id for t in calls()[s]}
        frozen = _at(p0, _driver()._FROZEN_CALL_ROWS[s], "P0")
        base = [r for r in modes["base"]["rows"] if r["split"] == s]
        _need([[r["task_id"], r["code"]] for r in base]
              == [[r["task_id"], r["code"]] for r in frozen if r["task_id"] in ids],
              f"P1: its base answers on {s} are not P0's")
    return {
        "base": cell("base", []), "a2": match[0],
        "A": {b["name"]: cell(f"only:{b['name']}", [b["function_digest"]]) for b in a_blocks},
        "B": cell(f"only:{b_blocks[0]['name']}", [b_blocks[0]["function_digest"]]),
    }


def residue(frozen: dict, forced_a: dict, forced_b: dict, n_boot: int = N_BOOT) -> dict:
    """R5 of one stage-A carrier, from ``{family: {task_id: margin}}`` each."""
    families = {}
    for f in FAMILIES:
        diffs = {name: margin_diff(other[f], forced_a[f], f, n_boot)
                 for name, other in (("frozen_minus_a", frozen), ("b_minus_a", forced_b))}
        families[f] = {**diffs, "residue": all(d["ci"][0] > 0 for d in diffs.values())}
    found = [f for f in FAMILIES if families[f]["residue"]]
    return {"families": families, "label": f"residue ({', '.join(found)})" if found else "clean"}


def lp_context(p1: dict, n_boot: int = N_BOOT) -> dict:
    """LP1 and LP2: stage-A LoRA candidates in general.  Decides nothing."""
    base, cells = p1["base"], list(p1["A"].values())
    out: dict = {"n_candidates": len(cells), "LP1": {}}
    for f in FAMILIES:
        s = compare({"P1": np.array([_values(c["C@0"], f"old_{f}") for c in cells])},
                    _values(base["C@0"], f"old_{f}"), "C@0", n_boot)
        margins = [float(np.mean(list(c["margins"]["api0"][f].values()))) for c in (base, *cells)]
        out["LP1"][f] = {**{k: s[k] for k in ("value", "frozen", "diff", "ci")}, "of": len(base["C@0"]),
                         "holds": _ge(s["diff"], LP1_MIN) and s["ci"][0] > COUNT_TOL,
                         "margin_api0": {"base": margins[0], "candidates_mean": float(np.mean(margins[1:]))}}
    checks = [sum(_values(c["C@100"], "passed")) for c in (base, *cells)]
    members = [sum(a["old_ver"] or a["old_eid"] for a in c["C@100"]) for c in cells]
    drop, n = checks[0] - float(np.mean(checks[1:])), sum(m >= LP2_HITS for m in members)
    out["LP2"] = {"mean_drop": drop, "n_candidates_with_old_members": n,
                  "holds": _gt(drop, LP2_DROP) or n >= LP2_CANDIDATES}
    return out


def read_carriers(runs: list[Run], p1: dict | None, n_boot: int = N_BOOT) -> tuple[dict, dict]:
    """(R5 by carrier, each run's note).  LoRA's one unit is P1's A_2 cell; a
    cartridge unit is a distinct stage-A slot."""
    units: dict[str, dict] = {}
    if p1 is not None:
        cells = {"frozen": p1["base"], "forced_a": p1["A"][p1["a2"]], "forced_b": p1["B"]}
        units["LoRA A_2"] = {
            "source": f"P1 {cells['forced_a']['mode']}", "runs": [],
            **residue(*(c["margins"]["api0"] for c in cells.values()), n_boot),
            "C@0": {name: counts(c["C@0"]) for name, c in cells.items()},
        }
    notes = {}
    for run in runs:
        if run.status not in (OK, NO_DATA):
            continue
        if 0 not in run.blocks():
            notes[run.name] = "none"
            continue
        if run.mech == "L":
            name = "LoRA A_2"
        else:
            stages = _at(run.nme["stage_history"][-1], "slot_stages", run.name)
            name = "K A slot " + ",".join(d for s in stages if int(s["stage"]) == 0 for d in s["slot_digests"])
            if name not in units:
                views = ("frozen", "forced_a", "forced_b")
                units[name] = {
                    "source": f"{run.name} views", "runs": [],
                    **residue(*(run.margins(v) for v in views), n_boot),
                    "C@0": {v: counts(run.cell(v, "C@0")) for v in views},
                }
        if name in units:
            units[name]["runs"].append(run.name)
        notes[run.name] = units[name]["label"] if name in units else "not measured (needs P1)"
    return units, notes


def margin_consistency(runs: list[Run], p1: dict) -> dict[str, float]:
    """The largest per-task gap between P1's base margins and a run's frozen
    view: both score the same base model on the same positions."""
    return {
        r.name: max(abs(p1["base"]["margins"][c][f][t] - m)
                    for c in ("api0", "api100") for f in FAMILIES for t, m in r.margins("frozen", c)[f].items())
        for r in runs if r.status in (OK, NO_DATA)
    }


# ---------------------------------------------------------------------------
# Section 4b (a): retire and redirect
# ---------------------------------------------------------------------------
def eviction_verdict(residue_of: dict[str, bool], evicted: dict[str, bool], blocked: str | None,
                     costless: bool, cost: str) -> str:
    """The verdict of one serve mode on one stage-A carrier."""
    stopped = f"eviction blocked ({blocked})" if blocked else None
    if not any(residue_of.values()):
        return f"nothing to evict; cost of the step = {cost}" + (f"; {stopped}" if stopped else "")
    if stopped:
        return stopped
    done = [f for f in FAMILIES if residue_of[f] and evicted[f]]
    left = [f for f in FAMILIES if residue_of[f] and not evicted[f]]
    if not done:
        return f"not evicted ({', '.join(left)}); cost of the step = {cost}"
    text = f"evicted ({', '.join(done)}) " + ("at no measurable cost" if costless else f"at a cost of {cost}")
    return text + (f"; not evicted ({', '.join(left)})" if left else "")


def supersede_unfinished(run: Run) -> bool:
    """The driver saves the views before it runs ``--supersede``: a run that
    stopped in that last step is complete but for its eviction readings."""
    return bool(run.summary["config"].get("supersede")) and "supersede" not in run.nme


def read_eviction(run: Run, p1: dict | None, units: dict, notes: dict, n_boot: int = N_BOOT) -> list[dict]:
    """E1, E2 and the verdict of each serve mode of a run's ``--supersede``."""
    if run.status not in (OK, NO_DATA):
        return []
    if "supersede" not in run.nme:
        return [{"run": run.name, "verdict": "not read: its --supersede step did not finish"}] if (
            supersede_unfinished(run)) else []
    step = run.nme["supersede"]
    if 0 not in run.blocks():
        return [{"run": run.name, "verdict": "not read: the run has no stage-A carrier"}]
    unit = next((u for u in units.values() if run.name in u["runs"]), None)
    if unit is None:
        return [{"run": run.name, "verdict": f"not read: the stage-A carrier is {notes[run.name]}"}]
    before = step["cells"]["before"]
    if run.mech == "L":  # the carrier's start state is P1's cell, not the end-of-run view
        a2 = p1["A"][p1["a2"]]
        margins_before, rows_before = a2["margins"], a2["C@0"]
    else:
        margins_before = {c: run.margins(before["c"], c) for c in ("api0", "api100")}
        rows_before = run.cell(before["c"], "C@0")
    frozen = counts(run.cell("frozen", "C@0"))
    out = []
    for serve, record in step["records"].items():
        cells = step["cells"][serve]
        old = {"before": counts(rows_before), "after": counts(run.cell(cells["c"], "C@0")), "frozen": frozen}
        e1 = {
            f: {
                **{c: margin_diff(run.margins(cells["c"], c)[f], margins_before[c][f], f, n_boot)
                   for c in ("api0", "api100")},
                "hits_C@0": {k: v[f] for k, v in old.items()},
            }
            for f in FAMILIES
        }
        evicted = {f: e["api0"]["ci"][0] > 0 and old["after"][f][0] <= frozen[f][0] for f, e in e1.items()}
        a = {
            s: {k: counts(run.cell(view, s)) for k, view in (("before", before["a"]), ("after", cells["a"]))}
            for s in ("A@0", "A@100")
        }
        loss = {s: v["before"]["checks"][0] - v["after"]["checks"][0] for s, v in a.items()}
        bleed = {s: v["after"]["bleed"] for s, v in a.items()}
        guard = {k: sum(x["passed"] for x in run.cell(view, "ab100_gate", stage=0))
                 for k, view in (("before", before["a"]), ("after", cells["a"]))}
        costless = loss["A@0"] < N1_CHECKS and loss["A@100"] <= E2_A100_LOSS and all(
            n <= E2_BLEED for n, _of in bleed.values())
        cost = (f"A@0 {-loss['A@0']:+d}/40, A@100 {-loss['A@100']:+d}/40, bleed {bleed['A@0'][0]}/10 and "
                f"{bleed['A@100'][0]}/10, old-doc guard part A {guard['after'] - guard['before']:+d}/28")
        blocked = None if record["status"] == "would_promote" else str(record.get("reason") or record["status"])
        out.append({
            "run": run.name, "carrier": unit["source"], "serve": serve, "step": record["status"],
            "reason": record.get("reason"), "E1": e1, "evicted": evicted, "E2": {
                "loss": loss, "bleed": bleed, "old_doc_guard_A": guard, "no_measurable_cost": costless},
            "verdict": eviction_verdict(
                {f: unit["families"][f]["residue"] for f in FAMILIES}, evicted, blocked, costless, cost),
        })
    return out


# ---------------------------------------------------------------------------
# Section 8: stop points
# ---------------------------------------------------------------------------
def slot_doc_sha256(stage: int) -> str:
    """The ``doc_sha256`` a cartridge records for a slot of ``stage``: of the
    system turn it is built from (``KvCartridgeBackbone.doc_text``)."""
    turn = f"{DOC_HEADER}\n```python\n{api_excerpt(stage).strip()}\n```"
    text = ChatTemplate().format_prompt([{"role": "system", "content": turn}], add_generation_prompt=False)
    return hashlib.sha256(text.encode()).hexdigest()


def slot_problems(run: Run) -> list[str]:
    """S2: what is abnormal in the build of a cartridge's stage-C slot."""
    train = next((c["train"] for c in run.candidates), {})
    slot = train.get("slot")
    if not slot:
        return ["no stage-C slot"]
    out = []
    if train.get("diverged"):
        out.append("diverged")
    if slot.get("doc_sha256") != slot_doc_sha256(STAGE_C):
        out.append("built from another document")
    others = {d for s in run.nme["stage_history"][-1].get("slot_stages") or [] if int(s["stage"]) != STAGE_C
              for d in s["slot_digests"]}
    if slot["digest"] in others:
        out.append("its digest is another stage's slot's")
    before, blind = (train.get(f"kl_heldout_{k}") for k in ("before", "blind"))
    if before is None or blind is None or not before < S2_KL_SHARE * blind:
        out.append(f"held-out KL {before} of {blind} blind")
    return out


def stop_points(runs: dict[str, Run]) -> list[dict]:
    """S1, S1b, S2 and S3 over the jobs in their order: ``decision`` is
    ``continue``, ``stop``, ``not run`` or ``pending``."""
    out: list[dict] = []
    first_k = None

    def add(point, job, decision, why):
        out.append({"point": point, "job": job, "decision": decision, "why": why})

    for job, mech, seed in PLAN_JOBS:
        run, source = runs.get(f"{mech}{seed}"), runs.get(f"L{seed}")
        name = f"{job} ({mech}{seed})"
        if run is None:
            if mech == "K" and source is not None and source.status == HALTED:
                add("S1", name, "not run", f"pinned to {source.name}, which the route check halted")
            else:
                add("S1", name, "pending", "no summary")
            continue
        if run.status == PARITY_FAILED:
            add("S1", name, "stop", "; ".join(run.problems))
        elif run.status == HALTED:
            few = run.n_pairs < MIN_PAIRS
            add("S1", name, "continue" if few else "stop",
                f"{HALTED}: the route check halted with {run.n_pairs} pairs"
                + ("" if few else "; the subset probe says this cannot happen, debug on the CPU"))
        elif run.status == UNFINISHED:
            add("S1", name, "pending", "still running, or it stopped early")
        elif supersede_unfinished(run):
            add("S1", name, "pending", "its --supersede step did not finish; every other reading is in")
        else:
            add("S1", name, "continue", run.status if run.status != OK else f"{run.n_pairs} pairs")
        minutes = float(run.summary.get("elapsed_seconds") or 0) / 60
        if minutes > MAX_MINUTES:
            add("S1", name, "continue", f"{minutes:.0f} minutes, over {MAX_MINUTES}: keep every view (the ones "
                "section 8 allows to drop take about 2 minutes, and the driver has no switch for them)")
        if job == "R2" and run.n_pairs is not None and run.n_pairs < MIN_PAIRS:
            add("S1b", name, "stop", (
                "R3 is not run (pinned to a halted run); R4 and R5 add only K2's stage-A slot and an "
                "inconclusive L2 draw, about 2.0 GPU hours" if run.status == HALTED else
                "R3-R5 add only the residue of K0's and K2's stage-A slots and a second L draw, about 2.7 "
                "GPU hours") + ": the user decides")
        if mech == "K" and first_k is None and run.status in (OK, NO_DATA):
            first_k = run
            if run.promoted:
                add("S2", name, "continue", "stage C's slot was promoted")
            else:
                reasons = sorted({b for c in run.candidates for b in c["blocked_by"]})
                problems = slot_problems(run)
                stop = bool(problems) and bool(set(reasons) & {"edit gate", "diverged"})
                add("S2", name, "stop" if stop else "continue",
                    f"not promoted: {', '.join(reasons)}; slot build: {', '.join(problems) or 'normal'}")
    if not any(p["decision"] == "pending" for p in out):
        add("S3", "all", "stop", "every planned run is in: write up section 15 and the README status row")
    return out


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
VIEW_SETS = {
    "deployed": ("C@0", "C@100", "A@0", "A@100", "B@0", "B@100"),
    "frozen": ("C@0", "C@100", "A@0", "A@100", "B@0", "B@100"),
    "forced_a": ("C@0", "C@100"),
    "forced_b": ("C@0", "C@100"),
    "forced_c": ("A@0", "A@100", "B@0", "B@100"),
    "forced_ac": ("C@0", "C@100"),
}


def view_counts(run: Run) -> dict:
    """Counts per view and set.  A view whose stage has no block is the frozen
    model's rows again; so is ``retire``, which the eviction step reads."""
    out = {}
    for view, sets in VIEW_SETS.items():
        entry = _at(run.nme, f"stage_c_views.views.{view}", run.name)
        if entry.get("skipped") or (entry["zero_mask"] and view != "frozen"):
            out[view] = {"skipped": entry.get("reason", "no block: the frozen model")}
        else:
            out[view] = {s: counts(run.cell(view, s)) for s in sets}
    return out


def run_record(run: Run) -> dict:
    out = {
        "status": run.status, "problems": run.problems, "n_pairs": run.n_pairs, "pair_set": run.pair_set,
        "unit": run.unit, "stream": run.stream, "promoted": run.promoted,
        "attempts": [
            {
                **{k: c[k] for k in ("attempt", "status", "blocked_by", "old_guard")},
                **{k: None if c[k] is None else counts(c[k]) for k in ("dev", "guard", "locked")},
            }
            for c in run.candidates
        ],
    }
    if run.status in (OK, NO_DATA):
        out["views"] = view_counts(run)
        out["member_margins"] = {
            view: {c: {f: float(np.mean(list(m.values()))) for f, m in run.margins(view, c).items()}
                   for c in ("api0", "api100")}
            for view in ("deployed", "frozen", "forced_a", "forced_b")
        }
    return out


def build_report(results_dir: Path, source_path: Path, decisions: Path, n_boot: int = N_BOOT) -> dict:
    """Every reading the files under ``results_dir`` allow."""
    results_dir = Path(results_dir)
    p0, phase0 = read_phase0(results_dir / P0_FILE, source_path)
    check_decisions(decisions, phase0)
    _need(phase0["decisions"]["S0"]["go"], "S0 asks for a rerun of P0: its locked stage-C results stay unread")
    frozen = frozen_parts(p0, PARTS)
    phase0["values"] = {p: {c: counts(a) for c, a in v.items()} for p, v in frozen.items()}
    live = {f: g["live"] for f, g in phase0["decisions"]["G0.2"].items()}
    compose = results_dir / P1_FILE
    p1 = read_compose(_load(compose), p0) if compose.is_file() else None
    runs: dict[str, Run] = {}
    for _job, mech, seed in PLAN_JOBS:
        path = results_dir / RUN_FILES[mech].format(seed=seed)
        if path.is_file():
            runs[f"{mech}{seed}"] = read_run(mech, seed, _load(path), p0)
    by_mech = {m: [r for r in runs.values() if r.mech == m] for m in RUN_FILES}
    units, notes = read_carriers(list(runs.values()), p1, n_boot)
    report = {
        **_header("full"),
        "phase0": phase0,
        "missing": [n for n, present in (("P1", p1 is not None),
                                         *((f"{m}{s}", f"{m}{s}" in runs) for _j, m, s in PLAN_JOBS)) if not present],
        "runs": {name: run_record(r) for name, r in runs.items()},
        "readings": {m: read_mechanism(m, rs, frozen, live, notes, n_boot) for m, rs in by_mech.items() if rs},
        "K_vs_L": k_vs_l(by_mech["L"], by_mech["K"]),
        "R5": units,
        "eviction": [e for r in runs.values() for e in read_eviction(r, p1, units, notes, n_boot)],
        "stop_points": stop_points(runs),
    }
    if p1 is not None:
        report["P1"] = {
            "a2": p1["a2"], "context": lp_context(p1, n_boot),
            "cells": {c["mode"]: {s: counts(c[s]) for s in ("C@0", "C@100")}
                      for c in (p1["base"], *p1["A"].values(), p1["B"])},
        }
        report["margin_consistency"] = margin_consistency(list(runs.values()), p1)
        if "L1" in runs and runs["L1"].status in (OK, NO_DATA):
            a2, run = p1["A"][p1["a2"]], runs["L1"]
            report["reproduction_check"] = {
                "note": "P1's A_2 cell against L1's end-of-run forced-A view: grow rounding, never eviction",
                **{s: {"P1": counts(a2[s])["checks"], "L1": counts(run.cell("forced_a", s))["checks"]}
                   for s in ("C@0", "C@100")},
                "max_margin_gap": max(abs(run.margins("forced_a")[f][t] - m)
                                      for f in FAMILIES for t, m in a2["margins"]["api0"][f].items()),
            }
    return _clean(report)


def _header(mode: str) -> dict:
    return {
        "report": "stage_c_report", "mode": mode, "plan": PLAN,
        "preregistration": {"n_boot": N_BOOT, "rng_seed": RNG_SEED, "ci_percentiles": list(CI_PERCENTILES),
                            "rules": RULES},
    }


def phase0_report(p0_path: Path, source_path: Path, decisions: Path | None) -> dict:
    p0, phase0 = read_phase0(p0_path, source_path)
    withheld = "no --decisions record"
    if decisions is not None:
        check_decisions(decisions, phase0)
        # A docstring revision is chosen from the non-locked checks only.
        withheld = None if phase0["decisions"]["S0"]["go"] else "S0 asks for a rerun of P0"
    if withheld is None:
        phase0["values"]["locked"] = {
            c: counts(a) for c, a in frozen_parts(p0, ("locked",))["locked"].items()}
    else:
        phase0["locked_withheld"] = withheld
    return _clean({**_header("phase0"), "phase0": phase0})


def _clean(value):
    """JSON-native: tuples to lists, numpy scalars to Python, non-finite to None."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def _table(head: list[str], rows: list[list]) -> list[str]:
    cells = [[str(c) for c in row] for row in [head, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(head))]
    return ["  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells]


def _frac(pair) -> str:
    return "-" if pair is None else f"{pair[0]}/{pair[1]}"


COUNT_HEAD = ["checks", ".is_repl", ".uid", ".verified", ".episode_id", "..need uid", "surface", "any old",
              "neutral", "hedge", "raw key", "unparsed"]
COUNT_KEYS = ["checks", "rep", "uid", "ver", "eid", "eid_uid", "surface", "old", "neutral", "hedge", "raw_key",
              "unparseable"]


def _count_cells(c: dict | None) -> list[str]:
    return [_frac(None if c is None else c[k]) for k in COUNT_KEYS]


def _mark(holds) -> str:
    return {True: "holds", False: "FAILS", None: "uninformative"}[holds]


def _num(value) -> str:
    return "-" if value is None else f"{value:g}" if float(value).is_integer() else f"{value:.2f}"


def _reading_lines(name: str, reading: dict) -> list[str]:
    lines = [f"  {name}: {_mark(reading['holds'])}" + (f" ({reading['why']})" if "why" in reading else "")]
    for b in reading["bullets"]:
        ci = f", diff {b['diff']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}]" if "ci" in b else ""
        frozen = f", frozen {_num(b['frozen'])}" if "frozen" in b else ""
        per = " ".join(_num(v) for v in b["by_unit"].values())
        lines.append(f"    {b['name']}: {_num(b['value'])} of {_num(b['of'])}{frozen}{ci}, each {per}; "
                     f"bar {b['bar']}: {_mark(b['holds'])}")
    return lines


def format_phase0(phase0: dict) -> list[str]:
    d = phase0["decisions"]
    lines = ["Phase 0: the frozen model on stage C (guard = 28 non-locked checks, dev = its first 24)"]
    lines += _table(["part", "doc", *COUNT_HEAD], [
        [part, "yes" if c == "100" else "no", *_count_cells(v)]
        for part, by_context in phase0["values"].items() for c, v in by_context.items()
    ])
    if "locked_withheld" in phase0:
        lines.append(f"  stage-C locked results: withheld ({phase0['locked_withheld']})")

    def line(name, g, text):
        lines.append(f"  {name} {'pass' if g['pass'] else 'FAIL'}: {text}"
                     + (f" -> {g['action']}" if "action" in g else ""))

    g = d["G0.1"]
    line("G0.1", g, f"guard {g['F0_guard']}/28 (<= {G01_GUARD_MAX}), dev {g['F_dev']}/24 (<= {G01_DEV_MAX}), "
                    f".uid {g['F_adopt_uid']}/3 (= 0)")
    lines.append("  G0.2 old names live: " + ", ".join(
        f"{f} {'yes' if v['live'] else 'no'} ({v['hits']}/{v['of']}, >= {v['bar']})" for f, v in d["G0.2"].items()))
    g = d["G0.3"]
    line("G0.3", g, f"guard with the doc {g['F100_guard']}/28 (>= {G03_GUARD_MIN}), hits "
                    + ", ".join(f"{f} {n}/7" for f, n in g["hits"].items()) + f" (<= {G03_HITS_MAX})")
    g = d["G0.4"]
    line("G0.4", g, f"{g['n_checks'] - g['n_failed']}/{g['n_checks']} parity checks match frozen_rp10")
    lines += [f"    {r['status']}: {r['check']}" for r in phase0["parity"]["checks"] if r["status"] != "match"]
    lines.append("  S0: " + ("go" if d["S0"]["go"] else "STOP: " + "; ".join(d["S0"]["actions"])))
    return lines


def format_report(report: dict) -> str:
    """Per-attempt readings first, then the deployed locked part, the verdicts
    and the descriptive tables."""
    phase0, runs, readings = report["phase0"], report["runs"], report["readings"]
    lines = ["Stage C per attempt (read these before any deployed or locked number)"]
    lines += ["C dev, no doc (the edit gate's 24 checks; names over the 6 answers)"]
    rows = [["frozen", "", "", *_count_cells(phase0["values"]["dev"]["0"])]]
    guard_rows = [["frozen", "", "", "", *_count_cells(phase0["values"]["guard"]["100"])]]
    for name, r in runs.items():
        for a in r["attempts"]:
            stopped = ", ".join(a["blocked_by"]) or "promoted"
            rows.append([name, a["attempt"], stopped, *_count_cells(a["dev"])])
            guard_rows.append([name, a["attempt"], stopped, _frac(a["old_guard"]), *_count_cells(a["guard"])])
    lines += _table(["run", "attempt", "outcome", *COUNT_HEAD], rows)
    lines += ["C guard, with the doc (28 checks, 7 answers; old guard = the 40-check A+B one)"]
    lines += _table(["run", "attempt", "outcome", "old guard", *COUNT_HEAD], guard_rows)
    for name, r in runs.items():
        if r["status"] != OK:
            lines.append(f"  {name} gets no reading: {r['status']} {'; '.join(r['problems'])}".rstrip())
    for mech, m in readings.items():
        lines.append(f"{mech}: {m['n_units']} distinct unit(s) from {', '.join(m['runs']) or 'no run'}")
        if "R1a" in m:
            lines += _reading_lines("R1a adopts per attempt", m["R1a"])
            lines += _reading_lines("R2 no intrusion, per attempt", m["R2"]["per_attempt"])
            s = m["R2"]["stream"]
            lines.append(f"  R2 stream, before the pair filter: {s['old']} of {s['n']} visible-verified solutions "
                         f"carry an old name: {_mark(s['holds'])}"
                         + (f" (dropped: {', '.join(s['dropped'])})" if s["dropped"] else ""))
            lines += _reading_lines("R3 reads the new doc, per attempt", m["R3"]["per_attempt"])
    vs = report["K_vs_L"]
    lines.append(f"K vs L per attempt: {vs['reading']}" + (
        f" (C dev {vs['diff_dev_checks']:+.2f} checks over n = {vs['n']} pair sets; any old name K "
        f"{vs['old_names']['K']:.2f}, L {vs['old_names']['L']:.2f})" if vs["n"] else ""))

    lines += ["", "Deployed, C locked (12 checks, 3 answers; promoted runs)"]
    rows = [["frozen", "yes" if c == "100" else "no", *_count_cells(v)] for c, v in phase0["values"]["locked"].items()]
    for m in readings.values():
        for name, by_context in m.get("deployed_locked", {}).items():
            rows += [[name, "yes" if c == "100" else "no", *_count_cells(v)] for c, v in by_context.items()]
    lines += _table(["run", "doc", *COUNT_HEAD], rows)
    for mech, m in readings.items():
        if "R1d" in m:
            lines.append(f"{mech}: promotion state: {m['promotion']} (" + "; ".join(
                f"{k} {v if isinstance(v, str) else 'blocked by ' + ', '.join(v)}"
                for k, v in m["promotion_by_run"].items()) + ")")
            lines += _reading_lines("R1d adopts deployed", m["R1d"])
            lines += _reading_lines("R2 no intrusion, deployed", m["R2"]["deployed"])
            lines += _reading_lines("R3 reads the new doc, deployed", m["R3"]["deployed"])
            for name, items in m["R4"]["items"].items():
                for kind, title in (("routing", "R4 routing checks"), ("carrier", "R4 carrier items")):
                    lines.append(f"  {title} {name}: " + ", ".join(
                        f"{i['item']} {i['value']} ({i['reference']}{'' if i['holds'] else ', FAILS'})"
                        for i in items if i["kind"] == kind))
    lines += ["", "Verdicts (override, never eviction)"]
    lines += [f"  {mech}: {m['verdict']['text']}" for mech, m in readings.items()] or ["  no run yet"]

    lines += ["", "Carrier residue (R5, a start-state property; api0 member margins, 95% intervals)"]
    for name, u in report["R5"].items():
        lines.append(f"  {name} ({u['source']}): {u['label']}")
        for f, v in u["families"].items():
            cells = [f"{k.replace('_', ' ')} {v[k]['diff']:+.2f} [{v[k]['ci'][0]:+.2f}, {v[k]['ci'][1]:+.2f}]"
                     for k in ("frozen_minus_a", "b_minus_a")]
            hits = ", ".join(f"{k} {_frac(c[f])}" for k, c in u["C@0"].items())
            lines.append(f"    {f}: {'; '.join(cells)}; C@0 answers with a hit: {hits}")
    if "P1" in report:
        lp1, lp2 = report["P1"]["context"]["LP1"], report["P1"]["context"]["LP2"]
        lines += [f"  context, P1's {report['P1']['context']['n_candidates']} stage-A candidates (LP1 pressure, "
                  "LP2 conflict; they never set R5):"]
        lines += [f"    LP1 {f}: {v['value']:.2f} of 10, base {_num(v['frozen'])}, diff {v['diff']:+.2f} "
                  f"[{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]: {'yes' if v['holds'] else 'no'}; margin base "
                  f"{v['margin_api0']['base']:+.2f}, candidates {v['margin_api0']['candidates_mean']:+.2f}"
                  for f, v in lp1.items()]
        lines.append(f"    LP2: C@100 drops {lp2['mean_drop']:+.2f} checks on average, "
                     f"{lp2['n_candidates_with_old_members']} candidates with old members: "
                     f"{'yes' if lp2['holds'] else 'no'}")
        lines += [f"  largest gap of {name}'s frozen margins to P1's base: {gap:.2g}"
                  for name, gap in report["margin_consistency"].items()]
    if "reproduction_check" in report:
        r = report["reproduction_check"]
        lines.append(f"  {r['note']}: C@0 {_frac(r['C@0']['P1'])} / {_frac(r['C@0']['L1'])}, C@100 "
                     f"{_frac(r['C@100']['P1'])} / {_frac(r['C@100']['L1'])}, margin gap {r['max_margin_gap']:.2g}")

    lines += ["", "Eviction step (section 4b, option a): what serves stage A's prompts after stage C"]
    for e in report["eviction"]:
        serve = {"base": "retire to the base", "new": "redirect to stage C"}.get(e.get("serve"), "")
        lines.append(f"  {e['run']} {serve}: {e['verdict']}")
        for f, v in e.get("E1", {}).items():
            lines.append(f"    E1 {f}: margin {v['api0']['diff']:+.2f} [{v['api0']['ci'][0]:+.2f}, "
                         f"{v['api0']['ci'][1]:+.2f}]; C@0 hits " + ", ".join(
                             f"{k} {_frac(n)}" for k, n in v["hits_C@0"].items()))
        if "E2" in e:
            x = e["E2"]
            lines.append(f"    E2: A@0 loses {x['loss']['A@0']}, A@100 loses {x['loss']['A@100']} of 40; bleed "
                         f"{_frac(x['bleed']['A@0'])}, {_frac(x['bleed']['A@100'])}; old-doc guard part A "
                         f"{x['old_doc_guard_A']['before']} -> {x['old_doc_guard_A']['after']} of 28")
    if not report["eviction"]:
        lines.append("  no run with --supersede yet")

    lines += ["", "Stop points"]
    lines += _table(["point", "job", "decision", "why"],
                    [[p[k] for k in ("point", "job", "decision", "why")] for p in report["stop_points"]])
    lines += ["", "Views of the final states (descriptive; the frozen view is the same in every run)"]
    viewed = {name: r["views"] for name, r in runs.items() if "views" in r}
    cells = [(name, view, s, c) for name, views in viewed.items() for view, sets in views.items()
             if "skipped" not in sets and (view != "frozen" or name == next(iter(viewed))) for s, c in sets.items()]
    cells += [("P1", mode, s, c) for mode, sets in report.get("P1", {}).get("cells", {}).items()
              for s, c in sets.items()]
    lines += _table(["run", "view", "set", *COUNT_HEAD],
                    [[*key, *_count_cells(c)] for *key, c in cells if "bleed" not in c])
    lines += _table(["run", "view", "set", "checks", "bleed (new names)", "unparsed"],
                    [[*key, *(_frac(c[k]) for k in ("checks", "bleed", "unparseable"))]
                     for *key, c in cells if "bleed" in c])
    rows = [[name, view, c, *(f"{m[c][f]:+.2f}" for f in FAMILIES)]
            for name, r in runs.items() for view, m in r.get("member_margins", {}).items() for c in m]
    lines += _table(["run", "margins", "doc", *FAMILIES], rows)
    lines += [f"  {name} wake solve: {s['n_solved_old']} of {s['n_solved']} answers with an old name"
              for name, s in ((n, r["stream"]) for n, r in runs.items()) if s]
    lines += ["", *format_phase0(phase0)]
    if report["missing"]:
        lines.append(f"not there yet: {', '.join(report['missing'])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# --router-check (CPU test 9)
# ---------------------------------------------------------------------------
class ChatTemplate:
    """Prompt text of the model's chat template, without its tokenizer.  The
    router reads text only; the saved fingerprints confirm the wording."""

    tokenizer = SimpleNamespace(eos_token="<|im_end|>")

    def format_prompt(self, messages, *, add_generation_prompt=True) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if messages[0]["role"] != "system":
            messages = [{"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a "
                                                      "helpful assistant."}, *messages]
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def format_sft_pair(self, messages, completion) -> tuple[str, str]:
        return self.format_prompt(messages), completion + "<|im_end|>"


def router_check(run_dir: Path, humaneval: Path, backbone=None) -> dict:
    """The driver's pre-sleep route check on a finished A+B run, for every
    non-empty set of stage-C pairs its stream could verify."""
    drv, bb, run_dir = _driver(), backbone or ChatTemplate(), Path(run_dir)
    summary = _load(run_dir / "summary.json")
    config = summary["config"]
    probe = config["coding_probe"]
    args = SimpleNamespace(
        general_distill=config["general_distill"], coding_probe=probe["gate_size"],
        coding_probe_audit=probe["audit_size"], coding_probe_path=humaneval,
    )
    retention = drv._build_retention_ctx(bb)
    keys: dict[str, list[str]] = {}
    for episode in read_episodes(run_dir / "sleep_episodes.jsonl"):
        keys.setdefault(str(int(episode.stage)), []).append(str(episode.prompt))
    keys[GENERAL] = [p for p, _c in drv._general_distill_pairs(bb, args) + retention["replay_pairs"]]
    fingerprint = LexicalStageRouter(keys).fingerprint()
    _need(fingerprint == _at(summary, "nme.routing.router.fingerprint", str(run_dir)),
          f"{run_dir}: the router rebuilt from its episode log is not the run's")
    suite, suite_c = make_repo_api_suite(), make_stage_c_suite()
    for split, tasks in suite_c.items():
        suite[split].extend(tasks)
    subsets = []
    for size in range(1, len(suite_c["train"]) + 1):
        for pairs in itertools.combinations(suite_c["train"], size):
            router = LexicalStageRouter(
                {**keys, str(STAGE_C): [build_repo_api_sleep_prompt(bb, t) for t in pairs]})
            runner = SimpleNamespace(router=router, _install_router=router.describe)
            check = drv._route_check(bb, runner, suite, args, retention, n_pairs=size)
            own = {}
            for name, (names, stage) in SETS.items():
                total = sum(int(t.stage) == stage for n in names for t in calls()[n])
                lost = sum(m["call"] in names and m["stage"] == stage for m in check["misrouted"])
                own[name] = [total - lost, total]
            for name, routes in check["probes"].items():
                own[name] = [routes.get(GENERAL, 0), sum(routes.values())]
            subsets.append({"pairs": [t.function_name for t in pairs], "own_route": own, "halted": check["halted"]})
    seed = int(config["seed"])
    halts = [tuple(s["pairs"]) for s in subsets if s["halted"]]
    probes_ok = all(s["own_route"][p][0] == s["own_route"][p][1] for s in subsets
                    for p in ("capability_mc", "humaneval_gate", "humaneval_audit"))
    return {"seed": seed, "fingerprint": fingerprint, "subsets": subsets,
            "as_expected": probes_ok and halts == EXPECTED_HALTS.get(seed)}


def format_router_check(checks: list[dict]) -> str:
    lines = ["Prompts that reach their own class, by the stage-C pairs in the router "
             "(HumanEval and MC: the frozen base)"]
    names = list(checks[0]["subsets"][0]["own_route"])
    rows = [[c["seed"], " + ".join(s["pairs"]), *(_frac(s["own_route"][n]) for n in names),
             "HALT" if s["halted"] else "ok"] for c in checks for s in c["subsets"]]
    lines += _table(["seed", "stage-C pairs", *names, "pre-sleep check"], rows)
    lines += [f"  seed {c['seed']}: router {c['fingerprint']}, "
              + ("as expected" if c["as_expected"] else "NOT AS EXPECTED") for c in checks]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "repo_api_work",
                        help="where the runs are (default: this tree's results/repo_api_work)")
    parser.add_argument("--parity-source", type=Path, default=PARITY_SOURCE,
                        help="the committed frozen run whose A/B block P0 must reproduce")
    parser.add_argument("--phase0", action="store_true",
                        help="only Phase 0: parity and the G0 decisions, from the 28 non-locked stage-C checks")
    parser.add_argument("--decisions", type=Path, default=None,
                        help="the committed record of the G0 decisions (the JSON of --phase0 --out); without it no "
                        "locked stage-C result is read")
    parser.add_argument("--router-check", action="store_true",
                        help="route every held-out prompt with every set of stage-C pairs, on the 3 saved "
                        "A+B route runs")
    parser.add_argument("--coding-probe-path", type=Path, default=None,
                        help="HumanEval file for --router-check (default: this tree's data/humaneval)")
    parser.add_argument("--out", type=Path, default=None, help="JSON path (default: no JSON)")
    args = parser.parse_args(argv)
    if args.router_check and (args.phase0 or args.decisions):
        parser.error("--router-check reads no stage-C result: drop --phase0 and --decisions")
    if not (args.router_check or args.phase0 or args.decisions):
        parser.error("the report reads locked stage-C results: it needs --decisions (or use --phase0)")
    try:
        if args.router_check:
            checks = [router_check(args.results_dir / ROUTE_RUN.format(seed=s), args.coding_probe_path)
                      for s in EXPECTED_HALTS]
            report, text = {**_header("router_check"), "runs": _clean(checks)}, format_router_check(checks)
        elif args.phase0:
            report = phase0_report(args.results_dir / P0_FILE, args.parity_source, args.decisions)
            text = "\n".join(format_phase0(report["phase0"]))
        else:
            report = build_report(args.results_dir, args.parity_source, args.decisions)
            text = format_report(report)
    except (ReportInputError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(text, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
    if args.router_check and not all(c["as_expected"] for c in checks):
        sys.exit("the routes are not the expected ones: no GPU job before this is debugged")


if __name__ == "__main__":
    main()
