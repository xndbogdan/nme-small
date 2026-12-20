#!/usr/bin/env python3
"""E0 stacking-tax report for step 3 (CPU only; prints a table, writes JSON).

This file is the pre-registration of E0. Commit it before the Phase-0
compose runs (plan section 3.7). Every rule below implements one line of
.claude/v07b_wip/step3_design_review.md and cites it ("5.3 ...", "5.4 ...").
A rule may change only before the data it reads exists.

    python scripts/e0_tax_report.py --seeds 0,1 --out results/repo_api_work/v07b_e0_report.json
    python scripts/e0_tax_report.py --seeds 0,1 --arm lora --arm sparse_contrast \\
        --arm sparse_grad --stage-a-of sparse_grad=sparse_contrast --out ...
    # after a Phase-0 seed-2 extension (LoRA has seed 2, the sparse arms do not):
    python scripts/e0_tax_report.py --seeds 0,1 --v-seeds 0,1,2 --arm lora ... --out ...

Inputs per arm and seed, in the layout the E0 launchers write
(``--results-dir``, default <this tree>/results/repo_api_work, so pass it
when the code runs from a worktree; ``--layout``):

* ``v07b_e0_<arm>_stageA_seed<S>/summary.json``: step 1, the in-run stage-A
  attempts (``--stop-after-stage 0 --evaluate-only --save-candidate-adapters``).
* ``v07b_e0_<arm>_stageB_seed<S>/summary.json``: step 2, the in-run stage-B
  attempts. Its gates score A_0 + B_j summed: grow_mask has no router.
* ``v07b_e0_<arm>_compose_seed<S>/compose.json``: compose_adapters_eval.py
  with crossed blocks A_0..A_3 x B_0..B_3, ``--parity-source``, the doc_guard
  split, ``--humaneval-audit``, ``--interference`` and the null rows. Its
  output schema is the compose script's module docstring.

``--stage-a-of ARM=OTHER`` reads ARM's step-1 summary from OTHER. In 5.1 the
sparse-grad arm uses the contrast arm's stage-A run.

What is computed (5.3):

* The lead table, printed first. It gives per-attempt dev rates: stage-A
  extended dev in-run (step 1); stage-B dev in-run, summed A_0 + B_j (step 2);
  stage-B dev as ``only:B_j`` (compose); and the fraction of attempts that
  improved on the active adapter. Locked counts are shown next to them and
  never used for a decision.
* The NLL quantities, from the per-task mean-token NLL of each held-out
  task's reference under its exact eval prompt. T_A and T_B are the held-out
  tasks of the two stages, locked tasks included. All n_A x n_B pairs enter:
    tax_A(i,j)  = mean_{T_A}[NLL(A_i+B_j) - NLL(A_i)]
    tax_B(i,j)  = mean_{T_B}[NLL(A_i+B_j) - NLL(B_j)]
    gain_A(i)   = mean_{T_A}[NLL(base) - NLL(A_i)];  gain_B(j) likewise
    interaction_A(i,j) = mean_{T_A}[(sum - only:A_i) - (only:B_j - base)]
  ``interaction_B`` (the same on T_B) and ``cross_A``/``cross_B`` (one
  block alone on the other stage's tasks) are extra descriptive numbers.
  ``api100_shift_A/B`` is the NLL shift of the diagonal sums against base
  with the API source in the prompt. It is descriptive too.
* The pass counts, on the diagonal pairs (A_k, B_k):
    ptax_A(k) = checks_{T_A}(A_k) - checks_{T_A}(A_k+B_k)   (40 checks)
    ptax_B(k) = checks_{T_B}(B_k) - checks_{T_B}(A_k+B_k)   (24 checks)
  plus the own pass gains ``pgain_A``/``pgain_B`` against base and the null
  flip floor from the batch-size-1 rows.
* The guards, on the summed diagonal pairs: the doc guard (api100, driver
  batching, base reproduced from the source); the HumanEval audit against
  base; KL on the HumanEval canonical pairs; and the in-run doc guard of each
  step-2 candidate (A_0 + B_j).
* Diagnostics: rho per module type; the counterfactual overlap (sparse arms);
  in-run ``previous_stages`` (only:A_0 against A_0 + B_j on stage-A dev); and
  the v1.pt / v2.pt reproduction checks (review 2.9, reported, never
  enforced).
* Each family (core dev, extra dev, probation, locked) is also reported
  separately, as point estimates.

The bootstrap (5.3), implemented in ``bootstrap_draws`` (``RULES["bootstrap"]``):
* 10,000 replicates from ``numpy.random.default_rng(0)``.
* T_A tasks and T_B tasks are resampled once per replicate, and that one
  draw serves every seed: every seed scores the same held-out tasks, so a
  task is one unit whichever seed scored it (the X10 reasoning: correlated
  units are not resampled as if independent).  Every seed must list the same
  T_A and T_B.
* Within each seed, A attempts and B attempts are resampled independently
  (the crossed design); each seed's attempts are its own training runs.
* All draws are with replacement.  A task's api0 and api100 numbers share
  its draw.  A diagonal pair k follows the A-attempt draw.
* The same draws serve every arm, paired by attempt index and task. Seeds
  are fixed.
* An arm's statistic is the mean over seeds of its per-seed statistic.
* Intervals are 95% percentile intervals.
* ``pair_level_ci`` resamples the n_A x n_B pairs as if they were
  independent units. It is a comparison only and is never read by a rule.

Seeds (``RULES["seeds"]``): the arm readings compare every arm with LoRA on
``--seeds``, the seeds every arm has.  V_d, V_pass_d and the Phase-0 stop
read LoRA on ``--v-seeds`` (default ``--seeds``; it must include them): 5.1
extends only LoRA to seed 2 when V is borderline, so after an extension
they read LoRA on seeds 0, 1, 2 while the arms are compared on 0, 1.

The readings (5.4) are in ``readings``: V_d, V_pass_d, the Phase-0 stop, and
G_d, E_d, R_d, N_d and inconclusive per sparse arm and direction. The claims
wording is in ``claims``. Every condition is recorded with its numbers.
Comparisons of pass counts, doc-guard and HumanEval numbers treat a gap
below ``COUNT_TOL`` as a tie (``RULES["count_ties"]``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLAN = ".claude/v07b_wip/step3_design_review.md"

# --- 5.3 Bootstrap -----------------------------------------------------------
N_BOOT = 10_000                 # "10,000 replicates"
RNG_SEED = 0                    # "numpy.random.default_rng(0)"
CI_PERCENTILES = (2.5, 97.5)    # "95% percentile intervals"
PAIR_LEVEL_RNG_SEED = 1         # pair-level comparison only (never read by a rule)

# --- 5.4 Pre-registered go/no-go ----------------------------------------------
G_GAIN_SHARE = 0.5              # G_d(m): point gain_d(m) >= 0.5 x point gain_d(L)
E_TAX_SHARE = 0.2               # E_d(m): ub tax_d(m) <= 0.2 x point tax_d(L)
E_PASS_SLACK = 1.0              # E_d(m), no V_pass_d: mean ptax_d(m) <= mean ptax_d(L) + 1
DOC_GUARD_MIN = 35.0 / 40.0     # guards: mean summed doc guard >= 35/40
DOC_GUARD_FRACTION_SLACK = 1.0 / 8.0  # guards: per-pair pass fraction >= LoRA's - 1/8
HUMANEVAL_SLACK = 2.0           # guards: mean summed HumanEval audit >= base - 2
R_TAX_SHARE = 0.5               # R_d(m): point tax_d(m) <= 0.5 x point tax_d(L)
N_TAX_SHARE = 0.2               # N_d(m): lb tax_d(m) > 0.2 x point tax_d(L)
OVERLAP_MAX = 0.05              # Claims: counterfactual overlap < 5% in every module type
EXTENDED_N_SEEDS = 3            # Phase-0 stop: seeds 0,1 + the seed-2 extension
# Pass counts, doc-guard and HumanEval numbers are rationals with small
# denominators (distinct values differ by far more than this); a gap below it
# is float rounding of a tie (e.g. 5/3 against 2/3 + 1 over 3 seeds).
COUNT_TOL = 1e-9

LORA = "lora"
GRAD_ARM = "sparse_grad"
CONTRAST_ARM = "sparse_contrast"
DIRECTIONS = ("A", "B")
STEPS = ("stageA", "stageB", "compose")
STEP_FILES = {"stageA": "summary.json", "stageB": "summary.json", "compose": "compose.json"}
LAYOUT = "v07b_e0_{arm}_{step}_seed{seed}"
ROUTE_LAYOUT = "v07b_route_seed{seed}"
API0_SPLITS = ("dev", "extra_dev", "probation", "locked")
FAMILIES = API0_SPLITS
DOC_GUARD = "doc_guard"

READ_E, READ_R, READ_N = "E", "R", "N"
READ_INCONCLUSIVE = "inconclusive"
READ_NOT_LEARNING = "isolation_by_not_learning"
READ_NO_TAX = "no_measurable_lora_tax"

RULES = {
    "V_d": "5.4 V_d (LoRA has a tax): lower bound of tax_d(L) > 0, and G_d(L) (lower bound "
           "of gain_d(L) > 0)",
    "V_pass_d": "5.4 V_pass_d: lower bound of ptax_d(L) > 0; governs the wording only "
                "(verifier-visible tax, or NLL-level interference)",
    "phase0": "5.4 Phase 0 stop: if neither V_A nor V_B, report 'no measurable LoRA "
              "stacking tax at 7B on these stages' and stop. Extend to seed 2 first if a "
              "CI's lower bound is <= 0 but its point is > 0, in a direction where more seeds "
              "can still make V_d hold: each of V_d's two CIs (tax_d(L), gain_d(L)) has its "
              "lower bound > 0 or its lower bound <= 0 < point; a direction with a point <= 0 "
              "never triggers the extension. If V still fails, ask the user "
              "(options: stop, or rerun E0 on 14B, where section 9 measured a large tax)",
    "G_d": "5.4 G_d(m): lower bound of gain_d(m) > 0 and point >= 0.5 x point gain_d(L); "
           "otherwise the arm reads 'isolation by not learning'",
    "E_d": "5.4 E_d(m) (eliminates): V_d, G_d(m), upper bound of tax_d(m) <= 0.2 x point "
           "tax_d(L); pass counts: if V_pass_d, upper bound of ptax_d(m) < point ptax_d(L), "
           "otherwise mean ptax_d(m) <= mean ptax_d(L) + 1; guards: mean summed doc guard "
           ">= 35/40, its per-pair pass fraction >= LoRA's - 1/8, and mean summed HumanEval "
           "audit >= base - 2",
    "R_d": "5.4 R_d(m) (reduces): V_d, G_d(m), guards, upper bound of tax_d(m) - tax_d(L) "
           "< 0, and point tax_d(m) <= 0.5 x point tax_d(L)",
    "N_d": "5.4 N_d(m) (does not reduce): V_d, G_d(m), lower bound of tax_d(m) > 0.2 x point "
           "tax_d(L), and the CI of tax_d(m) - tax_d(L) includes 0 or lies above it",
    "inconclusive": "5.4 Inconclusive: anything else. Say so; do not default to N",
    "claims": "5.4 Claims: 'Parameter isolation eliminates the stacking tax without a router' "
              "only when sparse-grad reads E in every direction with V, and E1 confirms it; "
              "if only contrast reads E: 'disjoint, data-aware selection eliminates the tax'; "
              "counterfactual overlap < 5% in every module type: 'disjoint' becomes 'sparse "
              "(disjoint by construction)'; R gives the 'reduces' versions; tax_A and tax_B "
              "are always reported separately; contrast protects only direction A",
    "bootstrap": "5.3 Bootstrap: 10,000 replicates from numpy.random.default_rng(0), drawn in "
                 "this order: the T_A tasks and the T_B tasks once per replicate, one draw "
                 "shared by every seed (every seed scores the same held-out tasks); then per "
                 "seed, ascending, the A attempts and the B attempts, independently (crossed). "
                 "All with replacement; a task's api0 and api100 numbers share its draw; a "
                 "diagonal pair follows the A draw; the same draws serve every arm; an arm's "
                 "statistic is the mean over seeds; 95% percentile intervals",
    "seeds": "Arm readings compare each arm with LoRA on --seeds (the seeds every arm has). "
             "V_d, V_pass_d and the Phase-0 stop read LoRA on --v-seeds (default --seeds, "
             "must include them): 5.1 extends only LoRA to seed 2 when V is borderline",
    "count_ties": "Comparisons of pass counts (ptax), doc-guard and HumanEval numbers treat a "
                  f"gap below {COUNT_TOL:g} as float rounding of a tie: <= and >= hold at a tie, "
                  "< and > do not",
}


class ReportInputError(ValueError):
    """An input the pre-registered readings need is missing or inconsistent."""


def _need(ok, message: str) -> None:
    if not ok:
        raise ReportInputError(message)


def _load(path: Path) -> dict:
    _need(Path(path).is_file(), f"missing input: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# In-run attempts (driver summaries)
# ---------------------------------------------------------------------------
def in_run_attempts(summary: dict, stage: int) -> list[dict]:
    """Tune attempts of ``stage``'s sleep cycles, in order."""
    history = (summary.get("nme") or {}).get("stage_history") or []
    return [
        a
        for entry in history if int(entry.get("stage", -1)) == int(stage)
        for cycle in entry.get("sleep_cycles") or [] if cycle.get("event") == "sleep_cycle"
        for a in cycle.get("tune_attempts") or []
    ]


def _gate_part(attempt: dict, part: str) -> dict:
    return ((attempt.get("edit_gate") or {}).get("stats") or {}).get(part) or {}


def _n_checks(block: dict):
    n = block.get("n_checks", block.get("n"))
    return None if n is None else int(n)


def _pair(p, t):
    return None if p is None or t is None else [int(p), int(t)]


def attempt_view(attempt: dict) -> dict:
    """One in-run attempt: new-stage dev (candidate and active), the old-stage
    dev (``previous_stages``), the doc guard and the locked diagnostic."""
    new = _gate_part(attempt, "new_stage")
    prev = _gate_part(attempt, "previous_stages")
    n = _n_checks(new)
    cand, cur = new.get("candidate_passed"), new.get("current_passed")
    dg = attempt.get("doc_guard") or {}
    locked = (attempt.get("candidate_locked") or {}).get("summary") or {}
    train = attempt.get("train") or {}
    view = {
        "attempt": int(attempt.get("attempt", -1)),
        "status": attempt.get("status"),
        "dev": _pair(cand, n),
        "active": _pair(cur, n),
        "improved": None if cand is None or cur is None else bool(int(cand) > int(cur)),
        "doc_guard": _pair(dg.get("candidate_passed"), dg.get("candidate_total")),
        "locked": _pair(locked.get("passed_checks"), locked.get("total_checks")),
        "task_loss_after": train.get("task_loss_after"),
    }
    if prev and _n_checks(prev):
        view["previous_stages"] = {
            "candidate": _pair(prev.get("candidate_passed"), _n_checks(prev)),
            "active": _pair(prev.get("current_passed"), _n_checks(prev)),
        }
    return view


# ---------------------------------------------------------------------------
# Compose JSON
# ---------------------------------------------------------------------------
def only_mode(name: str) -> str:
    return f"only:{name}"


def sum_mode(i: int, j: int) -> str:
    return f"sum:A{int(i)}+B{int(j)}"


_ATTEMPT_RE = re.compile(r"s(\d+)_t(\d+)\.pt$")


def block_attempt(info: dict):
    """Attempt index of a block from its candidate file name (s<stage>_t<k>.pt)."""
    match = _ATTEMPT_RE.search(str(info.get("path", "")))
    return None if match is None else int(match.group(2))


def check_compose_parity(compose: dict, where: str) -> None:
    """5.3 guards: "doc guard api100 (compose, driver batching, base equal to
    SRC)". The compose run must be pinned to its source, and its base must
    have reproduced the source's frozen doc-guard task checks."""
    parity = compose.get("parity")
    _need(isinstance(parity, dict), f"{where}: no parity block (compose needs --parity-source)")
    _need("failed_at" not in parity and int(parity.get("n_mismatches", 0)) == 0,
          f"{where}: compose parity failed at {parity.get('failed_at')}")
    base = [
        r for r in parity.get("checks") or []
        if r.get("where") == "base" and r.get("check") == "doc_guard.frozen.api100.task_checks"
    ]
    _need(base and base[-1].get("status") == "match",
          f"{where}: base did not reproduce the source's doc_guard api100 task checks "
          f"({base[-1].get('status') if base else 'not recorded'})")


def compose_view(compose: dict, where: str) -> dict:
    """Arrays of one crossed compose run (one arm, one seed)."""
    cfg = compose.get("config") or {}
    crossed = cfg.get("crossed")
    _need(isinstance(crossed, dict), f"{where}: not a crossed compose (--a-block/--b-block)")
    a_stage, b_stage = int(crossed["a_stage"]), int(crossed["b_stage"])
    a_names, b_names = list(crossed["a_blocks"]), list(crossed["b_blocks"])
    n_a, n_b = len(a_names), len(b_names)
    _need(n_a > 0 and n_b > 0, f"{where}: needs A and B blocks")
    _need(n_a == n_b, f"{where}: diagonal pairs need as many A as B blocks ({n_a} != {n_b})")
    check_compose_parity(compose, where)
    inter = compose.get("interference")
    _need(isinstance(inter, dict) and inter.get("modes"), f"{where}: no --interference block")
    tasks = inter.get("tasks") or {}
    t_a = [t for t, v in tasks.items() if int(v["stage"]) == a_stage]
    t_b = [t for t, v in tasks.items() if int(v["stage"]) == b_stage]
    _need(t_a and t_b, f"{where}: interference.tasks lacks a stage's held-out tasks")
    family = {t: str(v["split"]) for t, v in tasks.items()}
    warnings: list[str] = []

    def nll(mode: str, tids: list[str], key: str = "heldout_api0") -> np.ndarray:
        entry = inter["modes"].get(mode)
        _need(entry is not None and key in entry, f"{where}: interference has no {key} for {mode}")
        out = []
        for t in tids:
            _need(t in entry[key], f"{where}: {mode} {key} lacks task {t}")
            if entry[key][t].get("truncated_from") is not None:
                warnings.append(f"{where}: {mode} {key} {t} was truncated")
            out.append(float(entry[key][t]["nll"]))
        return np.asarray(out, dtype=np.float64)

    def stack(fn, n):
        return np.stack([fn(k) for k in range(n)])

    arrays = {}
    for d, tids in (("A", t_a), ("B", t_b)):
        arrays[f"base_{d}"] = nll("base", tids)
        arrays[f"onlyA_{d}"] = stack(lambda i: nll(only_mode(a_names[i]), tids), n_a)
        arrays[f"onlyB_{d}"] = stack(lambda j: nll(only_mode(b_names[j]), tids), n_b)
        arrays[f"sum_{d}"] = np.stack(
            [stack(lambda j, i=i: nll(sum_mode(i, j), tids), n_b) for i in range(n_a)]
        )
        arrays[f"base100_{d}"] = nll("base", tids, "heldout_api100")
        arrays[f"sumdiag100_{d}"] = stack(lambda k: nll(sum_mode(k, k), tids, "heldout_api100"), n_a)

    modes = compose.get("modes") or {}

    def checks(mode: str, tids: list[str]) -> np.ndarray:
        _need(mode in modes, f"{where}: compose did not generate mode {mode}")
        rows = {(r["split"], r["task_id"]): r for r in modes[mode]["rows"] if r["split"] in API0_SPLITS}
        out = []
        for t in tids:
            row = rows.get((family[t], t))
            _need(row is not None, f"{where}: {mode} has no {family[t]} row for {t}")
            out.append(int(row["tests_passed"]))
        return np.asarray(out, dtype=np.float64)

    def totals(mode: str, tids: list[str]) -> np.ndarray:
        rows = {(r["split"], r["task_id"]): r for r in modes[mode]["rows"] if r["split"] in API0_SPLITS}
        return np.asarray([int(rows[(family[t], t)]["tests_total"]) for t in tids], dtype=np.float64)

    for d, tids in (("A", t_a), ("B", t_b)):
        arrays[f"P_base_{d}"] = checks("base", tids)
        arrays[f"P_total_{d}"] = totals("base", tids)
        arrays[f"P_onlyA_{d}"] = stack(lambda i: checks(only_mode(a_names[i]), tids), n_a)
        arrays[f"P_onlyB_{d}"] = stack(lambda j: checks(only_mode(b_names[j]), tids), n_b)
        arrays[f"P_sumdiag_{d}"] = stack(lambda k: checks(sum_mode(k, k), tids), n_a)

    # Guards on the summed diagonal pairs (5.3 Guards).
    doc_tasks: dict[str, list] = {}  # task_id -> [[passed, total] per diagonal pair]
    doc_pairs = []
    for k in range(n_a):
        mode = sum_mode(k, k)
        view = (modes.get(mode) or {}).get("doc_guard")
        _need(isinstance(view, dict), f"{where}: {mode} did not score the doc_guard split")
        doc_pairs.append({"pair": mode, "passed": int(view["passed"]), "total": int(view["total"])})
        for t, (p, n) in view["task_checks"].items():
            doc_tasks.setdefault(t, [None] * n_a)[k] = [int(p), int(n)]
    _need(all(c is not None for cells in doc_tasks.values() for c in cells),
          f"{where}: the diagonal sums scored different doc_guard tasks")
    humaneval = (compose.get("humaneval") or {}).get("modes") or {}
    _need("base" in humaneval, f"{where}: no base HumanEval audit (--humaneval-audit)")
    he_pairs = []
    for k in range(n_a):
        mode = sum_mode(k, k)
        _need(mode in humaneval, f"{where}: no HumanEval audit for {mode}")
        he_pairs.append({
            "pair": mode, "passed": int(humaneval[mode]["passed"]),
            "total": int(humaneval[mode]["total"]), "base_passed": int(humaneval["base"]["passed"]),
        })
    kl_pairs = []
    for k in range(n_a):
        kl = (inter["modes"].get(sum_mode(k, k)) or {}).get("kl_humaneval")
        kl_pairs.append({"pair": sum_mode(k, k), "kl": None if kl is None else float(kl["mean"])})
    return {
        "where": where, "a_stage": a_stage, "b_stage": b_stage, "a_names": a_names,
        "b_names": b_names, "n_a": n_a, "n_b": n_b, "tasks": {"A": t_a, "B": t_b},
        "family": family, "arrays": arrays, "doc_pairs": doc_pairs, "doc_tasks": doc_tasks,
        "he_pairs": he_pairs, "kl_pairs": kl_pairs, "warnings": warnings,
        "blocks": list(cfg.get("blocks") or []),
    }


def compose_dev_view(compose: dict, view: dict) -> list[dict]:
    """Lead-table rows from compose: only:A_i on stage-A dev + extra dev and
    only:B_j on stage-B dev, each against base on the same tasks; locked too."""
    modes = compose["modes"]

    def count(mode, stage, splits):
        rows = [r for r in modes[mode]["rows"] if r["split"] in splits and int(r["stage"]) == stage]
        return [int(sum(int(r["tests_passed"]) for r in rows)), int(sum(int(r["tests_total"]) for r in rows))]

    out = []
    for stage_key, stage, names, dev_splits in (
        ("A", view["a_stage"], view["a_names"], ("dev", "extra_dev")),
        ("B", view["b_stage"], view["b_names"], ("dev",)),
    ):
        base = count("base", stage, dev_splits)
        for k, name in enumerate(names):
            dev = count(only_mode(name), stage, dev_splits)
            out.append({
                "stage": stage_key, "source": "compose_only", "attempt": k, "block": name,
                "status": None, "dev": dev, "active": base, "active_label": "base",
                "improved": bool(dev[0] > base[0]), "doc_guard": None,
                "locked": count(only_mode(name), stage, ("locked",)),
            })
    return out


# ---------------------------------------------------------------------------
# Bootstrap (5.3)
# ---------------------------------------------------------------------------
def bootstrap_draws(shapes: dict[int, dict[str, int]], n_boot: int = N_BOOT, seed: int = RNG_SEED):
    """5.3 Bootstrap (``RULES["bootstrap"]``): one ``numpy.random.default_rng(0)``,
    with replacement, each ``n_boot`` x its own count, in this order:

    1. the stage-A tasks (``A``) and the stage-B tasks (``B``), once: every
       seed scores the same held-out tasks, so every seed gets this one task
       draw (its ``A``/``B`` entries are the same arrays);
    2. for each seed in ascending order, its A attempts (``a``) and its B
       attempts (``b``), independently (crossed).

    The same draws serve every arm (paired by attempt index and task); a
    task's api0 and api100 numbers use its one draw; a diagonal pair k uses
    the A draw.  A seed's attempt draws do not depend on the seeds after it,
    so adding seed 2 leaves seeds 0 and 1's draws as they were."""
    seeds = sorted(shapes)
    _need(seeds, "the bootstrap needs at least one seed")
    for key in ("A", "B"):
        counts = {int(shapes[s][key]) for s in seeds}
        _need(len(counts) == 1, f"the seeds score different numbers of T_{key} tasks ({sorted(counts)}); "
                                "the shared task draw needs the same tasks in every seed")
    rng = np.random.default_rng(seed)
    tasks = {
        key: rng.integers(0, int(shapes[seeds[0]][key]), size=(int(n_boot), int(shapes[seeds[0]][key])))
        for key in ("A", "B")
    }
    out: dict[int, dict[str, np.ndarray]] = {}
    for s in seeds:
        out[s] = {
            key: rng.integers(0, int(shapes[s][key]), size=(int(n_boot), int(shapes[s][key])))
            for key in ("a", "b")
        }
        out[s].update(tasks)
    return out


def freq(idx: np.ndarray, n: int) -> np.ndarray:
    """Draw frequencies (rows sum to 1): replicate means become weighted means."""
    reps, k = idx.shape
    out = np.zeros((reps, int(n)))
    np.add.at(out, (np.repeat(np.arange(reps), k), idx.ravel()), 1.0)
    return out / float(k)


# Quantity: (task set, kind, builder).  Kinds: "pair" X[i, j, t]; "a" X[i, t];
# "b" X[j, t]; "diag" X[k, t] (k resampled by the A draw).  A "sum" quantity
# adds the per-task numbers over the stage's tasks (pass counts: checks out of
# 40 / 24); the others average them.
QUANTITIES = {
    "tax_A": ("A", "pair", "mean", lambda x: x["sum_A"] - x["onlyA_A"][:, None, :]),
    "tax_B": ("B", "pair", "mean", lambda x: x["sum_B"] - x["onlyB_B"][None, :, :]),
    "gain_A": ("A", "a", "mean", lambda x: x["base_A"][None, :] - x["onlyA_A"]),
    "gain_B": ("B", "b", "mean", lambda x: x["base_B"][None, :] - x["onlyB_B"]),
    "interaction_A": ("A", "pair", "mean", lambda x: (x["sum_A"] - x["onlyA_A"][:, None, :])
                      - (x["onlyB_A"][None, :, :] - x["base_A"][None, None, :])),
    "interaction_B": ("B", "pair", "mean", lambda x: (x["sum_B"] - x["onlyB_B"][None, :, :])
                      - (x["onlyA_B"][:, None, :] - x["base_B"][None, None, :])),
    "cross_A": ("A", "b", "mean", lambda x: x["onlyB_A"] - x["base_A"][None, :]),
    "cross_B": ("B", "a", "mean", lambda x: x["onlyA_B"] - x["base_B"][None, :]),
    "api100_shift_A": ("A", "diag", "mean", lambda x: x["sumdiag100_A"] - x["base100_A"][None, :]),
    "api100_shift_B": ("B", "diag", "mean", lambda x: x["sumdiag100_B"] - x["base100_B"][None, :]),
    "ptax_A": ("A", "diag", "sum", lambda x: x["P_onlyA_A"] - x["P_sumdiag_A"]),
    "ptax_B": ("B", "diag", "sum", lambda x: x["P_onlyB_B"] - x["P_sumdiag_B"]),
    "pgain_A": ("A", "a", "sum", lambda x: x["P_onlyA_A"] - x["P_base_A"][None, :]),
    "pgain_B": ("B", "b", "sum", lambda x: x["P_onlyB_B"] - x["P_base_B"][None, :]),
}
DESCRIPTIONS = {
    "tax_A": "5.3 mean_{T_A}[NLL(A_i+B_j) - NLL(A_i)], all pairs",
    "tax_B": "5.3 mean_{T_B}[NLL(A_i+B_j) - NLL(B_j)], all pairs",
    "gain_A": "5.3 mean_{T_A}[NLL(base) - NLL(A_i)]",
    "gain_B": "5.3 mean_{T_B}[NLL(base) - NLL(B_j)]",
    "interaction_A": "5.3 (sum - only:A) - (only:B - base) on T_A",
    "interaction_B": "descriptive: (sum - only:B) - (only:A - base) on T_B",
    "cross_A": "descriptive: mean_{T_A}[NLL(B_j) - NLL(base)] (B alone on stage-A tasks)",
    "cross_B": "descriptive: mean_{T_B}[NLL(A_i) - NLL(base)] (A alone on stage-B tasks)",
    "api100_shift_A": "descriptive: mean_{T_A}[NLL_api100(A_k+B_k) - NLL_api100(base)], diagonal",
    "api100_shift_B": "descriptive: mean_{T_B}[NLL_api100(A_k+B_k) - NLL_api100(base)], diagonal",
    "ptax_A": "5.3 checks_{T_A}(A_k) - checks_{T_A}(A_k+B_k), diagonal pairs (40 checks)",
    "ptax_B": "5.3 checks_{T_B}(B_k) - checks_{T_B}(A_k+B_k), diagonal pairs (24 checks)",
    "pgain_A": "5.3 own pass gain: checks_{T_A}(A_i) - checks_{T_A}(base)",
    "pgain_B": "5.3 own pass gain: checks_{T_B}(B_j) - checks_{T_B}(base)",
}


def _replicates(kind: str, x: np.ndarray, w: dict[str, np.ndarray], task_key: str) -> np.ndarray:
    wt = w[task_key]
    if kind == "pair":
        return np.einsum("ri,rj,rij->r", w["a"], w["b"], np.einsum("ijt,rt->rij", x, wt))
    if kind in ("a", "diag"):
        return np.einsum("ri,rt,it->r", w["a"], wt, x)
    if kind == "b":
        return np.einsum("rj,rt,jt->r", w["b"], wt, x)
    raise ValueError(kind)


def _units(kind: str, x: np.ndarray, scale: float):
    """Per pair (n_A x n_B) or per attempt numbers, for the JSON."""
    per = x.mean(axis=-1) * scale
    return per.tolist()


def _ci(reps: np.ndarray) -> list[float]:
    lo, hi = np.percentile(reps, CI_PERCENTILES)
    return [float(lo), float(hi)]


def compute_quantities(views: dict[int, dict], draws: dict[int, dict], pair_draws=None) -> tuple[dict, dict]:
    """5.3 quantities of one arm -> (JSON entries, replicate vectors)."""
    seeds = sorted(views)
    entries: dict[str, dict] = {}
    reps_out: dict[str, np.ndarray] = {}
    weights = {}
    for s in seeds:
        v = views[s]
        weights[s] = {
            "a": freq(draws[s]["a"], v["n_a"]), "b": freq(draws[s]["b"], v["n_b"]),
            "A": freq(draws[s]["A"], len(v["tasks"]["A"])), "B": freq(draws[s]["B"], len(v["tasks"]["B"])),
        }
    for name, (task_key, kind, agg, build) in QUANTITIES.items():
        per_seed, points, reps = {}, [], []
        by_family: dict[str, list[float]] = {}
        pair_level = []
        for s in seeds:
            v = views[s]
            x = build(v["arrays"])
            scale = float(x.shape[-1]) if agg == "sum" else 1.0
            point = float(x.mean() * scale)
            rep = _replicates(kind, x, weights[s], task_key) * scale
            points.append(point)
            reps.append(rep)
            per_seed[str(s)] = {"point": point, "ci": _ci(rep), "units": _units(kind, x, scale)}
            for fam in FAMILIES:
                mask = np.asarray([v["family"][t] == fam for t in v["tasks"][task_key]])
                if mask.any():
                    sub = x[..., mask]
                    by_family.setdefault(fam, []).append(
                        float(sub.mean() * (float(sub.shape[-1]) if agg == "sum" else 1.0))
                    )
            if kind == "pair" and pair_draws is not None:
                flat = x.reshape(-1, x.shape[-1])
                wp = freq(pair_draws[s], flat.shape[0])
                pair_level.append(np.einsum("rp,rp->r", wp, np.einsum("pt,rt->rp", flat, weights[s][task_key])))
        rep_arm = np.mean(np.stack(reps), axis=0)
        reps_out[name] = rep_arm
        entry = {
            "definition": DESCRIPTIONS[name],
            "point": float(np.mean(points)),
            "ci": _ci(rep_arm),
            "per_seed": per_seed,
            "by_family": {fam: float(np.mean(vals)) for fam, vals in by_family.items()},
        }
        if pair_level:
            entry["pair_level_ci"] = _ci(np.mean(np.stack(pair_level), axis=0))
        entries[name] = entry
    return entries, reps_out


def pair_level_draws(views: dict[int, dict], n_boot: int = N_BOOT, seed: int = PAIR_LEVEL_RNG_SEED):
    """Comparison only: the n_A x n_B pairs of a seed resampled as independent units."""
    rng = np.random.default_rng(seed)
    return {
        s: rng.integers(0, views[s]["n_a"] * views[s]["n_b"], size=(int(n_boot), views[s]["n_a"] * views[s]["n_b"]))
        for s in sorted(views)
    }


def doc_guard_bootstrap(views: dict[int, dict], draws: dict[int, dict]) -> dict:
    """Descriptive: the summed doc guard (api100, out of 40) under the joint
    task draw (a non-locked task's doc-guard checks follow its T_A / T_B draw,
    its diagonal pair the A draw)."""
    reps, points = [], []
    for s in sorted(views):
        v = views[s]
        n_k = v["n_a"]
        wa = freq(draws[s]["a"], n_k)
        num = np.zeros((wa.shape[0], n_k))
        den = np.zeros((wa.shape[0], n_k))
        for key in ("A", "B"):
            wt = freq(draws[s][key], len(v["tasks"][key]))
            for col, t in enumerate(v["tasks"][key]):
                if t not in v["doc_tasks"]:
                    continue  # locked tasks have no doc-guard version
                passed = np.asarray([c[0] for c in v["doc_tasks"][t]], dtype=np.float64)
                total = np.asarray([c[1] for c in v["doc_tasks"][t]], dtype=np.float64)
                num += wt[:, [col]] * passed[None, :]
                den += wt[:, [col]] * total[None, :]
        frac = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        reps.append(np.einsum("rk,rk->r", wa, frac) * 40.0)
        points.append(float(np.mean([p["passed"] / p["total"] for p in v["doc_pairs"]]) * 40.0))
    return {"definition": "descriptive: summed doc guard, diagonal pairs, scaled to 40 checks",
            "point": float(np.mean(points)), "ci": _ci(np.mean(np.stack(reps), axis=0))}


# ---------------------------------------------------------------------------
# Guards, null rows, diagnostics
# ---------------------------------------------------------------------------
def guards_of(views: dict[int, dict], step2: dict[int, dict]) -> dict:
    """5.3 Guards (summed, diagonal pairs) and the numbers 5.4 reads."""
    doc, he, kl, in_run = [], [], [], []
    for s in sorted(views):
        v = views[s]
        for p in v["doc_pairs"]:
            frac = p["passed"] / p["total"] if p["total"] else float("nan")
            doc.append({"seed": s, **p, "of_40": frac * 40.0,
                        "passes": bool(p["total"]) and _count_ge(frac, DOC_GUARD_MIN)})
        for p in v["he_pairs"]:
            he.append({"seed": s, **p, "delta": p["passed"] - p["base_passed"]})
        for p in v["kl_pairs"]:
            kl.append({"seed": s, **p})
        for a in in_run_attempts(step2[s], v["b_stage"]):
            view = attempt_view(a)
            in_run.append({"seed": s, "attempt": view["attempt"], "doc_guard": view["doc_guard"]})
    kl_vals = [p["kl"] for p in kl if p["kl"] is not None]
    return {
        "doc_guard": {
            "per_pair": doc,
            "mean_of_40": float(np.mean([p["of_40"] for p in doc])),
            "pass_fraction": float(np.mean([p["passes"] for p in doc])),
            "threshold_of_40": DOC_GUARD_MIN * 40.0,
        },
        "humaneval": {"per_pair": he, "mean_delta_vs_base": float(np.mean([p["delta"] for p in he]))},
        "kl_humaneval": {"per_pair": kl, "mean": float(np.mean(kl_vals)) if kl_vals else None},
        "in_run_step2_doc_guard": in_run,
    }


def null_floor(compose: dict, view: dict) -> dict:
    """5.3: the null flip floor from the batch-size-1 rows (each null mode
    against its own regular-batch rows), per stage and family."""
    null = compose.get("null")
    _need(isinstance(null, dict) and null.get("modes"), f"{view['where']}: no null rows (--null-batch-size)")
    stage_of = {t: d for d in ("A", "B") for t in view["tasks"][d]}
    out = {"batch_size": null.get("batch_size"), "modes": {}}
    for mode, entry in null["modes"].items():
        regular = {(r["split"], r["task_id"]): r for r in (compose["modes"].get(mode) or {}).get("rows") or []}
        _need(regular, f"{view['where']}: null mode {mode} has no regular rows to compare with")
        cells: dict[str, dict] = {}
        for r in entry["rows"]:
            ref = regular.get((r["split"], r["task_id"]))
            if ref is None or r["task_id"] not in stage_of:
                continue
            delta = int(r["tests_passed"]) - int(ref["tests_passed"])
            for key in (f"stage_{stage_of[r['task_id']]}", f"{stage_of[r['task_id']]}:{r['split']}"):
                cell = cells.setdefault(key, {"n_tasks": 0, "n_changed": 0, "abs_checks": 0, "net_checks": 0})
                cell["n_tasks"] += 1
                cell["n_changed"] += int(delta != 0)
                cell["abs_checks"] += abs(delta)
                cell["net_checks"] += delta
        out["modes"][mode] = cells
    # The floors the pass-count taxes are read against: only:A0 on T_A, only:B0 on T_B.
    a0, b0 = only_mode(view["a_names"][0]), only_mode(view["b_names"][0])
    out["floor_A"] = ((out["modes"].get(a0) or {}).get("stage_A") or {}).get("abs_checks")
    out["floor_B"] = ((out["modes"].get(b0) or {}).get("stage_B") or {}).get("abs_checks")
    return out


def rho_view(compose: dict) -> dict:
    rho = (compose.get("interference") or {}).get("rho") or {}
    if "skipped" in rho:
        return {"skipped": rho["skipped"]}
    return {
        block: {"median": r.get("median"), "by_type": r.get("by_type"),
                "own_stage": r.get("own_stage"), "other_stage": r.get("other_stage")}
        for block, r in rho.items()
    }


def counterfactual_overlap(step2: dict, b_stage: int):
    """Sparse arms (Gate 1 record, plan 3.1): every stage-B attempt's
    ``train.sparse.counterfactual_overlap`` per module type; None if absent."""
    values: dict[str, list[float]] = {}
    attempts = in_run_attempts(step2, b_stage)
    for a in attempts:
        rec = ((a.get("train") or {}).get("sparse") or {}).get("counterfactual_overlap")
        if not isinstance(rec, dict) or not rec:
            return None
        for module, value in rec.items():
            values.setdefault(str(module), []).append(float(value))
    return values or None


def repro_checks(route_dir: Path, step1: dict, step2: dict, view: dict) -> dict:
    """Review 2.9 (reported, never enforced): the first block trains the same
    under route and grow_mask, so step 1's attempts should repeat the route
    run's stage-A attempts; and where the route run promoted both stages, its
    v1.pt should have the function digest of the regenerated A attempt it
    promoted, and v2.pt's stage-B block the raw (bitwise) digest of the
    step-2 B attempt with the same index."""
    summary_path = Path(route_dir) / "summary.json"
    if not summary_path.is_file():
        return {"status": "not_available", "reason": f"no {summary_path}"}
    route = _load(summary_path)
    a_stage, b_stage = view["a_stage"], view["b_stage"]
    out: dict = {"route_dir": str(route_dir)}
    src = {int(a.get("attempt", -1)): attempt_view(a) for a in in_run_attempts(route, a_stage)}
    rows = []
    for a in in_run_attempts(step1, a_stage):
        mine = attempt_view(a)
        theirs = src.get(mine["attempt"])
        if theirs is None:
            continue
        rows.append({
            "attempt": mine["attempt"], "dev_e0": mine["dev"], "dev_route": theirs["dev"],
            "task_loss_after_e0": mine["task_loss_after"], "task_loss_after_route": theirs["task_loss_after"],
            "equal": mine["dev"] == theirs["dev"] and mine["task_loss_after"] == theirs["task_loss_after"],
        })
    out["stage_a_attempts"] = rows
    promoted = {
        stage: next((int(a["attempt"]) for a in in_run_attempts(route, stage) if a.get("status") == "promoted"), None)
        for stage in (a_stage, b_stage)
    }
    out["route_promoted_attempts"] = {str(k): v for k, v in promoted.items()}
    if promoted[a_stage] is None or promoted[b_stage] is None:
        out["adapters"] = {"status": "not_applicable",
                           "reason": "the route run did not promote both stages (no stacked v2)"}
        return out
    blocks_path = Path(route_dir) / "idle_sleep_state" / "stage_blocks.json"
    adapters = Path(route_dir) / "idle_sleep_state" / "adapters"
    if not blocks_path.is_file():
        out["adapters"] = {"status": "not_available", "reason": f"no {blocks_path}"}
        return out
    stage_blocks = {int(b["stage"]): b for b in json.loads(blocks_path.read_text(encoding="utf-8"))}
    from nme.adapter_compose import function_digest, raw_digest, slice_block
    from nme.hybrid_backbone import HybridLlmBackbone

    checks = {}
    for role, stage in (("A", a_stage), ("B", b_stage)):
        block = stage_blocks.get(stage)
        mine = next((b for b in view["blocks"] if b.get("role") == role
                     and block_attempt(b) == promoted[stage]), None)
        name = f"{role}: route {block['adapter'] if block else '?'} vs E0 attempt {promoted[stage]}"
        if block is None or mine is None or not (adapters / f"{block['adapter']}.pt").is_file():
            checks[role] = {"status": "not_available", "what": name}
            continue
        state = slice_block(HybridLlmBackbone.load_adapter_file(adapters / f"{block['adapter']}.pt"),
                            int(block["start"]), int(block["end"]))
        fd, rd = function_digest(state), raw_digest(state)
        checks[role] = {
            "what": name, "route_block": [int(block["start"]), int(block["end"])],
            "e0_block": mine.get("name"),
            "function_digest_equal": fd == mine.get("function_digest"),
            "raw_digest_equal": rd == mine.get("raw_digest"),
        }
    b_rows = []
    route_b = {int(a.get("attempt", -1)): attempt_view(a) for a in in_run_attempts(route, b_stage)}
    for a in in_run_attempts(step2, b_stage):
        mine = attempt_view(a)
        theirs = route_b.get(mine["attempt"])
        if theirs is not None:
            b_rows.append({"attempt": mine["attempt"], "task_loss_after_e0": mine["task_loss_after"],
                           "task_loss_after_route": theirs["task_loss_after"],
                           "equal": mine["task_loss_after"] == theirs["task_loss_after"]})
    checks["stage_b_task_loss"] = b_rows
    out["adapters"] = checks
    return out


# ---------------------------------------------------------------------------
# Readings (5.4)
# ---------------------------------------------------------------------------
def _cond(name: str, holds: bool, **numbers) -> dict:
    return {"condition": name, "holds": bool(holds), **{k: _num(v) for k, v in numbers.items()}}


def _num(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (list, tuple)):
        return [_num(x) for x in v]
    return v


def _all(conds: list[dict]) -> bool:
    return all(c["holds"] for c in conds)


# Count comparisons (RULES["count_ties"]): a gap below COUNT_TOL is a tie.
def _count_ge(a: float, b: float) -> bool:
    return float(a) >= float(b) - COUNT_TOL


def _count_le(a: float, b: float) -> bool:
    return float(a) <= float(b) + COUNT_TOL


def _count_gt(a: float, b: float) -> bool:
    return float(a) > float(b) + COUNT_TOL


def _count_lt(a: float, b: float) -> bool:
    return float(a) < float(b) - COUNT_TOL


def v_readings(lora: dict) -> dict:
    out = {}
    for d in DIRECTIONS:
        tax, gain, ptax = lora[f"tax_{d}"], lora[f"gain_{d}"], lora[f"ptax_{d}"]
        conds = [
            _cond(f"lower bound of tax_{d}(L) > 0", tax["ci"][0] > 0, lower=tax["ci"][0], point=tax["point"]),
            _cond(f"G_{d}(L): lower bound of gain_{d}(L) > 0", gain["ci"][0] > 0,
                  lower=gain["ci"][0], point=gain["point"]),
        ]
        v = _all(conds)
        v_pass = _count_gt(ptax["ci"][0], 0.0)
        out[d] = {
            "V": v, "conditions": conds,
            "V_pass": v_pass, "V_pass_condition": _cond(f"lower bound of ptax_{d}(L) > 0", v_pass,
                                                         lower=ptax["ci"][0], point=ptax["point"]),
            "wording": (None if not v else
                        "verifier-visible tax" if v_pass else "NLL-level interference"),
        }
    return out


def _v_ci_state(q: dict) -> str:
    """One of V_d's CIs: 'holds' (lower bound > 0), 'borderline' (lower bound
    <= 0 < point) or 'fails' (point <= 0: more seeds narrow it around a
    non-positive point, so they cannot make it hold)."""
    if q["ci"][0] > 0:
        return "holds"
    return "borderline" if q["point"] > 0 else "fails"


def phase0_decision(v: dict, lora: dict, seeds: list[int]) -> dict:
    """5.4 Phase 0 stop.  ``seeds``: the seeds V was read on."""
    holding = [d for d in DIRECTIONS if v[d]["V"]]
    if holding:
        return {"decision": "proceed", "V_directions": holding,
                "statement": f"V holds in direction(s) {', '.join(holding)}: LoRA has a measurable "
                             "stacking tax at 7B on these stages", "rule": RULES["phase0"]}
    # A direction is V-borderline only if neither of its CIs fails (RULES["phase0"]).
    states = {d: {q: _v_ci_state(lora[f"{q}_{d}"]) for q in ("tax", "gain")} for d in DIRECTIONS}
    borderline = [
        {"ci_of": f"{q}_{d}(L)", "lower": lora[f"{q}_{d}"]["ci"][0], "point": lora[f"{q}_{d}"]["point"]}
        for d in DIRECTIONS if "fails" not in states[d].values()
        for q in ("tax", "gain") if states[d][q] == "borderline"
    ]
    extended = len(seeds) >= EXTENDED_N_SEEDS
    if extended:
        decision, statement = "ask_user", (
            "no measurable LoRA stacking tax at 7B on these stages, with the seed-2 extension: "
            "ask the user (options: stop, or rerun E0 on 14B, where section 9 measured a large tax)")
    elif borderline:
        decision, statement = "extend_to_seed_2", (
            "V fails, but a CI's lower bound is <= 0 while its point is > 0: extend E0 to seed 2 "
            "first, then read V again")
    else:
        decision, statement = "stop", "no measurable LoRA stacking tax at 7B on these stages"
    return {"decision": decision, "V_directions": [], "statement": statement,
            "borderline_cis": borderline, "v_ci_states": states, "extended": extended,
            "rule": RULES["phase0"]}


def guard_conditions(g_m: dict, g_l: dict) -> list[dict]:
    """5.4 E_d guards (also R_d's 'guards')."""
    doc, doc_l, he = g_m["doc_guard"], g_l["doc_guard"], g_m["humaneval"]
    return [
        _cond("mean summed doc guard >= 35/40", _count_ge(doc["mean_of_40"], DOC_GUARD_MIN * 40.0),
              mean_of_40=doc["mean_of_40"]),
        _cond("per-pair doc-guard pass fraction >= LoRA's - 1/8",
              _count_ge(doc["pass_fraction"], doc_l["pass_fraction"] - DOC_GUARD_FRACTION_SLACK),
              arm=doc["pass_fraction"], lora=doc_l["pass_fraction"]),
        _cond("mean summed HumanEval audit >= base - 2",
              _count_ge(he["mean_delta_vs_base"], -HUMANEVAL_SLACK),
              mean_delta_vs_base=he["mean_delta_vs_base"]),
    ]


def arm_reading(d: str, m: dict, lora: dict, diff: dict, v: dict, guards: list[dict]) -> dict:
    """5.4 readings of one sparse arm in direction d."""
    tax_m, tax_l = m[f"tax_{d}"], lora[f"tax_{d}"]
    gain_m, gain_l = m[f"gain_{d}"], lora[f"gain_{d}"]
    ptax_m, ptax_l = m[f"ptax_{d}"], lora[f"ptax_{d}"]
    dtax = diff[f"tax_{d}"]
    vd = v[d]["V"]
    v_cond = _cond(f"V_{d}", vd)
    g_conds = [
        _cond(f"lower bound of gain_{d}(m) > 0", gain_m["ci"][0] > 0, lower=gain_m["ci"][0]),
        _cond(f"point gain_{d}(m) >= 0.5 x point gain_{d}(L)",
              gain_m["point"] >= G_GAIN_SHARE * gain_l["point"], arm=gain_m["point"], lora=gain_l["point"]),
    ]
    g = _all(g_conds)
    if v[d]["V_pass"]:
        pass_cond = _cond(f"V_pass_{d}: upper bound of ptax_{d}(m) < point ptax_{d}(L)",
                          _count_lt(ptax_m["ci"][1], ptax_l["point"]), upper=ptax_m["ci"][1],
                          lora=ptax_l["point"])
    else:
        pass_cond = _cond(f"no V_pass_{d}: mean ptax_{d}(m) <= mean ptax_{d}(L) + 1",
                          _count_le(ptax_m["point"], ptax_l["point"] + E_PASS_SLACK),
                          arm=ptax_m["point"], lora=ptax_l["point"])
    e_conds = [v_cond, _cond(f"G_{d}(m)", g),
               _cond(f"upper bound of tax_{d}(m) <= 0.2 x point tax_{d}(L)",
                     tax_m["ci"][1] <= E_TAX_SHARE * tax_l["point"], upper=tax_m["ci"][1], lora=tax_l["point"]),
               pass_cond, *guards]
    r_conds = [v_cond, _cond(f"G_{d}(m)", g), *guards,
               _cond(f"upper bound of tax_{d}(m) - tax_{d}(L) < 0", dtax["ci"][1] < 0, upper=dtax["ci"][1]),
               _cond(f"point tax_{d}(m) <= 0.5 x point tax_{d}(L)",
                     tax_m["point"] <= R_TAX_SHARE * tax_l["point"], arm=tax_m["point"], lora=tax_l["point"])]
    n_conds = [v_cond, _cond(f"G_{d}(m)", g),
               _cond(f"lower bound of tax_{d}(m) > 0.2 x point tax_{d}(L)",
                     tax_m["ci"][0] > N_TAX_SHARE * tax_l["point"], lower=tax_m["ci"][0], lora=tax_l["point"]),
               _cond(f"CI of tax_{d}(m) - tax_{d}(L) includes 0 or lies above it", dtax["ci"][1] >= 0,
                     ci=dtax["ci"])]
    e, r, n = _all(e_conds), _all(r_conds), _all(n_conds)
    if not vd:
        reading = READ_NO_TAX
    elif not g:
        reading = READ_NOT_LEARNING
    elif e:
        reading = READ_E
    elif r:
        reading = READ_R
    elif n:
        reading = READ_N
    else:
        reading = READ_INCONCLUSIVE
    return {"reading": reading, "G": {"holds": g, "conditions": g_conds},
            "E": {"holds": e, "conditions": e_conds}, "R": {"holds": r, "conditions": r_conds},
            "N": {"holds": n, "conditions": n_conds}}


def claims_of(arm_readings: dict, v: dict, overlaps: dict) -> dict:
    """5.4 Claims (E0 side; every claim also needs E1)."""
    v_dirs = [d for d in DIRECTIONS if v[d]["V"]]

    def level(arm):
        if arm not in arm_readings or not v_dirs:
            return None
        reads = [arm_readings[arm][d]["reading"] for d in v_dirs]
        if all(r == READ_E for r in reads):
            return "eliminates"
        if all(r in (READ_E, READ_R) for r in reads):
            return "reduces"
        return None

    def low_overlap(arm):
        values = overlaps.get(arm)
        return bool(values) and all(x < OVERLAP_MAX for vals in values.values() for x in vals)

    statements = []
    grad, contrast = level(GRAD_ARM), level(CONTRAST_ARM)
    if grad is not None:
        text = f"Parameter isolation {grad} the stacking tax without a router"
        if low_overlap(GRAD_ARM):
            text += " (sparse supports: disjoint by construction, counterfactual overlap < 5% in every module type)"
        statements.append({"arm": GRAD_ARM, "level": grad, "claim": text})
    if contrast is not None and (grad is None or (contrast == "eliminates" and grad != "eliminates")):
        word = "sparse (disjoint by construction)" if low_overlap(CONTRAST_ARM) else "disjoint"
        statements.append({"arm": CONTRAST_ARM, "level": contrast,
                           "claim": f"{word}, data-aware selection {contrast} the tax"})
    for s in statements:
        s["status"] = "E0 supports it; claimed only once E1 confirms it (5.4 Claims)"
    return {
        "V_directions": v_dirs,
        "statements": statements,
        "none": None if statements else "no sparse arm reads E or R in every direction with V",
        "notes": ["tax_A and tax_B are reported separately", "contrast protects only direction A"],
        "counterfactual_overlap_below_5pct": {arm: low_overlap(arm) for arm in overlaps},
        "rule": RULES["claims"],
    }


# ---------------------------------------------------------------------------
# Lead table
# ---------------------------------------------------------------------------
def lead_rows(arm: str, seed: int, step1: dict, step2: dict, compose: dict, view: dict) -> list[dict]:
    rows = []
    for stage_key, stage, summary, source, label in (
        ("A", view["a_stage"], step1, "in_run_step1", "active"),
        ("B", view["b_stage"], step2, "in_run_step2_summed", "active (A0)"),
    ):
        for a in in_run_attempts(summary, stage):
            row = {"arm": arm, "seed": seed, "stage": stage_key, "source": source,
                   "active_label": label, "block": None, **attempt_view(a)}
            rows.append(row)
    for row in compose_dev_view(compose, view):
        rows.append({"arm": arm, "seed": seed, **row})
    return rows


SOURCE_LABELS = {
    "in_run_step1": "in-run step 1",
    "in_run_step2_summed": "in-run step 2 (A0+Bj)",
    "compose_only": "compose only:<block>",
}


def improved_fractions(rows: list[dict]) -> list[dict]:
    """5.3 lead table: the fraction of attempts that improved on the active
    adapter (compose only rows: on base)."""
    groups: dict[tuple, list[bool]] = {}
    for r in rows:
        if r["improved"] is not None:
            groups.setdefault((r["arm"], r["stage"], r["source"]), []).append(bool(r["improved"]))
    return [
        {"arm": arm, "stage": stage, "source": source, "improved": int(sum(v)), "attempts": len(v)}
        for (arm, stage, source), v in groups.items()
    ]


def _fmt(pair) -> str:
    return "-" if pair is None else f"{pair[0]}/{pair[1]}"


def format_lead_table(rows: list[dict], fractions: list[dict]) -> str:
    head = (f"{'arm':<16} {'seed':>4} {'st':>2} {'source':<22} {'att':>3} {'status':<16} "
            f"{'dev':>6} {'active':>6} {'impr':>4} {'docg':>6} {'locked':>6} {'old dev cand/act':>17}")
    lines = ["E0 per-attempt dev rates (plan 5.3 lead table: read these before any tax number)", head]
    for r in rows:
        prev = r.get("previous_stages")
        prev_txt = "-" if not prev else f"{_fmt(prev['candidate'])} {_fmt(prev['active'])}"
        impr = "-" if r["improved"] is None else ("yes" if r["improved"] else "no")
        src = SOURCE_LABELS[r["source"]].replace("<block>", r["block"] or "")
        lines.append(
            f"{r['arm']:<16} {r['seed']:>4} {r['stage']:>2} {src:<22} {r['attempt']:>3} "
            f"{str(r['status'] or '-'):<16} {_fmt(r['dev']):>6} {_fmt(r['active']):>6} {impr:>4} "
            f"{_fmt(r['doc_guard']):>6} {_fmt(r['locked']):>6} {prev_txt:>17}"
        )
    lines.append("improved on the active adapter (compose: on base):")
    for f in fractions:
        lines.append(f"  {f['arm']} stage {f['stage']} {SOURCE_LABELS[f['source']]}: "
                     f"{f['improved']}/{f['attempts']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def _paths(results_dir: Path, layout: str, arm: str, seed: int, stage_a_of: dict) -> dict:
    out = {}
    for step in STEPS:
        owner = stage_a_of.get(arm, arm) if step == "stageA" else arm
        out[step] = Path(results_dir) / layout.format(arm=owner, step=step, seed=seed) / STEP_FILES[step]
    return out


def _seeds_on_disk(results_dir: Path, layout: str, arm: str) -> list[int]:
    """Seeds with an ``arm`` compose run directory under ``results_dir``."""
    try:
        prefix, suffix = layout.format(arm=arm, step="compose", seed="\0").split("\0")
    except (KeyError, IndexError, ValueError):
        return []
    pattern = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(suffix) + "$")
    root = Path(results_dir)
    if not root.is_dir():
        return []
    found = []
    for child in root.iterdir():
        match = pattern.match(child.name)
        if match and (child / STEP_FILES["compose"]).is_file():
            found.append(int(match.group(1)))
    return sorted(found)


def build_report(arms: list[str], seeds: list[int], results_dir: Path, *, layout: str = LAYOUT,
                 stage_a_of: dict | None = None, route_layout: str | None = ROUTE_LAYOUT,
                 n_boot: int = N_BOOT, v_seeds: list[int] | None = None) -> tuple[dict, str]:
    """-> (report JSON, printed lead table).

    ``seeds``: the seeds every arm has; the arm readings compare on them.
    ``v_seeds``: LoRA's seeds for V_d, V_pass_d and the Phase-0 stop
    (default ``seeds``; must include them; ``RULES["seeds"]``)."""
    stage_a_of = dict(stage_a_of or {})
    _need(LORA in arms, f"the {LORA!r} arm (L in 5.4) is required")
    _need(len(set(arms)) == len(arms), "an arm is given twice")
    _need(seeds and len(set(seeds)) == len(seeds), "--seeds must list distinct seeds")
    seeds = [int(s) for s in seeds]
    v_seeds = list(seeds) if v_seeds is None else [int(s) for s in v_seeds]
    _need(len(set(v_seeds)) == len(v_seeds), "--v-seeds must list distinct seeds")
    _need(set(seeds) <= set(v_seeds),
          f"--v-seeds {v_seeds} must include every --seeds seed {seeds} (V reads LoRA on all its seeds)")
    lora_seeds = seeds + [s for s in v_seeds if s not in seeds]
    arms = [LORA] + [a for a in arms if a != LORA]
    seeds_of = {arm: (lora_seeds if arm == LORA else seeds) for arm in arms}
    inputs, views, steps = {}, {}, {}
    warnings: list[str] = []
    for arm in arms:
        inputs[arm], views[arm], steps[arm] = {}, {}, {}
        for s in seeds_of[arm]:
            paths = _paths(results_dir, layout, arm, s, stage_a_of)
            inputs[arm][str(s)] = {k: str(v) for k, v in paths.items()}
            data = {k: _load(p) for k, p in paths.items()}
            view = compose_view(data["compose"], f"{arm} seed {s} compose")
            warnings += view["warnings"]
            for step in ("stageA", "stageB"):
                cfg = data[step].get("config") or {}
                if cfg.get("stage_isolation") != "grow_mask":
                    warnings.append(f"{arm} seed {s} {step}: stage_isolation is "
                                    f"{cfg.get('stage_isolation')!r}, not grow_mask")
                parity = data[step].get("stream_parity")
                if not isinstance(parity, dict):
                    warnings.append(f"{arm} seed {s} {step}: no stream_parity block (--stream-parity)")
                elif parity.get("failed_at") or int(parity.get("n_mismatches", 0)):
                    raise ReportInputError(f"{arm} seed {s} {step}: stream parity failed at "
                                           f"{parity.get('failed_at')}")
            for b in view["blocks"]:
                k = block_attempt(b)
                idx = int(str(b.get("name", "X-1"))[1:]) if str(b.get("name", ""))[1:].isdigit() else None
                if k is not None and idx is not None and k != idx:
                    warnings.append(f"{arm} seed {s} compose: block {b['name']} is attempt {k} ({b['path']})")
            views[arm][s] = view
            steps[arm][s] = data
    unread = [s for s in _seeds_on_disk(results_dir, layout, LORA) if s not in v_seeds]
    if unread:
        warnings.append(f"{LORA} has compose runs for seed(s) {unread} that V is not read on "
                        f"(--v-seeds {','.join(map(str, v_seeds))}): after a seed-2 extension pass "
                        "every LoRA seed to --v-seeds (RULES['seeds'])")
    # Same draws for every arm and one task draw for every seed (5.3
    # Bootstrap): the shapes and task lists must agree.
    ref = views[LORA]
    first = lora_seeds[0]
    for s in lora_seeds:
        _need(ref[s]["tasks"] == ref[first]["tasks"],
              f"{LORA} seed {s}: T_A/T_B differ from seed {first}'s (every seed must score the same "
              "held-out tasks: one task draw serves every seed)")
        _need(all(ref[s]["family"][t] == ref[first]["family"][t] for d in DIRECTIONS for t in ref[s]["tasks"][d]),
              f"{LORA} seed {s}: a held-out task's family differs from seed {first}'s")
    for arm in arms:
        for s in seeds:
            for key in ("n_a", "n_b", "a_stage", "b_stage"):
                _need(views[arm][s][key] == ref[s][key], f"{arm} seed {s}: {key} differs from lora's")
            _need(views[arm][s]["tasks"] == ref[s]["tasks"], f"{arm} seed {s}: task lists differ from lora's")
    shapes = {s: {"a": ref[s]["n_a"], "b": ref[s]["n_b"], "A": len(ref[s]["tasks"]["A"]),
                  "B": len(ref[s]["tasks"]["B"])} for s in lora_seeds}
    draws = bootstrap_draws(shapes, n_boot)
    pair_draws = pair_level_draws(ref, n_boot)

    lead: list[dict] = []
    for arm in arms:
        for s in seeds_of[arm]:
            d = steps[arm][s]
            lead += lead_rows(arm, s, d["stageA"], d["stageB"], d["compose"], views[arm][s])
    fractions = improved_fractions(lead)
    table = format_lead_table(lead, fractions)

    quantities, reps, guards = {}, {}, {}
    for arm in arms:
        on = {s: views[arm][s] for s in seeds}
        quantities[arm], reps[arm] = compute_quantities(on, draws, pair_draws)
        quantities[arm]["doc_guard_sum"] = doc_guard_bootstrap(on, draws)
        guards[arm] = guards_of(on, {s: steps[arm][s]["stageB"] for s in seeds})
    differences = {
        arm: {
            q: {"point": quantities[arm][q]["point"] - quantities[LORA][q]["point"],
                "ci": _ci(reps[arm][q] - reps[LORA][q])}
            for q in ("tax_A", "tax_B", "gain_A", "gain_B", "ptax_A", "ptax_B")
        }
        for arm in arms if arm != LORA
    }
    if sorted(v_seeds) == sorted(seeds):
        lora_v, lora_v_entry = quantities[LORA], None
    else:
        lora_v, _reps = compute_quantities({s: ref[s] for s in v_seeds}, draws, pair_draws)
        lora_v_entry = {"seeds": v_seeds, "quantities": lora_v}
    v = v_readings(lora_v)
    phase0 = phase0_decision(v, lora_v, v_seeds)
    arm_readings = {}
    for arm in arms:
        if arm == LORA:
            continue
        g_conds = guard_conditions(guards[arm], guards[LORA])
        arm_readings[arm] = {
            d: arm_reading(d, quantities[arm], quantities[LORA], differences[arm], v, g_conds)
            for d in DIRECTIONS
        }
    overlaps = {
        arm: _merge_overlaps([counterfactual_overlap(steps[arm][s]["stageB"], views[arm][s]["b_stage"])
                              for s in seeds])
        for arm in arms if arm != LORA
    }
    diagnostics = {
        "rho": {arm: {str(s): rho_view(steps[arm][s]["compose"]) for s in seeds_of[arm]} for arm in arms},
        "counterfactual_overlap": overlaps,
        "null_flip_floor": {
            arm: {str(s): null_floor(steps[arm][s]["compose"], views[arm][s]) for s in seeds_of[arm]}
            for arm in arms
        },
        "repro": {},
    }
    if route_layout:
        for s in lora_seeds:
            diagnostics["repro"][str(s)] = repro_checks(
                Path(results_dir) / route_layout.format(seed=s), steps[LORA][s]["stageA"],
                steps[LORA][s]["stageB"], views[LORA][s],
            )
    report = {
        "report": "e0_tax_report",
        "plan": PLAN,
        "preregistration": {
            "n_boot": int(n_boot), "n_boot_preregistered": N_BOOT,
            "rng": f"numpy.random.default_rng({RNG_SEED})", "ci_percentiles": list(CI_PERCENTILES),
            "count_tol": COUNT_TOL, "rules": RULES,
        },
        "config": {"arms": arms, "seeds": seeds, "v_seeds": v_seeds, "results_dir": str(results_dir),
                   "layout": layout, "stage_a_of": stage_a_of},
        "inputs": inputs,
        "tasks": {d: ref[first]["tasks"][d] for d in DIRECTIONS},
        "families": {t: ref[first]["family"][t] for d in DIRECTIONS for t in ref[first]["tasks"][d]},
        "lead_table": {"rows": lead, "improved_fraction": fractions},
        "quantities": quantities,
        "lora_on_v_seeds": lora_v_entry,
        "differences_vs_lora": differences,
        "guards": guards,
        "diagnostics": diagnostics,
        "readings": {"V_seeds": v_seeds, "V": v, "phase0": phase0, "arm_seeds": seeds,
                     "arms": arm_readings},
        "claims": claims_of(arm_readings, v, overlaps),
        "warnings": warnings,
    }
    return _clean(report), table


def _merge_overlaps(per_seed: list):
    if any(x is None for x in per_seed):
        return None
    out: dict[str, list[float]] = {}
    for rec in per_seed:
        for k, vals in rec.items():
            out.setdefault(k, []).extend(vals)
    return out


def _clean(value):
    """JSON-native: numpy scalars to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def _parse_seeds(text: str) -> list[int]:
    seeds = [int(x) for x in str(text).split(",") if x.strip()]
    if not seeds:
        raise ValueError("--seeds lists no seed")
    return seeds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", default="0,1",
                        help="seeds every arm has; the arm readings compare on them (default 0,1)")
    parser.add_argument("--v-seeds", default=None,
                        help="LoRA's seeds for V_d, V_pass_d and the Phase-0 stop (default: --seeds; "
                        "must include them). After a seed-2 extension: --seeds 0,1 --v-seeds 0,1,2")
    parser.add_argument("--arm", action="append", default=None,
                        help=f"arm name, repeated (default: {LORA}); {LORA} is L in 5.4")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "repo_api_work")
    parser.add_argument("--layout", default=LAYOUT,
                        help="run directory name under --results-dir ({arm}, {step}, {seed})")
    parser.add_argument("--stage-a-of", action="append", default=[],
                        help="ARM=OTHER: ARM's step-1 (stage-A) summary is OTHER's")
    parser.add_argument("--route-layout", default=ROUTE_LAYOUT,
                        help="route source run directory ({seed}) for the reproduction checks; "
                        "'' skips them")
    parser.add_argument("--out", type=Path, default=None, help="JSON path (default: stdout)")
    args = parser.parse_args(argv)
    try:
        seeds = _parse_seeds(args.seeds)
        v_seeds = None if args.v_seeds is None else _parse_seeds(args.v_seeds)
        stage_a_of = {}
        for spec in args.stage_a_of:
            arm, sep, other = spec.partition("=")
            if not sep or not arm or not other:
                raise ValueError(f"--stage-a-of {spec!r}: expected ARM=OTHER")
            stage_a_of[arm] = other
        report, table = build_report(
            args.arm or [LORA], seeds, args.results_dir, layout=args.layout,
            stage_a_of=stage_a_of, route_layout=args.route_layout or None, v_seeds=v_seeds,
        )
    except (ReportInputError, ValueError) as exc:
        parser.error(str(exc))
    print(table, flush=True)
    text = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out is None:
        print(text, end="", flush=True)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
