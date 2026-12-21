#!/usr/bin/env python3
"""Score composed stage adapters on the repo-API locked tasks (diagnostic).

Every ``--block STAGE=PATH[:START:END]`` names one stage's rank block: a whole
saved adapter, or rank components ``[START, END)`` of one (a grow-and-freeze
adapter holds stage A in ``[0, 4)`` and stage B in ``[4, 8)``).  Each
``--mode`` then scores the locked tasks with a different set of blocks
active, on one loaded model:

* ``base``      no adapter (the frozen model);
* ``sum``       every block at once (what a stacked adapter does);
* ``oracle``    each task gets only the block of its own stage (an upper
                bound for a router; a stage without a block gets the base);
* ``only:S``    the block of stage ``S`` for every task.

Blocks are stacked so the composed delta is exactly the sum of the chosen
blocks' own deltas (``nme.adapter_compose``).  Tasks are generated in
per-stage batches in every mode (``batch_groups``), so a task has the same
batch partners whichever blocks are active and mode differences are adapter
effects, not padding effects.  (The driver's own locked evaluation batches
all stages together, so its numbers can differ slightly from ``sum`` here.)
The verifier defaults to hash seeds 0,1,2, as in the pinned v0.3 runs.
Example, stage A adapter of a
finished run plus a stage-B candidate tuned from the frozen base::

    python scripts/compose_adapters_eval.py \\
        --block 0=results/.../stageA_v1.pt \\
        --block 1=results/.../candidate_adapters/s1_t0.pt \\
        --modes base,sum,oracle --out results/.../compose.json

Step 3, Gate 0 (E0 Phase 0, LoRA only)
--------------------------------------
Every flag below is opt-in.  Without them the script runs and writes exactly
as before (same backbone config, same calls, same JSON keys).

* ``--mechanism {lora,sparse}`` (default ``lora``).  ``sparse`` (step 3,
  Gate 1) needs crossed blocks, ``--adapter-rank 1`` and ``--sparse-decode
  {csr,segment,ell}`` (the kernel of the runs that trained the blocks: a
  block file whose run summary -- ``summary.json`` next to the file or one
  directory up -- records another ``sparse_decode`` or ``delta_dtype`` is
  refused).  It loads ``SparseDeltaBackbone`` (``nme/sparse_delta.py``);
  ``START:END`` is a slot range, and a block without one must be one slot.
  A mode's state is the concatenation of its blocks' slots (``base`` is one
  empty slot) after a disjointness check, so no slot mask is needed.  Before
  the model loads: every A block has the same support (mask digest), every B
  file's A part ``[0, START)`` has that support (the entries B was kept off),
  and every (A_i, B_j) pair is disjoint.  Digests are raw (indices and
  values); ``--expect-a-digest`` compares them.  rho uses the same forward
  hooks, with ``||Delta x||`` from each block's dense fp32 delta.
* ``--repetition-penalty P``: passed to ``HybridBackboneConfig`` (default: the
  model's own value, as before).
* ``--parity-source SUMMARY``: the driver summary this compose is pinned to.
  Before the model loads, ``config.model_id``, ``repetition_penalty``,
  ``max_new_tokens``, ``batch_size``, ``verifier_hash_seeds`` (and, when the
  source records them, ``max_seq_len`` and ``target_modules``) and
  ``config.coding_probe`` (rebuilt here with the driver's ``_coding_probe_ctx``)
  must equal this run's, and after the ``base`` mode the base ``doc_guard``
  task checks must equal ``doc_guard.frozen.api100.task_checks``; otherwise
  ``ComposeParityError``.
* ``--splits ...,doc_guard``: the driver's own doc-guard tasks
  (``_doc_guard_tasks``: every stage's dev, extra dev and probation task with
  its stage's full API source) scored as ONE batch group in driver order, so
  ``base`` repeats the driver's frozen api100 measurement batch for batch.
  Only the ``--doc-guard-modes`` (default: ``base`` and ``sum``) score it;
  ``oracle`` is refused there.  Rows are keyed by ``(split, task_id)``.
* ``--humaneval-audit N`` with ``--humaneval-modes`` (default ``base,sum``):
  the driver's ``_measure_coding_probe`` on the first N problems of the
  source's audit subset, with a namespace built from the source's config
  (needs ``--parity-source``).
* Crossed blocks (replace ``--block``): ``--a-block S=PATH[:START:END]``
  repeated gives A0, A1, ... in order; ``--b-block T=PATH:START:END`` repeated
  gives B0, B1, ...  (S and T are the two stages; a B file holds the A block
  it was trained next to in ``[0, START)``).  Modes are ``base``,
  ``only:A<i>``, ``only:B<j>`` and ``sum:A<i>+B<j>``; in ``--modes`` the
  shorthands ``only`` (every only mode) and ``sum`` (the ``--gen-pairs``
  sums: ``diagonal`` = (A_i, B_i), ``all`` or ``none``) expand, and the
  default is ``base,only,sum``.  ``base`` runs first.  Rows are cached by
  ``(split, task_id, active function digests, batch size)``.
  ``--expect-a-digest PATH[:START:END]``: the A part of every B file must
  have the LoRA function digest of PATH (``nme.adapter_compose``).
* ``--interference`` (crossed only): teacher-forced, after the base mode.
  For ``base``, every only mode and the ``--nll-pairs`` sums (default
  ``all``): per held-out task (dev, extra dev, probation and locked of every
  scored stage) the mean-token NLL of
  ``"```python\\n" + reference_code.strip() + "\\n```" + eos`` under the exact
  eval prompt ``build_repo_api_prompt(backbone, task)`` (``api0``), and
  with the API source in the prompt (``api100``, base and diagonal sums only);
  per pair NLL of ``--pairs-a`` / ``--pairs-b`` (``{"prompt",
  "completion"}`` JSONL as ``scripts/export_stage_pairs.py`` writes it,
  completion already ending in EOS); top-64 KL(base || mode) on the
  HumanEval audit canonical pairs for the diagonal sums (needs
  ``--parity-source``); rho per module (needs both pair files).
* ``--null-batch-size B --null-modes M,...`` (crossed only): the api0 splits
  rescored at batch size B in those modes (the flip floor).

Step 4, stage C (opt-in)
------------------------
* ``--splits ...,c0_gate,c0_locked,c100_gate,c100_locked``: the held-out
  stage-C tasks (``nme/stage_c.py``), whatever ``--stages``.  Each split is
  one call of ``canonical_c_calls`` scored as ONE batch group in its order, so
  a row has the batch partners it has in every other producer: ``c0_*`` as
  the gates see the tasks, ``c100_*`` with the API source in the prompt;
  ``*_gate`` is dev + extra dev + probation (28 checks) and ``*_locked`` the
  locked tasks (12 checks).  Every mode scores them.  With
  ``--parity-source`` the ``base`` rows (code and checks) must equal the
  frozen stage-C rows of that ``--stage-c`` summary, otherwise
  ``ComposeParityError``.
* ``--member-margins`` (crossed LoRA blocks only): after the base mode, the
  teacher-forced log p(new) - log p(old) of the renamed members in the
  stage-C reference solutions (``nme.stage_c.member_margins``), without and
  with the API source, for ``base`` and every only mode.

Output JSON (``--out``)
-----------------------
Always (as before)::

    config: {blocks, modes, stages, max_new_tokens, batch_size,
             verifier_hash_seeds, splits, batching, model_id, ...}
    modes: {MODE: {summary_by_split: {SPLIT: summarize_repo_api_rows},
                   checks_by_split: {SPLIT: {STAGE: [passed, total]}},
                   seconds,
                   rows: [{task_id, split, stage, tests_passed, tests_total,
                           outcomes, code, active_blocks}]}}

``rows`` follow the task order: split-major in ``--splits`` order, the
``doc_guard`` rows only in its modes.  ``active_blocks`` holds stage ints
with ``--block`` and block names (``"A0"``, ``"B1"``) with crossed blocks.

Added only when a Gate-0 flag is on:

* ``config`` gains ``mechanism``, ``repetition_penalty``, ``max_seq_len``,
  ``parity_source``, ``doc_guard_modes``, ``humaneval`` (``{n, modes}`` or
  None), ``crossed`` (``{a_stage, b_stage, a_blocks, b_blocks, gen_pairs,
  nll_pairs, expect_a_digest}`` or None), ``interference`` (bool),
  ``pairs_a``/``pairs_b`` and ``null`` (``{batch_size, modes}`` or None).
  With crossed blocks each ``config.blocks`` entry is ``{name, role ("A" or
  "B"), stage, path, range, rank, function_digest, raw_digest}`` and a B
  entry adds ``a_part: {range, function_digest, matches_expected}``.
* ``modes[MODE]`` gains ``doc_guard`` (``{passed, total, pass_rate,
  by_stage, task_checks: {task_id: [passed, total]}}``, the driver's
  ``_measure_task_checks`` view) when it scored the doc_guard split, and,
  with crossed blocks, ``active_digests`` (the function digests stacked).
* ``parity``: ``{source, checks: [{where, check, status (match | mismatch |
  absent_in_source | differs | not_measured), detail?, enforced?}],
  n_mismatches, failed_at?}``.  Only ``mismatch`` stops the run; the base
  HumanEval audit against the source's frozen audit is recorded with
  ``enforced: False`` (status ``match`` or ``differs``).
* ``humaneval``: ``{config: <source coding_probe config>, n, problems:
  [task_id], modes: {MODE: <_measure_coding_probe result: passed, total,
  pass_rate, rows [{task_id, passed, error}], errors, canonical_nll,
  generation_seconds> + active_blocks}}``.
* ``interference``: ``{definition: {...}, a_stage, b_stage,
  tasks: {task_id: {split, stage}},
  pairs: {a|b: {path, n, sha256}},
  kl: {topk, problems: [task_id], base_self: <mean KL of base vs its own
  cache, ~0>} or {skipped: reason},
  rho: {BLOCK: {own_stage, other_stage, per_module: {wrapper: rho|None},
  by_type: {q_proj: median, ...}, median, n_tokens: {own, other}}} or
  {skipped: reason},
  modes: {MODE: {active_blocks, active_digests,
  heldout_api0: {task_id: {nll, tokens, truncated_from?}},
  heldout_api100: {...} (base and diagonal sums),
  pairs_a / pairs_b: [{nll, tokens}] (pair order of the file),
  kl_humaneval: {mean, n_positions, per_problem: {task_id: {kl,
  n_positions}}} (diagonal sums)}}, seconds}``.
  ``nll`` is the mean token NLL of the completion (``score_examples`` on one
  pair); ``rho`` of a B block is ``rms(Delta_B x)`` over the base model's
  inputs to that module on the A pairs divided by the same on the B pairs
  (rms over every token of the pairs; an A block uses B pairs over A pairs),
  None where the own-input response is 0.
* ``null``: ``{batch_size, splits, modes: {MODE: {summary_by_split,
  checks_by_split, seconds, rows, vs_regular?: {n_tasks, n_tasks_changed,
  abs_check_change, net_check_change}}}}`` (rows as in ``modes``); ``vs_regular`` compares each row with the same
  mode's regular-batch row (only when that mode was generated).
* ``member_margins`` (``--member-margins``, which also adds
  ``config.member_margins: true``): ``{definition, tasks: {task_id:
  function_name}, modes: {MODE: {active_blocks, active_digests, api0,
  api100}}, seconds}``; ``api0`` and ``api100`` are ``member_margins``
  results (``{positions, by_task: {ver|eid: {task_id: margin}}}``).

The block a run's ``--expect-a-digest`` adapter is among A0, A1, ... is the one
whose ``config.blocks[].function_digest`` (= ``active_digests[0]`` of its only
mode) equals ``config.crossed.expect_a_digest.function_digest``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from nme.adapter_compose import (  # noqa: E402
    function_digest,
    raw_digest,
    slice_block,
    stack_blocks,
)
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.sparse_delta import (  # noqa: E402
    SPARSE_DECODES,
    SparseAdapterState,
    SparseConfig,
    SparseDeltaBackbone,
    mask_digest_of,
)
from nme.hybrid_repo_api import (  # noqa: E402
    REPO_API_FAMILIES,
    build_repo_api_prompt,
    evaluate_repo_api_tasks,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    repo_api_check_vector,
    summarize_repo_api_rows,
    tasks_for_stages,
    with_api_context,
)
from nme.stage_c import MEMBER_RENAMES, canonical_c_calls, member_margins  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
# Same as scripts/repo_api_experiment.py (the saved adapters wrap these).
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
MECHANISMS = ("lora", "sparse")
LEGACY_MODES = "base,sum,oracle"
CROSSED_MODES = "base,only,sum"
DOC_GUARD = "doc_guard"
# Stage-C splits -> (context, call) of ``nme.stage_c.canonical_c_calls``.
C_SPLITS = {
    "c0_gate": (0, "guard"),
    "c0_locked": (0, "locked"),
    "c100_gate": (100, "guard"),
    "c100_locked": (100, "locked"),
}
# Splits batched as one group in task order (the driver's doc-guard batch and
# the canonical stage-C calls).
ONE_GROUP_SPLITS = (DOC_GUARD, *C_SPLITS)
# Splits whose prompts carry the API source.
API100_SPLITS = (DOC_GUARD, "c100_gate", "c100_locked")
ONE_GROUP = "all"
KL_TOPK = 64
PAIR_CHOICES = ("diagonal", "all", "none")


class ComposeParityError(RuntimeError):
    """This compose run does not reproduce its --parity-source run."""


_DRIVER = None


def _driver():
    """``scripts/repo_api_experiment.py``, imported on first use only (the
    default path never imports it)."""
    global _DRIVER
    if _DRIVER is None:
        scripts = str(Path(__file__).resolve().parent)
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import repo_api_experiment  # noqa: E402

        _DRIVER = repo_api_experiment
    return _DRIVER


def parse_block(spec: str) -> tuple[int, Path, tuple[int, int] | None]:
    """``STAGE=PATH`` or ``STAGE=PATH:START:END``."""
    if "=" not in spec:
        raise ValueError(f"--block {spec!r}: expected STAGE=PATH[:START:END]")
    stage_s, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return int(stage_s), Path(parts[0]), (int(parts[1]), int(parts[2]))
    return int(stage_s), Path(rest), None


def parse_modes(text: str, block_stages: set[int]) -> list[str]:
    modes = [m.strip() for m in str(text).split(",") if m.strip()]
    for mode in modes:
        if mode in ("base", "sum", "oracle"):
            continue
        if mode.startswith("only:") and mode[5:].isdigit() and int(mode[5:]) in block_stages:
            continue
        raise ValueError(f"unknown mode {mode!r} (base, sum, oracle, only:<stage with a block>)")
    return modes


def route(mode: str, task_stage: int, block_stages: list[int]) -> tuple[int, ...]:
    """Stages whose blocks are active for a task of ``task_stage``."""
    if mode == "base":
        return ()
    if mode == "sum":
        return tuple(block_stages)
    if mode == "oracle":
        return (task_stage,) if task_stage in block_stages else ()
    return (int(mode[5:]),)


SPLITS = ("dev", "extra_dev", "probation", "locked")
ALL_SPLITS = SPLITS + ONE_GROUP_SPLITS


def parse_splits(text: str) -> list[str]:
    splits = [s.strip() for s in str(text).split(",") if s.strip()]
    bad = [s for s in splits if s not in ALL_SPLITS]
    if bad or not splits:
        raise ValueError(f"--splits {text!r}: choose from {','.join(ALL_SPLITS)}")
    return splits


def split_tasks(suite: dict, extra_dev: dict, splits: list[str], stage_ids: list[int],
                doc_guard_tasks=None):
    """``[(split, task)]`` for the chosen splits and stages, split-major.

    ``doc_guard`` is the driver's own doc-guard task list (every stage, in
    the driver's order, API source in the prompt), whatever ``stage_ids``;
    a ``C_SPLITS`` split is one canonical stage-C call, also whatever they are.
    """
    out = []
    for split in splits:
        if split == "extra_dev":
            tasks = [t for s in stage_ids for t in extra_dev.get(s, [])]
        elif split == DOC_GUARD:
            if doc_guard_tasks is None:
                doc_guard_tasks = _driver()._doc_guard_tasks(suite)
            tasks = list(doc_guard_tasks)
        elif split in C_SPLITS:
            context, call = C_SPLITS[split]
            tasks = canonical_c_calls(context)[call]
        else:
            tasks = tasks_for_stages(suite[split], stage_ids)
        out.extend((split, t) for t in tasks)
    return out


def group_tasks(tasks, splits, active_of) -> dict[tuple, list]:
    """``{(split, task stage, active): tasks}`` in task order; a one-group
    split (``ONE_GROUP_SPLITS``) keeps all its tasks in one group (stage
    ``"all"``)."""
    groups: dict[tuple, list] = {}
    for i, task in enumerate(tasks):
        split = splits[i] if splits is not None else "locked"
        stage = ONE_GROUP if split in ONE_GROUP_SPLITS else int(task.stage)
        groups.setdefault((split, stage, active_of(task)), []).append(task)
    return groups


def batch_groups(mode: str, tasks, block_stages: list[int], splits=None) -> dict[tuple, list]:
    """``{(split, task stage, active stages): tasks}`` in task order."""
    return group_tasks(tasks, splits, lambda task: route(mode, int(task.stage), block_stages))


def checks_by_stage(rows: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for r in rows:
        cell = out.setdefault(str(int(r["stage"])), [0, 0])
        cell[0] += int(r["tests_passed"])
        cell[1] += int(r["tests_total"])
    return dict(sorted(out.items()))


def checks_by_split(rows: list[dict]) -> dict[str, dict[str, list[int]]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(str(r.get("split", "locked")), []).append(r)
    return {split: checks_by_stage(rs) for split, rs in out.items()}


ROW_KEEP = (
    "task_id", "split", "stage", "tests_passed", "tests_total", "outcomes", "code",
    "active_blocks",
)


# ---------------------------------------------------------------------------
# Crossed blocks: names, modes, pairs
# ---------------------------------------------------------------------------
def crossed_pairs(kind: str, n_a: int, n_b: int) -> list[tuple[int, int]]:
    """(i, j) index pairs: ``diagonal`` (i, i), ``all`` or ``none``."""
    if kind == "none":
        return []
    if kind == "diagonal":
        return [(i, i) for i in range(min(n_a, n_b))]
    if kind == "all":
        return [(i, j) for i in range(n_a) for j in range(n_b)]
    raise ValueError(f"unknown pair set {kind!r} ({', '.join(PAIR_CHOICES)})")


def sum_mode(i: int, j: int) -> str:
    return f"sum:A{int(i)}+B{int(j)}"


def crossed_active(mode: str) -> tuple[str, ...]:
    """Block names a crossed mode stacks (A before B)."""
    if mode == "base":
        return ()
    if mode.startswith("only:"):
        return (mode[5:],)
    if mode.startswith("sum:"):
        a, b = mode[4:].split("+", 1)
        return (a, b)
    raise ValueError(f"unknown crossed mode {mode!r}")


def parse_crossed_modes(
    text: str, n_a: int, n_b: int, gen_pairs: list[tuple[int, int]], *, flag: str = "--modes"
) -> list[str]:
    """``base``, ``only``, ``sum``, ``only:A<i>``, ``only:B<j>``,
    ``sum:A<i>+B<j>`` (comma-separated) -> distinct modes in order."""
    a_names = {f"A{i}" for i in range(n_a)}
    b_names = {f"B{j}" for j in range(n_b)}
    out: list[str] = []

    def add(mode: str) -> None:
        if mode not in out:
            out.append(mode)

    for tok in (t.strip() for t in str(text).split(",")):
        if not tok:
            continue
        if tok == "base":
            add("base")
        elif tok == "only":
            for name in [f"A{i}" for i in range(n_a)] + [f"B{j}" for j in range(n_b)]:
                add(f"only:{name}")
        elif tok == "sum":
            for i, j in gen_pairs:
                add(sum_mode(i, j))
        elif tok.startswith("only:") and tok[5:] in (a_names | b_names):
            add(tok)
        elif tok.startswith("sum:") and "+" in tok and (
            tok[4:].split("+", 1)[0] in a_names and tok[4:].split("+", 1)[1] in b_names
        ):
            add(tok)
        else:
            raise ValueError(
                f"{flag}: unknown mode {tok!r} (base, only, sum, only:A<i>, only:B<j>, "
                f"sum:A<i>+B<j> with {n_a} A and {n_b} B blocks)"
            )
    return out


def _range_spec(spec: str, flag: str) -> tuple[Path, tuple[int, int] | None]:
    """``PATH`` or ``PATH:START:END``."""
    _s, path, rng = parse_block(f"0={spec}")
    return path, rng


# ---------------------------------------------------------------------------
# Parity with the source run (--parity-source)
# ---------------------------------------------------------------------------
REQUIRED_SOURCE_KEYS = (
    "model_id", "repetition_penalty", "max_new_tokens", "batch_size", "verifier_hash_seeds",
)
OPTIONAL_SOURCE_KEYS = ("max_seq_len", "target_modules")


def _required_record(where: str, check: str, source_value, run_value) -> dict:
    """The driver's ``_parity_record``; a value the source never recorded is a
    mismatch here (compose cannot claim parity on it)."""
    drv = _driver()
    record = drv._parity_record(where, check, source_value, run_value)
    if source_value is drv._ABSENT:
        record["status"] = "mismatch"
        record["detail"] = ["the source summary does not record it"]
    return record


def source_config_records(source: dict, run_config: dict, coding_config: dict | None) -> list[dict]:
    """Checks of this run's generation config against ``source["config"]``."""
    drv = _driver()
    records = []
    for key in REQUIRED_SOURCE_KEYS:
        records.append(
            _required_record("config", f"config.{key}", drv._dig(source, "config", key), run_config[key])
        )
    for key in OPTIONAL_SOURCE_KEYS:
        records.append(
            drv._parity_record("config", f"config.{key}", drv._dig(source, "config", key), run_config[key])
        )
    if coding_config is not None:
        records.append(
            _required_record(
                "config", "config.coding_probe", drv._dig(source, "config", "coding_probe"), coding_config
            )
        )
    return records


def doc_guard_view(rows: list[dict], tasks) -> dict:
    """The driver's ``_measure_task_checks`` numbers for doc-guard ``rows``."""
    task_checks: dict[str, list[int]] = {}
    by_stage: dict[str, list[int]] = {}
    for task in tasks:
        checks = repo_api_check_vector(rows, [task])
        counts = [int(round(sum(checks))), int(len(checks))]
        task_checks[str(task.task_id)] = counts
        tally = by_stage.setdefault(str(int(task.stage)), [0, 0])
        tally[0] += counts[0]
        tally[1] += counts[1]
    passed = int(sum(c[0] for c in task_checks.values()))
    total = int(sum(c[1] for c in task_checks.values()))
    return {
        "passed": passed,
        "total": total,
        "pass_rate": float(passed / total) if total else float("nan"),
        "by_stage": by_stage,
        "task_checks": task_checks,
    }


def doc_guard_parity_record(source: dict, view: dict) -> dict:
    drv = _driver()
    return _required_record(
        "base", "doc_guard.frozen.api100.task_checks",
        drv._dig(source, "doc_guard", "frozen", "api100", "task_checks"), view["task_checks"],
    )


def frozen_c_rows(source: dict, split: str):
    """The source's frozen rows of one ``C_SPLITS`` split, in its order, or the
    driver's ``_ABSENT``.  The driver keeps the locked ones after the other
    stages': only the split's own tasks are taken."""
    drv = _driver()
    rows = drv._dig(source, *drv._FROZEN_CALL_ROWS[split].split("."))
    if rows is drv._ABSENT:
        return rows
    context, call = C_SPLITS[split]
    ids = {t.task_id for t in canonical_c_calls(context)[call]}
    return [r for r in rows if r["task_id"] in ids] or drv._ABSENT


def c_parity_record(source: dict, split: str, rows: list[dict]) -> dict:
    """The base rows of a stage-C split against the source's frozen ones."""
    drv = _driver()

    def view(rs):
        return [[r["task_id"], r["code"], int(r["tests_passed"]), int(r["tests_total"])] for r in rs]

    return _required_record(
        "base", f"{split}: {drv._FROZEN_CALL_ROWS[split]}[task_id, code, tests_passed, tests_total]",
        drv._lift(view, frozen_c_rows(source, split)), view(r for r in rows if r["split"] == split),
    )


def humaneval_parity_record(source: dict, probe: dict, n: int) -> dict:
    """Report-only: the base audit against the source's frozen audit."""
    drv = _driver()
    src = drv._dig(source, "coding_probe", "frozen", "audit")
    check = "coding_probe.frozen.audit[passed, rows, canonical_nll]"
    src_size = drv._dig(source, "config", "coding_probe", "audit_size")
    if src is drv._ABSENT or src_size is drv._ABSENT or int(src_size) != int(n):
        return {
            "where": "base", "check": check, "status": "not_measured", "enforced": False,
            "detail": [f"--humaneval-audit {n} is not the source's whole audit subset"],
        }
    record = drv._parity_record("base", check, drv._probe_view(src), drv._probe_view(probe))
    record["enforced"] = False
    if record["status"] == "mismatch":
        record["status"] = "differs"
    return record


def apply_parity(result: dict, out_path: Path, source_path, where: str, records: list[dict]) -> None:
    """Record the checks, save the JSON and raise on any ``mismatch``."""
    block = result.setdefault("parity", {"source": str(source_path), "checks": []})
    block["checks"].extend(records)
    block["n_mismatches"] = int(sum(1 for r in block["checks"] if r["status"] == "mismatch"))
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(
        f"  parity ({where}) vs {source_path}: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
        flush=True,
    )
    bad = [r for r in records if r["status"] == "mismatch"]
    if bad:
        block["failed_at"] = str(where)
    _write(out_path, result)
    if bad:
        lines = [f"{r['check']}: " + "; ".join(r.get("detail") or []) for r in bad]
        raise ComposeParityError(
            f"--parity-source {source_path}: this compose run does not reproduce its source "
            f"run at {where}:\n  " + "\n  ".join(lines)
        )


def coding_namespace(source: dict, coding_probe_path=None) -> SimpleNamespace:
    """Driver-style args for ``_coding_probe_ctx`` / ``_measure_coding_probe``
    rebuilt from the source run's config."""
    cfg = (source.get("config") or {}).get("coding_probe")
    if not isinstance(cfg, dict):
        raise ValueError("--parity-source records no config.coding_probe (run without --coding-probe)")
    seeds = (source.get("config") or {}).get("verifier_hash_seeds") or []
    return SimpleNamespace(
        coding_probe=int(cfg["gate_size"]),
        coding_probe_audit=int(cfg["audit_size"]),
        coding_probe_path=coding_probe_path,
        coding_probe_tolerance=float(cfg["tolerance"]),
        coding_probe_max_new_tokens=int(cfg["max_new_tokens"]),
        coding_probe_batch_size=int(cfg["batch_size"]),
        coding_probe_timeout=float(cfg["timeout"]),
        verifier_hash_seeds=",".join(str(int(s)) for s in seeds),
    )


# ---------------------------------------------------------------------------
# Scoring: generation rows, cached by active function digests
# ---------------------------------------------------------------------------
class Scorer:
    """Loads stacked blocks into the backbone and scores tasks.

    ``legacy`` keeps the pre-Gate-0 call sequence exactly (a state stacked and
    loaded per batch group, named ``"{mode}:{active}"``, no cache).  Otherwise
    the loaded stack is reused while the active blocks do not change and rows
    are cached by ``(split, task_id, active function digests, batch size)``.
    """

    def __init__(self, backbone, blocks: dict, template, verifier, args, *, legacy: bool,
                 sparse: bool = False):
        self.backbone = backbone
        # --mechanism sparse: blocks are SparseAdapterStates (raw digests, slot stacking).
        self.sparse = bool(sparse)
        self.blocks = blocks
        self.template = template
        self.verifier = verifier
        self.max_new_tokens = int(args.max_new_tokens)
        self.batch_size = int(args.batch_size)
        self.max_seq_len = int(args.max_seq_len)
        self.legacy = bool(legacy)
        digest = sparse_digest if self.sparse else function_digest
        self.digests = (
            {} if legacy else {name: digest(state) for name, state in blocks.items()}
        )
        self.cache: dict | None = None if legacy else {}
        self.nll_cache: dict = {}
        self._loaded: tuple | None = None

    def active_digests(self, active) -> tuple[str, ...]:
        return tuple(self.digests[b] for b in active)

    def load(self, active: tuple, name: str) -> None:
        if not self.legacy and self._loaded == tuple(active):
            return
        stack = stack_sparse if self.sparse else stack_blocks
        state = stack([self.blocks[b] for b in active], template=self.template, name=name)
        self.backbone.load_adapter_state(state, activate_name=name)
        self._loaded = tuple(active)

    def _state_name(self, mode: str, active) -> str:
        return f"{mode}:{active}" if self.legacy else "compose"

    def score_rows(self, mode: str, pairs, active_of, *, batch_size: int | None = None) -> list[dict]:
        """Generate + verify ``pairs`` (``[(split, task)]``) -> rows in pair order."""
        bs = self.batch_size if batch_size is None else int(batch_size)
        tasks = [t for _s, t in pairs]
        splits = [s for s, _t in pairs]
        groups = group_tasks(tasks, splits, active_of)
        one_group = {}
        for split, _stage, active in groups:
            if split in ONE_GROUP_SPLITS and one_group.setdefault(split, active) != active:
                raise ValueError(f"mode {mode!r} splits the {split} batch (one group only)")
        rows_by_key: dict[tuple[str, str], dict] = {}
        for (split, _stage, active), group in groups.items():
            keys = (
                [(split, t.task_id, self.active_digests(active), bs) for t in group]
                if self.cache is not None else []
            )
            if self.cache is not None and all(k in self.cache for k in keys):
                rows = [copy.deepcopy(self.cache[k]) for k in keys]
            else:
                name = self._state_name(mode, active)
                if self.legacy:
                    state = stack_blocks([self.blocks[s] for s in active], template=self.template, name=name)
                    self.backbone.load_adapter_state(state, activate_name=name)
                else:
                    self.load(active, name)
                rows, _gen_s, _peak = evaluate_repo_api_tasks(
                    self.backbone, group, self.verifier,
                    max_new_tokens=self.max_new_tokens, batch_size=bs,
                )
                if self.cache is not None:
                    for k, r in zip(keys, rows):
                        self.cache[k] = copy.deepcopy(r)
            for r in rows:
                r["active_blocks"] = list(active)
                r["split"] = split
                rows_by_key[(split, r["task_id"])] = r
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return [rows_by_key[(s, t.task_id)] for s, t in pairs]

    # -- teacher-forced -----------------------------------------------------
    def nll(self, kind: str, item: str, pair: tuple[str, str], active: tuple) -> dict:
        """Mean token NLL of one (prompt, completion) under ``active`` (cached
        by the active function digests)."""
        key = (kind, item, self.active_digests(active))
        if key not in self.nll_cache:
            self.load(active, self._state_name("nll", active))
            res = self.backbone.score_examples([pair], batch_size=1, max_length=self.max_seq_len)
            entry = {"nll": float(res["loss"]), "tokens": int(res["tokens"])}
            full = len(self.backbone.tokenizer(pair[1], add_special_tokens=False).input_ids)
            if entry["tokens"] < full:
                # tokenize_pair cut the completion to fit max_seq_len.
                entry["truncated_from"] = int(full)
            self.nll_cache[key] = entry
        return dict(self.nll_cache[key])


def mode_result(rows: list[dict], splits: list[str], seconds: float) -> dict:
    return {
        # Per split: never mix dev and locked numbers in one summary.
        "summary_by_split": {
            split: summarize_repo_api_rows([r for r in rows if r["split"] == split])
            for split in splits
        },
        "checks_by_split": checks_by_split(rows),
        "seconds": float(seconds),
        "rows": [{k: r.get(k) for k in ROW_KEEP} for r in rows],
    }


def _print_mode(mode: str, entry: dict) -> None:
    by = " | ".join(
        f"{split} " + " ".join(f"s{s} {p}/{t}" for s, (p, t) in cells.items())
        for split, cells in entry["checks_by_split"].items()
    )
    print(f"{mode:<10} {by}", flush=True)


def _write(out: Path, result: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Interference (teacher-forced, crossed blocks)
# ---------------------------------------------------------------------------
def reference_pair(backbone, task, *, api100: bool = False) -> tuple[str, str]:
    """(exact eval prompt, fenced reference + EOS) of a held-out task."""
    t = with_api_context(task) if api100 else task
    eos = getattr(getattr(backbone, "tokenizer", None), "eos_token", None) or ""
    completion = "```python\n" + str(task.reference_code).strip() + "\n```" + eos
    return build_repo_api_prompt(backbone, t), completion


def read_pairs_jsonl(path: Path) -> list[tuple[str, str]]:
    """``{"prompt", "completion"}`` lines (scripts/export_stage_pairs.py;
    the completion already ends in the tokenizer's EOS, as ``_episode_pair``
    builds it, so nothing is appended here)."""
    pairs: list[tuple[str, str]] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "prompt" not in row or "completion" not in row:
            raise ValueError(f"{path}:{lineno}: expected a {{\"prompt\", \"completion\"}} object")
        pairs.append((str(row["prompt"]), str(row["completion"])))
    if not pairs:
        raise ValueError(f"{path}: no pairs")
    return pairs


def module_type(key: str) -> str:
    return str(key).rsplit(".", 1)[-1]


class ResponseMeter:
    """Sum over tokens of ``||Delta x||^2`` per (side, block, wrapper) on the
    inputs the frozen model feeds each LoRA wrapper (forward hooks).

    LoRA: ``||scale B A x||^2 = h^T G h`` with ``h = A x`` and
    ``G = scale^2 B^T B``, so no ``(tokens, out)`` product is formed.
    """

    def __init__(self, backbone, blocks: dict):
        self.backbone = backbone
        self.names = list(blocks)
        self.sums: dict[str, dict] = {}
        self.tokens: dict[str, int] = {}
        self.terms: dict[str, tuple] = {}
        for key, wrapper in backbone.wrappers.items():
            device = wrapper.lora_A.device
            a_rows, parts, start = [], [], 0
            for name in self.names:
                state = blocks[name]
                a, b = state.layers[key]
                k = int(a.shape[0])
                scale = float(state.alpha) / float(state.rank) if int(state.rank) > 0 else 0.0
                gram = (b.double().t() @ b.double()) * (scale * scale)
                a_rows.append(a.float())
                parts.append((name, start, start + k, gram.float().to(device)))
                start += k
            self.terms[key] = (torch.cat(a_rows, dim=0).to(device), parts)

    def _hook(self, side: str, key: str):
        sums = self.sums[side]

        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            x = x.reshape(-1, int(x.shape[-1]))
            a_all, parts = self.terms[key]
            h = x @ a_all.t()
            # Accumulated on the device (fp64), read once in ``measure``.
            for name, s, e, gram in parts:
                hs = h[:, s:e]
                sums[name][key] = sums[name][key] + ((hs @ gram) * hs).sum().double()
        return hook

    def measure(self, side: str, pairs: list[tuple[str, str]], max_length: int) -> None:
        self.sums[side] = {name: {key: 0.0 for key in self.backbone.wrappers} for name in self.names}
        self.tokens[side] = 0
        handles = [
            w.register_forward_hook(self._hook(side, k)) for k, w in self.backbone.wrappers.items()
        ]
        try:
            self.backbone.model.eval()
            with torch.no_grad():
                for pair in pairs:
                    batch = self.backbone.collate_pairs([pair], max_length=max_length)
                    self.tokens[side] += int(batch["attention_mask"].sum().item())
                    self.backbone.model(
                        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    )
        finally:
            for handle in handles:
                handle.remove()
        for per_key in self.sums[side].values():
            for key, value in per_key.items():
                per_key[key] = float(value)

    def rms(self, side: str, name: str, key: str) -> float:
        return (self.sums[side][name][key] / max(1, self.tokens[side])) ** 0.5


class SparseResponseMeter(ResponseMeter):
    """``ResponseMeter`` for sparse blocks (same hooks, sides and tokens).

    Per hook call, each block's merged slots of the wrapper become a dense
    fp32 delta ``dW`` (unique indices: ``index_copy_`` is exact), and
    ``||dW x||^2`` is summed in fp64 over token chunks of ``x @ dW^T``
    (at most ``chunk_mb`` of fp32 output per chunk).
    """

    def __init__(self, backbone, blocks: dict, *, chunk_mb: float = 64.0):
        self.backbone = backbone
        self.names = list(blocks)
        self.sums: dict[str, dict] = {}
        self.tokens: dict[str, int] = {}
        self.terms: dict[str, tuple] = {}
        self.chunk_bytes = max(1, int(float(chunk_mb) * 2**20))
        for key, wrapper in backbone.wrappers.items():
            device = wrapper.device
            out_f, in_f = int(wrapper.out_features), int(wrapper.in_features)
            parts = []
            for name in self.names:
                live = [s for s in blocks[name].slots if s is not None]
                if live:
                    idx = torch.cat([s.idx[key].to(torch.int64) for s in live])
                    vals = torch.cat([s.values[key].float() for s in live])
                else:
                    idx = torch.empty(0, dtype=torch.int64)
                    vals = torch.empty(0, dtype=torch.float32)
                parts.append((name, idx.to(device), vals.to(device)))
            self.terms[key] = (out_f, in_f, parts)

    def _hook(self, side: str, key: str):
        sums = self.sums[side]

        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            x = x.reshape(-1, int(x.shape[-1]))
            out_f, in_f, parts = self.terms[key]
            step = max(1, self.chunk_bytes // (4 * out_f))
            for name, idx, vals in parts:
                if idx.numel() == 0:
                    continue
                dw = torch.zeros(out_f * in_f, dtype=torch.float32, device=x.device)
                dw.index_copy_(0, idx.to(x.device), vals.to(x.device))
                dw_t = dw.view(out_f, in_f).t()
                total = sums[name][key]
                for i in range(0, int(x.shape[0]), step):
                    total = total + (x[i:i + step] @ dw_t).double().pow(2).sum()
                sums[name][key] = total
        return hook


# ---------------------------------------------------------------------------
# --mechanism sparse: slot blocks
# ---------------------------------------------------------------------------
def load_sparse_file(path: Path) -> SparseAdapterState:
    """A ``sparse_delta`` adapter file (a LoRA file is refused)."""
    state = SparseDeltaBackbone.load_adapter_file(path)
    if not isinstance(state, SparseAdapterState):
        raise ValueError(
            f"{path}: --mechanism sparse needs a sparse_delta adapter file, got a LoRA adapter"
        )
    return state


def sparse_slice(state: SparseAdapterState, start: int, end: int, *, name: str) -> SparseAdapterState:
    """Slots ``[start, end)`` of ``state`` as their own state (CPU clones)."""
    start, end = int(start), int(end)
    if not 0 <= start < end <= int(state.rank):
        raise ValueError(f"slot range [{start}, {end}) outside rank {state.rank}")
    return SparseAdapterState(
        slots=[None if s is None else s.clone() for s in state.slots[start:end]],
        shapes=dict(state.shapes), step=int(state.step), name=str(name),
        metadata={"source": state.name, "block": [start, end]},
    )


def sparse_digest(state: SparseAdapterState) -> str:
    """sha256 of the slots as stored (per slot and key: indices and fp32
    values); a sparse block's function and raw digest."""
    h = hashlib.sha256(b"sparse-raw-v1")
    h.update(f"|rank={int(state.rank)}|".encode())
    for i, slot in enumerate(state.slots):
        if slot is None:
            h.update(f"|slot{i}:empty|".encode())
            continue
        for key in sorted(slot.idx):
            idx = slot.idx[key].detach().to("cpu", torch.int32).contiguous()
            vals = slot.values[key].detach().to("cpu", torch.float32).contiguous()
            h.update(f"|slot{i}|{key}|{int(idx.numel())}|".encode())
            h.update(idx.numpy().tobytes())
            h.update(vals.numpy().tobytes())
    return h.hexdigest()


def sparse_support_digest(state: SparseAdapterState) -> str:
    """Mask digest of the union of the state's slots (indices only)."""
    live = [s for s in state.slots if s is not None]
    union = {}
    for key in state.shapes:
        parts = [s.idx[key].to(torch.int64) for s in live]
        idx = torch.sort(torch.cat(parts)).values if parts else torch.empty(0, dtype=torch.int64)
        union[key] = idx.to(torch.int32)
    return mask_digest_of(union)


def stack_sparse(blocks, *, template: SparseAdapterState, name: str = "composed") -> SparseAdapterState:
    """The blocks' slots concatenated in block order (no blocks: one empty
    slot, the frozen base); raises ValueError unless they are disjoint."""
    blocks = list(blocks)
    for blk in blocks:
        if dict(blk.shapes) != dict(template.shapes):
            raise ValueError(f"block {blk.name!r} has different shapes")
    slots = [s for blk in blocks for s in blk.slots] or [None]
    state = SparseAdapterState(slots=slots, shapes=dict(template.shapes), step=0, name=str(name))
    state.check_disjoint()
    return state


def sparse_block_source(path: Path, decode: str, delta_dtype: str) -> dict:
    """The run that saved a sparse block file (``summary.json`` next to it or
    one directory up) must have used this decode kernel and delta dtype."""
    path = Path(path)
    for cand in (path.parent / "summary.json", path.parent.parent / "summary.json"):
        if cand.is_file():
            break
    else:
        return {"path": str(path), "summary": None, "status": "no_source_summary"}
    cfg = (json.loads(cand.read_text(encoding="utf-8")) or {}).get("config") or {}
    if cfg.get("mechanism") != "sparse":
        raise ValueError(
            f"{path}: its run summary {cand} is not a --mechanism sparse run "
            f"(config.mechanism={cfg.get('mechanism')!r})"
        )
    src_decode = cfg.get("sparse_decode")
    src_dtype = (cfg.get("sparse") or {}).get("delta_dtype")
    if src_decode != decode:
        raise ValueError(
            f"--sparse-decode {decode}: {path} comes from a run with sparse_decode "
            f"{src_decode!r} ({cand}); compose must use the kernel the blocks were trained with"
        )
    if src_dtype is not None and src_dtype != delta_dtype:
        raise ValueError(
            f"{path}: its run used sparse delta_dtype {src_dtype!r}, compose uses {delta_dtype!r} ({cand})"
        )
    return {"path": str(path), "summary": str(cand), "status": "match",
            "sparse_decode": src_decode, "delta_dtype": src_dtype}


def load_sparse_blocks(args, a_spec, b_spec, sparse_cfg: SparseConfig):
    """Crossed sparse blocks -> ``(blocks, block_info, expected, sparse_info)``.

    Raises ValueError: a LoRA file; an unranged block of more than one slot;
    a B block without an A part; ``--expect-a-digest`` mismatch (raw digest);
    A blocks with different supports; a B file whose A part has another
    support than the A blocks; an (A_i, B_j) pair that overlaps.
    """
    expected = None
    if args.expect_a_digest is not None:
        e_path, e_rng = _range_spec(args.expect_a_digest, "--expect-a-digest")
        e_raw = load_sparse_file(e_path)
        e_state = sparse_slice(e_raw, *(e_rng or (0, int(e_raw.rank))), name="expected")
        expected = {"path": str(e_path), "range": list(e_rng) if e_rng else None,
                    "function_digest": sparse_digest(e_state)}
    blocks: dict = {}
    block_info: list[dict] = []
    sources: list[dict] = []
    for role, spec in (("A", a_spec), ("B", b_spec)):
        flag = "--a-block" if role == "A" else "--b-block"
        for idx, (stage, path, rng) in enumerate(spec):
            name = f"{role}{idx}"
            raw = load_sparse_file(path)
            if rng is None and int(raw.rank) > 1:
                raise ValueError(
                    f"{flag} {stage}={path} has {raw.rank} slots: give the block's :START:END "
                    "(a sparse stage block is one slot)"
                )
            lo, hi = rng if rng is not None else (0, int(raw.rank))
            state = sparse_slice(raw, lo, hi, name=f"{name}:{Path(path).name}[{lo}:{hi}]")
            digest = sparse_digest(state)
            info = {
                "name": name, "role": role, "stage": int(stage), "path": str(path),
                "range": list(rng) if rng else None, "rank": int(state.rank),
                "function_digest": digest, "raw_digest": digest,
                "support_digest": sparse_support_digest(state),
            }
            if role == "B":
                if lo <= 0:
                    raise ValueError(f"--b-block {path}: no A part ([0, {lo}) is empty)")
                a_part = sparse_slice(raw, 0, lo, name=f"{name}:A-part")
                part = {"range": [0, int(lo)], "function_digest": sparse_digest(a_part),
                        "support_digest": sparse_support_digest(a_part), "matches_expected": None}
                if expected is not None:
                    part["matches_expected"] = part["function_digest"] == expected["function_digest"]
                    if not part["matches_expected"]:
                        raise ValueError(
                            f"--expect-a-digest: the A part [0, {lo}) of {path} is not "
                            f"{expected['path']} (raw sparse digest {part['function_digest'][:12]} "
                            f"!= {expected['function_digest'][:12]})"
                        )
                info["a_part"] = part
            sources.append({"name": name, **sparse_block_source(path, sparse_cfg.decode,
                                                                sparse_cfg.delta_dtype)})
            blocks[name] = state
            block_info.append(info)
    names = list(blocks)
    for name in names[1:]:
        if dict(blocks[name].shapes) != dict(blocks[names[0]].shapes):
            raise ValueError(f"block {name} has different shapes from {names[0]}")
    a_infos = [b for b in block_info if b["role"] == "A"]
    b_infos = [b for b in block_info if b["role"] == "B"]
    a_supports = sorted({b["support_digest"] for b in a_infos})
    if len(a_supports) > 1:
        raise ValueError(
            "--mechanism sparse: the A blocks have different supports "
            f"({', '.join(b['name'] + '=' + b['support_digest'] for b in a_infos)}); every A_i "
            "must come from one stage-A selection"
        )
    for a in a_infos:
        for b in b_infos:
            if b["a_part"]["support_digest"] != a["support_digest"]:
                raise ValueError(
                    f"sparse pair ({a['name']}, {b['name']}): {a['name']}'s support "
                    f"{a['support_digest']} is not the set {b['name']} was kept off "
                    f"(the A part {b['a_part']['range']} of {b['path']} has support "
                    f"{b['a_part']['support_digest']})"
                )
            try:
                stack_sparse([blocks[a["name"]], blocks[b["name"]]], template=blocks[names[0]],
                             name=f"check:{a['name']}+{b['name']}")
            except ValueError as exc:
                raise ValueError(f"sparse pair ({a['name']}, {b['name']}) is not disjoint: {exc}") from None
    sparse_info = {
        "decode": str(sparse_cfg.decode),
        "sparse_config": sparse_cfg.to_dict(),
        "a_support_digest": a_supports[0] if a_supports else None,
        "pairs_checked": int(len(a_infos) * len(b_infos)),
        "block_sources": sources,
    }
    return blocks, block_info, expected, sparse_info


def _median(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(statistics.median(vals)) if vals else None


def rho_report(
    backbone, scorer: Scorer, a_names: list[str], b_names: list[str],
    pairs_a: list, pairs_b: list, max_length: int,
) -> dict:
    """rho of every block: response on the other stage's inputs over the
    response on its own stage's inputs, per wrapper (base activations)."""
    scorer.load((), scorer._state_name("rho", ()))
    names = list(a_names) + list(b_names)
    meter_cls = SparseResponseMeter if getattr(scorer, "sparse", False) else ResponseMeter
    meter = meter_cls(backbone, {n: scorer.blocks[n] for n in names})
    meter.measure("A", pairs_a, max_length)
    meter.measure("B", pairs_b, max_length)
    out = {}
    for name in names:
        own, other = ("A", "B") if name in a_names else ("B", "A")
        per_module: dict[str, float | None] = {}
        for key in backbone.wrappers:
            denom = meter.rms(own, name, key)
            per_module[key] = float(meter.rms(other, name, key) / denom) if denom > 0 else None
        by_type: dict[str, list] = {}
        for key, value in per_module.items():
            by_type.setdefault(module_type(key), []).append(value)
        out[name] = {
            "own_stage": own,
            "other_stage": other,
            "per_module": per_module,
            "by_type": {t: _median(v) for t, v in sorted(by_type.items())},
            "median": _median(per_module.values()),
            "n_tokens": {"own": int(meter.tokens[own]), "other": int(meter.tokens[other])},
        }
    return out


def kl_entries(backbone, problems, *, topk: int, max_length: int):
    """Base-teacher top-k cache on the canonical pairs (base must be loaded)."""
    from nme.coding_probe import canonical_pair

    pairs = [canonical_pair(backbone, p) for p in problems]
    cache, summary = backbone._build_distill_cache(
        pairs, topk=int(topk), positions="completion", max_length=int(max_length)
    )
    if len(cache) != len(problems):
        raise RuntimeError("a HumanEval canonical pair has no completion position")
    return cache, summary


def kl_vs_cache(backbone, problems, cache) -> dict:
    """Per-position KL(base || loaded adapter), per problem and pooled."""
    per_problem = {}
    total, n_total = 0.0, 0
    for problem, entry in zip(problems, cache):
        res = backbone._score_distill_cache([entry])
        n = int(res["n_positions"])
        kl = float(res["completion"])
        per_problem[str(problem.task_id)] = {"kl": kl, "n_positions": n}
        total += kl * n
        n_total += n
    return {
        "mean": float(total / n_total) if n_total else None,
        "n_positions": int(n_total),
        "per_problem": per_problem,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--block", action="append", default=[])
    parser.add_argument("--modes", default=None,
                        help=f"default {LEGACY_MODES} (--block) or {CROSSED_MODES} (crossed)")
    parser.add_argument("--stages", default="", help="stages to score (default: all)")
    parser.add_argument(
        "--splits", default="locked",
        help="comma-separated task splits: dev, extra_dev (the --extended-dev tasks), "
        "probation, locked, doc_guard (the driver's doc-guard tasks, API source in "
        "the prompt, one batch group), c0_gate, c0_locked, c100_gate, c100_locked (the "
        "held-out stage-C tasks without / with the API source, one batch group each) "
        "(default: locked)",
    )
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--verifier-hash-seeds", default="0,1,2")
    parser.add_argument("--out", type=Path, required=True)
    # Step 3 Gate 0 (all opt-in; see the module docstring).
    parser.add_argument("--mechanism", choices=MECHANISMS, default="lora",
                        help="lora (default) or sparse (crossed sparse_delta blocks; needs "
                        "--adapter-rank 1 and --sparse-decode)")
    parser.add_argument("--sparse-decode", choices=SPARSE_DECODES, default=None,
                        help="sparse: the gather kernel (the one the blocks' runs used)")
    parser.add_argument("--repetition-penalty", type=float, default=None,
                        help="passed to every generate call (default: the model's own)")
    parser.add_argument("--parity-source", type=Path, default=None,
                        help="driver summary.json this compose must reproduce (config, "
                        "base doc_guard api100 task checks)")
    parser.add_argument("--doc-guard-modes", default=None,
                        help="modes that score the doc_guard split (default: base,sum)")
    parser.add_argument("--humaneval-audit", type=int, default=0,
                        help="score the first N problems of the source run's HumanEval "
                        "audit subset (needs --parity-source; 0 = off)")
    parser.add_argument("--humaneval-modes", default=None,
                        help="modes that run the HumanEval audit (default: base,sum)")
    parser.add_argument("--coding-probe-path", type=Path, default=None,
                        help="HumanEval file (default: the driver's)")
    parser.add_argument("--a-block", action="append", default=[],
                        help="STAGE=PATH[:START:END], repeated: A0, A1, ... (crossed)")
    parser.add_argument("--b-block", action="append", default=[],
                        help="STAGE=PATH:START:END, repeated: B0, B1, ... (crossed); "
                        "[0, START) of the file is the A block it was trained next to")
    parser.add_argument("--gen-pairs", choices=PAIR_CHOICES, default=None,
                        help="sums generated by the 'sum' mode shorthand (default diagonal)")
    parser.add_argument("--nll-pairs", choices=PAIR_CHOICES, default=None,
                        help="sums scored by --interference (default all)")
    parser.add_argument("--expect-a-digest", default=None,
                        help="PATH[:START:END]: every B file's A part must have its LoRA "
                        "function digest")
    parser.add_argument("--interference", action="store_true",
                        help="teacher-forced NLL / KL / rho (crossed blocks)")
    parser.add_argument("--pairs-a", type=Path, default=None,
                        help="stage-A sleep pairs JSONL (scripts/export_stage_pairs.py)")
    parser.add_argument("--pairs-b", type=Path, default=None,
                        help="stage-B sleep pairs JSONL (scripts/export_stage_pairs.py)")
    parser.add_argument("--null-batch-size", type=int, default=0,
                        help="rescore the api0 splits at this batch size (0 = off)")
    parser.add_argument("--null-modes", default=None,
                        help="modes of the --null-batch-size rows, e.g. only:A0,only:B0")
    # Step 4, stage C (opt-in).
    parser.add_argument("--member-margins", action="store_true",
                        help="teacher-forced new-over-old member-name margins in the stage-C "
                        "references, base and every only mode (crossed LoRA blocks)")
    return parser


def _gate0_requested(args) -> bool:
    return bool(
        args.repetition_penalty is not None
        or args.parity_source is not None
        or args.doc_guard_modes is not None
        or int(args.humaneval_audit or 0) > 0
        or args.humaneval_modes is not None
        or args.coding_probe_path is not None
        or args.a_block or args.b_block
        or args.gen_pairs is not None or args.nll_pairs is not None
        or args.expect_a_digest is not None
        or args.interference or args.pairs_a is not None or args.pairs_b is not None
        or int(args.null_batch_size or 0) > 0 or args.null_modes is not None
        or args.member_margins
    )


def _subset_modes(text, default_tokens, parse, modes: list[str], flag: str) -> list[str]:
    """Parse a mode subset; the default keeps only the default modes that run."""
    if text is None:
        wanted = parse(default_tokens)
        return [m for m in wanted if m in modes]
    try:
        wanted = parse(text)
    except ValueError as exc:
        raise ValueError(f"{flag}: {exc}") from None
    missing = [m for m in wanted if m not in modes]
    if missing:
        raise ValueError(f"{flag}: {missing} not in --modes {modes}")
    return wanted


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sparse = args.mechanism == "sparse"
    if args.sparse_decode is not None and not sparse:
        parser.error("--sparse-decode needs --mechanism sparse")
    if sparse:
        problems = []
        if args.block or not (args.a_block or args.b_block):
            problems.append("--mechanism sparse needs --a-block/--b-block (crossed sparse blocks), "
                            "not --block")
        if int(args.adapter_rank) != 1:
            problems.append(f"--mechanism sparse needs --adapter-rank 1 (one slot per stage block), "
                            f"got {args.adapter_rank}")
        if args.sparse_decode is None:
            problems.append("--mechanism sparse needs --sparse-decode {csr,segment,ell} (the kernel "
                            "of the runs that trained the blocks)")
        if args.member_margins:
            problems.append("--member-margins scores LoRA blocks only")
        if problems:
            parser.error("; ".join(problems))
    crossed = bool(args.a_block or args.b_block)
    if crossed and args.block:
        parser.error("--block and --a-block/--b-block are exclusive")
    if not crossed and not args.block:
        parser.error("the following arguments are required: --block")

    try:
        if not crossed:
            blocks_spec = [parse_block(s) for s in args.block]
            stages_with_blocks = [s for s, _p, _r in blocks_spec]
            if len(set(stages_with_blocks)) != len(stages_with_blocks):
                raise ValueError("one --block per stage")
            modes = parse_modes(LEGACY_MODES if args.modes is None else args.modes,
                                set(stages_with_blocks))
            parse_some = lambda text: parse_modes(text, set(stages_with_blocks))  # noqa: E731
            for flag in ("gen_pairs", "nll_pairs", "expect_a_digest", "pairs_a", "pairs_b",
                         "null_modes"):
                if getattr(args, flag) is not None:
                    raise ValueError(f"--{flag.replace('_', '-')} needs --a-block/--b-block")
            if args.interference or int(args.null_batch_size or 0) > 0:
                raise ValueError("--interference and --null-batch-size need --a-block/--b-block")
            if args.member_margins:
                raise ValueError("--member-margins needs --a-block/--b-block")
        else:
            a_spec = [parse_block(s) for s in args.a_block]
            b_spec = [parse_block(s) for s in args.b_block]
            a_stages = {s for s, _p, _r in a_spec}
            b_stages = {s for s, _p, _r in b_spec}
            if len(a_stages) > 1 or len(b_stages) > 1:
                raise ValueError("every --a-block (and every --b-block) names the same stage")
            a_stage = next(iter(a_stages)) if a_stages else None
            b_stage = next(iter(b_stages)) if b_stages else None
            if a_stage is not None and a_stage == b_stage:
                raise ValueError("--a-block and --b-block name different stages")
            for _s, path, rng in b_spec:
                if rng is None:
                    raise ValueError(f"--b-block {path}: give the B block's range PATH:START:END")
            gen_kind = args.gen_pairs or "diagonal"
            nll_kind = args.nll_pairs or "all"
            gen_pairs = crossed_pairs(gen_kind, len(a_spec), len(b_spec))
            nll_pairs = crossed_pairs(nll_kind, len(a_spec), len(b_spec))
            diag_pairs = crossed_pairs("diagonal", len(a_spec), len(b_spec))
            parse_some = lambda text, flag="--modes": parse_crossed_modes(  # noqa: E731
                text, len(a_spec), len(b_spec), gen_pairs, flag=flag
            )
            modes = parse_some(CROSSED_MODES if args.modes is None else args.modes)
            if "base" in modes:
                modes = ["base"] + [m for m in modes if m != "base"]
            if not modes:
                raise ValueError("--modes selects nothing")
            if args.expect_a_digest is not None and not b_spec:
                raise ValueError("--expect-a-digest needs --b-block")
            if (args.pairs_a is not None or args.pairs_b is not None) and not args.interference:
                raise ValueError("--pairs-a/--pairs-b need --interference")
            if int(args.null_batch_size or 0) < 0:
                raise ValueError("--null-batch-size must be >= 0")
            if (int(args.null_batch_size or 0) > 0) != (args.null_modes is not None):
                raise ValueError("--null-batch-size and --null-modes go together")
        if args.repetition_penalty is not None and not float(args.repetition_penalty) > 0:
            raise ValueError("--repetition-penalty must be > 0")
        splits = parse_splits(args.splits)
        doc_on = DOC_GUARD in splits
        c_splits = [s for s in splits if s in C_SPLITS]
        if args.doc_guard_modes is not None and not doc_on:
            raise ValueError("--doc-guard-modes needs --splits ...,doc_guard")
        doc_modes = (
            _subset_modes(args.doc_guard_modes, "base,sum", parse_some, modes, "--doc-guard-modes")
            if doc_on else []
        )
        if "oracle" in doc_modes:
            raise ValueError("oracle on doc_guard would split its one batch group by stage")
        if doc_on and args.stages and sorted(
            int(s) for s in args.stages.split(",") if s.strip()
        ) != list(range(len(REPO_API_FAMILIES))):
            raise ValueError("doc_guard is the driver's one group over every stage; drop --stages")
        n_audit = int(args.humaneval_audit or 0)
        if n_audit < 0:
            raise ValueError("--humaneval-audit must be >= 0")
        if args.humaneval_modes is not None and n_audit <= 0:
            raise ValueError("--humaneval-modes needs --humaneval-audit N")
        he_modes = (
            _subset_modes(args.humaneval_modes, "base,sum", parse_some, modes, "--humaneval-modes")
            if n_audit > 0 else []
        )
        if "oracle" in he_modes:
            raise ValueError("--humaneval-modes: oracle has no stage for a HumanEval prompt")
        if n_audit > 0 and args.parity_source is None:
            raise ValueError("--humaneval-audit needs --parity-source (its audit subset and settings)")
        if crossed:
            null_modes = (
                parse_some(args.null_modes, "--null-modes") if args.null_modes is not None else []
            )
            api0_splits = [s for s in splits if s not in API100_SPLITS]
            if null_modes and not api0_splits:
                raise ValueError("--null-batch-size rescoring needs an api0 split in --splits")
            if args.interference and diag_pairs and args.parity_source is None:
                raise ValueError(
                    "--interference KL on the HumanEval audit needs --parity-source"
                )
        paths = [p for _s, p, _r in (blocks_spec if not crossed else a_spec + b_spec)]
        extra_paths = [args.parity_source, args.pairs_a, args.pairs_b]
        if args.expect_a_digest is not None:
            extra_paths.append(_range_spec(args.expect_a_digest, "--expect-a-digest")[0])
        for path in paths + [p for p in extra_paths if p is not None]:
            if not Path(path).is_file():
                raise ValueError(f"file not found: {path}")
    except ValueError as exc:
        parser.error(str(exc))
    gate0 = _gate0_requested(args) or doc_on or bool(c_splits)
    stage_ids = (
        [int(s) for s in args.stages.split(",") if s.strip()]
        if args.stages else list(range(len(REPO_API_FAMILIES)))
    )
    hash_seeds = [int(s) for s in str(args.verifier_hash_seeds).split(",") if s.strip()]
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout), hash_seeds=hash_seeds or None)
    suite = make_repo_api_suite()
    pairs = split_tasks(suite, make_repo_api_extra_dev(), splits, stage_ids)
    target_modules = tuple(m for m in args.target_modules.split(",") if m)

    # -- blocks ---------------------------------------------------------------
    blocks: dict = {}
    block_info: list[dict] = []
    if not crossed:
        for stage, path, rng in blocks_spec:
            state = HybridLlmBackbone.load_adapter_file(path)
            if rng is None and int(state.rank) > int(args.adapter_rank):
                print(
                    f"WARNING: --block {stage}={path} has rank {state.rank} > "
                    f"--adapter-rank {args.adapter_rank} and no :START:END range; a "
                    "grown adapter holds several stages' blocks and would be counted whole",
                    flush=True,
                )
            if rng is not None:
                state = slice_block(state, rng[0], rng[1], name=f"s{stage}:{path.name}[{rng[0]}:{rng[1]}]")
            else:
                state = slice_block(state, 0, int(state.rank), name=f"s{stage}:{path.name}")
            blocks[stage] = state
        block_stages = sorted(blocks)
        template = blocks[block_stages[0]]
        for s, p, r in blocks_spec:
            info = {"stage": s, "path": str(p), "range": list(r) if r else None,
                    "rank": int(blocks[s].rank)}
            if gate0:
                info["function_digest"] = function_digest(blocks[s])
            block_info.append(info)
        active_of_mode = lambda mode: (  # noqa: E731
            lambda task: route(mode, int(task.stage), block_stages)
        )
    elif sparse:
        sparse_cfg = SparseConfig(decode=str(args.sparse_decode))
        try:
            blocks, block_info, expected, sparse_info = load_sparse_blocks(args, a_spec, b_spec, sparse_cfg)
        except ValueError as exc:
            parser.error(str(exc))
        for src in sparse_info["block_sources"]:
            if src["status"] != "match":
                print(f"WARNING: {src['path']}: no run summary to check --sparse-decode against", flush=True)
        template = blocks[next(iter(blocks))]
        block_stages = []
        active_of_mode = lambda mode: (lambda task, _a=crossed_active(mode): _a)  # noqa: E731
    else:
        expected = None
        try:
            if args.expect_a_digest is not None:
                e_path, e_rng = _range_spec(args.expect_a_digest, "--expect-a-digest")
                e_state = HybridLlmBackbone.load_adapter_file(e_path)
                e_state = slice_block(e_state, *(e_rng or (0, int(e_state.rank))))
                expected = {"path": str(e_path), "range": list(e_rng) if e_rng else None,
                            "function_digest": function_digest(e_state)}
            for role, spec in (("A", a_spec), ("B", b_spec)):
                for idx, (stage, path, rng) in enumerate(spec):
                    name = f"{role}{idx}"
                    raw = HybridLlmBackbone.load_adapter_file(path)
                    if rng is None and int(raw.rank) > int(args.adapter_rank):
                        raise ValueError(
                            f"--a-block {stage}={path} has rank {raw.rank} > --adapter-rank "
                            f"{args.adapter_rank}: give the A block's :START:END"
                        )
                    lo, hi = rng if rng is not None else (0, int(raw.rank))
                    state = slice_block(raw, lo, hi, name=f"{name}:{path.name}[{lo}:{hi}]")
                    info = {
                        "name": name, "role": role, "stage": int(stage), "path": str(path),
                        "range": list(rng) if rng else None, "rank": int(state.rank),
                        "function_digest": function_digest(state), "raw_digest": raw_digest(state),
                    }
                    if role == "B":
                        part = {"range": [0, int(lo)], "function_digest": None,
                                "matches_expected": None}
                        if lo > 0:
                            part["function_digest"] = function_digest(
                                slice_block(raw, 0, lo, name=f"{name}:A-part")
                            )
                        if expected is not None:
                            if part["function_digest"] is None:
                                raise ValueError(f"--b-block {path}: no A part ([0, {lo}) is empty)")
                            part["matches_expected"] = (
                                part["function_digest"] == expected["function_digest"]
                            )
                            if not part["matches_expected"]:
                                raise ValueError(
                                    f"--expect-a-digest: the A part [0, {lo}) of {path} is not "
                                    f"{expected['path']} (function digest "
                                    f"{part['function_digest'][:12]} != "
                                    f"{expected['function_digest'][:12]})"
                                )
                        info["a_part"] = part
                    blocks[name] = state
                    block_info.append(info)
            names = list(blocks)
            ref_keys = list(blocks[names[0]].layers)
            for name in names[1:]:
                if list(blocks[name].layers) != ref_keys:
                    raise ValueError(f"block {name} has different layers from {names[0]}")
        except ValueError as exc:
            parser.error(str(exc))
        template = blocks[next(iter(blocks))]
        block_stages = []
        active_of_mode = lambda mode: (lambda task, _a=crossed_active(mode): _a)  # noqa: E731

    source = None
    coding_ctx = None
    coding_ns = None
    if args.parity_source is not None:
        source = json.loads(Path(args.parity_source).read_text(encoding="utf-8"))
        if n_audit > 0 or (crossed and args.interference and diag_pairs):
            # Only a run that scores HumanEval checks (and needs) the probe settings.
            try:
                coding_ns = coding_namespace(source, args.coding_probe_path)
            except ValueError as exc:
                parser.error(str(exc))
            coding_ctx = _driver()._coding_probe_ctx(coding_ns)
        if coding_ctx is not None and n_audit > int(coding_ctx["config"]["audit_size"]):
            parser.error(
                f"--humaneval-audit {n_audit} > the source's audit subset "
                f"({coding_ctx['config']['audit_size']})"
            )

    # -- result skeleton --------------------------------------------------------
    config = {
        "blocks": block_info,
        "modes": modes,
        "stages": stage_ids,
        "max_new_tokens": int(args.max_new_tokens),
        "batch_size": int(args.batch_size),
        "verifier_hash_seeds": hash_seeds,
        "splits": splits,
        "batching": "per (split, task stage), same in every mode",
        "model_id": args.model_id,
    }
    if gate0:
        if doc_on:
            config["batching"] += "; doc_guard: one group in the driver's order"
        if c_splits:
            config["batching"] += "; c0_*, c100_*: one group each, the canonical stage-C calls"
        config.update({
            "mechanism": args.mechanism,
            "repetition_penalty": (
                None if args.repetition_penalty is None else float(args.repetition_penalty)
            ),
            "max_seq_len": int(args.max_seq_len),
            "parity_source": str(args.parity_source) if args.parity_source else None,
            "doc_guard_modes": doc_modes,
            "humaneval": {"n": n_audit, "modes": he_modes} if n_audit > 0 else None,
            "crossed": (
                {
                    "a_stage": a_stage, "b_stage": b_stage,
                    "a_blocks": [f"A{i}" for i in range(len(a_spec))],
                    "b_blocks": [f"B{j}" for j in range(len(b_spec))],
                    "gen_pairs": gen_kind, "nll_pairs": nll_kind,
                    "expect_a_digest": expected,
                }
                if crossed else None
            ),
            "interference": bool(crossed and args.interference),
            "pairs_a": str(args.pairs_a) if args.pairs_a else None,
            "pairs_b": str(args.pairs_b) if args.pairs_b else None,
            "null": (
                {"batch_size": int(args.null_batch_size), "modes": null_modes}
                if crossed and null_modes else None
            ),
        })
        if sparse:
            config["sparse"] = sparse_info
        if args.member_margins:
            config["member_margins"] = True
    result: dict = {"config": config, "modes": {}}

    if source is not None:
        run_config = {
            "model_id": args.model_id,
            "repetition_penalty": (
                None if args.repetition_penalty is None else float(args.repetition_penalty)
            ),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "verifier_hash_seeds": hash_seeds,
            "max_seq_len": int(args.max_seq_len),
            "target_modules": list(target_modules),
        }
        apply_parity(
            result, args.out, args.parity_source, "config",
            source_config_records(source, run_config, coding_ctx["config"] if coding_ctx else None),
        )

    t0 = time.perf_counter()
    cfg_kwargs = dict(
        model_id=args.model_id,
        load_in_4bit=True,
        local_files_only=True,
        compute_dtype="float16",
        adapter_rank=int(args.adapter_rank),
        adapter_alpha=float(args.adapter_alpha),
        target_modules=target_modules,
        max_seq_len=int(args.max_seq_len),
        gradient_checkpointing=True,
    )
    if args.repetition_penalty is not None:
        cfg_kwargs["repetition_penalty"] = float(args.repetition_penalty)
    if sparse:
        backbone = SparseDeltaBackbone.load(HybridBackboneConfig(**cfg_kwargs), sparse_cfg)
    else:
        backbone = HybridLlmBackbone.load(HybridBackboneConfig(**cfg_kwargs))
    print(f"loaded {args.model_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    if sparse:
        scorer = Scorer(backbone, blocks, template, verifier, args, legacy=False, sparse=True)
    else:
        scorer = Scorer(backbone, blocks, template, verifier, args, legacy=not crossed)
    if source is not None and "base" not in modes:
        result["parity"]["checks"].append({
            "where": "base", "check": "doc_guard.frozen.api100.task_checks",
            "status": "not_measured", "detail": ["no base mode in --modes"],
        })
        result["parity"]["checks"].extend(
            {"where": "base", "check": split, "status": "not_measured",
             "detail": ["no base mode in --modes"]}
            for split in c_splits
        )
    doc_tasks = [t for s, t in pairs if s == DOC_GUARD]
    audit = list(coding_ctx["audit"][:n_audit]) if coding_ctx is not None and n_audit > 0 else []
    if n_audit > 0:
        result["humaneval"] = {
            "config": coding_ctx["config"], "n": n_audit,
            "problems": [p.task_id for p in audit], "modes": {},
        }

    def run_mode(mode: str) -> None:
        mode_pairs = [(s, t) for s, t in pairs if s != DOC_GUARD or mode in doc_modes]
        mode_splits = [s for s in splits if s != DOC_GUARD or mode in doc_modes]
        t_mode = time.perf_counter()
        rows = scorer.score_rows(mode, mode_pairs, active_of_mode(mode))
        entry = mode_result(rows, mode_splits, time.perf_counter() - t_mode)
        if mode in doc_modes:
            entry["doc_guard"] = doc_guard_view([r for r in rows if r["split"] == DOC_GUARD], doc_tasks)
        if crossed:
            entry["active_digests"] = list(scorer.active_digests(crossed_active(mode)))
        result["modes"][mode] = entry
        _print_mode(mode, entry)
        _write(args.out, result)
        if source is not None and mode == "base":
            records = [c_parity_record(source, split, rows) for split in c_splits]
            if mode in doc_modes:
                records.insert(0, doc_guard_parity_record(source, entry["doc_guard"]))
            else:
                result["parity"]["checks"].append({
                    "where": "base", "check": "doc_guard.frozen.api100.task_checks",
                    "status": "not_measured", "detail": ["base did not score the doc_guard split"],
                })
            if records:
                apply_parity(result, args.out, args.parity_source, "base", records)
        if mode in he_modes:
            active = crossed_active(mode) if crossed else route(mode, -1, block_stages)
            scorer.load(active, scorer._state_name(f"humaneval:{mode}", active))
            probe = _driver()._measure_coding_probe(backbone, audit, coding_ns)
            result["humaneval"]["modes"][mode] = {**probe, "active_blocks": list(active)}
            print(
                f"  humaneval audit {mode}: {probe['passed']}/{probe['total']} "
                f"(canonical nll {probe['canonical_nll']:.4f})",
                flush=True,
            )
            if mode == "base" and source is not None:
                result["parity"]["checks"].append(humaneval_parity_record(source, probe, n_audit))
            _write(args.out, result)

    if not crossed:
        for mode in modes:
            run_mode(mode)
        print(f"wrote {args.out}", flush=True)
        return

    # -- crossed: base, interference, margins, the other modes, null rows -------
    if "base" in modes:
        run_mode("base")
    if args.interference:
        _run_interference(
            result, args, backbone, scorer, suite, stage_ids, a_stage, b_stage,
            len(a_spec), len(b_spec), nll_pairs, diag_pairs,
            audit if audit else (list(coding_ctx["audit"]) if coding_ctx is not None else []),
        )
    if args.member_margins:
        _run_member_margins(result, args, backbone, scorer)
    for mode in modes:
        if mode != "base":
            run_mode(mode)
    if null_modes:
        _run_null(result, args, scorer, pairs, null_modes, active_of_mode)
    print(f"wrote {args.out}", flush=True)


def _run_interference(
    result: dict, args, backbone, scorer: Scorer, suite: dict, stage_ids: list[int],
    a_stage, b_stage, n_a: int, n_b: int, nll_pairs, diag_pairs, kl_problems,
) -> None:
    t_all = time.perf_counter()
    held = split_tasks(suite, make_repo_api_extra_dev(), list(SPLITS), stage_ids)
    pairs_a = read_pairs_jsonl(args.pairs_a) if args.pairs_a else None
    pairs_b = read_pairs_jsonl(args.pairs_b) if args.pairs_b else None
    max_len = int(args.max_seq_len)
    a_names = [f"A{i}" for i in range(n_a)]
    b_names = [f"B{j}" for j in range(n_b)]
    diag = {sum_mode(i, j) for i, j in diag_pairs}
    block = {
        "definition": {
            "heldout": "mean token NLL of '```python\\n' + reference_code.strip() + '\\n```' + "
            "eos under build_repo_api_prompt(backbone, task); api100 = with_api_context(task)",
            "pairs": "mean token NLL of each JSONL pair's completion (EOS included in the file)",
            "kl_humaneval": f"per-position top-{KL_TOPK} (+ tail) KL(base || mode) on the "
            "canonical-solution completion of each audit problem (coding_probe.canonical_pair)",
            "rho": "rms over tokens of ||Delta x|| on the base model's inputs to each wrapper: "
            "other stage's pairs / own stage's pairs",
        },
        "a_stage": a_stage, "b_stage": b_stage,
        "tasks": {t.task_id: {"split": s, "stage": int(t.stage)} for s, t in held},
        "pairs": {
            side: {"path": str(p), "n": len(ps), "sha256": _file_sha256(p)}
            for side, p, ps in (("a", args.pairs_a, pairs_a), ("b", args.pairs_b, pairs_b))
            if p is not None
        },
        "modes": {},
    }
    result["interference"] = block
    if pairs_a and pairs_b:
        block["rho"] = rho_report(backbone, scorer, a_names, b_names, pairs_a, pairs_b, max_len)
    else:
        block["rho"] = {"skipped": "needs --pairs-a and --pairs-b"}
    kl_cache = None
    if diag and kl_problems:
        scorer.load((), scorer._state_name("kl", ()))
        kl_cache, self_kl = kl_entries(backbone, kl_problems, topk=KL_TOPK, max_length=max_len)
        block["kl"] = {"topk": KL_TOPK, "problems": [p.task_id for p in kl_problems],
                       "base_self": self_kl.get("mean")}
    else:
        block["kl"] = {"skipped": "no diagonal sum" if not diag else "no HumanEval audit problems"}
    _write(args.out, result)
    nll_modes = (
        ["base"] + [f"only:{n}" for n in a_names + b_names]
        + [sum_mode(i, j) for i, j in nll_pairs]
    )
    for mode in nll_modes:
        active = crossed_active(mode)
        entry = {"active_blocks": list(active),
                 "active_digests": list(scorer.active_digests(active))}
        entry["heldout_api0"] = {
            t.task_id: scorer.nll("heldout_api0", t.task_id, reference_pair(backbone, t), active)
            for _s, t in held
        }
        if mode == "base" or mode in diag:
            entry["heldout_api100"] = {
                t.task_id: scorer.nll(
                    "heldout_api100", t.task_id, reference_pair(backbone, t, api100=True), active
                )
                for _s, t in held
            }
        for side, ps in (("a", pairs_a), ("b", pairs_b)):
            if ps:
                entry[f"pairs_{side}"] = [
                    scorer.nll(f"pairs_{side}", str(i), pair, active) for i, pair in enumerate(ps)
                ]
        if kl_cache is not None and mode in diag:
            scorer.load(active, scorer._state_name("kl", active))
            entry["kl_humaneval"] = kl_vs_cache(backbone, kl_problems, kl_cache)
        block["modes"][mode] = entry
        api0 = list(entry["heldout_api0"].values())
        mean = sum(v["nll"] for v in api0) / max(1, len(api0))
        kl_txt = (
            f" | kl {entry['kl_humaneval']['mean']:.4f}" if "kl_humaneval" in entry else ""
        )
        print(f"  nll {mode:<12} held-out api0 mean {mean:.4f}{kl_txt}", flush=True)
        block["seconds"] = float(time.perf_counter() - t_all)
        _write(args.out, result)


def _run_member_margins(result: dict, args, backbone, scorer: Scorer) -> None:
    """The renamed members' margins under ``base`` and every only mode.  The
    loaded stack holds just the mode's blocks, so no rank mask is needed."""
    t_all = time.perf_counter()
    contexts = {
        key: [t for call in canonical_c_calls(context).values() for t in call]
        for key, context in (("api0", 0), ("api100", 100))
    }
    block = {
        "definition": "log p(new member name) - log p(old one) at each renamed member of the "
        "stage-C references under build_repo_api_prompt (nme.stage_c.member_margins); by_task = "
        "mean over the task's positions; api100 = with_api_context(task)",
        "tasks": {t.task_id: t.function_name for t in contexts["api0"]},
        "modes": {},
    }
    result["member_margins"] = block
    for mode in ["base"] + [f"only:{name}" for name in scorer.blocks]:
        active = crossed_active(mode)
        scorer.load(active, scorer._state_name("margins", active))
        entry = {"active_blocks": list(active),
                 "active_digests": list(scorer.active_digests(active)),
                 **{key: member_margins(backbone, tasks) for key, tasks in contexts.items()}}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        block["modes"][mode] = entry
        means = " | ".join(
            f"{key} " + " ".join(
                f"{family} {statistics.mean(entry[key]['by_task'][family].values()):+.3f}"
                for family in MEMBER_RENAMES
            )
            for key in contexts
        )
        print(f"  margins {mode:<12} {means}", flush=True)
        block["seconds"] = float(time.perf_counter() - t_all)
        _write(args.out, result)


def _run_null(result: dict, args, scorer: Scorer, pairs, null_modes, active_of_mode) -> None:
    bs = int(args.null_batch_size)
    api0 = [(s, t) for s, t in pairs if s not in API100_SPLITS]
    api0_splits = list(dict.fromkeys(s for s, _t in api0))
    block = {"batch_size": bs, "splits": api0_splits, "modes": {}}
    result["null"] = block
    for mode in null_modes:
        t_mode = time.perf_counter()
        rows = scorer.score_rows(mode, api0, active_of_mode(mode), batch_size=bs)
        entry = mode_result(rows, api0_splits, time.perf_counter() - t_mode)
        regular = result["modes"].get(mode)
        if regular is not None:
            ref = {(r["split"], r["task_id"]): r for r in regular["rows"]}
            diffs = [
                int(r["tests_passed"]) - int(ref[(r["split"], r["task_id"])]["tests_passed"])
                for r in rows if (r["split"], r["task_id"]) in ref
            ]
            entry["vs_regular"] = {
                "n_tasks": len(diffs),
                "n_tasks_changed": int(sum(1 for d in diffs if d != 0)),
                "abs_check_change": int(sum(abs(d) for d in diffs)),
                "net_check_change": int(sum(diffs)),
            }
        block["modes"][mode] = entry
        _print_mode(f"null bs{bs} {mode}", entry)
        _write(args.out, result)


if __name__ == "__main__":
    main()
