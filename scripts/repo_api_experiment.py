#!/usr/bin/env python3
"""Real-world repo-API adaptation experiment: frozen vs IdleSleepRunner (NME).

Upgrade over the standard-Python repo slices (``hybrid_realworld_experiment.py``): the 20 tasks in
``nme/hybrid_repo_api.py`` require the repository's real private API
(``nme.idle_sleep`` episode log + ``AdapterStore``), which the base
Qwen2.5-Coder-14B model has never seen.  The wake (stream solve) prompt
includes the real API source, a buggy implementation and failing visible pytest
tests; verified repairs become sleep episodes.  Context distillation strips the
API source and visible tests from the logged sleep pair and replaces the buggy
body with a stub, so training sees the same prompt shape as dev/probation/
locked prompts (spec + required function + stub).  Frozen v0 fails those
held-out prompts because it does not know the private API; a gated adapter
distilled from verified stream repairs can internalize the API and pass.

Protocol:
  * frozen zero-shot on all 6 locked tasks + audited retention;
  * 2 stages: solve 4 stream tasks visibly with retries (log verified episodes),
    then one ``IdleSleepRunner`` cycle per stage (tune on verified episodes with
    QA + prior-promoted-code replay + anchor; strict new-stage dev edit gate +
    old-stage dev non-inferiority; pooled dev + current-stage probation
    promotion gate; audited retention guards; rollback on rejection);
  * cumulative locked evaluation after each stage (BWT), final comparisons.

Optional (``--practice-tasks N``, default 0 = off): after each stage's stream
solve the active adapter invents up to N extra practice exercises with the API
source in its prompt (``nme/practice_tasks.py``).  Only exercises whose
reference solution passes its own real-pytest tests, whose stub fails them and
which do not resemble (source similarity) or behave like (hidden tests) a
dev/probation/locked task are logged as additional context-distilled sleep
episodes (``source="practice"``) for the same stage.  ``--practice-scale-steps``
keeps the tune steps per pair constant; ``--tune-steps-by-stage`` replays those
step counts in a practice-off control run.

Optional (``--extended-dev``, default off): the stage-A edit/promotion gate also
runs on four extra dev tasks (``make_repo_api_extra_dev``) and every tune
attempt records its per-task dev counts, from which
``scripts/repo_api_seed_report.py`` still reports the two-task dev counts.  The
suite, the stream tasks and the locked tasks are the same with or without it.

Optional (``--mechanism kv_cartridge``, default ``lora``): the stage-routed
runner (``--stage-isolation route --isolation-rank 1``) with one KV-cache
cartridge slot per stage block instead of a LoRA block
(``nme/kv_cartridge.py``; ``--cartridge-init/-p/-train/-max-queries``).  The arm
is pinned to a LoRA route run (``--stream-from``) and stops with
``StreamParityError`` unless it reproduces that run's frozen block (base
retention metrics, doc-guard task checks, frozen locked code, frozen HumanEval
pass vectors and canonical NLL), the practice exercises accepted before its
first sleep cycle and each stage's routers (later practice samples the promoted
blocks: it, and the routers built from it once it differed, are recorded as
``mechanism_dependent`` instead).  After every sleep cycle
each recorded stage block's slot must have been built for that stage, and the
forced-block audit skips ``all_blocks`` (one slot per row).

Optional (``--mechanism sparse``): one disjoint sparse weight-delta slot per
stage instead of a LoRA block (``nme/sparse_delta.py``;
``--sparse-select/-budget-rank/-budget-scale/-col-cap/-decode``), under
``--stage-isolation grow_mask`` (every slot summed) or ``route`` (per-row slot
masks), at ``--isolation-rank 1 --adapter-rank 1``.  Pinned to a LoRA run
(``--stream-from``) with the same parity checks as a cartridge arm.  After
every sleep cycle the slots must be pairwise disjoint and laid out as the
isolation requires (``_check_sparse_slots``; recorded as ``sparse_slots``).
``--init-adapter`` must be a ``sparse_delta`` file (grow_mask only).

Optional (``--stream-parity``, default off, needs ``--stream-from``): the same
stream-parity checks for a LoRA run (step 3, E0: the grow_mask arms pinned to
the LoRA route runs).  Without ``--stage-isolation route`` the run has no
router, so each stage's router checks are recorded as ``skipped`` instead of
compared.  Off, a LoRA ``--stream-from`` run checks nothing, as before.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hybrid_realworld_experiment import (  # noqa: E402
    _build_retention_ctx,
    _fmt_eval,
    _jsonable,
    _paired_compare,
    _save_summary,
    _train_report,
    backward_transfer_metrics,
)
from nme.coding_probe import (  # noqa: E402
    DEFAULT_HUMANEVAL_PATH,
    build_probe_prompt,
    evaluate_coding_probe,
    load_humaneval,
    canonical_pair,
    distill_humaneval,
    split_humaneval,
    summarize_coding_probe,
)
from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.kv_cartridge import (  # noqa: E402
    CARTRIDGE_INITS,
    CARTRIDGE_TRAIN_MODES,
    CartridgeConfig,
    KvCartridgeBackbone,
)
from nme.sparse_delta import (  # noqa: E402
    SPARSE_DECODES,
    SPARSE_KIND,
    SPARSE_SELECTS,
    SparseConfig,
    SparseDeltaBackbone,
)
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_nme import paired_bootstrap_ci  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    REPO_API_FAMILIES,
    build_repo_api_prompt,
    build_repo_api_sleep_prompt,
    evaluate_repo_api_tasks,
    format_retrieval_example,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    repo_api_check_vector,
    solve_repo_api_tasks,
    suite_fingerprint,
    summarize_repo_api_rows,
    tasks_for_stages,
    with_api_context,
)
from nme.hybrid_retention import (  # noqa: E402
    evaluate_retention,
    format_mc_prompt,
    retention_fingerprint,
)
from nme.practice_tasks import (  # noqa: E402
    PRACTICE_SOURCE,
    api_surface,
    generate_practice_tasks,
    heldout_tasks_of,
    practice_episode,
)
from nme.idle_sleep import (  # noqa: E402
    IdleSleepConfig,
    IdleSleepRunner,
    SleepEpisode,
    append_episode,
    make_patch_diff,
    new_episode_id,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"


def _model_slug(model_id: str) -> str:
    """``Qwen/Qwen2.5-Coder-7B-Instruct`` -> ``qwen25_coder_7b``."""
    name = str(model_id).rstrip("/").split("/")[-1].lower()
    if name.endswith("-instruct"):
        name = name[: -len("-instruct")]
    return name.replace(".", "").replace("-", "_")


def _architecture_label(model_id: str) -> str:
    return f"dense_{_model_slug(model_id)}_locked"


def _generation_config_value(backbone, key: str):
    """``backbone.model.generation_config.<key>`` (None when absent, e.g. fakes)."""
    gen_cfg = getattr(getattr(backbone, "model", None), "generation_config", None)
    value = getattr(gen_cfg, key, None)
    return None if value is None else float(value)


def _default_out(model_id: str, *, frozen_only: bool = False) -> Path:
    # A frozen-only summary never lands on (and replaces) a full run's.
    sub = ("frozen_only",) if frozen_only else ()
    return ROOT.joinpath("results", "repo_api", _model_slug(model_id), *sub, "summary.json")
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def _retention_summary_view(metrics: dict) -> dict:
    fp = retention_fingerprint(metrics)
    return {
        "capability_accuracy": fp["capability_accuracy"],
        "capability_error": fp["capability_error"],
        "capability_correct": fp["capability_correct"],
        "capability_total": fp["capability_total"],
        "capability_correct_nll": fp["capability_correct_nll"],
        "capability_margin": fp["capability_margin"],
        "replay_qa_loss": fp["replay_qa_loss"],
        "legacy_retention_loss": fp["legacy_retention_loss"],
        "heldout_qa_loss": fp["heldout_qa_loss"],
    }


def _measure_retention(backbone, retention_ctx: dict, args) -> dict:
    metrics = evaluate_retention(
        backbone,
        retention_ctx["capability_items"],
        retention_ctx["replay_pairs"],
        retention_ctx["heldout_pairs"],
        max_length=512,
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def _evaluate_locked(
    backbone, tasks, verifier: RealPytestVerifier, args, retention_ctx: dict
) -> dict:
    t0 = time.perf_counter()
    rows, gen_s, peak = evaluate_repo_api_tasks(
        backbone,
        list(tasks),
        verifier,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics = _measure_retention(backbone, retention_ctx, args)
    summary = {}
    from nme.hybrid_repo_api import summarize_repo_api_rows

    summary.update(summarize_repo_api_rows(rows))
    summary["retention_loss"] = float(metrics["capability_error"])
    summary.update(retention_fingerprint(metrics))
    summary["generation_seconds"] = float(gen_s)
    summary["peak_vram_gb"] = float(peak)
    summary["wall_seconds"] = float(time.perf_counter() - t0)
    return {"rows": rows, "summary": summary, "retention": metrics}


def _coding_probe_ctx(args) -> dict | None:
    """HumanEval gate/audit subsets when ``--coding-probe N`` is on, else None.

    Every option is read with ``getattr`` so hand-built ``args`` objects that
    predate the coding probe keep working (probe off).
    """
    n_gate = int(getattr(args, "coding_probe", 0) or 0)
    if n_gate <= 0:
        return None
    n_audit = int(getattr(args, "coding_probe_audit", 40))
    path = Path(getattr(args, "coding_probe_path", None) or DEFAULT_HUMANEVAL_PATH)
    gate, audit = split_humaneval(
        load_humaneval(path), gate_size=n_gate, audit_size=n_audit
    )
    return {
        "gate": gate,
        "audit": audit,
        "config": {
            "source": "HumanEval",
            "file": path.name,
            "gate_size": int(len(gate)),
            "audit_size": int(len(audit)),
            "gate_task_ids": [p.task_id for p in gate],
            "audit_task_ids": [p.task_id for p in audit],
            "tolerance": float(getattr(args, "coding_probe_tolerance", 0.05)),
            "max_new_tokens": int(getattr(args, "coding_probe_max_new_tokens", 384)),
            "batch_size": int(getattr(args, "coding_probe_batch_size", 4)),
            "timeout": float(getattr(args, "coding_probe_timeout", 10.0)),
        },
    }


def _parse_hash_seeds(text) -> tuple[int, ...]:
    seeds = []
    for token in str(text or "").split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit() or int(token) > 4294967295:
            raise ValueError(
                f"--verifier-hash-seeds: {token!r} is not an integer in [0, 4294967295]"
            )
        seeds.append(int(token))
    return tuple(seeds)


def _first_hash_seed(args) -> int | None:
    """The HumanEval check runs once, under the first verifier hash seed."""
    seeds = _parse_hash_seeds(getattr(args, "verifier_hash_seeds", ""))
    return seeds[0] if seeds else None


def _measure_coding_probe(backbone, problems, args) -> dict:
    result = evaluate_coding_probe(
        backbone,
        list(problems),
        max_new_tokens=int(getattr(args, "coding_probe_max_new_tokens", 384)),
        batch_size=int(getattr(args, "coding_probe_batch_size", 4)),
        timeout=float(getattr(args, "coding_probe_timeout", 10.0)),
        hash_seed=_first_hash_seed(args),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _fmt_coding_probe(label: str, probe: dict) -> str:
    parts = [
        f"{name} {probe[name]['passed']}/{probe[name]['total']} "
        f"(nll {probe[name]['canonical_nll']:.4f})"
        for name in ("gate", "audit")
        if name in probe
    ]
    return f"  coding probe {label}: " + " | ".join(parts)


# ---------------------------------------------------------------------------
# 100%-context doc-following guard (--doc-guard)
# ---------------------------------------------------------------------------
def _doc_guard_on(args) -> bool:
    return bool(getattr(args, "doc_guard", False))


def _doc_guard_tasks(suite: dict) -> list:
    """Every non-locked held-out task, with its stage's full API source.

    Per stage: the suite dev tasks, the extra dev tasks (always, whether or
    not --extended-dev gates on them) and the probation tasks.  Fixed across
    runs and mechanisms; locked tasks never enter it.
    """
    extra = make_repo_api_extra_dev()
    tasks = []
    for stage in range(len(REPO_API_FAMILIES)):
        tasks += tasks_for_stages(suite["dev"], [stage])
        tasks += list(extra.get(stage, []))
        tasks += tasks_for_stages(suite["probation"], [stage])
    return [with_api_context(t) for t in tasks]


def _doc_guard_ctx(args, suite: dict) -> dict | None:
    """The doc guard's task set and config when ``--doc-guard`` is on, else None."""
    if not _doc_guard_on(args):
        return None
    tasks = _doc_guard_tasks(suite)
    return {
        "tasks": tasks,
        "config": {
            "task_ids": [t.task_id for t in tasks],
            "n_checks": int(sum(len(repo_api_check_vector([], [t])) for t in tasks)),
            "reference": "frozen",
            "tolerance": float(getattr(args, "doc_guard_tolerance", 0.05)),
            "log_all": bool(getattr(args, "doc_guard_log_all", False)),
            "context": "full API source of the task's stage in the prompt, no visible tests",
        },
    }


def _measure_task_checks(backbone, tasks, verifier, args) -> dict:
    """Hidden-check pass rate of ``tasks`` (the gates' check vector), by stage and task."""
    rows, gen_s, _peak = evaluate_repo_api_tasks(
        backbone,
        list(tasks),
        verifier,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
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
    keep = ("task_id", "stage", "tests_passed", "tests_total", "outcomes", "code")
    return {
        "passed": passed,
        "total": total,
        "pass_rate": float(passed / total) if total else float("nan"),
        "by_stage": by_stage,
        "task_checks": task_checks,
        "generation_seconds": float(gen_s),
        "rows": [{k: r.get(k) for k in keep} for r in rows],
    }


def _measure_doc_guard(backbone, doc_ctx: dict, verifier, args) -> dict:
    return _measure_task_checks(backbone, doc_ctx["tasks"], verifier, args)


def _frozen_doc_guard(backbone, doc_ctx: dict, verifier, args, payload: dict) -> dict:
    """The frozen model's doc-guard results, measured once and kept in ``payload``.

    ``api100`` (API source in the prompt) is the guard's fixed reference;
    ``api0`` (the same tasks as the gates see them) is report-only.  Must be
    called while the frozen v0 is loaded.
    """
    doc = payload.setdefault("doc_guard", {"config": doc_ctx["config"]})
    frozen = doc.setdefault("frozen", {"adapter": "v0"})
    if "api100" not in frozen:
        frozen["api100"] = _measure_doc_guard(backbone, doc_ctx, verifier, args)
        print(_fmt_doc_guard("frozen v0, API in prompt", frozen["api100"]), flush=True)
    if "api0" not in frozen:
        plain = [replace(t, api_excerpt="") for t in doc_ctx["tasks"]]
        frozen["api0"] = _measure_task_checks(backbone, plain, verifier, args)
        print(_fmt_doc_guard("frozen v0, no API (gate view)", frozen["api0"]), flush=True)
    return frozen


def _fmt_api100(label: str, summary: dict) -> str:
    """Locked-with-API line (no retention numbers: that evaluation has none)."""
    return (
        f"{label:34s} pass {summary['task_pass_rate'] * 100:5.1f}% "
        f"score {summary['mean_task_score']:.3f} checks {summary['test_check_pass_rate']:.3f} "
        f"({summary['passed_checks']}/{summary['total_checks']})"
    )


def _fmt_doc_guard(label: str, res: dict) -> str:
    stages = " ".join(
        f"s{k} {v[0]}/{v[1]}" for k, v in sorted((res.get("by_stage") or {}).items())
    )
    return f"  doc guard {label}: {res['passed']}/{res['total']} checks ({stages})"


def _evaluate_locked_api100(backbone, tasks, verifier, args) -> dict:
    """Report-only: the locked tasks with the full API source in the prompt.

    A separate generate call from the 0%-context locked evaluation, which
    therefore stays exactly as before.  Never read by a gate.
    """
    rows, gen_s, _peak = evaluate_repo_api_tasks(
        backbone,
        [with_api_context(t) for t in tasks],
        verifier,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    keep = ("task_id", "family", "stage", "passed", "score", "tests_passed", "tests_total",
            "outcomes", "code")
    return {
        "summary": summarize_repo_api_rows(rows),
        "generation_seconds": float(gen_s),
        "rows": [{k: r.get(k) for k in keep} for r in rows],
    }


def _routing_report(backbone, runner, suite: dict, args, retention_ctx: dict) -> dict | None:
    """Where the runner's current router sends each held-out prompt, by split
    and by the task's true stage, and the general-ability probe prompts.

    ``own_stage`` is ``[routed to their own stage, total]`` per split.  None
    unless the runner routes (``--stage-isolation route``).
    """
    router = getattr(runner, "router", None)
    if router is None:
        return None
    extra = _extra_dev_tasks(args)
    splits = {
        "dev": list(suite["dev"]),
        "extra_dev": [t for s in sorted(extra) for t in extra[s]],
        "probation": list(suite["probation"]),
        "locked": list(suite["locked"]),
    }
    report: dict = {"router": router.describe(), "splits": {}, "own_stage": {}, "probes": {}}
    for split, tasks in splits.items():
        if not tasks:
            continue
        by_stage: dict[str, dict[str, int]] = {}
        own = [0, 0]
        for task in tasks:
            label = router.route(build_repo_api_prompt(backbone, task))
            cell = by_stage.setdefault(str(int(task.stage)), {})
            cell[label] = cell.get(label, 0) + 1
            own[0] += int(label == str(int(task.stage)))
            own[1] += 1
        report["splits"][split] = by_stage
        report["own_stage"][split] = own

    def _counts(prompts) -> dict[str, int]:
        out: dict[str, int] = {}
        for prompt in prompts:
            label = router.route(prompt)
            out[label] = out.get(label, 0) + 1
        return dict(sorted(out.items()))

    report["probes"]["capability_mc"] = _counts(
        format_mc_prompt(backbone, item) for item in retention_ctx["capability_items"]
    )
    coding_ctx = _coding_probe_ctx(args)
    if coding_ctx is not None:
        for key in ("gate", "audit"):
            report["probes"][f"humaneval_{key}"] = _counts(
                build_probe_prompt(backbone, p) for p in coding_ctx[key]
            )
    return report


def _forced_block_audit(backbone, runner, coding_ctx: dict, args) -> dict:
    """Under --stage-isolation route the router sends HumanEval prompts to
    the frozen base, so the routed audit says nothing about the blocks.  This
    scores the audit subset with each stage's blocks forced on (and with all
    blocks summed): what a misrouted general prompt would get.  Diagnostic.

    A backbone without multi-block rows (``supports_multi_slot_rows=False``:
    KV cartridges, one slot per row) gets an ``all_blocks`` record that says
    it was skipped and why, instead of a score."""
    if getattr(runner, "router", None) is None:
        return {}
    blocks = runner._read_stage_blocks()
    rank = int(backbone.rank)
    if not blocks:
        return {}
    masks: dict[str, list[float]] = {}
    for stage in sorted({int(b["stage"]) for b in blocks}):
        mask = [0.0] * rank
        for b in blocks:
            if int(b["stage"]) == stage:
                mask[int(b["start"]):int(b["end"])] = [1.0] * (int(b["end"]) - int(b["start"]))
        masks[f"stage_{stage}"] = mask
    if len(masks) > 1:
        masks["all_blocks"] = [1.0] * rank
    # A cartridge backbone serves one slot per row: summing every stage's
    # block would put several slots in one row, which it refuses.
    multi_block_rows = bool(getattr(backbone, "supports_multi_slot_rows", True))
    out: dict = {}
    for name, mask in masks.items():
        if name == "all_blocks" and not multi_block_rows:
            out[name] = {"mask": mask, "skipped": True, "reason": _ALL_BLOCKS_SKIP_REASON}
            print(f"  coding probe {name} forced on: skipped ({_ALL_BLOCKS_SKIP_REASON})", flush=True)
            continue
        with backbone.fixed_rank_mask(mask):
            res = _measure_coding_probe(backbone, coding_ctx["audit"], args)
        out[name] = {"mask": mask, **summarize_coding_probe(res)}
        print(_fmt_coding_probe(f"{name} forced on", {"audit": res}), flush=True)
    return out


def _fmt_routing(report: dict) -> str:
    own = " ".join(f"{k} {v[0]}/{v[1]}" for k, v in report["own_stage"].items())
    probes = " ".join(f"{k} {v}" for k, v in report["probes"].items())
    return f"  routing (own stage): {own} | probes: {probes}"


def _general_distill_pairs(backbone, args) -> list[tuple[str, str]]:
    """Canonical (prompt, completion) pairs of probe-disjoint HumanEval problems."""
    n = int(getattr(args, "general_distill", 0) or 0)
    if n <= 0:
        return []
    path = Path(getattr(args, "coding_probe_path", None) or DEFAULT_HUMANEVAL_PATH)
    gate = int(getattr(args, "coding_probe", 0) or 0)
    audit = int(getattr(args, "coding_probe_audit", 40))
    problems = distill_humaneval(
        load_humaneval(path), n, reserve_gate=max(60, gate), reserve_audit=max(60, audit)
    )
    return [canonical_pair(backbone, p) for p in problems]


def _extra_dev_tasks(args) -> dict:
    """``--extended-dev`` extra dev tasks per stage index; empty when off."""
    if not bool(getattr(args, "extended_dev", False)):
        return {}
    return make_repo_api_extra_dev()


def _extended_dev_config(args) -> dict:
    extra = _extra_dev_tasks(args)
    return {
        "extended_dev": bool(getattr(args, "extended_dev", False)),
        "extended_dev_task_ids": [t.task_id for s in sorted(extra) for t in extra[s]],
    }


def _build_runner(
    backbone,
    args,
    *,
    state_dir: Path,
    episodes_path: Path,
    suite: dict,
    verifier: RealPytestVerifier,
    retention_ctx: dict,
    stage_ids: list[int],
    doc_guard_reference: dict | None = None,
) -> IdleSleepRunner:
    # Opt-in --extended-dev: a stage's extra dev tasks follow its suite dev
    # tasks in the edit/promotion gate.  Probation and locked are untouched.
    extra_dev = _extra_dev_tasks(args)
    gate_tasks = {
        s: tasks_for_stages(suite["dev"], [s]) + list(extra_dev.get(s, []))
        for s in stage_ids
    }
    prob_tasks = {s: tasks_for_stages(suite["probation"], [s]) for s in stage_ids}

    def gate_eval(bb, tasks):
        rows, _gen_s, _peak = evaluate_repo_api_tasks(
            bb,
            list(tasks),
            verifier,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
        )
        return rows

    def retention_eval(bb):
        return evaluate_retention(
            bb,
            retention_ctx["capability_items"],
            retention_ctx["replay_pairs"],
            retention_ctx["heldout_pairs"],
            max_length=512,
            batch_size=int(args.batch_size),
        )

    coding_ctx = _coding_probe_ctx(args)
    coding_probe_eval = None
    if coding_ctx is not None:

        def coding_probe_eval(bb):
            return _measure_coding_probe(bb, coding_ctx["gate"], args)

    doc_ctx = _doc_guard_ctx(args, suite)
    doc_guard_eval = None
    if doc_ctx is not None:

        def doc_guard_eval(bb):
            return _measure_doc_guard(bb, doc_ctx, verifier, args)

    candidate_locked_eval = None
    if _log_candidate_locked(args):
        # Diagnostic: every tuned candidate is scored on the locked tasks of
        # its stage and all earlier stages (the batches a final evaluation
        # after that stage would use).  Recorded only; no gate reads it.
        save_dir = (
            state_dir.parent / "candidate_adapters" if _save_candidate_adapters(args) else None
        )

        def candidate_locked_eval(bb, stage, attempt):
            saved = None
            if save_dir is not None:
                # Before generation, so the file is the exact scored candidate.
                save_dir.mkdir(parents=True, exist_ok=True)
                saved = save_dir / f"s{int(stage)}_t{int(attempt)}.pt"
                bb.save_adapter(
                    bb.snapshot_adapter(name=f"candidate_s{int(stage)}_t{int(attempt)}"), saved
                )
            tasks = tasks_for_stages(
                suite["locked"], [s for s in stage_ids if int(s) <= int(stage)]
            )
            rows, gen_s, _peak = evaluate_repo_api_tasks(
                bb,
                list(tasks),
                verifier,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            from nme.hybrid_repo_api import summarize_repo_api_rows

            keep = ("task_id", "stage", "tests_passed", "tests_total", "outcomes", "code")
            out = {
                "summary": summarize_repo_api_rows(rows),
                "generation_seconds": float(gen_s),
                "rows": [{k: r.get(k) for k in keep} for r in rows],
            }
            if saved is not None:
                out["adapter_path"] = str(saved)
            return out

    cfg = IdleSleepConfig(
        state_dir=state_dir,
        episodes_path=episodes_path,
        tune_steps=int(args.tune_steps),
        tune_attempts=int(args.tune_attempts),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        replay_weight=float(args.replay_weight),
        anchor_weight=float(args.anchor_weight),
        retention_tolerance=float(args.retention_tolerance),
        retention_nll_tolerance=float(args.retention_nll_tolerance),
        edit_margin=float(args.edit_margin),
        old_stage_margin=float(args.old_stage_margin),
        promotion_margin=float(args.promotion_margin),
        bootstrap_samples=int(args.bootstrap_samples),
        max_seq_len=int(args.max_seq_len),
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
        score_batch_size=1,
        seed=int(args.seed),
        max_code_replay_episodes=int(args.max_code_replay_episodes),
        replay_exclude_sources=(
            (PRACTICE_SOURCE,) if _practice_config(args)["practice_exclude_from_replay"] else ()
        ),
        loss_by_source=_practice_config(args)["practice_tasks"] > 0,
        old_stage_pairs=_old_stage_pairs(args),
        allow_grow=False,
        max_rank=int(args.max_rank),
        allow_prune=False,
        min_rank=int(args.min_rank),
        # Opt-in stage isolation / distillation; getattr keeps hand-built
        # argument namespaces (tests, notebooks) on the default path.
        stage_isolation=str(getattr(args, "stage_isolation", "none")),
        isolation_rank=int(getattr(args, "isolation_rank", 4)),
        isolation_max_rank=int(getattr(args, "isolation_max_rank", 16)),
        distill_weight=float(getattr(args, "distill_weight", 0.0)),
        distill_topk=int(getattr(args, "distill_topk", 64)),
        max_distill_pairs=int(getattr(args, "max_distill_pairs", 32)),
        isolation_lr_compensation=bool(
            getattr(args, "isolation_lr_compensation", True)
        ),
        distill_measure=bool(getattr(args, "distill_measure", False)),
        distill_positions=str(getattr(args, "distill_positions", "completion")),
        coding_probe_tolerance=float(getattr(args, "coding_probe_tolerance", 0.05)),
        doc_guard_tolerance=float(getattr(args, "doc_guard_tolerance", 0.05)),
        doc_guard_log_all=bool(getattr(args, "doc_guard_log_all", False)),
        log_gate_rows=bool(getattr(args, "log_gate_rows", False)),
        # Per-task dev counts let a report recover the two-task dev rate of
        # runs gated without the extra tasks.
        log_dev_task_checks=bool(getattr(args, "extended_dev", False)),
        evaluate_only=bool(getattr(args, "evaluate_only", False)),
        attempt_offset=int(getattr(args, "attempt_offset", 0)),
    )
    return IdleSleepRunner(
        backbone,
        config=cfg,
        gate_eval=gate_eval,
        retention_eval=retention_eval,
        gate_tasks_by_stage=gate_tasks,
        probation_tasks_by_stage=prob_tasks,
        replay_pairs=retention_ctx["replay_pairs"],
        logger=lambda msg: print("  " + str(msg), flush=True),
        coding_probe_eval=coding_probe_eval,
        general_distill_pairs=_general_distill_pairs(backbone, args),
        candidate_locked_eval=candidate_locked_eval,
        doc_guard_eval=doc_guard_eval,
        doc_guard_reference=doc_guard_reference,
    )


def _read_pairs_jsonl(path: Path) -> list[tuple[str, str]]:
    """``{"prompt", "completion"}`` lines (the store's promoted_replay.jsonl)."""
    pairs: list[tuple[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        pairs.append((str(row["prompt"]), str(row["completion"])))
    return pairs


def _seed_initial_adapter(backbone, runner: IdleSleepRunner, args) -> dict | None:
    """Start the run from a saved promoted adapter instead of the zero v0.

    Registers ``--init-adapter`` in the (fresh) store as generation 1 / ``v1``
    and copies ``--init-promoted-pairs`` into its promoted-pair log, so the
    runner sees exactly the state a run has right after that promotion:
    replay, stage isolation and distillation all key off it.  Every arm of a
    comparison can then tune the next stage from the same stage-A adapter.
    """
    adapter_path = getattr(args, "init_adapter", None)
    pairs_path = getattr(args, "init_promoted_pairs", None)
    if not adapter_path:
        if pairs_path:
            raise ValueError("--init-promoted-pairs needs --init-adapter")
        return None
    state = backbone.load_adapter_file(Path(adapter_path))
    name = "v1"
    backbone.load_adapter_state(state, activate_name=name)
    store = runner.store
    backbone.save_adapter(backbone.adapter_bank[name], store.adapter_path(name))
    pairs = _read_pairs_jsonl(Path(pairs_path)) if pairs_path else []
    store.append_promoted_pairs(pairs)
    store.set_active(
        name,
        generation=1,
        metadata={"action": "init_adapter", "source": str(adapter_path)},
    )
    if not pairs:
        print(
            "WARNING: --init-adapter without --init-promoted-pairs: no prior "
            "code pairs for replay or distillation (stage isolation still applies)",
            flush=True,
        )
    return {
        "adapter": str(adapter_path),
        "promoted_pairs": str(pairs_path) if pairs_path else None,
        "n_promoted_pairs": int(len(pairs)),
        "active": name,
        "rank": int(backbone.rank),
    }


def _prior_examples_from_summary(path: Path, stages: list[int]) -> dict[int, str]:
    """Rebuild skipped stages' retrieval examples from a finished run.

    A full run shows each later stream solve the first verified repair of an
    earlier stage; with ``--start-stage`` those solves are skipped, so the
    example is read back from the source run's ``summary.json``.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    history = (data.get("nme") or {}).get("stage_history") or []
    out: dict[int, str] = {}
    for entry in history:
        stage = int(entry.get("stage", -1))
        if stage not in stages:
            continue
        records = (entry.get("stream_solve") or {}).get("records") or []
        rec0 = next((r for r in records if r.get("visible_passed")), None)
        if rec0 is not None:
            out[stage] = format_retrieval_example(rec0["code"])
    return out


def _pinned_stream_records(path: Path) -> dict[int, list[dict]]:
    """Stream-solve records of a finished run, by stage (``--stream-from``).

    Arms that should train on exactly the same verified pairs read the stream
    solves back from one source run instead of generating them again.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    history = (data.get("nme") or {}).get("stage_history") or []
    out: dict[int, list[dict]] = {}
    for entry in history:
        records = (entry.get("stream_solve") or {}).get("records")
        if records:
            out[int(entry.get("stage", -1))] = [dict(r) for r in records]
    return out


# ---------------------------------------------------------------------------
# --mechanism kv_cartridge: per-stage KV-cache cartridges behind the router
# --mechanism sparse: disjoint sparse per-stage weight deltas (one slot per stage)
# ---------------------------------------------------------------------------
MECHANISMS = ("lora", "kv_cartridge", "sparse")
_CARTRIDGE_FLAGS = ("cartridge_init", "cartridge_p", "cartridge_train", "cartridge_max_queries")
_SPARSE_FLAGS = (
    "sparse_select", "sparse_budget_rank", "sparse_budget_scale", "sparse_col_cap", "sparse_decode",
)
_ALL_BLOCKS_SKIP_REASON = (
    "multi-slot rows not supported (supports_multi_slot_rows=False: one cartridge slot per row)"
)


def _mechanism(args) -> str:
    """``--mechanism`` (hand-built namespaces without it are LoRA runs)."""
    return str(getattr(args, "mechanism", None) or "lora")


def _cartridge_config(args) -> CartridgeConfig:
    """``CartridgeConfig`` from the ``--cartridge-*`` flags (unset = its default)."""
    base = CartridgeConfig()

    def pick(flag: str, default):
        value = getattr(args, flag, None)
        return default if value is None else value

    return CartridgeConfig(
        init=str(pick("cartridge_init", base.init)),
        p=int(pick("cartridge_p", base.p)),
        train=str(pick("cartridge_train", base.train)),
        max_queries=int(pick("cartridge_max_queries", base.max_queries)),
    )


def _sparse_config(args) -> SparseConfig:
    """``SparseConfig`` from the ``--sparse-*`` flags (unset = its default)."""
    base = SparseConfig()

    def pick(flag: str, default):
        value = getattr(args, flag, None)
        return default if value is None else value

    return SparseConfig(
        select=str(pick("sparse_select", base.select)),
        budget_rank=pick("sparse_budget_rank", base.budget_rank),
        budget_scale=pick("sparse_budget_scale", base.budget_scale),
        col_cap=pick("sparse_col_cap", base.col_cap),
        decode=str(pick("sparse_decode", base.decode)),
    )


def _given_flags(args, flags) -> list[str]:
    return ["--" + flag.replace("_", "-") for flag in flags if getattr(args, flag, None) is not None]


def _mechanism_flag_errors(args) -> list[str]:
    """Why the ``--mechanism`` / ``--cartridge-*`` / ``--sparse-*`` flags cannot
    run (empty: they can).

    A cartridge arm reuses the stage-routed runner with one slot per stage
    block, so it needs the route recipe at rank 1, and it is pinned to a LoRA
    route run (``--stream-from``) whose frozen block, practice and routers it
    must reproduce.  The LoRA-only knobs it would silently ignore (or record
    as applied) must be off.  A sparse arm grows one disjoint sparse slot per
    stage (``grow_mask`` or ``route``), pinned the same way.
    """
    mechanism = _mechanism(args)
    if mechanism not in MECHANISMS:
        return [f"--mechanism must be one of {list(MECHANISMS)}, got {mechanism!r}"]
    errors: list[str] = []
    given = _given_flags(args, _CARTRIDGE_FLAGS)
    if mechanism != "kv_cartridge" and given:
        errors.append(f"{', '.join(given)} need --mechanism kv_cartridge")
    sparse_given = _given_flags(args, _SPARSE_FLAGS)
    if mechanism != "sparse" and sparse_given:
        errors.append(f"{', '.join(sparse_given)} need --mechanism sparse")
    if mechanism == "sparse":
        return errors + _sparse_flag_errors(args)
    if mechanism != "kv_cartridge":
        return errors
    need = "--mechanism kv_cartridge needs"
    if str(getattr(args, "stage_isolation", "none")) != "route":
        errors.append(f"{need} --stage-isolation route (one cartridge slot per routed stage block)")
    if int(getattr(args, "isolation_rank", 4)) != 1:
        errors.append(
            f"{need} --isolation-rank 1 (each later stage grows exactly one slot), "
            f"got {getattr(args, 'isolation_rank', 4)}"
        )
    if int(getattr(args, "adapter_rank", 4)) != 1:
        errors.append(
            f"{need} --adapter-rank 1 (v0 is one empty slot), got {getattr(args, 'adapter_rank', 4)}"
        )
    penalty = getattr(args, "repetition_penalty", None)
    if penalty is None or float(penalty) != 1.0:
        errors.append(
            f"{need} --repetition-penalty 1.0 (a penalty would hit the doc teacher's in-prompt "
            f"doc tokens but not the cartridge's), got {penalty}"
        )
    if float(getattr(args, "distill_weight", 0.0) or 0.0) != 0.0:
        errors.append(
            f"{need} --distill-weight 0 (the cartridge ignores LoRA's KL term, and "
            "--cartridge-train kl distils from its own doc teacher)"
        )
    if bool(getattr(args, "distill_measure", False)):
        errors.append(
            "--mechanism kv_cartridge does not support --distill-measure (its tune "
            "measures no LoRA distillation KL)"
        )
    if bool(getattr(args, "isolation_lr_compensation", True)):
        errors.append(
            f"{need} --no-isolation-lr-compensation (the lora_B lr scale means nothing for a slot)"
        )
    if not getattr(args, "stream_from", None):
        errors.append(
            f"{need} --stream-from <LoRA route run summary.json> (the same stream pairs, and its "
            "frozen block, practice and routers are checked against that run)"
        )
    try:
        _cartridge_config(args)
    except (TypeError, ValueError) as exc:
        errors.append(f"--cartridge-*: {exc}")
    return errors


def _sparse_flag_errors(args) -> list[str]:
    """``--mechanism sparse``: one slot per stage at rank 1 (v0 is one empty
    slot), pinned to a LoRA run (``--stream-from``) like a cartridge arm.  The
    LoRA distillation / replay / anchor / distill-measure knobs apply to it."""
    need = "--mechanism sparse needs"
    errors: list[str] = []
    isolation = str(getattr(args, "stage_isolation", "none"))
    if isolation not in ("grow_mask", "route"):
        errors.append(
            f"{need} --stage-isolation grow_mask or route (one disjoint slot per stage), "
            f"got {isolation}"
        )
    if int(getattr(args, "isolation_rank", 4)) != 1:
        errors.append(
            f"{need} --isolation-rank 1 (each later stage grows exactly one slot), "
            f"got {getattr(args, 'isolation_rank', 4)}"
        )
    if int(getattr(args, "adapter_rank", 4)) != 1:
        errors.append(
            f"{need} --adapter-rank 1 (v0 is one empty slot), got {getattr(args, 'adapter_rank', 4)}"
        )
    if bool(getattr(args, "isolation_lr_compensation", True)):
        errors.append(
            f"{need} --no-isolation-lr-compensation (the lora_B lr scale means nothing for a slot)"
        )
    if not getattr(args, "stream_from", None):
        errors.append(
            f"{need} --stream-from <LoRA run summary.json> (the same stream pairs, and its frozen "
            "block and practice are checked against that run)"
        )
    rank = getattr(args, "sparse_budget_rank", None)
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
        errors.append(f"--sparse-budget-rank must be an integer >= 1, got {rank!r}")
    scale = getattr(args, "sparse_budget_scale", None)
    if scale is not None and not (math.isfinite(float(scale)) and float(scale) > 0.0):
        errors.append(f"--sparse-budget-scale must be finite and > 0, got {scale!r}")
    cap = getattr(args, "sparse_col_cap", None)
    if cap is not None and not (math.isfinite(float(cap)) and float(cap) >= 0.0):
        errors.append(f"--sparse-col-cap must be finite and >= 0 (0 = uncapped), got {cap!r}")
    if not errors:
        try:
            _sparse_config(args)
        except (TypeError, ValueError) as exc:
            errors.append(f"--sparse-*: {exc}")
    return errors


def _sparse_mechanism_config(sparse_cfg: SparseConfig, target_modules, values_per_slot: int) -> dict:
    """``payload["config"]`` entries of a sparse run."""
    return {
        "mechanism": "sparse",
        "target_modules": list(target_modules),
        "sparse_select": str(sparse_cfg.select),
        "sparse_budget_rank": int(sparse_cfg.budget_rank),
        "sparse_budget_scale": float(sparse_cfg.budget_scale),
        "sparse_col_cap": float(sparse_cfg.col_cap),
        "sparse_decode": str(sparse_cfg.decode),
        "sparse": sparse_cfg.to_dict(),
        "sparse_values_per_slot": int(values_per_slot),
    }


def _sparse_init_kind_error(path) -> str | None:
    """``--mechanism sparse --init-adapter``: the file must be a sparse_delta
    adapter (a LoRA file would otherwise reach the sparse loader)."""
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        first = (str(exc).strip().splitlines() or [""])[0]
        return f"--init-adapter {path}: cannot be read ({type(exc).__name__}: {first})"
    kind = payload.get("kind") if isinstance(payload, dict) else None
    if kind != SPARSE_KIND:
        return (
            f"--mechanism sparse needs a {SPARSE_KIND} --init-adapter, got kind {kind!r} "
            f"({path}: a LoRA file has no kind)"
        )
    return None


def _check_sparse_slots(backbone, runner) -> list[dict]:
    """sparse, after each ``run_once``: the slot layout matches the isolation.

    Every slot pair is disjoint.  ``grow_mask``: every non-empty slot records
    an integer ``meta.stage``; an empty slot is allowed only at index 0 of
    generation 0 (v0) or as the last slot.  ``route``: every slot of every
    recorded stage block was built for that block's stage, and no non-empty
    slot lies outside the blocks.  An empty slot carries no meta.  Raises
    RuntimeError otherwise; returns ``[{index, stage, n_values, digest}]``
    (stage and digest None for an empty slot).
    """
    state = backbone.snapshot_adapter()
    try:
        state.check_disjoint()
    except ValueError as exc:
        raise RuntimeError(f"sparse: {exc}") from exc
    slots = list(state.slots)
    isolation = str(getattr(runner.config, "stage_isolation", "none"))
    out: list[dict] = []
    for index, slot in enumerate(slots):
        if slot is None:
            out.append({"index": index, "stage": None, "n_values": 0, "digest": None})
            continue
        stage = (slot.meta or {}).get("stage")
        if isinstance(stage, bool) or not isinstance(stage, int):
            raise RuntimeError(
                f"sparse: slot {index} holds {slot.n_values()} values but its meta.stage is "
                f"{stage!r} (every trained slot records the stage it was built for)"
            )
        out.append({
            "index": index, "stage": int(stage), "n_values": int(slot.n_values()),
            "digest": str(slot.digest()),
        })
    metas = list(getattr(backbone, "slot_meta", []) or [])
    for index, slot in enumerate(slots):
        if slot is None and index < len(metas) and metas[index]:
            raise RuntimeError(f"sparse: slot {index} is empty but carries meta {metas[index]}")
    if isolation == "route":
        covered: set[int] = set()
        for block in runner._read_stage_blocks():
            stage, start, end = int(block["stage"]), int(block["start"]), int(block["end"])
            for index in range(start, end):
                slot = slots[index] if 0 <= index < len(slots) else None
                built_for = None if slot is None else out[index]["stage"]
                if built_for is None or int(built_for) != stage:
                    what = "is empty" if slot is None else f"was built for stage {built_for}"
                    raise RuntimeError(
                        f"sparse: stage block {block} owns slot {index}, which {what}; "
                        "the slot list and stage_blocks.json disagree"
                    )
                covered.add(index)
        stray = [i for i, slot in enumerate(slots) if slot is not None and i not in covered]
        if stray:
            raise RuntimeError(
                f"sparse: slot(s) {stray} hold values but belong to no recorded stage block"
            )
    else:
        generation = int((runner.store.active_info() or {}).get("generation", 0) or 0)
        for index, slot in enumerate(slots):
            if slot is not None or index == len(slots) - 1:
                continue
            if index == 0 and generation == 0:
                continue
            raise RuntimeError(
                f"sparse: slot {index} of {len(slots)} is empty at generation {generation} "
                "(only v0's slot 0 or the last slot may be empty under grow_mask)"
            )
    return out


def _mechanism_config(cart_cfg: CartridgeConfig) -> dict:
    """``payload["config"]`` entries of a kv_cartridge run (a LoRA run adds none)."""
    return {
        "mechanism": "kv_cartridge",
        "target_modules": [],
        "cartridge_init": str(cart_cfg.init),
        "cartridge_p": int(cart_cfg.p),
        "cartridge_train": str(cart_cfg.train),
        "cartridge_max_queries": int(cart_cfg.max_queries),
        "cartridge": cart_cfg.to_dict(),
    }


def _check_slot_stages(backbone, runner) -> list[dict]:
    """kv_cartridge, after each ``run_once``: every slot of every recorded
    stage block was built for that block's stage, and no slot outside the
    blocks holds a cartridge.  Raises RuntimeError otherwise.

    The stage a slot was built for comes from the runner (``tune(stage=)``),
    never from the slot index: when stage A is rejected, stage B owns slot 0.
    """
    slots = list(backbone.slots)
    covered: set[int] = set()
    out: list[dict] = []
    for block in runner._read_stage_blocks():
        stage, start, end = int(block["stage"]), int(block["start"]), int(block["end"])
        digests: list[str] = []
        for index in range(start, end):
            slot = slots[index] if 0 <= index < len(slots) else None
            built_for = None if slot is None else (getattr(slot, "meta", None) or {}).get("stage")
            if built_for is None or int(built_for) != stage:
                state = "is empty" if slot is None else f"was built for stage {built_for}"
                raise RuntimeError(
                    f"kv_cartridge: stage block {block} owns slot {index}, which {state}; "
                    "the slot list and stage_blocks.json disagree"
                )
            covered.add(index)
            digests.append(str(slot.digest()))
        out.append({"stage": stage, "start": start, "end": end, "slot_digests": digests})
    stray = [i for i, slot in enumerate(slots) if slot is not None and i not in covered]
    if stray:
        raise RuntimeError(
            f"kv_cartridge: slot(s) {stray} hold a cartridge but belong to no recorded stage block"
        )
    return out


# Parity of a kv_cartridge run (or a LoRA run with --stream-parity) with its
# --stream-from source run.  The arm is
# only comparable with the LoRA route run it is pinned to if everything that
# does not depend on the mechanism is the same: the frozen block (v0 is the
# plain sdpa model, so frozen generations and scores must match bit for bit),
# the practice exercises sampled before the first sleep cycle (under v0) and
# the routers (built from the episode prompts and the general pairs).  Checks
# whose inputs depend on the mechanism (later practice, and the routers once
# that practice differed) are recorded but not enforced.  Only fields the source run
# recorded are compared; a field the source has and this run lacks is a
# mismatch (a flag differs between the runs).  A run without a router
# (--stage-isolation other than route) records the router checks as
# ``skipped``: the route source has routers it cannot have.
class StreamParityError(RuntimeError):
    """A run with stream parity on (--mechanism kv_cartridge, or a LoRA run with
    --stream-parity) diverged from its --stream-from source run."""


_ABSENT = object()
# The checks ``_router_parity_records`` makes, in its order (``skipped`` records
# of a run without a router name the same checks).
_ROUTER_PARITY_CHECKS = ("sleep_cycles[].router.fingerprint", "routing.router.fingerprint")


def _stream_parity_on(args) -> bool:
    """Every non-LoRA mechanism with --stream-from; a LoRA run only with
    --stream-parity (opt-in, so a LoRA --stream-from run checks nothing)."""
    if not getattr(args, "stream_from", None):
        return False
    return _mechanism(args) != "lora" or bool(getattr(args, "stream_parity", False))


def _load_parity_source(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dig(data, *path):
    """``data[path[0]][path[1]]...``, or ``_ABSENT`` when any key is missing."""
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return _ABSENT
        data = data[key]
    return data


def _lift(fn, value):
    return _ABSENT if value is _ABSENT else fn(value)


def _parity_short(value) -> str:
    text = "<absent>" if value is _ABSENT else json.dumps(value, sort_keys=True)
    return text if len(text) <= 160 else text[:157] + "..."


def _parity_diff(src, cur, *, limit: int = 6) -> list[str]:
    """The first differing entries of two JSON values, as readable lines."""
    out: list[str] = []
    if isinstance(src, dict) and isinstance(cur, dict):
        for key in sorted(set(src) | set(cur), key=str):
            a, b = src.get(key, _ABSENT), cur.get(key, _ABSENT)
            if a != b:
                out.append(f"{key}: source {_parity_short(a)} != run {_parity_short(b)}")
    elif isinstance(src, list) and isinstance(cur, list):
        if len(src) != len(cur):
            out.append(f"length: source {len(src)} != run {len(cur)}")
        for i, (a, b) in enumerate(zip(src, cur)):
            if a != b:
                out.append(f"[{i}]: source {_parity_short(a)} != run {_parity_short(b)}")
    else:
        out.append(f"source {_parity_short(src)} != run {_parity_short(cur)}")
    if len(out) > limit:
        out = out[:limit] + [f"... {len(out) - limit} more"]
    return out


def _parity_record(where: str, check: str, source_value, run_value, *, enforce: bool = True) -> dict:
    """One check: ``match``, ``mismatch`` (with ``detail``) or ``absent_in_source``.

    ``enforce=False`` (a check whose inputs already depend on the mechanism)
    records a difference as ``mechanism_dependent`` instead of ``mismatch``,
    so it never stops the run, and marks the record ``enforced: False``.
    """
    record: dict = {"where": str(where), "check": str(check)}
    if not enforce:
        record["enforced"] = False
    differs = "mismatch" if enforce else "mechanism_dependent"
    if source_value is _ABSENT:
        record["status"] = "absent_in_source"
        return record
    if run_value is _ABSENT:
        record["status"] = differs
        record["detail"] = ["the source run recorded it, this run did not (a flag differs?)"]
        return record
    src = json.loads(json.dumps(_jsonable(source_value)))
    cur = json.loads(json.dumps(_jsonable(run_value)))
    # Canonical JSON text as the fallback: NaN == NaN, float bits otherwise exact.
    if src == cur or json.dumps(src, sort_keys=True) == json.dumps(cur, sort_keys=True):
        record["status"] = "match"
    else:
        record["status"] = differs
        record["detail"] = _parity_diff(src, cur)
    return record


def _code_rows(rows) -> list:
    return [[r.get("task_id"), r.get("code")] for r in rows or []]


def _probe_view(probe) -> dict:
    """A coding-probe result as compared: pass counts, the per-problem pass
    vector and ``canonical_nll``, compared exactly (reruns of the frozen
    block on the 4-bit GPU reproduce it bit for bit, and v0 is the plain
    model, so any difference means v0 is not the frozen model).  Error
    texts are not compared."""
    return {
        "passed": probe.get("passed"),
        "total": probe.get("total"),
        "rows": [[r.get("task_id"), bool(r.get("passed"))] for r in probe.get("rows") or []],
        "canonical_nll": probe.get("canonical_nll"),
    }


def _nll_abs_diff(src, cur) -> float | None:
    try:
        a, b = float(src["canonical_nll"]), float(cur["canonical_nll"])
    except (KeyError, TypeError, ValueError):
        return None
    return float(abs(a - b)) if np.isfinite(a) and np.isfinite(b) else None


def _frozen_parity_records(source: dict, payload: dict) -> list[dict]:
    """The frozen block: the base retention metrics (teacher-forced scores
    under v0, compared exactly), doc-guard api0/api100 task checks, the
    frozen locked rows' code and the frozen HumanEval gate/audit results
    (pass vectors and canonical_nll, exactly)."""
    where = "frozen"
    records = [
        _parity_record(
            where, "base_retention", _dig(source, "base_retention"), _dig(payload, "base_retention")
        )
    ]
    records += [
        _parity_record(
            where, f"doc_guard.frozen.{key}.task_checks",
            _dig(source, "doc_guard", "frozen", key, "task_checks"),
            _dig(payload, "doc_guard", "frozen", key, "task_checks"),
        )
        for key in ("api0", "api100")
    ]
    records.append(
        _parity_record(
            where, "frozen_locked.rows[task_id, code]",
            _lift(_code_rows, _dig(source, "frozen_locked", "rows")),
            _lift(_code_rows, _dig(payload, "frozen_locked", "rows")),
        )
    )
    for key in ("gate", "audit"):
        src = _dig(source, "coding_probe", "frozen", key)
        cur = _dig(payload, "coding_probe", "frozen", key)
        record = _parity_record(
            where, f"coding_probe.frozen.{key}[passed, rows, canonical_nll]",
            _lift(_probe_view, src), _lift(_probe_view, cur),
        )
        if src is not _ABSENT and cur is not _ABSENT:
            diff = _nll_abs_diff(src, cur)
            if diff is not None:
                record["canonical_nll_abs_diff"] = diff
        records.append(record)
    return records


def _source_stage_entry(source: dict, stage: int):
    history = _dig(source, "nme", "stage_history")
    for entry in history if isinstance(history, list) else []:
        if int(entry.get("stage", -1)) == int(stage):
            return entry
    return _ABSENT


def _practice_accepted(practice) -> list:
    """(task_id, solution) of a stage's accepted practice exercises; [] when
    the stage ran no practice (or skipped it)."""
    return [[a.get("task_id"), a.get("solution")] for a in (practice or {}).get("accepted") or []]


def _practice_parity_records(
    source: dict, stage: int, practice_report: dict | None, *, enforce: bool = True
) -> list[dict]:
    """Checked right after practice, before the sleep cycle spends time on it.

    Only practice that ran before any sleep cycle of this run is enforced
    (``enforce``): it samples v0, the plain model in both arms.  Later
    practice samples the promoted blocks (LoRA vs cartridge slots), so a
    difference there is recorded as ``mechanism_dependent``, not a mismatch.
    """
    entry = _source_stage_entry(source, stage)
    src = _lift(lambda e: _practice_accepted(e.get("practice")), entry)
    return [
        _parity_record(
            f"stage {int(stage)} practice", "practice.accepted[task_id, solution]",
            src, _practice_accepted(practice_report), enforce=enforce,
        )
    ]


def _router_fingerprints(cycles) -> list:
    return [(c.get("router") or {}).get("fingerprint") for c in cycles or []]


def _router_parity_records(source: dict, stage: int, entry: dict, *, enforce: bool = True) -> list[dict]:
    """The router of each of the stage's sleep cycles (installed at its start)
    and the one the routing report read after it.  The router's keys are the
    logged episode prompts, practice episodes included: once a stage's
    (mechanism-dependent) practice differed from the source run, its router
    and every later one are not enforced (``enforce=False``)."""
    where = f"stage {int(stage)} router"
    src_entry = _source_stage_entry(source, stage)
    src_cycles = _ABSENT
    if src_entry is not _ABSENT and any("router" in c for c in src_entry.get("sleep_cycles") or []):
        src_cycles = _router_fingerprints(src_entry.get("sleep_cycles"))
    src_routing = _lift(lambda e: _dig(e, "routing", "router", "fingerprint"), src_entry)
    return [
        _parity_record(
            where, "sleep_cycles[].router.fingerprint",
            src_cycles, _router_fingerprints(entry.get("sleep_cycles")), enforce=enforce,
        ),
        _parity_record(
            where, "routing.router.fingerprint",
            src_routing, _dig(entry, "routing", "router", "fingerprint"), enforce=enforce,
        ),
    ]


def _router_parity_skipped(stage: int, isolation: str) -> list[dict]:
    """The router checks of a run without a router (``--stage-isolation`` other
    than route, e.g. a LoRA grow_mask arm pinned to a route run): recorded as
    ``skipped``, never compared (the source's routers have no counterpart)."""
    return [
        {
            "where": f"stage {int(stage)} router",
            "check": check,
            "status": "skipped",
            "reason": f"no router (--stage-isolation {isolation})",
        }
        for check in _ROUTER_PARITY_CHECKS
    ]


def _apply_parity(
    payload: dict, out_path: Path, source_path, where: str, records: list[dict],
    *, mechanism: str = "kv_cartridge",
) -> None:
    """Record the checks in ``payload["stream_parity"]``, save the summary and
    raise ``StreamParityError`` on any mismatch (``mechanism_dependent`` and
    ``skipped`` records are kept and printed, never raised on).  ``mechanism``
    names the run in the error (the default is the message of the runs that
    predate ``--stream-parity``)."""
    block = payload.setdefault("stream_parity", {"source": str(source_path), "checks": []})
    block["checks"].extend(records)
    block["n_mismatches"] = int(sum(1 for r in block["checks"] if r["status"] == "mismatch"))
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(
        f"  stream parity ({where}) vs {source_path}: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
        flush=True,
    )
    for record in records:
        if record["status"] == "mechanism_dependent":
            print(
                f"  note: stream parity {record['where']} {record['check']} differs from the "
                "source run (not enforced: it depends on the mechanism's promoted blocks)",
                flush=True,
            )
    bad = [r for r in records if r["status"] == "mismatch"]
    if bad:
        block["failed_at"] = str(where)
    _save_summary(out_path, payload)
    if bad:
        lines = [f"{r['check']}: " + "; ".join(r.get("detail") or []) for r in bad]
        raise StreamParityError(
            f"--stream-from {source_path}: this {mechanism} run diverged from its source "
            f"run at {where}:\n  " + "\n  ".join(lines)
        )


def _mechanism_report(args, tune_attempts: list[dict]) -> tuple[dict, list[str]]:
    """Did the requested opt-in mechanisms ever act?  -> (flags, warnings).

    Isolation and distillation need a previously promoted adapter; in a run
    where nothing was promoted before the last stage they silently never
    apply and the run is just the baseline again.  The flags make that visible
    at the top of the summary instead of only inside the attempt entries.
    """
    flags: dict = {}
    warnings: list[str] = []

    def _any(key: str, field: str) -> bool:
        return any(bool((a.get(key) or {}).get(field)) for a in tune_attempts)

    mode = str(getattr(args, "stage_isolation", "none"))
    if mode != "none":
        flags["isolation_requested"] = True
        flags["isolation_applied_any"] = _any("isolation", "applied")
        flags["isolation_attempts_applied"] = int(
            sum(1 for a in tune_attempts if (a.get("isolation") or {}).get("applied"))
        )
        if mode == "route":
            # A first block (nothing promoted before it) is trained unmasked
            # but still routed at inference, so "applied" (a grow + training
            # mask) understates what route did.
            flags["route_blocks_trained"] = int(
                sum(1 for a in tune_attempts if (a.get("isolation") or {}).get("block"))
            )
        routed = mode == "route" and flags.get("route_blocks_trained", 0) > 0
        if not flags["isolation_applied_any"] and not routed:
            reasons = sorted(
                {str((a.get("isolation") or {}).get("reason")) for a in tune_attempts}
            )
            warnings.append(
                f"--stage-isolation {args.stage_isolation} never applied "
                f"(reasons: {reasons}); this run is a shared-subspace baseline"
            )
    weight = float(getattr(args, "distill_weight", 0.0))
    if weight > 0.0:
        flags["distill_requested"] = True
        flags["distill_applied_any"] = _any("distill", "applied")
        if not flags["distill_applied_any"]:
            warnings.append(
                f"--distill-weight {weight} never applied (no promoted or general pairs to "
                "distill from at any tune); this run is an undistilled baseline"
            )
    if weight > 0.0 or bool(getattr(args, "distill_measure", False)):
        flags["distill_measured_any"] = _any("distill", "measured")
        if bool(getattr(args, "distill_measure", False)) and not flags["distill_measured_any"]:
            warnings.append(
                "--distill-measure recorded nothing (no promoted or general pairs at any tune)"
            )
    return flags, warnings


def _practice_config(args) -> dict:
    """Practice-task flags (all optional on ``args``; 0 tasks = feature off)."""
    n_tasks = int(getattr(args, "practice_tasks", 0) or 0)
    max_samples = int(getattr(args, "practice_max_samples", 0) or 0)
    members = getattr(args, "practice_members", "") or ""
    if not isinstance(members, str):
        members = ",".join(str(m) for m in members)
    return {
        "practice_tasks": n_tasks,
        "practice_temperature": float(getattr(args, "practice_temperature", 0.8)),
        "practice_attempts_per_member": int(getattr(args, "practice_attempts_per_member", 2)),
        "practice_max_new_tokens": int(getattr(args, "practice_max_new_tokens", 1400)),
        "practice_leak_threshold": float(getattr(args, "practice_leak_threshold", 0.9)),
        # 0 = auto: at most 3 sampled candidates per requested practice task.
        "practice_max_samples": max_samples if max_samples > 0 else 3 * n_tasks,
        # wall-time cap per stage, checked between generate calls (0 = none)
        "practice_max_seconds": float(getattr(args, "practice_max_seconds", 900.0) or 0.0),
        "practice_members": [m.strip() for m in members.split(",") if m.strip()],
        "practice_member_order": str(getattr(args, "practice_member_order", "least_used")),
        "practice_scale_steps": bool(getattr(args, "practice_scale_steps", False)),
        "practice_exclude_from_replay": bool(
            getattr(args, "practice_exclude_from_replay", False)
        ),
    }


def _practice_mode(args) -> str:
    """member: one fixed format example per request; variation: each request
    varies one of the stage's solved stream exercises."""
    mode = str(getattr(args, "practice_mode", "member") or "member")
    if mode not in ("member", "variation"):
        raise ValueError(f"--practice-mode must be member or variation, got {mode!r}")
    return mode


def _practice_stages(args) -> list[int] | None:
    """Stages that get practice tasks; ``None`` (flag not given) = every stage."""
    raw = getattr(args, "practice_stages", "") or ""
    if isinstance(raw, str):
        raw = [x for x in raw.split(",") if x.strip()]
    stages: list[int] = []
    for item in raw:
        try:
            stage = int(str(item).strip())
        except ValueError:
            raise ValueError(
                f"--practice-stages must be comma-separated stage indices, got {item!r}"
            ) from None
        if not 0 <= stage < len(REPO_API_FAMILIES):
            raise ValueError(
                f"--practice-stages: stage {stage} is outside [0, {len(REPO_API_FAMILIES) - 1}]"
            )
        if stage not in stages:
            stages.append(stage)
    return sorted(stages) or None


def _old_stage_pairs(args) -> str:
    """--old-stage-pairs, defaulting to drop under --stage-isolation grow_mask
    or route (which need it) and keep otherwise."""
    value = getattr(args, "old_stage_pairs", None)
    if value is None:
        masked = str(getattr(args, "stage_isolation", "none")) in ("grow_mask", "route")
        return "drop" if masked else "keep"
    return str(value)


def _log_candidate_locked(args) -> bool:
    """Diagnostic: score every tuned candidate on the locked tasks."""
    return bool(getattr(args, "log_candidate_locked", False))


def _save_candidate_adapters(args) -> bool:
    """Diagnostic (with --log-candidate-locked): keep every scored candidate."""
    return bool(getattr(args, "save_candidate_adapters", False))


def _practice_no_train(args) -> bool:
    """Generate practice tasks but leave them out of training (a control that
    keeps the process history of a practice run)."""
    return bool(getattr(args, "practice_no_train", False))


def _check_practice_flags(args, stage_ids: list[int]) -> None:
    """Reject practice flags that cannot take effect in this run."""
    n_tasks = _practice_config(args)["practice_tasks"]
    stages = _practice_stages(args)
    if n_tasks <= 0:
        given = [
            flag for flag, on in (
                ("--practice-mode variation", _practice_mode(args) != "member"),
                ("--practice-stages", stages is not None),
                ("--practice-no-train", _practice_no_train(args)),
            ) if on
        ]
        if given:
            raise ValueError(f"{', '.join(given)} needs --practice-tasks > 0")
        return
    if stages is not None and not set(stages) & set(stage_ids):
        raise ValueError(
            f"--practice-stages {stages} names no stage this run tunes (stages {stage_ids})"
        )


def _practice_enabled(args, stage: int) -> bool:
    """Whether this stage generates practice tasks."""
    if _practice_config(args)["practice_tasks"] <= 0:
        return False
    stages = _practice_stages(args)
    return stages is None or int(stage) in stages


def _tune_steps_by_stage(args) -> list[int]:
    raw = getattr(args, "tune_steps_by_stage", "") or ""
    if isinstance(raw, str):
        raw = [x for x in raw.split(",") if x.strip()]
    return [int(x) for x in raw]


def _stage_tune_steps(
    args, stage_index: int, *, n_stream_pairs: int, n_practice_pairs: int, n_stream_tasks: int
) -> int | None:
    """Tune steps for one stage, or None to keep ``--tune-steps`` untouched.

    ``--tune-steps-by-stage`` (explicit list, e.g. for a steps-matched
    practice-off control) wins.  ``--practice-scale-steps`` keeps the steps per
    task pair of the practice-off run: ``tune_steps * (stream + practice) /
    stream`` (rounded up), so added practice pairs do not dilute the stream
    pairs.
    """
    explicit = _tune_steps_by_stage(args)
    if explicit:
        if stage_index >= len(explicit):
            raise ValueError(
                f"--tune-steps-by-stage has {len(explicit)} entries, need one per stage"
            )
        return int(explicit[stage_index])
    if _practice_config(args)["practice_scale_steps"] and n_practice_pairs > 0:
        base = int(n_stream_pairs) if int(n_stream_pairs) > 0 else max(1, int(n_stream_tasks))
        total = int(n_stream_pairs) + int(n_practice_pairs)
        return int(-(-int(args.tune_steps) * total // base))
    return None


def _generate_practice_episodes(
    backbone,
    suite: dict,
    verifier: RealPytestVerifier,
    args,
    stage: int,
    episodes_path: Path,
    stream_solutions: list[str],
    solved_examples: list[tuple] | None = None,
) -> dict:
    """Wake-time practice: self-generated, pytest-verified extra sleep pairs.

    Runs with the currently active adapter and the API source in the prompt
    (the same information the wake prompt has).  Held-out tasks (dev,
    probation, locked of all stages) only feed the leak guard.
    """
    pcfg = _practice_config(args)
    surface = api_surface(int(stage))
    members = [m for m in pcfg["practice_members"] if m in surface] or None
    # With --extended-dev the extra dev tasks gate edits too, and with
    # --doc-guard they are part of the doc guard's task set, so the leak
    # guard must also keep practice exercises away from them.
    extra_dev = make_repo_api_extra_dev() if _doc_guard_on(args) else _extra_dev_tasks(args)
    extra_heldout = [t for s in sorted(extra_dev) for t in extra_dev[s]]
    practice, report = generate_practice_tasks(
        backbone,
        int(stage),
        verifier,
        heldout_tasks=heldout_tasks_of(suite) + extra_heldout,
        train_tasks=list(suite["train"]),
        max_tasks=pcfg["practice_tasks"],
        attempts_per_member=pcfg["practice_attempts_per_member"],
        temperature=pcfg["practice_temperature"],
        seed=int(args.seed) + 1000 * (int(stage) + 1),
        max_new_tokens=pcfg["practice_max_new_tokens"],
        batch_size=int(args.batch_size),
        leak_threshold=pcfg["practice_leak_threshold"],
        seen_solutions=stream_solutions,
        members=members,
        member_order=pcfg["practice_member_order"],
        solved_examples=(
            list(solved_examples or []) if _practice_mode(args) == "variation" else []
        ),
        max_samples=pcfg["practice_max_samples"],
        max_seconds=pcfg["practice_max_seconds"],
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    episode_ids: list[str] = []
    trained = not _practice_no_train(args)
    if trained:
        for item in practice:
            ep = practice_episode(backbone, item)
            append_episode(episodes_path, ep)
            episode_ids.append(ep.episode_id)
    # ``episode_ids`` lists the practice episodes the stage tunes on; with
    # --practice-no-train the accepted exercises are generated and recorded
    # (``accepted``) but never written to the episode log.
    report["episode_ids"] = episode_ids
    report["trained"] = bool(trained)
    return report


def run_nme(
    backbone,
    suite: dict,
    verifier: RealPytestVerifier,
    args,
    stage_ids: list[int],
    retention_ctx: dict,
    v0,
    out_dir: Path,
    payload: dict,
    out_path: Path,
) -> dict:
    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state_dir = out_dir / "idle_sleep_state"
    episodes_path = out_dir / "sleep_episodes.jsonl"
    if state_dir.exists():
        shutil.rmtree(state_dir)
    if episodes_path.exists():
        episodes_path.unlink()
    # --save-candidate-adapters output of an earlier run in this out dir.
    candidates_dir = out_dir / "candidate_adapters"
    if candidates_dir.exists():
        shutil.rmtree(candidates_dir)
    doc_ctx = _doc_guard_ctx(args, suite)
    doc_reference = None
    if doc_ctx is not None:
        doc_reference = _frozen_doc_guard(backbone, doc_ctx, verifier, args, payload)["api100"]
    runner = _build_runner(
        backbone,
        args,
        state_dir=state_dir,
        episodes_path=episodes_path,
        suite=suite,
        verifier=verifier,
        retention_ctx=retention_ctx,
        stage_ids=stage_ids,
        doc_guard_reference=doc_reference,
    )
    coding_ctx = _coding_probe_ctx(args)
    frozen_coding = (payload.get("coding_probe") or {}).get("frozen") or {}
    if coding_ctx is not None and frozen_coding.get("gate"):
        # The run starts from v0, which the caller already probed: reuse it
        # instead of generating the gate subset a second time.
        runner._store_coding_probe("v0", frozen_coding["gate"])
    prior_examples: dict[int, str] = {}
    stage_history: list[dict] = []
    stage_rows: dict[int, list[dict]] = {}
    all_solve_records: list[dict] = []
    last_eval: dict = {"rows": [], "summary": {}, "retention": {}}
    last_api100: dict | None = None
    active_name = "v0"

    # Opt-in: start from a saved promoted adapter and/or skip early stages.
    start_stage = int(getattr(args, "start_stage", 0) or 0)
    if start_stage < 0 or start_stage >= len(stage_ids):
        raise ValueError(
            f"--start-stage {start_stage} out of range for {len(stage_ids)} stages"
        )
    init_info = _seed_initial_adapter(backbone, runner, args)
    if init_info is not None:
        active_name = str(init_info["active"])
    skipped = list(stage_ids[:start_stage])
    if skipped:
        init_summary = getattr(args, "init_summary", None)
        if init_summary:
            prior_examples.update(_prior_examples_from_summary(Path(init_summary), skipped))
        missing = [s for s in skipped if s not in prior_examples]
        if missing:
            print(
                f"WARNING: no retrieval example for skipped stage(s) {missing} "
                "(pass --init-summary <source run summary.json>); later stream "
                "solves see fewer style references than in a full run",
                flush=True,
            )
        # Locked rows of the skipped stages under the starting adapter are the
        # "after learning" reference for backward transfer.
        ev0 = _evaluate_locked(
            backbone, tasks_for_stages(suite["locked"], skipped), verifier, args, retention_ctx
        )
        stage_rows[skipped[-1]] = ev0["rows"]
        init_info = dict(init_info or {"adapter": None, "active": active_name})
        init_info.update(
            {
                "start_stage": int(start_stage),
                "skipped_stages": [int(s) for s in skipped],
                "retrieval_example_stages": sorted(int(k) for k in prior_examples),
                "locked_before": {"summary": ev0["summary"], "rows": ev0["rows"]},
            }
        )
        print(_fmt_eval(f"start ({active_name}) locked on skipped stages", ev0["summary"]), flush=True)

    stream_from = getattr(args, "stream_from", None)
    pinned_stream = _pinned_stream_records(Path(stream_from)) if stream_from else {}
    # --mechanism kv_cartridge: slot/stage bookkeeping checks and parity with
    # the --stream-from source run (practice and routers, per stage).
    cartridge = _mechanism(args) == "kv_cartridge"
    sparse = _mechanism(args) == "sparse"
    parity_source = _load_parity_source(stream_from) if _stream_parity_on(args) else None
    # Practice before this run's first sleep cycle samples v0 (enforced);
    # later practice samples the promoted blocks, and once such practice
    # differed from the source run, so do the routers built from it.
    slept_once = False
    practice_diverged = False

    stop_after = getattr(args, "stop_after_stage", None)
    for idx, stage in enumerate(stage_ids):
        if idx < start_stage:
            continue
        if stop_after is not None and idx > int(stop_after):
            # Diagnostic: later stages are not solved, tuned or evaluated.
            break
        stage_t0 = time.perf_counter()
        stream_tasks = tasks_for_stages(suite["train"], [stage])
        task_by_id = {t.task_id: t for t in stream_tasks}
        pinned = int(stage) in pinned_stream
        if stream_from and not pinned:
            raise ValueError(f"--stream-from {stream_from} has no stream records for stage {stage}")
        if pinned:
            records = pinned_stream[int(stage)]
            got = [r.get("task_id") for r in records]
            want = [t.task_id for t in stream_tasks]
            if got != want:
                raise ValueError(
                    f"--stream-from {stream_from} stage {stage}: task ids {got} "
                    f"do not match this suite's stream tasks {want}"
                )
            gen_s, peak = 0.0, 0.0
        else:
            if getattr(runner, "router", None) is not None:
                # Which installed route (the previous stages' router) served
                # the stream solve and its retries.
                runner._route_counts = {}
            records, gen_s, peak = solve_repo_api_tasks(
                backbone,
                stream_tasks,
                verifier,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                retry_attempts=int(args.retry_attempts),
                retrieval_examples=prior_examples,
                normalize_feedback=bool(getattr(args, "normalize_feedback", False)),
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        all_solve_records.extend(records)
        logged_ids: list[str] = []
        n_exact_reference = 0
        for rec in records:
            if not rec["visible_passed"]:
                continue
            task = task_by_id[rec["task_id"]]
            # Context distillation: solve with the API source + visible tests
            # (wake prompt), but log/train the sleep pair with the API source
            # and visible tests stripped so it matches the held-out context.
            prompt = build_repo_api_sleep_prompt(backbone, task)
            completion = f"```python\n{rec['code'].strip()}\n```"
            exact_ref = rec["code"].strip() == task.reference_code.strip()
            if exact_ref:
                n_exact_reference += 1
            ep = SleepEpisode(
                episode_id=new_episode_id(task.task_id),
                task_id=task.task_id,
                stage=int(stage),
                prompt=prompt,
                completion=completion,
                diff=make_patch_diff(
                    task.buggy_code, rec["code"], filename=f"{task.function_name}.py"
                ),
                verifier_pass=True,
                verifier_score=float(rec["score"]),
                verifier_tests_passed=int(rec["tests_passed"]),
                verifier_tests_total=int(rec["tests_total"]),
                source="repo_api_stream",
                metadata={
                    "family": task.family,
                    "variant": int(task.variant),
                    "attempts": int(rec["attempts"]),
                    "visible_history": list(rec["visible_history"]),
                    "hidden_passed": bool(rec["passed"]),
                    "exact_reference_match": bool(exact_ref),
                    "context_distilled": True,
                    "wake_prompt_had_api": bool(task.api_excerpt),
                },
            )
            append_episode(episodes_path, ep)
            logged_ids.append(ep.episode_id)
        if logged_ids:
            rec0 = next(r for r in records if r["visible_passed"])
            prior_examples[int(stage)] = format_retrieval_example(rec0["code"])
        from nme.hybrid_repo_api import summarize_repo_api_rows

        solve_summary = summarize_repo_api_rows(records)
        solve_summary.update(
            {
                "mean_attempts": float(np.mean([r["attempts"] for r in records]))
                if records
                else 0.0,
                "n_retried": int(sum(1 for r in records if r["attempts"] > 1)),
                "n_first_attempt_visible_pass": int(
                    sum(1 for r in records if r["visible_history"] and r["visible_history"][0])
                ),
                "n_visible_verified": int(len(logged_ids)),
                "n_exact_reference_match": int(n_exact_reference),
                "verified_episode_ids": logged_ids,
                "generation_seconds": float(gen_s),
                "peak_vram_gb": float(peak),
                "pinned_from": str(stream_from) if pinned else None,
            }
        )
        if not pinned and getattr(runner, "router", None) is not None:
            solve_summary["route_counts"] = dict(sorted(runner._route_counts.items()))
        print(
            f"\n=== repo-API stage {stage} ({REPO_API_FAMILIES[stage]}) === stream visible "
            f"verified {len(logged_ids)}/{len(stream_tasks)} "
            f"(hidden pass {solve_summary['task_pass_rate']*100:.0f}%, "
            f"mean attempts {solve_summary['mean_attempts']:.1f}, {gen_s:.1f}s gen)"
            + (f" [pinned from {stream_from}]" if pinned else ""),
            flush=True,
        )

        practice_report = None
        practice_skipped = None
        solved_examples = [
            (task_by_id[rec["task_id"]], rec["code"])
            for rec in records if rec["visible_passed"]
        ]
        if (
            _practice_enabled(args, int(stage))
            and _practice_mode(args) == "variation"
            and not solved_examples
        ):
            # Without a solved stream exercise there is nothing to vary; do
            # not fall back to member mode under a run labelled "variation".
            practice_skipped = "variation mode: no visible-verified stream task"
            print(f"  practice stage {stage}: skipped ({practice_skipped})", flush=True)
        elif _practice_enabled(args, int(stage)):
            # Practice episodes carry this stage's id and are still pending,
            # so the runner tunes on them together with the stream episodes
            # (unless --practice-no-train drops them after generation).
            if getattr(runner, "router", None) is not None:
                runner._route_counts = {}
            practice_report = _generate_practice_episodes(
                backbone, suite, verifier, args, int(stage), episodes_path,
                [rec["code"] for rec in records if rec["visible_passed"]],
                solved_examples=solved_examples,
            )
            if getattr(runner, "router", None) is not None:
                practice_report["route_counts"] = dict(sorted(runner._route_counts.items()))
            print(
                f"  practice stage {stage} ({practice_report['config']['mode']}"
                f"{', not trained on' if not practice_report['trained'] else ''}): "
                f"accepted {practice_report['n_accepted']}/"
                f"{practice_report['requested']} from {practice_report['n_candidates']} candidates "
                f"{ {k: v for k, v in practice_report['outcomes'].items() if v} } "
                f"members covered {len(practice_report['members_covered'])}/"
                f"{len(practice_report['members'])} "
                f"stopped by {practice_report['stopped_by']} "
                f"[{practice_report['wall_seconds']:.1f}s, "
                f"{practice_report['generation_seconds']:.1f}s gen]",
                flush=True,
            )
        if parity_source is not None:
            practice_records = _practice_parity_records(
                parity_source, int(stage), practice_report, enforce=not slept_once
            )
            practice_diverged = practice_diverged or any(
                r["status"] == "mechanism_dependent" for r in practice_records
            )
            _apply_parity(
                payload, out_path, stream_from, f"stage {stage} practice", practice_records,
                mechanism=_mechanism(args),
            )

        stage_steps = _stage_tune_steps(
            args,
            idx,
            n_stream_pairs=len(logged_ids),
            n_practice_pairs=len((practice_report or {}).get("episode_ids", [])),
            n_stream_tasks=len(stream_tasks),
        )
        # Reset every stage so a scaled value never carries over to a later stage.
        runner.config.tune_steps = int(args.tune_steps if stage_steps is None else stage_steps)
        if stage_steps is not None:
            print(f"  tune steps for stage {stage}: {stage_steps}", flush=True)

        cycle = runner.run_once(check_resources=False, allow_grow=None, allow_prune=None)
        slept_once = True
        attempts = cycle.get("tune_attempts", []) if cycle.get("event") == "sleep_cycle" else []
        print(
            f"  sleep stage {stage}: event={cycle.get('event')} "
            f"statuses={[a.get('status') for a in attempts]} "
            f"active {cycle.get('active_before')} -> {cycle.get('active_after')} "
            f"rank {cycle.get('rank_after')} [{cycle.get('wall_seconds', 0):.1f}s]",
            flush=True,
        )
        info = runner.store.active_info() or {}
        active_name = str(info.get("active", active_name))
        slot_stages = _check_slot_stages(backbone, runner) if cartridge else None
        sparse_slots = _check_sparse_slots(backbone, runner) if sparse else None

        seen_locked = tasks_for_stages(suite["locked"], stage_ids[: idx + 1])
        ev = _evaluate_locked(backbone, seen_locked, verifier, args, retention_ctx)
        stage_rows[stage] = ev["rows"]
        last_eval = ev
        ev_api100 = None
        if doc_ctx is not None:
            ev_api100 = _evaluate_locked_api100(backbone, seen_locked, verifier, args)
            last_api100 = ev_api100
        stage_history.append(
            {
                "stage": int(stage),
                "family": REPO_API_FAMILIES[stage],
                "retrieval_used_from_stage": sorted(int(k) for k in prior_examples if k < stage) or [],
                "stream_solve": {**solve_summary, "records": records},
                "sleep_cycles": [cycle],
                "active_after": active_name,
                "rank_after": int(backbone.rank),
                "locked": {"summary": ev["summary"], "rows": ev["rows"]},
                "wall_seconds": float(time.perf_counter() - stage_t0),
            }
        )
        if ev_api100 is not None:
            stage_history[-1]["locked_api100"] = ev_api100
        if practice_report is not None:
            stage_history[-1]["practice"] = practice_report
        if practice_skipped is not None:
            stage_history[-1]["practice_skipped"] = practice_skipped
        if stage_steps is not None:
            stage_history[-1]["tune_steps"] = int(stage_steps)
        if slot_stages is not None:
            stage_history[-1]["slot_stages"] = slot_stages
            stats = getattr(backbone, "cartridge_stats", None)
            if callable(stats):
                # Cumulative forward counts; mixed batches are inexact vs frozen on GPU.
                stage_history[-1]["cartridge_stats"] = stats()
        if sparse_slots is not None:
            stage_history[-1]["sparse_slots"] = sparse_slots
            stats = getattr(backbone, "sparse_stats", None)
            if callable(stats):
                stage_history[-1]["sparse_stats"] = stats()
        routing = _routing_report(backbone, runner, suite, args, retention_ctx)
        if routing is not None:
            stage_history[-1]["routing"] = routing
            print(_fmt_routing(routing), flush=True)
        payload["nme"] = {
            "stage_history": stage_history,
            "stage_rows": {str(k): v for k, v in stage_rows.items()},
            "sleep_history": runner.store.read_history(),
            "active": runner.store.active_info(),
            "episodes_path": str(episodes_path),
            "state_dir": str(state_dir),
        }
        if init_info is not None:
            payload["nme"]["init"] = init_info
        _save_summary(out_path, payload)
        if parity_source is not None:
            isolation = str(getattr(args, "stage_isolation", "none"))
            if isolation == "route":
                router_records = _router_parity_records(
                    parity_source, int(stage), stage_history[-1], enforce=not practice_diverged
                )
            else:
                # No router in this run (a LoRA --stream-parity grow_mask arm):
                # the route source's routers are not compared.
                router_records = _router_parity_skipped(int(stage), isolation)
            _apply_parity(
                payload, out_path, stream_from, f"stage {stage} router", router_records,
                mechanism=_mechanism(args),
            )
        print(_fmt_eval(f"NME stage {stage} cumulative locked", ev["summary"]), flush=True)
        if ev_api100 is not None:
            print(
                _fmt_api100(f"NME stage {stage} locked, API in prompt", ev_api100["summary"]),
                flush=True,
            )

    final_state = backbone.snapshot_adapter(name=f"nme_final_{active_name}")
    backbone.adapter_bank["nme_final"] = final_state
    backbone.save_adapter(final_state, out_dir / "adapter_nme_repo_api_final.pt")
    sleep_history = runner.store.read_history()
    info = runner.store.active_info() or {}
    active = str(info.get("active", active_name))
    tune_attempts = [
        a for rec in sleep_history if rec.get("event") == "sleep_cycle"
        for a in rec.get("tune_attempts", [])
    ]
    result = {
        "rows": last_eval["rows"],
        "summary": last_eval["summary"],
        "retention": last_eval.get("retention", {}),
        "stage_history": stage_history,
        "stage_rows": {str(k): v for k, v in stage_rows.items()},
        "sleep_history": sleep_history,
        "final_active_adapter": active,
        "final_rank": int(final_state.rank),
        "final_adapter_params": int(final_state.n_params()),
        "promotion_attempts": int(sum(1 for a in tune_attempts if "promotion" in a)),
        "promotions": int(sum(1 for a in tune_attempts if a.get("status") == "promoted")),
        "edit_rejections": int(sum(1 for a in tune_attempts if a.get("status") == "edit_rejected")),
        "promotion_rollbacks": int(
            sum(1 for a in tune_attempts if a.get("status") == "promotion_rollback")
        ),
        "tune_attempts": int(len(tune_attempts)),
        "tune_promotions": int(sum(1 for a in tune_attempts if a.get("status") == "promoted")),
        "verified_solutions_total": int(sum(len(st.get("stream_solve", {}).get("verified_episode_ids", [])) for st in stage_history)),
        "episodes_path": str(episodes_path),
        "state_dir": str(state_dir),
        "active": info,
        "backward_transfer": backward_transfer_metrics(
            stage_rows,
            {s: tasks_for_stages(suite["locked"], [s]) for s in stage_ids},
        ),
    }
    if init_info is not None:
        result["init"] = init_info
    if _mechanism(args) != "lora":
        result["final_slots"] = (
            final_state.summary()["slots"] if callable(getattr(final_state, "summary", None)) else None
        )
    if doc_ctx is not None:
        if last_api100 is not None:
            result["locked_api100"] = last_api100
        # The final adapter as deployed (routed, if routing is on).
        result["doc_guard_final"] = _measure_doc_guard(backbone, doc_ctx, verifier, args)
        result["doc_guard_final"]["adapter"] = active
        print(_fmt_doc_guard(f"final ({active}), API in prompt", result["doc_guard_final"]), flush=True)
    routing = _routing_report(backbone, runner, suite, args, retention_ctx)
    if routing is not None:
        result["routing"] = routing
    mechanisms, warnings = _mechanism_report(args, tune_attempts)
    if mechanisms:
        result["mechanisms"] = mechanisms
        payload["mechanisms"] = mechanisms
    for message in warnings:
        print(f"WARNING: {message}", flush=True)
    if any("practice" in st for st in stage_history):
        result["practice_episodes_total"] = int(
            sum(len(st.get("practice", {}).get("episode_ids", [])) for st in stage_history)
        )
    if coding_ctx is not None:
        # The final active adapter is the one loaded right now.  Its gate
        # subset result is cached by the runner unless nothing was probed.
        gate_probe = runner._coding_cache.get(active)
        if gate_probe is None:
            gate_probe = _measure_coding_probe(backbone, coding_ctx["gate"], args)
        if active == "v0" and frozen_coding.get("audit"):
            audit_probe = frozen_coding["audit"]
        else:
            audit_probe = _measure_coding_probe(backbone, coding_ctx["audit"], args)
        result["coding_probe"] = {
            "adapter": active,
            "gate": gate_probe,
            "audit": audit_probe,
        }
        forced = _forced_block_audit(backbone, runner, coding_ctx, args)
        if forced:
            result["coding_probe"]["audit_blocks_forced_on"] = forced
    if cartridge and callable(getattr(backbone, "cartridge_stats", None)):
        result["cartridge_stats"] = backbone.cartridge_stats()
    if sparse and callable(getattr(backbone, "sparse_stats", None)):
        result["sparse_stats"] = backbone.sparse_stats()
    payload["nme"] = result
    _save_summary(out_path, payload)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--target-modules", default=",".join(TARGET_MODULES))
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--tune-steps", type=int, default=48)
    parser.add_argument("--tune-attempts", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--replay-weight", type=float, default=0.2)
    parser.add_argument("--anchor-weight", type=float, default=0.01)
    parser.add_argument("--retention-tolerance", type=float, default=0.0625)
    parser.add_argument("--retention-nll-tolerance", type=float, default=0.15)
    parser.add_argument("--edit-margin", type=float, default=0.05)
    parser.add_argument("--old-stage-margin", type=float, default=0.15)
    parser.add_argument("--promotion-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument(
        "--normalize-feedback", action="store_true",
        help="strip durations, temp paths and addresses from the pytest output "
        "shown in stream retry prompts, so retries are reproducible (off = raw "
        "output, as in the committed runs)",
    )
    parser.add_argument(
        "--verifier-hash-seeds", type=str, default="",
        help="comma-separated PYTHONHASHSEED values: every pytest verification "
        "runs once per seed and must pass under all of them, so code that "
        "depends on set iteration order gets the same verdict in every run "
        "(empty = inherited random hashing, as in the committed runs)",
    )
    parser.add_argument(
        "--stream-from", type=Path, default=None,
        help="summary.json of a finished run: reuse its stream-solve records "
        "instead of generating them, so arms train on exactly the same pairs "
        "(the stored verdicts are reused as-is: --retry-attempts, "
        "--normalize-feedback and --verifier-hash-seeds do not apply to them)",
    )
    parser.add_argument(
        "--stream-parity", action="store_true",
        help="with --stream-from, LoRA runs too: check the frozen block, the stage "
        "practice before the first sleep cycle and (under --stage-isolation route) "
        "each stage's routers against the source run, and stop with "
        "StreamParityError on a mismatch, as a kv_cartridge run always does; "
        "without a router the router checks are recorded as skipped "
        "(off = a LoRA --stream-from run checks nothing, as before)",
    )
    parser.add_argument("--max-code-replay-episodes", type=int, default=32)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument(
        "--stage-isolation", choices=("none", "grow_freeze", "grow_mask", "route"), default="none",
        help="grow_freeze: once an adapter has been promoted, each later tune "
        "grows the rank by --isolation-rank and trains only the new components; "
        "grow_mask: the same, but the older components are also masked out of "
        "the forward pass while the new ones train (the new stage is learned on "
        "the frozen base, KL teacher included); all components are summed at "
        "inference.  route: trained like grow_mask, but at inference a lexical "
        "router (trained on the stages' sleep-episode prompts and the general "
        "distillation/QA prompts, never on a held-out prompt) switches on only "
        "the blocks of the stage it assigns a prompt to, or none (frozen base) "
        "for general prompts; every gate scores the routed model.  grow_mask and "
        "route imply --old-stage-pairs drop",
    )
    parser.add_argument("--isolation-rank", type=int, default=4)
    parser.add_argument(
        "--mechanism", choices=MECHANISMS, default="lora",
        help="lora (default): LoRA blocks, as in every earlier run.  kv_cartridge: "
        "per-stage KV-cache cartridges (activation-space memory, zero weight "
        "updates; nme/kv_cartridge.py) behind the stage router: each stage's block "
        "is one cartridge slot built from that stage's API source.  Needs "
        "--stage-isolation route --isolation-rank 1 --adapter-rank 1 "
        "--repetition-penalty 1.0 --distill-weight 0 --no-isolation-lr-compensation "
        "and --stream-from (the LoRA route run it is paired with: its frozen block, "
        "stage practice and routers must be reproduced exactly, or the run stops); "
        "steps and lr of --cartridge-train kl come from --tune-steps / --lr.  sparse: "
        "disjoint sparse per-stage weight deltas (nme/sparse_delta.py): each stage "
        "grows one slot whose support (--sparse-select) excludes every entry an "
        "earlier slot owns.  Needs --stage-isolation grow_mask or route "
        "--isolation-rank 1 --adapter-rank 1 --no-isolation-lr-compensation and "
        "--stream-from (frozen block and practice must be reproduced exactly)",
    )
    parser.add_argument(
        "--cartridge-init", choices=CARTRIDGE_INITS, default=None,
        help="kv_cartridge: how a stage's slot is built from its doc: kv_full (the "
        "whole doc's KV), kv_trunc (its first --cartridge-p tokens) or am (Attention "
        "Matching compaction to --cartridge-p keys per layer and KV head); default am",
    )
    parser.add_argument(
        "--cartridge-p", type=int, default=None,
        help="kv_cartridge: slot length for kv_trunc / am (clamped to the doc length; "
        "default 352, the rank-4 LoRA block's parameter count on 7B)",
    )
    parser.add_argument(
        "--cartridge-train", choices=CARTRIDGE_TRAIN_MODES, default=None,
        help="kv_cartridge: none (default; use the built slot as is, so use "
        "--tune-attempts 1) or kl (then train its keys/values with top-k KL to the "
        "frozen model reading the doc, --tune-steps steps at --lr)",
    )
    parser.add_argument(
        "--cartridge-max-queries", type=int, default=None,
        help="kv_cartridge am: reference queries per KV head (default 8192)",
    )
    parser.add_argument(
        "--sparse-select", choices=SPARSE_SELECTS, default=None,
        help="sparse: how a stage's support is chosen: contrast (default; own-task "
        "gradient over the other-data activation scale), grad, fisher or random",
    )
    parser.add_argument(
        "--sparse-budget-rank", type=int, default=None,
        help="sparse: entries per matrix = round(scale * rank * (in + out)); default 4 "
        "(LoRA r4's parameter count)",
    )
    parser.add_argument(
        "--sparse-budget-scale", type=float, default=None,
        help="sparse: budget multiplier (finite, > 0; default 1.0)",
    )
    parser.add_argument(
        "--sparse-col-cap", type=float, default=None,
        help="sparse: at most ceil(cap * k / in) entries per input column (finite, "
        ">= 0; 0 = uncapped; default 4.0; random is never capped)",
    )
    parser.add_argument(
        "--sparse-decode", choices=SPARSE_DECODES, default=None,
        help="sparse: gather kernel for decode steps and mixed routed rows (default "
        "csr; the GPU smoke picks the first deterministic, fast-enough one)",
    )
    parser.add_argument(
        "--old-stage-pairs", choices=("keep", "drop"), default=None,
        help="drop: a stage's code replay and KL distillation use only the "
        "code pairs that stage promoted itself, never earlier stages' (nor "
        "--init-promoted-pairs).  This driver runs one sleep cycle per stage, "
        "so with drop a stage tune replays and distills no promoted code pairs "
        "at all (QA replay and --general-distill pairs remain); default keep "
        "(drop under --stage-isolation grow_mask or route)",
    )
    parser.add_argument("--isolation-max-rank", type=int, default=16)
    parser.add_argument(
        "--distill-weight", type=float, default=0.0,
        help="weight of KL(previous promoted adapter || candidate) on the "
        "promoted code pairs; 0 disables distillation",
    )
    parser.add_argument("--distill-topk", type=int, default=64)
    parser.add_argument("--max-distill-pairs", type=int, default=32)
    parser.add_argument(
        "--no-isolation-lr-compensation", dest="isolation_lr_compensation",
        action="store_false",
        help="grow_freeze trains lora_B with lr * new_rank/old_rank so the new "
        "components move the function as far per step as before the grow "
        "(the grow lowers the LoRA scale alpha/rank); this turns that off",
    )
    parser.add_argument(
        "--distill-measure", action="store_true",
        help="record the KL to the previous promoted adapter before/after each "
        "tune without adding it to the loss (baseline arm of a distill comparison)",
    )
    parser.add_argument(
        "--distill-positions", choices=("completion", "prompt", "all"),
        default="completion",
        help="token positions of the promoted pairs the KL covers: completion "
        "targets (already pinned by replay), prompt tokens, or all",
    )
    parser.add_argument(
        "--init-adapter", type=Path, default=None,
        help="saved promoted adapter (.pt) to start from instead of v0; it is "
        "registered as v1 / generation 1",
    )
    parser.add_argument(
        "--init-promoted-pairs", type=Path, default=None,
        help="promoted_replay.jsonl of the run --init-adapter came from "
        "(replay + distill pool)",
    )
    parser.add_argument(
        "--init-summary", type=Path, default=None,
        help="summary.json of the source run, to rebuild the retrieval example "
        "of stages skipped by --start-stage",
    )
    parser.add_argument(
        "--start-stage", type=int, default=0,
        help="skip stream solve + sleep for stages before this index",
    )
    parser.add_argument(
        "--stop-after-stage", type=int, default=None,
        help="diagnostic: end the run after this stage index (later stages are "
        "not solved, tuned or evaluated, so totals cover fewer locked tasks)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--practice-tasks", type=int, default=0,
        help="max self-generated, pytest-verified practice tasks per stage (0 = off)",
    )
    parser.add_argument("--practice-temperature", type=float, default=0.8)
    parser.add_argument("--practice-attempts-per-member", type=int, default=2)
    parser.add_argument("--practice-max-new-tokens", type=int, default=1400)
    parser.add_argument(
        "--practice-max-samples", type=int, default=0,
        help="max sampled practice candidates per stage (0 = 3 x --practice-tasks)",
    )
    parser.add_argument(
        "--practice-max-seconds", type=float, default=900.0,
        help="wall-time cap for practice generation per stage, checked between "
        "generate calls (0 = no cap)",
    )
    parser.add_argument(
        "--practice-members", type=str, default="",
        help="comma-separated API members to target (e.g. "
        "'SleepEpisode.diff,AdapterStore.load_processed'); members not in a stage's "
        "API are ignored for that stage; default: automatic least-used-first order",
    )
    parser.add_argument(
        "--practice-member-order", choices=("least_used", "callables_first"),
        default="least_used",
        help="least_used: members read/called by the fewest training completions first; "
        "callables_first: functions/methods/properties before plain dataclass fields",
    )
    parser.add_argument(
        "--practice-mode", choices=("member", "variation"), default="member",
        help="member: each request shows one fixed format example; variation: each "
        "request asks for a variation of one of the stage's solved stream exercises "
        "(the model's own verified solution + the task's visible tests), keeping its "
        "structure and its rule for which records count",
    )
    parser.add_argument(
        "--practice-stages", type=str, default="",
        help="comma-separated stage indices that get practice tasks (e.g. '0'); "
        "default: every stage that runs",
    )
    parser.add_argument(
        "--log-candidate-locked", action="store_true",
        help="diagnostic: score every tuned candidate (promoted or not) on the "
        "locked tasks of its stage and earlier stages; recorded per tune attempt "
        "as candidate_locked, never used by a gate",
    )
    parser.add_argument(
        "--save-candidate-adapters", action="store_true",
        help="with --log-candidate-locked: also save every scored candidate's "
        "adapter to <out dir>/candidate_adapters/s<stage>_t<attempt>.pt",
    )
    parser.add_argument(
        "--practice-no-train", action="store_true",
        help="control: generate and verify practice tasks as usual, then leave "
        "them out of training (same process history as a practice run)",
    )
    parser.add_argument(
        "--practice-scale-steps", action="store_true",
        help="keep tune steps per pair constant: steps = tune_steps * (stream + practice) / stream",
    )
    parser.add_argument(
        "--practice-exclude-from-replay", action="store_true",
        help="do not add promoted practice pairs to the code-replay pool of later stages",
    )
    parser.add_argument(
        "--tune-steps-by-stage", type=str, default="",
        help="comma-separated tune steps per stage, overriding --tune-steps "
        "(steps-matched control for a --practice-scale-steps run)",
    )
    parser.add_argument(
        "--practice-leak-threshold", type=float, default=0.9,
        help="reject practice tasks whose solution similarity to a held-out reference exceeds this",
    )
    parser.add_argument(
        "--coding-probe", type=int, default=0,
        help="number of HumanEval gate-subset problems for the coding-probe promotion guard "
             "(0 = off; needs scripts/fetch_humaneval.py to have been run)",
    )
    parser.add_argument("--evaluate-only", action="store_true",
                        help="gate every tune attempt but never promote (diagnostic)")
    parser.add_argument(
        "--general-distill", type=int, default=0,
        help="number of HumanEval problems (disjoint from the coding probe's gate and "
             "audit subsets) whose prompts join the KL distillation pool; the teacher is "
             "the adapter active at tune entry, i.e. the frozen model for stage 0. "
             "Needs --distill-weight > 0 to have an effect",
    )
    parser.add_argument("--attempt-offset", type=int, default=0,
                        help="index of the first tune attempt (replays a specific attempt's seeds; diagnostic)")
    parser.add_argument("--log-gate-rows", action="store_true",
                        help="record active/candidate dev-task outputs in each tune attempt")
    parser.add_argument(
        "--extended-dev", action="store_true",
        help="add the extra stage-A dev tasks to the edit/promotion gate (four more "
             "episode-log tasks after the two suite dev tasks) and record per-task dev "
             "counts in each tune attempt; the locked tasks are unchanged",
    )
    parser.add_argument(
        "--coding-probe-tolerance", type=float, default=0.05,
        help="max allowed drop in gate-subset pass rate vs the active adapter",
    )
    parser.add_argument(
        "--coding-probe-audit", type=int, default=40,
        help="number of disjoint audit-subset problems (reported for frozen and final, never gates)",
    )
    parser.add_argument("--coding-probe-path", type=Path, default=DEFAULT_HUMANEVAL_PATH)
    parser.add_argument("--coding-probe-max-new-tokens", type=int, default=384)
    parser.add_argument("--coding-probe-batch-size", type=int, default=4)
    parser.add_argument("--coding-probe-timeout", type=float, default=10.0)
    parser.add_argument(
        "--doc-guard", action="store_true",
        help="100%%-context doc-following guard: the dev, extra dev and probation "
        "tasks of every stage (10 tasks, 40 hidden checks) are scored with their "
        "stage's full API source in the prompt; a candidate both gates accept is "
        "blocked when its pass rate falls more than --doc-guard-tolerance below "
        "the frozen model's.  Also reports the locked tasks with the API source in "
        "the prompt (frozen, after each stage, final; never gated)",
    )
    parser.add_argument(
        "--doc-guard-tolerance", type=float, default=0.05,
        help="max allowed drop in the doc guard's pass rate below the frozen model's",
    )
    parser.add_argument(
        "--doc-guard-log-all", action="store_true",
        help="with --doc-guard: score every tuned candidate on the doc guard, not "
        "only those both gates accept (recorded; only accepted candidates are gated)",
    )
    parser.add_argument(
        "--repetition-penalty", type=float, default=None,
        help="repetition penalty for every generate call (default: the model's "
        "generation_config value, 1.05 for Qwen2.5-Coder-14B-Instruct and 1.1 for "
        "7B; 1.0 turns it off so copying API names from the prompt is not penalised)",
    )
    parser.add_argument(
        "--frozen-only", action="store_true",
        help="measure the frozen model only, save the summary and stop (no stream "
        "solve, no sleep): the locked tasks and retention; with --doc-guard also the "
        "locked tasks with the API source and the doc-guard tasks with and without it; "
        "with --coding-probe N also HumanEval gate/audit.  Default --out: "
        "results/repo_api/<model>/frozen_only/summary.json",
    )
    parser.add_argument("--out", type=Path, default=None,
                        help="summary path (default: results/repo_api/<model>/summary.json)")
    args = parser.parse_args()
    if args.out is None:
        args.out = _default_out(args.model_id, frozen_only=bool(args.frozen_only))
    if args.frozen_only and (args.init_adapter or args.start_stage or args.stream_from):
        parser.error("--frozen-only measures the frozen model; drop --init-adapter, "
                     "--start-stage and --stream-from")
    if args.stream_parity and not args.stream_from:
        parser.error("--stream-parity needs --stream-from (the source run to check against)")
    if args.stop_after_stage is not None and int(args.stop_after_stage) < 0:
        parser.error("--stop-after-stage must be >= 0 (use --frozen-only to skip every stage)")
    if args.doc_guard_log_all and not args.doc_guard:
        parser.error("--doc-guard-log-all needs --doc-guard")
    if args.repetition_penalty is not None and not float(args.repetition_penalty) > 0:
        parser.error("--repetition-penalty must be > 0")
    for flag in ("doc_guard_tolerance", "coding_probe_tolerance"):
        value = float(getattr(args, flag))
        # nan/inf would make a guard accept everything.
        if not (np.isfinite(value) and 0.0 <= value < 1.0):
            parser.error(f"--{flag.replace('_', '-')} must be a finite number in [0, 1)")
    if args.init_promoted_pairs and not args.init_adapter:
        parser.error("--init-promoted-pairs needs --init-adapter")
    if args.save_candidate_adapters and not args.log_candidate_locked:
        parser.error("--save-candidate-adapters needs --log-candidate-locked")
    if args.stage_isolation in ("grow_mask", "route") and _old_stage_pairs(args) != "drop":
        parser.error(f"--stage-isolation {args.stage_isolation} needs --old-stage-pairs drop")
    if args.stage_isolation == "route" and args.init_adapter:
        # The runner would not know which rank components belong to which stage.
        parser.error("--stage-isolation route does not support --init-adapter")
    mechanism_errors = _mechanism_flag_errors(args)
    if mechanism_errors:
        parser.error("; ".join(mechanism_errors))
    for path in (args.init_adapter, args.init_promoted_pairs, args.init_summary, args.stream_from):
        if path is not None and not Path(path).is_file():
            parser.error(f"file not found: {path}")
    if _mechanism(args) == "sparse" and args.init_adapter:
        kind_error = _sparse_init_kind_error(args.init_adapter)
        if kind_error:
            parser.error(kind_error)
    if not 0 <= int(args.start_stage) < len(REPO_API_FAMILIES):
        parser.error(f"--start-stage must be in [0, {len(REPO_API_FAMILIES) - 1}]")
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cart_cfg = _cartridge_config(args) if _mechanism(args) == "kv_cartridge" else None
    sparse_cfg = _sparse_config(args) if _mechanism(args) == "sparse" else None
    if cart_cfg is not None:
        # Cartridge slots replace the LoRA wrappers: no target modules.
        target_modules: tuple[str, ...] = ()
        if cart_cfg.train == "none" and int(args.tune_attempts) > 1:
            print(
                f"WARNING: --cartridge-train none rebuilds the identical slot in each of the "
                f"{int(args.tune_attempts)} tune attempts; use --tune-attempts 1",
                flush=True,
            )
    else:
        target_modules = tuple(
            name.strip() for name in str(args.target_modules).split(",") if name.strip()
        )
        if not target_modules:
            raise ValueError("--target-modules must name at least one module")
    stage_ids = list(range(len(REPO_API_FAMILIES)))
    t_total = time.perf_counter()

    suite = make_repo_api_suite()
    try:
        hash_seeds = _parse_hash_seeds(args.verifier_hash_seeds)
        last_stage = (
            len(REPO_API_FAMILIES) - 1 if args.stop_after_stage is None
            else int(args.stop_after_stage)
        )
        _check_practice_flags(args, list(range(int(args.start_stage or 0), last_stage + 1)))
    except ValueError as exc:
        parser.error(str(exc))
    if args.stream_from:
        # Fail before the model loads, and never read a file this run overwrites.
        if Path(args.stream_from).resolve() == Path(args.out).resolve():
            parser.error("--stream-from must not be the same file as --out")
        pinned_stages = set(_pinned_stream_records(Path(args.stream_from)))
        last = len(REPO_API_FAMILIES) - 1 if args.stop_after_stage is None else int(args.stop_after_stage)
        needed = set(range(int(args.start_stage or 0), last + 1))
        if needed - pinned_stages:
            parser.error(
                f"--stream-from {args.stream_from} has no stream records for "
                f"stage(s) {sorted(needed - pinned_stages)}"
            )
    verifier = RealPytestVerifier(
        timeout=float(args.verifier_timeout), hash_seeds=hash_seeds or None
    )
    locked_tasks = tasks_for_stages(suite["locked"], stage_ids)
    # Resolved before the model loads so a missing HumanEval file fails fast.
    coding_ctx = _coding_probe_ctx(args)
    doc_ctx = _doc_guard_ctx(args, suite)

    backbone_cfg = HybridBackboneConfig(
        model_id=args.model_id,
        load_in_4bit=True,
        local_files_only=bool(args.local_files_only),
        compute_dtype="float16",
        adapter_rank=int(args.adapter_rank),
        adapter_alpha=float(args.adapter_alpha),
        target_modules=target_modules,
        max_seq_len=int(args.max_seq_len),
        gradient_checkpointing=True,
        repetition_penalty=(
            None if args.repetition_penalty is None else float(args.repetition_penalty)
        ),
    )
    print(
        f"loading {args.model_id} (4-bit NF4 dense; repo-API suite; "
        f"stream={len(suite['train'])}, dev={len(suite['dev'])}, "
        f"probation={len(suite['probation'])}, locked={len(locked_tasks)}) ...",
        flush=True,
    )
    extended_dev = _extended_dev_config(args)
    if extended_dev["extended_dev"]:
        print(
            f"extended dev: +{len(extended_dev['extended_dev_task_ids'])} extra stage-A dev "
            "tasks in the edit/promotion gate (locked tasks unchanged)",
            flush=True,
        )
    t0 = time.perf_counter()
    if cart_cfg is not None:
        backbone = KvCartridgeBackbone.load(backbone_cfg, cart_cfg)
    elif sparse_cfg is not None:
        backbone = SparseDeltaBackbone.load(backbone_cfg, sparse_cfg)
    else:
        backbone = HybridLlmBackbone.load(backbone_cfg)
    load_seconds = float(time.perf_counter() - t0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vram_after_load = backbone.vram_report(reset_peak=True)
    print(
        f"loaded in {load_seconds:.1f}s | rank {backbone.rank} wrappers {len(backbone.wrappers)} "
        f"params {backbone.n_adapter_params()}",
        flush=True,
    )
    if cart_cfg is not None:
        print(f"kv_cartridge: one slot per stage block, {cart_cfg.to_dict()}", flush=True)
    sparse_values_per_slot = None
    if sparse_cfg is not None:
        sparse_values_per_slot = int(sum(sparse_cfg.slot_budget(backbone.shapes).values()))
        print(
            f"sparse_delta: one slot per stage, {sparse_cfg.to_dict()}, "
            f"{sparse_values_per_slot} values per slot",
            flush=True,
        )
    v0 = backbone.adapter_bank["v0"]
    backbone.save_adapter(v0, out_dir / "adapter_v0.pt")
    retention_ctx = _build_retention_ctx(backbone)
    base_ret = _measure_retention(backbone, retention_ctx, args)
    print(
        f"base retention: capability {base_ret['capability_correct']}/{base_ret['capability_total']} "
        f"({base_ret['capability_accuracy']*100:.1f}%) correct_nll {base_ret['capability_correct_nll']:.4f} | "
        f"heldout QA loss {base_ret['heldout_qa_loss']:.4f} | replay QA loss {base_ret['replay_qa_loss']:.4f}",
        flush=True,
    )

    payload: dict = {
        "environment": "repo_api_idle_sleep",
        "config": {
            "model_id": args.model_id,
            "general_distill": int(getattr(args, "general_distill", 0) or 0),
            "evaluate_only": bool(getattr(args, "evaluate_only", False)),
            "attempt_offset": int(getattr(args, "attempt_offset", 0) or 0),
            "log_gate_rows": bool(getattr(args, "log_gate_rows", False)),
            **extended_dev,
            "architecture": _architecture_label(args.model_id),
            "repetition_penalty": (
                None if args.repetition_penalty is None else float(args.repetition_penalty)
            ),
            "generation_config_repetition_penalty": _generation_config_value(
                backbone, "repetition_penalty"
            ),
            "frozen_only": bool(args.frozen_only),
            "doc_guard": bool(args.doc_guard),
            "load_in_4bit": True,
            "target_modules": list(target_modules),
            "adapter_rank": int(backbone.rank),
            "max_rank": int(args.max_rank),
            "max_seq_len": int(args.max_seq_len),
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "tune_steps": int(args.tune_steps),
            "tune_attempts": int(args.tune_attempts),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "replay_weight": float(args.replay_weight),
            "anchor_weight": float(args.anchor_weight),
            "retention_tolerance": float(args.retention_tolerance),
            "retention_nll_tolerance": float(args.retention_nll_tolerance),
            "edit_margin": float(args.edit_margin),
            "old_stage_margin": float(args.old_stage_margin),
            "promotion_margin": float(args.promotion_margin),
            "bootstrap_samples": int(args.bootstrap_samples),
            "retry_attempts": int(args.retry_attempts),
            "normalize_feedback": bool(args.normalize_feedback),
            "verifier_hash_seeds": [int(x) for x in hash_seeds],
            "stream_from": str(args.stream_from) if args.stream_from else None,
            "stop_after_stage": args.stop_after_stage,
            "practice_mode": _practice_mode(args),
            "practice_stages": _practice_stages(args),
            "practice_no_train": _practice_no_train(args),
            "log_candidate_locked": _log_candidate_locked(args),
            "save_candidate_adapters": _save_candidate_adapters(args),
            "seed": int(args.seed),
            "stage_isolation": str(args.stage_isolation),
            "old_stage_pairs": _old_stage_pairs(args),
            "isolation_rank": int(args.isolation_rank),
            "isolation_max_rank": int(args.isolation_max_rank),
            "distill_weight": float(args.distill_weight),
            "distill_topk": int(args.distill_topk),
            "max_distill_pairs": int(args.max_distill_pairs),
            "isolation_lr_compensation": bool(args.isolation_lr_compensation),
            "distill_measure": bool(args.distill_measure),
            "distill_positions": str(args.distill_positions),
            "init_adapter": str(args.init_adapter) if args.init_adapter else None,
            "init_promoted_pairs": (
                str(args.init_promoted_pairs) if args.init_promoted_pairs else None
            ),
            "init_summary": str(args.init_summary) if args.init_summary else None,
            "start_stage": int(args.start_stage),
            **_practice_config(args),
            "tune_steps_by_stage": _tune_steps_by_stage(args),
            "protocol": "repo-API adaptation + context distillation: wake (stream solve) prompts include real nme.idle_sleep API source + buggy code + visible pytest; logged sleep pairs and dev/probation/locked prompts strip the API source and visible tests (spec + required function + code only), so training must internalize the API instead of copying from context; IdleSleepRunner tunes on verified sleep pairs with QA+prior-promoted-code replay/anchor, strict dev edit gate + promotion gate + audited retention guards + rollback",
        },
        "suite": suite_fingerprint(suite),
        "load_seconds": load_seconds,
        "vram_after_load": {k: float(v) for k, v in vram_after_load.items()},
        "base_retention": _retention_summary_view(base_ret),
    }
    if cart_cfg is not None:
        payload["config"].update(_mechanism_config(cart_cfg))
    if sparse_cfg is not None:
        payload["config"].update(
            _sparse_mechanism_config(sparse_cfg, target_modules, sparse_values_per_slot)
        )
    if args.stream_parity:
        # Opt-in key: a run without the flag writes the same config as before.
        payload["config"]["stream_parity"] = True
    _save_summary(args.out, payload)

    backbone.load_adapter_state(v0, activate_name="v0")
    frozen = _evaluate_locked(backbone, locked_tasks, verifier, args, retention_ctx)
    payload["frozen_locked"] = frozen
    _save_summary(args.out, payload)
    print(_fmt_eval("frozen v0 locked", frozen["summary"]), flush=True)
    if coding_ctx is not None:
        payload["config"]["coding_probe"] = coding_ctx["config"]
        payload["coding_probe"] = {
            "config": coding_ctx["config"],
            "frozen": {
                "adapter": "v0",
                "gate": _measure_coding_probe(backbone, coding_ctx["gate"], args),
                "audit": _measure_coding_probe(backbone, coding_ctx["audit"], args),
            },
        }
        _save_summary(args.out, payload)
        print(_fmt_coding_probe("frozen v0", payload["coding_probe"]["frozen"]), flush=True)
    if doc_ctx is not None:
        payload["config"]["doc_guard_config"] = doc_ctx["config"]
        payload["frozen_locked_api100"] = _evaluate_locked_api100(
            backbone, locked_tasks, verifier, args
        )
        print(
            _fmt_api100("frozen v0 locked, API in prompt", payload["frozen_locked_api100"]["summary"]),
            flush=True,
        )
        _frozen_doc_guard(backbone, doc_ctx, verifier, args, payload)
        _save_summary(args.out, payload)
    if _stream_parity_on(args):
        # v0 is the frozen model: the frozen block must reproduce the source
        # run's before any stage is spent on this arm.
        _apply_parity(
            payload, args.out, args.stream_from, "frozen",
            _frozen_parity_records(_load_parity_source(args.stream_from), payload),
            mechanism=_mechanism(args),
        )

    if args.frozen_only:
        payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
        _save_summary(args.out, payload)
        print("\n================ frozen baseline ================", flush=True)
        print(_fmt_eval("frozen v0 locked", frozen["summary"]), flush=True)
        if doc_ctx is not None:
            print(_fmt_api100("frozen v0 locked, API in prompt",
                              payload["frozen_locked_api100"]["summary"]), flush=True)
            for key, label in (("api0", "no API"), ("api100", "API in prompt")):
                print(_fmt_doc_guard(f"frozen v0, {label}", payload["doc_guard"]["frozen"][key]),
                      flush=True)
        if coding_ctx is not None:
            print(_fmt_coding_probe("frozen v0", payload["coding_probe"]["frozen"]), flush=True)
        print(f"Wrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)
        return

    backbone.load_adapter_state(v0, activate_name="v0")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nme = run_nme(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, out_dir, payload, args.out
    )
    payload["nme"] = nme
    if coding_ctx is not None:
        payload["coding_probe"]["final"] = nme["coding_probe"]

    compare_tasks, frozen_rows = locked_tasks, frozen["rows"]
    if args.stop_after_stage is not None:
        # Compare on the locked tasks the shortened run actually evaluated.
        seen = {row["task_id"] for row in nme["rows"]}
        compare_tasks = [t for t in locked_tasks if t.task_id in seen]
        frozen_rows = [row for row in frozen["rows"] if row["task_id"] in seen]
    comparisons = {
        "nme_vs_frozen": _paired_compare(
            frozen_rows, nme["rows"], compare_tasks,
            "frozen_v0", "nme_sleep", n_boot=args.bootstrap_samples, seed=args.seed + 100,
        ),
    }
    if doc_ctx is not None and nme.get("locked_api100"):
        seen = {row["task_id"] for row in nme["locked_api100"]["rows"]}
        comparisons["nme_vs_frozen_api100"] = _paired_compare(
            [r for r in payload["frozen_locked_api100"]["rows"] if r["task_id"] in seen],
            nme["locked_api100"]["rows"],
            [t for t in locked_tasks if t.task_id in seen],
            "frozen_v0_api100", "nme_sleep_api100",
            n_boot=args.bootstrap_samples, seed=args.seed + 101,
        )
    payload["comparisons"] = comparisons
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    _save_summary(args.out, payload)

    print("\n================ repo-API adaptation summary ================", flush=True)
    print(_fmt_eval("frozen v0 locked", frozen["summary"]), flush=True)
    print(_fmt_eval(f"NME final ({nme['final_active_adapter']}, rank {nme['final_rank']})", nme["summary"]), flush=True)
    if doc_ctx is not None:
        print(_fmt_api100("frozen v0 locked, API in prompt",
                          payload["frozen_locked_api100"]["summary"]), flush=True)
        if nme.get("locked_api100"):
            print(_fmt_api100("NME final locked, API in prompt", nme["locked_api100"]["summary"]),
                  flush=True)
        print(_fmt_doc_guard("frozen v0, API in prompt", payload["doc_guard"]["frozen"]["api100"]),
              flush=True)
        print(_fmt_doc_guard("final, API in prompt", nme["doc_guard_final"]), flush=True)
    for key, comp in comparisons.items():
        parts = [
            f"{m} {comp[m]['mean_delta']:+.3f} [{comp[m]['ci_low']:+.3f}, {comp[m]['ci_high']:+.3f}]"
            for m in ("pass", "score", "checks")
        ]
        print(f"  {comp['comparison']}: " + "; ".join(parts), flush=True)
    print(
        f"  sleep: promotions {nme['promotions']}/{nme['promotion_attempts']} "
        f"(tune {nme['tune_promotions']}/{nme['tune_attempts']}), "
        f"edit rejections {nme['edit_rejections']}, rollbacks {nme['promotion_rollbacks']}",
        flush=True,
    )
    print(f"  mean BWT {nme['backward_transfer']['mean_bwt']}", flush=True)
    if coding_ctx is not None:
        print(_fmt_coding_probe("frozen v0", payload["coding_probe"]["frozen"]), flush=True)
        print(
            _fmt_coding_probe(
                f"final ({nme['coding_probe']['adapter']})", nme["coding_probe"]
            ),
            flush=True,
        )
    print(f"Wrote {args.out} in {payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
