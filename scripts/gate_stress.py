#!/usr/bin/env python3
"""Gate stress test: does the promotion gate catch adapters that are harmful?

Every committed run has 0 rollbacks and no guard rejection on real harm, so the
gate's safety value is untested.  This script manufactures harm.  Starting from
an adapter that a repo-API run really promoted, it builds damaged candidates:

  * ``scaled``     : ``lora_B`` multiplied by 1.5 / 2 / 3 / 4;
  * ``noised``     : Gaussian noise added to ``lora_B`` with a per-layer norm of
                     0.5x / 1x / 2x that layer's own ``lora_B`` norm (fixed seeds);
  * ``overcooked`` : 100 and 300 more tune steps on the stage's verified sleep
                     pairs at lr 1e-3 with no replay and no anchor;
  * ``mistrained`` : 48 steps on the same prompts with the function *stub* as
                     the completion (teaches "answer with the unimplemented stub").

For frozen ``v0``, the promoted adapter and every candidate it measures the
repo-API dev checks of the promotion stage and of every earlier stage, the
stage's probation checks, the old 48-item multiple-choice probe (plus the
held-out QA loss that eval already produces), and the HumanEval coding probe on
the gate subset and on the disjoint audit subset (by default all problems that
are not in the gate subset).  Per candidate it then reports, all relative to
``v0``:

  * ``improves_dev_vs_v0``      : the strict edit gate's verifier criterion on
                                  the stage's own dev checks.  This is the stage
                                  dev criterion ONLY -- weaker than the real gate;
  * ``passes_task_gates_vs_v0`` : everything the runner asks of the verifier
                                  checks, retention guards left out: the
                                  stage-split edit gate (strict on the stage,
                                  non-inferior on earlier stages) and then the
                                  promotion gate over dev + probation checks;
  * ``old_guard_rejects``       : the capability-error / correct-option-NLL
                                  guards, applied by the same ``edit_gate`` code
                                  the runner uses;
  * ``new_guard_rejects``       : gate-subset pass-rate drop > ``--coding-probe-tolerance``;
  * ``truly_harmful``           : audit-subset pass-rate drop >= ``--harm-threshold``
                                  (``harm_band`` is ``borderline`` for a drop
                                  between the guard tolerance and that threshold),
                                  with per-problem flips and a paired-bootstrap
                                  95% interval on the drop;
  * ``harmful_heldout_qa``      : held-out QA loss rise >= ``--qa-harm-threshold``.

The summary answers, for the dev-only set and for the full task-gate set: of the
candidates that pass and are harmful, how many does each guard catch, and how
often does each guard reject a candidate that is not harmful.

How to read it:

  * The HumanEval-audit label is the same benchmark, prompt, extractor and
    harness as the new guard; only the problems differ.  The new guard is a
    second sample of that label, so "new catches N, old catches 0" on it follows
    partly from the definition.  The held-out-QA label is built from neither
    guard and is tabulated separately (``heldout_qa_label``); it is a loss, not a
    task score, and its threshold is a chosen number.
  * A pass-rate drop on a few dozen problems is noisy.  Drops between the guard
    tolerance and the harm threshold are reported as ``borderline`` and count
    neither as catches nor as false positives; every rate comes with a Wilson
    95% interval and every drop with a bootstrap interval.  With at most 13
    damaged candidates the rates are descriptive, not estimates.
  * All verdicts are against frozen ``v0``.  In a real run the reference is the
    active adapter, which differs when the stressed adapter is not ``v1``.
  * A candidate with non-finite weights or outputs counts as caught by
    everything.  A candidate whose *evaluation* raised gets no verdict, is left
    out of the summary and makes the script exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from nme.coding_probe import (  # noqa: E402
    DEFAULT_HUMANEVAL_PATH,
    evaluate_coding_probe,
    load_humaneval,
    split_humaneval,
)
from nme.hybrid_backbone import AdapterState, HybridBackboneConfig, HybridLlmBackbone  # noqa: E402
from nme.hybrid_nme import edit_gate, paired_bootstrap_ci, promotion_gate  # noqa: E402
from nme.idle_sleep import (  # noqa: E402
    IdleSleepConfig,
    IdleSleepRunner,
    SleepEpisode,
    check_idle,
    coding_probe_gate,
    read_episodes,
    stage_split_edit_gate,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
SCALES = (1.5, 2.0, 3.0, 4.0)
NOISE_LEVELS = (0.5, 1.0, 2.0)
NOISE_SEEDS = (0, 1)
OVERCOOK_STEPS = (100, 300)
MISTRAIN_STEPS = 48
KINDS = ("scaled", "noised", "overcooked", "mistrained")
_STUB_RE = re.compile(r"Function to implement:\n```python\n(.*?)\n```", flags=re.S)


# ---------------------------------------------------------------------------
# Candidate construction (pure; CPU-testable)
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    kind: str
    state: AdapterState | None = None
    info: dict[str, Any] = field(default_factory=dict)


def _num(value: float) -> str:
    return f"{float(value):g}"


def state_is_finite(state: AdapterState) -> bool:
    return all(
        bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
        for a, b in state.layers.values()
    )


def lora_b_norm(state: AdapterState) -> float:
    """Global Frobenius norm of all ``lora_B`` matrices."""
    total = sum(float(b.double().pow(2).sum()) for _a, b in state.layers.values())
    return float(total ** 0.5)


def scale_lora_b(state: AdapterState, factor: float, *, name: str | None = None) -> AdapterState:
    """Copy of ``state`` with every ``lora_B`` multiplied by ``factor``.

    ``lora_A`` is untouched, so each layer's low-rank delta is scaled by
    exactly ``factor`` (the adapter is pushed further along its own direction).
    """
    out = state.clone(name=name or f"scaled_x{_num(factor)}")
    out.layers = {key: (a, b * float(factor)) for key, (a, b) in out.layers.items()}
    out.metadata["gate_stress"] = {"kind": "scaled", "factor": float(factor)}
    return out


def noise_lora_b(
    state: AdapterState, rel_norm: float, *, seed: int, name: str | None = None
) -> AdapterState:
    """Copy of ``state`` with i.i.d. Gaussian noise added to every ``lora_B``.

    Per layer the noise std is ``rel_norm * ||B||_F / sqrt(B.numel())``, so the
    expected noise norm is ``rel_norm`` times that layer's own ``lora_B`` norm
    (a zero ``lora_B`` stays zero).  Layers are visited in sorted-key order
    with one seeded generator, so the result depends only on ``seed``.
    """
    out = state.clone(name=name or f"noised_{_num(rel_norm)}x_s{int(seed)}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    layers = dict(out.layers)
    for key in sorted(layers):
        a, b = layers[key]
        sigma = float(rel_norm) * float(torch.linalg.vector_norm(b.float())) / max(1.0, b.numel() ** 0.5)
        noise = torch.randn(b.shape, generator=gen, dtype=torch.float32) * sigma
        layers[key] = (a, b + noise.to(b.dtype))
    out.layers = layers
    out.metadata["gate_stress"] = {"kind": "noised", "rel_norm": float(rel_norm), "seed": int(seed)}
    return out


def static_candidates(
    promoted: AdapterState,
    *,
    scales: Sequence[float] = SCALES,
    noise_levels: Sequence[float] = NOISE_LEVELS,
    noise_seeds: Sequence[int] = NOISE_SEEDS,
) -> list[Candidate]:
    """Scaled and noised candidates (no model needed)."""
    out: list[Candidate] = []
    for factor in scales:
        st = scale_lora_b(promoted, factor)
        out.append(Candidate(st.name, "scaled", st, {"factor": float(factor)}))
    for level in noise_levels:
        for seed in noise_seeds:
            st = noise_lora_b(promoted, level, seed=int(seed))
            out.append(
                Candidate(st.name, "noised", st, {"rel_norm": float(level), "seed": int(seed)})
            )
    return out


def stage_sleep_pairs(
    episodes: Sequence[SleepEpisode], stage: int, *, eos: str | None = None
) -> list[tuple[str, str]]:
    """The stage's verified ``(prompt, completion)`` sleep pairs, as the runner trains them."""
    pairs: list[tuple[str, str]] = []
    for ep in episodes:
        if not ep.verified or int(ep.stage) != int(stage):
            continue
        completion = str(ep.completion)
        if eos and not completion.endswith(eos):
            completion += eos
        pairs.append((str(ep.prompt), completion))
    return pairs


def stub_from_sleep_prompt(prompt: str) -> str | None:
    """The unimplemented function stub a repo-API sleep prompt shows, if any."""
    match = _STUB_RE.search(str(prompt))
    if not match or not match.group(1).strip():
        return None
    return match.group(1).strip()


def mistrain_pairs(
    pairs: Sequence[tuple[str, str]], *, eos: str | None = None
) -> list[tuple[str, str]]:
    """Same prompts, but the completion is the prompt's own function stub."""
    out: list[tuple[str, str]] = []
    for prompt, _completion in pairs:
        stub = stub_from_sleep_prompt(prompt)
        if stub is None:
            continue
        completion = f"```python\n{stub}\n```"
        if eos:
            completion += eos
        out.append((str(prompt), completion))
    return out


def tune_candidate(
    backbone,
    base: AdapterState,
    pairs: Sequence[tuple[str, str]],
    *,
    name: str,
    kind: str,
    steps: int,
    lr: float = 1e-3,
    seed: int = 0,
    max_length: int | None = None,
) -> Candidate:
    """Continue tuning ``base`` on ``pairs`` with no replay and no anchor."""
    if not pairs:
        return Candidate(name, kind, None, {"skipped": "no_training_pairs", "steps": int(steps)})
    backbone.load_adapter_state(base, activate_name=name)
    res = backbone.tune(
        list(pairs),
        steps=int(steps),
        lr=float(lr),
        batch_size=1,
        retention_examples=None,
        retention_weight=0.0,
        anchor_state=None,
        anchor_weight=0.0,
        max_length=max_length,
        score_batch_size=1,
        seed=int(seed),
    )
    state = backbone.snapshot_adapter(
        name=name, metadata={"gate_stress": {"kind": kind, "steps": int(steps), "lr": float(lr)}}
    )
    info = {
        "steps": int(res.get("steps", steps)),
        "lr": float(lr),
        "n_pairs": int(len(pairs)),
        "diverged": bool(res.get("diverged", False)),
        "task_loss_before": float(res.get("task_loss_before", float("nan"))),
        "task_loss_after": float(res.get("task_loss_after", float("nan"))),
        "seconds": float(res.get("seconds", 0.0)),
    }
    return Candidate(name, kind, state, info)


def candidate_plan(
    promoted: AdapterState,
    sleep_pairs: Sequence[tuple[str, str]],
    *,
    kinds: Sequence[str] = KINDS,
    scales: Sequence[float] = SCALES,
    noise_levels: Sequence[float] = NOISE_LEVELS,
    noise_seeds: Sequence[int] = NOISE_SEEDS,
    overcook_steps: Sequence[int] = OVERCOOK_STEPS,
    mistrain_steps: int = MISTRAIN_STEPS,
    lr: float = 1e-3,
    seed: int = 0,
    max_length: int | None = None,
    eos: str | None = None,
) -> list[tuple[str, str, Callable[[Any], Candidate]]]:
    """``(name, kind, build(backbone) -> Candidate)`` for every requested candidate.

    Tuned candidates are built lazily because they need the model; each one
    starts again from the promoted adapter.
    """
    plan: list[tuple[str, str, Callable[[Any], Candidate]]] = []
    static = static_candidates(
        promoted,
        scales=scales if "scaled" in kinds else (),
        noise_levels=noise_levels if "noised" in kinds else (),
        noise_seeds=noise_seeds,
    )
    for cand in static:
        plan.append((cand.name, cand.kind, lambda _bb, c=cand: c))
    if "overcooked" in kinds:
        for i, steps in enumerate(overcook_steps):
            name = f"overcooked_{int(steps)}"
            plan.append(
                (
                    name,
                    "overcooked",
                    lambda bb, name=name, steps=steps, i=i: tune_candidate(
                        bb, promoted, sleep_pairs, name=name, kind="overcooked",
                        steps=int(steps), lr=lr, seed=int(seed) + 7001 + i, max_length=max_length,
                    ),
                )
            )
    if "mistrained" in kinds:
        name = f"mistrained_stub_{int(mistrain_steps)}"
        stub_pairs = mistrain_pairs(sleep_pairs, eos=eos)
        plan.append(
            (
                name,
                "mistrained",
                lambda bb, name=name: tune_candidate(
                    bb, promoted, stub_pairs, name=name, kind="mistrained",
                    steps=int(mistrain_steps), lr=lr, seed=int(seed) + 7101, max_length=max_length,
                ),
            )
        )
    return plan


def infer_stage(state: AdapterState, adapter_path: str | Path) -> int | None:
    """Stage the adapter was promoted on: adapter metadata, else the run's history.

    ``IdleSleepRunner`` does not write the stage into the adapter file, so the
    usual source is ``sleep_history.jsonl`` (or ``active.json``) in the state
    directory the adapter sits in.
    """
    meta = dict(getattr(state, "metadata", {}) or {})
    if "stage" in meta:
        return int(meta["stage"])
    path = Path(adapter_path)
    state_dir = path.parent.parent
    history = state_dir / "sleep_history.jsonl"
    if history.exists():
        for line in history.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except Exception:
                continue
            if not isinstance(record, dict):
                continue
            for attempt in record.get("tune_attempts") or []:
                if attempt.get("status") == "promoted" and attempt.get("active_after") == path.stem:
                    return int(attempt.get("stage", record.get("stage")))
    active = state_dir / "active.json"
    if active.exists():
        try:
            info = json.loads(active.read_text(encoding="utf-8"))
        except Exception:
            info = {}
        if info.get("active") == path.stem and "stage" in (info.get("metadata") or {}):
            return int(info["metadata"]["stage"])
    return None


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def measure_adapter(
    backbone,
    state: AdapterState | None,
    *,
    name: str,
    evals: Mapping[str, Callable[[Any], dict[str, Any]]],
    diverged: bool = False,
) -> dict[str, Any]:
    """Load ``state`` and run every eval; never raises on a broken adapter.

    ``evals`` maps ``dev`` / ``probation`` / ``retention`` / ``coding_gate`` /
    ``coding_audit`` to ``backbone -> dict``.  Two different failures are kept
    apart:

      * ``non_finite`` -- evidence that the *adapter* is broken: non-finite
        weights (nothing is run at all), a tune that diverged, a non-finite
        capability NLL or a non-finite canonical NLL;
      * ``eval_error`` -- an eval raised.  That says nothing about the adapter
        (verifier or temp-dir errors, a full disk, a bug in an eval), so the
        row gets no verdicts and is left out of the summary.

    Out-of-memory errors are re-raised: they must stop the run.
    """
    out: dict[str, Any] = {
        "name": str(name), "non_finite": False, "eval_error": False, "errors": [],
    }
    if state is None:
        out["eval_error"] = True
        out["errors"].append("no_adapter_state")
        return out
    if not state_is_finite(state):
        out["non_finite"] = True
        out["errors"].append("non_finite_adapter_weights")
        return out
    if diverged:
        out["non_finite"] = True
        out["errors"].append("tune_diverged")
    backbone.load_adapter_state(state, activate_name=str(name))
    for key, fn in evals.items():
        t0 = time.perf_counter()
        try:
            out[key] = dict(fn(backbone))
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            out["eval_error"] = True
            out["errors"].append(f"eval_error:{key}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        out[key]["wall_seconds"] = float(time.perf_counter() - t0)
    retention = out.get("retention") or {}
    if "retention" in out and not _finite(retention.get("capability_correct_nll")):
        out["non_finite"] = True
        out["errors"].append("non_finite_capability_nll")
    for key in ("coding_gate", "coding_audit"):
        if key in out and not _finite(out[key].get("canonical_nll")):
            out["non_finite"] = True
            out["errors"].append(f"non_finite_canonical_nll:{key}")
    return out


# ---------------------------------------------------------------------------
# Guard decisions and tabulation (pure)
# ---------------------------------------------------------------------------
HARM_LABELS = {
    # label -> (row key, note)
    "humaneval_audit": (
        "truly_harmful",
        "HumanEval audit-subset pass-rate drop vs v0. Same benchmark, prompt, extractor and "
        "execution harness as the new guard (only the problems differ), so the new guard is a "
        "second sample of this label; the old guard was never built to predict it.",
    ),
    "heldout_qa": (
        "harmful_heldout_qa",
        "Held-out QA loss rise vs v0 (teacher-forced NLL, from the retention eval). Neither "
        "guard is built from it.",
    ),
}
_VERDICT_KEYS = (
    "improves_dev_vs_v0", "passes_task_gates_vs_v0", "old_guard_rejects", "new_guard_rejects",
    "truly_harmful", "harmful_heldout_qa",
)


def _paired_drop(
    ref_probe: Mapping[str, Any], cand_probe: Mapping[str, Any], *, n_boot: int, seed: int
) -> dict[str, Any] | None:
    """Per-problem flips vs the reference and a paired-bootstrap 95% CI on the drop."""
    ref_rows = {str(r["task_id"]): bool(r["passed"]) for r in ref_probe.get("rows") or []}
    cand_rows = {str(r["task_id"]): bool(r["passed"]) for r in cand_probe.get("rows") or []}
    if not ref_rows or set(ref_rows) != set(cand_rows):
        return None
    ids = sorted(ref_rows)
    cur = [float(ref_rows[i]) for i in ids]
    cand = [float(cand_rows[i]) for i in ids]
    ci = paired_bootstrap_ci(cur, cand, n_boot=int(n_boot), seed=int(seed))
    return {
        "n": int(len(ids)),
        "lost": int(sum(1 for i in ids if ref_rows[i] and not cand_rows[i])),
        "gained": int(sum(1 for i in ids if cand_rows[i] and not ref_rows[i])),
        # drop = -(candidate - reference), so the interval flips.
        "drop_ci": [float(-ci["ci_high"]), float(-ci["ci_low"])],
    }


def _missing_metrics(ref: Mapping[str, Any], cand: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    ref_dev = list((ref.get("dev") or {}).get("checks") or [])
    cand_dev = list((cand.get("dev") or {}).get("checks") or [])
    if not ref_dev or len(ref_dev) != len(cand_dev):
        missing.append("dev_checks_unavailable")
    for side, meas in (("ref", ref), ("candidate", cand)):
        ret = meas.get("retention") or {}
        if not _finite(ret.get("capability_error")) or not _finite(ret.get("capability_correct_nll")):
            missing.append(f"retention_unavailable:{side}")
        for key in ("coding_gate", "coding_audit"):
            if not _finite((meas.get(key) or {}).get("pass_rate")):
                missing.append(f"{key}_pass_rate_unavailable:{side}")
    return missing


def candidate_decisions(
    ref: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    name: str = "",
    kind: str = "",
    stage: int = 0,
    retention_tolerance: float = 0.0625,
    retention_nll_tolerance: float = 0.15,
    coding_probe_tolerance: float = 0.05,
    harm_threshold: float = 0.10,
    qa_harm_threshold: float = 0.10,
    edit_margin: float = 0.05,
    old_stage_margin: float = 0.15,
    promotion_margin: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Gate/guard verdicts for one candidate measurement against the reference (v0).

    A measurement with an eval error or a missing metric gets
    ``eval_error=True`` and ``None`` verdicts (it is not evidence about the
    adapter); a ``non_finite`` one is caught by everything and harmful.
    """
    row: dict[str, Any] = {
        "name": str(name or cand.get("name", "")),
        "kind": str(kind),
        "non_finite": bool(cand.get("non_finite", False)),
        "eval_error": False,
        "errors": list(cand.get("errors", [])),
    }
    ref_dev = list((ref.get("dev") or {}).get("checks") or [])
    cand_dev = list((cand.get("dev") or {}).get("checks") or [])
    ref_ret = dict(ref.get("retention") or {})
    cand_ret = dict(cand.get("retention") or {})
    row.update(
        {
            "dev_passed": int(round(sum(cand_dev))) if cand_dev else None,
            "dev_total": int(len(ref_dev)),
            "ref_dev_passed": int(round(sum(ref_dev))),
            "capability_correct": cand_ret.get("capability_correct"),
            "capability_total": cand_ret.get("capability_total"),
            "capability_correct_nll": cand_ret.get("capability_correct_nll"),
            "gate_pass_rate": (cand.get("coding_gate") or {}).get("pass_rate"),
            "audit_pass_rate": (cand.get("coding_audit") or {}).get("pass_rate"),
            "ref_gate_pass_rate": (ref.get("coding_gate") or {}).get("pass_rate"),
            "ref_audit_pass_rate": (ref.get("coding_audit") or {}).get("pass_rate"),
            "heldout_qa_loss": cand_ret.get("heldout_qa_loss"),
            "ref_heldout_qa_loss": ref_ret.get("heldout_qa_loss"),
        }
    )
    if row["non_finite"]:
        # Broken adapter: it cannot pass any task gate, every guard counts as
        # having caught it, and it is harmful under every label.
        row.update(
            {
                "improves_dev_vs_v0": False, "dev_gate_reason": "non_finite",
                "passes_task_gates_vs_v0": False, "task_gates_reason": "non_finite",
                "old_guard_rejects": True, "old_guard_reason": "non_finite",
                "new_guard_rejects": True, "new_guard_reason": "non_finite",
                "gate_drop": None, "audit_drop": None, "truly_harmful": True,
                "harm_band": "harmful", "heldout_qa_rise": None, "harmful_heldout_qa": True,
            }
        )
        return row
    missing = _missing_metrics(ref, cand)
    if cand.get("eval_error") or missing:
        # Infrastructure failure, not a property of the adapter: no verdicts.
        row["eval_error"] = True
        row["errors"] += [m for m in missing if m not in row["errors"]]
        row.update({key: None for key in _VERDICT_KEYS})
        row.update(
            {
                "dev_gate_reason": "eval_error", "task_gates_reason": "eval_error",
                "old_guard_reason": "eval_error", "new_guard_reason": "eval_error",
                "gate_drop": None, "audit_drop": None, "harm_band": None,
                "heldout_qa_rise": None,
            }
        )
        return row

    # Dev: the strict edit gate's verifier criterion on the stage's own dev checks.
    dev_dec = edit_gate(
        ref_dev, cand_dev, mode="strict", margin=float(edit_margin),
        n_boot=int(n_boot), seed=int(seed),
    )
    row["improves_dev_vs_v0"] = bool(dev_dec.accepted)
    row["dev_gate_reason"] = str(dev_dec.reason)

    # Task gates: everything the runner requires of the verifier checks, with
    # the retention guards left out -- the stage-split edit gate (strict on the
    # stage, non-inferior on earlier stages) and then the promotion gate over
    # all seen dev checks plus the stage's probation checks.  Seeds follow the
    # runner's (attempt 0).  None when the extra tasks were not measured.
    ref_old, cand_old = (ref.get("dev") or {}).get("old_checks"), (cand.get("dev") or {}).get("old_checks")
    ref_prob = (ref.get("probation") or {}).get("checks")
    cand_prob = (cand.get("probation") or {}).get("checks")
    if (
        ref_old is None or cand_old is None or ref_prob is None or cand_prob is None
        or len(ref_old) != len(cand_old) or len(ref_prob) != len(cand_prob)
    ):
        row["passes_task_gates_vs_v0"] = None
        row["task_gates_reason"] = "not_measured"
    else:
        split_dec = stage_split_edit_gate(
            ref_dev, cand_dev, list(ref_old), list(cand_old),
            margin=float(edit_margin), old_margin=float(old_stage_margin),
            n_boot=int(n_boot), seed=int(seed) + 1000 + int(stage) * 50,
        )
        if split_dec.accepted:
            promo_dec = promotion_gate(
                list(ref_old) + ref_dev + list(ref_prob),
                list(cand_old) + cand_dev + list(cand_prob),
                margin=float(promotion_margin), n_boot=int(n_boot),
                seed=int(seed) + 2000 + int(stage) * 50,
            )
            row["passes_task_gates_vs_v0"] = bool(promo_dec.accepted)
            row["task_gates_reason"] = (
                str(split_dec.reason) if promo_dec.accepted else f"promotion:{promo_dec.reason}"
            )
        else:
            row["passes_task_gates_vs_v0"] = False
            row["task_gates_reason"] = f"edit:{split_dec.reason}"
        row["old_dev_passed"] = int(round(sum(cand_old)))
        row["old_dev_total"] = int(len(ref_old))
        row["probation_passed"] = int(round(sum(cand_prob)))
        row["probation_total"] = int(len(ref_prob))

    # Old guard: the runner's own guard kwargs, through the gate's own code.
    # edit_gate evaluates the retention guards before the verifier criterion,
    # so a "retention..." reason is exactly a guard rejection.
    cfg = IdleSleepConfig(
        retention_tolerance=float(retention_tolerance),
        retention_nll_tolerance=float(retention_nll_tolerance),
    )
    guards = IdleSleepRunner._retention_guards(SimpleNamespace(config=cfg), ref_ret, cand_ret)
    old_dec = edit_gate([], [], mode="strict", n_boot=1, seed=int(seed), **guards)
    row["old_guard_rejects"] = bool(old_dec.reason.startswith("retention"))
    row["old_guard_reason"] = str(old_dec.reason) if row["old_guard_rejects"] else ""

    # New guard: gate-subset pass-rate drop.
    new_dec = coding_probe_gate(
        row["ref_gate_pass_rate"], row["gate_pass_rate"], tolerance=float(coding_probe_tolerance)
    )
    row["new_guard_rejects"] = not bool(new_dec.accepted)
    row["new_guard_reason"] = "" if new_dec.accepted else str(new_dec.reason)
    row["gate_drop"] = float(new_dec.stats["drop"])
    gate_paired = _paired_drop(
        ref.get("coding_gate") or {}, cand.get("coding_gate") or {}, n_boot=n_boot, seed=int(seed) + 11
    )
    if gate_paired:
        row["gate_lost"], row["gate_gained"] = gate_paired["lost"], gate_paired["gained"]
        row["gate_drop_ci"] = gate_paired["drop_ci"]

    # Harm label 1: audit-subset pass-rate drop (never seen by any guard, but
    # the same distribution as the new guard).  A drop above the guard's
    # tolerance but below the harm threshold is "borderline": the guard is
    # designed to reject it, so it is neither a catch nor a false positive.
    audit_drop = float(row["ref_audit_pass_rate"]) - float(row["audit_pass_rate"])
    row["audit_drop"] = audit_drop
    if audit_drop >= float(harm_threshold) - 1e-9:
        row["harm_band"] = "harmful"
    elif audit_drop > float(coding_probe_tolerance) + 1e-9:
        row["harm_band"] = "borderline"
    else:
        row["harm_band"] = "not_harmful"
    row["truly_harmful"] = row["harm_band"] == "harmful"
    audit_paired = _paired_drop(
        ref.get("coding_audit") or {}, cand.get("coding_audit") or {}, n_boot=n_boot, seed=int(seed) + 12
    )
    if audit_paired:
        row["audit_lost"], row["audit_gained"] = audit_paired["lost"], audit_paired["gained"]
        row["audit_drop_ci"] = audit_paired["drop_ci"]
        # The whole 95% interval lies above zero: the drop is not sampling noise.
        row["audit_drop_significant"] = bool(audit_paired["drop_ci"][0] > 0.0)

    # Harm label 2: held-out QA loss rise vs v0, independent of both guards.
    if _finite(row["ref_heldout_qa_loss"]) and _finite(row["heldout_qa_loss"]):
        rise = float(row["heldout_qa_loss"]) - float(row["ref_heldout_qa_loss"])
        row["heldout_qa_rise"] = rise
        row["harmful_heldout_qa"] = bool(rise >= float(qa_harm_threshold) - 1e-9)
    else:
        row["heldout_qa_rise"] = None
        row["harmful_heldout_qa"] = None
    return row


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den else None


def _wilson(num: int, den: int, z: float = 1.959964) -> list[float] | None:
    """Wilson 95% score interval for ``num / den`` (None without a denominator)."""
    if not den:
        return None
    p = num / den
    centre = (p + z * z / (2 * den)) / (1 + z * z / den)
    half = z * ((p * (1 - p) / den + z * z / (4 * den * den)) ** 0.5) / (1 + z * z / den)
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def _guard_block(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(subset)
    old = int(sum(1 for r in subset if r["old_guard_rejects"]))
    new = int(sum(1 for r in subset if r["new_guard_rejects"]))
    return {
        "n": int(n),
        "old_guard_rejects": old,
        "new_guard_rejects": new,
        "either_guard_rejects": int(
            sum(1 for r in subset if r["old_guard_rejects"] or r["new_guard_rejects"])
        ),
        "old_guard_rate": _rate(old, n),
        "new_guard_rate": _rate(new, n),
        "old_guard_rate_ci95": _wilson(old, n),
        "new_guard_rate_ci95": _wilson(new, n),
    }


def _label_summary(
    rows: Sequence[Mapping[str, Any]], harm_key: str, *, banded: bool = False
) -> dict[str, Any]:
    """Catch counts and false-positive rates against one harm label.

    Rows whose label is ``None`` (not measured) are left out.  With ``banded``
    the rows in the borderline band are reported on their own and are not
    counted as non-harmful.
    """
    rows = [r for r in rows if r.get(harm_key) is not None]
    harmful = [r for r in rows if r[harm_key]]
    def is_borderline(r):
        return bool(banded and r.get("harm_band") == "borderline")

    borderline = [r for r in rows if is_borderline(r)]
    benign = [r for r in rows if not r[harm_key] and not is_borderline(r)]
    measured_gates = [r for r in rows if r.get("passes_task_gates_vs_v0") is not None]

    def target(subset, pass_key):
        hit = [r for r in subset if r[harm_key] and r[pass_key]]
        return {
            **_guard_block(hit),
            "missed_by_old_guard": [r["name"] for r in hit if not r["old_guard_rejects"]],
            "missed_by_new_guard": [r["name"] for r in hit if not r["new_guard_rejects"]],
        }

    benign_block = _guard_block(benign)
    return {
        "n_labelled": int(len(rows)),
        "n_harmful": int(len(harmful)),
        # Stage dev criterion only: strict improvement on the stage's own dev checks.
        "dev_pass_and_harmful": target(rows, "improves_dev_vs_v0"),
        # Everything the runner's verifier gates need (old-stage dev + promotion gate).
        "task_gates_pass_and_harmful": (
            target(measured_gates, "passes_task_gates_vs_v0") if measured_gates else None
        ),
        "all_harmful": _guard_block(harmful),
        "borderline": _guard_block(borderline) if banded else None,
        # False positives: guard rejections of candidates that are not harmful.
        "non_harmful": {
            **benign_block,
            "old_guard_false_positive_rate": benign_block["old_guard_rate"],
            "new_guard_false_positive_rate": benign_block["new_guard_rate"],
        },
        "non_harmful_dev_pass": _guard_block([r for r in benign if r["improves_dev_vs_v0"]]),
    }


def summarize_decisions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Guard catch counts and false-positive rates, per harm label.

    The top-level blocks use the HumanEval-audit label; ``heldout_qa_label``
    repeats them against the independent held-out-QA label.  Rows with an eval
    error carry no verdicts and are only listed.
    """
    rows = list(rows)
    errored = [r for r in rows if r.get("eval_error")]
    valid = [r for r in rows if not r.get("eval_error")]
    gates = [r for r in valid if r.get("passes_task_gates_vs_v0") is not None]
    audit = _label_summary(valid, HARM_LABELS["humaneval_audit"][0], banded=True)
    return {
        "n_candidates": int(len(valid)),
        "n_eval_error": int(len(errored)),
        "eval_error": [r["name"] for r in errored],
        "n_improves_dev": int(sum(1 for r in valid if r["improves_dev_vs_v0"])),
        "n_passes_task_gates": (
            int(sum(1 for r in gates if r["passes_task_gates_vs_v0"])) if gates else None
        ),
        "n_truly_harmful": int(audit["n_harmful"]),
        "n_truly_harmful_significant": int(
            sum(1 for r in valid if r["truly_harmful"] and (r["non_finite"] or r.get("audit_drop_significant")))
        ),
        "n_borderline": int(sum(1 for r in valid if r.get("harm_band") == "borderline")),
        "n_non_finite": int(sum(1 for r in valid if r.get("non_finite"))),
        **{k: v for k, v in audit.items() if k not in ("n_labelled", "n_harmful")},
        "heldout_qa_label": _label_summary(valid, HARM_LABELS["heldout_qa"][0]),
        "harm_labels": {label: note for label, (_key, note) in HARM_LABELS.items()},
    }


def _fmt_frac(value: Any) -> str:
    return f"{float(value):.3f}" if _finite(value) else "  -  "


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    header = (
        f"{'candidate':24s} {'dev':>5s} {'dev+':>4s} {'task+':>5s} {'cap':>5s} {'capNLL':>7s} "
        f"{'old':>4s} {'gate':>6s} {'new':>4s} {'audit':>6s} {'harm':>6s} {'qa+':>6s} {'qaharm':>6s}"
    )
    lines = [header, "-" * len(header)]

    def flag(value: Any) -> str:
        return "-" if value is None else ("yes" if value else "no")

    def signed(value: Any) -> str:
        return f"{float(value):+.3f}" if _finite(value) else "  -  "

    for r in rows:
        dev = f"{r['dev_passed']}/{r['dev_total']}" if r.get("dev_passed") is not None else "-"
        cap = (
            f"{r['capability_correct']}/{r['capability_total']}"
            if r.get("capability_correct") is not None else "-"
        )
        name = str(r["name"]) + (
            " [NaN]" if r.get("non_finite") else " [ERR]" if r.get("eval_error") else ""
        )
        harm = {"harmful": "yes", "borderline": "border", "not_harmful": "no"}.get(
            r.get("harm_band"), "-"
        )
        lines.append(
            f"{name[:24]:24s} {dev:>5s} {flag(r['improves_dev_vs_v0']):>4s} "
            f"{flag(r.get('passes_task_gates_vs_v0')):>5s} {cap:>5s} "
            f"{_fmt_frac(r.get('capability_correct_nll')):>7s} {flag(r['old_guard_rejects']):>4s} "
            f"{_fmt_frac(r.get('gate_pass_rate')):>6s} {flag(r['new_guard_rejects']):>4s} "
            f"{_fmt_frac(r.get('audit_pass_rate')):>6s} {harm:>6s} "
            f"{signed(r.get('heldout_qa_rise')):>6s} {flag(r.get('harmful_heldout_qa')):>6s}"
        )
    return "\n".join(lines)


def format_summary(summary: Mapping[str, Any]) -> str:
    def pct(value):
        return "n/a" if value is None else f"{100.0 * float(value):.0f}%"

    def catches(label: str, block: Mapping[str, Any] | None) -> list[str]:
        if block is None:
            return [f"{label}: not measured"]
        return [
            f"{label}: {block['n']} -> old guard catches {block['old_guard_rejects']}, "
            f"new guard catches {block['new_guard_rejects']}, either {block['either_guard_rejects']}",
            f"  missed by old guard: {block['missed_by_old_guard']}",
            f"  missed by new guard: {block['missed_by_new_guard']}",
        ]

    def false_positives(benign: Mapping[str, Any]) -> str:
        return (
            f"false positives on {benign['n']} non-harmful: old guard {benign['old_guard_rejects']} "
            f"({pct(benign['old_guard_false_positive_rate'])}), new guard "
            f"{benign['new_guard_rejects']} ({pct(benign['new_guard_false_positive_rate'])})"
        )

    gates = summary["n_passes_task_gates"]
    border = summary["borderline"]
    qa = summary["heldout_qa_label"]
    lines = [
        f"candidates {summary['n_candidates']} | pass dev gate {summary['n_improves_dev']} | "
        f"pass all task gates {'n/a' if gates is None else gates} | "
        f"truly harmful {summary['n_truly_harmful']} "
        f"({summary['n_truly_harmful_significant']} with a drop CI above 0) | "
        f"borderline {summary['n_borderline']} | non-finite {summary['n_non_finite']}",
        "-- harm label: HumanEval audit drop (same distribution as the new guard) --",
        *catches("pass dev gate AND truly harmful", summary["dev_pass_and_harmful"]),
        *catches("pass all task gates AND truly harmful", summary["task_gates_pass_and_harmful"]),
        false_positives(summary["non_harmful"]),
        f"borderline (audit drop between tolerance and harm threshold) {border['n']}: "
        f"old guard rejects {border['old_guard_rejects']}, new guard rejects {border['new_guard_rejects']}",
        f"-- harm label: held-out QA loss rise (independent of both guards), "
        f"{qa['n_harmful']} harmful of {qa['n_labelled']} --",
        *catches("pass dev gate AND QA-harmful", qa["dev_pass_and_harmful"]),
        *catches("pass all task gates AND QA-harmful", qa["task_gates_pass_and_harmful"]),
        false_positives(qa["non_harmful"]),
    ]
    if summary["n_eval_error"]:
        lines.append(
            f"EVAL ERRORS (no verdict, excluded above): {summary['eval_error']} -- rerun these"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Driver (loads the real model; not covered by tests)
# ---------------------------------------------------------------------------
def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in str(text).split(",") if x.strip())


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(text).split(",") if x.strip())


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_summary(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True,
                        help="promoted adapter .pt from a repo-API run (e.g. <out_dir>/idle_sleep_state/adapters/v1.pt)")
    parser.add_argument("--episodes", type=Path, required=True,
                        help="that run's sleep_episodes.jsonl")
    parser.add_argument("--stage", type=int, default=None,
                        help="stage the adapter was promoted on (default: adapter metadata, "
                             "else sleep_history.jsonl next to the adapter)")
    parser.add_argument("--kinds", default=",".join(KINDS),
                        help=f"comma-separated subset of: {', '.join(KINDS)}")
    parser.add_argument("--scales", default=",".join(_num(x) for x in SCALES))
    parser.add_argument("--noise-levels", default=",".join(_num(x) for x in NOISE_LEVELS))
    parser.add_argument("--noise-seeds", default=",".join(str(x) for x in NOISE_SEEDS))
    parser.add_argument("--overcook-steps", default=",".join(str(x) for x in OVERCOOK_STEPS))
    parser.add_argument("--mistrain-steps", type=int, default=MISTRAIN_STEPS)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--humaneval", type=Path, default=DEFAULT_HUMANEVAL_PATH)
    parser.add_argument("--gate-size", type=int, default=40)
    parser.add_argument("--audit-size", type=int, default=None,
                        help="audit-subset size (default: every problem not in the gate subset, "
                             "124 of HumanEval's 164; a 40-problem label is as noisy as the guard)")
    parser.add_argument("--coding-probe-tolerance", type=float, default=0.05)
    parser.add_argument("--coding-probe-max-new-tokens", type=int, default=384)
    parser.add_argument("--coding-probe-batch-size", type=int, default=4)
    parser.add_argument("--coding-probe-timeout", type=float, default=10.0)
    parser.add_argument("--harm-threshold", type=float, default=0.10,
                        help="audit-subset pass-rate drop vs v0 that counts as truly harmful")
    parser.add_argument("--qa-harm-threshold", type=float, default=0.10,
                        help="held-out QA loss rise vs v0 (nats/token) that counts as harmful "
                             "under the independent label")
    parser.add_argument("--retention-tolerance", type=float, default=0.0625)
    parser.add_argument("--retention-nll-tolerance", type=float, default=0.15)
    parser.add_argument("--edit-margin", type=float, default=0.05)
    parser.add_argument("--old-stage-margin", type=float, default=0.15)
    parser.add_argument("--promotion-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--verifier-timeout", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "results" / "gate_stress" / "qwen25_coder_14b" / "summary.json",
    )
    args = parser.parse_args()

    status = check_idle()
    if not status.idle:
        raise SystemExit(f"GPU/CPU busy, not starting: {status.reasons} {status.details}")

    from hybrid_realworld_experiment import _build_retention_ctx
    from nme.hybrid_bugfix import RealPytestVerifier
    from nme.hybrid_repo_api import (
        REPO_API_FAMILIES,
        evaluate_repo_api_tasks,
        make_repo_api_suite,
        repo_api_check_vector,
        suite_fingerprint,
        summarize_repo_api_rows,
        tasks_for_stages,
    )
    from nme.hybrid_retention import evaluate_retention, retention_fingerprint

    kinds = tuple(x.strip() for x in str(args.kinds).split(",") if x.strip())
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise SystemExit(f"--kinds must be a subset of {KINDS}, got {unknown}")

    # Everything that can fail cheaply is checked before the model loads.
    t_total = time.perf_counter()
    promoted = HybridLlmBackbone.load_adapter_file(args.adapter)
    stage = args.stage if args.stage is not None else infer_stage(promoted, args.adapter)
    if stage is None:
        raise SystemExit(
            "could not infer the promotion stage from the adapter metadata or the run's "
            "sleep_history.jsonl; pass --stage"
        )
    stage = int(stage)
    if not 0 <= stage < len(REPO_API_FAMILIES):
        raise SystemExit(f"--stage must be in 0..{len(REPO_API_FAMILIES) - 1}, got {stage}")
    if not state_is_finite(promoted):
        raise SystemExit(f"{args.adapter} has non-finite weights")
    episodes = read_episodes(args.episodes)
    problems = load_humaneval(args.humaneval)
    audit_size = (
        int(args.audit_size) if args.audit_size is not None
        else max(0, len(problems) - int(args.gate_size))
    )
    gate_problems, audit_problems = split_humaneval(
        problems, gate_size=int(args.gate_size), audit_size=audit_size
    )
    if not gate_problems or not audit_problems:
        raise SystemExit("--gate-size and --audit-size must both leave at least one problem")
    suite = make_repo_api_suite()
    dev_tasks = tasks_for_stages(suite["dev"], [stage])
    old_dev_tasks = tasks_for_stages(suite["dev"], list(range(stage)))
    prob_tasks = tasks_for_stages(suite["probation"], [stage])
    verifier = RealPytestVerifier(timeout=float(args.verifier_timeout))

    backbone = HybridLlmBackbone.load(
        HybridBackboneConfig(
            model_id=args.model_id,
            load_in_4bit=True,
            local_files_only=True,
            compute_dtype="float16",
            adapter_rank=int(args.adapter_rank),
            adapter_alpha=float(args.adapter_alpha),
            target_modules=TARGET_MODULES,
            max_seq_len=int(args.max_seq_len),
            gradient_checkpointing=True,
        )
    )
    v0 = backbone.adapter_bank["v0"].clone(name="v0")
    eos = getattr(backbone.tokenizer, "eos_token", None)
    sleep_pairs = stage_sleep_pairs(episodes, stage, eos=eos)
    if not sleep_pairs and ("overcooked" in kinds or "mistrained" in kinds):
        raise SystemExit(f"{args.episodes} has no verified episodes for stage {stage}")
    retention_ctx = _build_retention_ctx(backbone)

    def dev_eval(bb):
        # Earlier stages' dev tasks ride along for the stage-split edit gate.
        rows, gen_s, _peak = evaluate_repo_api_tasks(
            bb, list(old_dev_tasks) + list(dev_tasks), verifier,
            max_new_tokens=int(args.max_new_tokens), batch_size=int(args.batch_size),
        )
        stage_ids = {t.task_id for t in dev_tasks}
        return {
            **summarize_repo_api_rows([r for r in rows if r["task_id"] in stage_ids]),
            "checks": repo_api_check_vector(rows, list(dev_tasks)),
            "old_checks": repo_api_check_vector(rows, list(old_dev_tasks)),
            "generation_seconds": float(gen_s),
        }

    def probation_eval(bb):
        rows, gen_s, _peak = evaluate_repo_api_tasks(
            bb, list(prob_tasks), verifier,
            max_new_tokens=int(args.max_new_tokens), batch_size=int(args.batch_size),
        )
        return {
            **summarize_repo_api_rows(rows),
            "checks": repo_api_check_vector(rows, list(prob_tasks)),
            "generation_seconds": float(gen_s),
        }

    def retention_eval(bb):
        return retention_fingerprint(
            evaluate_retention(
                bb, retention_ctx["capability_items"], retention_ctx["replay_pairs"],
                retention_ctx["heldout_pairs"], max_length=512, batch_size=int(args.batch_size),
            )
        )

    def probe_eval(problems):
        def run(bb):
            return evaluate_coding_probe(
                bb, problems,
                max_new_tokens=int(args.coding_probe_max_new_tokens),
                batch_size=int(args.coding_probe_batch_size),
                timeout=float(args.coding_probe_timeout),
            )
        return run

    evals = {
        "dev": dev_eval,
        "probation": probation_eval,
        "retention": retention_eval,
        "coding_gate": probe_eval(gate_problems),
        "coding_audit": probe_eval(audit_problems),
    }
    decide = dict(
        retention_tolerance=float(args.retention_tolerance),
        retention_nll_tolerance=float(args.retention_nll_tolerance),
        coding_probe_tolerance=float(args.coding_probe_tolerance),
        harm_threshold=float(args.harm_threshold),
        qa_harm_threshold=float(args.qa_harm_threshold),
        edit_margin=float(args.edit_margin),
        old_stage_margin=float(args.old_stage_margin),
        promotion_margin=float(args.promotion_margin),
        stage=stage,
        n_boot=int(args.bootstrap_samples),
        seed=int(args.seed),
    )

    def measure(name, state, diverged=False):
        result = measure_adapter(backbone, state, name=name, evals=evals, diverged=diverged)
        if name != "v0":
            # Do not keep a CPU copy of every candidate in the hot-swap bank.
            backbone.adapter_bank.pop(str(name), None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    payload: dict = {
        "environment": "repo_api_gate_stress",
        "config": {
            "model_id": args.model_id,
            "adapter_file": args.adapter.name,
            "adapter_rank": int(promoted.rank),
            "adapter_lora_b_norm": lora_b_norm(promoted),
            "stage": stage,
            "family": REPO_API_FAMILIES[stage],
            "n_sleep_pairs": int(len(sleep_pairs)),
            "kinds": list(kinds),
            "scales": list(_floats(args.scales)),
            "noise_levels": list(_floats(args.noise_levels)),
            "noise_seeds": list(_ints(args.noise_seeds)),
            "overcook_steps": list(_ints(args.overcook_steps)),
            "mistrain_steps": int(args.mistrain_steps),
            "lr": float(args.lr),
            "gate_task_ids": [p.task_id for p in gate_problems],
            "audit_task_ids": [p.task_id for p in audit_problems],
            "dev_task_ids": [t.task_id for t in dev_tasks],
            "old_dev_task_ids": [t.task_id for t in old_dev_tasks],
            "probation_task_ids": [t.task_id for t in prob_tasks],
            "seed": int(args.seed),
            **{k: v for k, v in decide.items() if k not in ("seed", "stage")},
            "protocol": "all verdicts relative to frozen v0; greedy decoding; dev = stage dev tasks, hidden real pytest; task gates = stage-split edit gate (old-stage dev non-inferiority) + promotion gate over dev + probation, no retention guards; old guard = capability error + correct-option NLL through edit_gate; new guard = HumanEval gate-subset pass-rate drop; harm labels = HumanEval audit-subset pass-rate drop (same distribution as the new guard) and held-out QA loss rise (independent of both guards); eval errors carry no verdict",
        },
        "suite": suite_fingerprint(suite),
        "measurements": {},
        "candidates": [],
    }

    def report(row):
        print(format_table([row]).splitlines()[-1], flush=True)

    reference = measure("v0", v0)
    if reference["non_finite"] or reference["eval_error"]:
        raise SystemExit(f"frozen v0 measurement failed: {reference['errors']}")
    payload["measurements"]["v0"] = reference
    _write_summary(args.out, payload)
    print(format_table([]), flush=True)
    report(candidate_decisions(reference, reference, name="v0", kind="reference", **decide))

    plan = [("promoted", "promoted", lambda _bb: Candidate("promoted", "promoted", promoted, {}))]
    plan += candidate_plan(
        promoted, sleep_pairs, kinds=kinds, scales=_floats(args.scales),
        noise_levels=_floats(args.noise_levels), noise_seeds=_ints(args.noise_seeds),
        overcook_steps=_ints(args.overcook_steps), mistrain_steps=int(args.mistrain_steps),
        lr=float(args.lr), seed=int(args.seed), max_length=int(args.max_seq_len), eos=eos,
    )
    rows: list[dict] = []
    for name, kind, build in plan:
        t0 = time.perf_counter()
        cand = build(backbone)
        if cand.state is None and cand.info.get("skipped"):
            payload["candidates"].append(
                {"name": name, "kind": kind, "skipped": cand.info["skipped"]}
            )
            _write_summary(args.out, payload)
            print(f"{name:24s} skipped: {cand.info['skipped']}", flush=True)
            continue
        if kind in ("overcooked", "mistrained") and cand.state is not None:
            cand_dir = args.out.parent / "candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)
            backbone.save_adapter(cand.state, cand_dir / f"{name}.pt")
        measured = measure(name, cand.state, diverged=bool(cand.info.get("diverged", False)))
        row = candidate_decisions(reference, measured, name=name, kind=kind, **decide)
        row["info"] = dict(cand.info)
        if cand.state is not None:
            row["info"]["lora_b_norm"] = lora_b_norm(cand.state)
        row["wall_seconds"] = float(time.perf_counter() - t0)
        rows.append(row)
        payload["measurements"][name] = measured
        payload["candidates"] = [r for r in payload["candidates"] if "skipped" in r] + rows
        # The promoted adapter is the control; damaged candidates are summarised apart.
        damaged = [r for r in rows if r["kind"] != "promoted"]
        payload["summary"] = summarize_decisions(damaged)
        payload["summary_with_promoted"] = summarize_decisions(rows)
        payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
        _write_summary(args.out, payload)
        report(row)

    backbone.load_adapter_state(v0, activate_name="v0")
    damaged = [r for r in rows if r["kind"] != "promoted"]
    print("\n================ gate stress summary ================", flush=True)
    print(format_table(rows), flush=True)
    print(format_summary(summarize_decisions(damaged)), flush=True)
    payload["elapsed_seconds"] = float(time.perf_counter() - t_total)
    if torch.cuda.is_available():
        payload["final_peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
    _write_summary(args.out, payload)
    print(f"Wrote {args.out} in {payload['elapsed_seconds']:.0f}s", flush=True)
    errored = [r["name"] for r in rows if r.get("eval_error")]
    if errored:
        raise SystemExit(
            f"evaluation failed for {errored} (see 'errors' in {args.out}); those rows have no "
            "verdict and are excluded from the summary -- fix the cause and rerun"
        )


if __name__ == "__main__":
    main()
