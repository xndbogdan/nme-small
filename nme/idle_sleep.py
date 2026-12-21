"""Lightweight local idle sleep-distillation runner.

Normal local use produces verified repair episodes ``(prompt, diff,
verifier_pass)`` in a JSONL log.  When the machine is idle -- no other GPU
compute process, enough free VRAM, CPU load below threshold -- a sleep cycle
distills pending verified episodes into the active NME LoRA adapter, gates the
candidate on held-out real-pytest tasks plus the audited retention probes, and
promotes it only if every gate passes (otherwise it rolls back).  The runner
never squeezes onto an occupied GPU/CPU: it reports what is occupying the
resource and skips.

Pieces:
  * ``SleepEpisode`` / ``make_patch_diff`` / ``append_episode`` / ``read_episodes``
  * ``IdleStatus`` / ``check_idle`` / ``list_gpu_processes``
  * ``AdapterStore`` (atomic active pointer, adapter files, history, replay)
  * ``stage_split_edit_gate`` (strict new-stage + non-inferior old-stage gate)
  * ``IdleSleepConfig`` / ``IdleSleepRunner`` (one stage batch per ``run_once``)

Only episodes with a real verifier pass (``verifier_pass is True``) are
trained on.  Gate tasks are real-pytest tasks (never trained on); retention is
audited with the never-trained 48-item capability probe + disjoint held-out QA
probe (the trained-on 12-item replay bank is audit-only and never gates).
"""

from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from nme.hybrid_nme import (
    GateDecision,
    edit_gate,
    paired_bootstrap_ci,
    promotion_gate,
)

# ---------------------------------------------------------------------------
# Small JSON helpers
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _has_nonzero_lora_b(state: Any) -> bool:
    """True when an adapter snapshot carries trained (nonzero) lora_B."""
    layers = getattr(state, "layers", None)
    if not isinstance(layers, dict):
        return False  # duck-typed test stand-ins carry no tensors
    for value in layers.values():
        b = value[1]
        try:
            if bool((b != 0).any()):
                return True
        except Exception:
            return False
    return False


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: Mapping[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_jsonable(record), sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


# ---------------------------------------------------------------------------
# Episode log
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SleepEpisode:
    """One logged local-use episode: prompt, diff and real verifier outcome."""

    episode_id: str
    task_id: str
    stage: int
    prompt: str
    completion: str
    diff: str
    verifier_pass: bool
    verifier_score: float = 0.0
    verifier_tests_passed: int = 0
    verifier_tests_total: int = 0
    source: str = "local_use"
    created_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return (
            self.verifier_pass is True
            and bool(str(self.prompt).strip())
            and bool(str(self.completion).strip())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "stage": int(self.stage),
            "prompt": self.prompt,
            "completion": self.completion,
            "diff": self.diff,
            "verifier_pass": bool(self.verifier_pass),
            "verifier_score": float(self.verifier_score),
            "verifier_tests_passed": int(self.verifier_tests_passed),
            "verifier_tests_total": int(self.verifier_tests_total),
            "source": self.source,
            "created_at": float(self.created_at),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SleepEpisode":
        episode_id = str(payload["episode_id"])
        task_id = str(payload["task_id"])
        stage = int(payload["stage"])
        prompt = str(payload["prompt"])
        completion = str(payload["completion"])
        diff = str(payload.get("diff", ""))
        verifier_pass = payload["verifier_pass"]
        if not isinstance(verifier_pass, bool):
            raise ValueError("verifier_pass must be a JSON boolean")
        return cls(
            episode_id=episode_id,
            task_id=task_id,
            stage=stage,
            prompt=prompt,
            completion=completion,
            diff=diff,
            verifier_pass=verifier_pass,
            verifier_score=float(payload.get("verifier_score", 0.0)),
            verifier_tests_passed=int(payload.get("verifier_tests_passed", 0)),
            verifier_tests_total=int(payload.get("verifier_tests_total", 0)),
            source=str(payload.get("source", "local_use")),
            created_at=float(payload.get("created_at", 0.0)),
            metadata=dict(payload.get("metadata") or {}),
        )


def make_patch_diff(
    before_code: str,
    after_code: str,
    *,
    filename: str = "solution.py",
) -> str:
    """Unified diff of a verified repair against the buggy source."""
    diff = difflib.unified_diff(
        str(before_code).splitlines(),
        str(after_code).splitlines(),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        lineterm="",
    )
    return "\n".join(diff)


def append_episode(path: str | Path, episode: SleepEpisode) -> SleepEpisode:
    """Validate and append one episode record to a JSONL log."""
    if not str(episode.prompt).strip() or not str(episode.completion).strip():
        raise ValueError("episode prompt and completion must be non-empty")
    if not isinstance(episode.verifier_pass, bool):
        raise TypeError("episode verifier_pass must be a bool")
    record = episode.to_dict()
    if not record["created_at"]:
        record["created_at"] = time.time()
    if not record["episode_id"]:
        raise ValueError("episode_id must be non-empty")
    _append_jsonl(Path(path), record, fsync=True)
    return SleepEpisode.from_dict(record)


def new_episode_id(task_id: str) -> str:
    return f"{task_id}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"


def read_episodes(path: str | Path, *, strict: bool = False) -> list[SleepEpisode]:
    """Read all valid episode records; malformed lines are skipped by default."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[SleepEpisode] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            out.append(SleepEpisode.from_dict(payload))
        except Exception:
            if strict:
                raise
    return out


# ---------------------------------------------------------------------------
# Idle resource check (halt, do not squeeze)
# ---------------------------------------------------------------------------


@dataclass
class IdleStatus:
    idle: bool
    reasons: list[str]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"idle": bool(self.idle), "reasons": list(self.reasons), "details": dict(self.details)}


def list_gpu_processes() -> list[dict[str, Any]]:
    """List compute processes on the GPU via nvidia-smi or rocm-smi."""
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            proc = subprocess.run(
                [
                    exe,
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                out: list[dict[str, Any]] = []
                for line in proc.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3 and parts[0].isdigit():
                        try:
                            mem_mb = float(parts[2])
                        except ValueError:
                            mem_mb = 0.0
                        out.append(
                            {
                                "pid": int(parts[0]),
                                "name": parts[1],
                                "memory_bytes": int(mem_mb * 1024 * 1024),
                                "backend": "cuda",
                            }
                        )
                return out
        except Exception:
            pass
    exe = shutil.which("rocm-smi")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "--showpids", "--json"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                system = data.get("system", {}) if isinstance(data, dict) else {}
                out = []
                for key, val in system.items():
                    pid_str = str(key).replace("PID", "").strip()
                    if not pid_str.isdigit():
                        continue
                    fields = [f.strip() for f in str(val).split(",")]
                    mem = 0
                    if len(fields) > 2:
                        try:
                            mem = int(float(fields[2]))
                        except ValueError:
                            mem = 0
                    out.append(
                        {
                            "pid": int(pid_str),
                            "name": fields[0] if fields else "",
                            "memory_bytes": mem,
                            "backend": "rocm",
                        }
                    )
                return out
        except Exception:
            pass
    return []


def check_idle(
    *,
    device_index: int = 0,
    min_free_gb: float = 13.0,
    max_cpu_load: float = 2.0,
    ignore_pids: Iterable[int] | None = None,
    require_no_other_gpu_processes: bool = True,
    mem_get_info: Callable[[], tuple[int, int]] | None = None,
    process_lister: Callable[[], list[dict[str, Any]]] | None = None,
    loadavg: Callable[[], tuple[float, ...]] | None = None,
    cpu_count: int | None = None,
) -> IdleStatus:
    """Decide whether the machine is idle enough for a sleep cycle.

    All probes are injectable for tests.  The function is deliberately
    conservative: any other GPU compute process, insufficient free VRAM or
    high 1-minute CPU load marks the machine busy, and the runner then reports
    what is occupying the resource instead of squeezing work in.
    """
    reasons: list[str] = []
    details: dict[str, Any] = {}

    # GPU memory
    if mem_get_info is None:
        try:
            import torch

            if torch.cuda.is_available():
                idx = int(device_index)

                def _default_mem_get_info() -> tuple[int, int]:
                    return torch.cuda.mem_get_info(idx)

                mem_get_info = _default_mem_get_info
        except Exception:
            mem_get_info = None
    if mem_get_info is None:
        reasons.append("cuda_unavailable")
        details["gpu_available"] = False
    else:
        details["gpu_available"] = True
        try:
            free_b, total_b = mem_get_info()
            free_gb = float(free_b) / 1e9
            total_gb = float(total_b) / 1e9
            details["gpu_free_gb"] = round(free_gb, 3)
            details["gpu_total_gb"] = round(total_gb, 3)
            if free_gb < float(min_free_gb):
                reasons.append("gpu_free_below_threshold")
        except Exception as exc:  # pragma: no cover - defensive
            reasons.append("gpu_query_failed")
            details["gpu_query_error"] = repr(exc)

    # Other GPU processes
    other: list[dict[str, Any]] = []
    if require_no_other_gpu_processes:
        lister = process_lister or list_gpu_processes
        try:
            procs = list(lister())
        except Exception:
            procs = []
        # The probing process itself can appear as a KFD/compute client after
        # the memory query initialises CUDA; it is never an "other process".
        ignored = {int(p) for p in (ignore_pids or [])} | {os.getpid()}
        other = [p for p in procs if int(p.get("pid", -1)) not in ignored]
        if other:
            reasons.append("other_gpu_processes")
    details["gpu_processes"] = other
    details["min_free_gb"] = float(min_free_gb)

    # CPU load
    getload = loadavg or (lambda: os.getloadavg())
    try:
        load1 = float(getload()[0])
        details["cpu_load_1m"] = round(load1, 3)
        n_cpu = int(cpu_count or os.cpu_count() or 1)
        details["cpu_count"] = n_cpu
        details["max_cpu_load"] = float(max_cpu_load)
        if load1 > float(max_cpu_load):
            reasons.append("cpu_load_above_threshold")
    except Exception:  # pragma: no cover - defensive
        details["cpu_load_1m"] = None

    return IdleStatus(idle=not reasons, reasons=reasons, details=details)


# ---------------------------------------------------------------------------
# Persistent adapter store
# ---------------------------------------------------------------------------


class AdapterStore:
    """State directory: adapter files, active pointer, history, replay pairs."""

    def __init__(self, state_dir: str | Path):
        self.root = Path(state_dir)
        self.adapters_dir = self.root / "adapters"
        self.adapters_dir.mkdir(parents=True, exist_ok=True)
        self.active_path = self.root / "active.json"
        self.history_path = self.root / "sleep_history.jsonl"
        self.processed_path = self.root / "processed_episodes.json"
        self.replay_path = self.root / "promoted_replay.jsonl"

    def adapter_path(self, name: str) -> Path:
        return self.adapters_dir / f"{name}.pt"

    def active_info(self) -> dict[str, Any] | None:
        if not self.active_path.exists():
            return None
        try:
            data = json.loads(self.active_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def set_active(
        self,
        name: str,
        *,
        generation: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        info = {
            "active": str(name),
            "generation": int(generation),
            "updated_at": float(time.time()),
            "metadata": dict(metadata or {}),
        }
        _atomic_write_json(self.active_path, info)
        return info

    def mark_consolidation(self, generation: int) -> None:
        info = self.active_info() or {"active": "v0", "generation": 0, "metadata": {}}
        info["last_consolidation_generation"] = int(generation)
        info["updated_at"] = float(time.time())
        _atomic_write_json(self.active_path, info)

    def consolidation_done(self) -> bool:
        info = self.active_info() or {}
        return info.get("last_consolidation_generation") == info.get("generation")

    def load_processed(self) -> set[str]:
        if not self.processed_path.exists():
            return set()
        try:
            data = json.loads(self.processed_path.read_text(encoding="utf-8"))
        except Exception:
            return set()
        if not isinstance(data, list):
            return set()
        return {str(x) for x in data}

    def mark_processed(self, episode_ids: Iterable[str]) -> None:
        current = self.load_processed()
        current.update(str(x) for x in episode_ids)
        _atomic_write_json(self.processed_path, sorted(current))

    def append_history(self, record: Mapping[str, Any]) -> None:
        _append_jsonl(self.history_path, record)

    def read_history(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                continue
            if isinstance(payload, dict):
                out.append(payload)
        return out

    def append_promoted_pairs(self, pairs: Sequence[tuple[str, str]]) -> None:
        for prompt, completion in pairs:
            _append_jsonl(
                self.replay_path,
                {"prompt": str(prompt), "completion": str(completion)},
            )

    def load_promoted_pairs(
        self, *, limit: int | None = None
    ) -> list[tuple[str, str]]:
        if not self.replay_path.exists():
            return []
        pairs: list[tuple[str, str]] = []
        for line in self.replay_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                pairs.append((str(payload["prompt"]), str(payload["completion"])))
            except Exception:
                continue
        if limit is not None and int(limit) > 0:
            pairs = pairs[-int(limit):]
        return pairs


# ---------------------------------------------------------------------------
# Gate helpers
# ---------------------------------------------------------------------------


def _canonical_check_vector(
    rows: Sequence[Mapping[str, Any]], tasks: Sequence[Any]
) -> list[float]:
    """Per-hidden-test check vector aligned across rows/policies.

    One entry per hidden test function in source order.  Rows missing a task
    or an outcome count as failed, so paired bootstrap arrays always have the
    same length even when a candidate emits unparseable code.
    """
    by_task = {str(row.get("task_id")): row for row in rows}
    out: list[float] = []
    for task in tasks:
        row = by_task.get(str(task.task_id), {})
        outcome_map = {
            str(name): bool(ok) for name, ok in (row.get("outcomes") or [])
        }
        names = list(
            re.findall(
                r"^def\s+(test_[A-Za-z0-9_]+)\s*\(",
                str(getattr(task, "hidden_tests", "")),
                flags=re.M,
            )
        )
        for name in names:
            out.append(1.0 if outcome_map.get(name, False) else 0.0)
    return out


def _slim_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Gate rows as logged by ``log_gate_rows``."""
    return [
        {k: _jsonable(r.get(k)) for k in
         ("task_id", "stage", "tests_passed", "tests_total", "outcomes", "code")}
        for r in rows
    ]


def _decision_dict(decision: GateDecision) -> dict[str, Any]:
    return {
        "accepted": bool(decision.accepted),
        "reason": str(decision.reason),
        "stats": _jsonable(dict(decision.stats)),
    }


def summarize_retention(metrics: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "capability_accuracy",
        "capability_error",
        "capability_correct",
        "capability_total",
        "capability_correct_nll",
        "capability_margin",
        "replay_qa_loss",
        "legacy_retention_loss",
        "heldout_qa_loss",
        "trained_on_capability_probe",
    )
    return {k: _jsonable(metrics[k]) for k in keep if k in metrics}


def stage_split_edit_gate(
    cur_new: Sequence[float],
    cand_new: Sequence[float],
    cur_old: Sequence[float] | None,
    cand_old: Sequence[float] | None,
    *,
    margin: float = 0.05,
    old_margin: float = 0.15,
    n_boot: int = 2000,
    seed: int = 0,
    current_retention: float | None = None,
    candidate_retention: float | None = None,
    retention_tolerance: float = 0.0625,
    current_retention_nll: float | None = None,
    candidate_retention_nll: float | None = None,
    retention_nll_tolerance: float | None = None,
    n_new_tasks: int = 0,
    n_old_tasks: int = 0,
) -> GateDecision:
    """Strict new-stage improvement + non-inferiority on previous stages.

    Both sub-gates share the audited capability retention guards (capability
    error tolerance and optional correct-option NLL guard).
    """
    new_dec = edit_gate(
        cur_new,
        cand_new,
        mode="strict",
        margin=margin,
        n_boot=n_boot,
        seed=seed,
        current_retention=current_retention,
        candidate_retention=candidate_retention,
        retention_tolerance=retention_tolerance,
        current_retention_nll=current_retention_nll,
        candidate_retention_nll=candidate_retention_nll,
        retention_nll_tolerance=retention_nll_tolerance,
    )
    old_cur = list(cur_old or [])
    old_cand = list(cand_old or [])
    if old_cur and old_cand:
        old_dec = edit_gate(
            old_cur,
            old_cand,
            mode="non_inferior",
            margin=old_margin,
            n_boot=n_boot,
            seed=seed + 1,
        )
    else:
        old_dec = GateDecision(
            True,
            "no_previous_stage_tasks",
            {"n": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        )
    accepted = bool(new_dec.accepted and old_dec.accepted)
    if accepted:
        reason = "stage_improvement_and_old_non_inferior"
    elif not new_dec.accepted:
        reason = f"new_stage:{new_dec.reason}"
    else:
        reason = f"old_stage:{old_dec.reason}"
    overall = paired_bootstrap_ci(
        list(cur_new) + old_cur,
        list(cand_new) + old_cand,
        n_boot=n_boot,
        seed=seed + 2,
    )
    new_cur_list = list(cur_new)
    new_cand_list = list(cand_new)
    cur_all = new_cur_list + old_cur
    cand_all = new_cand_list + old_cand
    stats: dict[str, Any] = {
        "mean_delta": float(overall["mean_delta"]),
        "ci_low": float(overall["ci_low"]),
        "ci_high": float(overall["ci_high"]),
        "n": int(overall["n"]),
        "current_passed": int(round(sum(cur_all))),
        "candidate_passed": int(round(sum(cand_all))),
        "new_stage": {
            "accepted": bool(new_dec.accepted),
            "reason": str(new_dec.reason),
            "n_tasks": int(n_new_tasks),
            "n_checks": int(len(new_cur_list)),
            "current_passed": int(round(sum(new_cur_list))),
            "candidate_passed": int(round(sum(new_cand_list))),
            **new_dec.stats,
        },
        "previous_stages": {
            "accepted": bool(old_dec.accepted),
            "reason": str(old_dec.reason),
            "n_tasks": int(n_old_tasks),
            "n_checks": int(len(old_cur)),
            "current_passed": int(round(sum(old_cur))),
            "candidate_passed": int(round(sum(old_cand))),
            **old_dec.stats,
        },
    }
    for key in ("retention_delta", "retention_nll_delta"):
        if key in new_dec.stats:
            stats[key] = new_dec.stats[key]
    return GateDecision(accepted, reason, stats)


def coding_probe_gate(
    current_pass_rate: float | None,
    candidate_pass_rate: float | None,
    *,
    tolerance: float = 0.05,
) -> GateDecision:
    """Generative coding-probe guard: pass rate may not drop more than ``tolerance``.

    Fails closed when either pass rate is missing or non-finite.  A drop of
    exactly ``tolerance`` is allowed (a tiny epsilon absorbs float error, e.g.
    2 of 40 problems at the default 0.05).
    """
    try:
        cur = float(current_pass_rate)  # type: ignore[arg-type]
        cand = float(candidate_pass_rate)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        cur, cand = float("nan"), float("nan")
    drop = cur - cand
    stats = {
        "current_pass_rate": cur,
        "candidate_pass_rate": cand,
        "drop": drop,
        "tolerance": float(tolerance),
    }
    if not np.isfinite(drop):
        return GateDecision(False, "coding_probe_unavailable", stats)
    if drop > float(tolerance) + 1e-9:
        return GateDecision(False, f"coding_probe_drop>{float(tolerance):.3f}", stats)
    return GateDecision(True, "coding_probe_ok", stats)


def doc_following_gate(
    reference_pass_rate: float | None,
    candidate_pass_rate: float | None,
    *,
    tolerance: float = 0.05,
) -> GateDecision:
    """In-context doc-following guard: with the API source in the prompt, the
    candidate's hidden-check pass rate may not fall more than ``tolerance``
    below the reference (the frozen model's).

    Same rule as :func:`coding_probe_gate`: fails closed when either rate is
    missing or non-finite, and a drop of exactly ``tolerance`` is allowed
    (2 of 40 checks at the default 0.05).  A non-finite or negative tolerance
    also fails closed rather than letting every candidate through.
    """
    try:
        ref = float(reference_pass_rate)  # type: ignore[arg-type]
        cand = float(candidate_pass_rate)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        ref, cand = float("nan"), float("nan")
    try:
        tol = float(tolerance)
    except (TypeError, ValueError):
        tol = float("nan")
    drop = ref - cand
    stats = {
        "reference_pass_rate": ref,
        "candidate_pass_rate": cand,
        "drop": drop,
        "tolerance": tol,
    }
    if not (np.isfinite(drop) and np.isfinite(tol) and tol >= 0.0):
        return GateDecision(False, "doc_guard_unavailable", stats)
    if drop > float(tolerance) + 1e-9:
        return GateDecision(False, f"doc_guard_drop>{float(tolerance):.3f}", stats)
    return GateDecision(True, "doc_guard_ok", stats)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class IdleSleepConfig:
    state_dir: str | Path = "results/idle_sleep/state"
    episodes_path: str | Path = "results/idle_sleep/episodes.jsonl"
    tune_steps: int = 8
    tune_attempts: int = 2
    lr: float = 1e-3
    weight_decay: float = 0.0
    replay_weight: float = 0.2
    anchor_weight: float = 0.01
    retention_tolerance: float = 0.0625
    retention_nll_tolerance: float = 0.15
    edit_margin: float = 0.05
    old_stage_margin: float = 0.15
    grow_margin: float = 0.05
    prune_margin: float = 0.05
    promotion_margin: float = 0.05
    bootstrap_samples: int = 2000
    max_seq_len: int = 3072
    max_new_tokens: int = 1024
    batch_size: int = 2
    score_batch_size: int = 2
    seed: int = 0
    max_code_replay_episodes: int = 32
    allow_grow: bool = False
    max_rank: int = 4
    allow_prune: bool = False
    min_rank: int = 1
    min_free_gb: float = 13.0
    max_cpu_load: float = 2.0
    require_no_other_gpu_processes: bool = True
    # Opt-in stage isolation.  "grow_freeze": when the active adapter already
    # carries promoted weights, each tune attempt first grows the rank by
    # ``isolation_rank`` (function-preserving) and trains only the new
    # components, so earlier stages' components cannot be overwritten.  Above
    # ``isolation_max_rank`` the attempt falls back to the shared-subspace tune.
    # "grow_mask" grows the same way but trains the new components with
    # every older component masked out of the forward pass (so the new stage
    # is learned on the frozen base, KL teacher included), then keeps all
    # components summed at inference like grow_freeze.  It needs
    # old_stage_pairs="drop" and never falls back to a shared-subspace tune.
    # "route" trains a stage's new block like grow_mask (other stages' blocks
    # masked; a revisited stage keeps its own earlier blocks on, frozen), but
    # keeps the blocks apart at inference too: a lexical router
    # (nme.adapter_routing) sends each prompt to one stage, whose blocks alone
    # are switched on, or to "general", which gets the frozen base.  Which
    # rank range belongs to which stage is recorded in the runner-owned
    # stage_blocks.json.  Every gate scores the routed model.  It needs
    # old_stage_pairs="drop" (a stage replays and distills only its own pairs).
    stage_isolation: str = "none"
    isolation_rank: int = 4
    isolation_max_rank: int = 16
    # A grow from rank r to r' lowers the LoRA scale from alpha/r to alpha/r',
    # so at a fixed lr the new components would move the function r/r' as far
    # per step as a shared-subspace tune.  When set (default) an isolated tune
    # trains lora_B with lr * r'/r, which undoes exactly that.
    isolation_lr_compensation: bool = True
    # What the compensated step is matched to.  "pregrow" (default): a tune at
    # the pre-grow rank r, so a block's step shrinks as blocks accumulate.
    # "block" (opt-in): a fresh block of ``isolation_rank`` (lora_B trains with
    # lr * r'/isolation_rank), so every block steps alike whatever came before.
    isolation_lr_reference: str = "pregrow"
    # Opt-in KL distillation against the active (previously promoted) adapter
    # on the promoted code pairs; weight 0 disables it.  ``distill_measure``
    # only *measures* that KL (before/after each tune) without changing the
    # update, so an undistilled baseline reports the same drift numbers.
    # ``distill_positions``: "completion" (teacher-forced targets, which
    # hard-target replay already pins near zero loss), "prompt" or "all".
    distill_weight: float = 0.0
    distill_topk: int = 64
    max_distill_pairs: int = 32
    distill_measure: bool = False
    distill_positions: str = "completion"
    # Opt-in (defaults keep the previous behaviour):
    # episodes whose ``source`` is listed are tuned on but, on promotion, are
    # not added to the promoted code-replay pool of later stages;
    replay_exclude_sources: tuple[str, ...] = ()
    # after a tune, score the candidate separately on the task pairs of each
    # episode ``source`` (``train.task_loss_after_by_source``).
    loss_by_source: bool = False
    # Opt-in: "drop" leaves other stages' promoted code pairs out of a stage's
    # code replay and KL distillation (QA replay and the general distillation
    # pairs are kept): a stage replays and distills only the pairs it promoted
    # itself.  Pairs with no recorded stage (promoted before the runner
    # tracked stages, or seeded from outside) count as another stage's.
    # "keep" (default) uses every promoted pair, as before.
    old_stage_pairs: str = "keep"

    # Max allowed drop in coding-probe pass rate vs the active adapter; only
    # used when the runner is given a ``coding_probe_eval``.
    coding_probe_tolerance: float = 0.05
    # Max allowed drop in the doc guard's in-context pass rate below the
    # fixed reference (the frozen model); only used when the runner is given
    # a ``doc_guard_eval``.
    doc_guard_tolerance: float = 0.05
    # Diagnostic: score every tuned candidate on the doc guard, not only those
    # both gates accept.  Only accepted candidates are gated by it.
    doc_guard_log_all: bool = False
    # Diagnostic: record what the active and candidate adapters generated on
    # the dev tasks of each tune attempt (code + per-check outcomes).
    log_gate_rows: bool = False
    # Diagnostic: record, per dev task of each tune attempt, how many hidden
    # checks the active and the candidate adapter passed, so a report can give
    # the dev rate of a subset of the gate tasks (e.g. the original two when
    # the gate was run with extra dev tasks).
    log_dev_task_checks: bool = False
    # Diagnostic: run every tune attempt through the full gates but never
    # promote (a passing candidate is recorded as "would_promote" and rolled
    # back), so all attempts start from the same adapter and can be compared.
    # The batch is still consumed (marked processed) so a multi-stage driver
    # moves on; do not point this at a state directory you want to keep.
    # Grow/prune steps are skipped.
    evaluate_only: bool = False
    # Diagnostic: index of the first tune attempt.  Attempt indices drive every
    # per-attempt seed, so an offset replays one specific attempt of an earlier
    # run (same sampling) without running the ones before it.
    attempt_offset: int = 0


STAGE_ISOLATION_MODES = ("none", "grow_freeze", "grow_mask", "route")
GROWING_ISOLATION_MODES = ("grow_freeze", "grow_mask", "route")
# Modes that train a new block with other stages' blocks masked out.
MASKED_ISOLATION_MODES = ("grow_mask", "route")
ISOLATION_LR_REFERENCES = ("pregrow", "block")
OLD_STAGE_PAIR_MODES = ("keep", "drop")
DISTILL_POSITION_MODES = ("completion", "prompt", "all")
# What ``supersede_step`` serves to the superseded stage's prompts.
SERVE_MODES = ("new", "base")


class IdleSleepRunner:
    """Stage-ordered, gated sleep distillation over logged verified episodes.

    ``run_once`` handles one sleep cycle for the earliest stage that has
    unprocessed verified episodes (or a prune-only consolidation when asked and
    nothing is pending).  The backbone may be real (``HybridLlmBackbone``) or a
    duck-typed fake for tests; evaluation is injected through ``gate_eval``
    (real pytest hidden checks -> rows) and ``retention_eval`` (audited probes
    -> metrics dict).

    ``coding_probe_eval`` (optional, ``backbone -> {"pass_rate": ...}``) adds a
    generative coding-probe guard.  It is expensive, so a candidate is only
    probed after both the edit gate and the promotion gate have accepted it;
    a pass-rate drop beyond ``config.coding_probe_tolerance`` versus the active
    adapter blocks the promotion and rolls the candidate back.

    ``doc_guard_eval`` (optional, ``backbone -> {"pass_rate": ...}``) adds the
    in-context doc-following guard: held-out gate tasks scored with the API
    source in the prompt.  Its reference is fixed (``doc_guard_reference``,
    the frozen model's result, measured by the caller); a candidate both gates
    accept is blocked when its pass rate falls more than
    ``config.doc_guard_tolerance`` below it.  It runs before the coding probe,
    so a blocked candidate is never probed.  Without a reference it fails
    closed.

    ``doc_guard_extra`` (optional, ``{name: (eval_fn, reference, tolerance)}``)
    adds parts to the doc guard, each with its own fixed reference and
    tolerance.  They are measured where the main guard is, and a candidate
    passes only if the main guard and every part pass.
    """

    def __init__(
        self,
        backbone,
        *,
        config: IdleSleepConfig,
        gate_eval: Callable[[Any, list[Any]], list[dict[str, Any]]],
        retention_eval: Callable[[Any], dict[str, Any]],
        gate_tasks_by_stage: Mapping[int, Sequence[Any]],
        probation_tasks_by_stage: Mapping[int, Sequence[Any]] | None = None,
        replay_pairs: Sequence[tuple[str, str]] | None = None,
        resource_probe: Callable[[], IdleStatus] | None = None,
        check_vector: Callable[[Sequence[Mapping[str, Any]], Sequence[Any]], list[float]] | None = None,
        logger: Callable[[str], None] | None = None,
        coding_probe_eval: Callable[[Any], dict[str, Any]] | None = None,
        general_distill_pairs: Sequence[tuple[str, str]] | None = None,
        candidate_locked_eval: Callable[[Any, int, int], dict[str, Any]] | None = None,
        doc_guard_eval: Callable[[Any], dict[str, Any]] | None = None,
        doc_guard_reference: Mapping[str, Any] | None = None,
        doc_guard_extra: Mapping[
            str, tuple[Callable[[Any], dict[str, Any]], Mapping[str, Any] | None, float]
        ] | None = None,
    ):
        self.backbone = backbone
        self.config = config
        if str(config.stage_isolation) not in STAGE_ISOLATION_MODES:
            raise ValueError(
                f"unknown stage_isolation {config.stage_isolation!r}; "
                f"expected one of {STAGE_ISOLATION_MODES}"
            )
        if str(config.distill_positions) not in DISTILL_POSITION_MODES:
            raise ValueError(
                f"unknown distill_positions {config.distill_positions!r}; "
                f"expected one of {DISTILL_POSITION_MODES}"
            )
        if str(config.old_stage_pairs) not in OLD_STAGE_PAIR_MODES:
            raise ValueError(
                f"unknown old_stage_pairs {config.old_stage_pairs!r}; "
                f"expected one of {OLD_STAGE_PAIR_MODES}"
            )
        if str(config.isolation_lr_reference) not in ISOLATION_LR_REFERENCES:
            raise ValueError(
                f"unknown isolation_lr_reference {config.isolation_lr_reference!r}; "
                f"expected one of {ISOLATION_LR_REFERENCES}"
            )
        if str(config.isolation_lr_reference) == "block" and not config.isolation_lr_compensation:
            raise ValueError('isolation_lr_reference="block" needs isolation_lr_compensation')
        mode = str(config.stage_isolation)
        if mode in MASKED_ISOLATION_MODES:
            # Hard-target replay of another stage's pairs would train the new
            # block, with the old one masked, to redo the old stage on top of
            # itself; the masked tune is meant to see the new stage only.
            if str(config.old_stage_pairs) != "drop":
                raise ValueError(f'stage_isolation="{mode}" needs old_stage_pairs="drop"')
            # prune_rank reorders components and grow_rank adds shared ones:
            # either would break the one-block-per-stage layout.
            if config.allow_grow or config.allow_prune:
                raise ValueError(f'stage_isolation="{mode}" does not support allow_grow/allow_prune')
        self.gate_eval = gate_eval
        self.retention_eval = retention_eval
        self.gate_tasks_by_stage: dict[int, list[Any]] = {
            int(k): list(v) for k, v in gate_tasks_by_stage.items()
        }
        self.probation_tasks_by_stage: dict[int, list[Any]] = {
            int(k): list(v) for k, v in (probation_tasks_by_stage or {}).items()
        }
        self.replay_pairs: list[tuple[str, str]] = [
            (str(p), str(c)) for p, c in (replay_pairs or [])
        ]
        self.resource_probe = resource_probe or (
            lambda: check_idle(
                min_free_gb=config.min_free_gb,
                max_cpu_load=config.max_cpu_load,
                require_no_other_gpu_processes=config.require_no_other_gpu_processes,
            )
        )
        self._check_vector = check_vector or _canonical_check_vector
        self.log = logger or (lambda _msg: None)
        self.store = AdapterStore(config.state_dir)
        self._row_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._ret_cache: dict[str, dict[str, Any]] = {}
        self.coding_probe_eval = coding_probe_eval
        # (prompt, completion) pairs of general coding prompts, disjoint from
        # every probe.  They join the KL distillation pool of every tune, with
        # the adapter active on entry as the teacher -- the frozen model for the
        # first stage, so a first-stage edit is held near base behaviour too.
        self.general_distill_pairs = [
            (str(p), str(c)) for p, c in (general_distill_pairs or [])
        ]
        self._coding_cache: dict[str, dict[str, Any]] = {}
        self._active_name: str | None = None
        # Diagnostic (optional, ``(backbone, stage, attempt) -> dict``): score every
        # tuned candidate on held-out tasks before any gate decision.  Its
        # result is only recorded (``candidate_locked``); no gate reads it.
        self.candidate_locked_eval = candidate_locked_eval
        self.doc_guard_eval = doc_guard_eval
        # Fixed reference of the doc guard (not per adapter, so a router
        # change does not invalidate it).
        self.doc_guard_reference: dict[str, Any] | None = (
            dict(doc_guard_reference) if doc_guard_reference is not None else None
        )
        if doc_guard_extra and doc_guard_eval is None:
            raise ValueError("doc_guard_extra adds parts to the doc guard; it needs doc_guard_eval")
        self.doc_guard_extra: dict[
            str, tuple[Callable[[Any], dict[str, Any]], dict[str, Any], float]
        ] = {
            str(name): (eval_fn, dict(reference or {}), tolerance)
            for name, (eval_fn, reference, tolerance) in (doc_guard_extra or {}).items()
        }
        # stage_isolation="route": the installed router, the committed
        # per-stage rank blocks, the block the current tune attempt is
        # training (switched on for its stage while the candidate is scored),
        # and how many prompts were routed to each class since the last reset.
        self.router: Any = None
        self._stage_blocks_cache: list[dict[str, int]] = []
        self._pending_block: dict[str, int] | None = None
        self._route_counts: dict[str, int] = {}
        # Routed label -> label whose blocks serve it instead (None: the
        # frozen base).  Empty unless a stage was superseded.
        self._serve_map: dict[str, str | None] = {}

    # -- stage routing (stage_isolation="route") ------------------------------
    def _stage_blocks_path(self) -> Path:
        # Runner-owned, like promoted_pair_stages.json: AdapterStore files
        # keep their format because the benchmark's hidden tests import it.
        return Path(self.config.state_dir) / "stage_blocks.json"

    def _read_stage_blocks(self) -> list[dict[str, int]]:
        """``[{"stage", "start", "end"}]`` rank ranges of promoted blocks."""
        path = self._stage_blocks_path()
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise TypeError("expected a list")
            blocks = [
                {"stage": int(x["stage"]), "start": int(x["start"]), "end": int(x["end"])}
                for x in raw
            ]
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(
                f"unreadable {path} ({exc}); it records which rank components "
                "belong to which stage (stage_isolation='route')"
            ) from exc
        return blocks

    def _check_pending_block(self) -> list[dict[str, int]]:
        """The recorded blocks, after checking the pending one fits next to them."""
        block = self._pending_block
        if block is None:
            raise RuntimeError("route: promoting a candidate without a pending stage block")
        blocks = self._read_stage_blocks()  # validates the file
        for other in blocks:
            if block["start"] < other["end"] and other["start"] < block["end"]:
                raise RuntimeError(
                    f"route: new block {block} overlaps recorded block {other} "
                    f"in {self._stage_blocks_path()}"
                )
        return blocks

    def _commit_pending_block(self, adapter_name: str) -> None:
        block = self._pending_block
        blocks = self._check_pending_block()
        path = self._stage_blocks_path()
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        # The adapter that introduced each block is kept next to it (informative).
        raw.append({**block, "adapter": str(adapter_name)})
        _atomic_write_json(path, raw)
        self._stage_blocks_cache = [dict(b) for b in blocks] + [dict(block)]
        self._pending_block = None

    def _serve_map_path(self) -> Path:
        # Runner-owned, like stage_blocks.json; exists only while a map is set.
        return Path(self.config.state_dir) / "serve_map.json"

    def _read_serve_map(self) -> dict[str, str | None]:
        """``{routed stage: stage served instead, or None for the base}``."""
        path = self._serve_map_path()
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError("expected an object")
            return {str(int(k)): None if v is None else str(int(v)) for k, v in raw.items()}
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                f"unreadable {path} ({exc}); it records which stage's blocks serve a "
                "superseded stage's prompts (stage_isolation='route')"
            ) from exc

    def _check_serve_map(
        self, serve_map: Mapping[str, str | None], blocks: Sequence[Mapping[str, int]]
    ) -> None:
        """A stage without a block would silently serve the base; refuse it."""
        stages = {int(b["stage"]) for b in blocks}
        missing = sorted({v for v in serve_map.values() if v is not None and int(v) not in stages})
        if missing:
            raise RuntimeError(
                f"route: serve map {dict(serve_map)} names stage(s) {missing} without a "
                f"block in {self._stage_blocks_path()}"
            )

    @contextlib.contextmanager
    def serving(self, serve_map: Mapping[str, str | None]):
        """Serve under ``serve_map`` inside the block, then restore the
        previous one.  In memory only; the cached results of the active adapter
        belong to the previous map, so measure through the evals directly."""
        self._check_serve_map(serve_map, self._stage_blocks_cache)
        previous, self._serve_map = self._serve_map, dict(serve_map)
        try:
            yield
        finally:
            self._serve_map = previous

    def set_serve_map(self, serve_map: Mapping[str, str | None]) -> dict[str, Any]:
        """Adopt a serve map durably, e.g. one ``supersede_step`` would promote
        (an empty map removes the file).  Returns the router record."""
        if str(self.config.stage_isolation) != "route":
            raise ValueError('a serve map needs stage_isolation="route"')
        self._check_serve_map(serve_map, self._read_stage_blocks())
        self._ensure_active_loaded()
        if serve_map:
            _atomic_write_json(self._serve_map_path(), dict(serve_map))
        else:
            self._serve_map_path().unlink(missing_ok=True)
        return self._install_router()

    def _route_mask(self, prompt: str) -> list[float]:
        """Backbone ``rank_mask_fn``: 1 on the routed stage's blocks, else 0.

        The serve map replaces the stage whose blocks are switched on, never
        adds one, so a row still gets the blocks of at most one stage.
        """
        rank = int(self.backbone.rank)
        label = self.router.route(prompt) if self.router is not None else "general"
        self._route_counts[label] = self._route_counts.get(label, 0) + 1
        mask = [0.0] * rank
        label = self._serve_map.get(label, label)
        if label is None or label == "general":
            return mask
        blocks = list(self._stage_blocks_cache)
        if self._pending_block is not None:
            blocks.append(self._pending_block)
        for block in blocks:
            if int(block["stage"]) == int(label) and int(block["end"]) <= rank:
                for i in range(int(block["start"]), int(block["end"])):
                    mask[i] = 1.0
        return mask

    def _install_router(self) -> dict[str, Any] | None:
        """(Re)build the router from the episode log and hook it into the
        backbone.  Results cached under a different router are dropped."""
        if str(self.config.stage_isolation) != "route":
            return None
        from nme.adapter_routing import GENERAL, LexicalStageRouter

        keys: dict[str, list[str]] = {}
        for episode in read_episodes(self.config.episodes_path):
            keys.setdefault(str(int(episode.stage)), []).append(str(episode.prompt))
        general = [p for p, _c in self.general_distill_pairs] + [p for p, _c in self.replay_pairs]
        if general:
            keys[GENERAL] = general
        router = LexicalStageRouter(keys)
        blocks = self._read_stage_blocks()
        rank = int(self.backbone.rank)
        path = self._stage_blocks_path()
        for block in blocks:
            if not (0 <= block["start"] < block["end"] <= rank):
                raise RuntimeError(
                    f"route: recorded block {block} does not fit the loaded adapter "
                    f"(rank {rank}); {path} belongs to another adapter"
                )
        generation = int((self.store.active_info() or {}).get("generation", 0))
        if generation == 0 and blocks:
            raise RuntimeError(
                f"route: {path} records blocks but no adapter was promoted; it belongs "
                "to another state dir"
            )
        if generation > 0:
            # Every promotion under route records its block, and the blocks
            # are laid out back to back: they must tile the loaded rank.
            spans = sorted((b["start"], b["end"]) for b in blocks)
            tiled = bool(spans) and spans[0][0] == 0 and spans[-1][1] == rank and all(
                a[1] == b[0] for a, b in zip(spans, spans[1:])
            )
            if not tiled:
                raise RuntimeError(
                    f"route: the active adapter (generation {generation}, rank {rank}) has "
                    f"components no block in {path} accounts for ({spans}); it was not "
                    "promoted under stage_isolation='route'"
                )
        serve_map = self._read_serve_map()
        self._check_serve_map(serve_map, blocks)
        changed = self.router is not None and (
            self.router.fingerprint() != router.fingerprint() or serve_map != self._serve_map
        )
        if changed:
            # Rows, retention and probe results of the active adapter were
            # produced under the old routes.
            self._row_cache.clear()
            self._ret_cache.clear()
            self._coding_cache.clear()
        self.router = router
        self._stage_blocks_cache = blocks
        self._pending_block = None
        self._serve_map = serve_map
        self.backbone.rank_mask_fn = self._route_mask
        out = router.describe()
        out["stage_blocks"] = [dict(b) for b in blocks]
        out["caches_cleared"] = bool(changed)
        if serve_map:
            out["serve_map"] = dict(serve_map)
        return out

    # -- caches / store bookkeeping ----------------------------------------
    def _pair_stage_path(self) -> Path:
        # Runner-owned (never an AdapterStore file): the benchmark's hidden
        # tests import AdapterStore, so its on-disk format stays unchanged.
        return Path(self.config.state_dir) / "promoted_pair_stages.json"

    def _pair_stage_spans(self) -> list[dict[str, int]]:
        """``[{"start", "n", "stage"}]``: which stage promoted which pairs."""
        path = self._pair_stage_path()
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise TypeError("expected a list")
            return [
                {"start": int(x["start"]), "n": int(x["n"]), "stage": int(x["stage"])}
                for x in raw
            ]
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(
                f"unreadable {path} ({exc}); it records which stage promoted each "
                "code pair (old_stage_pairs); delete it to treat every promoted "
                "pair as an earlier stage's"
            ) from exc

    def _append_promoted_pairs(self, pairs: Sequence[tuple[str, str]], stage: int) -> None:
        start = len(self.store.load_promoted_pairs())
        self.store.append_promoted_pairs(pairs)
        if pairs:
            spans = self._pair_stage_spans()
            spans.append({"start": int(start), "n": int(len(pairs)), "stage": int(stage)})
            _atomic_write_json(self._pair_stage_path(), spans)

    def _promoted_pairs(self, stage: int) -> tuple[list[tuple[str, str]], dict[str, Any]]:
        """Promoted code pairs a tune of ``stage`` may replay / distill.

        "drop" keeps only the pairs this stage promoted itself; pairs another
        stage promoted, and pairs with no recorded stage (e.g. seeded with
        ``--init-promoted-pairs``), are left out.
        """
        pairs = self.store.load_promoted_pairs()
        # "route" keeps the "drop" behaviour below: a revisited stage trains
        # with its own earlier blocks switched on, so its own pairs stay.
        if str(self.config.stage_isolation) == "grow_mask":
            # Each block is learned on the base with every earlier block --
            # this stage's own included -- masked; replaying pairs an earlier
            # block already learned would make the new block learn them again
            # and apply them twice once the blocks are summed.
            return [], {
                "mode": "drop_all (grow_mask)",
                "n_promoted": int(len(pairs)),
                "n_dropped_other_stages": int(len(pairs)),
                "n_kept": 0,
            }
        if str(self.config.old_stage_pairs) != "drop":
            return pairs, {"mode": "keep", "n_promoted": int(len(pairs))}
        own: set[int] = set()
        for span in self._pair_stage_spans():
            if span["stage"] == int(stage):
                own.update(range(span["start"], span["start"] + span["n"]))
        kept = [pair for i, pair in enumerate(pairs) if i in own]
        return kept, {
            "mode": "drop",
            "n_promoted": int(len(pairs)),
            "n_dropped_other_stages": int(len(pairs) - len(kept)),
            "n_kept": int(len(kept)),
        }

    def _other_stage_pairs(self, stage: int) -> tuple[list[tuple[str, str]], dict[str, Any]]:
        """Training pairs that are not ``stage``'s own, for a backbone that
        sets ``tune_wants_other_pairs`` (sparse mask selection's "other" data).

        In this order, deduplicated by ``(prompt, completion)`` (first
        occurrence kept): verified episodes of every other stage (as
        ``_episode_pair``), promoted pairs not attributed to ``stage``
        (unattributed ones, e.g. ``--init-promoted-pairs``, included), the
        general distillation pairs and the replay pairs.  The store is read
        directly, so this is independent of ``_promoted_pairs``' grow_mask
        ``drop_all``: under grow_mask other-stage pairs are never trained on,
        but they are used for selection.  ``info`` holds JSON counts.
        """
        stage = int(stage)
        episodes = [
            e for e in read_episodes(self.config.episodes_path)
            if e.verified and int(e.stage) != stage
        ]
        promoted = self.store.load_promoted_pairs()
        own: set[int] = set()
        for span in self._pair_stage_spans():
            if span["stage"] == stage:
                own.update(range(span["start"], span["start"] + span["n"]))
        sources = (
            ("episodes", [self._episode_pair(e) for e in episodes]),
            ("promoted", [pair for i, pair in enumerate(promoted) if i not in own]),
            ("general", list(self.general_distill_pairs)),
            ("replay", list(self.replay_pairs)),
        )
        out: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        by_source: dict[str, int] = {}
        n_candidates = 0
        for name, items in sources:
            kept = 0
            for prompt, completion in items:
                pair = (str(prompt), str(completion))
                n_candidates += 1
                if pair in seen:
                    continue
                seen.add(pair)
                out.append(pair)
                kept += 1
            by_source[name] = int(kept)
        return out, {
            "n_pairs": int(len(out)),
            "by_source": by_source,
            "n_duplicates": int(n_candidates - len(out)),
            "n_own_promoted_excluded": int(len(own & set(range(len(promoted))))),
        }

    def _store_rows(self, adapter_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
        cache = self._row_cache.setdefault(str(adapter_name), {})
        for row in rows:
            cache[str(row["task_id"])] = dict(row)

    def _store_retention(self, adapter_name: str, metrics: Mapping[str, Any]) -> None:
        self._ret_cache[str(adapter_name)] = dict(metrics)

    def _rows_for(self, adapter_name: str, tasks: Sequence[Any]) -> list[dict[str, Any]]:
        if not tasks:
            return []
        cache = self._row_cache.setdefault(str(adapter_name), {})
        missing = [t for t in tasks if str(t.task_id) not in cache]
        if missing:
            rows = self.gate_eval(self.backbone, list(missing))
            self._store_rows(adapter_name, rows)
        out = []
        for task in tasks:
            tid = str(task.task_id)
            if tid not in cache:
                raise RuntimeError(
                    f"gate_eval did not return a row for task {tid!r} on {adapter_name}"
                )
            out.append(cache[tid])
        return out

    def _retention_for(self, adapter_name: str) -> dict[str, Any]:
        key = str(adapter_name)
        if key not in self._ret_cache:
            self._ret_cache[key] = dict(self.retention_eval(self.backbone))
        return self._ret_cache[key]

    def _store_coding_probe(self, adapter_name: str, result: Mapping[str, Any]) -> None:
        self._coding_cache[str(adapter_name)] = dict(result)

    def _coding_probe_for(self, adapter_name: str) -> dict[str, Any] | None:
        """Coding-probe result of the adapter that is loaded right now (cached).

        Must be called while ``adapter_name`` is the loaded adapter, i.e.
        before a candidate edit is applied.  No-op without a probe.
        """
        if self.coding_probe_eval is None:
            return None
        key = str(adapter_name)
        if key not in self._coding_cache:
            self._coding_cache[key] = dict(self.coding_probe_eval(self.backbone))
        return self._coding_cache[key]

    def _coding_probe_guard(
        self, active_name: str
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Probe the loaded candidate against the active adapter's cached value.

        Returns ``(decision_dict, candidate_result)``; both ``None`` when no
        probe is configured.  A missing active value fails closed.
        """
        if self.coding_probe_eval is None:
            return None, None
        current = self._coding_cache.get(str(active_name)) or {}
        candidate = dict(self.coding_probe_eval(self.backbone))
        decision = coding_probe_gate(
            current.get("pass_rate"),
            candidate.get("pass_rate"),
            tolerance=float(self.config.coding_probe_tolerance),
        )
        out = _decision_dict(decision)
        out["current_pass_rate"] = decision.stats["current_pass_rate"]
        out["candidate_pass_rate"] = decision.stats["candidate_pass_rate"]
        for side, res in (("current", current), ("candidate", candidate)):
            for key in ("passed", "total", "canonical_nll"):
                if key in res:
                    out[f"{side}_{key}"] = _jsonable(res[key])
        return out, candidate

    def _doc_guard_measure(self) -> dict[str, Any] | None:
        """Doc-guard result of the loaded candidate (None without a guard).

        With ``doc_guard_extra`` the results of its parts are under "parts".
        """
        if self.doc_guard_eval is None:
            return None
        out = dict(self.doc_guard_eval(self.backbone))
        if self.doc_guard_extra:
            out["parts"] = {
                name: dict(eval_fn(self.backbone))
                for name, (eval_fn, _reference, _tolerance) in self.doc_guard_extra.items()
            }
        return out

    def _doc_guard_decision(
        self, candidate: Mapping[str, Any] | None, *, gated: bool
    ) -> dict[str, Any] | None:
        """Decision record for a measured candidate against the fixed reference.

        ``gated`` says whether the decision can block this candidate (both
        gates accepted it); a diagnostic-only record keeps the verdict but
        never blocks.  A missing reference fails closed.

        With ``doc_guard_extra`` the verdict is the conjunction: "main" keeps
        the main guard's own verdict, "parts" has one record per part, and
        "reason" names every part that failed (``<part>:<its reason>``).
        """
        if candidate is None:
            return None
        out = self._doc_guard_record(
            self.doc_guard_reference or {}, candidate,
            float(self.config.doc_guard_tolerance), gated=gated,
        )
        if not self.doc_guard_extra:
            return out
        measured = candidate.get("parts") or {}
        out["main"] = {"accepted": out["accepted"], "reason": out["reason"]}
        out["parts"] = {
            name: self._doc_guard_record(
                reference, measured.get(name) or {}, tolerance, gated=gated
            )
            for name, (_eval_fn, reference, tolerance) in self.doc_guard_extra.items()
        }
        failed = [] if out["accepted"] else [out["reason"]]
        failed += [
            f"{name}:{part['reason']}" for name, part in out["parts"].items()
            if not part["accepted"]
        ]
        if failed:
            out["accepted"] = False
            out["reason"] = "; ".join(failed)
        return out

    def _doc_guard_record(
        self,
        reference: Mapping[str, Any],
        candidate: Mapping[str, Any],
        tolerance: float,
        *,
        gated: bool,
    ) -> dict[str, Any]:
        """One doc-guard part's decision with the counts it was read from."""
        decision = doc_following_gate(
            reference.get("pass_rate"), candidate.get("pass_rate"), tolerance=tolerance
        )
        out = _decision_dict(decision)
        out["gated"] = bool(gated)
        out["reference_pass_rate"] = decision.stats["reference_pass_rate"]
        out["candidate_pass_rate"] = decision.stats["candidate_pass_rate"]
        for side, res in (("reference", reference), ("candidate", candidate)):
            for key in ("passed", "total", "by_stage"):
                if key in res:
                    out[f"{side}_{key}"] = _jsonable(res[key])
        if "task_checks" in candidate:
            out["candidate_task_checks"] = _jsonable(candidate["task_checks"])
        if self.config.log_gate_rows and "rows" in candidate:
            out["candidate_rows"] = _jsonable(candidate["rows"])
        return out

    def _ensure_active_loaded(self) -> str:
        info = self.store.active_info()
        if info is None or not info.get("active"):
            state = self.backbone.snapshot_adapter(name="v0")
            self.backbone.save_adapter(state, self.store.adapter_path("v0"))
            self.store.set_active("v0", generation=0, metadata={"initialized": True})
            self.backbone.load_adapter_state(state, activate_name="v0")
            self._active_name = "v0"
            return "v0"
        name = str(info["active"])
        if (
            self._active_name == name
            and str(getattr(self.backbone, "active_adapter_name", "")) == name
        ):
            return name
        state = self.backbone.load_adapter_file(self.store.adapter_path(name))
        self.backbone.load_adapter_state(state, activate_name=name)
        self._active_name = name
        return name

    def _promote(self, metadata: Mapping[str, Any]) -> str:
        info = self.store.active_info() or {"generation": 0}
        generation = int(info.get("generation", 0)) + 1
        new_name = f"v{generation}"
        self.backbone.register_adapter(new_name)
        bank = getattr(self.backbone, "adapter_bank", None)
        state = bank[new_name] if isinstance(bank, dict) and new_name in bank else (
            self.backbone.snapshot_adapter(name=new_name)
        )
        path = self.store.adapter_path(new_name)
        self.backbone.save_adapter(state, path)
        self.store.set_active(new_name, generation=generation, metadata=metadata)
        self.backbone.active_adapter_name = new_name
        self._active_name = new_name
        return new_name

    def _rollback(self, before, active_name: str) -> None:
        self.backbone.load_adapter_state(before, activate_name=active_name)
        self._active_name = active_name

    def _episode_pair(self, episode: SleepEpisode) -> tuple[str, str]:
        completion = str(episode.completion)
        tokenizer = getattr(self.backbone, "tokenizer", None)
        eos = getattr(tokenizer, "eos_token", None) if tokenizer is not None else None
        if eos and not completion.endswith(eos):
            completion = completion + eos
        return (str(episode.prompt), completion)

    def _seen_tasks(
        self, stage: int, *, supersedes: Sequence[tuple[int, int]] = ()
    ) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any], list[Any]]:
        """Gate-set protocol for one stage cycle.

        * ``dev`` tasks (one per stage) are the edit-gate set: strict
          improvement on the current stage's dev task plus non-inferiority on
          every previously seen stage's dev task.
        * ``probation`` tasks are the current stage's held-out promotion
          tasks; they join the pooled dev + probation promotion gate and are
          only evaluated after the edit gate accepts, which keeps gating cheap.
        * Probation tasks from older stages are not re-evaluated at later
          stages (old-stage non-inferiority is carried by the old dev tasks).
        * ``supersedes``: ``(new, old)`` stage pairs; a stage that ``stage``
          supersedes leaves the old-stage set.  Only ``supersede_step`` passes
          it: ``run_once`` gates a stage against every earlier one.
        """
        superseded = {int(old) for new, old in supersedes if int(new) == int(stage)}
        stages = sorted(
            set(self.gate_tasks_by_stage) | set(self.probation_tasks_by_stage) | {int(stage)}
        )
        new_dev = list(self.gate_tasks_by_stage.get(int(stage), []))
        new_ids = {str(t.task_id) for t in new_dev}
        new_prob = list(self.probation_tasks_by_stage.get(int(stage), []))
        old_stages = [k for k in stages if k < int(stage) and k not in superseded]
        old_dev = [t for k in old_stages for t in self.gate_tasks_by_stage.get(k, [])]
        seen_dev = old_dev + new_dev
        seen_prob = new_prob
        return seen_dev, new_dev, old_dev, seen_prob, new_prob, stages

    def _retention_guards(self, active_ret: Mapping[str, Any], cand_ret: Mapping[str, Any]) -> dict[str, Any]:
        cfg = self.config
        return {
            "current_retention": float(active_ret.get("capability_error", float("nan"))),
            "candidate_retention": float(cand_ret.get("capability_error", float("nan"))),
            "retention_tolerance": float(cfg.retention_tolerance),
            "current_retention_nll": active_ret.get("capability_correct_nll"),
            "candidate_retention_nll": cand_ret.get("capability_correct_nll"),
            "retention_nll_tolerance": float(cfg.retention_nll_tolerance),
        }

    # -- individual edits ---------------------------------------------------
    def _tune_attempt(
        self,
        *,
        stage: int,
        attempt: int,
        batch: Sequence[SleepEpisode],
        active_name: str,
        active_ret: Mapping[str, Any],
        new_dev: Sequence[Any],
        old_dev: Sequence[Any],
        seen_dev: Sequence[Any],
        seen_prob: Sequence[Any],
        active_dev_rows: Sequence[Mapping[str, Any]],
        active_prob_rows: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], str, dict[str, Any], bool]:
        cfg = self.config
        bb = self.backbone
        # ``before`` is always the active adapter at its promoted rank; every
        # rejection path restores it, which also undoes an isolation grow.
        before = bb.snapshot_adapter(name=f"before_s{stage}_tune{attempt}")
        rank_before = int(bb.rank)
        task_pairs = [self._episode_pair(e) for e in batch]
        promoted, promoted_info = self._promoted_pairs(int(stage))
        # Same limit semantics as AdapterStore.load_promoted_pairs.
        code_replay = (
            promoted[-int(cfg.max_code_replay_episodes):]
            if cfg.max_code_replay_episodes is not None and int(cfg.max_code_replay_episodes) > 0
            else list(promoted)
        )
        replay_pairs = list(self.replay_pairs) + code_replay
        t_edit = time.perf_counter()
        extra_entry: dict[str, Any] = {}
        if promoted_info["mode"] != "keep":
            extra_entry["old_stage_pairs"] = promoted_info
        tune_extra: dict[str, Any] = {}
        anchor_state = before
        is_lora = getattr(bb, "mechanism", "lora") == "lora"
        block_lr = str(cfg.isolation_lr_reference) == "block"
        if str(cfg.stage_isolation) in GROWING_ISOLATION_MODES:
            isolation = self._isolation_grow(
                stage=stage, attempt=attempt, rank_before=rank_before
            )
            extra_entry["isolation"] = isolation
            mode = str(cfg.stage_isolation)
            if (
                mode in MASKED_ISOLATION_MODES
                and not isolation["applied"]
                and isolation.get("reason") == "no_promoted_weights"
                and _has_nonzero_lora_b(before)
            ):
                # The store says nothing was promoted, but the loaded adapter
                # carries weights (e.g. loaded by hand before the runner
                # started): an unmasked tune would learn on top of them.
                self._rollback(before, active_name)
                raise RuntimeError(
                    f"stage {stage} tune[{attempt}] {mode}: the active adapter has "
                    "trained weights but no promotion record; start from a zero "
                    "adapter or register it as a promoted generation"
                )
            if (
                mode in MASKED_ISOLATION_MODES
                and not isolation["applied"]
                and isolation.get("reason") != "no_promoted_weights"
            ):
                # Fail closed: a shared-subspace fallback would train with the
                # old stages active, which is what this mode exists to avoid.
                self._rollback(before, active_name)
                raise RuntimeError(
                    f"stage {stage} tune[{attempt}] {mode} isolation not applied "
                    f"({isolation.get('reason')}); raise isolation_max_rank"
                )
            if mode == "route" and not isolation["applied"]:
                # First block ever (zero adapter): the whole rank is this
                # stage's block; nothing else exists to mask.
                self._pending_block = {"stage": int(stage), "start": 0, "end": int(rank_before)}
                isolation["block"] = dict(self._pending_block)
                if block_lr and is_lora:
                    # Nothing grew and nothing is rescaled: 1.0 when the
                    # adapter starts at ``isolation_rank``.
                    isolation["effective_step_vs_fresh_block"] = (
                        float(cfg.isolation_rank) / float(rank_before)
                    )
            if isolation["applied"]:
                tune_extra["frozen_rank"] = rank_before
                if mode in MASKED_ISOLATION_MODES:
                    grown = int(bb.rank)
                    train_mask = [0.0] * int(rank_before) + [1.0] * (grown - int(rank_before))
                    kept_on: list[list[int]] = []
                    if mode == "route":
                        # A revisited stage trains on top of its own earlier
                        # blocks (on, frozen); other stages' blocks stay off.
                        for block in self._stage_blocks_cache:
                            if int(block["stage"]) == int(stage):
                                for i in range(int(block["start"]), int(block["end"])):
                                    train_mask[i] = 1.0
                                kept_on.append([int(block["start"]), int(block["end"])])
                        self._pending_block = {
                            "stage": int(stage), "start": int(rank_before), "end": grown,
                        }
                        isolation["block"] = dict(self._pending_block)
                    tune_extra["train_rank_mask"] = train_mask
                    # train.* losses (and loss_by_source) are measured under
                    # this mask, not on the candidate the gates score.
                    isolation["train_rank_mask"] = {
                        "masked": [0, int(rank_before)], "trained": [int(rank_before), grown],
                        "train_losses_masked": True,
                    }
                    if kept_on:
                        isolation["train_rank_mask"]["kept_on_frozen"] = kept_on
                # The pre-grow snapshot has the old shape, which would silently
                # disable the L2 anchor inside tune().  Anchor on the grown
                # (function-identical) adapter instead: the frozen components
                # get no gradient anyway, the new ones are held near their
                # zero-outgoing initialisation.
                anchor_state = bb.snapshot_adapter(
                    name=f"grown_s{stage}_tune{attempt}"
                )
                rank_grown = int(bb.rank)
                b_lr_scale = (
                    float(rank_grown) / float(cfg.isolation_rank if block_lr else rank_before)
                    if cfg.isolation_lr_compensation and rank_before > 0
                    else 1.0
                )
                if b_lr_scale != 1.0:
                    tune_extra["lora_b_lr_scale"] = b_lr_scale
                if not is_lora:
                    # A non-LoRA block (a KV-cartridge slot) has no LoRA scale
                    # or lora_B lr: record only the lr its tune was given.
                    isolation["lr"] = float(cfg.lr)
                else:
                    # New-component function step per unit of lora_B change is
                    # ``lora_scale_ratio`` times the pre-grow one; the effective
                    # step relative to a shared-subspace tune is their product.
                    isolation.update(
                        {
                            "lora_scale_ratio": float(rank_before) / float(rank_grown),
                            "lr": float(cfg.lr),
                            "lora_b_lr_scale": float(b_lr_scale),
                            "lora_b_lr": float(cfg.lr) * float(b_lr_scale),
                            "effective_step_ratio": float(b_lr_scale)
                            * float(rank_before) / float(rank_grown),
                        }
                    )
                    if block_lr:
                        isolation["effective_step_vs_fresh_block"] = (
                            float(b_lr_scale) * float(cfg.isolation_rank) / float(rank_grown)
                        )
        distill_weight = max(0.0, float(cfg.distill_weight))
        if distill_weight > 0.0 or cfg.distill_measure:
            limit = int(cfg.max_distill_pairs)
            distill_pairs = list(promoted[-limit:]) if limit > 0 else []
            n_promoted_distill = int(len(distill_pairs))
            distill_pairs = list(distill_pairs) + list(self.general_distill_pairs)
            extra_entry["distill"] = {
                "weight": distill_weight,
                "topk": int(cfg.distill_topk),
                "positions": str(cfg.distill_positions),
                "n_pairs": int(len(distill_pairs)),
                # ``applied``: the KL term shaped the update; ``measured``:
                # the tune result carries distill_loss_before/after.
                "applied": bool(distill_pairs) and distill_weight > 0.0,
                "measured": bool(distill_pairs),
                # Under a training mask the teacher is the entry adapter with
                # the same components masked (the base, for a fresh block).
                "teacher": (
                    (
                        f"{active_name} (stage {int(stage)} blocks only)"
                        if any(tune_extra["train_rank_mask"][: int(rank_before)])
                        else f"base (masked {active_name})"
                    )
                    if "train_rank_mask" in tune_extra else active_name
                ),
            }
            if self.general_distill_pairs:
                extra_entry["distill"]["n_promoted_pairs"] = n_promoted_distill
                extra_entry["distill"]["n_general_pairs"] = int(
                    len(self.general_distill_pairs)
                )
            if distill_pairs:
                tune_extra.update(
                    distill_examples=distill_pairs,
                    distill_weight=distill_weight,
                    distill_topk=int(cfg.distill_topk),
                )
                if str(cfg.distill_positions) != "completion":
                    tune_extra["distill_positions"] = str(cfg.distill_positions)
            else:
                self.log(
                    f"stage {stage} tune[{attempt}] distillation not applied "
                    f"(no promoted or general pairs to distill from: active {active_name}); "
                    "this attempt is an undistilled tune"
                )
        if getattr(bb, "tune_wants_stage", False):
            tune_extra["stage"] = int(stage)
        if getattr(bb, "tune_wants_other_pairs", False):
            other_pairs, other_info = self._other_stage_pairs(int(stage))
            tune_extra["other_pairs"] = other_pairs
            extra_entry["other_pairs"] = other_info
        tune_res = bb.tune(
            task_pairs,
            steps=int(cfg.tune_steps),
            lr=float(cfg.lr),
            batch_size=1,
            retention_examples=replay_pairs,
            retention_weight=float(cfg.replay_weight),
            anchor_state=anchor_state,
            anchor_weight=float(cfg.anchor_weight),
            weight_decay=float(cfg.weight_decay),
            max_length=int(cfg.max_seq_len),
            score_batch_size=int(cfg.score_batch_size),
            seed=int(cfg.seed) + int(stage) * 101 + int(attempt) * 17 + 1,
            **tune_extra,
        )
        if "isolation" in extra_entry:
            extra_entry["isolation"]["rank_tuned"] = int(bb.rank)
        if tune_res.get("diverged"):
            # Non-finite training loss: discard without spending gate time.
            self._rollback(before, active_name)
            return (
                {
                    "stage": int(stage),
                    "action": "tune",
                    "attempt": int(attempt),
                    "rank_before": int(rank_before),
                    "rank_after": int(bb.rank),
                    "n_task_pairs_current": int(len(task_pairs)),
                    "active_before": active_name,
                    "train": _jsonable(tune_res),
                    "accepted": False,
                    "status": "tune_diverged",
                    "wall_seconds": float(time.perf_counter() - t_edit),
                    **extra_entry,
                },
                active_name,
                dict(active_ret),
                False,
            )
        if cfg.loss_by_source and hasattr(bb, "score_examples"):
            by_source: dict[str, list[tuple[str, str]]] = {}
            for episode, pair in zip(batch, task_pairs):
                by_source.setdefault(str(episode.source), []).append(pair)
            tune_res = dict(tune_res)
            # Scored like task_loss_after: under the training mask, if any.
            train_mask = tune_extra.get("train_rank_mask")
            mask_ctx = (
                bb.fixed_rank_mask(train_mask) if train_mask is not None else contextlib.nullcontext()
            )
            with mask_ctx:
                tune_res["task_loss_after_by_source"] = {
                    source: {
                        "n_pairs": int(len(pairs)),
                        "loss": float(
                            bb.score_examples(
                                pairs,
                                batch_size=int(cfg.score_batch_size),
                                max_length=int(cfg.max_seq_len),
                            )["loss"]
                        ),
                    }
                    for source, pairs in by_source.items()
                }
        cand_ret = dict(self.retention_eval(bb))
        entry: dict[str, Any] = {
            "stage": int(stage),
            "action": "tune",
            "attempt": int(attempt),
            "rank_before": int(rank_before),
            "n_task_pairs_current": int(len(task_pairs)),
            "n_verified_pairs_total": int(
                len(batch) + len(code_replay)
            ),
            "n_retention_code_pairs": int(len(code_replay)),
            "n_retention_pairs_total": int(len(replay_pairs)),
            "active_before": active_name,
            "train": _jsonable(tune_res),
            "candidate_retention": summarize_retention(cand_ret),
            **extra_entry,
        }
        guards = self._retention_guards(active_ret, cand_ret)
        cand_dev_rows = self.gate_eval(bb, list(seen_dev)) if seen_dev else []
        if self.candidate_locked_eval is not None:
            entry["candidate_locked"] = _jsonable(
                self.candidate_locked_eval(bb, int(stage), int(attempt))
            )
        # --doc-guard-log-all: every candidate is measured now; the decision is
        # recorded below either way and only gates a candidate both gates accept.
        cand_doc = self._doc_guard_measure() if cfg.doc_guard_log_all else None
        cur_new = self._check_vector(active_dev_rows, new_dev)
        cand_new = self._check_vector(cand_dev_rows, new_dev)
        cur_old = self._check_vector(active_dev_rows, old_dev)
        cand_old = self._check_vector(cand_dev_rows, old_dev)
        edit_dec = stage_split_edit_gate(
            cur_new,
            cand_new,
            cur_old,
            cand_old,
            margin=float(cfg.edit_margin),
            old_margin=float(cfg.old_stage_margin),
            n_boot=int(cfg.bootstrap_samples),
            seed=int(cfg.seed) + 1000 + int(stage) * 50 + int(attempt),
            n_new_tasks=len(new_dev),
            n_old_tasks=len(old_dev),
            **guards,
        )
        if cfg.log_gate_rows:
            entry["candidate_dev_rows"] = _slim_rows(cand_dev_rows)
            entry["active_dev_rows"] = _slim_rows(active_dev_rows)
        if cfg.log_dev_task_checks:
            # One task at a time through the gate's own check vector, so the
            # per-task counts add up to the passed/total numbers of the gate.
            def _passed_total(rows: Sequence[Mapping[str, Any]], task: Any) -> list[int]:
                checks = self._check_vector(rows, [task])
                return [int(round(sum(checks))), int(len(checks))]

            entry["dev_task_checks"] = {
                str(task.task_id): {
                    "active": _passed_total(active_dev_rows, task),
                    "candidate": _passed_total(cand_dev_rows, task),
                }
                for task in seen_dev
            }
        entry["edit_gate"] = _decision_dict(edit_dec)
        entry["dev_tasks_seen"] = int(len(seen_dev))
        entry["probation_tasks_seen"] = int(len(seen_prob))
        entry["accepted"] = False
        if edit_dec.accepted:
            cand_prob_rows = self.gate_eval(bb, list(seen_prob)) if seen_prob else []
            cur_all = self._check_vector(active_dev_rows, seen_dev) + self._check_vector(
                active_prob_rows, seen_prob
            )
            cand_all = self._check_vector(cand_dev_rows, seen_dev) + self._check_vector(
                cand_prob_rows, seen_prob
            )
            promo_dec = promotion_gate(
                cur_all,
                cand_all,
                margin=float(cfg.promotion_margin),
                n_boot=int(cfg.bootstrap_samples),
                seed=int(cfg.seed) + 2000 + int(stage) * 50 + int(attempt),
                **guards,
            )
            entry["promotion"] = _decision_dict(promo_dec)
            if promo_dec.accepted and cand_doc is None:
                cand_doc = self._doc_guard_measure()
            doc = self._doc_guard_decision(cand_doc, gated=bool(promo_dec.accepted))
            if doc is not None:
                entry["doc_guard"] = doc
            doc_ok = doc is None or not doc["gated"] or doc["accepted"]
            if promo_dec.accepted and not doc_ok:
                entry["reason"] = doc["reason"]
            coding, cand_coding = (
                self._coding_probe_guard(active_name)
                if promo_dec.accepted and doc_ok else (None, None)
            )
            if coding is not None:
                entry["coding_probe"] = coding
                if not coding["accepted"]:
                    entry["reason"] = coding["reason"]
            if cfg.evaluate_only and promo_dec.accepted and doc_ok and (coding is None or coding["accepted"]):
                self._rollback(before, active_name)
                entry["status"] = "would_promote"
                entry["rank_after"] = int(bb.rank)
                entry["wall_seconds"] = float(time.perf_counter() - t_edit)
                return entry, active_name, dict(active_ret), False
            if promo_dec.accepted and doc_ok and (coding is None or coding["accepted"]):
                if str(cfg.stage_isolation) == "route":
                    # Fail before the active pointer moves, not after.
                    self._check_pending_block()
                new_name = self._promote(
                    {"action": "tune", "stage": int(stage), "attempt": int(attempt)}
                )
                if str(cfg.stage_isolation) == "route":
                    self._commit_pending_block(new_name)
                self._store_rows(new_name, list(cand_dev_rows) + list(cand_prob_rows))
                self._store_retention(new_name, cand_ret)
                if cand_coding is not None:
                    self._store_coding_probe(new_name, cand_coding)
                excluded = {str(src) for src in cfg.replay_exclude_sources}
                if excluded:
                    replay_new = [
                        pair for episode, pair in zip(batch, task_pairs)
                        if str(episode.source) not in excluded
                    ]
                    entry["n_pairs_added_to_code_replay"] = int(len(replay_new))
                    self._append_promoted_pairs(replay_new, int(stage))
                else:
                    self._append_promoted_pairs(task_pairs, int(stage))
                entry["status"] = "promoted"
                entry["accepted"] = True
                entry["active_after"] = new_name
                entry["rank_after"] = int(bb.rank)
                entry["wall_seconds"] = float(time.perf_counter() - t_edit)
                return entry, new_name, cand_ret, True
            self._rollback(before, active_name)
            entry["status"] = "promotion_rollback"
        else:
            doc = self._doc_guard_decision(cand_doc, gated=False)
            if doc is not None:
                entry["doc_guard"] = doc
            self._rollback(before, active_name)
            entry["status"] = "edit_rejected"
        entry["rank_after"] = int(bb.rank)
        entry["wall_seconds"] = float(time.perf_counter() - t_edit)
        return entry, active_name, dict(active_ret), False

    def _isolation_grow(
        self, *, stage: int, attempt: int, rank_before: int
    ) -> dict[str, Any]:
        """Grow-and-freeze stage isolation: add fresh rank for this tune.

        Only applies when the active adapter already carries promoted weights
        (there is nothing to protect on the zero ``v0``) and the grown rank
        stays within ``isolation_max_rank``; otherwise the attempt falls back
        to the normal shared-subspace tune and the reason is logged/recorded.
        The grow is function-preserving, so the candidate still starts from
        the active adapter's behaviour.
        """
        cfg = self.config
        bb = self.backbone
        k = int(cfg.isolation_rank)
        info: dict[str, Any] = {
            "mode": str(cfg.stage_isolation),
            "applied": False,
            "isolation_rank": k,
            "isolation_max_rank": int(cfg.isolation_max_rank),
            "frozen_rank": 0,
            "added_rank": 0,
        }
        generation = int((self.store.active_info() or {}).get("generation", 0))
        learned = generation > 0 or bool(self.store.load_promoted_pairs())
        if not learned:
            info["reason"] = "no_promoted_weights"
        elif k <= 0:
            info["reason"] = "isolation_rank_not_positive"
        elif rank_before + k > int(cfg.isolation_max_rank):
            info["reason"] = "isolation_max_rank_reached"
        else:
            added = int(
                bb.grow_rank(
                    k, seed=int(cfg.seed) + int(stage) * 31 + int(attempt) * 7 + 11
                )
            )
            if added > 0 and int(bb.rank) > rank_before:
                info.update(
                    {
                        "applied": True,
                        "frozen_rank": int(rank_before),
                        "added_rank": int(bb.rank) - int(rank_before),
                        "reason": "grown",
                    }
                )
                return info
            info["reason"] = "grow_added_no_rank"
        what = (
            "plain tune of the only block" if info["reason"] == "no_promoted_weights"
            else "refusing to tune" if str(cfg.stage_isolation) in MASKED_ISOLATION_MODES
            else "falling back to shared-subspace tune"
        )
        self.log(
            f"stage {stage} tune[{attempt}] {cfg.stage_isolation} isolation not applied "
            f"({info['reason']}: rank {rank_before} + {k}, cap "
            f"{int(cfg.isolation_max_rank)}); {what}"
        )
        return info

    def _structural_step(
        self,
        *,
        action: str,
        stage: int,
        active_name: str,
        active_ret: Mapping[str, Any],
        seen_dev: Sequence[Any],
        seen_prob: Sequence[Any],
        active_dev_rows: Sequence[Mapping[str, Any]],
        active_prob_rows: Sequence[Mapping[str, Any]],
        apply_edit: Callable[[], int],
        edit_name: str,
        seed: int,
    ) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
        """Function-preserving-ish structural edit (grow/prune) with gates."""
        cfg = self.config
        bb = self.backbone
        before = bb.snapshot_adapter(name=f"before_s{stage}_{action}")
        rank_before = int(bb.rank)
        t_edit = time.perf_counter()
        delta = int(apply_edit())
        entry: dict[str, Any] = {
            "stage": int(stage),
            "action": action,
            "rank_before": rank_before,
            "active_before": active_name,
            edit_name: int(delta),
        }
        if delta == 0:
            entry.update({"accepted": False, "status": "edit_rejected", "reason": "no_rank_change", "rank_after": int(bb.rank)})
            return entry, active_name, dict(active_ret)
        cand_ret = dict(self.retention_eval(bb))
        entry["candidate_retention"] = summarize_retention(cand_ret)
        seen_tasks = list(seen_dev) + list(seen_prob)
        if not seen_tasks:
            self._rollback(before, active_name)
            entry.update({"accepted": False, "status": "edit_rejected", "reason": "no_gate_tasks", "rank_after": int(bb.rank)})
            return entry, active_name, dict(active_ret)
        cur_rows = list(active_dev_rows) + list(active_prob_rows)
        cur_checks = self._check_vector(cur_rows, seen_tasks)
        cand_rows = self.gate_eval(bb, seen_tasks)
        cand_checks = self._check_vector(cand_rows, seen_tasks)
        guards = self._retention_guards(active_ret, cand_ret)
        margin = float(cfg.grow_margin if action == "grow_rank" else cfg.prune_margin)
        edit_dec = edit_gate(
            cur_checks,
            cand_checks,
            mode="non_inferior",
            margin=margin,
            n_boot=int(cfg.bootstrap_samples),
            seed=int(seed),
            **guards,
        )
        entry["edit_gate"] = _decision_dict(edit_dec)
        entry["dev_tasks_seen"] = int(len(seen_dev))
        entry["probation_tasks_seen"] = int(len(seen_prob))
        entry["accepted"] = False
        if edit_dec.accepted:
            promo_dec = promotion_gate(
                cur_checks,
                cand_checks,
                margin=float(cfg.promotion_margin),
                n_boot=int(cfg.bootstrap_samples),
                seed=int(seed) + 1,
                **guards,
            )
            entry["promotion"] = _decision_dict(promo_dec)
            doc = self._doc_guard_decision(
                self._doc_guard_measure() if promo_dec.accepted else None, gated=True
            )
            if doc is not None:
                entry["doc_guard"] = doc
                if not doc["accepted"]:
                    entry["reason"] = doc["reason"]
            doc_ok = doc is None or doc["accepted"]
            coding, cand_coding = (
                self._coding_probe_guard(active_name)
                if promo_dec.accepted and doc_ok else (None, None)
            )
            if coding is not None:
                entry["coding_probe"] = coding
                if not coding["accepted"]:
                    entry["reason"] = coding["reason"]
            if promo_dec.accepted and doc_ok and (coding is None or coding["accepted"]):
                new_name = self._promote({"action": action, "stage": int(stage)})
                self._store_rows(new_name, cand_rows)
                self._store_retention(new_name, cand_ret)
                if cand_coding is not None:
                    self._store_coding_probe(new_name, cand_coding)
                entry["status"] = "promoted"
                entry["accepted"] = True
                entry["active_after"] = new_name
                entry["rank_after"] = int(bb.rank)
                entry["wall_seconds"] = float(time.perf_counter() - t_edit)
                return entry, new_name, cand_ret
            self._rollback(before, active_name)
            entry["status"] = "promotion_rollback"
        else:
            self._rollback(before, active_name)
            entry["status"] = "edit_rejected"
        entry["rank_after"] = int(bb.rank)
        entry["wall_seconds"] = float(time.perf_counter() - t_edit)
        return entry, active_name, dict(active_ret)

    def _grow_step(self, *, stage, active_name, active_ret, seen_dev, seen_prob, active_dev_rows, active_prob_rows):
        cfg = self.config
        bb = self.backbone
        if int(bb.rank) >= int(cfg.max_rank):
            return None, active_name, dict(active_ret)
        return self._structural_step(
            action="grow_rank",
            stage=stage,
            active_name=active_name,
            active_ret=active_ret,
            seen_dev=seen_dev,
            seen_prob=seen_prob,
            active_dev_rows=active_dev_rows,
            active_prob_rows=active_prob_rows,
            apply_edit=lambda: bb.grow_rank(
                int(cfg.max_rank) - int(bb.rank),
                seed=int(cfg.seed) + int(stage) * 31 + 5,
            ),
            edit_name="added_rank",
            seed=int(cfg.seed) + 2000 + int(stage) * 50,
        )

    def _prune_step(self, *, stage, active_name, active_ret, seen_dev, seen_prob, active_dev_rows, active_prob_rows):
        cfg = self.config
        bb = self.backbone
        if int(bb.rank) <= int(cfg.min_rank):
            return None, active_name, dict(active_ret)
        return self._structural_step(
            action="prune_rank",
            stage=stage,
            active_name=active_name,
            active_ret=active_ret,
            seen_dev=seen_dev,
            seen_prob=seen_prob,
            active_dev_rows=active_dev_rows,
            active_prob_rows=active_prob_rows,
            apply_edit=lambda: bb.prune_rank(1, min_rank=int(cfg.min_rank)),
            edit_name="dropped_rank",
            seed=int(cfg.seed) + 3000 + int(stage) * 50,
        )

    # -- public cycles ------------------------------------------------------
    def run_once(
        self,
        *,
        check_resources: bool = True,
        allow_grow: bool | None = None,
        allow_prune: bool | None = None,
        idle_status: IdleStatus | None = None,
    ) -> dict[str, Any]:
        """Run one gated sleep cycle (or report why it was skipped)."""
        t0 = time.perf_counter()
        cfg = self.config
        allow_grow = bool(cfg.allow_grow if allow_grow is None else allow_grow)
        allow_prune = bool(cfg.allow_prune if allow_prune is None else allow_prune)
        if str(cfg.stage_isolation) in MASKED_ISOLATION_MODES and (allow_grow or allow_prune):
            raise ValueError(
                f'stage_isolation="{cfg.stage_isolation}" does not support allow_grow/allow_prune'
            )
        if cfg.evaluate_only:
            # Diagnostic mode changes nothing durable: no structural promotions.
            allow_grow = allow_prune = False

        if check_resources:
            status = idle_status or self.resource_probe()
            if not status.idle:
                record = {
                    "event": "skipped_busy",
                    "timestamp": float(time.time()),
                    "reasons": list(status.reasons),
                    "details": dict(status.details),
                }
                self.log(f"idle sleep skipped (busy): {status.reasons} {status.details}")
                return record

        active_name = self._ensure_active_loaded()
        processed = self.store.load_processed()
        episodes = read_episodes(cfg.episodes_path)
        verified = [e for e in episodes if e.verified]
        pending = [e for e in verified if e.episode_id not in processed]

        if not pending:
            if (
                allow_prune
                and active_name != "v0"
                and int(self.backbone.rank) > int(cfg.min_rank)
                and not self.store.consolidation_done()
            ):
                return self._prune_only_cycle(active_name, t0)
            return {
                "event": "no_episodes",
                "timestamp": float(time.time()),
                "active": active_name,
                "n_episodes": int(len(episodes)),
                "n_verified": int(len(verified)),
                "n_pending": 0,
                "wall_seconds": float(time.perf_counter() - t0),
            }

        stage = int(min(e.stage for e in pending))
        batch = [e for e in pending if int(e.stage) == stage]
        seen_dev, new_dev, old_dev, seen_prob, new_prob, stages = self._seen_tasks(stage)
        # Before any active-adapter result is computed: those are routed.
        router_info = self._install_router()
        active_ret = self._retention_for(active_name)
        active_dev_rows = self._rows_for(active_name, seen_dev) if seen_dev else []
        active_prob_rows = self._rows_for(active_name, seen_prob) if seen_prob else []
        active_coding = self._coding_probe_for(active_name)

        active_before = active_name
        cycle: dict[str, Any] = {
            "event": "sleep_cycle",
            "timestamp": float(time.time()),
            "stage": stage,
            "episode_ids": [e.episode_id for e in batch],
            "episode_task_ids": [e.task_id for e in batch],
            "n_episodes": int(len(batch)),
            "active_before": active_before,
            "active_retention_before": summarize_retention(active_ret),
            "tune_attempts": [],
            "grow": None,
            "prune": None,
        }
        if router_info is not None:
            cycle["router"] = router_info
        if self.doc_guard_eval is not None:
            reference = self.doc_guard_reference or {}
            cycle["doc_guard_reference"] = {
                k: _jsonable(reference[k])
                for k in ("passed", "total", "pass_rate", "by_stage")
                if k in reference
            }
        if active_coding is not None:
            cycle["active_coding_probe_before"] = {
                k: active_coding[k]
                for k in ("passed", "total", "pass_rate", "canonical_nll")
                if k in active_coding
            }

        tune_promoted = False
        first_attempt = max(0, int(cfg.attempt_offset))
        for attempt in range(first_attempt, first_attempt + max(1, int(cfg.tune_attempts))):
            self._route_counts = {}
            try:
                entry, active_name, active_ret, ok = self._tune_attempt(
                    stage=stage,
                    attempt=attempt,
                    batch=batch,
                    active_name=active_name,
                    active_ret=active_ret,
                    new_dev=new_dev,
                    old_dev=old_dev,
                    seen_dev=seen_dev,
                    seen_prob=seen_prob,
                    active_dev_rows=active_dev_rows,
                    active_prob_rows=active_prob_rows,
                )
            finally:
                # Promoted blocks are committed inside the attempt; any other
                # outcome rolled the candidate (and its block) back.
                self._pending_block = None
            if router_info is not None:
                # Prompts routed while this candidate was scored (gates,
                # retention, diagnostics), by class.
                entry["route_counts"] = dict(sorted(self._route_counts.items()))
            cycle["tune_attempts"].append(entry)
            self.log(
                f"stage {stage} tune[{attempt}] status={entry['status']} "
                f"edit={(entry.get('edit_gate') or {}).get('reason')} "
                f"promo={(entry.get('promotion') or {}).get('reason')}"
                + (
                    f" doc_guard={entry['doc_guard']['reason']}"
                    + ("" if entry["doc_guard"]["gated"] else "(logged)")
                    if "doc_guard" in entry
                    else ""
                )
                + (
                    f" coding_probe={entry['coding_probe']['reason']}"
                    if "coding_probe" in entry
                    else ""
                )
            )
            if ok:
                tune_promoted = True
                active_dev_rows = self._rows_for(active_name, seen_dev) if seen_dev else []
                active_prob_rows = self._rows_for(active_name, seen_prob) if seen_prob else []
                break

        if tune_promoted and allow_grow:
            grow_entry, active_name, active_ret = self._grow_step(
                stage=stage,
                active_name=active_name,
                active_ret=active_ret,
                seen_dev=seen_dev,
                seen_prob=seen_prob,
                active_dev_rows=active_dev_rows,
                active_prob_rows=active_prob_rows,
            )
            cycle["grow"] = grow_entry
            if grow_entry is not None:
                active_dev_rows = self._rows_for(active_name, seen_dev) if seen_dev else []
                active_prob_rows = self._rows_for(active_name, seen_prob) if seen_prob else []

        if allow_prune and active_name != "v0" and int(self.backbone.rank) > int(cfg.min_rank):
            prune_entry, active_name, active_ret = self._prune_step(
                stage=stage,
                active_name=active_name,
                active_ret=active_ret,
                seen_dev=seen_dev,
                seen_prob=seen_prob,
                active_dev_rows=active_dev_rows,
                active_prob_rows=active_prob_rows,
            )
            cycle["prune"] = prune_entry
            gen = int((self.store.active_info() or {}).get("generation", 0))
            self.store.mark_consolidation(gen)

        # Consume the batch whatever the outcome: rejected episodes are not
        # retried forever.  Promoted pairs were appended to the replay store
        # inside the tune attempt; rejected ones are never used for replay.
        self.store.mark_processed([e.episode_id for e in batch])
        cycle.update(
            {
                "processed_episode_ids": [e.episode_id for e in batch],
                "tune_promoted": bool(tune_promoted),
                "active_after": active_name,
                "active_retention_after": summarize_retention(active_ret),
                "promoted": bool(active_name != active_before),
                "rank_after": int(self.backbone.rank),
                "wall_seconds": float(time.perf_counter() - t0),
            }
        )
        cycle = _jsonable(cycle)
        self.store.append_history(cycle)
        return cycle

    def supersede_step(self, old: int, new: int, serve: str) -> dict[str, Any]:
        """Would-promote decision for retiring a superseded stage's blocks.

        Stage ``new`` (already promoted) replaces stage ``old``: prompts routed
        to ``old`` would be served by ``new``'s blocks (``serve="new"``) or by
        the frozen base (``"base"``).  Nothing is trained; the candidate is a
        serve map.  ``old`` leaves the gate set of this decision alone
        (``run_once`` never sees ``supersedes``).  The gates are
        non-inferiority on the dev tasks of the remaining stages up to ``new``
        (``old_stage_margin``), the doc guard with its extra parts, and then
        the coding probe.

        As under ``evaluate_only`` nothing is promoted: the decision goes to
        the history as "would_promote" (or its rejection), and the previous
        serve map is restored, so both serve modes can be scored one after the
        other.  ``set_serve_map(record["serve_map"])`` would adopt one.
        """
        t0 = time.perf_counter()
        cfg = self.config
        bb = self.backbone
        old, new, serve = int(old), int(new), str(serve)
        if serve not in SERVE_MODES:
            raise ValueError(f"unknown serve mode {serve!r}; expected one of {SERVE_MODES}")
        if old >= new:
            raise ValueError(f"stage {new} cannot supersede stage {old}: only an earlier stage")
        if str(cfg.stage_isolation) != "route":
            raise ValueError('supersede_step needs stage_isolation="route"')
        active_name = self._ensure_active_loaded()
        router_info = self._install_router()
        seen_dev, *_ = self._seen_tasks(new, supersedes=((new, old),))
        serve_map = {**self._serve_map, str(old): str(new) if serve == "new" else None}
        entry: dict[str, Any] = {
            "event": "supersede_step",
            "timestamp": float(time.time()),
            "action": "supersede",
            "stage": new,
            "superseded_stage": old,
            "serve": serve,
            "serve_map_before": dict(self._serve_map),
            "serve_map": serve_map,
            "active_before": active_name,
            "router": router_info,
            "dev_task_ids": [str(t.task_id) for t in seen_dev],
            "accepted": False,
        }
        if new not in {int(b["stage"]) for b in self._stage_blocks_cache}:
            entry.update({"status": "edit_rejected", "reason": "new_stage_not_promoted"})
        elif not seen_dev:
            entry.update({"status": "edit_rejected", "reason": "no_gate_tasks"})
        else:
            active_rows = self._rows_for(active_name, seen_dev)
            self._coding_probe_for(active_name)
            self._route_counts = {}
            with self.serving(serve_map):
                cand_rows = self.gate_eval(bb, list(seen_dev))
                dev_dec = edit_gate(
                    self._check_vector(active_rows, seen_dev),
                    self._check_vector(cand_rows, seen_dev),
                    mode="non_inferior",
                    margin=float(cfg.old_stage_margin),
                    n_boot=int(cfg.bootstrap_samples),
                    seed=int(cfg.seed) + 4000 + new * 50,
                )
                # Always measured: its superseded-stage part is a cost of the step.
                doc = self._doc_guard_decision(
                    self._doc_guard_measure(), gated=bool(dev_dec.accepted)
                )
                ok = dev_dec.accepted and (doc is None or doc["accepted"])
                coding = self._coding_probe_guard(active_name)[0] if ok else None
            if cfg.log_gate_rows:
                entry["candidate_dev_rows"] = _slim_rows(cand_rows)
                entry["active_dev_rows"] = _slim_rows(active_rows)
            entry["edit_gate"] = _decision_dict(dev_dec)
            if doc is not None:
                entry["doc_guard"] = doc
            if coding is not None:
                entry["coding_probe"] = coding
            if not dev_dec.accepted:
                entry.update({"status": "edit_rejected", "reason": str(dev_dec.reason)})
            elif not ok:
                entry.update({"status": "promotion_rollback", "reason": doc["reason"]})
            elif coding is not None and not coding["accepted"]:
                entry.update({"status": "promotion_rollback", "reason": coding["reason"]})
            else:
                entry["status"] = "would_promote"
            entry["route_counts"] = dict(sorted(self._route_counts.items()))
        entry["active_after"] = active_name
        entry["rank_after"] = int(bb.rank)
        entry["wall_seconds"] = float(time.perf_counter() - t0)
        self.log(
            f"supersede stage {old} by {new} (serve {serve}) status={entry['status']}"
            + (f" reason={entry['reason']}" if "reason" in entry else "")
        )
        entry = _jsonable(entry)
        self.store.append_history(entry)
        return entry

    def _prune_only_cycle(self, active_name: str, t0: float) -> dict[str, Any]:
        cfg = self.config
        active_before = active_name
        all_stages = sorted(
            set(self.gate_tasks_by_stage) | set(self.probation_tasks_by_stage) or {0}
        )
        stage = int(max(all_stages))
        seen_dev = [t for k in all_stages for t in self.gate_tasks_by_stage.get(k, [])]
        seen_prob = list(self.probation_tasks_by_stage.get(stage, []))
        active_ret = self._retention_for(active_name)
        active_dev_rows = self._rows_for(active_name, seen_dev) if seen_dev else []
        active_prob_rows = self._rows_for(active_name, seen_prob) if seen_prob else []
        self._coding_probe_for(active_name)
        prune_entry, active_name, active_ret = self._prune_step(
            stage=stage,
            active_name=active_name,
            active_ret=active_ret,
            seen_dev=seen_dev,
            seen_prob=seen_prob,
            active_dev_rows=active_dev_rows,
            active_prob_rows=active_prob_rows,
        )
        gen = int((self.store.active_info() or {}).get("generation", 0))
        self.store.mark_consolidation(gen)
        record = _jsonable(
            {
                "event": "sleep_consolidate",
                "timestamp": float(time.time()),
                "stage": stage,
                "active_before": active_before,
                "active_after": active_name,
                "prune": prune_entry,
                "active_retention_after": summarize_retention(active_ret),
                "promoted": bool(active_name != active_before),
                "rank_after": int(self.backbone.rank),
                "wall_seconds": float(time.perf_counter() - t0),
            }
        )
        self.store.append_history(record)
        return record
