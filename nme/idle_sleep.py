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


class IdleSleepRunner:
    """Stage-ordered, gated sleep distillation over logged verified episodes.

    ``run_once`` handles one sleep cycle for the earliest stage that has
    unprocessed verified episodes (or a prune-only consolidation when asked and
    nothing is pending).  The backbone may be real (``HybridLlmBackbone``) or a
    duck-typed fake for tests; evaluation is injected through ``gate_eval``
    (real pytest hidden checks -> rows) and ``retention_eval`` (audited probes
    -> metrics dict).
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
    ):
        self.backbone = backbone
        self.config = config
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
        self._active_name: str | None = None

    # -- caches / store bookkeeping ----------------------------------------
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
        self, stage: int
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
        """
        stages = sorted(
            set(self.gate_tasks_by_stage) | set(self.probation_tasks_by_stage) | {int(stage)}
        )
        new_dev = list(self.gate_tasks_by_stage.get(int(stage), []))
        new_ids = {str(t.task_id) for t in new_dev}
        new_prob = list(self.probation_tasks_by_stage.get(int(stage), []))
        old_stages = [k for k in stages if k < int(stage)]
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
        before = bb.snapshot_adapter(name=f"before_s{stage}_tune{attempt}")
        task_pairs = [self._episode_pair(e) for e in batch]
        code_replay = self.store.load_promoted_pairs(
            limit=cfg.max_code_replay_episodes
        )
        replay_pairs = list(self.replay_pairs) + code_replay
        t_edit = time.perf_counter()
        tune_res = bb.tune(
            task_pairs,
            steps=int(cfg.tune_steps),
            lr=float(cfg.lr),
            batch_size=1,
            retention_examples=replay_pairs,
            retention_weight=float(cfg.replay_weight),
            anchor_state=before,
            anchor_weight=float(cfg.anchor_weight),
            weight_decay=float(cfg.weight_decay),
            max_length=int(cfg.max_seq_len),
            score_batch_size=int(cfg.score_batch_size),
            seed=int(cfg.seed) + int(stage) * 101 + int(attempt) * 17 + 1,
        )
        if tune_res.get("diverged"):
            # Non-finite training loss: discard without spending gate time.
            self._rollback(before, active_name)
            return (
                {
                    "stage": int(stage),
                    "action": "tune",
                    "attempt": int(attempt),
                    "rank_before": int(bb.rank),
                    "rank_after": int(bb.rank),
                    "n_task_pairs_current": int(len(task_pairs)),
                    "active_before": active_name,
                    "train": _jsonable(tune_res),
                    "accepted": False,
                    "status": "tune_diverged",
                    "wall_seconds": float(time.perf_counter() - t_edit),
                },
                active_name,
                dict(active_ret),
                False,
            )
        cand_ret = dict(self.retention_eval(bb))
        entry: dict[str, Any] = {
            "stage": int(stage),
            "action": "tune",
            "attempt": int(attempt),
            "rank_before": int(bb.rank),
            "n_task_pairs_current": int(len(task_pairs)),
            "n_verified_pairs_total": int(
                len(batch) + len(code_replay)
            ),
            "n_retention_code_pairs": int(len(code_replay)),
            "n_retention_pairs_total": int(len(replay_pairs)),
            "active_before": active_name,
            "train": _jsonable(tune_res),
            "candidate_retention": summarize_retention(cand_ret),
        }
        guards = self._retention_guards(active_ret, cand_ret)
        cand_dev_rows = self.gate_eval(bb, list(seen_dev)) if seen_dev else []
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
            if promo_dec.accepted:
                new_name = self._promote(
                    {"action": "tune", "stage": int(stage), "attempt": int(attempt)}
                )
                self._store_rows(new_name, list(cand_dev_rows) + list(cand_prob_rows))
                self._store_retention(new_name, cand_ret)
                self.store.append_promoted_pairs(task_pairs)
                entry["status"] = "promoted"
                entry["accepted"] = True
                entry["active_after"] = new_name
                entry["rank_after"] = int(bb.rank)
                entry["wall_seconds"] = float(time.perf_counter() - t_edit)
                return entry, new_name, cand_ret, True
            self._rollback(before, active_name)
            entry["status"] = "promotion_rollback"
        else:
            self._rollback(before, active_name)
            entry["status"] = "edit_rejected"
        entry["rank_after"] = int(bb.rank)
        entry["wall_seconds"] = float(time.perf_counter() - t_edit)
        return entry, active_name, dict(active_ret), False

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
            if promo_dec.accepted:
                new_name = self._promote({"action": action, "stage": int(stage)})
                self._store_rows(new_name, cand_rows)
                self._store_retention(new_name, cand_ret)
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
        active_ret = self._retention_for(active_name)
        active_dev_rows = self._rows_for(active_name, seen_dev) if seen_dev else []
        active_prob_rows = self._rows_for(active_name, seen_prob) if seen_prob else []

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

        tune_promoted = False
        for attempt in range(max(1, int(cfg.tune_attempts))):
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
            cycle["tune_attempts"].append(entry)
            self.log(
                f"stage {stage} tune[{attempt}] status={entry['status']} "
                f"edit={(entry.get('edit_gate') or {}).get('reason')} "
                f"promo={(entry.get('promotion') or {}).get('reason')}"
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
