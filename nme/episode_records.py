"""Record log of local repairs: one JSONL line per prompt, diff and verifier outcome.

Standalone on purpose: it imports nothing else from this package and names no
other version of this API.  The definitions are the API source that stage C of
the repo-API benchmark (``nme/stage_c.py``) shows in its prompts, so an edit to
them, docstrings included, changes the benchmark (``tests/test_episode_records.py``
pins them).

Pieces:
  * ``EpisodeRecord`` (``is_replayable``, ``to_dict`` / ``from_dict``)
  * ``render_patch`` / ``new_record_id`` / ``append_record`` / ``load_records``
"""

from __future__ import annotations

import difflib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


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


def _append_jsonl(path: Path, record: Mapping[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_jsonable(record), sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


@dataclass(frozen=True)
class EpisodeRecord:
    """One logged local-use record: prompt, diff and real verifier outcome."""

    uid: str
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
    def is_replayable(self) -> bool:
        """Whether this is a verified episode: the verifier passed and prompt and
        completion are non-empty (``verifier_pass`` alone is not enough)."""
        return (
            self.verifier_pass is True
            and bool(str(self.prompt).strip())
            and bool(str(self.completion).strip())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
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
    def from_dict(cls, payload: Mapping[str, Any]) -> "EpisodeRecord":
        uid = str(payload["uid"])
        task_id = str(payload["task_id"])
        stage = int(payload["stage"])
        prompt = str(payload["prompt"])
        completion = str(payload["completion"])
        diff = str(payload.get("diff", ""))
        verifier_pass = payload["verifier_pass"]
        if not isinstance(verifier_pass, bool):
            raise ValueError("verifier_pass must be a JSON boolean")
        return cls(
            uid=uid,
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


def render_patch(
    before_code: str,
    after_code: str,
    *,
    filename: str = "solution.py",
) -> str:
    """Unified diff of a repair against the buggy source."""
    diff = difflib.unified_diff(
        str(before_code).splitlines(),
        str(after_code).splitlines(),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        lineterm="",
    )
    return "\n".join(diff)


def append_record(path: str | Path, record: EpisodeRecord) -> EpisodeRecord:
    """Validate and append one record to a JSONL log."""
    if not str(record.prompt).strip() or not str(record.completion).strip():
        raise ValueError("record prompt and completion must be non-empty")
    if not isinstance(record.verifier_pass, bool):
        raise TypeError("record verifier_pass must be a bool")
    data = record.to_dict()
    if not data["created_at"]:
        data["created_at"] = time.time()
    if not data["uid"]:
        raise ValueError("uid must be non-empty")
    _append_jsonl(Path(path), data, fsync=True)
    return EpisodeRecord.from_dict(data)


def new_record_id(task_id: str) -> str:
    return f"{task_id}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"


def load_records(path: str | Path, *, strict: bool = False) -> list[EpisodeRecord]:
    """Read all valid records; malformed lines are skipped by default."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[EpisodeRecord] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            out.append(EpisodeRecord.from_dict(payload))
        except Exception:
            if strict:
                raise
    return out
