"""Tests for the local idle sleep-distillation runner (fake backbone)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nme.idle_sleep import (
    AdapterStore,
    IdleSleepConfig,
    IdleSleepRunner,
    IdleStatus,
    SleepEpisode,
    append_episode,
    check_idle,
    make_patch_diff,
    new_episode_id,
    read_episodes,
    stage_split_edit_gate,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
@dataclass
class FakeAdapterState:
    rank: int
    weight: float
    step: int = 0
    name: str = "v0"

    def clone(self, *, name: str | None = None) -> "FakeAdapterState":
        return FakeAdapterState(
            rank=self.rank,
            weight=self.weight,
            step=self.step,
            name=self.name if name is None else name,
        )


class FakeBackbone:
    """Duck-typed stand-in for HybridLlmBackbone (no torch, no model)."""

    def __init__(self, *, rank: int = 2, weight: float = 0.0):
        self._rank = int(rank)
        self.weight = float(weight)
        self._step = 0
        self.active_adapter_name = "v0"
        self.adapter_bank: dict[str, FakeAdapterState] = {
            "v0": FakeAdapterState(rank=self._rank, weight=self.weight, name="v0")
        }
        self.tokenizer = SimpleNamespace(eos_token="<eos>")
        self.tune_calls: list[dict] = []
        self.grow_calls = 0
        self.prune_calls = 0

    @property
    def rank(self) -> int:
        return int(self._rank)

    def n_adapter_params(self) -> int:
        return 100 * self._rank

    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def format_sft_pair(self, messages, completion):
        return (self.format_prompt(messages), str(completion) + "<eos>")

    def snapshot_adapter(self, *, name=None, metadata=None) -> FakeAdapterState:
        return FakeAdapterState(
            rank=self._rank,
            weight=self.weight,
            step=self._step,
            name=name or self.active_adapter_name,
        )

    def register_adapter(self, name: str, state=None) -> FakeAdapterState:
        st = state.clone(name=name) if state is not None else self.snapshot_adapter(name=name)
        self.adapter_bank[name] = st
        return st

    def load_adapter_state(self, state: FakeAdapterState, *, activate_name=None) -> None:
        self._rank = int(state.rank)
        self.weight = float(state.weight)
        self._step = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name, path) -> None:
        state = (
            self.adapter_bank[state_or_name]
            if isinstance(state_or_name, str)
            else state_or_name
        )
        Path(path).write_text(
            json.dumps(
                {
                    "rank": state.rank,
                    "weight": state.weight,
                    "step": state.step,
                    "name": state.name,
                }
            )
        )

    @staticmethod
    def load_adapter_file(path) -> FakeAdapterState:
        data = json.loads(Path(path).read_text())
        return FakeAdapterState(
            rank=int(data["rank"]),
            weight=float(data["weight"]),
            step=int(data.get("step", 0)),
            name=str(data.get("name", "")),
        )

    def tune(
        self,
        task_examples,
        *,
        steps=8,
        lr=1e-3,
        batch_size=1,
        retention_examples=None,
        retention_weight=0.2,
        anchor_state=None,
        anchor_weight=0.0,
        weight_decay=0.0,
        grad_clip=1.0,
        max_length=None,
        seed=0,
        **_ignored,
    ) -> dict:
        self.tune_calls.append(
            {
                "task_examples": list(task_examples),
                "steps": int(steps),
                "lr": float(lr),
                "retention_examples": list(retention_examples or []),
                "retention_weight": float(retention_weight),
                "anchor_state": anchor_state,
                "anchor_weight": float(anchor_weight),
                "max_length": max_length,
                "seed": int(seed),
            }
        )
        self.weight += 1.0
        self._step += int(steps)
        return {
            "steps": int(steps),
            "n_params": self.n_adapter_params(),
            "task_loss_before": 1.0,
            "task_loss_after": 0.5,
            "retention_loss_before": 0.2,
            "retention_loss_after": 0.25,
            "loss_history": [1.0, 0.5],
            "seconds": 0.01,
            "peak_vram_gb": 0.0,
        }

    def grow_rank(self, k: int = 2, *, seed=None) -> int:
        self.grow_calls += 1
        added = max(0, min(int(k), 4 - self._rank))
        self._rank += added
        return added

    def prune_rank(self, k: int = 1, *, min_rank: int = 1) -> int:
        self.prune_calls += 1
        if self._rank <= int(min_rank):
            return 0
        dropped = min(int(k), self._rank - int(min_rank))
        self._rank -= dropped
        return dropped

    def vram_report(self, *, reset_peak: bool = False) -> dict:
        return {"model_peak_gb": 0.0}


def make_task(task_id: str, test_names: tuple[str, ...]) -> SimpleNamespace:
    hidden = "\n\n".join(f"def {name}():\n    assert True" for name in test_names)
    return SimpleNamespace(task_id=task_id, hidden_tests=hidden)


def make_rows(tasks, outcome_fn) -> list[dict]:
    rows = []
    for task in tasks:
        names = [
            line.split("def ", 1)[1].split("(", 1)[0]
            for line in task.hidden_tests.splitlines()
            if line.startswith("def ")
        ]
        rows.append(
            {
                "task_id": task.task_id,
                "outcomes": [[name, bool(outcome_fn(task, name))] for name in names],
            }
        )
    return rows


def make_episode(
    task_id: str,
    stage: int = 0,
    *,
    verifier_pass: bool = True,
    completion: str = "```python\nprint('fixed')\n```",
) -> SleepEpisode:
    return SleepEpisode(
        episode_id=new_episode_id(task_id),
        task_id=task_id,
        stage=int(stage),
        prompt=f"PROMPT::{task_id}",
        completion=completion,
        diff=make_patch_diff("print('buggy')", "print('fixed')"),
        verifier_pass=bool(verifier_pass),
        verifier_score=1.0 if verifier_pass else 0.0,
        verifier_tests_passed=3 if verifier_pass else 1,
        verifier_tests_total=3,
        source="test",
    )


IDLE = IdleStatus(idle=True, reasons=[], details={"gpu_free_gb": 15.0})
BUSY = IdleStatus(
    idle=False,
    reasons=["other_gpu_processes"],
    details={"gpu_processes": [{"pid": 4242, "name": "python", "memory_bytes": 5_000_000_000}]},
)


def flat_retention(metrics: dict) -> dict:
    out = {
        "capability_accuracy": 1.0,
        "capability_error": 0.0,
        "capability_correct": 48,
        "capability_total": 48,
        "capability_correct_nll": 0.05,
        "capability_margin": 1.0,
        "replay_qa_loss": 0.1,
        "legacy_retention_loss": 0.1,
        "heldout_qa_loss": 1.0,
    }
    out.update(metrics)
    return out


def make_runner(
    tmp_path: Path,
    backbone: FakeBackbone,
    *,
    gate_tasks_by_stage,
    probation_tasks_by_stage=None,
    outcome_fn,
    retention_fn=None,
    resource_probe=lambda: IDLE,
    replay_pairs=None,
    **config_kwargs,
) -> IdleSleepRunner:
    cfg_values = dict(
        tune_steps=2,
        tune_attempts=2,
        bootstrap_samples=300,
        allow_grow=False,
        allow_prune=False,
    )
    cfg_values.update(config_kwargs)
    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state",
        episodes_path=tmp_path / "episodes.jsonl",
        **cfg_values,
    )

    def gate_eval(bb, tasks):
        return make_rows(tasks, lambda task, name: outcome_fn(bb, task, name))

    def retention_eval(bb):
        return flat_retention(retention_fn(bb)) if retention_fn is not None else flat_retention({})

    return IdleSleepRunner(
        backbone,
        config=cfg,
        gate_eval=gate_eval,
        retention_eval=retention_eval,
        gate_tasks_by_stage=gate_tasks_by_stage,
        probation_tasks_by_stage=probation_tasks_by_stage,
        replay_pairs=replay_pairs,
        resource_probe=resource_probe,
    )


# ---------------------------------------------------------------------------
# Episode log
# ---------------------------------------------------------------------------
def test_episode_logging_diff_and_loading(tmp_path) -> None:
    diff = make_patch_diff("x = 1\ny = 2\n", "x = 1\ny = 3\n", filename="mod.py")
    assert "--- a/mod.py" in diff and "+++ b/mod.py" in diff
    assert "-y = 2" in diff and "+y = 3" in diff
    assert diff == "" or "y = 2" not in diff.replace("-y = 2", "")

    path = tmp_path / "episodes.jsonl"
    ep_ok = make_episode("task-ok", stage=0, verifier_pass=True)
    ep_bad = make_episode("task-bad", stage=1, verifier_pass=False)
    written = append_episode(path, ep_ok)
    assert written.verifier_pass is True and written.created_at > 0
    append_episode(path, ep_bad)
    # Malformed lines are skipped in lenient mode and raise in strict mode.
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not valid json}\n")
        handle.write(json.dumps({"episode_id": "x", "task_id": "t", "stage": 0, "prompt": "p", "completion": "c", "verifier_pass": "yes"}) + "\n")
    loaded = read_episodes(path)
    assert [e.episode_id for e in loaded] == [ep_ok.episode_id, ep_bad.episode_id]
    assert loaded[0].verified and not loaded[1].verified
    assert loaded[0].prompt == "PROMPT::task-ok"
    assert loaded[0].completion.startswith("```python")
    from_dict = SleepEpisode.from_dict(loaded[0].to_dict())
    assert from_dict == loaded[0]
    with pytest.raises(Exception):
        read_episodes(path, strict=True)
    assert read_episodes(tmp_path / "missing.jsonl") == []

    with pytest.raises(ValueError):
        append_episode(path, SleepEpisode("e", "t", 0, "   ", "c", "", True))
    with pytest.raises(TypeError):
        append_episode(path, SleepEpisode("e", "t", 0, "p", "c", "", 1))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Idle resource check
# ---------------------------------------------------------------------------
def test_check_idle_refuses_busy_resources() -> None:
    idle = check_idle(
        min_free_gb=13.0,
        max_cpu_load=2.0,
        mem_get_info=lambda: (15_000_000_000, 17_000_000_000),
        process_lister=lambda: [],
        loadavg=lambda: (0.2, 0.1, 0.1),
        cpu_count=8,
    )
    assert idle.idle and idle.reasons == []
    assert idle.details["gpu_free_gb"] == pytest.approx(15.0)

    other_proc = check_idle(
        min_free_gb=13.0,
        mem_get_info=lambda: (15_000_000_000, 17_000_000_000),
        process_lister=lambda: [{"pid": 4242, "name": "python", "memory_bytes": 5_000_000_000}],
        loadavg=lambda: (0.2, 0.1, 0.1),
    )
    assert not other_proc.idle and "other_gpu_processes" in other_proc.reasons
    assert other_proc.details["gpu_processes"][0]["pid"] == 4242
    ignored = check_idle(
        min_free_gb=13.0,
        ignore_pids=[4242],
        mem_get_info=lambda: (15_000_000_000, 17_000_000_000),
        process_lister=lambda: [{"pid": 4242, "name": "python", "memory_bytes": 5_000_000_000}],
        loadavg=lambda: (0.2, 0.1, 0.1),
    )
    assert ignored.idle
    self_proc = check_idle(
        min_free_gb=13.0,
        mem_get_info=lambda: (15_000_000_000, 17_000_000_000),
        process_lister=lambda: [{"pid": __import__("os").getpid(), "name": "python", "memory_bytes": 0}],
        loadavg=lambda: (0.2, 0.1, 0.1),
    )
    assert self_proc.idle

    low_vram = check_idle(
        min_free_gb=13.0,
        mem_get_info=lambda: (5_000_000_000, 17_000_000_000),
        process_lister=lambda: [],
        loadavg=lambda: (0.1, 0.1, 0.1),
    )
    assert not low_vram.idle and "gpu_free_below_threshold" in low_vram.reasons

    busy_cpu = check_idle(
        min_free_gb=13.0,
        max_cpu_load=2.0,
        mem_get_info=lambda: (15_000_000_000, 17_000_000_000),
        process_lister=lambda: [],
        loadavg=lambda: (5.5, 2.0, 1.0),
        cpu_count=8,
    )
    assert not busy_cpu.idle and "cpu_load_above_threshold" in busy_cpu.reasons


# ---------------------------------------------------------------------------
# Store + stage-split gate
# ---------------------------------------------------------------------------
def test_adapter_store_roundtrip(tmp_path) -> None:
    store = AdapterStore(tmp_path / "state")
    assert store.active_info() is None
    assert store.load_processed() == set()
    info = store.set_active("v0", generation=0, metadata={"initialized": True})
    assert info["active"] == "v0" and store.active_info()["generation"] == 0
    assert not store.consolidation_done()
    store.mark_consolidation(0)
    assert store.consolidation_done()
    store.set_active("v2", generation=2)
    assert not store.consolidation_done()
    store.mark_processed(["b", "a"])
    store.mark_processed(["c"])
    assert store.load_processed() == {"a", "b", "c"}
    store.append_history({"event": "one"})
    store.append_history({"event": "two"})
    assert [h["event"] for h in store.read_history()] == ["one", "two"]
    store.append_promoted_pairs([("p1", "c1"), ("p2", "c2"), ("p3", "c3")])
    assert store.load_promoted_pairs() == [("p1", "c1"), ("p2", "c2"), ("p3", "c3")]
    assert store.load_promoted_pairs(limit=2) == [("p2", "c2"), ("p3", "c3")]
    assert store.adapter_path("v2").name == "v2.pt"


def test_stage_split_edit_gate() -> None:
    ok = stage_split_edit_gate(
        [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1],
        n_boot=200, seed=0, n_new_tasks=1, n_old_tasks=1,
    )
    assert ok.accepted and ok.reason == "stage_improvement_and_old_non_inferior"
    assert ok.stats["new_stage"]["accepted"] and ok.stats["previous_stages"]["accepted"]
    assert ok.stats["n"] == 8

    no_old = stage_split_edit_gate(
        [0, 0, 0, 0], [1, 1, 0, 0], None, None, n_boot=200, seed=0
    )
    assert no_old.accepted and no_old.stats["previous_stages"]["reason"] == "no_previous_stage_tasks"

    flat = stage_split_edit_gate(
        [1, 1, 0, 0], [1, 1, 0, 0], [1, 1], [1, 1], n_boot=200, seed=0
    )
    assert not flat.accepted and flat.reason.startswith("new_stage:")

    old_regressed = stage_split_edit_gate(
        [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0],
        n_boot=200, seed=0, n_new_tasks=1, n_old_tasks=1,
    )
    assert not old_regressed.accepted and old_regressed.reason.startswith("old_stage:")

    retention_blocked = stage_split_edit_gate(
        [0, 0, 0, 0], [1, 1, 0, 0], [1, 1], [1, 1],
        n_boot=200, seed=0,
        current_retention=0.0, candidate_retention=0.2, retention_tolerance=0.0625,
    )
    assert not retention_blocked.accepted
    assert retention_blocked.reason.startswith("new_stage:retention_drop")
    assert retention_blocked.stats["retention_delta"] == pytest.approx(0.2)

    nll_blocked = stage_split_edit_gate(
        [0, 0, 0, 0], [1, 1, 0, 0], None, None,
        n_boot=200, seed=0,
        current_retention_nll=0.1, candidate_retention_nll=0.4, retention_nll_tolerance=0.15,
    )
    assert not nll_blocked.accepted and "retention_nll_drop" in nll_blocked.reason


# ---------------------------------------------------------------------------
# Runner cycles
# ---------------------------------------------------------------------------
def test_runner_promotes_verified_episode_and_ignores_unverified(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base", "test_learned"))
    prob0 = make_task("prob0", ("test_base", "test_learned"))
    backbone = FakeBackbone(rank=2)
    qa_replay = [("qa-prompt", "qa-answer")]

    def outcome(bb, task, name):
        if name == "test_learned":
            return bb.weight >= 1.0
        return True

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome,
        replay_pairs=qa_replay,
    )
    ep_ok = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    ep_failed = append_episode(
        tmp_path / "episodes.jsonl", make_episode("stream1", stage=0, verifier_pass=False)
    )

    record = runner.run_once()
    assert record["event"] == "sleep_cycle"
    assert record["stage"] == 0 and record["n_episodes"] == 1
    assert record["episode_ids"] == [ep_ok.episode_id]
    assert record["promoted"] and record["tune_promoted"]
    assert record["active_before"] == "v0" and record["active_after"] == "v1"
    assert len(record["tune_attempts"]) == 1
    attempt = record["tune_attempts"][0]
    assert attempt["status"] == "promoted" and attempt["accepted"]
    assert attempt["edit_gate"]["accepted"] and attempt["promotion"]["accepted"]
    assert attempt["edit_gate"]["reason"] == "stage_improvement_and_old_non_inferior"
    assert attempt["n_retention_pairs_total"] == 1  # QA replay only; no prior code

    # Only the verified episode was distilled; completion gets the EOS token.
    assert len(backbone.tune_calls) == 1
    call = backbone.tune_calls[0]
    assert call["task_examples"] == [(ep_ok.prompt, ep_ok.completion + "<eos>")]
    assert call["retention_examples"] == qa_replay
    assert call["retention_weight"] == pytest.approx(0.2)
    assert call["anchor_weight"] == pytest.approx(0.01)
    assert call["anchor_state"].weight == pytest.approx(0.0)

    store = runner.store
    info = store.active_info()
    assert info["active"] == "v1" and info["generation"] == 1
    assert store.adapter_path("v0").exists() and store.adapter_path("v1").exists()
    assert backbone.weight == pytest.approx(1.0)
    assert backbone.active_adapter_name == "v1"
    assert store.load_processed() == {ep_ok.episode_id}
    assert store.load_promoted_pairs() == [(ep_ok.prompt, ep_ok.completion + "<eos>")]
    assert ep_failed.episode_id not in store.load_processed()
    history = store.read_history()
    assert len(history) == 1 and history[0]["event"] == "sleep_cycle"

    # Nothing pending -> no new cycle, no extra tuning.
    again = runner.run_once()
    assert again["event"] == "no_episodes" and again["active"] == "v1"
    assert len(backbone.tune_calls) == 1
    assert len(store.read_history()) == 1


def test_runner_rolls_back_rejected_candidate(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base", "test_learned"))
    prob0 = make_task("prob0", ("test_base", "test_learned"))
    backbone = FakeBackbone(rank=2)

    def outcome(bb, task, name):
        return name == "test_base"  # candidate never improves

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome,
    )
    ep = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["event"] == "sleep_cycle"
    assert not record["promoted"] and not record["tune_promoted"]
    assert record["active_after"] == "v0"
    assert len(record["tune_attempts"]) == 2
    for attempt in record["tune_attempts"]:
        assert attempt["status"] == "edit_rejected"
        assert not attempt["accepted"]
        assert attempt["edit_gate"]["reason"].startswith("new_stage:no_verifier_improvement")
        assert "promotion" not in attempt
    assert len(backbone.tune_calls) == 2
    # Rolled back: adapter weight, rank and pointer unchanged; no v1 file.
    assert backbone.weight == pytest.approx(0.0)
    assert backbone.rank == 2 and backbone.active_adapter_name == "v0"
    store = runner.store
    assert store.active_info()["active"] == "v0" and store.active_info()["generation"] == 0
    assert not store.adapter_path("v1").exists()
    assert store.load_promoted_pairs() == []
    # Rejected episodes are consumed, not retried forever.
    assert store.load_processed() == {ep.episode_id}
    assert runner.run_once()["event"] == "no_episodes"
    assert len(backbone.tune_calls) == 2


def test_runner_promotion_rollback_and_retention_guard(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base", "test_learned"))
    prob0 = make_task("prob0", ("test_prob_ok",))

    # Edit gate passes on new dev stage, but the candidate breaks probation.
    def outcome_prob_regression(bb, task, name):
        if name == "test_learned":
            return bb.weight >= 1.0
        if name == "test_prob_ok":
            return bb.weight == 0.0
        return True

    backbone = FakeBackbone(rank=2)
    runner = make_runner(
        tmp_path / "a",
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome_prob_regression,
    )
    ep = append_episode(tmp_path / "a" / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["tune_attempts"][0]["status"] == "promotion_rollback"
    assert record["tune_attempts"][0]["edit_gate"]["accepted"]
    assert not record["tune_attempts"][0]["promotion"]["accepted"]
    promo_reason = record["tune_attempts"][0]["promotion"]["reason"]
    assert "bootstrap_lower" in promo_reason or "mean_regression" in promo_reason
    assert not record["promoted"] and record["active_after"] == "v0"
    assert backbone.weight == pytest.approx(0.0)
    assert runner.store.active_info()["active"] == "v0"
    assert not runner.store.adapter_path("v1").exists()
    assert runner.store.load_promoted_pairs() == []
    assert runner.store.load_processed() == {ep.episode_id}

    # Retention regression blocks the edit gate even though dev improves.
    backbone2 = FakeBackbone(rank=2)

    def outcome_improves(bb, task, name):
        return True if name == "test_base" else bb.weight >= 1.0

    def retention_regresses(bb):
        return {"capability_error": 0.0 if bb.weight == 0.0 else 0.25}

    runner2 = make_runner(
        tmp_path / "b",
        backbone2,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome_improves,
        retention_fn=retention_regresses,
    )
    append_episode(tmp_path / "b" / "episodes.jsonl", make_episode("stream0"))
    record2 = runner2.run_once()
    first = record2["tune_attempts"][0]
    assert first["status"] == "edit_rejected"
    assert "retention_drop" in first["edit_gate"]["reason"]
    assert first["edit_gate"]["stats"]["retention_delta"] == pytest.approx(0.25)
    assert not record2["promoted"] and backbone2.weight == pytest.approx(0.0)


def test_runner_skips_busy_without_touching_state(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_a", "test_b"))
    backbone = FakeBackbone(rank=2)

    def outcome(bb, task, name):
        return True if name == "test_a" else bb.weight >= 1.0

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        outcome_fn=outcome,
        resource_probe=lambda: BUSY,
    )
    ep = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["event"] == "skipped_busy"
    assert record["reasons"] == ["other_gpu_processes"]
    assert record["details"]["gpu_processes"][0]["pid"] == 4242
    assert backbone.tune_calls == []
    assert runner.store.active_info() is None
    assert runner.store.load_processed() == set()
    assert runner.store.read_history() == []
    assert not runner.store.adapter_path("v0").exists()
    assert ep.episode_id not in runner.store.load_processed()

    # An explicit busy status also skips even when the probe would be idle.
    idle_runner = make_runner(
        tmp_path / "idle",
        FakeBackbone(rank=2),
        gate_tasks_by_stage={0: [dev0]},
        outcome_fn=outcome,
        resource_probe=lambda: IDLE,
    )
    append_episode(tmp_path / "idle" / "episodes.jsonl", make_episode("stream0"))
    skipped = idle_runner.run_once(idle_status=BUSY)
    assert skipped["event"] == "skipped_busy"
    # check_resources=False runs the cycle even if the probe says busy (the
    # driver already owns the GPU at that point).
    record2 = idle_runner.run_once(check_resources=False, idle_status=BUSY)
    assert record2["event"] == "sleep_cycle"
    assert record2["promoted"]


def test_runner_multi_stage_uses_prior_gate_tasks_and_code_replay(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))
    prob0 = make_task("prob0", ("test_pbase0", "test_pnew0"))
    prob1 = make_task("prob1", ("test_pbase1", "test_pnew1"))
    backbone = FakeBackbone(rank=2)
    qa_replay = [("qa-p", "qa-c")]

    def outcome(bb, task, name):
        if name == "test_new0" or name == "test_pnew0":
            return bb.weight >= 1.0
        if name == "test_new1" or name == "test_pnew1":
            return bb.weight >= 2.0
        return True

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0], 1: [dev1]},
        probation_tasks_by_stage={0: [prob0], 1: [prob1]},
        outcome_fn=outcome,
        replay_pairs=qa_replay,
    )
    ep1 = append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    ep0 = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))

    r0 = runner.run_once()
    assert r0["event"] == "sleep_cycle" and r0["stage"] == 0
    assert r0["episode_ids"] == [ep0.episode_id]
    assert r0["promoted"] and r0["active_after"] == "v1"
    assert backbone.tune_calls[-1]["task_examples"] == [(ep0.prompt, ep0.completion + "<eos>")]
    assert backbone.tune_calls[-1]["retention_examples"] == qa_replay
    assert runner.store.load_processed() == {ep0.episode_id}
    assert ep1.episode_id not in runner.store.load_processed()

    r1 = runner.run_once()
    assert r1["event"] == "sleep_cycle" and r1["stage"] == 1
    assert r1["episode_ids"] == [ep1.episode_id]
    assert r1["active_before"] == "v1" and r1["active_after"] == "v2"
    assert r1["promoted"]
    # Candidate was gated on seen dev tasks (stage 0 + stage 1) and the
    # current stage's probation task; old-stage dev checks did not regress.
    attempt = r1["tune_attempts"][0]
    assert attempt["dev_tasks_seen"] == 2 and attempt["probation_tasks_seen"] == 1
    assert attempt["edit_gate"]["stats"]["new_stage"]["n_checks"] == 2
    assert attempt["edit_gate"]["stats"]["previous_stages"]["n_checks"] == 2
    assert attempt["edit_gate"]["stats"]["previous_stages"]["accepted"]
    assert attempt["promotion"]["stats"]["n"] == 6  # 4 dev + 2 current-stage probation checks
    # Stage-1 tune sees QA replay + the promoted stage-0 code pair.
    call = backbone.tune_calls[-1]
    assert call["task_examples"] == [(ep1.prompt, ep1.completion + "<eos>")]
    assert call["retention_examples"] == qa_replay + [(ep0.prompt, ep0.completion + "<eos>")]
    assert call["anchor_state"].weight == pytest.approx(1.0)
    assert runner.store.load_processed() == {ep0.episode_id, ep1.episode_id}
    assert len(runner.store.load_promoted_pairs()) == 2
    history = runner.store.read_history()
    assert [h["stage"] for h in history] == [0, 1]


def test_runner_discards_diverged_tune_without_gating(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base0", "test_new0"))

    class Diverging(FakeBackbone):
        def tune(self, task_examples, **kw):
            res = super().tune(task_examples, **kw)
            res["diverged"] = True
            return res

    backbone = Diverging(rank=2)
    gate_calls = []

    def outcome(bb, task, name):
        gate_calls.append(bb.weight)
        return True

    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage={0: [dev0]}, outcome_fn=outcome, tune_attempts=1
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    rec = runner.run_once()
    assert not rec["promoted"] and rec["active_after"] == "v0"
    assert [a["status"] for a in rec["tune_attempts"]] == ["tune_diverged"]
    # Rolled back, and the candidate (weight 1.0) was never sent to the gate.
    assert backbone.weight == pytest.approx(0.0)
    assert all(w == pytest.approx(0.0) for w in gate_calls)
    assert runner.store.read_history()[-1]["tune_attempts"][0]["status"] == "tune_diverged"


def test_runner_grow_prune_and_prune_only_cycle(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base", "test_new"))
    prob0 = make_task("prob0", ("test_pbase", "test_pnew"))
    backbone = FakeBackbone(rank=2)

    def outcome(bb, task, name):
        if name in ("test_new", "test_pnew"):
            return bb.weight >= 1.0
        return True

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome,
        allow_grow=True,
        allow_prune=False,
        max_rank=4,
        min_rank=1,
    )
    ep = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    r0 = runner.run_once()
    assert r0["promoted"] and r0["active_after"] == "v2"
    assert [a["status"] for a in r0["tune_attempts"]] == ["promoted"]
    assert r0["grow"] is not None and r0["grow"]["status"] == "promoted"
    assert r0["grow"]["added_rank"] == 2 and r0["grow"]["rank_after"] == 4
    assert r0["prune"] is None
    assert backbone.rank == 4 and backbone.grow_calls == 1

    # Next cycle with no pending episodes runs a gated prune-only consolidation.
    r1 = runner.run_once(allow_prune=True)
    assert r1["event"] == "sleep_consolidate"
    assert r1["prune"] is not None and r1["prune"]["status"] == "promoted"
    assert r1["prune"]["dropped_rank"] == 1
    assert r1["active_before"] == "v2" and r1["active_after"] == "v3"
    assert r1["promoted"] and r1["rank_after"] == 3
    assert backbone.rank == 3 and backbone.prune_calls == 1
    assert runner.store.active_info()["active"] == "v3"

    # Consolidation is recorded for this generation: nothing else to do.
    r2 = runner.run_once(allow_prune=True)
    assert r2["event"] == "no_episodes"
    assert backbone.prune_calls == 1


def test_runner_prune_rolls_back_when_rank_drop_breaks_checks(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base", "test_new", "test_rank"))
    prob0 = make_task("prob0", ("test_pbase", "test_pnew", "test_prank"))
    backbone = FakeBackbone(rank=2)

    def outcome(bb, task, name):
        if name in ("test_new", "test_pnew"):
            return bb.weight >= 1.0
        if name in ("test_rank", "test_prank"):
            return bb.rank != 3  # pruning to rank 3 breaks these checks
        return True

    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome,
        allow_grow=True,
        allow_prune=False,
        max_rank=4,
        min_rank=1,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    r0 = runner.run_once()
    assert r0["active_after"] == "v2" and r0["rank_after"] == 4
    r1 = runner.run_once(allow_prune=True)
    assert r1["event"] == "sleep_consolidate"
    assert r1["prune"]["status"] == "edit_rejected"
    assert not r1["promoted"]
    assert r1["active_after"] == "v2" and r1["rank_after"] == 4
    assert backbone.rank == 4 and backbone.active_adapter_name == "v2"
    assert runner.store.active_info()["active"] == "v2"
    assert not runner.store.adapter_path("v3").exists()


def test_cli_build_runner_and_prompt_fallback(tmp_path) -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "idle_sleep_runner.py"
    spec = importlib.util.spec_from_file_location("idle_sleep_runner_cli", path)
    cli = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(cli)
    args = SimpleNamespace(
        state_dir=tmp_path / "state",
        episodes=tmp_path / "episodes.jsonl",
        stage_limit=2,
        tune_steps=8,
        tune_attempts=2,
        lr=1e-3,
        replay_weight=0.2,
        anchor_weight=0.01,
        retention_tolerance=0.0625,
        retention_nll_tolerance=0.15,
        edit_margin=0.05,
        old_stage_margin=0.15,
        promotion_margin=0.05,
        bootstrap_samples=200,
        max_seq_len=1024,
        max_new_tokens=64,
        batch_size=2,
        seed=0,
        max_rank=4,
        min_rank=1,
        min_free_gb=13.0,
        max_cpu_load=2.0,
        verifier_timeout=15.0,
    )
    backbone = FakeBackbone(rank=2)
    runner = cli._build_runner(backbone, args, logger=lambda _m: None)
    assert sorted(runner.gate_tasks_by_stage) == [0, 1]
    assert sorted(runner.probation_tasks_by_stage) == [0, 1]
    assert all(len(v) == 1 for v in runner.gate_tasks_by_stage.values())
    assert all(len(v) == 1 for v in runner.probation_tasks_by_stage.values())
    assert len(runner.replay_pairs) == 12  # audited QA replay bank (training only)
    assert runner.config.max_seq_len == 1024 and runner.config.seed == 0
    # Tokenizer-less fallback formatting matches HybridLlmBackbone.format_prompt.
    text = cli._format_messages(
        SimpleNamespace(chat_template=None),
        [{"role": "user", "content": "hi"}],
    )
    assert text.endswith("### Response:")
    local = cli._local_messages("def f():\n    return 0", "def test_f():\n    assert False")
    assert local[0]["role"] == "system" and "Buggy code" in local[1]["content"]
    assert "Visible tests" in local[1]["content"]


def test_runner_restores_promoted_adapter_across_processes(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_new",))
    dev1 = make_task("dev1", ("test_new", "test_stage1"))
    prob0 = make_task("prob0", ())

    def outcome(bb, task, name):
        if name == "test_stage1":
            return bb.weight >= 2.0
        return bb.weight >= 1.0

    cfg_kwargs = dict(
        gate_tasks_by_stage={0: [dev0], 1: [dev1]},
        probation_tasks_by_stage={0: [prob0]},
        outcome_fn=outcome,
    )
    backbone1 = FakeBackbone(rank=2)
    runner1 = make_runner(tmp_path, backbone1, **cfg_kwargs)
    ep0 = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    r0 = runner1.run_once()
    assert r0["promoted"] and r0["active_after"] == "v1"

    # New process: fresh backbone at v0, new runner on the same state dir.
    backbone2 = FakeBackbone(rank=2)
    assert backbone2.weight == 0.0
    runner2 = make_runner(tmp_path, backbone2, **cfg_kwargs)
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    r1 = runner2.run_once()
    assert r1["event"] == "sleep_cycle" and r1["stage"] == 1
    # Before tuning, the runner restored v1 (weight 1.0) from the adapter store,
    # then anchored the stage-1 tune to that restored state.
    assert backbone2.tune_calls[-1]["anchor_state"].weight == pytest.approx(1.0)
    assert r1["active_before"] == "v1" and r1["active_after"] == "v2"
    assert r1["promoted"] and backbone2.weight == pytest.approx(2.0)
    # Stage 1 candidate had to improve dev1 while keeping stage-0 dev0 passing.
    attempt = r1["tune_attempts"][0]
    assert attempt["dev_tasks_seen"] == 2
    assert attempt["edit_gate"]["stats"]["new_stage"]["n_checks"] == 2
    assert attempt["edit_gate"]["stats"]["previous_stages"]["accepted"]
    # Promoted replay from the previous process was loaded and used as replay.
    assert len(backbone2.tune_calls[-1]["retention_examples"]) == 1
    assert runner2.store.load_processed() == {ep0.episode_id, r1["episode_ids"][0]}


# ---------------------------------------------------------------------------
# Opt-in stage isolation (grow-and-freeze) + KL distillation
# ---------------------------------------------------------------------------
class StrictFakeBackbone(FakeBackbone):
    """``tune`` rejects any keyword the pre-isolation runner never passed."""

    def tune(self, task_examples, *, steps, lr, batch_size, retention_examples,
             retention_weight, anchor_state, anchor_weight, weight_decay, max_length,
             score_batch_size, seed):
        return super().tune(
            task_examples, steps=steps, lr=lr, batch_size=batch_size,
            retention_examples=retention_examples, retention_weight=retention_weight,
            anchor_state=anchor_state, anchor_weight=anchor_weight,
            weight_decay=weight_decay, max_length=max_length, seed=seed,
        )


class IsolationFakeBackbone(FakeBackbone):
    """Records the opt-in tune kwargs; ``grow_rank`` has no built-in cap."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.extra_calls: list[dict] = []
        self.grow_seeds: list = []
        self.diverge = False

    def tune(self, task_examples, **kw):
        extra = {
            k: kw.pop(k)
            for k in ("frozen_rank", "distill_examples", "distill_weight", "distill_topk",
                      "distill_positions", "lora_b_lr_scale", "train_rank_mask")
            if k in kw
        }
        self.extra_calls.append({**extra, "rank_at_tune": self._rank})
        res = super().tune(task_examples, **kw)
        if self.diverge:
            res["diverged"] = True
        return res

    def grow_rank(self, k: int = 2, *, seed=None) -> int:
        self.grow_calls += 1
        self.grow_seeds.append(seed)
        self._rank += int(k)
        return int(k)


def _two_stage_setup():
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))

    def outcome(bb, task, name):
        if name == "test_new0":
            return bb.weight >= 1.0
        if name == "test_new1":
            return bb.weight >= 2.0
        return True

    return {0: [dev0], 1: [dev1]}, outcome


def test_runner_default_config_passes_no_isolation_or_distill_args(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = StrictFakeBackbone(rank=2)
    runner = make_runner(tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome)
    cfg = runner.config
    assert cfg.stage_isolation == "none" and cfg.isolation_rank == 4
    assert cfg.isolation_max_rank == 16 and cfg.distill_weight == 0.0
    assert cfg.distill_topk == 64 and cfg.max_distill_pairs == 32
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    r0 = runner.run_once()
    r1 = runner.run_once()
    assert r0["active_after"] == "v1" and r1["active_after"] == "v2"
    assert backbone.grow_calls == 0 and backbone.rank == 2
    for rec in (r0, r1):
        (attempt,) = rec["tune_attempts"]
        assert "isolation" not in attempt and "distill" not in attempt
        assert attempt["rank_before"] == 2 and attempt["rank_after"] == 2
    # The anchor is still the pre-tune snapshot of the active adapter.
    assert backbone.tune_calls[-1]["anchor_state"].weight == pytest.approx(1.0)
    assert backbone.tune_calls[-1]["anchor_state"].rank == 2

    with pytest.raises(ValueError, match="stage_isolation"):
        make_runner(
            tmp_path / "bad", FakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, stage_isolation="freeze_everything",
        )


def test_runner_grow_freeze_promotes_grown_adapter(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=3, isolation_max_rank=8, seed=5,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))

    # Stage 0 starts from the zero v0: nothing to protect, no grow.
    r0 = runner.run_once()
    a0 = r0["tune_attempts"][0]
    assert a0["status"] == "promoted" and backbone.grow_calls == 0
    assert a0["isolation"]["applied"] is False
    assert a0["isolation"]["reason"] == "no_promoted_weights"
    assert a0["isolation"]["rank_tuned"] == 2
    assert a0["rank_before"] == 2 and a0["rank_after"] == 2
    assert backbone.extra_calls[0] == {"rank_at_tune": 2}
    assert backbone.tune_calls[0]["anchor_state"].rank == 2

    # Stage 1 on the promoted v1: grow by isolation_rank, freeze the old rank.
    r1 = runner.run_once()
    a1 = r1["tune_attempts"][0]
    assert a1["status"] == "promoted" and r1["active_after"] == "v2"
    assert backbone.grow_calls == 1 and backbone.grow_seeds == [5 + 31 + 11]
    # lora_B is trained with lr * new_rank/old_rank: the grow lowered the LoRA
    # scale to old_rank/new_rank of its value, the product is 1.
    assert backbone.extra_calls[1] == {
        "frozen_rank": 2, "lora_b_lr_scale": 2.5, "rank_at_tune": 5,
    }
    assert a1["rank_before"] == 2 and a1["rank_after"] == 5 and r1["rank_after"] == 5
    assert a1["isolation"] == {
        "mode": "grow_freeze", "applied": True, "isolation_rank": 3,
        "isolation_max_rank": 8, "frozen_rank": 2, "added_rank": 3,
        "reason": "grown", "rank_tuned": 5,
        "lora_scale_ratio": 0.4, "lr": 1e-3, "lora_b_lr_scale": 2.5,
        "lora_b_lr": 2.5e-3, "effective_step_ratio": 1.0,
    }
    # The anchor is the grown (same-function) snapshot, not the rank-2 one.
    anchor = backbone.tune_calls[1]["anchor_state"]
    assert anchor.rank == 5 and anchor.weight == pytest.approx(1.0)
    # The grown adapter is what was saved and activated.
    saved = FakeBackbone.load_adapter_file(runner.store.adapter_path("v2"))
    assert saved.rank == 5 and saved.weight == pytest.approx(2.0)
    assert FakeBackbone.load_adapter_file(runner.store.adapter_path("v1")).rank == 2
    assert runner.store.read_history()[-1]["tune_attempts"][0]["isolation"]["applied"] is True


def test_runner_grow_mask_trains_only_the_new_block_and_drops_old_pairs(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_mask", old_stage_pairs="drop", isolation_rank=3,
        isolation_max_rank=8, seed=5, replay_pairs=[("qa-p", "qa-c")], distill_weight=0.5,
    )
    runner.general_distill_pairs = [("gen-p", "gen-c")]
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))

    # Stage 0 on the zero v0: a plain tune, no mask (there is one block).
    a0 = runner.run_once()["tune_attempts"][0]
    assert a0["status"] == "promoted" and backbone.grow_calls == 0
    assert a0["isolation"]["mode"] == "grow_mask" and a0["isolation"]["applied"] is False
    assert "train_rank_mask" not in backbone.extra_calls[0]

    # Stage 1: grow 2 -> 5, train components 2..4 with 0..1 masked out.
    r1 = runner.run_once()
    a1 = r1["tune_attempts"][0]
    assert a1["status"] == "promoted" and r1["rank_after"] == 5
    call = backbone.extra_calls[1]
    assert call["train_rank_mask"] == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert call["frozen_rank"] == 2 and call["lora_b_lr_scale"] == 2.5
    assert a1["isolation"]["train_rank_mask"] == {
        "masked": [0, 2], "trained": [2, 5], "train_losses_masked": True,
    }
    # Old-stage pairs are neither replayed nor distilled; QA replay and the
    # general distillation pairs stay.
    assert backbone.tune_calls[1]["retention_examples"] == [("qa-p", "qa-c")]
    assert call["distill_examples"] == [("gen-p", "gen-c")]
    assert a1["old_stage_pairs"]["n_dropped_other_stages"] == 1
    # The KL teacher is the entry adapter under the mask: the base.
    assert a1["distill"]["teacher"] == "base (masked v1)"
    assert a1["isolation"]["train_rank_mask"]["train_losses_masked"] is True

    # A second stage-1 batch: the stage's own earlier pair is not replayed
    # either (its block already learned it; blocks are summed at inference).
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1b", stage=1))
    runner.run_once()
    assert backbone.tune_calls[-1]["retention_examples"] == [("qa-p", "qa-c")]
    assert backbone.extra_calls[-1]["distill_examples"] == [("gen-p", "gen-c")]


def test_runner_grow_mask_fails_closed_and_checks_its_config(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    with pytest.raises(ValueError, match="old_stage_pairs"):
        make_runner(
            tmp_path / "keep", IsolationFakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, stage_isolation="grow_mask",
        )
    with pytest.raises(ValueError, match="allow_grow/allow_prune"):
        make_runner(
            tmp_path / "prune", IsolationFakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, stage_isolation="grow_mask", old_stage_pairs="drop",
            allow_prune=True,
        )
    runner = make_runner(
        tmp_path / "cap", IsolationFakeBackbone(rank=2), gate_tasks_by_stage=gates,
        outcome_fn=outcome, stage_isolation="grow_mask", old_stage_pairs="drop",
        isolation_rank=4, isolation_max_rank=4,
    )
    append_episode(tmp_path / "cap" / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "cap" / "episodes.jsonl", make_episode("stream1", stage=1))
    assert runner.run_once()["promoted"]
    with pytest.raises(ValueError, match="allow_grow/allow_prune"):
        runner.run_once(allow_prune=True)
    # Growing past the cap would need a shared-subspace fallback: refuse, with
    # the active adapter restored.
    with pytest.raises(RuntimeError, match="isolation_max_rank_reached"):
        runner.run_once()
    assert runner.backbone.rank == 2 and runner.backbone.weight == pytest.approx(1.0)


def test_runner_grow_freeze_rejection_restores_old_rank(tmp_path) -> None:
    gates, _ = _two_stage_setup()

    def outcome(bb, task, name):
        if name == "test_new0":
            return bb.weight == pytest.approx(1.0)  # any later tune breaks stage 0
        if name == "test_new1":
            return bb.weight >= 2.0
        return True

    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=2, old_stage_margin=0.0,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    assert runner.run_once()["active_after"] == "v1"

    r1 = runner.run_once()
    assert [a["status"] for a in r1["tune_attempts"]] == ["edit_rejected", "edit_rejected"]
    assert all(a["edit_gate"]["reason"].startswith("old_stage:") for a in r1["tune_attempts"])
    # Each attempt grew from the restored rank-2 adapter and was rolled back.
    assert backbone.grow_calls == 2 and len(set(backbone.grow_seeds)) == 2
    assert [c["rank_at_tune"] for c in backbone.extra_calls[1:]] == [4, 4]
    assert [c["frozen_rank"] for c in backbone.extra_calls[1:]] == [2, 2]
    for a in r1["tune_attempts"]:
        assert a["rank_before"] == 2 and a["rank_after"] == 2
        assert a["isolation"]["applied"] and a["isolation"]["rank_tuned"] == 4
    assert backbone.rank == 2 and backbone.weight == pytest.approx(1.0)
    assert r1["active_after"] == "v1" and r1["rank_after"] == 2
    assert (runner.store.active_info() or {})["active"] == "v1"
    assert not runner.store.adapter_path("v2").exists()

    # A diverged grown tune is rolled back to the old rank as well.
    backbone.diverge = True
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1b", stage=1))
    r2 = runner.run_once()
    assert [a["status"] for a in r2["tune_attempts"]] == ["tune_diverged", "tune_diverged"]
    for a in r2["tune_attempts"]:
        assert a["rank_before"] == 2 and a["rank_after"] == 2
        assert a["isolation"]["applied"] and a["isolation"]["rank_tuned"] == 4
    assert backbone.rank == 2 and backbone.weight == pytest.approx(1.0)


def test_runner_grow_freeze_respects_max_rank_cap(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    logs: list[str] = []
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=4, isolation_max_rank=5,
    )
    runner.log = logs.append
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    runner.run_once()
    # On the zero v0 there is nothing to isolate; that is logged, not silent.
    assert any("grow_freeze" in m and "no_promoted_weights" in m for m in logs)
    r1 = runner.run_once()
    a1 = r1["tune_attempts"][0]
    # 2 + 4 > 5: shared-subspace fallback, recorded and logged; still promotable.
    assert backbone.grow_calls == 0 and backbone.rank == 2
    assert a1["isolation"]["applied"] is False
    assert a1["isolation"]["reason"] == "isolation_max_rank_reached"
    assert a1["isolation"]["frozen_rank"] == 0 and a1["isolation"]["added_rank"] == 0
    assert backbone.extra_calls[1] == {"rank_at_tune": 2}
    assert backbone.tune_calls[1]["anchor_state"].rank == 2
    assert a1["status"] == "promoted" and a1["rank_before"] == 2 and a1["rank_after"] == 2
    assert any(
        "isolation_max_rank_reached" in m and "falling back to shared-subspace tune" in m
        for m in logs
    )

    # A backbone that cannot grow (the base fake caps at rank 4) also falls back.
    capped = FakeBackbone(rank=4)
    runner2 = make_runner(
        tmp_path / "capped", capped, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=2,
    )
    append_episode(tmp_path / "capped" / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "capped" / "episodes.jsonl", make_episode("stream1", stage=1))
    runner2.run_once()
    r = runner2.run_once()
    assert r["tune_attempts"][0]["isolation"]["reason"] == "grow_added_no_rank"
    assert r["tune_attempts"][0]["isolation"]["applied"] is False and capped.rank == 4


def test_runner_distill_pool_is_previously_promoted_pairs(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        replay_pairs=[("qa-p", "qa-c")], distill_weight=0.5, distill_topk=16,
        max_distill_pairs=1,
    )
    logs: list[str] = []
    runner.log = logs.append
    ep0a = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0a", stage=0))
    ep0b = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0b", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))

    r0 = runner.run_once()
    a0 = r0["tune_attempts"][0]
    # Nothing promoted yet: no teacher pool, so no distill kwargs at all.
    assert backbone.extra_calls[0] == {"rank_at_tune": 2}
    assert a0["distill"] == {
        "weight": 0.5, "topk": 16, "positions": "completion", "n_pairs": 0,
        "applied": False, "measured": False, "teacher": "v0",
    }
    assert "isolation" not in a0
    assert any("distillation not applied" in m for m in logs)

    r1 = runner.run_once()
    a1 = r1["tune_attempts"][0]
    extra = backbone.extra_calls[1]
    # Pool = promoted code pairs only (never the QA replay), capped to the newest.
    assert extra["distill_examples"] == [(ep0b.prompt, ep0b.completion + "<eos>")]
    assert extra["distill_weight"] == 0.5 and extra["distill_topk"] == 16
    assert "frozen_rank" not in extra and backbone.grow_calls == 0
    assert "distill_positions" not in extra  # default positions: not passed
    assert a1["distill"] == {
        "weight": 0.5, "topk": 16, "positions": "completion", "n_pairs": 1,
        "applied": True, "measured": True, "teacher": "v1",
    }
    # Hard-target replay is unchanged by distillation.
    assert backbone.tune_calls[1]["retention_examples"] == [
        ("qa-p", "qa-c"),
        (ep0a.prompt, ep0a.completion + "<eos>"),
        (ep0b.prompt, ep0b.completion + "<eos>"),
    ]
    assert a1["status"] == "promoted"

    # Both mechanisms together: the grow happens before tune() caches the
    # teacher, so the distill kwargs ride along with frozen_rank.
    both = IsolationFakeBackbone(rank=2)
    runner2 = make_runner(
        tmp_path / "both", both, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=2, distill_weight=1.0,
    )
    append_episode(tmp_path / "both" / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "both" / "episodes.jsonl", make_episode("stream1", stage=1))
    runner2.run_once()
    runner2.run_once()
    assert both.extra_calls[1]["frozen_rank"] == 2 and both.extra_calls[1]["rank_at_tune"] == 4
    assert len(both.extra_calls[1]["distill_examples"]) == 1
    assert both.extra_calls[1]["distill_topk"] == 64


def test_runner_isolation_lr_compensation_can_be_disabled(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        stage_isolation="grow_freeze", isolation_rank=2, lr=4e-3,
        isolation_lr_compensation=False,
    )
    assert IdleSleepConfig().isolation_lr_compensation is True
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    runner.run_once()
    a1 = runner.run_once()["tune_attempts"][0]
    # No lora_b_lr_scale kwarg; the entry records the halved effective step.
    assert backbone.extra_calls[1] == {"frozen_rank": 2, "rank_at_tune": 4}
    iso = a1["isolation"]
    assert iso["applied"] and iso["lora_scale_ratio"] == 0.5
    assert iso["lr"] == 4e-3 and iso["lora_b_lr_scale"] == 1.0
    assert iso["lora_b_lr"] == 4e-3 and iso["effective_step_ratio"] == 0.5


def test_runner_distill_measure_only_and_positions(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    cfg = IdleSleepConfig()
    assert cfg.distill_measure is False and cfg.distill_positions == "completion"

    # Baseline arm: weight 0 + distill_measure passes the pool with weight 0.
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        distill_measure=True, distill_positions="all", distill_topk=8,
    )
    ep0 = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))
    a0 = runner.run_once()["tune_attempts"][0]
    assert backbone.extra_calls[0] == {"rank_at_tune": 2}
    assert a0["distill"]["applied"] is False and a0["distill"]["measured"] is False
    a1 = runner.run_once()["tune_attempts"][0]
    assert backbone.extra_calls[1] == {
        "distill_examples": [(ep0.prompt, ep0.completion + "<eos>")],
        "distill_weight": 0.0, "distill_topk": 8, "distill_positions": "all",
        "rank_at_tune": 2,
    }
    assert a1["distill"] == {
        "weight": 0.0, "topk": 8, "positions": "all", "n_pairs": 1,
        "applied": False, "measured": True, "teacher": "v1",
    }

    # Without the flag a zero weight records nothing at all.
    plain = IsolationFakeBackbone(rank=2)
    runner2 = make_runner(
        tmp_path / "plain", plain, gate_tasks_by_stage=gates, outcome_fn=outcome,
    )
    append_episode(tmp_path / "plain" / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "plain" / "episodes.jsonl", make_episode("stream1", stage=1))
    runner2.run_once()
    assert "distill" not in runner2.run_once()["tune_attempts"][0]
    assert plain.extra_calls[1] == {"rank_at_tune": 2}

    with pytest.raises(ValueError, match="distill_positions"):
        make_runner(
            tmp_path / "bad", FakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, distill_positions="everything",
        )


def test_runner_evaluate_only_gates_every_attempt_without_promoting(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    backbone = FakeBackbone(rank=2)
    runner = make_runner(
        tmp_path,
        backbone,
        gate_tasks_by_stage={0: [dev0]},
        outcome_fn=lambda bb, task, name: name != "test_new0" or bb.weight >= 1.0,
        tune_attempts=3,
        evaluate_only=True,
        log_gate_rows=True,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    rec = runner.run_once()
    assert [a["status"] for a in rec["tune_attempts"]] == ["would_promote"] * 3
    assert not rec["promoted"] and rec["active_after"] == "v0"
    assert backbone.weight == pytest.approx(0.0)
    assert runner.store.load_promoted_pairs() == []
    assert all("candidate_dev_rows" in a and "active_dev_rows" in a for a in rec["tune_attempts"])
    # Structural steps never promote in diagnostic mode, even when asked for.
    rec2 = runner.run_once(allow_prune=True, allow_grow=True)
    assert runner.store.active_info() is None or runner.store.active_info().get("name", "v0") == "v0"
    assert "prune" not in rec2 or not (rec2.get("prune") or {}).get("status") == "promoted"


def test_runner_general_distill_pairs_join_the_pool_from_the_first_stage(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        distill_weight=0.5, distill_topk=16,
    )
    general = [("general-p0", "general-c0"), ("general-p1", "general-c1")]
    runner.general_distill_pairs = list(general)
    ep0 = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0", stage=0))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1", stage=1))

    a0 = runner.run_once()["tune_attempts"][0]
    # First stage: nothing promoted, so the pool is the general pairs and the
    # teacher is the frozen adapter.
    assert backbone.extra_calls[0]["distill_examples"] == general
    assert backbone.extra_calls[0]["distill_weight"] == 0.5
    assert a0["distill"]["applied"] is True and a0["distill"]["teacher"] == "v0"
    assert a0["distill"]["n_pairs"] == 2
    assert a0["distill"]["n_promoted_pairs"] == 0 and a0["distill"]["n_general_pairs"] == 2

    a1 = runner.run_once()["tune_attempts"][0]
    assert backbone.extra_calls[1]["distill_examples"] == [
        (ep0.prompt, ep0.completion + "<eos>")
    ] + general
    assert a1["distill"]["n_promoted_pairs"] == 1 and a1["distill"]["teacher"] == "v1"


def test_runner_old_stage_pairs_drop_leaves_earlier_stages_out_of_replay_and_distill(tmp_path) -> None:
    gates, outcome = _two_stage_setup()
    general = [("general-p0", "general-c0")]
    qa = [("qa-p", "qa-c")]

    def run(name, **config):
        backbone = IsolationFakeBackbone(rank=2)
        runner = make_runner(
            tmp_path / name, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
            replay_pairs=qa, distill_weight=0.5, **config,
        )
        runner.general_distill_pairs = list(general)
        ep0 = append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream0", stage=0))
        append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream1", stage=1))
        records = [runner.run_once(), runner.run_once()]
        assert [r["promoted"] for r in records] == [True, True]
        return runner, backbone, records, (ep0.prompt, ep0.completion + "<eos>")

    assert IdleSleepConfig().old_stage_pairs == "keep"
    _r, keep_bb, keep_recs, pair0 = run("keep")
    # Default: stage 1 replays and distills the stage-0 promoted pair.
    assert keep_bb.tune_calls[1]["retention_examples"] == qa + [pair0]
    assert keep_bb.extra_calls[1]["distill_examples"] == [pair0] + general
    assert all("old_stage_pairs" not in r["tune_attempts"][0] for r in keep_recs)

    runner, drop_bb, drop_recs, pair0 = run("drop", old_stage_pairs="drop")
    # Stage 0 has nothing earlier; stage 1 keeps QA replay and the general
    # distillation pairs but not the stage-0 code pair.
    assert drop_bb.tune_calls[0]["retention_examples"] == qa
    assert drop_bb.tune_calls[1]["retention_examples"] == qa
    assert drop_bb.extra_calls[1]["distill_examples"] == general
    a1 = drop_recs[1]["tune_attempts"][0]
    assert a1["old_stage_pairs"] == {
        "mode": "drop", "n_promoted": 1, "n_dropped_other_stages": 1, "n_kept": 0,
    }
    assert a1["n_retention_code_pairs"] == 0
    assert a1["distill"]["n_promoted_pairs"] == 0
    # The store still holds every promoted pair (its files are unchanged);
    # which stage promoted which pair lives in the runner's own file.
    assert len(runner.store.load_promoted_pairs()) == 2
    assert json.loads((tmp_path / "drop" / "state" / "promoted_pair_stages.json").read_text()) == [
        {"n": 1, "stage": 0, "start": 0}, {"n": 1, "stage": 1, "start": 1},
    ]
    # Everything else about the attempts is as in keep mode.
    def same(a):
        skip = ("old_stage_pairs", "n_retention_code_pairs", "n_verified_pairs_total",
                "n_retention_pairs_total", "distill", "wall_seconds")
        return {k: v for k, v in a.items() if k not in skip}

    assert [same(r["tune_attempts"][0]) for r in drop_recs] == [
        same(r["tune_attempts"][0]) for r in keep_recs
    ]


def test_runner_old_stage_pairs_drop_keeps_pairs_promoted_within_the_stage(tmp_path) -> None:
    # Stage 1 only; each of two successive tunes adds one passing check.
    dev1 = make_task("dev1", ("test_base1", "test_a1", "test_b1"))
    gates = {1: [dev1]}

    def outcome(bb, task, name):
        if name == "test_a1":
            return bb.weight >= 1.0
        if name == "test_b1":
            return bb.weight >= 2.0
        return True

    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage=gates, outcome_fn=outcome,
        old_stage_pairs="drop",
    )
    # Pairs promoted before stage 1 first tuned (e.g. --init-promoted-pairs).
    runner.store.append_promoted_pairs([("old-p", "old-c")])
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1a", stage=1))
    assert runner.run_once()["promoted"]
    # A second stage-1 batch replays the first stage-1 batch's promoted pair only.
    ep_b = append_episode(tmp_path / "episodes.jsonl", make_episode("stream1b", stage=1))
    del ep_b
    rec = runner.run_once()
    assert rec["promoted"]
    pairs = runner.store.load_promoted_pairs()
    assert len(pairs) == 3 and pairs[0] == ("old-p", "old-c")
    assert pairs[1] != pairs[2]
    assert backbone.tune_calls[0]["retention_examples"] == []
    assert backbone.tune_calls[-1]["retention_examples"] == pairs[1:2]
    assert rec["tune_attempts"][0]["old_stage_pairs"]["n_dropped_other_stages"] == 1

    # A fresh runner on the same state keeps the boundary.
    again = make_runner(
        tmp_path, IsolationFakeBackbone(rank=2), gate_tasks_by_stage=gates,
        outcome_fn=outcome, old_stage_pairs="drop",
    )
    kept, info = again._promoted_pairs(1)
    assert kept == pairs[1:] and info["n_dropped_other_stages"] == 1

    # A damaged stage file stops the tune with a clear message.
    (tmp_path / "state" / "promoted_pair_stages.json").write_text("")
    with pytest.raises(RuntimeError, match="promoted_pair_stages.json"):
        again._promoted_pairs(1)

    with pytest.raises(ValueError, match="old_stage_pairs"):
        make_runner(
            tmp_path / "bad", IsolationFakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, old_stage_pairs="sometimes",
        )


def test_runner_old_stage_pairs_drop_when_an_earlier_stage_is_revisited(tmp_path) -> None:
    # Episodes arrive s0a, s1a, s0b, s1b: stage 0 is tuned again after stage 1.
    dev0 = make_task("dev0", ("test_base0", "test_x1", "test_x3"))
    dev1 = make_task("dev1", ("test_base1", "test_y2", "test_y4"))
    thresholds = {"test_x1": 1.0, "test_x3": 3.0, "test_y2": 2.0, "test_y4": 4.0}

    def outcome(bb, task, name):
        return bb.weight >= thresholds.get(name, 0.0)

    backbone = IsolationFakeBackbone(rank=2)
    runner = make_runner(
        tmp_path, backbone, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, outcome_fn=outcome,
        old_stage_pairs="drop", distill_weight=0.5,
    )
    eps = tmp_path / "episodes.jsonl"
    s0a = append_episode(eps, make_episode("s0a", stage=0))
    s1a = append_episode(eps, make_episode("s1a", stage=1))
    recs = [runner.run_once(), runner.run_once()]
    append_episode(eps, make_episode("s0b", stage=0))
    append_episode(eps, make_episode("s1b", stage=1))
    recs += [runner.run_once(), runner.run_once()]
    assert [r["stage"] for r in recs] == [0, 1, 0, 1]
    assert all(r["promoted"] for r in recs)

    def pair(ep):
        return (ep.prompt, ep.completion + "<eos>")

    replay = [c["retention_examples"] for c in backbone.tune_calls]
    distill = [c.get("distill_examples", []) for c in backbone.extra_calls]
    # Each stage sees only its own earlier pairs, never the other stage's.
    assert replay == [[], [], [pair(s0a)], [pair(s1a)]]
    assert distill == [[], [], [pair(s0a)], [pair(s1a)]]


def test_runner_scores_each_candidate_on_locked_tasks_only_when_given(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))
    gates = {0: [dev0], 1: [dev1]}

    def outcome(bb, task, name):
        if name == "test_new0":
            return bb.weight >= 1.0
        if name == "test_new1":
            return bb.weight >= 2.0
        return True

    def run(name, scorer=None):
        runner = make_runner(
            tmp_path / name, FakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome,
        )
        assert runner.candidate_locked_eval is None
        runner.candidate_locked_eval = scorer
        append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream0", stage=0))
        append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream1", stage=1))
        records = [runner.run_once(), runner.run_once()]
        assert [r["stage"] for r in records] == [0, 1] and all(r["promoted"] for r in records)
        return [r["tune_attempts"][0] for r in records]

    off = run("off")
    assert all("candidate_locked" not in a for a in off)

    calls = []

    def scorer(bb, stage, attempt):
        # Called with the tuned candidate (weight already moved), never the
        # active adapter.
        calls.append((stage, attempt, bb.weight))
        return {"summary": {"passed_checks": int(bb.weight)}, "stage": np.int64(stage)}

    on = run("on", scorer)
    assert calls == [(0, 0, 1.0), (1, 0, 2.0)]
    assert on[0]["candidate_locked"] == {"summary": {"passed_checks": 1}, "stage": 0}
    assert on[1]["candidate_locked"] == {"summary": {"passed_checks": 2}, "stage": 1}
    json.dumps(on)  # recorded as plain JSON

    # Recording it changes nothing else about an attempt.
    def rest(attempt):
        return {k: v for k, v in attempt.items() if k not in ("candidate_locked", "wall_seconds")}

    assert [rest(a) for a in on] == [rest(a) for a in off]

    # A rejected attempt is scored too (the score is taken before the gate).
    rejected_calls = []
    rejected = make_runner(
        tmp_path / "rejected", FakeBackbone(rank=2), gate_tasks_by_stage={0: [dev0]},
        outcome_fn=lambda bb, task, name: name == "test_base0",
    )
    rejected.candidate_locked_eval = (
        lambda bb, stage, attempt: rejected_calls.append((stage, attempt)) or {"n": 0}
    )
    append_episode(tmp_path / "rejected" / "episodes.jsonl", make_episode("stream0", stage=0))
    attempts = rejected.run_once()["tune_attempts"]
    assert [a["status"] for a in attempts] == ["edit_rejected", "edit_rejected"]
    assert rejected_calls == [(0, 0), (0, 1)]
    assert all(a["candidate_locked"] == {"n": 0} for a in attempts)


def test_runner_logs_per_task_dev_checks_only_when_configured(tmp_path) -> None:
    dev0 = make_task("dev0", ("test_base0", "test_new0"))
    devx0 = make_task("devx0", ("test_x_base", "test_x_new", "test_x_never"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))
    gates = {0: [dev0, devx0], 1: [dev1]}

    def outcome(bb, task, name):
        if name in ("test_new0", "test_x_new"):
            return bb.weight >= 1.0
        if name == "test_new1":
            return bb.weight >= 2.0
        return name != "test_x_never"

    def run(name, **config):
        runner = make_runner(
            tmp_path / name, FakeBackbone(rank=2), gate_tasks_by_stage=gates,
            outcome_fn=outcome, **config,
        )
        append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream0", stage=0))
        append_episode(tmp_path / name / "episodes.jsonl", make_episode("stream1", stage=1))
        records = [runner.run_once(), runner.run_once()]
        assert [r["stage"] for r in records] == [0, 1] and all(r["promoted"] for r in records)
        return [r["tune_attempts"][0] for r in records]

    assert IdleSleepConfig().log_dev_task_checks is False
    off = run("off")
    assert all("dev_task_checks" not in a for a in off)

    on = run("on", log_dev_task_checks=True)
    # [passed, total] hidden checks per dev task, for the active adapter and
    # the candidate; a later stage also lists the earlier stages' dev tasks.
    assert on[0]["dev_task_checks"] == {
        "dev0": {"active": [1, 2], "candidate": [2, 2]},
        "devx0": {"active": [1, 3], "candidate": [2, 3]},
    }
    assert on[1]["dev_task_checks"] == {
        "dev0": {"active": [2, 2], "candidate": [2, 2]},
        "devx0": {"active": [2, 3], "candidate": [2, 3]},
        "dev1": {"active": [1, 2], "candidate": [2, 2]},
    }
    # The per-task counts add up to the numbers the edit gate decided on ...
    for attempt, new_ids, old_ids in (
        (on[0], ("dev0", "devx0"), ()),
        (on[1], ("dev1",), ("dev0", "devx0")),
    ):
        checks = attempt["dev_task_checks"]
        stats = attempt["edit_gate"]["stats"]
        for key, ids in (("new_stage", new_ids), ("previous_stages", old_ids)):
            assert stats[key]["current_passed"] == sum(checks[i]["active"][0] for i in ids)
            assert stats[key]["candidate_passed"] == sum(checks[i]["candidate"][0] for i in ids)
            assert stats[key]["n_checks"] == sum(checks[i]["candidate"][1] for i in ids)

    # ... and recording them changes nothing else about an attempt.
    def rest(attempt):
        return {k: v for k, v in attempt.items() if k not in ("dev_task_checks", "wall_seconds")}

    assert [rest(a) for a in on] == [rest(a) for a in off]

    # A rejected attempt carries them too (they are taken before the gate).
    rejected = make_runner(
        tmp_path / "rejected", FakeBackbone(rank=2), gate_tasks_by_stage={0: [dev0]},
        outcome_fn=lambda bb, task, name: name == "test_base0", log_dev_task_checks=True,
    )
    append_episode(tmp_path / "rejected" / "episodes.jsonl", make_episode("stream0", stage=0))
    attempts = rejected.run_once()["tune_attempts"]
    assert [a["status"] for a in attempts] == ["edit_rejected", "edit_rejected"]
    assert all(
        a["dev_task_checks"] == {"dev0": {"active": [1, 2], "candidate": [1, 2]}} for a in attempts
    )
