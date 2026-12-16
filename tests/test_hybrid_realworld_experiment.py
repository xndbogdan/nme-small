"""CPU glue tests for the real-world experiment driver (fake backbone + real pytest)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_realworld import (
    build_realworld_messages,
    hidden_test_names,
    make_realworld_suite,
    tasks_for_stages,
)
from nme.idle_sleep import read_episodes


def _load_driver():
    path = Path(__file__).resolve().parents[1] / "scripts" / "hybrid_realworld_experiment.py"
    spec = importlib.util.spec_from_file_location("hybrid_realworld_experiment", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@dataclass
class FakeState:
    rank: int
    level: int
    step: int = 0
    name: str = "v0"

    def clone(self, *, name: str | None = None) -> "FakeState":
        return FakeState(self.rank, self.level, self.step, self.name if name is None else name)

    def n_params(self) -> int:
        return 100 * int(self.rank)


class FakeRealBackbone:
    """Fake backbone whose greedy outputs depend on adapter level and retries.

    * Train (stream) tasks: attempt 1 returns the buggy slice (fails visible
      pytest), attempt 2 returns the reference slice plus a trailing comment
      (passes visible + hidden, not an exact reference-string match).
    * Dev / probation / locked tasks: return the reference slice iff
      ``level >= task.stage + 1``, else the buggy slice.
    * ``tune`` increments ``level`` by one; grow is function-preserving;
      prune keeps the level.
    """

    def __init__(self, all_tasks, train_ids: set[str], *, rank: int = 2):
        self.all_tasks = list(all_tasks)
        self.train_ids = set(train_ids)
        self._rank = int(rank)
        self.level = 0
        self._step = 0
        self.active_adapter_name = "v0"
        self.adapter_bank = {"v0": FakeState(rank=self._rank, level=0, name="v0")}
        self.tokenizer = SimpleNamespace(eos_token="<eos>")
        self.tune_calls: list[dict] = []
        self.prompt_log: list[list[str]] = []
        self.attempts: dict[str, int] = {}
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

    def vram_report(self, *, reset_peak=False):
        return {"model_peak_gb": 0.0}

    def snapshot_adapter(self, *, name=None, metadata=None):
        return FakeState(self._rank, self.level, self._step, name or self.active_adapter_name)

    def register_adapter(self, name, state=None):
        st = state.clone(name=name) if state is not None else self.snapshot_adapter(name=name)
        self.adapter_bank[name] = st
        return st

    def load_adapter_state(self, state, *, activate_name=None):
        self._rank = int(state.rank)
        self.level = int(state.level)
        self._step = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name, path):
        state = self.adapter_bank[state_or_name] if isinstance(state_or_name, str) else state_or_name
        Path(path).write_text(
            json.dumps({"rank": state.rank, "level": state.level, "step": state.step, "name": state.name})
        )

    @staticmethod
    def load_adapter_file(path):
        d = json.loads(Path(path).read_text())
        return FakeState(int(d["rank"]), int(d["level"]), int(d.get("step", 0)), str(d.get("name", "")))

    def tune(self, task_examples, *, steps=8, lr=1e-3, batch_size=1, retention_examples=None,
             retention_weight=0.2, anchor_state=None, anchor_weight=0.0, weight_decay=0.0,
             grad_clip=1.0, max_length=None, seed=0, **_ignored):
        self.tune_calls.append(
            {
                "task_examples": list(task_examples),
                "retention_examples": list(retention_examples or []),
                "retention_weight": float(retention_weight),
                "anchor_state": anchor_state,
                "anchor_weight": float(anchor_weight),
                "steps": int(steps),
                "seed": int(seed),
            }
        )
        self.level += 1
        self._step += int(steps)
        return {
            "steps": int(steps),
            "n_params": self.n_adapter_params(),
            "task_loss_before": 1.0,
            "task_loss_after": 0.4,
            "retention_loss_before": 0.2,
            "retention_loss_after": 0.22,
            "loss_history": [1.0, 0.4],
            "seconds": 0.01,
            "peak_vram_gb": 0.0,
        }

    def grow_rank(self, k=2, *, seed=None):
        self.grow_calls += 1
        added = max(0, min(int(k), 4 - self._rank))
        self._rank += added
        return added

    def prune_rank(self, k=1, *, min_rank=1):
        self.prune_calls += 1
        if self._rank <= int(min_rank):
            return 0
        dropped = min(int(k), self._rank - int(min_rank))
        self._rank -= dropped
        return dropped

    def _find_task(self, prompt: str):
        matches = [t for t in self.all_tasks if t.buggy_code.strip() in prompt]
        assert len(matches) == 1
        return matches[0]

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **_kw):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompt_log.append(prompts)
        outputs = []
        for prompt in prompts:
            task = self._find_task(prompt)
            if task.task_id in self.train_ids:
                n = self.attempts.get(task.task_id, 0) + 1
                self.attempts[task.task_id] = n
                if n == 1:
                    code = task.buggy_code
                else:
                    code = task.reference_code.rstrip() + "\n# verified model repair\n"
            else:
                code = task.reference_code if self.level >= int(task.stage) + 1 else task.buggy_code
            outputs.append(f"```python\n{code}\n```")
        return outputs


def _fake_retention(backbone, capability_items, replay_pairs, heldout_pairs, *, max_length=512, batch_size=4):
    return {
        "capability_accuracy": 1.0,
        "capability_error": 0.0,
        "capability_correct": 48,
        "capability_total": 48,
        "capability_correct_nll": 0.05,
        "capability_margin": 1.0,
        "capability_by_domain": {"math": {"accuracy": 1.0}},
        "replay_qa_loss": 0.1,
        "legacy_retention_loss": 0.1,
        "heldout_qa_loss": 1.0,
        "trained_on_capability_probe": False,
        "mc_records": [],
    }


def _make_args(tmp_path: Path, stage_limit: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        model_id="fake",
        local_files_only=True,
        target_modules=("q_proj",),
        adapter_rank=2,
        max_rank=4,
        min_rank=1,
        adapter_alpha=8.0,
        max_seq_len=1024,
        max_new_tokens=64,
        batch_size=2,
        stage_limit=stage_limit,
        tune_steps=2,
        tune_attempts=2,
        static_joint_steps=4,
        lr=1e-3,
        weight_decay=0.0,
        replay_weight=0.2,
        anchor_weight=0.01,
        retention_tolerance=0.0625,
        retention_nll_tolerance=0.15,
        edit_margin=0.05,
        old_stage_margin=0.15,
        promotion_margin=0.05,
        bootstrap_samples=200,
        retry_attempts=1,
        max_retrieval_chars=600,
        max_code_replay_episodes=8,
        verifier_timeout=15.0,
        seed=0,
        baselines="frozen,static_joint",
        out=tmp_path / "summary.json",
    )


def test_realworld_driver_end_to_end_with_idle_runner(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    stage_ids = [0, 1]
    suite = make_realworld_suite()
    suite = {split: tasks_for_stages(tasks, stage_ids) for split, tasks in suite.items()}
    all_tasks = [t for tasks in suite.values() for t in tasks]
    train_ids = {t.task_id for t in suite["train"]}
    verifier = RealPytestVerifier(timeout=15.0)
    args = _make_args(tmp_path, stage_limit=2)
    backbone = FakeRealBackbone(all_tasks, train_ids, rank=2)
    v0 = backbone.adapter_bank["v0"]
    retention_ctx = driver._build_retention_ctx(backbone)
    assert len(retention_ctx["replay_pairs"]) == 12
    assert len(retention_ctx["capability_items"]) == 48
    assert len(retention_ctx["heldout_pairs"]) == 12

    # Static joint baseline: all gold stream pairs (4 for two stages), rank 4,
    # 4 steps, no replay/anchor; adapter restored to v0 afterwards.
    sj = driver.run_static_joint(backbone, suite, verifier, args, stage_ids, retention_ctx, v0, tmp_path)
    assert sj["training"]["n_train_pairs"] == 4
    assert sj["training"]["rank"] == 4 and sj["training"]["steps"] == 4
    assert len(sj["rows"]) == 4  # two locked tasks per stage
    assert backbone.active_adapter_name == "v0" and backbone.rank == 2 and backbone.level == 0
    assert (tmp_path / "adapter_static_joint.pt").exists()
    assert len(backbone.tune_calls) == 1
    sj_call = backbone.tune_calls[0]
    assert sj_call["retention_examples"] == [] and sj_call["anchor_state"] is None
    for prompt, completion in sj_call["task_examples"]:
        assert "def " in prompt and completion.endswith("<eos>")

    backbone.tune_calls.clear()
    backbone.prompt_log.clear()
    payload: dict = {}
    out_path = tmp_path / "summary.json"
    result = driver.run_nme_realworld(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, tmp_path, payload, out_path
    )

    # Stream solving: cold start (no gold seeding), attempt 1 fails visible
    # pytest, retry with feedback succeeds; hidden pass only via the repair.
    assert len(result["stage_history"]) == 2
    for idx, entry in enumerate(result["stage_history"]):
        solve = entry["stream_solve"]
        assert solve["n_visible_verified"] == 2
        assert solve["n_retried"] == 2 and solve["mean_attempts"] == pytest.approx(2.0)
        assert solve["n_first_attempt_visible_pass"] == 0
        assert solve["n_exact_reference_match"] == 0
        assert solve["task_pass_rate"] == 1.0
        assert all(r["retrieved_stage"] == (None if idx == 0 else idx - 1) for r in solve["records"])
        assert entry["retrieval_used_from_stage"] == ([] if idx == 0 else list(range(idx)))
    # Stage 0 prompts never contain a prior repair; stage 1 prompts do.
    stage0_prompts = backbone.prompt_log[0]
    assert all("Previously verified repair from an earlier stage" not in p for p in stage0_prompts)
    assert any(
        "Previously verified repair from an earlier stage" in p
        for prompts in backbone.prompt_log
        for p in prompts
    )

    # Sleep cycles: tune + grow at stage 0, tune + prune at stage 1.
    history = result["stage_history"]
    cycle0 = history[0]["sleep_cycles"][0]
    cycle1 = history[1]["sleep_cycles"][0]
    assert cycle0["event"] == "sleep_cycle" and cycle1["event"] == "sleep_cycle"
    assert [a["status"] for a in cycle0["tune_attempts"]] == ["promoted"]
    assert cycle0["grow"]["status"] == "promoted" and cycle0["grow"]["added_rank"] == 2
    assert cycle0["active_before"] == "v0" and cycle0["active_after"] == "v2"
    assert [a["status"] for a in cycle1["tune_attempts"]] == ["promoted"]
    assert cycle1["grow"] is None  # rank already at max_rank
    assert cycle1["prune"]["status"] == "promoted" and cycle1["prune"]["dropped_rank"] == 1
    assert cycle1["active_before"] == "v2" and cycle1["active_after"] == "v4"
    assert cycle1["rank_after"] == 3
    assert result["final_active_adapter"] == "v4" and result["final_rank"] == 3
    assert result["promotions"] == 4 and result["promotion_attempts"] == 4
    assert result["tune_attempts"] == 2 and result["tune_promotions"] == 2
    assert result["grow_attempts"] == 1 and result["grow_promotions"] == 1
    assert result["prune_attempts"] == 1 and result["prune_promotions"] == 1
    assert result["edit_rejections"] == 0 and result["promotion_rollbacks"] == 0
    assert result["verified_solutions_total"] == 4

    # Tune calls: current verified episodes + QA replay + prior promoted code
    # replay, anchored to the active pre-edit adapter.
    assert len(backbone.tune_calls) == 2
    c0, c1 = backbone.tune_calls
    assert len(c0["task_examples"]) == 2 and len(c0["retention_examples"]) == 12
    assert c0["anchor_state"].level == 0 and c0["anchor_weight"] == pytest.approx(0.01)
    assert len(c1["task_examples"]) == 2 and len(c1["retention_examples"]) == 12 + 2
    assert c1["anchor_state"].level == 1  # v2 (grown) kept the level-1 adapter
    assert c0["task_examples"][0][1].endswith("<eos>")

    # Final locked summary: cumulative stage rows and BWT.
    assert result["summary"]["task_pass_rate"] == 1.0
    assert result["summary"]["capability_accuracy"] == 1.0
    assert result["summary"]["capability_correct_nll"] == pytest.approx(0.05)
    assert sorted(result["stage_rows"]) == ["0", "1"]
    assert [len(result["stage_rows"][k]) for k in ("0", "1")] == [2, 4]
    bwt = result["backward_transfer"]
    assert bwt["mean_bwt"]["pass"] == pytest.approx(0.0)
    assert bwt["stages"]["0"]["tasks"] == 2

    # Episodes + adapter store on disk.
    episodes = read_episodes(tmp_path / "sleep_episodes.jsonl")
    assert len(episodes) == 4 and all(e.verified for e in episodes)
    assert len({e.task_id for e in episodes}) == 4
    assert all(e.diff.startswith("--- a/") for e in episodes)
    assert all(e.stage in (0, 1) for e in episodes)
    active = json.loads((tmp_path / "idle_sleep_state" / "active.json").read_text())
    assert active["active"] == "v4" and active["generation"] == 4
    for name in ("v0", "v1", "v2", "v3", "v4"):
        assert (tmp_path / "idle_sleep_state" / "adapters" / f"{name}.pt").exists()
    assert (tmp_path / "adapter_nme_realworld_final.pt").exists()
    sleep_history = (tmp_path / "idle_sleep_state" / "sleep_history.jsonl").read_text().splitlines()
    assert len(sleep_history) == 2
    saved = json.loads(out_path.read_text())
    assert saved["nme"]["final_active_adapter"] == "v4"
    assert len(saved["nme"]["stage_history"]) == 2


def test_backward_transfer_and_paired_compare_math() -> None:
    driver = _load_driver()
    tasks = [SimpleNamespace(task_id="a1", hidden_tests="def test_x():\n    pass\n"), SimpleNamespace(task_id="b1", hidden_tests="def test_y():\n    pass\n\ndef test_z():\n    pass\n")]
    row_a_good = {"task_id": "a1", "passed": True, "score": 1.0, "tests_passed": 1, "tests_total": 1, "outcomes": [["test_x", True]]}
    row_a_bad = {"task_id": "a1", "passed": False, "score": 0.0, "tests_passed": 0, "tests_total": 1, "outcomes": [["test_x", False]]}
    row_b_good = {"task_id": "b1", "passed": True, "score": 1.0, "tests_passed": 2, "tests_total": 2, "outcomes": [["test_y", True], ["test_z", True]]}
    row_b_half = {"task_id": "b1", "passed": False, "score": 0.5, "tests_passed": 1, "tests_total": 2, "outcomes": [["test_y", True], ["test_z", False]]}
    tasks_by_stage = {0: [tasks[0]], 1: [tasks[1]]}
    stage_rows = {
        0: [row_a_bad],
        1: [row_a_good, row_b_half],
    }
    bwt = driver.backward_transfer_metrics(stage_rows, tasks_by_stage)
    assert bwt["stages"]["0"]["after_learning"]["pass"] == 0.0
    assert bwt["stages"]["0"]["final"]["pass"] == 1.0
    assert bwt["stages"]["0"]["bwt"]["pass"] == pytest.approx(1.0)
    assert bwt["mean_bwt"]["pass"] == pytest.approx(1.0)
    assert bwt["mean_bwt"]["checks"] == pytest.approx(1.0)
    assert bwt["mean_forgetting"]["pass"] == pytest.approx(0.0)

    frozen_rows = [row_a_bad, {**row_b_half, "passed": False, "tests_passed": 0, "score": 0.0, "outcomes": [["test_y", False], ["test_z", False]]}]
    nme_rows = [row_a_good, row_b_good]
    comp = driver._paired_compare(frozen_rows, nme_rows, tasks, "frozen", "nme", n_boot=200, seed=1)
    assert comp["n_checks"] == 3
    assert comp["mean_delta"] == pytest.approx(1.0)
    assert comp["ci_low"] == pytest.approx(1.0) and comp["ci_high"] == pytest.approx(1.0)
    assert comp["comparison"] == "nme - frozen"
