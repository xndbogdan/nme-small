"""CPU end-to-end glue test for the repo-API adaptation experiment driver."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import make_repo_api_suite, tasks_for_stages
from nme.idle_sleep import read_episodes


def _load_driver():
    path = Path(__file__).resolve().parents[1] / "scripts" / "repo_api_experiment.py"
    spec = importlib.util.spec_from_file_location("repo_api_experiment", path)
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


class FakeBackbone:
    """Train tasks: attempt 1 returns buggy code, attempt >=2 the reference.
    Dev/probation/locked tasks pass iff level >= stage+1 (so frozen fails all)."""

    def __init__(self, suite_tasks, train_ids: set[str], *, rank: int = 4):
        self.tasks = list(suite_tasks)
        self.train_ids = set(train_ids)
        self._rank = int(rank)
        self.level = 0
        self._step = 0
        self.active_adapter_name = "v0"
        self.adapter_bank = {"v0": FakeState(rank=self._rank, level=0, name="v0")}
        self.tokenizer = SimpleNamespace(eos_token="<eos>")
        self.tune_calls: list[dict] = []
        self.attempts: dict[str, int] = {}
        self.prompts: list[str] = []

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
        Path(path).write_text(json.dumps({"rank": state.rank, "level": state.level, "step": state.step, "name": state.name}))

    @staticmethod
    def load_adapter_file(path):
        d = json.loads(Path(path).read_text())
        return FakeState(int(d["rank"]), int(d["level"]), int(d.get("step", 0)), str(d.get("name", "")))

    def tune(self, task_examples, *, steps=8, lr=1e-3, batch_size=1, retention_examples=None,
             retention_weight=0.2, anchor_state=None, anchor_weight=0.0, weight_decay=0.0,
             grad_clip=1.0, max_length=None, score_batch_size=2, seed=0, **_ignored):
        self.tune_calls.append(
            {
                "task_examples": list(task_examples),
                "retention_examples": list(retention_examples or []),
                "anchor_state": anchor_state,
                "steps": int(steps),
                "score_batch_size": int(score_batch_size),
            }
        )
        self.level += 1
        self._step += int(steps)
        return {
            "steps": int(steps), "n_params": self.n_adapter_params(),
            "task_loss_before": 0.5, "task_loss_after": 0.1,
            "retention_loss_before": 0.2, "retention_loss_after": 0.2,
            "loss_history": [0.5, 0.1], "seconds": 0.01, "peak_vram_gb": 0.0,
        }

    def _find_task(self, prompt: str):
        matches = [t for t in self.tasks if f"Required function: {t.function_name}\n" in prompt]
        assert len(matches) == 1, (len(matches), prompt[:200])
        return matches[0]

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **_kw):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.extend(str(p) for p in prompts)
        outputs = []
        for prompt in prompts:
            task = self._find_task(prompt)
            if task.task_id in self.train_ids:
                n = self.attempts.get(task.task_id, 0) + 1
                self.attempts[task.task_id] = n
                code = task.buggy_code if n == 1 else task.reference_code
            else:
                code = task.reference_code if self.level >= int(task.stage) + 1 else task.buggy_code
            outputs.append(f"```python\n{code}\n```")
        return outputs


def _fake_retention(backbone, capability_items, replay_pairs, heldout_pairs, *, max_length=512, batch_size=4):
    return {
        "capability_accuracy": 1.0, "capability_error": 0.0, "capability_correct": 48,
        "capability_total": 48, "capability_correct_nll": 0.05, "capability_margin": 1.0,
        "capability_by_domain": {"math": {"accuracy": 1.0}}, "replay_qa_loss": 0.1,
        "legacy_retention_loss": 0.1, "heldout_qa_loss": 1.0,
        "trained_on_capability_probe": False, "mc_records": [],
    }


def test_repo_api_driver_end_to_end_with_fake_backbone(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    stage_ids = [0, 1]
    all_tasks = [t for tasks in suite.values() for t in tasks]
    train_ids = {t.task_id for t in suite["train"]}
    verifier = RealPytestVerifier(timeout=20.0)
    args = SimpleNamespace(
        model_id="fake", local_files_only=True, target_modules=("q_proj",),
        adapter_rank=4, max_rank=4, min_rank=1, adapter_alpha=8.0,
        max_seq_len=3072, max_new_tokens=64, batch_size=2, tune_steps=16, tune_attempts=2,
        lr=1e-3, weight_decay=0.0, replay_weight=0.2, anchor_weight=0.01,
        retention_tolerance=0.0625, retention_nll_tolerance=0.15, edit_margin=0.05,
        old_stage_margin=0.15, promotion_margin=0.05, bootstrap_samples=200,
        retry_attempts=1, max_code_replay_episodes=8, verifier_timeout=20.0, seed=0,
        out=tmp_path / "summary.json",
    )
    backbone = FakeBackbone(all_tasks, train_ids, rank=4)
    v0 = backbone.adapter_bank["v0"]
    retention_ctx = driver._build_retention_ctx(backbone)
    assert len(retention_ctx["replay_pairs"]) == 12
    payload: dict = {}
    out_path = tmp_path / "summary.json"

    backbone.load_adapter_state(v0, activate_name="v0")
    frozen = driver._evaluate_locked(backbone, tasks_for_stages(suite["locked"], stage_ids), verifier, args, retention_ctx)
    assert frozen["summary"]["task_pass_rate"] == 0.0
    assert frozen["summary"]["passed_checks"] == 0 and frozen["summary"]["total_checks"] == 24
    payload["frozen_locked"] = frozen

    result = driver.run_nme(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, tmp_path, payload, out_path
    )
    assert len(result["stage_history"]) == 2
    for idx, entry in enumerate(result["stage_history"]):
        solve = entry["stream_solve"]
        assert solve["n_visible_verified"] == 4 and solve["n_retried"] == 4
        assert solve["mean_attempts"] == pytest.approx(2.0)
        assert solve["task_pass_rate"] == 1.0
        cycle = entry["sleep_cycles"][0]
        assert cycle["event"] == "sleep_cycle"
        assert [a["status"] for a in cycle["tune_attempts"]] == ["promoted"]
        assert cycle["active_before"] == ("v0" if idx == 0 else "v1")
        assert cycle["active_after"] == ("v1" if idx == 0 else "v2")
        # strict new-stage dev gate + promotion gate accepted
        attempt = cycle["tune_attempts"][0]
        assert attempt["edit_gate"]["accepted"] and attempt["promotion"]["accepted"]
        assert attempt["edit_gate"]["stats"]["new_stage"]["current_passed"] == 0
        assert attempt["edit_gate"]["stats"]["new_stage"]["candidate_passed"] == 8
    # tune calls: 4 task pairs per stage; stage 1 replay includes stage 0 promoted code pairs + 12 QA
    assert len(backbone.tune_calls) == 2
    c0, c1 = backbone.tune_calls
    assert len(c0["task_examples"]) == 4 and len(c0["retention_examples"]) == 12
    assert len(c1["task_examples"]) == 4 and len(c1["retention_examples"]) == 12 + 4
    assert c0["score_batch_size"] == 1 and c0["anchor_state"].level == 0
    assert c1["anchor_state"].level == 1

    assert result["final_active_adapter"] == "v2" and result["final_rank"] == 4
    assert result["promotions"] == 2 and result["promotion_attempts"] == 2
    assert result["edit_rejections"] == 0 and result["promotion_rollbacks"] == 0
    assert result["verified_solutions_total"] == 8
    assert result["summary"]["task_pass_rate"] == 1.0
    assert result["summary"]["passed_checks"] == 24
    assert sorted(result["stage_rows"]) == ["0", "1"]
    assert [len(result["stage_rows"][k]) for k in ("0", "1")] == [3, 6]
    bwt = result["backward_transfer"]
    assert bwt["mean_bwt"]["pass"] == pytest.approx(0.0)

    episodes = read_episodes(tmp_path / "sleep_episodes.jsonl")
    assert len(episodes) == 8 and all(e.verified for e in episodes)
    assert sorted({e.stage for e in episodes}) == [0, 1]
    assert all(e.diff.startswith("--- a/") for e in episodes)
    # Context distillation: wake prompts included the API source + visible tests,
    # while every logged sleep episode strips both (same context as dev/locked).
    wake_prompts = [p for p in backbone.prompts if "Visible tests (these currently fail)" in p]
    assert len(wake_prompts) == 16  # 4 train tasks x 2 attempts x 2 stages
    assert all("Repository API you must use" in p for p in wake_prompts)
    assert all("Repository API you must use" not in e.prompt for e in episodes)
    assert all("Visible tests" not in e.prompt for e in episodes)
    assert all("class SleepEpisode" not in e.prompt and "class AdapterStore" not in e.prompt for e in episodes)
    assert all(e.metadata.get("context_distilled") is True for e in episodes)
    # Tune pairs are the sleep prompts (no API source), not the wake prompts.
    tune_prompts = [p for p, _c in c0["task_examples"]]
    assert all("Repository API you must use" not in p for p in tune_prompts)
    active = json.loads((tmp_path / "idle_sleep_state" / "active.json").read_text())
    assert active["active"] == "v2" and active["generation"] == 2
    for name in ("v0", "v1", "v2"):
        assert (tmp_path / "idle_sleep_state" / "adapters" / f"{name}.pt").exists()
    assert (tmp_path / "adapter_nme_repo_api_final.pt").exists()
    saved = json.loads(out_path.read_text())
    assert saved["nme"]["final_active_adapter"] == "v2"
    assert saved["frozen_locked"]["summary"]["task_pass_rate"] == 0.0
