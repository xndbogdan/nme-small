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
        assert "practice" not in entry  # practice tasks are opt-in
        assert "tune_steps" not in entry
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
    assert "practice_episodes_total" not in result
    assert not any("practice exercise" in p for p in backbone.prompts)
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


def test_repo_api_driver_isolation_and_distill_flags_reach_runner_config(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    suite = make_repo_api_suite()
    base = dict(
        tune_steps=16, tune_attempts=2, lr=1e-3, weight_decay=0.0, replay_weight=0.2,
        anchor_weight=0.01, retention_tolerance=0.0625, retention_nll_tolerance=0.15,
        edit_margin=0.05, old_stage_margin=0.15, promotion_margin=0.05,
        bootstrap_samples=200, max_seq_len=3072, max_new_tokens=64, batch_size=2, seed=0,
        max_code_replay_episodes=8, max_rank=4, min_rank=1,
    )

    def build(name, **extra):
        return driver._build_runner(
            SimpleNamespace(rank=4), SimpleNamespace(**base, **extra),
            state_dir=tmp_path / name / "state", episodes_path=tmp_path / name / "ep.jsonl",
            suite=suite, verifier=None, retention_ctx={"replay_pairs": []}, stage_ids=[0, 1],
        ).config

    # Hand-built namespaces without the new attributes stay on the default path.
    cfg = build("default")
    assert cfg.stage_isolation == "none" and cfg.distill_weight == 0.0
    assert (cfg.isolation_rank, cfg.isolation_max_rank) == (4, 16)
    assert (cfg.distill_topk, cfg.max_distill_pairs) == (64, 32)
    assert cfg.isolation_lr_compensation is True and cfg.distill_measure is False
    assert cfg.distill_positions == "completion"
    assert cfg.old_stage_pairs == "keep"

    cfg = build(
        "opt_in", stage_isolation="grow_freeze", isolation_rank=2, isolation_max_rank=8,
        distill_weight=1.5, distill_topk=32, max_distill_pairs=4,
        isolation_lr_compensation=False, distill_measure=True, distill_positions="all",
        old_stage_pairs="drop",
    )
    assert cfg.old_stage_pairs == "drop"
    assert cfg.isolation_lr_compensation is False and cfg.distill_measure is True
    assert cfg.distill_positions == "all"
    assert cfg.stage_isolation == "grow_freeze"
    assert (cfg.isolation_rank, cfg.isolation_max_rank) == (2, 8)
    assert cfg.distill_weight == 1.5 and cfg.distill_topk == 32 and cfg.max_distill_pairs == 4

    # The CLI parses the flags (stop right after parsing, before any model load).
    seen = {}

    class _Stop(Exception):
        pass

    def fake_suite():
        raise _Stop

    import argparse

    real_parse = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        seen["args"] = real_parse(self, *a, **k)
        return seen["args"]

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    monkeypatch.setattr(driver, "make_repo_api_suite", fake_suite)
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(tmp_path / "cli" / "summary.json"),
         "--stage-isolation", "grow_freeze", "--isolation-rank", "2",
         "--distill-weight", "0.75", "--distill-topk", "48",
         "--distill-measure", "--distill-positions", "prompt",
         "--no-isolation-lr-compensation", "--start-stage", "1",
         "--old-stage-pairs", "drop"],
    )
    with pytest.raises(_Stop):
        driver.main()
    args = seen["args"]
    assert args.stage_isolation == "grow_freeze" and args.isolation_rank == 2
    assert args.distill_weight == 0.75 and args.distill_topk == 48
    assert args.isolation_max_rank == 16 and args.max_distill_pairs == 32
    assert args.distill_measure is True and args.distill_positions == "prompt"
    assert args.isolation_lr_compensation is False and args.start_stage == 1
    assert args.init_adapter is None and args.init_promoted_pairs is None
    assert args.old_stage_pairs == "drop"
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "cli2" / "s.json")])
    with pytest.raises(_Stop):
        driver.main()
    assert seen["args"].stage_isolation == "none" and seen["args"].distill_weight == 0.0
    assert seen["args"].distill_measure is False and seen["args"].start_stage == 0
    assert seen["args"].isolation_lr_compensation is True
    assert seen["args"].distill_positions == "completion"
    assert driver._old_stage_pairs(seen["args"]) == "keep"
    assert driver._old_stage_pairs(SimpleNamespace(stage_isolation="grow_mask")) == "drop"
    assert driver._old_stage_pairs(SimpleNamespace(stage_isolation="grow_freeze")) == "keep"
    assert driver._old_stage_pairs(SimpleNamespace(stage_isolation="route")) == "drop"
    # grow_mask and route cannot keep old-stage pairs; route cannot start
    # from an --init-adapter (its blocks would have no stage).
    init_file = tmp_path / "init.pt"
    init_file.write_bytes(b"")
    for bad in (
        ["--stage-isolation", "grow_mask", "--old-stage-pairs", "keep"],
        ["--stage-isolation", "route", "--old-stage-pairs", "keep"],
        ["--stage-isolation", "route", "--init-adapter", str(init_file)],
    ):
        monkeypatch.setattr(
            "sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "cli4" / "s.json"), *bad],
        )
        with pytest.raises(SystemExit):
            driver.main()
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(tmp_path / "cli5" / "s.json"), "--stage-isolation", "route"],
    )
    with pytest.raises(_Stop):
        driver.main()
    assert driver._old_stage_pairs(seen["args"]) == "drop"
    # Inconsistent / missing init files are rejected before anything loads.
    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text("")
    for bad in (
        ["--init-promoted-pairs", str(pairs_file)],
        ["--init-adapter", str(tmp_path / "missing.pt")],
        ["--start-stage", "2"],
    ):
        monkeypatch.setattr(
            "sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "cli3" / "s.json"), *bad]
        )
        with pytest.raises(SystemExit):
            driver.main()
    # ...and records them in payload["config"].
    source = Path(driver.__file__).read_text()
    for key in ("stage_isolation", "isolation_rank", "distill_weight", "distill_topk",
                "isolation_lr_compensation", "distill_measure", "distill_positions",
                "init_adapter", "init_promoted_pairs", "init_summary", "start_stage",
                "old_stage_pairs"):
        assert f'"{key}": ' in source


class GrowableFakeBackbone(FakeBackbone):
    """Adds ``grow_rank`` and records the opt-in tune kwargs."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.extra_calls: list[dict] = []

    def grow_rank(self, k: int = 2, *, seed=None) -> int:
        self._rank += int(k)
        return int(k)

    def tune(self, task_examples, **kw):
        self.extra_calls.append(
            {k: kw[k] for k in ("frozen_rank", "lora_b_lr_scale", "distill_examples",
                                "distill_weight", "distill_positions") if k in kw}
        )
        return super().tune(task_examples, **kw)


def _driver_args(tmp_path, **extra) -> SimpleNamespace:
    return SimpleNamespace(
        model_id="fake", local_files_only=True, target_modules=("q_proj",),
        adapter_rank=4, max_rank=4, min_rank=1, adapter_alpha=8.0,
        max_seq_len=3072, max_new_tokens=64, batch_size=2, tune_steps=16, tune_attempts=2,
        lr=1e-3, weight_decay=0.0, replay_weight=0.2, anchor_weight=0.01,
        retention_tolerance=0.0625, retention_nll_tolerance=0.15, edit_margin=0.05,
        old_stage_margin=0.15, promotion_margin=0.05, bootstrap_samples=200,
        retry_attempts=1, max_code_replay_episodes=8, verifier_timeout=20.0, seed=0,
        out=tmp_path / "summary.json", **extra,
    )


def test_repo_api_driver_starts_stage_1_from_saved_stage_0_adapter(tmp_path, monkeypatch, capsys) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    stage_ids = [0, 1]
    all_tasks = [t for tasks in suite.values() for t in tasks]
    train_ids = {t.task_id for t in suite["train"]}
    verifier = RealPytestVerifier(timeout=20.0)

    def run(out_dir, **extra):
        out_dir.mkdir()
        backbone = GrowableFakeBackbone(all_tasks, train_ids, rank=4)
        v0 = backbone.adapter_bank["v0"]
        ctx = driver._build_retention_ctx(backbone)
        payload: dict = {}
        result = driver.run_nme(
            backbone, suite, verifier, _driver_args(out_dir, **extra), stage_ids, ctx, v0,
            out_dir, payload, out_dir / "summary.json",
        )
        return backbone, result, payload

    # Source run: default arguments, promotes v1 (stage 0) then v2 (stage 1).
    src_bb, src, src_payload = run(tmp_path / "src")
    assert src["final_active_adapter"] == "v2"
    assert "init" not in src and "mechanisms" not in src and "mechanisms" not in src_payload
    assert src_bb.extra_calls == [{}, {}]
    state = tmp_path / "src" / "idle_sleep_state"
    stage0_pairs = tmp_path / "stage0_pairs.jsonl"
    lines = (state / "promoted_replay.jsonl").read_text().splitlines()
    assert len(lines) == 8
    stage0_pairs.write_text("\n".join(lines[:4]) + "\n")
    capsys.readouterr()

    # Stage 1 only, from the saved v1 and its promoted pairs, both mechanisms on.
    bb, res, payload = run(
        tmp_path / "arm",
        init_adapter=state / "adapters" / "v1.pt", init_promoted_pairs=stage0_pairs,
        init_summary=tmp_path / "src" / "summary.json", start_stage=1,
        stage_isolation="grow_freeze", isolation_rank=4, isolation_max_rank=16,
        distill_weight=0.5, distill_positions="all",
    )
    assert [e["stage"] for e in res["stage_history"]] == [1]
    (cycle,) = res["stage_history"][0]["sleep_cycles"]
    assert cycle["stage"] == 1 and cycle["active_before"] == "v1" and cycle["active_after"] == "v2"
    (attempt,) = cycle["tune_attempts"]
    assert attempt["status"] == "promoted"
    assert attempt["rank_before"] == 4 and attempt["rank_after"] == 8
    assert attempt["isolation"]["applied"] and attempt["isolation"]["lora_b_lr_scale"] == 2.0
    assert attempt["distill"]["applied"] and attempt["distill"]["n_pairs"] == 4
    # One tune, on the stage-1 pairs, replaying QA + the 4 seeded stage-0 pairs.
    (call,) = bb.tune_calls
    assert len(call["task_examples"]) == 4 and len(call["retention_examples"]) == 12 + 4
    assert call["anchor_state"].level == 1 and call["anchor_state"].rank == 8
    (extra,) = bb.extra_calls
    assert extra["frozen_rank"] == 4 and extra["lora_b_lr_scale"] == 2.0
    assert extra["distill_weight"] == 0.5 and extra["distill_positions"] == "all"
    assert [list(p) for p in extra["distill_examples"]] == [
        [json.loads(line)["prompt"], json.loads(line)["completion"]] for line in lines[:4]
    ]
    # Stage-1 wake prompts match the full run's (retrieval example rebuilt from
    # the source summary), and no stage-0 stream task was solved again.
    def wake(backbone, stage):
        """First-attempt wake prompt per stream task (retries embed pytest output)."""
        first: dict[str, str] = {}
        for task in tasks_for_stages(suite["train"], [stage]):
            for p in backbone.prompts:
                if (
                    "Visible tests (these currently fail)" in p
                    and f"Required function: {task.function_name}\n" in p
                ):
                    first[task.task_id] = p
                    break
        return first

    assert wake(bb, 1) == wake(src_bb, 1) and len(wake(bb, 1)) == 4
    assert wake(bb, 0) == {}
    episodes = read_episodes(tmp_path / "arm" / "sleep_episodes.jsonl")
    assert len(episodes) == 4 and {e.stage for e in episodes} == {1}

    # --stream-from: the same arm with the stream pinned to the source run's
    # records generates no wake prompt and trains on the source's exact pairs.
    capsys.readouterr()
    pin_bb, pin, _ = run(
        tmp_path / "pinned",
        init_adapter=state / "adapters" / "v1.pt", init_promoted_pairs=stage0_pairs,
        init_summary=tmp_path / "src" / "summary.json", start_stage=1,
        stream_from=tmp_path / "src" / "summary.json",
    )
    assert "pinned from" in capsys.readouterr().out
    assert not any("Visible tests (these currently fail)" in p for p in pin_bb.prompts)
    src_solve = src["stage_history"][1]["stream_solve"]
    pin_solve = pin["stage_history"][0]["stream_solve"]
    assert pin_solve["pinned_from"] == str(tmp_path / "src" / "summary.json")
    assert src_solve["pinned_from"] is None
    assert [r["code"] for r in pin_solve["records"]] == [r["code"] for r in src_solve["records"]]
    pinned_eps = read_episodes(tmp_path / "pinned" / "sleep_episodes.jsonl")
    assert [(e.task_id, e.completion) for e in pinned_eps] == [
        (e.task_id, e.completion) for e in episodes
    ]
    # A source without records for the stage is an error, not a silent re-solve.
    empty = tmp_path / "empty_summary.json"
    empty.write_text(json.dumps({"nme": {"stage_history": []}}))
    with pytest.raises(ValueError, match="no stream records for stage 1"):
        run(
            tmp_path / "pinned_missing",
            init_adapter=state / "adapters" / "v1.pt", init_promoted_pairs=stage0_pairs,
            init_summary=tmp_path / "src" / "summary.json", start_stage=1, stream_from=empty,
        )

    # --stop-after-stage 0: only stage 0 is solved, tuned and evaluated.
    stop_bb, stop, _ = run(tmp_path / "stop", stop_after_stage=0)
    assert [e["stage"] for e in stop["stage_history"]] == [0]
    assert stop["final_active_adapter"] == "v1" and sorted(stop["stage_rows"]) == ["0"]
    assert len(stop_bb.tune_calls) == 1
    assert {e.stage for e in read_episodes(tmp_path / "stop" / "sleep_episodes.jsonl")} == {0}

    init = res["init"]
    assert init["active"] == "v1" and init["n_promoted_pairs"] == 4 and init["rank"] == 4
    assert init["start_stage"] == 1 and init["skipped_stages"] == [0]
    assert init["retrieval_example_stages"] == [0]
    # v1 solves stage 0 locked before the stage-1 tune, and still does after.
    assert init["locked_before"]["summary"]["task_pass_rate"] == 1.0
    assert sorted(res["stage_rows"]) == ["0", "1"]
    assert res["backward_transfer"]["mean_bwt"]["pass"] == pytest.approx(0.0)
    assert res["summary"]["passed_checks"] == 24 and res["final_rank"] == 8
    assert res["mechanisms"] == payload["mechanisms"] == {
        "isolation_requested": True, "isolation_applied_any": True,
        "isolation_attempts_applied": 1, "distill_requested": True,
        "distill_applied_any": True, "distill_measured_any": True,
    }
    active = json.loads((tmp_path / "arm" / "idle_sleep_state" / "active.json").read_text())
    assert active["active"] == "v2" and active["generation"] == 2
    saved = json.loads((tmp_path / "arm" / "summary.json").read_text())
    assert saved["nme"]["init"]["adapter"].endswith("v1.pt")
    assert saved["mechanisms"]["isolation_applied_any"] is True
    assert "WARNING" not in capsys.readouterr().out

    # Same flags from the zero v0 (nothing promoted): the mechanisms never
    # act, which is flagged at the top of the summary and printed loudly.
    bb0, res0, payload0 = run(
        tmp_path / "noop", start_stage=1, stage_isolation="grow_freeze",
        distill_weight=0.5, distill_measure=True,
    )
    out = capsys.readouterr().out
    assert "WARNING: --stage-isolation grow_freeze never applied" in out
    assert "no_promoted_weights" in out
    assert "WARNING: --distill-weight 0.5 never applied" in out
    assert "WARNING: --distill-measure recorded nothing" in out
    assert "WARNING: no retrieval example for skipped stage(s) [0]" in out
    assert payload0["mechanisms"] == {
        "isolation_requested": True, "isolation_applied_any": False,
        "isolation_attempts_applied": 0, "distill_requested": True,
        "distill_applied_any": False, "distill_measured_any": False,
    }
    assert res0["init"]["adapter"] is None and res0["init"]["active"] == "v0"
    assert bb0.rank == 4 and all(c == {} for c in bb0.extra_calls)
    # Without --init-summary the stage-1 solves lack the stage-0 style example.
    assert wake(bb0, 1) != wake(bb, 1) and len(wake(bb0, 1)) == 4

    with pytest.raises(ValueError, match="needs --init-adapter"):
        run(tmp_path / "bad", init_promoted_pairs=stage0_pairs)
    with pytest.raises(ValueError, match="out of range"):
        run(tmp_path / "bad2", start_stage=2)


# ---------------------------------------------------------------------------
# --practice-tasks hook
# ---------------------------------------------------------------------------
_ADD_EPISODE = (
    "from nme.idle_sleep import SleepEpisode, append_episode\n"
    "from solution import {fn}\n\n\n"
    "def _add(path, eid, **extra):\n"
    "    append_episode(path, SleepEpisode(episode_id=eid, task_id='t', stage=0, prompt='P',\n"
    "        completion='C', diff='', verifier_pass=True, **extra))\n\n\n"
)
_PRACTICE_CANNED = {
    "SleepEpisode.task_id": (
        "task_ids_in_log",
        "Return the task_id of every episode in the episode log, in file order.",
        "from nme.idle_sleep import read_episodes\n\n\n"
        "def task_ids_in_log(episodes_path):\n"
        "    return [ep.task_id for ep in read_episodes(episodes_path)]\n",
        _ADD_EPISODE.format(fn="task_ids_in_log")
        + "def test_empty(tmp_path):\n"
        "    assert task_ids_in_log(tmp_path / 'missing.jsonl') == []\n\n\n"
        "def test_ids(tmp_path):\n"
        "    path = tmp_path / 'episodes.jsonl'\n"
        "    _add(path, 'e1')\n"
        "    _add(path, 'e2')\n"
        "    assert task_ids_in_log(path) == ['t', 't']\n",
    ),
    "SleepEpisode.prompt": (
        "longest_prompt",
        "Return the longest prompt stored in the episode log ('' for an empty log; first wins on ties).",
        "from nme.idle_sleep import read_episodes\n\n\n"
        "def longest_prompt(episodes_path):\n"
        "    best = ''\n"
        "    for ep in read_episodes(episodes_path):\n"
        "        if len(ep.prompt) > len(best):\n"
        "            best = ep.prompt\n"
        "    return best\n",
        _ADD_EPISODE.format(fn="longest_prompt")
        + "def test_empty(tmp_path):\n"
        "    assert longest_prompt(tmp_path / 'missing.jsonl') == ''\n\n\n"
        "def test_prompt(tmp_path):\n"
        "    path = tmp_path / 'episodes.jsonl'\n"
        "    _add(path, 'e1')\n"
        "    assert longest_prompt(path) == 'P'\n",
    ),
    "AdapterStore.adapter_path": (
        "adapter_file_names",
        "Return the file name of the adapter file the AdapterStore at state_dir uses for each given adapter name.",
        "from nme.idle_sleep import AdapterStore\n\n\n"
        "def adapter_file_names(state_dir, names):\n"
        "    store = AdapterStore(state_dir)\n"
        "    return [store.adapter_path(str(name)).name for name in names]\n",
        "from solution import adapter_file_names\n\n\n"
        "def test_empty(tmp_path):\n"
        "    assert adapter_file_names(tmp_path, []) == []\n\n\n"
        "def test_names(tmp_path):\n"
        "    assert adapter_file_names(tmp_path, ['v0', 'v12']) == ['v0.pt', 'v12.pt']\n",
    ),
}


class PracticeFakeBackbone(FakeBackbone):
    """FakeBackbone that also answers practice-exercise requests with canned replies."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.practice_prompts: list[str] = []
        self.practice_calls: list[dict] = []
        self.score_calls: list[int] = []

    def score_examples(self, examples, *, batch_size=2, max_length=None):
        self.score_calls.append(len(list(examples)))
        return {"loss": 0.01 * len(list(examples)), "tokens": 1.0, "perplexity": 1.0}

    def generate(self, prompts, **kw):
        from nme.practice_tasks import PRACTICE_PROMPT_MARKER, format_practice_exercise

        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        if not all(PRACTICE_PROMPT_MARKER in p for p in plist):
            assert not any(PRACTICE_PROMPT_MARKER in p for p in plist)
            return super().generate(prompts, **kw)
        self.practice_prompts.extend(plist)
        self.practice_calls.append({"level": self.level, "active": self.active_adapter_name, **kw})
        out = []
        for p in plist:
            member = p.split("Target API member: ", 1)[1].split("\n", 1)[0]
            canned = _PRACTICE_CANNED.get(member)
            out.append(format_practice_exercise(*canned) if canned else "no idea, sorry")
        return out


def _run_practice_driver(tmp_path, monkeypatch, **extra):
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
        retry_attempts=1, max_code_replay_episodes=32, verifier_timeout=20.0, seed=3,
        out=tmp_path / "summary.json",
        **extra,
    )
    backbone = PracticeFakeBackbone(all_tasks, train_ids, rank=4)
    v0 = backbone.adapter_bank["v0"]
    retention_ctx = driver._build_retention_ctx(backbone)
    payload: dict = {}
    out_path = tmp_path / "summary.json"
    backbone.load_adapter_state(v0, activate_name="v0")
    result = driver.run_nme(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, tmp_path, payload, out_path
    )
    return driver, args, suite, backbone, result, out_path


def test_repo_api_driver_practice_tasks_hook(tmp_path, monkeypatch) -> None:
    driver, args, suite, backbone, result, out_path = _run_practice_driver(
        tmp_path, monkeypatch,
        practice_tasks=2, practice_temperature=0.6, practice_attempts_per_member=1,
    )
    assert driver._practice_config(args) == {
        "practice_tasks": 2, "practice_temperature": 0.6, "practice_attempts_per_member": 1,
        "practice_max_new_tokens": 1400, "practice_leak_threshold": 0.9,
        "practice_max_samples": 6, "practice_max_seconds": 900.0, "practice_members": [],
        "practice_member_order": "least_used", "practice_scale_steps": False,
        "practice_exclude_from_replay": False,
    }
    defaults = driver._practice_config(SimpleNamespace())
    assert defaults["practice_tasks"] == 0 and defaults["practice_temperature"] == 0.8
    assert defaults["practice_attempts_per_member"] == 2 and defaults["practice_max_samples"] == 0
    assert driver._practice_config(SimpleNamespace(practice_tasks=4, practice_max_samples=5,
                                                   practice_members=" a.b, c ,"))[
        "practice_members"] == ["a.b", "c"]
    assert driver._tune_steps_by_stage(SimpleNamespace()) == []
    assert driver._tune_steps_by_stage(SimpleNamespace(tune_steps_by_stage="20, 24")) == [20, 24]
    h0, h1 = result["stage_history"]
    p0, p1 = h0["practice"], h1["practice"]
    assert p0["n_accepted"] == 2 and p0["requested"] == 2 and p0["n_candidates"] == 2
    # least-used first: the stream completions never READ task_id / prompt
    # (log_verified_repair only passes them as SleepEpisode(...) keywords)
    assert p0["members_covered"] == ["SleepEpisode.task_id", "SleepEpisode.prompt"]
    assert p0["outcomes"]["accepted"] == 2 and len(p0["episode_ids"]) == 2
    assert p0["stopped_by"] == "max_tasks"
    assert p0["member_usage"]["SleepEpisode.task_id"] == {"kind": "field", "seen": 0, "practice": 1}
    assert p0["member_usage"]["read_episodes"] == {"kind": "function", "seen": 3, "practice": 2}
    # stage 1: one canned exercise, every other reply is malformed; sampling
    # stops at the default cap of 3 candidates per requested task
    assert p1["n_accepted"] == 1 and p1["members_covered"] == ["AdapterStore.adapter_path"]
    assert p1["n_candidates"] == 6 and p1["outcomes"]["parse_error"] == 5
    assert p1["stopped_by"] == "max_samples" and p1["config"]["max_samples"] == 6
    assert len(p1["episode_ids"]) == 1
    assert "tune_steps" not in h0 and "tune_steps" not in h1  # steps not scaled by default
    assert result["practice_episodes_total"] == 3
    assert result["verified_solutions_total"] == 8  # stream-only count unchanged
    for entry in (h0, h1):
        assert entry["stream_solve"]["n_visible_verified"] == 4
        assert not set(entry["practice"]["episode_ids"]) & set(entry["stream_solve"]["verified_episode_ids"])

    # practice generation is wake-time: sampled with the active adapter, API in the prompt
    assert backbone.practice_calls[0]["active"] == "v0" and backbone.practice_calls[0]["level"] == 0
    assert backbone.practice_calls[-1]["active"] == "v1" and backbone.practice_calls[-1]["level"] == 1
    assert all(c["do_sample"] is True and c["temperature"] == 0.6 for c in backbone.practice_calls)
    assert all(c["max_new_tokens"] == 1400 and c["batch_size"] == 2 for c in backbone.practice_calls)
    assert backbone.practice_calls[0]["seed"] == 3 + 1000
    assert "class SleepEpisode" in backbone.practice_prompts[0]
    assert "class AdapterStore" in backbone.practice_prompts[-1]
    heldout = [t for split in ("dev", "probation", "locked") for t in suite[split]]
    for prompt in backbone.practice_prompts:
        for task in heldout:
            assert task.function_name not in prompt

    # practice episodes are tuned together with the stream episodes of their stage
    for entry, n_practice in ((h0, 2), (h1, 1)):
        cycle = entry["sleep_cycles"][0]
        assert cycle["n_episodes"] == 4 + n_practice
        assert set(entry["practice"]["episode_ids"]) <= set(cycle["episode_ids"])
        assert set(entry["stream_solve"]["verified_episode_ids"]) <= set(cycle["episode_ids"])
        assert [a["status"] for a in cycle["tune_attempts"]] == ["promoted"]
        # task loss after tuning is reported separately for stream and practice pairs
        by_source = cycle["tune_attempts"][0]["train"]["task_loss_after_by_source"]
        assert by_source == {
            "repo_api_stream": {"n_pairs": 4, "loss": pytest.approx(0.04)},
            "practice": {"n_pairs": n_practice, "loss": pytest.approx(0.01 * n_practice)},
        }
        assert "n_pairs_added_to_code_replay" not in cycle["tune_attempts"][0]
    assert backbone.score_calls == [4, 2, 4, 1]
    assert len(backbone.tune_calls) == 2
    c0, c1 = backbone.tune_calls
    assert len(c0["task_examples"]) == 6 and len(c1["task_examples"]) == 5
    assert c0["steps"] == 16 and c1["steps"] == 16
    # promoted practice pairs join the code replay of the next stage
    assert len(c0["retention_examples"]) == 12 and len(c1["retention_examples"]) == 12 + 6
    practice_pairs = [
        (p, c) for p, c in c0["task_examples"]
        if "Required function: task_ids_in_log\n" in p or "Required function: longest_prompt\n" in p
    ]
    assert len(practice_pairs) == 2
    for prompt, completion in practice_pairs:
        assert "Repository API you must use" not in prompt and "class SleepEpisode" not in prompt
        assert "Function to implement:" in prompt and "NotImplementedError" in prompt
        assert "from nme.idle_sleep import read_episodes\n\n\ndef " in prompt
        assert "(episodes_path):\n    raise NotImplementedError(" in prompt
        assert "def test_" not in prompt
        assert completion.startswith("```python\nfrom nme.idle_sleep import read_episodes")
        assert completion.endswith("```<eos>")

    episodes = read_episodes(tmp_path / "sleep_episodes.jsonl")
    assert len(episodes) == 11 and all(e.verified for e in episodes)
    practice_eps = [e for e in episodes if e.source == "practice"]
    assert [e.stage for e in practice_eps] == [0, 0, 1]
    assert [e.metadata["member"] for e in practice_eps] == [
        "SleepEpisode.task_id", "SleepEpisode.prompt", "AdapterStore.adapter_path",
    ]
    assert all(0.0 <= e.metadata["max_heldout_test_pass_fraction"] < 1.0 for e in practice_eps)
    assert all(e.task_id.startswith("practice_") for e in practice_eps)
    assert all(0.0 <= e.metadata["max_heldout_similarity"] < 0.9 for e in practice_eps)
    assert all(e.verifier_tests_passed == e.verifier_tests_total == 2 for e in practice_eps)
    assert sum(1 for e in episodes if e.source == "repo_api_stream") == 8
    assert result["final_active_adapter"] == "v2" and result["promotions"] == 2
    saved = json.loads(out_path.read_text())
    assert saved["nme"]["stage_history"][0]["practice"]["n_accepted"] == 2
    assert saved["nme"]["practice_episodes_total"] == 3


def test_repo_api_driver_practice_scaled_steps_members_and_replay_exclusion(tmp_path, monkeypatch) -> None:
    driver, args, suite, backbone, result, out_path = _run_practice_driver(
        tmp_path, monkeypatch,
        practice_tasks=2, practice_attempts_per_member=1, practice_max_samples=2,
        practice_members="AdapterStore.adapter_path,SleepEpisode.prompt,Nope.missing",
        practice_scale_steps=True, practice_exclude_from_replay=True,
    )
    h0, h1 = result["stage_history"]
    # explicit members, filtered per stage
    assert h0["practice"]["members"] == ["SleepEpisode.prompt"]
    assert h1["practice"]["members"] == ["AdapterStore.adapter_path"]
    assert h0["practice"]["config"]["member_order"] == "explicit"
    assert h0["practice"]["n_accepted"] == 1 and h1["practice"]["n_accepted"] == 1
    assert h0["practice"]["stopped_by"] == "attempts_exhausted"
    # steps per pair stay constant: 16 * (4 stream + 1 practice) / 4 stream = 20
    assert h0["tune_steps"] == 20 and h1["tune_steps"] == 20
    c0, c1 = backbone.tune_calls
    assert c0["steps"] == 20 and c1["steps"] == 20
    assert len(c0["task_examples"]) == 5 and len(c1["task_examples"]) == 5
    # practice pairs are tuned on but stay out of the next stage's code replay
    assert len(c1["retention_examples"]) == 12 + 4
    assert not any("Required function: longest_prompt\n" in p for p, _c in c1["retention_examples"])
    attempt0 = h0["sleep_cycles"][0]["tune_attempts"][0]
    assert attempt0["status"] == "promoted" and attempt0["n_pairs_added_to_code_replay"] == 4
    assert result["promotions"] == 2 and result["practice_episodes_total"] == 2

    assert driver._stage_tune_steps(
        args, 0, n_stream_pairs=3, n_practice_pairs=8, n_stream_tasks=4) == 59  # ceil(16*11/3)
    assert driver._stage_tune_steps(
        args, 0, n_stream_pairs=3, n_practice_pairs=0, n_stream_tasks=4) is None
    assert driver._stage_tune_steps(
        args, 0, n_stream_pairs=0, n_practice_pairs=2, n_stream_tasks=4) == 8
    plain = SimpleNamespace(tune_steps=16)
    assert driver._stage_tune_steps(
        plain, 1, n_stream_pairs=3, n_practice_pairs=8, n_stream_tasks=4) is None
    by_stage = SimpleNamespace(tune_steps=16, tune_steps_by_stage="20,24", practice_scale_steps=True)
    assert driver._stage_tune_steps(
        by_stage, 1, n_stream_pairs=3, n_practice_pairs=8, n_stream_tasks=4) == 24
    with pytest.raises(ValueError):
        driver._stage_tune_steps(by_stage, 2, n_stream_pairs=3, n_practice_pairs=0, n_stream_tasks=4)


# ---------------------------------------------------------------------------
# --extended-dev
# ---------------------------------------------------------------------------
def test_repo_api_driver_extended_dev_gate_tasks_and_config(tmp_path, monkeypatch) -> None:
    import argparse
    import dataclasses

    from nme.hybrid_repo_api import make_repo_api_extra_dev

    driver = _load_driver()
    suite = make_repo_api_suite()
    extra_ids = [t.task_id for t in make_repo_api_extra_dev()[0]]
    assert len(extra_ids) == 4 and all(i.startswith("devx_episode_log_") for i in extra_ids)
    suite_dev = {s: [t.task_id for t in tasks_for_stages(suite["dev"], [s])] for s in (0, 1)}

    def build(name, **extra):
        return driver._build_runner(
            SimpleNamespace(rank=4), _driver_args(tmp_path / name, **extra),
            state_dir=tmp_path / name / "state", episodes_path=tmp_path / name / "ep.jsonl",
            suite=suite, verifier=None, retention_ctx={"replay_pairs": []}, stage_ids=[0, 1],
        )

    def gate_ids(runner):
        return {s: [t.task_id for t in tasks] for s, tasks in runner.gate_tasks_by_stage.items()}

    def config(runner):
        cfg = dataclasses.asdict(runner.config)
        return {k: v for k, v in cfg.items()
                if k not in ("state_dir", "episodes_path", "log_dev_task_checks")}

    # Without the flag (a hand-built namespace has no such attribute): the suite dev tasks.
    plain = build("plain")
    assert gate_ids(plain) == suite_dev
    assert [len(plain.gate_tasks_by_stage[s]) for s in (0, 1)] == [2, 2]
    assert plain.config.log_dev_task_checks is False
    assert gate_ids(build("off", extended_dev=False)) == suite_dev

    # With it: stage 0 gains the four extra tasks after its own, stage 1 none.
    extended = build("extended", extended_dev=True)
    assert [len(extended.gate_tasks_by_stage[s]) for s in (0, 1)] == [6, 2]
    assert gate_ids(extended) == {0: suite_dev[0] + extra_ids, 1: suite_dev[1]}
    assert extended.config.log_dev_task_checks is True
    assert extended.probation_tasks_by_stage == plain.probation_tasks_by_stage
    assert config(extended) == config(plain)

    assert driver._extended_dev_config(SimpleNamespace()) == {
        "extended_dev": False, "extended_dev_task_ids": [],
    }
    assert driver._extended_dev_config(SimpleNamespace(extended_dev=True)) == {
        "extended_dev": True, "extended_dev_task_ids": extra_ids,
    }
    assert "**extended_dev," in Path(driver.__file__).read_text()  # recorded in payload["config"]

    # Practice exercises are kept away from the extra dev tasks exactly when
    # those tasks gate: they join the leak guard's held-out list.
    seen_heldout = {}

    def fake_generate(backbone, stage, verifier, *, heldout_tasks, **_kw):
        seen_heldout["ids"] = [t.task_id for t in heldout_tasks]
        return [], {}

    monkeypatch.setattr(driver, "generate_practice_tasks", fake_generate)
    heldout_ids = [t.task_id for split in ("dev", "probation", "locked") for t in suite[split]]
    for flags, expected in (({}, heldout_ids), ({"extended_dev": True}, heldout_ids + extra_ids)):
        driver._generate_practice_episodes(
            None, suite, None, _driver_args(tmp_path, practice_tasks=1, **flags), 0,
            tmp_path / "episodes.jsonl", [],
        )
        assert seen_heldout["ids"] == expected

    # The CLI flag is off by default (stop right after parsing, before any model load).
    seen = {}

    class _Stop(Exception):
        pass

    def fake_suite():
        raise _Stop

    real_parse = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        seen["args"] = real_parse(self, *a, **k)
        return seen["args"]

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    monkeypatch.setattr(driver, "make_repo_api_suite", fake_suite)
    for argv, expected in (([], False), (["--extended-dev"], True)):
        monkeypatch.setattr(
            "sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "cli" / "s.json"), *argv]
        )
        with pytest.raises(_Stop):
            driver.main()
        assert seen["args"].extended_dev is expected


class GradedDevBackbone(FakeBackbone):
    """Stage A as the real model sees it: the frozen level already solves
    ``verified_fraction``, and the tuned level over-copies ``verifier_pass``
    on one of the extra dev tasks."""

    wrappers: list = []

    def generate(self, prompts, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        outputs = super().generate(plist, **kw)
        for i, prompt in enumerate(plist):
            task = self._find_task(prompt)
            if task.function_name == "verified_fraction":
                outputs[i] = f"```python\n{task.reference_code}\n```"
            elif task.function_name == "task_ids_with_unverified" and self.level >= 1:
                wrong = task.reference_code.replace("not ep.verified", "not ep.verifier_pass")
                outputs[i] = f"```python\n{wrong}\n```"
        return outputs


def test_repo_api_driver_main_with_extended_dev_end_to_end(tmp_path, monkeypatch, capsys) -> None:
    from nme.hybrid_repo_api import make_repo_api_extra_dev, suite_fingerprint

    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    extra = make_repo_api_extra_dev()[0]
    extra_ids = [t.task_id for t in extra]
    all_tasks = [t for tasks in suite.values() for t in tasks] + extra
    backbone = GradedDevBackbone(all_tasks, {t.task_id for t in suite["train"]}, rank=4)
    monkeypatch.setattr(driver.HybridLlmBackbone, "load", staticmethod(lambda cfg: backbone))
    out = tmp_path / "run" / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(out), "--extended-dev", "--stop-after-stage", "0",
         "--bootstrap-samples", "200", "--max-new-tokens", "64", "--tune-steps", "16",
         "--verifier-timeout", "20"],
    )
    driver.main()
    printed = capsys.readouterr().out
    assert (
        "extended dev: +4 extra stage-A dev tasks in the edit/promotion gate "
        "(locked tasks unchanged)"
    ) in printed

    saved = json.loads(out.read_text())
    assert saved["config"]["extended_dev"] is True
    assert saved["config"]["extended_dev_task_ids"] == extra_ids
    # The suite, the training pairs and the locked evaluation are untouched.
    assert saved["suite"] == suite_fingerprint(suite)
    assert saved["frozen_locked"]["summary"]["n_tasks"] == 6
    assert [r["task_id"] for r in saved["frozen_locked"]["rows"]] == [t.task_id for t in suite["locked"]]
    assert [r["task_id"] for r in saved["nme"]["rows"]] == [
        t.task_id for t in tasks_for_stages(suite["locked"], [0])
    ]
    (tune_call,) = backbone.tune_calls
    assert len(tune_call["task_examples"]) == 4
    extra_names = [f"Required function: {t.function_name}\n" for t in extra]
    assert not any(name in p for p, _c in tune_call["task_examples"] for name in extra_names)

    # The stage-A gate ran on 6 dev tasks (24 checks) and got a graded result.
    (cycle,) = saved["nme"]["sleep_history"]
    (attempt,) = cycle["tune_attempts"]
    assert attempt["status"] == "promoted" and attempt["dev_tasks_seen"] == 6
    new = attempt["edit_gate"]["stats"]["new_stage"]
    assert (new["n_tasks"], new["n_checks"]) == (6, 24)
    assert (new["current_passed"], new["candidate_passed"]) == (4, 23)
    assert attempt["promotion"]["stats"]["n"] == 28  # 24 dev + 4 probation checks
    dev0, dev1 = (t.task_id for t in tasks_for_stages(suite["dev"], [0]))
    assert attempt["dev_task_checks"] == {
        dev0: {"active": [4, 4], "candidate": [4, 4]},
        dev1: {"active": [0, 4], "candidate": [4, 4]},
        extra_ids[0]: {"active": [0, 4], "candidate": [4, 4]},
        extra_ids[1]: {"active": [0, 4], "candidate": [4, 4]},
        extra_ids[2]: {"active": [0, 4], "candidate": [4, 4]},
        extra_ids[3]: {"active": [0, 4], "candidate": [3, 4]},
    }

    # The seed report recovers the two-task dev counts from the same summary.
    spec = importlib.util.spec_from_file_location(
        "repo_api_seed_report", Path(driver.__file__).with_name("repo_api_seed_report.py")
    )
    report = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(report)
    (row,) = report.run_row(out)["attempts"]
    assert (row["new_dev_before"], row["new_dev_after"], row["new_dev_total"]) == (4, 23, 24)
    assert (row["core_new_dev_before"], row["core_new_dev_after"], row["core_new_dev_total"]) == (4, 8, 8)



def test_repo_api_driver_practice_stages_limits_practice_to_named_stages(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    assert driver._practice_stages(SimpleNamespace()) is None
    assert driver._practice_stages(SimpleNamespace(practice_stages="")) is None
    assert driver._practice_stages(SimpleNamespace(practice_stages="1, 0,1")) == [0, 1]
    for bad in ("a", "2", "-1", "0,x"):
        with pytest.raises(ValueError, match="practice-stages"):
            driver._practice_stages(SimpleNamespace(practice_stages=bad))
    on = SimpleNamespace(practice_tasks=2, practice_stages="0")
    assert driver._practice_enabled(on, 0) and not driver._practice_enabled(on, 1)
    # no flag: every stage; practice off: no stage, whatever the flag says
    assert all(driver._practice_enabled(SimpleNamespace(practice_tasks=2), s) for s in (0, 1))
    assert not driver._practice_enabled(SimpleNamespace(practice_tasks=0, practice_stages="0"), 0)

    driver, args, suite, backbone, result, out_path = _run_practice_driver(
        tmp_path, monkeypatch,
        practice_tasks=2, practice_temperature=0.6, practice_attempts_per_member=1,
        practice_stages="0",
    )
    h0, h1 = result["stage_history"]
    assert h0["practice"]["n_accepted"] == 2 and "practice" not in h1
    assert result["practice_episodes_total"] == 2
    # stage 1 sampled nothing and tuned on its stream episodes only
    assert all(c["level"] == 0 for c in backbone.practice_calls)
    assert h0["sleep_cycles"][0]["n_episodes"] == 6 and h1["sleep_cycles"][0]["n_episodes"] == 4
    assert set(h1["sleep_cycles"][0]["episode_ids"]) == set(h1["stream_solve"]["verified_episode_ids"])


def test_repo_api_driver_practice_flag_checks() -> None:
    driver = _load_driver()
    ok = SimpleNamespace(practice_tasks=6, practice_mode="variation", practice_stages="0")
    driver._check_practice_flags(ok, [0, 1])
    driver._check_practice_flags(ok, [0])
    driver._check_practice_flags(SimpleNamespace(), [0, 1])  # practice off, no flags
    driver._check_practice_flags(SimpleNamespace(practice_tasks=0, practice_mode="member"), [0, 1])
    for bad, match in (
        (SimpleNamespace(practice_tasks=0, practice_mode="variation"), "practice-mode variation"),
        (SimpleNamespace(practice_tasks=0, practice_stages="0"), "practice-stages"),
        (SimpleNamespace(practice_tasks=0, practice_no_train=True), "practice-no-train"),
    ):
        with pytest.raises(ValueError, match=match):
            driver._check_practice_flags(bad, [0, 1])
    with pytest.raises(ValueError, match="names no stage"):
        driver._check_practice_flags(SimpleNamespace(practice_tasks=6, practice_stages="1"), [0])
    assert driver._practice_no_train(SimpleNamespace()) is False


def test_repo_api_driver_practice_variation_mode_in_the_stage_loop(tmp_path, monkeypatch) -> None:
    driver, args, suite, backbone, result, out_path = _run_practice_driver(
        tmp_path, monkeypatch,
        practice_tasks=2, practice_temperature=0.6, practice_attempts_per_member=1,
        practice_mode="variation", practice_stages="0",
    )
    h0, h1 = result["stage_history"]
    p0 = h0["practice"]
    assert p0["config"]["mode"] == "variation" and p0["trained"] is True
    assert p0["config"]["format_example_task_id"] is None
    # every visible-verified stream task of stage 0 is offered as a solved example
    verified = [r["task_id"] for r in h0["stream_solve"]["records"] if r["visible_passed"]]
    assert p0["config"]["solved_example_task_ids"] == verified and verified
    assert backbone.practice_prompts and all(
        "VARIATION" in p and "Solved exercise" in p for p in backbone.practice_prompts
    )
    assert p0["n_accepted"] == 2 and "practice" not in h1
    assert h0["sleep_cycles"][0]["n_episodes"] == 4 + 2


def test_repo_api_driver_practice_no_train_generates_but_does_not_tune(tmp_path, monkeypatch) -> None:
    driver, args, suite, backbone, result, out_path = _run_practice_driver(
        tmp_path, monkeypatch,
        practice_tasks=2, practice_temperature=0.6, practice_attempts_per_member=1,
        practice_stages="0", practice_no_train=True,
    )
    h0, h1 = result["stage_history"]
    p0 = h0["practice"]
    assert p0["n_accepted"] == 2 and len(p0["accepted"]) == 2
    assert p0["trained"] is False and p0["episode_ids"] == []
    assert result["practice_episodes_total"] == 0
    cycle = h0["sleep_cycles"][0]
    assert cycle["n_episodes"] == 4
    assert set(cycle["episode_ids"]) == set(h0["stream_solve"]["verified_episode_ids"])


def test_repo_api_driver_variation_mode_skips_a_stage_without_solved_examples(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    real_solve = driver.solve_repo_api_tasks

    def solve_failing_stage0(backbone, tasks, *a, **kw):
        records, gen_s, peak = real_solve(backbone, tasks, *a, **kw)
        if tasks and int(tasks[0].stage) == 0:
            for rec in records:
                rec["visible_passed"] = False
        return records, gen_s, peak

    monkeypatch.setattr(driver, "solve_repo_api_tasks", solve_failing_stage0)
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    all_tasks = [t for tasks in suite.values() for t in tasks]
    args = SimpleNamespace(
        model_id="fake", local_files_only=True, target_modules=("q_proj",),
        adapter_rank=4, max_rank=4, min_rank=1, adapter_alpha=8.0,
        max_seq_len=3072, max_new_tokens=64, batch_size=2, tune_steps=16, tune_attempts=1,
        lr=1e-3, weight_decay=0.0, replay_weight=0.2, anchor_weight=0.01,
        retention_tolerance=0.0625, retention_nll_tolerance=0.15, edit_margin=0.05,
        old_stage_margin=0.15, promotion_margin=0.05, bootstrap_samples=200,
        retry_attempts=1, max_code_replay_episodes=32, verifier_timeout=20.0, seed=3,
        out=tmp_path / "summary.json", practice_tasks=2, practice_mode="variation",
        practice_stages="0", stop_after_stage=0,
    )
    backbone = PracticeFakeBackbone(all_tasks, {t.task_id for t in suite["train"]}, rank=4)
    v0 = backbone.adapter_bank["v0"]
    backbone.load_adapter_state(v0, activate_name="v0")
    result = driver.run_nme(
        backbone, suite, RealPytestVerifier(timeout=20.0), args, [0, 1],
        driver._build_retention_ctx(backbone), v0, tmp_path, {}, tmp_path / "summary.json",
    )
    (h0,) = result["stage_history"]
    assert "practice" not in h0 and backbone.practice_prompts == []
    assert h0["practice_skipped"].startswith("variation mode")


def test_repo_api_driver_practice_variation_mode_passes_solved_stream_examples(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    suite = make_repo_api_suite()
    assert driver._practice_mode(SimpleNamespace()) == "member"
    assert driver._practice_mode(SimpleNamespace(practice_mode="variation")) == "variation"
    with pytest.raises(ValueError, match="practice-mode"):
        driver._practice_mode(SimpleNamespace(practice_mode="nope"))

    calls: list[dict] = []

    def fake_generate(backbone, stage, verifier, **kw):
        calls.append(kw)
        return [], {"n_accepted": 0}

    monkeypatch.setattr(driver, "generate_practice_tasks", fake_generate)
    train0 = [t for t in suite["train"] if t.stage == 0]
    solved = [(train0[0], "code_a"), (train0[2], "code_b")]
    for mode, expected in (("member", []), ("variation", solved)):
        args = SimpleNamespace(practice_tasks=2, seed=0, batch_size=2, practice_mode=mode)
        report = driver._generate_practice_episodes(
            None, suite, None, args, 0, tmp_path / f"{mode}.jsonl", ["code_a", "code_b"],
            solved_examples=solved,
        )
        assert report["episode_ids"] == [] and calls[-1]["solved_examples"] == expected
        assert calls[-1]["seen_solutions"] == ["code_a", "code_b"]


def test_repo_api_driver_log_candidate_locked_scores_every_tuned_candidate(tmp_path, monkeypatch, capsys) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    all_tasks = [t for tasks in suite.values() for t in tasks]
    train_ids = {t.task_id for t in suite["train"]}

    def run(name, *flags):
        backbone = FakeBackbone(all_tasks, train_ids, rank=4)
        backbone.wrappers = []  # main() prints the wrapper count
        monkeypatch.setattr(driver.HybridLlmBackbone, "load", staticmethod(lambda cfg: backbone))
        out = tmp_path / name / "summary.json"
        monkeypatch.setattr(
            "sys.argv",
            ["repo_api_experiment.py", "--out", str(out), "--bootstrap-samples", "200",
             "--max-new-tokens", "64", "--tune-steps", "16", "--verifier-timeout", "20", *flags],
        )
        driver.main()
        return json.loads(out.read_text())

    off = run("off")
    assert off["config"]["log_candidate_locked"] is False
    off_attempts = [
        a for c in off["nme"]["sleep_history"] if c.get("event") == "sleep_cycle"
        for a in c["tune_attempts"]
    ]
    assert off_attempts and all("candidate_locked" not in a for a in off_attempts)

    on = run("on", "--log-candidate-locked", "--save-candidate-adapters")
    assert on["config"]["log_candidate_locked"] is True
    assert on["config"]["save_candidate_adapters"] is True
    assert off["config"]["save_candidate_adapters"] is False
    cycles = [c for c in on["nme"]["sleep_history"] if c.get("event") == "sleep_cycle"]
    assert [c["stage"] for c in cycles] == [0, 1]
    for cycle in cycles:
        (attempt,) = cycle["tune_attempts"]
        assert attempt["status"] == "promoted"
        block = attempt["candidate_locked"]
        stage = int(cycle["stage"])
        # The locked tasks of this stage and every earlier stage, scored with
        # the candidate (FakeBackbone level = stage + 1 solves all of them).
        want = [t.task_id for t in tasks_for_stages(suite["locked"], list(range(stage + 1)))]
        assert [r["task_id"] for r in block["rows"]] == want
        assert all(r["tests_passed"] == r["tests_total"] > 0 for r in block["rows"])
        assert block["summary"]["passed_checks"] == block["summary"]["total_checks"]
        assert set(block["rows"][0]) == {
            "task_id", "stage", "tests_passed", "tests_total", "outcomes", "code"
        }
        # The saved file is the scored candidate (level = stage + 1).
        saved = Path(block["adapter_path"])
        assert saved == tmp_path / "on" / "candidate_adapters" / f"s{stage}_t0.pt"
        assert json.loads(saved.read_text())["level"] == stage + 1
    # A re-run into the same out dir starts without the old candidate files.
    stale = tmp_path / "on" / "candidate_adapters" / "s9_t9.pt"
    stale.write_text("stale")
    run("on", "--log-candidate-locked")
    assert not (tmp_path / "on" / "candidate_adapters").exists()
    # The last promoted candidate is the final adapter: same locked rows.
    final = {r["task_id"]: r["tests_passed"] for r in on["nme"]["rows"]}
    last = {r["task_id"]: r["tests_passed"] for r in cycles[-1]["tune_attempts"][0]["candidate_locked"]["rows"]}
    assert final == last
    # Everything the gates and the final evaluation saw is unchanged.
    def scores(summary):
        return {k: v for k, v in summary.items() if not k.endswith("_seconds")}

    assert scores(on["nme"]["summary"]) == scores(off["nme"]["summary"])
    assert [a["status"] for a in off_attempts] == ["promoted", "promoted"]

    # The seed report shows per-stage candidate locked checks.
    spec = importlib.util.spec_from_file_location(
        "repo_api_seed_report", Path(driver.__file__).with_name("repo_api_seed_report.py")
    )
    report = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(report)
    rows = report.run_row(tmp_path / "on" / "summary.json")["attempts"]
    assert [r["candidate_locked"] for r in rows] == [
        {"0": [12, 12]}, {"0": [12, 12], "1": [12, 12]}
    ]
    assert [r.get("candidate_locked") for r in report.run_row(tmp_path / "off" / "summary.json")["attempts"]] == [None, None]


def test_repo_api_driver_save_candidate_adapters_needs_log_candidate_locked(tmp_path, monkeypatch, capsys) -> None:
    driver = _load_driver()
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(tmp_path / "s.json"), "--save-candidate-adapters"],
    )
    with pytest.raises(SystemExit):
        driver.main()
    assert "--save-candidate-adapters needs --log-candidate-locked" in capsys.readouterr().err


def test_routing_report_counts_routes_by_split_and_true_stage() -> None:
    from nme.adapter_routing import GENERAL, LexicalStageRouter
    from nme.hybrid_repo_api import build_repo_api_sleep_prompt

    driver = _load_driver()
    suite = make_repo_api_suite()
    all_tasks = [t for tasks in suite.values() for t in tasks]
    backbone = FakeBackbone(all_tasks, {t.task_id for t in suite["train"]}, rank=4)
    ctx = driver._build_retention_ctx(backbone)
    args = SimpleNamespace(extended_dev=True, coding_probe=0)
    assert driver._routing_report(backbone, SimpleNamespace(router=None), suite, args, ctx) is None
    # Keys as the runner builds them: the stream tasks' sleep prompts per
    # stage plus the QA replay prompts as the general class.
    keys = {
        str(s): [build_repo_api_sleep_prompt(backbone, t) for t in suite["train"] if t.stage == s]
        for s in (0, 1)
    }
    keys[GENERAL] = [p for p, _c in ctx["replay_pairs"]]
    router = LexicalStageRouter(keys)
    report = driver._routing_report(backbone, SimpleNamespace(router=router), suite, args, ctx)
    assert report["router"]["classes"] == {"0": 4, "1": 4, GENERAL: 12}
    for split in ("dev", "probation", "locked"):
        tasks = suite[split]
        counts = report["splits"][split]
        assert sum(sum(c.values()) for c in counts.values()) == len(tasks)
        assert report["own_stage"][split][1] == len(tasks)
        assert report["own_stage"][split][0] == sum(
            counts.get(str(s), {}).get(str(s), 0) for s in (0, 1)
        )
    extra = driver.make_repo_api_extra_dev()
    assert report["own_stage"]["extra_dev"][1] == sum(len(v) for v in extra.values())
    assert sum(report["probes"]["capability_mc"].values()) == len(ctx["capability_items"])
    assert "humaneval_gate" not in report["probes"]
    line = driver._fmt_routing(report)
    assert line.startswith("  routing (own stage): dev ") and "capability_mc" in line


def test_mechanism_report_counts_route_first_blocks_as_routed() -> None:
    driver = _load_driver()
    first_block = {"isolation": {"applied": False, "reason": "no_promoted_weights",
                                 "block": {"stage": 1, "start": 0, "end": 4}}}
    flags, warnings = driver._mechanism_report(SimpleNamespace(stage_isolation="route"), [first_block])
    assert flags["route_blocks_trained"] == 1 and flags["isolation_applied_any"] is False
    assert warnings == []
    bare = {"isolation": {"applied": False, "reason": "no_promoted_weights"}}
    _flags, warnings = driver._mechanism_report(SimpleNamespace(stage_isolation="grow_mask"), [bare])
    assert len(warnings) == 1 and "shared-subspace baseline" in warnings[0]


def test_forced_block_audit_scores_each_stage_block_and_the_sum(monkeypatch) -> None:
    import contextlib

    driver = _load_driver()
    masks_seen: list = []

    class BB:
        rank = 6
        current = None

        @contextlib.contextmanager
        def fixed_rank_mask(self, mask):
            self.current = list(mask)
            try:
                yield
            finally:
                self.current = None

    bb = BB()

    def fake_probe(backbone, problems, args):
        masks_seen.append(backbone.current)
        n = int(sum(backbone.current))
        return {"passed": 40 - n, "total": 40, "pass_rate": (40 - n) / 40, "canonical_nll": 0.5, "rows": [1]}

    monkeypatch.setattr(driver, "_measure_coding_probe", fake_probe)
    ctx = {"audit": ["p"] * 40}
    assert driver._forced_block_audit(bb, SimpleNamespace(router=None), ctx, None) == {}
    runner = SimpleNamespace(
        router=object(),
        _read_stage_blocks=lambda: [
            {"stage": 0, "start": 0, "end": 2}, {"stage": 1, "start": 2, "end": 4},
            {"stage": 0, "start": 4, "end": 6},
        ],
    )
    out = driver._forced_block_audit(bb, runner, ctx, None)
    assert masks_seen == [[1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 0, 0], [1] * 6]
    assert list(out) == ["stage_0", "stage_1", "all_blocks"]
    assert out["stage_1"]["passed"] == 38 and "rows" not in out["stage_1"]
