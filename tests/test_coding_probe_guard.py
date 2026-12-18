"""Coding-probe promotion guard in IdleSleepRunner + repo-API driver wiring (CPU fakes)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import make_repo_api_suite, tasks_for_stages
from nme.idle_sleep import (
    IdleSleepConfig,
    IdleSleepRunner,
    append_episode,
    coding_probe_gate,
)
from test_coding_probe import PROBLEMS, _record
from test_idle_sleep import (
    IDLE,
    FakeBackbone,
    flat_retention,
    make_episode,
    make_rows,
    make_runner,
    make_task,
)
from test_repo_api_experiment import FakeBackbone as DriverBackbone
from test_repo_api_experiment import _fake_retention, _load_driver


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Keep every code path in this file off the GPU, even on a GPU machine."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _learned(bb, task, name):
    return bb.weight >= 1.0 if name == "test_learned" else True


def _probe_runner(tmp_path, backbone, probe, *, outcome=_learned, **config_kwargs):
    cfg_values = dict(tune_steps=2, tune_attempts=2, bootstrap_samples=300)
    cfg_values.update(config_kwargs)
    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state", episodes_path=tmp_path / "episodes.jsonl", **cfg_values
    )
    dev0 = make_task("dev0", ("test_base", "test_learned"))
    prob0 = make_task("prob0", ("test_base", "test_learned"))
    return IdleSleepRunner(
        backbone,
        config=cfg,
        gate_eval=lambda bb, tasks: make_rows(tasks, lambda t, n: outcome(bb, t, n)),
        retention_eval=lambda bb: flat_retention({}),
        gate_tasks_by_stage={0: [dev0]},
        probation_tasks_by_stage={0: [prob0]},
        resource_probe=lambda: IDLE,
        coding_probe_eval=probe,
    )


def _probe(rates: dict[float, float], calls: list[float]):
    """Fake coding probe: pass rate looked up by the fake adapter weight."""

    def run(bb):
        calls.append(bb.weight)
        rate = rates[bb.weight]
        return {
            "passed": int(round(rate * 40)), "total": 40, "pass_rate": rate,
            "canonical_nll": 0.5, "rows": [{"task_id": "T/0", "passed": True, "error": ""}],
        }

    return run


def test_coding_probe_gate_decisions() -> None:
    ok = coding_probe_gate(0.9, 0.9)
    assert ok.accepted and ok.reason == "coding_probe_ok" and ok.stats["drop"] == pytest.approx(0.0)
    assert coding_probe_gate(0.9, 1.0).accepted  # improvement
    # A drop of exactly the tolerance (2 of 40 at 0.05) is allowed despite float error.
    assert 36 / 40 - 34 / 40 > 0.05
    assert coding_probe_gate(36 / 40, 34 / 40, tolerance=0.05).accepted
    bad = coding_probe_gate(36 / 40, 33 / 40, tolerance=0.05)
    assert not bad.accepted and bad.reason == "coding_probe_drop>0.050"
    assert bad.stats == {
        "current_pass_rate": 0.9, "candidate_pass_rate": 0.825,
        "drop": pytest.approx(0.075), "tolerance": 0.05,
    }
    assert not coding_probe_gate(0.9, 0.5, tolerance=0.3).accepted
    assert coding_probe_gate(0.9, 0.65, tolerance=0.3).accepted
    # Missing or non-finite pass rates fail closed.
    for cur, cand in ((None, 0.9), (0.9, None), (float("nan"), 0.9), (0.9, float("inf")), ("x", 0.9)):
        dec = coding_probe_gate(cur, cand)
        assert not dec.accepted and dec.reason == "coding_probe_unavailable"
    assert IdleSleepConfig().coding_probe_tolerance == 0.05


def test_runner_blocks_and_rolls_back_promotion_when_coding_probe_drops(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    runner = _probe_runner(tmp_path, backbone, _probe({0.0: 0.9, 1.0: 0.5}, calls))
    ep = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()

    assert record["event"] == "sleep_cycle" and not record["promoted"]
    assert record["active_after"] == "v0" and not record["tune_promoted"]
    assert record["active_coding_probe_before"] == {
        "passed": 36, "total": 40, "pass_rate": 0.9, "canonical_nll": 0.5
    }
    assert len(record["tune_attempts"]) == 2
    for attempt in record["tune_attempts"]:
        # Dev and promotion gates both accept; only the coding probe objects.
        assert attempt["edit_gate"]["accepted"] and attempt["promotion"]["accepted"]
        assert attempt["status"] == "promotion_rollback" and not attempt["accepted"]
        assert attempt["reason"] == "coding_probe_drop>0.050"
        cp = attempt["coding_probe"]
        assert not cp["accepted"] and cp["reason"] == "coding_probe_drop>0.050"
        assert cp["current_pass_rate"] == pytest.approx(0.9)
        assert cp["candidate_pass_rate"] == pytest.approx(0.5)
        assert cp["stats"]["drop"] == pytest.approx(0.4) and cp["stats"]["tolerance"] == 0.05
        assert cp["current_passed"] == 36 and cp["candidate_passed"] == 20
        assert "rows" not in cp and "active_after" not in attempt
    # Active adapter probed once (before any edit), each candidate once.
    assert calls == [0.0, 1.0, 1.0]
    # Rolled back: weights, pointer, files and replay store are untouched.
    assert backbone.weight == pytest.approx(0.0) and backbone.active_adapter_name == "v0"
    store = runner.store
    assert store.active_info()["active"] == "v0" and store.active_info()["generation"] == 0
    assert not store.adapter_path("v1").exists()
    assert store.load_promoted_pairs() == []
    assert store.load_processed() == {ep.episode_id}
    history = store.read_history()
    assert history[0]["tune_attempts"][0]["coding_probe"]["candidate_pass_rate"] == pytest.approx(0.5)
    json.dumps(record)


def test_runner_promotes_within_tolerance_and_caches_the_new_active_value(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    # 36/40 -> 34/40 is a drop of exactly the tolerance: allowed.
    runner = _probe_runner(tmp_path, backbone, _probe({0.0: 0.9, 1.0: 0.85, 2.0: 0.2}, calls))
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    attempt = record["tune_attempts"][0]
    assert attempt["status"] == "promoted" and record["active_after"] == "v1"
    assert attempt["coding_probe"]["accepted"] and attempt["coding_probe"]["reason"] == "coding_probe_ok"
    assert "reason" not in attempt
    assert calls == [0.0, 1.0]
    assert runner._coding_cache["v1"]["pass_rate"] == pytest.approx(0.85)

    # Next cycle compares against v1's cached value without probing v1 again.
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream1"))
    again = runner.run_once()
    assert again["active_before"] == "v1"
    assert again["active_coding_probe_before"]["pass_rate"] == pytest.approx(0.85)
    assert calls == [0.0, 1.0]  # edit gate rejected (no dev improvement): no probe


def test_runner_skips_coding_probe_when_edit_gate_rejects(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    runner = _probe_runner(
        tmp_path, backbone, _probe({0.0: 0.9, 1.0: 0.0}, calls),
        outcome=lambda bb, task, name: name == "test_base",
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert [a["status"] for a in record["tune_attempts"]] == ["edit_rejected", "edit_rejected"]
    assert all("coding_probe" not in a and "promotion" not in a for a in record["tune_attempts"])
    assert calls == [0.0]  # only the active adapter, never a rejected candidate


def test_runner_coding_probe_tolerance_is_configurable_and_fails_closed(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    runner = _probe_runner(
        tmp_path / "a", backbone, _probe({0.0: 0.9, 1.0: 0.5}, calls), coding_probe_tolerance=0.5
    )
    append_episode(tmp_path / "a" / "episodes.jsonl", make_episode("stream0"))
    assert runner.run_once()["active_after"] == "v1"

    # A probe that cannot produce a pass rate for the candidate blocks promotion.
    backbone = FakeBackbone(rank=2)
    runner = _probe_runner(
        tmp_path / "b", backbone,
        lambda bb: {"pass_rate": 0.9 if bb.weight == 0.0 else float("nan")},
    )
    append_episode(tmp_path / "b" / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["active_after"] == "v0"
    assert {a["reason"] for a in record["tune_attempts"]} == {"coding_probe_unavailable"}


def test_runner_structural_edit_is_guarded_too(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)

    def probe(bb):
        # Tuning is harmless; the rank-4 adapter is what breaks general coding.
        return {"pass_rate": 0.5 if bb.rank == 4 else 0.9}

    runner = _probe_runner(tmp_path, backbone, probe, allow_grow=True, max_rank=4)
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["tune_attempts"][0]["status"] == "promoted"
    grow = record["grow"]
    assert grow["edit_gate"]["accepted"] and grow["promotion"]["accepted"]
    assert grow["status"] == "promotion_rollback" and grow["reason"] == "coding_probe_drop>0.050"
    assert record["active_after"] == "v1" and backbone.rank == 2


def test_runner_without_coding_probe_is_unchanged(tmp_path) -> None:
    """Default runner: no probe calls, no new keys, same decisions as with a passing probe."""
    dev0 = make_task("dev0", ("test_base", "test_learned"))
    prob0 = make_task("prob0", ("test_base", "test_learned"))
    plain_bb = FakeBackbone(rank=2)
    plain = make_runner(
        tmp_path / "plain", plain_bb,
        gate_tasks_by_stage={0: [dev0]}, probation_tasks_by_stage={0: [prob0]},
        outcome_fn=_learned,
    )
    assert plain.coding_probe_eval is None
    append_episode(tmp_path / "plain" / "episodes.jsonl", make_episode("stream0"))
    record = plain.run_once()
    attempt = record["tune_attempts"][0]
    assert attempt["status"] == "promoted"
    assert "coding_probe" not in attempt and "reason" not in attempt
    assert "active_coding_probe_before" not in record
    assert plain._coding_cache == {}

    probed_bb = FakeBackbone(rank=2)
    probed = _probe_runner(tmp_path / "probed", probed_bb, lambda bb: {"pass_rate": 1.0})
    append_episode(tmp_path / "probed" / "episodes.jsonl", make_episode("stream0"))
    probed_record = probed.run_once()
    probed_attempt = probed_record["tune_attempts"][0]
    # The probe only adds keys; every pre-existing key and gate statistic matches.
    assert set(probed_attempt) - set(attempt) == {"coding_probe"}
    assert set(probed_record) - set(record) == {"active_coding_probe_before"}
    for key in ("edit_gate", "promotion", "status", "accepted", "active_after", "rank_after"):
        assert probed_attempt[key] == attempt[key]
    assert probed_bb.tune_calls[0]["seed"] == plain_bb.tune_calls[0]["seed"]


# ---------------------------------------------------------------------------
# repo_api_experiment wiring (--coding-probe N)
# ---------------------------------------------------------------------------
class ProbeDriverBackbone(DriverBackbone):
    """Repo-API fake that also answers coding-probe prompts.

    Probe problems are solved (canonical body) while ``level < break_level``
    and answered with prose once the adapter has been tuned that far.
    """

    def __init__(self, *a, break_level: int, **kw):
        super().__init__(*a, **kw)
        self.break_level = int(break_level)
        self.probe_prompts: list[tuple[int, str]] = []

    def generate(self, prompts, **kw):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        if not any("Complete the following Python function." in p for p in prompts):
            return super().generate(prompts, **kw)
        out = []
        for prompt in prompts:
            (problem,) = [p for p in PROBLEMS if p.prompt.strip() in prompt]
            self.probe_prompts.append((self.level, problem.task_id))
            if self.level < self.break_level:
                out.append(f"```python\n{problem.prompt}{problem.canonical_solution}```")
            else:
                out.append("I forgot how to write Python.")
        return out


def _driver_args(tmp_path, **extra):
    return SimpleNamespace(
        model_id="fake", local_files_only=True, target_modules=("q_proj",),
        adapter_rank=4, max_rank=4, min_rank=1, adapter_alpha=8.0,
        max_seq_len=3072, max_new_tokens=64, batch_size=2, tune_steps=16, tune_attempts=1,
        lr=1e-3, weight_decay=0.0, replay_weight=0.2, anchor_weight=0.01,
        retention_tolerance=0.0625, retention_nll_tolerance=0.15, edit_margin=0.05,
        old_stage_margin=0.15, promotion_margin=0.05, bootstrap_samples=200,
        retry_attempts=1, max_code_replay_episodes=8, verifier_timeout=20.0, seed=0,
        out=tmp_path / "summary.json", **extra,
    )


def test_driver_coding_probe_is_off_without_the_new_args(tmp_path) -> None:
    driver = _load_driver()
    args = _driver_args(tmp_path)
    assert driver._coding_probe_ctx(args) is None
    args.coding_probe = 0
    assert driver._coding_probe_ctx(args) is None
    suite = make_repo_api_suite()
    backbone = DriverBackbone([t for ts in suite.values() for t in ts], {t.task_id for t in suite["train"]})
    runner = driver._build_runner(
        backbone, args, state_dir=tmp_path / "state", episodes_path=tmp_path / "ep.jsonl",
        suite=suite, verifier=RealPytestVerifier(timeout=20.0),
        retention_ctx=driver._build_retention_ctx(backbone), stage_ids=[0, 1],
    )
    assert runner.coding_probe_eval is None
    assert runner.config.coding_probe_tolerance == 0.05


def test_driver_coding_probe_blocks_harmful_stage_and_reports_gate_and_audit(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    probe_file = tmp_path / "probe.jsonl"
    probe_file.write_text("\n".join(json.dumps(_record(p)) for p in PROBLEMS) + "\n")
    args = _driver_args(
        tmp_path, coding_probe=2, coding_probe_audit=2, coding_probe_path=probe_file,
        coding_probe_tolerance=0.25, coding_probe_timeout=10.0,
    )
    ctx = driver._coding_probe_ctx(args)
    gate_ids, audit_ids = ctx["config"]["gate_task_ids"], ctx["config"]["audit_task_ids"]
    assert len(gate_ids) == 2 and len(audit_ids) == 2 and not set(gate_ids) & set(audit_ids)
    assert ctx["config"]["tolerance"] == 0.25 and ctx["config"]["max_new_tokens"] == 384

    suite = make_repo_api_suite()
    stage_ids = [0, 1]
    all_tasks = [t for tasks in suite.values() for t in tasks]
    # Stage 0's tune (level 1) keeps the probe intact; stage 1's (level 2) breaks it.
    backbone = ProbeDriverBackbone(all_tasks, {t.task_id for t in suite["train"]}, rank=4, break_level=2)
    v0 = backbone.adapter_bank["v0"]
    verifier = RealPytestVerifier(timeout=20.0)
    retention_ctx = driver._build_retention_ctx(backbone)
    payload: dict = {}
    backbone.load_adapter_state(v0, activate_name="v0")
    payload["frozen_locked"] = driver._evaluate_locked(
        backbone, tasks_for_stages(suite["locked"], stage_ids), verifier, args, retention_ctx
    )
    payload["coding_probe"] = {
        "config": ctx["config"],
        "frozen": {
            "adapter": "v0",
            "gate": driver._measure_coding_probe(backbone, ctx["gate"], args),
            "audit": driver._measure_coding_probe(backbone, ctx["audit"], args),
        },
    }
    assert payload["coding_probe"]["frozen"]["gate"]["pass_rate"] == 1.0
    assert payload["coding_probe"]["frozen"]["audit"]["pass_rate"] == 1.0
    assert "gate 2/2" in driver._fmt_coding_probe("frozen v0", payload["coding_probe"]["frozen"])

    out_path = tmp_path / "summary.json"
    result = driver.run_nme(
        backbone, suite, verifier, args, stage_ids, retention_ctx, v0, tmp_path, payload, out_path
    )
    stage0, stage1 = (st["sleep_cycles"][0] for st in result["stage_history"])
    a0, a1 = stage0["tune_attempts"][0], stage1["tune_attempts"][0]
    assert a0["status"] == "promoted" and a0["coding_probe"]["accepted"]
    assert a0["coding_probe"]["candidate_pass_rate"] == 1.0
    assert a1["edit_gate"]["accepted"] and a1["promotion"]["accepted"]
    assert a1["status"] == "promotion_rollback" and a1["reason"] == "coding_probe_drop>0.250"
    assert a1["coding_probe"]["current_pass_rate"] == 1.0
    assert a1["coding_probe"]["candidate_pass_rate"] == 0.0
    assert result["final_active_adapter"] == "v1"
    assert result["promotions"] == 1 and result["promotion_rollbacks"] == 1
    # The harmful stage-1 adapter never reached the locked evaluation.
    assert result["summary"]["passed_checks"] == 12

    final = result["coding_probe"]
    assert final["adapter"] == "v1"
    assert final["gate"]["pass_rate"] == 1.0 and final["audit"]["pass_rate"] == 1.0
    assert [r["task_id"] for r in final["gate"]["rows"]] == gate_ids
    assert [r["task_id"] for r in final["audit"]["rows"]] == audit_ids
    # Gate subset generations: frozen (reused for v0 by the runner), v1 candidate,
    # rejected stage-1 candidate.  Audit subset: frozen + final only.
    gate_levels = [lvl for lvl, tid in backbone.probe_prompts if tid in gate_ids]
    audit_levels = [lvl for lvl, tid in backbone.probe_prompts if tid in audit_ids]
    assert gate_levels == [0, 0, 1, 1, 2, 2]
    assert audit_levels == [0, 0, 1, 1]
    saved = json.loads(out_path.read_text())
    assert saved["nme"]["coding_probe"]["adapter"] == "v1"
    assert saved["coding_probe"]["frozen"]["gate"]["passed"] == 2
