"""Stage isolation + coding-probe guard + replay exclusion in one runner (CPU)."""

from __future__ import annotations

import pytest
import torch

from nme.hybrid_backbone import HybridLlmBackbone
from nme.idle_sleep import IdleSleepConfig, IdleSleepRunner, SleepEpisode, append_episode, new_episode_id
from test_stage_isolation import QA, STAGE_A, STAGE_B, _build, _episode, _task


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_coding_probe_drop_restores_pre_grow_adapter_and_promotion_composes(tmp_path) -> None:
    bb = _build(rank=2)
    control = {"probe_ok": False}
    probe_ranks: list[int] = []

    def gate_eval(backbone, tasks):
        rows = []
        for task in tasks:
            ok = backbone._step_counter >= (4 if task.task_id == "dev0" else 8)
            name = task.hidden_tests.split("def ", 1)[1].split("(", 1)[0]
            rows.append({"task_id": task.task_id, "outcomes": [[name, bool(ok)]]})
        return rows

    def coding_probe(backbone):
        # Only the grown (rank-4) candidate loses general coding ability.
        probe_ranks.append(int(backbone.rank))
        rate = 0.9 if control["probe_ok"] or int(backbone.rank) == 2 else 0.5
        return {"passed": int(round(rate * 40)), "total": 40, "pass_rate": rate}

    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state", episodes_path=tmp_path / "episodes.jsonl",
        tune_steps=4, tune_attempts=2, lr=2e-2, bootstrap_samples=200, max_seq_len=64,
        stage_isolation="grow_freeze", isolation_rank=2, isolation_max_rank=4,
        distill_weight=1.0, distill_topk=8,
        replay_exclude_sources=("practice",), loss_by_source=True,
    )
    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=gate_eval,
        retention_eval=lambda _bb: {"capability_error": 0.0, "capability_correct_nll": 0.05},
        gate_tasks_by_stage={0: [_task("dev0", "test_a")], 1: [_task("dev1", "test_b")]},
        replay_pairs=QA, resource_probe=None, coding_probe_eval=coding_probe,
    )

    append_episode(cfg.episodes_path, _episode("s0", 0, STAGE_A[0]))
    r0 = runner.run_once(check_resources=False)
    a0 = r0["tune_attempts"][0]
    assert a0["status"] == "promoted" and r0["active_after"] == "v1" and bb.rank == 2
    assert a0["isolation"]["applied"] is False and a0["coding_probe"]["accepted"]
    v1 = HybridLlmBackbone.load_adapter_file(runner.store.adapter_path("v1"))

    # Stage 1: dev and promotion gates accept the grown candidate, the coding
    # probe refuses it; the rollback must undo the grow as well as the tune.
    append_episode(cfg.episodes_path, _episode("s1", 1, STAGE_B[0]))
    probe_ranks.clear()
    r1 = runner.run_once(check_resources=False)
    assert len(r1["tune_attempts"]) == 2
    for a in r1["tune_attempts"]:
        assert a["isolation"]["applied"] and a["isolation"]["rank_tuned"] == 4
        assert a["edit_gate"]["accepted"] and a["promotion"]["accepted"]
        assert a["status"] == "promotion_rollback" and not a["accepted"]
        assert a["reason"].startswith("coding_probe_drop")
        assert a["coding_probe"]["current_pass_rate"] == pytest.approx(0.9)
        assert a["coding_probe"]["candidate_pass_rate"] == pytest.approx(0.5)
        assert a["rank_before"] == 2 and a["rank_after"] == 2
    # v1's probe value came from its promotion; only the two candidates ran.
    assert probe_ranks == [4, 4]
    assert r1["active_after"] == "v1" and bb.rank == 2 and bb.active_adapter_name == "v1"
    for key, wrapper in bb.wrappers.items():
        assert wrapper.lora_A.shape == (2, 8) and wrapper.lora_B.shape == (8, 2)
        assert torch.equal(wrapper.lora_A.detach(), v1.layers[key][0])
        assert torch.equal(wrapper.lora_B.detach(), v1.layers[key][1])
    assert (runner.store.active_info() or {})["active"] == "v1"
    assert not runner.store.adapter_path("v2").exists()
    assert [p for p, _c in runner.store.load_promoted_pairs()] == [STAGE_A[0][0]]

    # Probe passes: the grown adapter is promoted, and the practice-sourced
    # pair is tuned on but kept out of the promoted code-replay pool.
    control["probe_ok"] = True
    append_episode(cfg.episodes_path, _episode("s1b", 1, STAGE_B[1]))
    append_episode(
        cfg.episodes_path,
        SleepEpisode(
            episode_id=new_episode_id("p1"), task_id="p1", stage=1, prompt=STAGE_B[2][0],
            completion=STAGE_B[2][1], diff="", verifier_pass=True, source="practice",
        ),
    )
    r2 = runner.run_once(check_resources=False)
    a2 = r2["tune_attempts"][0]
    assert a2["status"] == "promoted" and r2["active_after"] == "v2" and bb.rank == 4
    assert a2["isolation"]["applied"] and a2["coding_probe"]["accepted"]
    assert a2["n_task_pairs_current"] == 2 and a2["n_pairs_added_to_code_replay"] == 1
    assert set(a2["train"]["task_loss_after_by_source"]) == {"local_use", "practice"}
    assert [p for p, _c in runner.store.load_promoted_pairs()] == [STAGE_A[0][0], STAGE_B[1][0]]
    assert runner._coding_cache["v2"]["pass_rate"] == pytest.approx(0.9)
