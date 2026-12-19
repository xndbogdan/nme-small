"""100%-context doc-following guard, --frozen-only, --repetition-penalty (CPU fakes)."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone
from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    api_excerpt,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    tasks_for_stages,
    with_api_context,
)
from nme.idle_sleep import (
    IdleSleepConfig,
    IdleSleepRunner,
    append_episode,
    doc_following_gate,
)
from test_idle_sleep import IDLE, FakeBackbone, flat_retention, make_episode, make_rows, make_task
from test_repo_api_experiment import FakeBackbone as DriverBackbone
from test_repo_api_experiment import _fake_retention, _load_driver


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------------------
# The API source is the benchmark: pin it.
# ---------------------------------------------------------------------------
def test_api_excerpts_are_pinned() -> None:
    """The prompts' API source and the hidden tests come from these
    definitions of nme/idle_sleep.py; a change to them changes the benchmark."""
    digests = {s: hashlib.sha256(api_excerpt(s).encode()).hexdigest() for s in (0, 1)}
    assert digests == {
        0: "23558a4c0a1d664caa2d3f30b26fc0e1345b20fa074dbc9c53cb9fab4695c2b9",
        1: "44ea33d92a6d0aaaaa96d13e8f7acb3d418235b69c60aa21c52850a13a66c3c4",
    }


def test_with_api_context_restores_the_full_excerpt_only() -> None:
    suite = make_repo_api_suite()
    for task in suite["dev"] + suite["probation"] + suite["locked"]:
        assert task.api_excerpt == "" and task.visible_tests == ""
        full = with_api_context(task)
        assert full.api_excerpt == api_excerpt(task.stage)
        assert full.visible_tests == "" and full.hidden_tests == task.hidden_tests
        assert (full.task_id, full.buggy_code) == (task.task_id, task.buggy_code)


# ---------------------------------------------------------------------------
# Gate rule
# ---------------------------------------------------------------------------
def test_doc_following_gate_decisions() -> None:
    ok = doc_following_gate(0.9, 0.9)
    assert ok.accepted and ok.reason == "doc_guard_ok"
    assert doc_following_gate(0.9, 1.0).accepted
    # 2 of 40 checks at 0.05 is allowed despite float error; 3 is not.  From
    # 40/40 (and 16 other references k/40) a 2-check drop exceeds 0.05 in
    # floating point, so these cases need the gate's slack.
    assert 1.0 - 38 / 40 > 0.05 and 37 / 40 - 35 / 40 > 0.05
    assert doc_following_gate(40 / 40, 38 / 40).accepted
    assert doc_following_gate(37 / 40, 35 / 40).accepted
    assert not doc_following_gate(40 / 40, 37 / 40).accepted
    assert doc_following_gate(38 / 40, 36 / 40).accepted
    bad = doc_following_gate(38 / 40, 35 / 40)
    assert not bad.accepted and bad.reason == "doc_guard_drop>0.050"
    assert bad.stats == {
        "reference_pass_rate": 0.95, "candidate_pass_rate": 0.875,
        "drop": pytest.approx(0.075), "tolerance": 0.05,
    }
    assert doc_following_gate(0.9, 0.5, tolerance=0.4).accepted
    for ref, cand in ((None, 0.9), (0.9, None), (float("nan"), 0.9), (0.9, float("inf")), ("x", 0.9)):
        dec = doc_following_gate(ref, cand)
        assert not dec.accepted and dec.reason == "doc_guard_unavailable"
    # A tolerance that would let everything through fails closed instead.
    for tol in (float("nan"), float("inf"), -0.1, None, "x"):
        dec = doc_following_gate(0.95, 0.0, tolerance=tol)
        assert not dec.accepted and dec.reason == "doc_guard_unavailable"
    assert IdleSleepConfig().doc_guard_tolerance == 0.05
    assert IdleSleepConfig().doc_guard_log_all is False


# ---------------------------------------------------------------------------
# Runner wiring
# ---------------------------------------------------------------------------
def _learned(bb, task, name):
    return bb.weight >= 1.0 if name == "test_learned" else True


def _doc_eval(rates: dict[float, float], calls: list[float]):
    def run(bb):
        calls.append(bb.weight)
        rate = rates[bb.weight]
        return {
            "passed": int(round(rate * 40)), "total": 40, "pass_rate": rate,
            "by_stage": {"0": [int(round(rate * 28)), 28], "1": [0, 12]},
            "task_checks": {"dev0": [4, 4]},
            "rows": [{"task_id": "dev0", "code": "x"}],
        }

    return run


REFERENCE = {"passed": 38, "total": 40, "pass_rate": 0.95, "by_stage": {"0": [27, 28], "1": [11, 12]}}


def _doc_runner(tmp_path, backbone, doc_eval, *, reference=REFERENCE, outcome=_learned,
                coding_probe_eval=None, **config_kwargs):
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
        coding_probe_eval=coding_probe_eval,
        doc_guard_eval=doc_eval,
        doc_guard_reference=reference,
    )


def test_runner_doc_guard_blocks_promotion_before_the_coding_probe(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    doc_calls: list[float] = []
    probe_calls: list[float] = []

    def probe(bb):
        probe_calls.append(bb.weight)
        return {"pass_rate": 0.9}

    runner = _doc_runner(
        tmp_path, backbone, _doc_eval({1.0: 0.5}, doc_calls), coding_probe_eval=probe
    )
    ep = append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()

    assert record["active_after"] == "v0" and not record["tune_promoted"]
    assert record["doc_guard_reference"] == REFERENCE
    for attempt in record["tune_attempts"]:
        assert attempt["edit_gate"]["accepted"] and attempt["promotion"]["accepted"]
        assert attempt["status"] == "promotion_rollback"
        assert attempt["reason"] == "doc_guard_drop>0.050"
        doc = attempt["doc_guard"]
        assert not doc["accepted"] and doc["gated"]
        assert doc["reference_pass_rate"] == 0.95 and doc["candidate_pass_rate"] == 0.5
        assert doc["reference_passed"] == 38 and doc["candidate_passed"] == 20
        assert doc["candidate_by_stage"] == {"0": [14, 28], "1": [0, 12]}
        assert doc["candidate_task_checks"] == {"dev0": [4, 4]}
        assert "candidate_rows" not in doc  # only with log_gate_rows
        assert "coding_probe" not in attempt
    # The reference is fixed: never re-measured.  Each candidate is measured
    # once; the coding probe ran on the active adapter only, never on a
    # candidate the doc guard blocked.
    assert doc_calls == [1.0, 1.0]
    assert probe_calls == [0.0]
    assert backbone.weight == 0.0 and runner.store.active_info()["generation"] == 0
    assert runner.store.load_processed() == {ep.episode_id}
    json.dumps(record)


def test_runner_doc_guard_promotes_within_tolerance_then_runs_the_coding_probe(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    doc_calls: list[float] = []
    probe_calls: list[float] = []

    def probe(bb):
        probe_calls.append(bb.weight)
        return {"pass_rate": 0.9}

    # 40/40 -> 38/40: a drop of exactly the tolerance (just above 0.05 in floats).
    runner = _doc_runner(
        tmp_path, backbone, _doc_eval({1.0: 0.95}, doc_calls), coding_probe_eval=probe,
        reference={"passed": 40, "total": 40, "pass_rate": 1.0}, log_gate_rows=True,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    attempt = record["tune_attempts"][0]
    assert attempt["status"] == "promoted" and record["active_after"] == "v1"
    assert attempt["doc_guard"]["accepted"] and attempt["doc_guard"]["reason"] == "doc_guard_ok"
    assert attempt["doc_guard"]["candidate_rows"] == [{"task_id": "dev0", "code": "x"}]
    assert attempt["coding_probe"]["accepted"]
    assert "reason" not in attempt
    assert doc_calls == [1.0] and probe_calls == [0.0, 1.0]


def test_runner_doc_guard_skips_rejected_candidates_unless_log_all(tmp_path) -> None:
    never = lambda bb, task, name: name == "test_base"  # noqa: E731 - no dev gain
    for log_all, expected_calls in ((False, []), (True, [1.0, 1.0])):
        backbone = FakeBackbone(rank=2)
        calls: list[float] = []
        root = tmp_path / str(log_all)
        runner = _doc_runner(
            root, backbone, _doc_eval({1.0: 0.2}, calls), outcome=never,
            doc_guard_log_all=log_all,
        )
        append_episode(root / "episodes.jsonl", make_episode("stream0"))
        record = runner.run_once()
        assert [a["status"] for a in record["tune_attempts"]] == ["edit_rejected"] * 2
        assert calls == expected_calls
        for attempt in record["tune_attempts"]:
            assert "reason" not in attempt
            if log_all:
                # Recorded with its verdict, but it gated nothing.
                doc = attempt["doc_guard"]
                assert not doc["gated"] and not doc["accepted"]
                assert doc["reason"] == "doc_guard_drop>0.050"
            else:
                assert "doc_guard" not in attempt


def test_runner_doc_guard_log_all_measures_each_candidate_once(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    runner = _doc_runner(tmp_path, backbone, _doc_eval({1.0: 0.95}, calls), doc_guard_log_all=True)
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    attempt = record["tune_attempts"][0]
    assert attempt["status"] == "promoted" and attempt["doc_guard"]["gated"]
    assert calls == [1.0]  # measured before the gates, reused for the decision


def test_runner_doc_guard_log_all_gates_an_accepted_candidate_without_probing_it(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    probe_calls: list[float] = []

    def probe(bb):
        probe_calls.append(bb.weight)
        return {"pass_rate": 0.9}

    runner = _doc_runner(
        tmp_path, backbone, _doc_eval({1.0: 0.5}, calls), coding_probe_eval=probe,
        doc_guard_log_all=True,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    for attempt in record["tune_attempts"]:
        assert attempt["promotion"]["accepted"] and attempt["status"] == "promotion_rollback"
        assert attempt["doc_guard"]["gated"] and not attempt["doc_guard"]["accepted"]
        assert attempt["reason"] == "doc_guard_drop>0.050" and "coding_probe" not in attempt
    assert calls == [1.0, 1.0]  # once per candidate, before the gates
    assert probe_calls == [0.0]
    assert record["active_after"] == "v0"


@pytest.mark.parametrize("doc_rate, status", [(0.5, "promotion_rollback"), (0.95, "would_promote")])
def test_runner_doc_guard_in_evaluate_only_mode(tmp_path, doc_rate, status) -> None:
    backbone = FakeBackbone(rank=2)
    calls: list[float] = []
    probe_calls: list[float] = []

    def probe(bb):
        probe_calls.append(bb.weight)
        return {"pass_rate": 0.9}

    runner = _doc_runner(
        tmp_path, backbone, _doc_eval({1.0: doc_rate}, calls), coding_probe_eval=probe,
        evaluate_only=True,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert [a["status"] for a in record["tune_attempts"]] == [status, status]
    blocked = status == "promotion_rollback"
    for attempt in record["tune_attempts"]:
        assert attempt["doc_guard"]["accepted"] is not blocked
        assert ("coding_probe" in attempt) is not blocked
    # The doc guard runs before the probe; nothing is ever promoted.
    assert probe_calls == ([0.0] if blocked else [0.0, 1.0, 1.0])
    assert runner.store.active_info()["generation"] == 0 and backbone.weight == 0.0


def test_runner_doc_guard_under_route_scores_the_routed_candidate_and_commits_no_block(tmp_path) -> None:
    from test_stage_routing import PROBES, R0, R1, _route_runner
    from test_stage_isolation import _episode

    bb, runner, cfg, _seen = _route_runner(tmp_path, "doc")
    doc_masks: list = []

    def doc(backbone):
        # Routed like every gate: the stage-1 candidate's block is on for
        # stage-1 prompts only while it is measured.
        doc_masks.append(backbone.route_masks(PROBES))
        return {"pass_rate": 0.95 if backbone.rank == 2 else 0.2}

    runner.doc_guard_eval = doc
    runner.doc_guard_reference = {"pass_rate": 0.95, "passed": 38, "total": 40}
    append_episode(cfg.episodes_path, _episode("s0", 0, R0))
    r0 = runner.run_once(check_resources=False)
    assert r0["tune_attempts"][0]["status"] == "promoted"
    assert r0["tune_attempts"][0]["doc_guard"]["accepted"]
    append_episode(cfg.episodes_path, _episode("s1", 1, R1))
    r1 = runner.run_once(check_resources=False)
    a1 = r1["tune_attempts"][0]
    assert a1["edit_gate"]["accepted"] and a1["promotion"]["accepted"]
    assert a1["status"] == "promotion_rollback" and a1["reason"] == "doc_guard_drop>0.050"
    assert doc_masks[-1] == [(1.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)]
    assert runner._pending_block is None and bb.rank == 2
    assert json.loads((cfg.state_dir / "stage_blocks.json").read_text()) == [
        {"stage": 0, "start": 0, "end": 2, "adapter": "v1"},
    ]
    assert r1["active_after"] == "v1"


def test_runner_doc_guard_without_reference_fails_closed(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)
    runner = _doc_runner(tmp_path, backbone, _doc_eval({1.0: 1.0}, []), reference=None)
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["active_after"] == "v0"
    assert {a["reason"] for a in record["tune_attempts"]} == {"doc_guard_unavailable"}
    assert record["doc_guard_reference"] == {}


def test_runner_doc_guard_also_guards_structural_edits(tmp_path) -> None:
    backbone = FakeBackbone(rank=2)

    def doc(bb):
        return {"pass_rate": 0.2 if bb.rank == 4 else 0.95}

    runner = _doc_runner(tmp_path, backbone, doc, allow_grow=True, max_rank=4)
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["tune_attempts"][0]["status"] == "promoted"
    grow = record["grow"]
    assert grow["status"] == "promotion_rollback" and grow["reason"] == "doc_guard_drop>0.050"
    assert grow["doc_guard"]["gated"]
    assert backbone.rank == 2


def test_runner_without_doc_guard_adds_no_keys(tmp_path) -> None:
    plain = _doc_runner(tmp_path / "plain", FakeBackbone(rank=2), None)
    append_episode(tmp_path / "plain" / "episodes.jsonl", make_episode("stream0"))
    record = plain.run_once()
    assert "doc_guard_reference" not in record
    assert all("doc_guard" not in a for a in record["tune_attempts"])
    assert record["tune_attempts"][0]["status"] == "promoted"


# ---------------------------------------------------------------------------
# Driver: task set, labels, flags
# ---------------------------------------------------------------------------
def test_driver_doc_guard_task_set() -> None:
    driver = _load_driver()
    suite = make_repo_api_suite()
    assert driver._doc_guard_ctx(SimpleNamespace(), suite) is None
    assert driver._doc_guard_ctx(SimpleNamespace(doc_guard=False), suite) is None
    ctx = driver._doc_guard_ctx(SimpleNamespace(doc_guard=True, doc_guard_tolerance=0.1), suite)
    tasks = ctx["tasks"]
    extra = make_repo_api_extra_dev()
    expected = (
        tasks_for_stages(suite["dev"], [0]) + extra[0] + tasks_for_stages(suite["probation"], [0])
        + tasks_for_stages(suite["dev"], [1]) + tasks_for_stages(suite["probation"], [1])
    )
    assert [t.task_id for t in tasks] == [t.task_id for t in expected]
    assert len(tasks) == 10 and ctx["config"]["n_checks"] == 40
    locked_ids = {t.task_id for t in suite["locked"]}
    train_ids = {t.task_id for t in suite["train"]}
    assert not ({t.task_id for t in tasks} & (locked_ids | train_ids))
    for task in tasks:
        assert task.api_excerpt == api_excerpt(task.stage) and task.visible_tests == ""
    assert ctx["config"]["tolerance"] == 0.1 and ctx["config"]["reference"] == "frozen"
    assert ctx["config"]["task_ids"] == [t.task_id for t in tasks]


def test_driver_model_labels() -> None:
    driver = _load_driver()
    assert driver._model_slug("Qwen/Qwen2.5-Coder-14B-Instruct") == "qwen25_coder_14b"
    assert driver._model_slug("Qwen/Qwen2.5-Coder-7B-Instruct") == "qwen25_coder_7b"
    # The 14B label and default output path are unchanged.
    assert driver._architecture_label(driver.MODEL_ID) == "dense_qwen25_coder_14b_locked"
    assert driver._default_out(driver.MODEL_ID) == (
        driver.ROOT / "results" / "repo_api" / "qwen25_coder_14b" / "summary.json"
    )
    assert driver._architecture_label("Qwen/Qwen2.5-Coder-7B-Instruct") == "dense_qwen25_coder_7b_locked"
    # A frozen-only summary never replaces a full run's.
    assert driver._default_out(driver.MODEL_ID, frozen_only=True) == (
        driver.ROOT / "results" / "repo_api" / "qwen25_coder_14b" / "frozen_only" / "summary.json"
    )


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--frozen-only", "--start-stage", "1"], "--frozen-only"),
        (["--stop-after-stage", "-1"], "--frozen-only"),
        (["--doc-guard-log-all"], "--doc-guard-log-all needs --doc-guard"),
        (["--repetition-penalty", "0"], "--repetition-penalty must be > 0"),
        (["--doc-guard", "--doc-guard-tolerance", "nan"], "--doc-guard-tolerance must be a finite"),
        (["--doc-guard", "--doc-guard-tolerance", "inf"], "--doc-guard-tolerance must be a finite"),
        (["--doc-guard", "--doc-guard-tolerance", "-0.1"], "--doc-guard-tolerance must be a finite"),
        (["--coding-probe-tolerance", "nan"], "--coding-probe-tolerance must be a finite"),
    ],
)
def test_driver_rejects_bad_flag_combinations(tmp_path, monkeypatch, capsys, argv, message) -> None:
    driver = _load_driver()
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "s.json"), *argv])
    with pytest.raises(SystemExit):
        driver.main()
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Driver end to end
# ---------------------------------------------------------------------------
class ReadingBackbone(DriverBackbone):
    """Held-out tasks: with the API source in the prompt the fake copies it
    correctly until the adapter has been tuned ``break_level`` times; without
    it, the parent rule applies (passes once tuned past the task's stage)."""

    wrappers: list = []

    def __init__(self, *a, break_level: int, **kw):
        super().__init__(*a, **kw)
        self.break_level = int(break_level)
        self.model = SimpleNamespace(generation_config=SimpleNamespace(repetition_penalty=1.1))

    def generate(self, prompts, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        outputs = super().generate(plist, **kw)
        for i, prompt in enumerate(plist):
            task = self._find_task(prompt)
            if task.task_id in self.train_ids or "Repository API you must use" not in prompt:
                continue
            ok = self.level < self.break_level
            outputs[i] = f"```python\n{task.reference_code if ok else task.buggy_code}\n```"
        return outputs


def _main(tmp_path, monkeypatch, backbone, *flags, spy=None):
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    seen_cfg = {}

    def load(cfg):
        seen_cfg["cfg"] = cfg
        return backbone

    monkeypatch.setattr(driver.HybridLlmBackbone, "load", staticmethod(load))
    if spy is not None:
        spy(driver, monkeypatch)
    out = tmp_path / "run" / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(out), "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct",
         "--bootstrap-samples", "200", "--max-new-tokens", "64", "--tune-steps", "16",
         "--tune-attempts", "1", "--verifier-timeout", "20", *flags],
    )
    driver.main()
    return json.loads(out.read_text()), seen_cfg["cfg"]


def _all_tasks(suite):
    return [t for ts in suite.values() for t in ts] + make_repo_api_extra_dev()[0]


def test_driver_doc_guard_end_to_end_blocks_a_stage_that_breaks_reading(tmp_path, monkeypatch, capsys) -> None:
    suite = make_repo_api_suite()
    locked_ids = {t.task_id for t in suite["locked"]}
    # Stage 0's tune (level 1) still reads the API; stage 1's (level 2) does not.
    backbone = ReadingBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]}, break_level=2)
    scored: list[list[str]] = []

    def spy(driver, mp):
        # Every task the gates and the doc guard score (not the locked reports).
        real_measure = driver._measure_task_checks
        real_build = driver._build_runner

        def measure(bb, tasks, verifier, args):
            scored.append([t.task_id for t in tasks])
            return real_measure(bb, tasks, verifier, args)

        def build(*a, **kw):
            runner = real_build(*a, **kw)
            gate = runner.gate_eval

            def gate_eval(bb, tasks):
                scored.append([t.task_id for t in tasks])
                return gate(bb, tasks)

            runner.gate_eval = gate_eval
            return runner

        mp.setattr(driver, "_measure_task_checks", measure)
        mp.setattr(driver, "_build_runner", build)

    saved, cfg = _main(
        tmp_path, monkeypatch, backbone, "--doc-guard", "--repetition-penalty", "1.0", spy=spy
    )
    printed = capsys.readouterr().out

    assert cfg.repetition_penalty == 1.0 and cfg.model_id == "Qwen/Qwen2.5-Coder-7B-Instruct"
    conf = saved["config"]
    assert conf["architecture"] == "dense_qwen25_coder_7b_locked"
    assert conf["repetition_penalty"] == 1.0 and conf["generation_config_repetition_penalty"] == 1.1
    assert conf["doc_guard"] is True and conf["frozen_only"] is False
    assert conf["doc_guard_config"]["n_checks"] == 40

    # Frozen: reads everything with the API, recalls nothing without it.
    frozen = saved["doc_guard"]["frozen"]
    assert (frozen["api100"]["passed"], frozen["api100"]["total"]) == (40, 40)
    assert frozen["api100"]["by_stage"] == {"0": [28, 28], "1": [12, 12]}
    assert (frozen["api0"]["passed"], frozen["api0"]["total"]) == (0, 40)
    assert saved["frozen_locked"]["summary"]["passed_checks"] == 0
    assert saved["frozen_locked_api100"]["summary"]["passed_checks"] == 24

    nme = saved["nme"]
    (a0,) = nme["stage_history"][0]["sleep_cycles"][0]["tune_attempts"]
    (a1,) = nme["stage_history"][1]["sleep_cycles"][0]["tune_attempts"]
    assert a0["status"] == "promoted" and a0["doc_guard"]["accepted"]
    assert a0["doc_guard"]["candidate_passed"] == 40
    assert a1["edit_gate"]["accepted"] and a1["promotion"]["accepted"]
    assert a1["status"] == "promotion_rollback" and a1["reason"] == "doc_guard_drop>0.050"
    assert a1["doc_guard"]["candidate_passed"] == 0
    assert nme["final_active_adapter"] == "v1"
    # The 100%-context locked report: after each stage and final, never gated.
    assert [st["locked_api100"]["summary"]["passed_checks"] for st in nme["stage_history"]] == [12, 24]
    assert nme["locked_api100"]["summary"]["passed_checks"] == 24
    assert nme["doc_guard_final"]["passed"] == 40 and nme["doc_guard_final"]["adapter"] == "v1"
    assert saved["comparisons"]["nme_vs_frozen_api100"]["mean_delta"] == 0.0
    assert "doc guard frozen v0, API in prompt: 40/40 checks (s0 28/28 s1 12/12)" in printed
    assert "doc_guard=doc_guard_drop>0.050" in printed

    # No locked task ever reached a gate or the doc guard.
    assert scored and not any(set(ids) & locked_ids for ids in scored)


class RecordingBackbone(ReadingBackbone):
    """Records every generate call: the batch of prompts and the kwargs."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls: list[tuple[tuple[str, ...], tuple]] = []

    def generate(self, prompts, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        self.calls.append((tuple(plist), tuple(sorted(kw.items()))))
        return super().generate(plist, **kw)


API_MARK = "Repository API you must use"
FLAG_OFF_KEYS = {
    "base_retention", "comparisons", "config", "elapsed_seconds", "environment",
    "frozen_locked", "load_seconds", "nme", "suite", "vram_after_load",
}


def test_driver_doc_guard_leaves_every_other_generate_call_unchanged(tmp_path, monkeypatch) -> None:
    """Flags off, a run makes the same calls as before the doc guard existed;
    flags on, it only adds calls that carry the API source (the 0%-context
    locked evaluation and every gate call stay byte-identical)."""
    suite = make_repo_api_suite()
    runs = {}
    for name, flags in (("off", ()), ("on", ("--doc-guard", "--doc-guard-log-all"))):
        # The doc guard always passes here, so both runs take the same decisions.
        bb = RecordingBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]}, break_level=99)
        # As in the v0.3 recipe: raw pytest output in retry prompts carries
        # timings and temp paths (--normalize-feedback) and set-ordered diffs
        # (--verifier-hash-seeds) that differ run to run.
        saved, _cfg = _main(
            tmp_path / name, monkeypatch, bb, "--extended-dev", "--log-gate-rows",
            "--normalize-feedback", "--verifier-hash-seeds", "0", *flags,
        )
        runs[name] = (bb.calls, saved)
    off_calls, off_saved = runs["off"]
    on_calls, on_saved = runs["on"]

    # Flags off: API source only in wake (stream-solve) prompts, which also
    # show visible tests; no new summary sections.
    for prompts, _kw in off_calls:
        for prompt in prompts:
            assert API_MARK not in prompt or "Visible tests" in prompt
    assert set(off_saved) == FLAG_OFF_KEYS
    assert "locked_api100" not in off_saved["nme"] and "doc_guard_final" not in off_saved["nme"]
    assert all("locked_api100" not in st for st in off_saved["nme"]["stage_history"])

    # Flags on: dropping the calls that carry held-out API context leaves
    # exactly the flag-off calls, in order, batch for batch, kwargs included.
    def is_doc_call(call):
        return any(API_MARK in p and "Visible tests" not in p for p in call[0])

    added = [c for c in on_calls if is_doc_call(c)]
    rest = [c for c in on_calls if not is_doc_call(c)]
    # One added call has no API source: the frozen model on the doc-guard
    # tasks as the gates see them (report-only), right after its 100% twin.
    doc_names = {
        f"Required function: {t.function_name}\n"
        for t in _load_driver()._doc_guard_tasks(suite)
    }
    api0 = [
        i for i, (prompts, _kw) in enumerate(rest)
        if len(prompts) == len(doc_names) and {n for n in doc_names for p in prompts if n in p} == doc_names
    ]
    assert len(api0) == 1
    del rest[api0[0]]
    assert rest == off_calls
    assert added and all(all(API_MARK in p for p in c[0]) for c in added)
    def untimed(rows):
        return [{k: v for k, v in r.items() if k != "generation_seconds"} for r in rows]

    # The 0%-context locked results, frozen and final, are the same rows.
    assert untimed(on_saved["frozen_locked"]["rows"]) == untimed(off_saved["frozen_locked"]["rows"])
    assert untimed(on_saved["nme"]["rows"]) == untimed(off_saved["nme"]["rows"])


def test_driver_frozen_only_measures_and_stops(tmp_path, monkeypatch, capsys) -> None:
    suite = make_repo_api_suite()
    backbone = ReadingBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]}, break_level=2)
    saved, cfg = _main(tmp_path, monkeypatch, backbone, "--frozen-only", "--doc-guard")
    printed = capsys.readouterr().out
    assert cfg.repetition_penalty is None
    assert saved["config"]["frozen_only"] is True and saved["config"]["repetition_penalty"] is None
    assert "nme" not in saved and "comparisons" not in saved
    assert backbone.tune_calls == [] and backbone.attempts == {}  # no stream solve, no sleep
    assert saved["frozen_locked"]["summary"]["n_tasks"] == 6
    assert saved["frozen_locked_api100"]["summary"]["passed_checks"] == 24
    assert saved["doc_guard"]["frozen"]["api100"]["passed"] == 40
    assert saved["doc_guard"]["frozen"]["api0"]["passed"] == 0
    assert "elapsed_seconds" in saved
    assert "frozen baseline" in printed
    assert not (tmp_path / "run" / "idle_sleep_state").exists()


def test_driver_doc_guard_keeps_practice_away_from_extra_dev(tmp_path, monkeypatch) -> None:
    """Without --extended-dev the extra dev tasks still join the leak guard
    once they are doc-guard tasks."""
    driver = _load_driver()
    seen = {}

    def fake_generate(backbone, stage, verifier, *, heldout_tasks, **_kw):
        seen["ids"] = {t.task_id for t in heldout_tasks}
        raise _Stop

    monkeypatch.setattr(driver, "generate_practice_tasks", fake_generate)
    suite = make_repo_api_suite()
    extra_ids = {t.task_id for t in make_repo_api_extra_dev()[0]}
    for doc_guard, expected in ((False, False), (True, True)):
        args = SimpleNamespace(
            seed=0, batch_size=2, doc_guard=doc_guard, extended_dev=False,
            practice_tasks=2, practice_mode="member",
        )
        with pytest.raises(_Stop):
            driver._generate_practice_episodes(None, suite, None, args, 0, tmp_path / "e.jsonl", [])
        assert (extra_ids <= seen["ids"]) is expected


# ---------------------------------------------------------------------------
# Backbone: repetition penalty reaches generate
# ---------------------------------------------------------------------------
class _GenTok:
    pad_token_id = 0
    eos_token = "~"
    eos_token_id = 1
    chat_template = None
    padding_side = "right"

    def __call__(self, prompts, **_kw):
        n = len(prompts)
        return {"input_ids": torch.ones((n, 3), dtype=torch.long),
                "attention_mask": torch.ones((n, 3), dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        return "out"


class _GenLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.config = SimpleNamespace(use_cache=False)
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.cat([kwargs["input_ids"], torch.full((kwargs["input_ids"].shape[0], 2), 5)], dim=1)


@pytest.mark.parametrize("penalty, expected", [(None, "absent"), (1.0, 1.0), (1.1, 1.1)])
def test_backbone_generate_passes_the_configured_repetition_penalty(penalty, expected) -> None:
    model = _GenLM()
    bb = HybridLlmBackbone(
        model, _GenTok(), HybridBackboneConfig(repetition_penalty=penalty), {},
        device=torch.device("cpu"),
    )
    assert bb.generate(["a", "b"], max_new_tokens=2, batch_size=4) == ["out", "out"]
    (call,) = model.calls
    assert call.get("repetition_penalty", "absent") == expected
    assert HybridBackboneConfig().repetition_penalty is None
