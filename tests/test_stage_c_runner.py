"""Runner options for a stage that replaces an earlier one: extra doc-guard
parts, the per-block learning-rate reference and the supersede step (CPU: the
fake and the tiny backbones of the other runner tests)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from nme.idle_sleep import IdleSleepConfig, IdleSleepRunner, append_episode, doc_following_gate
from test_doc_guard import REFERENCE, _doc_eval, _learned
from test_idle_sleep import IDLE, FakeBackbone, flat_retention, make_episode, make_rows, make_task
from test_stage_isolation import QA, _build, _episode, _task, _Tok
from test_stage_routing import GENERAL_PAIR, R0, R1

# ---------------------------------------------------------------------------
# doc_guard_extra: extra parts of the doc guard
# ---------------------------------------------------------------------------
PART_REFERENCE = {"passed": 25, "total": 28, "pass_rate": 25 / 28}
TWO_CHECKS = 2 / 28


def _part(passed: int) -> dict:
    return {
        "passed": passed, "total": 28, "pass_rate": passed / 28,
        "rows": [{"task_id": "part0", "code": "y"}],
    }


def _guard_runner(tmp_path, backbone=None, *, extra=None, main=None, outcome=_learned,
                  coding_probe_eval=None, **config_kwargs):
    cfg_values = dict(tune_steps=2, tune_attempts=2, bootstrap_samples=300)
    cfg_values.update(config_kwargs)
    return IdleSleepRunner(
        backbone or FakeBackbone(rank=2),
        config=IdleSleepConfig(
            state_dir=tmp_path / "state", episodes_path=tmp_path / "episodes.jsonl", **cfg_values
        ),
        gate_eval=lambda bb, tasks: make_rows(tasks, lambda t, n: outcome(bb, t, n)),
        retention_eval=lambda bb: flat_retention({}),
        gate_tasks_by_stage={0: [make_task("dev0", ("test_base", "test_learned"))]},
        probation_tasks_by_stage={0: [make_task("prob0", ("test_base", "test_learned"))]},
        resource_probe=lambda: IDLE,
        coding_probe_eval=coding_probe_eval,
        doc_guard_eval=main or (lambda bb: {"pass_rate": 0.95}),
        doc_guard_reference=REFERENCE,
        doc_guard_extra=extra,
    )


@pytest.mark.parametrize("extra", [None, {}])
def test_doc_guard_decision_without_parts_is_the_same_record(tmp_path, extra) -> None:
    """Byte for byte (key order included) the record of a runner that never
    had parts."""
    runner = _guard_runner(tmp_path, extra=extra, log_gate_rows=True)
    runner.doc_guard_eval = _doc_eval({0.0: 0.875}, [])
    measured = runner._doc_guard_measure()
    assert "parts" not in measured
    assert json.dumps(runner._doc_guard_decision(measured, gated=True)) == (
        '{"accepted": false, "reason": "doc_guard_drop>0.050", "stats": '
        '{"reference_pass_rate": 0.95, "candidate_pass_rate": 0.875, '
        '"drop": 0.07499999999999996, "tolerance": 0.05}, "gated": true, '
        '"reference_pass_rate": 0.95, "candidate_pass_rate": 0.875, "reference_passed": 38, '
        '"reference_total": 40, "reference_by_stage": {"0": [27, 28], "1": [11, 12]}, '
        '"candidate_passed": 35, "candidate_total": 40, '
        '"candidate_by_stage": {"0": [24, 28], "1": [0, 12]}, '
        '"candidate_task_checks": {"dev0": [4, 4]}, '
        '"candidate_rows": [{"task_id": "dev0", "code": "x"}]}'
    )
    assert runner._doc_guard_decision(None, gated=True) is None


@pytest.mark.parametrize("reference", [28, 25, 20])
def test_doc_guard_part_tolerance_is_two_checks_of_28(tmp_path, reference) -> None:
    runner = _guard_runner(
        tmp_path, extra={"new_doc": (lambda bb: {}, _part(reference), TWO_CHECKS)}
    )

    def decide(passed):
        return runner._doc_guard_decision(
            {"pass_rate": 0.95, "parts": {"new_doc": _part(passed)}}, gated=True
        )

    ok = decide(reference - 2)
    assert ok["accepted"] and ok["reason"] == "doc_guard_ok"
    assert ok["parts"]["new_doc"]["accepted"]
    bad = decide(reference - 3)
    assert not bad["accepted"] and bad["reason"] == "new_doc:doc_guard_drop>0.071"
    assert bad["main"] == {"accepted": True, "reason": "doc_guard_ok"}
    part = bad["parts"]["new_doc"]
    assert not part["accepted"] and part["reason"] == "doc_guard_drop>0.071" and part["gated"]
    assert (part["reference_passed"], part["candidate_passed"]) == (reference, reference - 3)
    # The rounded decimal would make it one check: hence a tolerance in checks.
    assert not doc_following_gate(
        reference / 28, (reference - 2) / 28, tolerance=0.0714
    ).accepted


def test_doc_guard_parts_and_the_main_guard_must_all_pass(tmp_path) -> None:
    runner = _guard_runner(tmp_path, extra={
        "a": (lambda bb: {}, PART_REFERENCE, TWO_CHECKS),
        "b": (lambda bb: {}, None, TWO_CHECKS),  # no reference: fails closed
    })
    good, low = _part(25), _part(10)

    def decide(main_rate, parts):
        return runner._doc_guard_decision({"pass_rate": main_rate, "parts": parts}, gated=False)

    out = decide(0.95, {"a": good, "b": good})
    assert not out["accepted"] and out["reason"] == "b:doc_guard_unavailable"
    assert out["parts"]["a"]["accepted"] and not out["gated"]
    runner.doc_guard_extra["b"] = (lambda bb: {}, dict(PART_REFERENCE), TWO_CHECKS)
    assert decide(0.95, {"a": good, "b": good})["accepted"]
    # A part that was not measured fails closed too.
    assert decide(0.95, {"a": good})["reason"] == "b:doc_guard_unavailable"
    # Parts passing do not rescue the main guard; every failure is named.
    out = decide(0.5, {"a": good, "b": good})
    assert not out["accepted"] and out["reason"] == "doc_guard_drop>0.050"
    assert out["main"] == {"accepted": False, "reason": "doc_guard_drop>0.050"}
    out = decide(0.5, {"a": low, "b": good})
    assert out["reason"] == "doc_guard_drop>0.050; a:doc_guard_drop>0.071"
    with pytest.raises(ValueError, match="needs doc_guard_eval"):
        IdleSleepRunner(
            FakeBackbone(rank=2), config=runner.config, gate_eval=lambda b, t: [],
            retention_eval=lambda b: {}, gate_tasks_by_stage={}, resource_probe=None,
            doc_guard_extra={"a": (lambda bb: {}, PART_REFERENCE, TWO_CHECKS)},
        )


@pytest.mark.parametrize("log_rows", [False, True])
def test_runner_doc_guard_part_blocks_a_promotion(tmp_path, log_rows) -> None:
    calls: list = []

    def main(bb):
        calls.append(("main", bb.weight))
        return {"pass_rate": 0.95, "rows": [{"task_id": "dev0", "code": "x"}]}

    def part(bb):
        calls.append(("part", bb.weight))
        return _part(10)

    def probe(bb):
        calls.append(("probe", bb.weight))
        return {"pass_rate": 0.9}

    runner = _guard_runner(
        tmp_path, main=main, extra={"new_doc": (part, PART_REFERENCE, TWO_CHECKS)},
        coding_probe_eval=probe, log_gate_rows=log_rows,
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    for attempt in record["tune_attempts"]:
        assert attempt["promotion"]["accepted"] and attempt["status"] == "promotion_rollback"
        assert attempt["reason"] == "new_doc:doc_guard_drop>0.071"
        doc = attempt["doc_guard"]
        assert doc["gated"] and not doc["accepted"] and doc["main"]["accepted"]
        # Part rows are logged under the main guard's rule.
        assert ("candidate_rows" in doc) is log_rows
        assert ("candidate_rows" in doc["parts"]["new_doc"]) is log_rows
        assert "coding_probe" not in attempt
    # Active adapter's probe, then each candidate's guard, main part first.
    assert calls == [("probe", 0.0)] + [("main", 1.0), ("part", 1.0)] * 2
    assert record["active_after"] == "v0"
    json.dumps(record)


def test_runner_doc_guard_parts_are_measured_where_the_main_guard_is(tmp_path) -> None:
    never = lambda bb, task, name: name == "test_base"  # noqa: E731 - no dev gain
    for log_all in (False, True):
        calls: list[float] = []

        def part(bb):
            calls.append(bb.weight)
            return _part(10)

        root = tmp_path / str(log_all)
        runner = _guard_runner(
            root, outcome=never, extra={"new_doc": (part, PART_REFERENCE, TWO_CHECKS)},
            doc_guard_log_all=log_all, log_gate_rows=True,
        )
        append_episode(root / "episodes.jsonl", make_episode("stream0"))
        record = runner.run_once()
        assert [a["status"] for a in record["tune_attempts"]] == ["edit_rejected"] * 2
        assert calls == ([1.0, 1.0] if log_all else [])
        for attempt in record["tune_attempts"]:
            assert "reason" not in attempt and ("doc_guard" in attempt) is log_all
            if log_all:
                part_doc = attempt["doc_guard"]["parts"]["new_doc"]
                assert not part_doc["gated"] and not part_doc["accepted"]
                assert part_doc["candidate_rows"] == [{"task_id": "part0", "code": "y"}]


def test_runner_doc_guard_parts_also_guard_structural_edits(tmp_path) -> None:
    runner = _guard_runner(
        tmp_path, allow_grow=True, max_rank=4,
        extra={"new_doc": (
            lambda bb: _part(10 if bb.rank == 4 else 25), PART_REFERENCE, TWO_CHECKS
        )},
    )
    append_episode(tmp_path / "episodes.jsonl", make_episode("stream0"))
    record = runner.run_once()
    assert record["tune_attempts"][0]["status"] == "promoted"
    assert record["grow"]["status"] == "promotion_rollback"
    assert record["grow"]["reason"] == "new_doc:doc_guard_drop>0.071"


# ---------------------------------------------------------------------------
# Three routed stages on the tiny real backbone
# ---------------------------------------------------------------------------
R2 = ("record loader qr load_records is_replayable", "ststst")
R2_REVISIT = ("record loader uv load_records is_replayable", "wxwxwx")
PAIRS = {0: R0, 1: R1, 2: R2}
PROBES = [
    "summarize read_episodes episode log",  # stage 0 words
    "AdapterStore adapter store next",  # stage 1 words
    "load_records record loader next",  # stage 2 words
    "numbers threshold general",  # general words
]


def _need_steps(bb, task) -> bool:
    """``dev{s}`` passes once ``s + 1`` four-step tunes were kept."""
    return bb._step_counter >= 4 * (1 + int(task.task_id[-1]))


def _route3(tmp_path, name: str, *, rank: int = 2, gate_ok=_need_steps, on_gate=None,
            guards=None, **overrides):
    bb = _build(rank=rank)

    def gate_eval(backbone, tasks):
        if on_gate is not None:
            on_gate(backbone)
        return [
            {"task_id": t.task_id, "outcomes": [["test_x", bool(gate_ok(backbone, t))]], "code": "c"}
            for t in tasks
        ]

    cfg = IdleSleepConfig(
        state_dir=tmp_path / name / "state", episodes_path=tmp_path / name / "ep.jsonl",
        tune_steps=4, tune_attempts=1, lr=2e-2, bootstrap_samples=200, max_seq_len=64,
        stage_isolation="route", old_stage_pairs="drop", isolation_rank=rank,
        isolation_max_rank=16, distill_weight=1.0, distill_topk=8, **overrides,
    )
    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=gate_eval,
        retention_eval=lambda _b: {"capability_error": 0.0, "capability_correct_nll": 0.05},
        gate_tasks_by_stage={s: [_task(f"dev{s}", "test_x")] for s in (0, 1, 2)},
        replay_pairs=QA, resource_probe=None, general_distill_pairs=[GENERAL_PAIR],
        **(guards or {}),
    )
    return bb, runner


def _sleep(runner, stage: int, pair=None) -> dict:
    append_episode(runner.config.episodes_path, _episode(f"s{stage}", stage, pair or PAIRS[stage]))
    record = runner.run_once(check_resources=False)
    assert record["stage"] == stage
    return record


# ---------------------------------------------------------------------------
# isolation_lr_reference
# ---------------------------------------------------------------------------
# Stages promoted before stage 2, for each way a run can reach it: none (stage
# 2 is the first block of the zero v0), two (rank 8 -> 12), one (rank 4 -> 8).
STARTS = {"no_block": (), "two_blocks": (0, 1), "one_block": (1,)}


@pytest.mark.parametrize("reference", ["block", "pregrow"])
@pytest.mark.parametrize("start", sorted(STARTS))
def test_isolation_lr_reference_sets_the_new_blocks_step(tmp_path, monkeypatch, start, reference) -> None:
    lr, alpha, rank = 2e-2, 8.0, 4
    # dev{s} only needs its own stage's tune, whichever stages ran before it.
    need = {s: 4 * (i + 1) for i, s in enumerate((*STARTS[start], 2))}
    bb, runner = _route3(
        tmp_path, start, rank=rank, isolation_lr_reference=reference,
        gate_ok=lambda b, t: b._step_counter >= need.get(int(t.task_id[-1]), 0),
    )
    steps: list[float] = []
    real_tune = bb.tune

    def spy(pairs, **kw):
        # First-order size of the function step per lora_B update.
        steps.append(bb.wrappers["q_proj"].scale * kw["lr"] * kw.get("lora_b_lr_scale", 1.0))
        return real_tune(pairs, **kw)

    monkeypatch.setattr(bb, "tune", spy)
    for stage in STARTS[start]:
        assert _sleep(runner, stage)["promoted"]
    attempt = _sleep(runner, 2)["tune_attempts"][0]
    assert attempt["status"] == "promoted"
    isolation = attempt["isolation"]
    n_before = rank * len(STARTS[start])
    assert isolation["block"] == {"stage": 2, "start": n_before, "end": n_before + rank}

    fresh = alpha * lr / rank
    grown = n_before + rank
    if reference == "block":
        # Every block of every start steps like a fresh rank-4 adapter.
        assert steps == pytest.approx([fresh] * len(steps))
        assert isolation["effective_step_vs_fresh_block"] == 1.0
    else:
        # Today's rule: a third block moves half as far as the first two.
        assert steps[-1] == pytest.approx(fresh / 2 if start == "two_blocks" else fresh)
        assert "effective_step_vs_fresh_block" not in isolation
    if start == "no_block":
        assert not isolation["applied"]
        assert not {"lora_b_lr_scale", "effective_step_ratio"} & set(isolation)
        return
    vs_fresh = isolation["lora_b_lr_scale"] * rank / grown
    want = {
        ("block", "two_blocks"): (3.0, 2.0, 1.0),
        ("block", "one_block"): (2.0, 1.0, 1.0),
        ("pregrow", "two_blocks"): (1.5, 1.0, 0.5),
        ("pregrow", "one_block"): (2.0, 1.0, 1.0),
    }[reference, start]
    assert (isolation["lora_b_lr_scale"], isolation["effective_step_ratio"], vs_fresh) == (
        pytest.approx(want)
    )
    assert isolation["lora_b_lr"] == pytest.approx(lr * want[0])


def test_isolation_lr_reference_is_opt_in_and_checked(tmp_path) -> None:
    assert IdleSleepConfig().isolation_lr_reference == "pregrow"
    with pytest.raises(ValueError, match="unknown isolation_lr_reference"):
        _route3(tmp_path, "unknown", isolation_lr_reference="rank")
    with pytest.raises(ValueError, match="needs isolation_lr_compensation"):
        _route3(
            tmp_path, "off", isolation_lr_reference="block", isolation_lr_compensation=False
        )


# ---------------------------------------------------------------------------
# supersede_step and the serve map
# ---------------------------------------------------------------------------
OWN = {
    0: (1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    1: (0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    2: (0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
}
BASE = (0.0,) * 6
ROUTED = [OWN[0], OWN[1], OWN[2], BASE]


def _state_files(runner) -> dict[str, str]:
    root = runner.store.root
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file() and p != runner.store.history_path
    }


def _superseded(bb) -> bool:
    """Stage 0's prompts no longer get stage 0's own block."""
    return bb.rank == 6 and bb.route_masks(PROBES)[0] != OWN[0]


def _guards(seen: list, *, fails: str | None = None) -> dict:
    """Every guard, each recording (its name, the masks it was scored under);
    ``fails`` names the one that drops once stage 0 is superseded."""

    def evaluate(name: str, ok: dict, low: dict):
        def run(bb):
            seen.append((name, bb.route_masks(PROBES)))
            return dict(low if fails == name and _superseded(bb) else ok)
        return run

    return dict(
        doc_guard_eval=evaluate("doc", {"pass_rate": 0.95}, {"pass_rate": 0.5}),
        doc_guard_reference=REFERENCE,
        doc_guard_extra={
            "new_doc": (evaluate("part", _part(25), _part(10)), PART_REFERENCE, TWO_CHECKS)
        },
        coding_probe_eval=evaluate("probe", {"pass_rate": 0.9}, {"pass_rate": 0.1}),
    )


def test_supersede_step_scores_both_serve_modes_and_changes_no_state(tmp_path) -> None:
    seen: list = []
    bb, runner = _route3(
        tmp_path, "both", guards=_guards(seen), log_gate_rows=True,
        on_gate=lambda b: seen.append(("gate", b.route_masks(PROBES))),
    )
    for stage in (0, 1, 2):
        assert _sleep(runner, stage)["promoted"]
    assert bb.route_masks(PROBES) == ROUTED
    files, weights = _state_files(runner), bb.snapshot_adapter()
    history = runner.store.read_history()

    records = {}
    for serve, target, mask in (("base", None, BASE), ("new", "2", OWN[2])):
        seen.clear()
        record = records[serve] = runner.supersede_step(0, 2, serve)
        assert record["event"] == "supersede_step" and record["action"] == "supersede"
        assert (record["stage"], record["superseded_stage"], record["serve"]) == (2, 0, serve)
        # Like evaluate_only: the verdict is recorded, nothing is promoted.
        assert record["status"] == "would_promote" and record["accepted"] is False
        assert "reason" not in record
        assert record["serve_map_before"] == {} and record["serve_map"] == {"0": target}
        assert record["active_before"] == record["active_after"] == "v3"
        # Stage 0 is out of the gate set; the others must not regress.
        assert record["dev_task_ids"] == ["dev1", "dev2"]
        assert record["edit_gate"]["accepted"] and record["edit_gate"]["reason"] == "non_inferior"
        assert record["edit_gate"]["stats"]["n"] == 2
        assert [r["task_id"] for r in record["candidate_dev_rows"]] == ["dev1", "dev2"]
        assert [r["task_id"] for r in record["active_dev_rows"]] == ["dev1", "dev2"]
        assert record["doc_guard"]["gated"] and record["doc_guard"]["accepted"]
        assert record["doc_guard"]["parts"]["new_doc"]["accepted"]
        assert record["coding_probe"]["accepted"]
        assert record["route_counts"]["0"] > 0  # counted by routed class, not by server
        # Every gate scored the candidate serve map, which changes label "0" only
        # (the active adapter's rows and probe were cached at its promotion).
        assert seen == [
            (name, [mask, OWN[1], OWN[2], BASE]) for name in ("gate", "doc", "part", "probe")
        ]
        # The previous serve state is back: masks, weights and state files.
        assert bb.route_masks(PROBES) == ROUTED and runner._serve_map == {}
        assert _state_files(runner) == files
        assert not (runner.store.root / "serve_map.json").exists()
        for key, (a, b) in bb.snapshot_adapter().layers.items():
            assert torch.equal(a, weights.layers[key][0]) and torch.equal(b, weights.layers[key][1])
        assert runner.store.active_info()["active"] == "v3"
    assert runner.store.read_history() == history + [records["base"], records["new"]]

    # The masks are what the forward pass uses: a redirected stage-0 prompt
    # scores like stage 2's block forced on, a retired one like the base.
    pair = [(PROBES[0], "cdcd")]
    for serve_map, forced in (({"0": "2"}, OWN[2]), ({"0": None}, BASE), ({}, OWN[0])):
        with runner.serving(serve_map):
            served = bb.score_examples(pair)["loss"]
        with bb.fixed_rank_mask(forced):
            assert served == pytest.approx(bb.score_examples(pair)["loss"], abs=1e-6)


@pytest.mark.parametrize("fails, status, reason, scored", [
    ("gate", "edit_rejected", "mean_regression", ["doc", "part"]),
    ("doc", "promotion_rollback", "doc_guard_drop>0.050", ["doc", "part"]),
    ("part", "promotion_rollback", "new_doc:doc_guard_drop>0.071", ["doc", "part"]),
    ("probe", "promotion_rollback", "coding_probe_drop>0.050", ["doc", "part", "probe"]),
])
def test_supersede_step_is_blocked_by_each_gate(tmp_path, fails, status, reason, scored) -> None:
    seen: list = []
    bb, runner = _route3(
        tmp_path, fails, guards=_guards(seen, fails=fails),
        gate_ok=lambda b, t: _need_steps(b, t) and not (
            fails == "gate" and t.task_id == "dev1" and _superseded(b)
        ),
    )
    for stage in (0, 1, 2):
        assert _sleep(runner, stage)["promoted"]
    seen.clear()
    record = runner.supersede_step(0, 2, "new")
    assert record["status"] == status and record["reason"] == reason
    assert record["accepted"] is False and "candidate_dev_rows" not in record
    # The guard is read whatever the dev gate said, but then gates nothing;
    # the coding probe only runs on a candidate everything else accepted.
    assert [name for name, _masks in seen] == scored
    assert record["doc_guard"]["gated"] is (fails != "gate")
    assert ("coding_probe" in record) is (fails == "probe")
    assert bb.route_masks(PROBES) == ROUTED


def test_supersede_step_restores_the_serve_map_when_a_gate_raises(tmp_path) -> None:
    def explode(bb):
        if _superseded(bb):
            raise RuntimeError("out of memory")

    bb, runner = _route3(tmp_path, "raise", on_gate=explode)
    for stage in (0, 1, 2):
        _sleep(runner, stage)
    history = runner.store.read_history()
    with pytest.raises(RuntimeError, match="out of memory"):
        runner.supersede_step(0, 2, "base")
    assert bb.route_masks(PROBES) == ROUTED and runner.store.read_history() == history


def test_supersede_step_needs_a_promoted_new_stage_and_valid_arguments(tmp_path) -> None:
    seen: list = []
    bb, runner = _route3(
        tmp_path, "rejected", guards=_guards(seen),
        gate_ok=lambda b, t: t.task_id != "dev2" and _need_steps(b, t),
    )
    for stage in (0, 1, 2):
        _sleep(runner, stage)
    assert bb.rank == 4  # stage 2 was rejected: nothing replaces stage 0
    seen.clear()
    for serve in ("base", "new"):
        record = runner.supersede_step(0, 2, serve)
        assert record["status"] == "edit_rejected" and record["reason"] == "new_stage_not_promoted"
        assert "edit_gate" not in record and "doc_guard" not in record
    assert seen == []
    with pytest.raises(ValueError, match="unknown serve mode"):
        runner.supersede_step(0, 1, "old")
    for old, new in ((1, 1), (2, 1)):
        with pytest.raises(ValueError, match="only an earlier stage"):
            runner.supersede_step(old, new, "base")
    plain = _guard_runner(tmp_path / "plain")
    with pytest.raises(ValueError, match='needs stage_isolation="route"'):
        plain.supersede_step(0, 1, "base")
    with pytest.raises(ValueError, match='needs stage_isolation="route"'):
        plain.set_serve_map({"0": None})


def test_run_once_never_sees_supersedes(tmp_path, monkeypatch) -> None:
    """Stage 2's own cycles keep the stage-0 dev tasks in their gate set,
    whether or not a supersede step was scored in between."""

    def run(name: str, supersede: bool):
        need = {"dev0": 4, "dev1": 8, "dev2": 12}
        _bb, runner = _route3(
            tmp_path, name, gate_ok=lambda b, t: b._step_counter >= need[t.task_id]
        )
        real, gate_sets, passed = runner._seen_tasks, [], []

        def spy(stage, **kw):
            out = real(stage, **kw)
            gate_sets.append([t.task_id for t in out[0]])
            passed.append(kw)
            return out

        monkeypatch.setattr(runner, "_seen_tasks", spy)
        for stage in (0, 1):
            _sleep(runner, stage)
        cycles = []
        for pair, steps in ((R2, 12), (R2_REVISIT, 16)):
            need["dev2"] = steps  # the revisit has something left to improve
            gate_sets.clear()
            passed.clear()
            cycles.append(_sleep(runner, 2, pair))
            assert gate_sets == [["dev0", "dev1", "dev2"]] and passed == [{}]
            if supersede:
                for serve in ("base", "new"):
                    runner.supersede_step(0, 2, serve)
                assert gate_sets[1:] == [["dev1", "dev2"]] * 2
        return cycles

    with_step, without = run("with", True), run("without", False)
    for a, b in zip(with_step, without):
        (x,), (y,) = a["tune_attempts"], b["tune_attempts"]
        assert x["edit_gate"]["stats"]["previous_stages"]["n_tasks"] == 2
        assert x["dev_tasks_seen"] == 3 and x["status"] == "promoted"
        for key in ("edit_gate", "promotion", "isolation", "route_counts"):
            assert x[key] == y[key], key
        assert a["router"] == b["router"] and a["active_after"] == b["active_after"]
    # There is no config-level switch a cycle could pick up.
    assert "supersedes" not in {f.name for f in fields(IdleSleepConfig)}


def test_seen_tasks_supersedes_drops_only_the_named_earlier_stage(tmp_path) -> None:
    _bb, runner = _route3(tmp_path, "seen")

    def dev(stage, **kw):
        seen, new, old, *_ = runner._seen_tasks(stage, **kw)
        return [[t.task_id for t in part] for part in (seen, new, old)]

    assert dev(2) == [["dev0", "dev1", "dev2"], ["dev2"], ["dev0", "dev1"]]
    assert dev(2, supersedes=((2, 0),)) == [["dev1", "dev2"], ["dev2"], ["dev1"]]
    # A pair of another stage's cycle changes nothing.
    assert dev(1, supersedes=((2, 0),)) == dev(1) == [["dev0", "dev1"], ["dev1"], ["dev0"]]


def test_serve_map_is_persisted_only_when_set_and_recorded_with_the_router(tmp_path) -> None:
    bb, runner = _route3(tmp_path, "persist")
    path = runner.store.root / "serve_map.json"
    for stage in (0, 1, 2):
        record = _sleep(runner, stage)
        # Without a map: no file and no extra key in the router record.
        assert set(record["router"]) == {
            "classes", "n_terms", "fingerprint", "stage_blocks", "caches_cleared",
        }
    assert not path.exists()

    decision = runner.supersede_step(0, 2, "new")
    router = runner.set_serve_map(decision["serve_map"])
    assert router["serve_map"] == {"0": "2"} == json.loads(path.read_text())
    # Results cached under the old map are dropped.
    assert router["caches_cleared"] is True and runner._row_cache == {}
    assert bb.route_masks(PROBES) == [OWN[2], OWN[1], OWN[2], BASE]
    # A fresh runner on the same state serves the same way, and a further
    # decision starts from the adopted map.
    bb2 = _build(rank=2)
    again = IdleSleepRunner(
        bb2, config=runner.config, gate_eval=runner.gate_eval, retention_eval=lambda b: {},
        gate_tasks_by_stage=runner.gate_tasks_by_stage, replay_pairs=QA, resource_probe=None,
        general_distill_pairs=[GENERAL_PAIR],
    )
    record = again.supersede_step(1, 2, "base")
    assert record["router"]["serve_map"] == record["serve_map_before"] == {"0": "2"}
    assert record["serve_map"] == {"0": "2", "1": None}
    assert bb2.route_masks(PROBES) == [OWN[2], OWN[1], OWN[2], BASE]

    # An empty map removes the file; a stage without a block is refused.
    router = runner.set_serve_map({})
    assert not path.exists() and "serve_map" not in router
    assert bb.route_masks(PROBES) == ROUTED
    with pytest.raises(RuntimeError, match="without a block"):
        runner.set_serve_map({"0": "5"})
    with pytest.raises(RuntimeError, match="without a block"), runner.serving({"0": "5"}):
        pass
    assert not path.exists() and bb.route_masks(PROBES) == ROUTED
    for text, message in (("[1]", "unreadable"), ('{"0": "x"}', "unreadable"),
                          ('{"0": "5"}', "without a block")):
        path.write_text(text)
        with pytest.raises(RuntimeError, match=message):
            runner._install_router()


def test_serve_map_keeps_one_cartridge_slot_per_row(tmp_path) -> None:
    """The map swaps which stage's slot a row gets, so a cartridge backbone
    (one slot per row, two raise) serves both modes."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from nme import kv_cartridge as kc
    from nme.hybrid_backbone import HybridBackboneConfig

    kc.register_cartridge_attention()
    torch.manual_seed(0)
    mcfg = Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
    )
    mcfg._attn_implementation = kc.CARTRIDGE_ATTN
    model = Qwen2ForCausalLM(mcfg).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.config.use_cache = False
    bb = kc.KvCartridgeBackbone(
        model, _Tok(), HybridBackboneConfig(adapter_rank=1, max_seq_len=256),
        device=torch.device("cpu"),
    )

    def slot(stage: int):
        return kc.CartridgeSlot(
            keys=[torch.randn(1, 5, 8) for _ in range(2)],
            values=[torch.randn(1, 5, 8) for _ in range(2)],
            logical_len=5, meta={"stage": stage},
        )

    pairs = [(prompt, "cdcd") for prompt in PROBES]
    forwards: list = []

    def gate_eval(backbone, tasks):
        backbone.score_examples(pairs, batch_size=2)  # raises on a two-slot row
        forwards.append(backbone.route_masks(PROBES))
        return [{"task_id": t.task_id, "outcomes": [["test_x", True]]} for t in tasks]

    cfg = IdleSleepConfig(
        state_dir=tmp_path / "state", episodes_path=tmp_path / "ep.jsonl", bootstrap_samples=200,
        stage_isolation="route", old_stage_pairs="drop", isolation_rank=1,
        isolation_lr_compensation=False,
    )
    runner = IdleSleepRunner(
        bb, config=cfg, gate_eval=gate_eval, retention_eval=lambda b: {},
        gate_tasks_by_stage={s: [_task(f"dev{s}", "test_x")] for s in (0, 1, 2)},
        replay_pairs=QA, resource_probe=None, general_distill_pairs=[GENERAL_PAIR],
    )
    # A finished three-stage state: one slot per stage, promoted as v3.
    state = kc.CartridgeState(name="v3", slots=[slot(0), slot(1), slot(2)])
    bb.save_adapter(state, runner.store.adapter_path("v3"))
    runner.store.set_active("v3", generation=3)
    (runner.store.root / "stage_blocks.json").write_text(json.dumps(
        [{"stage": s, "start": s, "end": s + 1, "adapter": f"v{s + 1}"} for s in (0, 1, 2)]
    ))
    for stage, pair in PAIRS.items():
        append_episode(cfg.episodes_path, _episode(f"s{stage}", stage, pair))

    own = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)]
    for serve, first in (("base", own[3]), ("new", own[2])):
        forwards.clear()
        assert runner.supersede_step(0, 2, serve)["status"] == "would_promote"
        assert forwards[-1] == [first, *own[1:]]
        assert all(sum(row) <= 1 for row in forwards[-1])
        assert bb.route_masks(PROBES) == own
    # Redirected, a stage-0 prompt gets stage 2's slot; retired, no slot.
    losses = {}
    for name, serve_map, mask in (
        ("own", {}, own[0]), ("new", {"0": "2"}, own[2]), ("base", {"0": None}, own[3]),
    ):
        with runner.serving(serve_map):
            losses[name] = bb.score_examples(pairs[:1])["loss"]
        with bb.fixed_rank_mask(mask):
            assert losses[name] == pytest.approx(bb.score_examples(pairs[:1])["loss"], abs=1e-6)
    assert len({round(v, 6) for v in losses.values()}) == 3
