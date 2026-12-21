"""Step 4: the stage-C splits and member margins of scripts/compose_adapters_eval.py.

Same set-up as tests/test_compose_e0.py: ``main()`` end to end on a toy LoRA
backbone with real adapter files, a scripted ``generate`` and a stand-in
verifier (CPU only).
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
import torch

import test_compose_e0 as e0
from nme.adapter_compose import function_digest, slice_block, stack_blocks
from nme.hybrid_backbone import HybridLlmBackbone
from nme.hybrid_repo_api import evaluate_repo_api_tasks
from nme.stage_c import canonical_c_calls, member_margins
from test_compose_e0 import FakeVerifier, ToyCompose, _crossed_argv, _load_script, _run
from test_repo_api_experiment import _fake_retention
from test_stage_isolation import _LM, _Tok

files = e0.files  # the fixture: adapters A0, A1 and the B files grown from A0
HEAD_COMMIT = "544249f"  # compose before the stage-C flags
C_SPLITS = {
    "c0_gate": (0, "guard"), "c0_locked": (0, "locked"),
    "c100_gate": (100, "guard"), "c100_locked": (100, "locked"),
}
ALL_C = ",".join(C_SPLITS)
C_TASKS = [t for call in canonical_c_calls().values() for t in call]


@pytest.fixture(autouse=True)
def _stage_c_replies(monkeypatch):
    """CPU only; the fake finds a stage-C task by its import line (most of its
    function names are also a stage-A task's)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    find = e0._find_task

    def find_task(prompt):
        if "from nme.episode_records import" not in prompt:
            return find(prompt)
        (task,) = [t for t in C_TASKS if f"Required function: {t.function_name}\n" in prompt]
        return task

    monkeypatch.setattr(e0, "_find_task", find_task)


def _policy(task, prompt, digest, batch_len) -> int:
    """Checks a fake reply passes; without the API a few stage-C ones do."""
    if task.stage == 2 and e0.API_MARK not in prompt:
        return len(task.function_name) % 3
    return e0._default_policy(task, prompt, digest, batch_len)


def _frozen_run(path, mod, monkeypatch, *flags, edit=None):
    """The summary of the design's Phase 0 command (``--frozen-only
    --stage-c``) by the real driver on the toy backbone, changed by ``edit``."""
    drv = mod._driver()
    he = e0._he_file(path.parent / "he" / "HumanEval.jsonl.gz")
    out = path.parent / "frozen" / "summary.json"

    def probe(backbone, problems, args):
        rows = [{"task_id": p.task_id, "passed": True, "error": ""} for p in problems]
        return {"passed": len(rows), "total": len(rows), "canonical_nll": 0.5, "rows": rows}

    with monkeypatch.context() as mp:
        mp.setattr(drv, "evaluate_retention", _fake_retention)
        mp.setattr(drv, "_measure_coding_probe", probe)
        mp.setattr(drv, "RealPytestVerifier", FakeVerifier)
        mp.setattr(drv.HybridLlmBackbone, "load", staticmethod(lambda cfg: ToyCompose(_policy)))
        mp.setattr("sys.argv", [str(a) for a in (
            "repo_api_experiment.py", "--local-files-only", "--seed", "0", "--model-id", "fake/model",
            "--repetition-penalty", "1.0", "--frozen-only",
            "--stage-c", "--extended-dev", "--stage-isolation", "route",
            "--doc-guard", "--doc-guard-c", "--doc-guard-c-tolerance-checks", "2",
            "--coding-probe", "2", "--coding-probe-tolerance", "0.05", "--coding-probe-audit", "3",
            "--coding-probe-path", he, "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
            *flags, "--out", out)])
        drv.main()
    source = json.loads(out.read_text())
    if edit is not None:
        edit(source)
    path.write_text(json.dumps(source))
    return path


def _source_rows(source: dict, split: str) -> list[dict]:
    api = "api100" if split.startswith("c100") else "api0"
    if split.endswith("_gate"):
        return source["doc_guard_c"]["frozen"][api]["rows"]
    return source["frozen_locked_api100" if api == "api100" else "frozen_locked"]["rows"]


# ---------------------------------------------------------------------------
# The four splits are the canonical calls
# ---------------------------------------------------------------------------
def test_c_splits_repeat_the_canonical_calls_in_every_mode(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()
    canonical = {}
    for split, (context, call) in C_SPLITS.items():
        bb = ToyCompose(_policy)
        evaluate_repo_api_tasks(bb, canonical_c_calls(context)[call], FakeVerifier(),
                                max_new_tokens=64, batch_size=2)
        canonical[split] = [c[1] for c in bb.calls if c[0] == "generate"]
    # (d1 d2) (x1 x2) (x3 x4) (p1) and (C1 C2) (C3).
    assert [[len(b) for b in canonical[s]] for s in C_SPLITS] == [[2, 2, 2, 1], [2, 1]] * 2

    bb = ToyCompose(_policy)
    out = tmp_path / "compose.json"
    _run(monkeypatch, mod, bb, _crossed_argv(
        files, out, "--splits", f"doc_guard,{ALL_C}", "--modes", "base,only",
        "--doc-guard-modes", "base", "--stages", "0,1"))
    saved = json.loads(out.read_text())
    modes = ["base", "only:A0", "only:A1", "only:B0", "only:B1"]
    assert list(saved["modes"]) == modes
    batches: dict[str, list] = {}
    for call in bb.calls:
        if call[0] == "generate":
            batches.setdefault(call[2], []).append(call[1])
    want = [prompts for split in C_SPLITS for prompts in canonical[split]]
    for i, mode in enumerate(modes):
        digest = function_digest(stack_blocks(e0._mode_states(files, mode), template=files.states["a0"]))
        got = batches[digest]
        assert got[5 if i == 0 else 0:] == want  # base: the 5 doc-guard batches first
        entry = saved["modes"][mode]
        rows = [r for r in entry["rows"] if r["split"] != "doc_guard"]
        assert [(r["split"], r["task_id"], r["stage"]) for r in rows] == [
            (split, t.task_id, 2)
            for split, (context, call) in C_SPLITS.items() for t in canonical_c_calls(context)[call]
        ]
        for r in rows:
            assert ("api=True" in r["code"]) == r["split"].startswith("c100")
        totals = {split: entry["checks_by_split"][split]["2"][1] for split in C_SPLITS}
        assert totals == {"c0_gate": 28, "c0_locked": 12, "c100_gate": 28, "c100_locked": 12}
        assert ("doc_guard" in entry["checks_by_split"]) == (mode == "base")
    # The other splits, their tasks and the scored stages do not change.
    assert saved["config"]["stages"] == [0, 1]
    assert "one group each" in saved["config"]["batching"]
    assert mod.SPLITS == ("dev", "extra_dev", "probation", "locked")


def test_c_splits_with_one_block_per_stage(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()
    out = tmp_path / "compose.json"
    _run(monkeypatch, mod, ToyCompose(_policy), [
        "--model-id", "fake/model", "--max-new-tokens", "64", "--block", f"0={files.a0}",
        "--modes", "base,only:0,oracle", "--splits", "c100_gate", "--out", out])
    saved = json.loads(out.read_text())
    active = {m: {tuple(r["active_blocks"]) for r in e["rows"]} for m, e in saved["modes"].items()}
    assert active == {"base": {()}, "only:0": {(0,)}, "oracle": {()}}  # stage 2 has no block
    assert all(len(e["rows"]) == 7 for e in saved["modes"].values())
    assert saved["config"]["mechanism"] == "lora"


def test_null_rows_take_only_the_c_splits_without_the_api(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()
    bb = ToyCompose(_policy)
    out = tmp_path / "compose.json"
    _run(monkeypatch, mod, bb, _crossed_argv(
        files, out, "--splits", ALL_C, "--modes", "base",
        "--null-batch-size", "1", "--null-modes", "base"))
    null = json.loads(out.read_text())["null"]
    assert null["splits"] == ["c0_gate", "c0_locked"]
    assert len(null["modes"]["base"]["rows"]) == 10
    assert all(b["size"] == 1 and not any(b["api"]) for b in bb.batches[-10:])


# ---------------------------------------------------------------------------
# Parity with the frozen stage-C rows of the source
# ---------------------------------------------------------------------------
def _parity_argv(files, out, source, *extra):
    return _crossed_argv(files, out, "--splits", ALL_C, "--modes", "base,only:A0",
                         "--repetition-penalty", "1.0", "--parity-source", source, *extra)


def test_base_c_rows_match_the_source(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()
    out = tmp_path / "ok.json"
    _run(monkeypatch, mod, ToyCompose(_policy),
         _parity_argv(files, out, _frozen_run(tmp_path / "src.json", mod, monkeypatch)))
    saved = json.loads(out.read_text())
    assert list(saved["modes"]) == ["base", "only:A0"]
    checks = {c["check"].split(":")[0]: c["status"] for c in saved["parity"]["checks"] if c["where"] == "base"}
    assert checks == {**dict.fromkeys(C_SPLITS, "match"),
                      "doc_guard.frozen.api100.task_checks": "not_measured"}
    assert saved["parity"]["n_mismatches"] == 0
    # What was compared: every row of the split, as the driver scored it.
    source = json.loads((tmp_path / "src.json").read_text())
    for split, (context, call) in C_SPLITS.items():
        rows = mod.frozen_c_rows(source, split)
        assert [r["task_id"] for r in rows] == [t.task_id for t in canonical_c_calls(context)[call]]
        assert rows == [r for r in _source_rows(source, split) if r["stage"] == 2]
    # Without a base mode nothing vouches for the rows, and the file says so.
    out = tmp_path / "no_base.json"
    argv = _parity_argv(files, out, tmp_path / "src.json")
    argv[argv.index("base,only:A0")] = "only:A0"
    _run(monkeypatch, mod, ToyCompose(_policy), argv)
    checks = json.loads(out.read_text())["parity"]["checks"]
    assert [c["check"] for c in checks if c["status"] == "not_measured"] == [
        "doc_guard.frozen.api100.task_checks", *C_SPLITS]


@pytest.mark.parametrize("split", C_SPLITS)
@pytest.mark.parametrize("kind", ["code", "checks", "order", "absent"])
def test_a_c_split_that_differs_from_the_source_stops_after_base(
    tmp_path, monkeypatch, files, split, kind
) -> None:
    mod = _load_script()

    def edit(source):
        rows = _source_rows(source, split)
        if kind == "code":
            rows[-1] = {**rows[-1], "code": rows[-1]["code"] + "\n"}
        elif kind == "checks":
            rows[-1] = {**rows[-1], "tests_passed": rows[-1]["tests_passed"] - 1}
        elif kind == "order":  # another order is another generate call
            rows[-1], rows[-2] = rows[-2], rows[-1]
        else:  # a source run without --stage-c
            rows[:] = [r for r in rows if r["stage"] != 2]

    src = _frozen_run(tmp_path / "src.json", mod, monkeypatch, edit=edit)
    out = tmp_path / "out.json"
    message = "does not record it" if kind == "absent" else re.escape(split)
    with pytest.raises(mod.ComposeParityError, match=message):
        _run(monkeypatch, mod, ToyCompose(_policy), _parity_argv(files, out, src, "--member-margins"))
    saved = json.loads(out.read_text())
    assert saved["parity"]["failed_at"] == "base" and list(saved["modes"]) == ["base"]
    assert "member_margins" not in saved
    bad = [c["check"] for c in saved["parity"]["checks"] if c["status"] == "mismatch"]
    assert len(bad) == 1 and bad[0].startswith(f"{split}: ")


def test_doc_guard_and_c_split_mismatches_are_reported_together(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()

    def edit(source):
        rows = _source_rows(source, "c0_gate")
        rows[0] = {**rows[0], "code": "x"}
        source["doc_guard"]["frozen"]["api100"]["task_checks"] = {}

    src = _frozen_run(tmp_path / "src.json", mod, monkeypatch, edit=edit)
    argv = _parity_argv(files, tmp_path / "out.json", src)
    argv[argv.index(ALL_C)] = f"{ALL_C},doc_guard"
    with pytest.raises(mod.ComposeParityError) as exc:
        _run(monkeypatch, mod, ToyCompose(_policy), argv)
    assert "doc_guard.frozen.api100.task_checks" in str(exc.value) and "c0_gate: " in str(exc.value)


# ---------------------------------------------------------------------------
# Member margins
# ---------------------------------------------------------------------------
def test_member_margins_score_base_and_every_only_mode(tmp_path, monkeypatch, files) -> None:
    mod = _load_script()
    bb = ToyCompose(_policy)
    out = tmp_path / "compose.json"
    # The generation modes do not limit them.
    _run(monkeypatch, mod, bb, _crossed_argv(
        files, out, "--splits", "c0_locked", "--modes", "base", "--member-margins"))
    saved = json.loads(out.read_text())
    assert saved["config"]["member_margins"] is True and list(saved["modes"]) == ["base"]
    margins = saved["member_margins"]
    assert list(margins["modes"]) == ["base", "only:A0", "only:A1", "only:B0", "only:B1"]
    contexts = {"api0": canonical_c_calls(), "api100": canonical_c_calls(100)}
    contexts = {key: calls["guard"] + calls["locked"] for key, calls in contexts.items()}
    assert margins["tasks"] == {t.task_id: t.function_name for t in contexts["api0"]}
    for mode, entry in margins["modes"].items():
        states = e0._mode_states(files, mode)
        assert entry["active_digests"] == [function_digest(s) for s in states]
        assert entry["active_blocks"] == ([] if mode == "base" else [mode[5:]])
        check = ToyCompose()
        check.load_adapter_state(stack_blocks(states, template=files.states["a0"]))
        for key, tasks in contexts.items():
            assert entry[key] == member_margins(check, tasks)
            assert {f: len(v) for f, v in entry[key]["by_task"].items()} == {"ver": 9, "eid": 5}
    assert margins["seconds"] >= 0

    # base is the model without any adapter.
    torch.manual_seed(21)
    plain = HybridLlmBackbone(_LM(), _Tok(), bb.config, {}, device=torch.device("cpu"))
    assert margins["modes"]["base"]["api0"] == member_margins(plain, contexts["api0"])
    # only:B0 is the B block of the grown file with the A block masked off.
    grown = ToyCompose()
    grown.load_adapter_state(HybridLlmBackbone.load_adapter_file(files.b0))
    with grown.fixed_rank_mask([0.0] * 4 + [1.0] * 4):
        forced = member_margins(grown, contexts["api0"])
    got = margins["modes"]["only:B0"]["api0"]
    assert [p["margin"] for p in got["positions"]] == pytest.approx(
        [p["margin"] for p in forced["positions"]], abs=1e-3)
    firsts = {e["api0"]["positions"][0]["margin"] for e in margins["modes"].values()}
    assert len(firsts) == 5


def test_stage_c_flag_errors(tmp_path, files, capsys) -> None:
    mod = _load_script()
    out = tmp_path / "c.json"
    cases = [
        (["--block", f"0={files.a0}", "--member-margins", "--out", out],
         "--member-margins needs --a-block/--b-block"),
        (["--a-block", f"0={files.a0}", "--mechanism", "sparse", "--adapter-rank", "1",
          "--sparse-decode", "csr", "--member-margins", "--out", out],
         "--member-margins scores LoRA blocks only"),
        (["--a-block", f"0={files.a0}", "--splits", "c0_dev", "--out", out], "choose from"),
        (["--a-block", f"0={files.a0}", "--splits", "c100_gate", "--modes", "base",
          "--null-batch-size", "1", "--null-modes", "base", "--out", out], "needs an api0 split"),
    ]
    for argv, message in cases:
        with pytest.raises(SystemExit):
            mod.main([str(a) for a in argv])
        assert message in capsys.readouterr().err, message


# ---------------------------------------------------------------------------
# The planned Phase 1 run
# ---------------------------------------------------------------------------
def test_phase_1_command_line(tmp_path, monkeypatch) -> None:
    """The design's command line on toy files: the modes, the row budget, the
    parity checks and A_2 found by digest."""
    mod = _load_script()
    w = tmp_path / "work"
    a_files = []
    for seed in range(3):
        cand = w / f"v07b_e0_lora_stageA_seed{seed}" / "candidate_adapters"
        cand.mkdir(parents=True)
        for i in range(4):
            a_files.append(e0._save(e0._rand_state(4, 8.0, 10 * seed + i), cand / f"s0_t{i}.pt"))
    a_2 = w / "v07b_e0_lora_stageA_seed1" / "candidate_adapters" / "s0_t2.pt"
    b_dir = w / "v07b_route_seed1" / "idle_sleep_state" / "adapters"
    b_dir.mkdir(parents=True)
    grown = e0._grow(HybridLlmBackbone.load_adapter_file(a_2), 99)
    e0._save(grown, b_dir / "v2.pt")
    (w / "v07b_c_frozen").mkdir()
    _frozen_run(w / "v07b_c_frozen" / "summary.json", mod, monkeypatch,
                "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct", "--max-new-tokens", "512",
                "--verifier-hash-seeds", "0,1,2")

    argv = ["--mechanism", "lora",
            "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct", "--repetition-penalty", "1.0",
            "--parity-source", w / "v07b_c_frozen" / "summary.json"]
    for path in a_files:
        argv += ["--a-block", f"0={path}"]
    argv += ["--b-block", f"1={b_dir / 'v2.pt'}:4:8",
             "--expect-a-digest", a_2,
             "--modes", "base,only",
             "--splits", "c0_gate,c0_locked,c100_gate,c100_locked,doc_guard",
             "--doc-guard-modes", "base", "--member-margins",
             "--out", w / "v07b_c_p1" / "compose.json"]
    seen = _run(monkeypatch, mod, ToyCompose(_policy), argv)
    assert seen["cfgs"][0].repetition_penalty == 1.0
    saved = json.loads((w / "v07b_c_p1" / "compose.json").read_text())

    modes = ["base"] + [f"only:A{i}" for i in range(12)] + ["only:B0"]
    assert list(saved["modes"]) == modes and list(saved["member_margins"]["modes"]) == modes
    assert [len(e["rows"]) for e in saved["modes"].values()] == [30] + [20] * 13
    assert [m for m, e in saved["modes"].items() if "doc_guard" in e] == ["base"]
    assert saved["config"]["doc_guard_modes"] == ["base"]
    assert {c["status"] for c in saved["parity"]["checks"]} == {"match"}
    assert sum(c["where"] == "base" for c in saved["parity"]["checks"]) == 5

    # A_2 is found by its digest, never by its index.
    blocks = {b["name"]: b for b in saved["config"]["blocks"]}
    expected = saved["config"]["crossed"]["expect_a_digest"]["function_digest"]
    assert [n for n, b in blocks.items() if b["role"] == "A" and b["function_digest"] == expected] == ["A6"]
    assert blocks["A6"]["path"] == str(a_2)
    assert blocks["B0"]["a_part"] == {
        "range": [0, 4], "function_digest": expected, "matches_expected": True}
    for part in (saved["modes"], saved["member_margins"]["modes"]):
        assert [m for m, e in part.items() if e["active_digests"] == [expected]] == ["only:A6"]
    assert blocks["B0"]["function_digest"] == function_digest(slice_block(grown, 4, 8))


# ---------------------------------------------------------------------------
# Without the new flags
# ---------------------------------------------------------------------------
def test_crossed_usage_is_byte_identical_to_the_previous_script(
    tmp_path, monkeypatch, capsys, files
) -> None:
    """tests/test_compose_e0.py pins the ``--block`` usage; this is the
    crossed one, with every other flag that stage C touches."""
    new = _load_script()
    monkeypatch.setattr(e0, "BASE_COMMIT", HEAD_COMMIT)
    old = e0._old_script(tmp_path)
    old._DRIVER = new._driver()  # the old copy has no driver next to it
    task_checks, _ = e0._frozen_doc_checks(new)
    src = e0._source_summary(tmp_path / "src.json", new, task_checks=task_checks)
    runs = {}
    for name, mod in (("old", old), ("new", new)):
        bb = ToyCompose()
        out = tmp_path / "compose.json"
        _run(monkeypatch, mod, bb, _crossed_argv(
            files, out, "--splits", "dev,probation,doc_guard", "--modes", "base,only,sum",
            "--repetition-penalty", "1.0", "--parity-source", src, "--expect-a-digest", files.a0,
            "--null-batch-size", "1", "--null-modes", "base,only:B1"))
        stdout = re.sub(r"in [0-9.]+s", "", capsys.readouterr().out)
        runs[name] = SimpleNamespace(
            calls=bb.calls, stdout=stdout,
            text=re.sub(r'"seconds": [0-9.e-]+', '"seconds": 0', out.read_text()))
    assert runs["new"].calls == runs["old"].calls
    assert runs["new"].stdout == runs["old"].stdout
    assert runs["new"].text == runs["old"].text
