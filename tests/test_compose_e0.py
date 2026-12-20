"""Step 3 Gate 0: scripts/compose_adapters_eval.py extensions for E0 Phase 0.

Numbers refer to section 4 "Gate 0" of .claude/v07b_wip/step3_design_review.md
(each test names the mutation it must catch).  CPU only.  Most tests drive
``main()`` end to end on a toy LoRA backbone (real ``LoraLinearWrapper``s,
real adapter files, real stacking and scoring) whose ``generate`` is
scripted and whose verifier is a stand-in; the B-independence test (4.5)
runs the real Qwen2.5-Coder-0.5B-Instruct in fp32 (skipped only when it is
not in the local HF cache: run with ``-rs`` and require 0 skips).
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nme.adapter_compose import function_digest, raw_digest, slice_block, stack_blocks
from nme.coding_probe import HumanEvalProblem, canonical_pair
from nme.hybrid_backbone import AdapterState, HybridBackboneConfig, HybridLlmBackbone, LoraLinearWrapper
from nme.hybrid_bugfix import PytestResult
from nme.hybrid_repo_api import (
    api_excerpt,
    build_repo_api_prompt,
    hidden_test_names,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    tasks_for_stages,
    with_api_context,
)
from test_stage_isolation import VOCAB, _LM, _Tok

ROOT = Path(__file__).resolve().parents[1]
API_MARK = "Repository API you must use"
KEYS = ("q_proj", "v_proj")
BASE_COMMIT = "efab520"


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _load_script(path: Path | None = None, name: str = "compose_adapters_eval"):
    path = path or ROOT / "scripts" / "compose_adapters_eval.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Toy LoRA backbone with a scripted generate, and a stand-in verifier
# ---------------------------------------------------------------------------
def _all_tasks():
    suite = make_repo_api_suite()
    return [t for ts in suite.values() for t in ts] + [
        t for ts in make_repo_api_extra_dev().values() for t in ts
    ]


TASKS = _all_tasks()


def _find_task(prompt: str):
    matches = [t for t in TASKS if f"Required function: {t.function_name}\n" in prompt]
    assert len(matches) == 1, prompt[:200]
    return matches[0]


def _default_policy(task, prompt, digest, batch_len) -> int:
    """Checks a fake reply passes: every check with the API in the prompt
    (one task stops at 1, like the real frozen probation_episode_log task),
    none without."""
    n = len(hidden_test_names(task.hidden_tests))
    if API_MARK not in prompt:
        return 0
    return 1 if task.task_id.startswith("probation_episode_log") else n


class ToyCompose(HybridLlmBackbone):
    """Real LoRA wrappers on a tiny LM (load/stack/score are the real code);
    ``generate`` is scripted by ``policy`` and records every batch."""

    def __init__(self, policy=_default_policy, *, max_seq_len: int = 60000, rank: int = 4):
        torch.manual_seed(21)
        model = _LM()
        for p in model.parameters():
            p.requires_grad_(False)
        wrappers = {}
        for idx, name in enumerate(KEYS):
            w = LoraLinearWrapper(getattr(model, name), name, rank=rank, alpha=8.0, seed=5 + idx)
            setattr(model, name, w)
            wrappers[name] = w
        super().__init__(
            model, _Tok(),
            HybridBackboneConfig(adapter_rank=rank, adapter_alpha=8.0, max_seq_len=max_seq_len),
            wrappers, device=torch.device("cpu"),
        )
        self.policy = policy
        self.calls: list[tuple] = []
        self.batches: list[dict] = []
        self.loaded_digest = function_digest(self.snapshot_adapter())

    def load_adapter_state(self, state, *, activate_name=None):
        super().load_adapter_state(state, activate_name=activate_name)
        self.loaded_digest = function_digest(state)
        self.calls.append(
            ("load", activate_name, state.name, self.loaded_digest, int(state.rank), float(state.alpha))
        )

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        outs = []
        for start in range(0, len(plist), int(batch_size)):
            batch = plist[start:start + int(batch_size)]
            tasks = [_find_task(p) for p in batch]
            self.batches.append({
                "ids": [t.task_id for t in tasks], "api": [API_MARK in p for p in batch],
                "digest": self.loaded_digest, "size": len(batch),
            })
            self.calls.append(
                ("generate", tuple(batch), self.loaded_digest, int(max_new_tokens), int(batch_size),
                 bool(stop_on_code_block), tuple(sorted(kw.items())))
            )
            for prompt, task in zip(batch, tasks):
                k = int(self.policy(task, prompt, self.loaded_digest, len(batch)))
                code = task.reference_code if k else task.buggy_code
                outs.append(f"```python\n{code}\n# pass_n={k} api={API_MARK in prompt}\n```")
        return outs


class FakeVerifier:
    """Passes the first ``pass_n`` hidden checks the fake reply announces."""

    def __init__(self, *, timeout=12.0, work_root=None, hash_seeds=None):
        self.hash_seeds = hash_seeds

    def verify(self, solution_code, test_code, *, filename="test_solution.py"):
        m = re.search(r"# pass_n=(\d+)", solution_code)
        k = int(m.group(1)) if m else 0
        names = hidden_test_names(test_code)
        outcomes = tuple((n, i < k) for i, n in enumerate(names))
        passed = k >= len(names)
        return PytestResult(passed, 0 if passed else 1, len(names), min(k, len(names)), "", False, outcomes)


def _rand_state(rank: int, alpha: float, seed: int, *, b_scale: float = 0.3) -> AdapterState:
    gen = torch.Generator().manual_seed(seed)
    layers = {
        k: (torch.randn(rank, 8, generator=gen), torch.randn(8, rank, generator=gen) * b_scale)
        for k in KEYS
    }
    return AdapterState(rank=rank, alpha=alpha, layers=layers, name=f"rand{seed}")


def _save(state: AdapterState, path: Path) -> Path:
    torch.save(
        {"rank": int(state.rank), "alpha": float(state.alpha), "step": int(state.step),
         "name": state.name, "metadata": dict(state.metadata),
         "layers": {k: {"A": a, "B": b} for k, (a, b) in state.layers.items()}},
        str(path),
    )
    return path


def _grow(v1: AdapterState, seed: int) -> AdapterState:
    """What a grow_mask stage-B candidate file holds: v1 grown by the real
    ``grow_rank`` (old B doubled, scale halved) plus a trained-looking new block."""
    bb = ToyCompose()
    bb.load_adapter_state(v1, activate_name="v1")
    bb.grow_rank(4, seed=seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    for w in bb.wrappers.values():
        w.lora_B.data[:, 4:] = torch.randn(8, 4, generator=gen) * 0.3
    return bb.snapshot_adapter(name=f"grown{seed}")


@pytest.fixture
def files(tmp_path):
    """A0, A1 (stage-A attempts), and B files s1_t0 / s1_t1 grown from A0."""
    a0, a1, other = _rand_state(4, 8.0, 1), _rand_state(4, 8.0, 2), _rand_state(4, 8.0, 3)
    out = SimpleNamespace(dir=tmp_path)
    out.a0 = _save(a0, tmp_path / "s0_t0.pt")
    out.a1 = _save(a1, tmp_path / "s0_t1.pt")
    out.b0 = _save(_grow(a0, 11), tmp_path / "s1_t0.pt")
    out.b1 = _save(_grow(a0, 12), tmp_path / "s1_t1.pt")
    out.b_other = _save(_grow(other, 13), tmp_path / "s1_other.pt")
    out.states = {"a0": a0, "a1": a1}
    return out


def _run(monkeypatch, mod, backbone, argv, *, seen=None):
    seen = {} if seen is None else seen

    def load(cfg):
        seen.setdefault("cfgs", []).append(cfg)
        return backbone

    monkeypatch.setattr(mod.HybridLlmBackbone, "load", staticmethod(load))
    monkeypatch.setattr(mod, "RealPytestVerifier", FakeVerifier)
    mod.main([str(a) for a in argv])
    return seen


def _crossed_argv(files, out, *extra):
    return [
        "--model-id", "fake/model", "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
        "--a-block", f"0={files.a0}", "--a-block", f"0={files.a1}",
        "--b-block", f"1={files.b0}:4:8", "--b-block", f"1={files.b1}:4:8",
        "--out", out, *extra,
    ]


def _doc_ids():
    suite = make_repo_api_suite()
    extra = make_repo_api_extra_dev()
    return SimpleNamespace(
        d=[t.task_id for t in tasks_for_stages(suite["dev"], [0])],
        x=[t.task_id for t in extra[0]],
        pa=[t.task_id for t in tasks_for_stages(suite["probation"], [0])],
        db=[t.task_id for t in tasks_for_stages(suite["dev"], [1])],
        pb=[t.task_id for t in tasks_for_stages(suite["probation"], [1])],
    )


def _source_summary(path: Path, mod, *, model_id="fake/model", penalty=1.0, max_new_tokens=64,
                    batch_size=2, hash_seeds=(0,), max_seq_len=3072, task_checks=None,
                    coding_probe=None, extra=None) -> Path:
    """A driver summary.json as compose reads it (config + frozen doc guard)."""
    cfg = {
        "model_id": model_id, "repetition_penalty": penalty, "max_new_tokens": max_new_tokens,
        "batch_size": batch_size, "verifier_hash_seeds": list(hash_seeds),
        "max_seq_len": max_seq_len, "target_modules": list(mod.TARGET_MODULES),
    }
    if coding_probe is not None:
        cfg["coding_probe"] = coding_probe
    src = {"config": cfg}
    if task_checks is not None:
        src["doc_guard"] = {"frozen": {"api100": {"task_checks": task_checks}}}
    for key, value in (extra or {}).items():
        src[key] = value
    path.write_text(json.dumps(src))
    return path


def _frozen_doc_checks(mod, policy=_default_policy) -> tuple[dict, list]:
    """The driver's own frozen api100 measurement on the fake: task checks
    and the batches it generated."""
    drv = mod._driver()
    bb = ToyCompose(policy)
    tasks = drv._doc_guard_tasks(make_repo_api_suite())
    res = drv._measure_task_checks(
        bb, tasks, FakeVerifier(), SimpleNamespace(max_new_tokens=64, batch_size=2)
    )
    return res["task_checks"], [b["ids"] for b in bb.batches]


def _he_file(path: Path, n: int = 6) -> Path:
    rows = []
    for i in range(n):
        rows.append({
            "task_id": f"HumanEval/{i}", "entry_point": f"f{i}",
            "prompt": f"def f{i}(x):\n    \"\"\"Return x plus {i}.\"\"\"\n",
            "canonical_solution": f"    return x + {i}\n",
            "test": f"def check(candidate):\n    assert candidate(1) == {1 + i}\n",
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    return path


def _coding_cfg(mod, he_path: Path, *, gate=2, audit=3) -> dict:
    ns = SimpleNamespace(
        coding_probe=gate, coding_probe_audit=audit, coding_probe_path=he_path,
        coding_probe_tolerance=0.05, coding_probe_max_new_tokens=384,
        coding_probe_batch_size=4, coding_probe_timeout=10.0,
    )
    return mod._driver()._coding_probe_ctx(ns)["config"]


# ---------------------------------------------------------------------------
# 4.1 Compose keying (mutation: keying rows by task_id alone)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["crossed", "block"])
def test_rows_keep_their_split_and_api0_rows_never_see_the_api(tmp_path, monkeypatch, files, layout):
    mod = _load_script()
    bb = ToyCompose()
    out = tmp_path / "compose.json"
    splits = "dev,extra_dev,probation,locked,doc_guard"
    if layout == "crossed":
        argv = _crossed_argv(files, out, "--splits", splits, "--modes", "base,only:A0,sum")
        doc_modes = ["base", "sum:A0+B0", "sum:A1+B1"]
        no_doc = "only:A0"
    else:
        argv = ["--model-id", "fake/model", "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
                "--block", f"0={files.a0}", "--block", f"1={files.b0}:4:8", "--splits", splits,
                "--modes", "base,only:0,sum", "--out", out]
        doc_modes = ["base", "sum"]
        no_doc = "only:0"
    _run(monkeypatch, mod, bb, argv)
    saved = json.loads(out.read_text())
    suite = make_repo_api_suite()
    api0 = mod.split_tasks(suite, make_repo_api_extra_dev(), list(mod.SPLITS), [0, 1])
    doc = mod._driver()._doc_guard_tasks(suite)
    # Same task ids on both sides of the collision the review found.
    assert {t.task_id for t in doc} < {t.task_id for _s, t in api0}
    for mode in doc_modes + [no_doc]:
        rows = saved["modes"][mode]["rows"]
        want = [(s, t.task_id) for s, t in api0]
        if mode in doc_modes:
            want += [("doc_guard", t.task_id) for t in doc]
        assert [(r["split"], r["task_id"]) for r in rows] == want
        for r in rows:
            saw_api = "api=True" in r["code"]
            assert saw_api == (r["split"] == "doc_guard"), (mode, r["split"], r["task_id"])
            if r["split"] != "doc_guard":
                assert r["tests_passed"] == 0
        assert ("doc_guard" in saved["modes"][mode]["summary_by_split"]) == (mode in doc_modes)
        assert set(saved["modes"][mode]["checks_by_split"]) == (
            set(mod.SPLITS) | ({"doc_guard"} if mode in doc_modes else set())
        )
    # Every prompt the api0 splits were generated from carries no API source.
    api0_batches = [b for b in bb.batches if not any(b["api"])]
    doc_batches = [b for b in bb.batches if any(b["api"])]
    assert all(all(b["api"]) for b in doc_batches)
    assert sum(b["size"] for b in api0_batches) == len(api0) * (len(doc_modes) + 1)
    assert sum(b["size"] for b in doc_batches) == len(doc) * len(doc_modes)
    base_doc = saved["modes"]["base"]["doc_guard"]
    assert base_doc["total"] == 40 and base_doc["passed"] == 37


# ---------------------------------------------------------------------------
# 4.2 Doc-guard batching (mutation: per-(split, stage) grouping)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["crossed", "block"])
def test_doc_guard_is_the_drivers_one_batch_group(tmp_path, monkeypatch, files, layout):
    mod = _load_script()
    driver_checks, driver_batches = _frozen_doc_checks(mod)
    ids = _doc_ids()
    expected = [ids.d, ids.x[:2], ids.x[2:], ids.pa + ids.db[:1], ids.db[1:] + ids.pb]
    assert driver_batches == expected
    bb = ToyCompose()
    out = tmp_path / "compose.json"
    if layout == "crossed":
        argv = _crossed_argv(files, out, "--splits", "doc_guard", "--modes", "base,only,sum",
                             "--doc-guard-modes", "base,only:A0,only:B1,sum")
        doc_modes = ["base", "only:A0", "only:B1", "sum:A0+B0", "sum:A1+B1"]
    else:
        argv = ["--model-id", "fake/model", "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
                "--block", f"0={files.a0}", "--block", f"1={files.b0}:4:8", "--splits", "doc_guard",
                "--modes", "base,sum,only:1", "--doc-guard-modes", "base,sum,only:1", "--out", out]
        doc_modes = ["base", "sum", "only:1"]
    _run(monkeypatch, mod, bb, argv)
    saved = json.loads(out.read_text())
    by_digest: dict[str, list] = {}
    for b in bb.batches:
        by_digest.setdefault(b["digest"], []).append(b["ids"])
    assert len(by_digest) == len(doc_modes)
    for batches in by_digest.values():
        assert batches == expected
    # The base reproduces the driver's frozen api100 task checks exactly.
    assert saved["modes"]["base"]["doc_guard"]["task_checks"] == driver_checks
    assert {m for m, e in saved["modes"].items() if "doc_guard" in e} == set(doc_modes)


def test_doc_guard_flag_errors(tmp_path, monkeypatch, files, capsys):
    mod = _load_script()
    out = tmp_path / "c.json"
    base = ["--block", f"0={files.a0}", "--block", f"1={files.b0}:4:8", "--out", out]
    cases = [
        (["--splits", "doc_guard", "--modes", "base,oracle", "--doc-guard-modes", "oracle"], "oracle"),
        (["--splits", "doc_guard", "--stages", "0"], "drop --stages"),
        (["--doc-guard-modes", "base"], "needs --splits"),
        (["--splits", "doc_guard", "--modes", "base", "--doc-guard-modes", "sum"], "not in --modes"),
    ]
    for argv, message in cases:
        with pytest.raises(SystemExit):
            mod.main([str(a) for a in base + argv])
        assert message in capsys.readouterr().err
    # oracle as a generation mode is fine; it just never scores doc_guard.
    bb = ToyCompose()
    _run(monkeypatch, mod, bb, base + ["--splits", "dev,doc_guard", "--modes", "base,oracle",
                                       "--model-id", "fake/model", "--max-new-tokens", "64"])
    saved = json.loads(out.read_text())
    assert "doc_guard" not in saved["modes"]["oracle"]["checks_by_split"]
    assert saved["config"]["doc_guard_modes"] == ["base"]


# ---------------------------------------------------------------------------
# 4.3 Parity source (mutation: dropping the config or the base doc-guard check)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "field, value, check",
    [
        ("penalty", None, "config.repetition_penalty"),
        ("penalty", 1.1, "config.repetition_penalty"),
        ("model_id", "Qwen/Qwen2.5-Coder-7B-Instruct", "config.model_id"),
        ("max_new_tokens", 512, "config.max_new_tokens"),
        ("batch_size", 4, "config.batch_size"),
        ("hash_seeds", (0, 1, 2), "config.verifier_hash_seeds"),
    ],
)
def test_parity_source_config_mismatch_stops_before_the_model_loads(
    tmp_path, monkeypatch, files, field, value, check
):
    mod = _load_script()
    checks, _ = _frozen_doc_checks(mod)
    src = _source_summary(tmp_path / "src.json", mod, task_checks=checks, **{field: value})
    out = tmp_path / "compose.json"
    seen: dict = {}
    with pytest.raises(mod.ComposeParityError, match=re.escape(check)):
        _run(monkeypatch, mod, ToyCompose(), _crossed_argv(
            files, out, "--splits", "doc_guard", "--modes", "base", "--repetition-penalty", "1.0",
            "--parity-source", src), seen=seen)
    assert "cfgs" not in seen  # never loaded
    saved = json.loads(out.read_text())
    assert saved["parity"]["failed_at"] == "config"
    bad = [c for c in saved["parity"]["checks"] if c["status"] == "mismatch"]
    assert [c["check"] for c in bad] == [check]


@pytest.mark.parametrize(
    "key", ["model_id", "repetition_penalty", "max_new_tokens", "batch_size", "verifier_hash_seeds"]
)
def test_parity_source_that_does_not_record_a_required_key_stops_before_the_model_loads(
    tmp_path, monkeypatch, files, key
):
    """4.3 / review 2.6: a source summary without one of the required config
    keys cannot vouch for this run (a source that records no penalty looks
    the same at 1.0 and 1.1): mismatch, not the driver's 'absent_in_source'
    (mutation: the required keys checked with the driver's plain record)."""
    mod = _load_script()
    assert key in mod.REQUIRED_SOURCE_KEYS
    checks, _ = _frozen_doc_checks(mod)
    src = _source_summary(tmp_path / "src.json", mod, task_checks=checks)
    data = json.loads(src.read_text())
    del data["config"][key]
    src.write_text(json.dumps(data))
    out = tmp_path / "compose.json"
    seen: dict = {}
    with pytest.raises(mod.ComposeParityError, match=re.escape(f"config.{key}: the source summary does not record it")):
        _run(monkeypatch, mod, ToyCompose(), _crossed_argv(
            files, out, "--splits", "doc_guard", "--modes", "base", "--repetition-penalty", "1.0",
            "--parity-source", src), seen=seen)
    assert "cfgs" not in seen  # never loaded
    saved = json.loads(out.read_text())
    assert saved["parity"]["failed_at"] == "config"
    (record,) = [c for c in saved["parity"]["checks"] if c["check"] == f"config.{key}"]
    assert record["status"] == "mismatch" and record["detail"] == ["the source summary does not record it"]
    assert [c["check"] for c in saved["parity"]["checks"] if c["status"] == "mismatch"] == [f"config.{key}"]


def test_parity_source_base_doc_guard_must_reproduce_the_source(tmp_path, monkeypatch, files):
    mod = _load_script()
    checks, _ = _frozen_doc_checks(mod)
    argv_extra = ("--splits", "dev,doc_guard", "--modes", "base,only:A0", "--repetition-penalty", "1.0")
    # Matching source: passes, records the matches, base config passes penalty on.
    good = _source_summary(tmp_path / "good.json", mod, task_checks=checks)
    out = tmp_path / "ok.json"
    seen = _run(monkeypatch, mod, ToyCompose(), _crossed_argv(files, out, *argv_extra, "--parity-source", good))
    assert seen["cfgs"][0].repetition_penalty == 1.0
    saved = json.loads(out.read_text())
    assert saved["parity"]["n_mismatches"] == 0
    statuses = {c["check"]: c["status"] for c in saved["parity"]["checks"]}
    assert statuses["doc_guard.frozen.api100.task_checks"] == "match"
    assert all(s == "match" for s in statuses.values())
    assert set(saved["modes"]) == {"base", "only:A0"}
    # One task's checks differ in the source: stops right after the base mode.
    bad_checks = dict(checks)
    first = next(iter(bad_checks))
    bad_checks[first] = [bad_checks[first][0] - 1, bad_checks[first][1]]
    bad = _source_summary(tmp_path / "bad.json", mod, task_checks=bad_checks)
    out_bad = tmp_path / "bad_out.json"
    with pytest.raises(mod.ComposeParityError, match="doc_guard.frozen.api100.task_checks"):
        _run(monkeypatch, mod, ToyCompose(), _crossed_argv(files, out_bad, *argv_extra, "--parity-source", bad))
    saved = json.loads(out_bad.read_text())
    assert saved["parity"]["failed_at"] == "base" and list(saved["modes"]) == ["base"]
    # A source without frozen doc-guard checks cannot vouch for this run.
    none = _source_summary(tmp_path / "none.json", mod, task_checks=None)
    with pytest.raises(mod.ComposeParityError, match="does not record it"):
        _run(monkeypatch, mod, ToyCompose(), _crossed_argv(files, tmp_path / "n.json", *argv_extra,
                                                           "--parity-source", none))


def test_parity_source_coding_probe_settings_and_humaneval_audit(tmp_path, monkeypatch, files):
    mod = _load_script()
    drv = mod._driver()
    he = _he_file(tmp_path / "he" / "HumanEval.jsonl.gz")
    coding = _coding_cfg(mod, he)
    checks, _ = _frozen_doc_checks(mod)
    frozen_audit = {"passed": 2, "total": 3, "canonical_nll": 0.25,
                    "rows": [{"task_id": t, "passed": i < 2, "error": ""}
                             for i, t in enumerate(coding["audit_task_ids"])]}
    src = _source_summary(tmp_path / "src.json", mod, task_checks=checks, coding_probe=coding,
                          extra={"coding_probe": {"frozen": {"audit": frozen_audit}}})
    calls = []

    def fake_probe(backbone, problems, args):
        calls.append({"ids": [p.task_id for p in problems], "digest": backbone.loaded_digest,
                      "args": vars(args).copy()})
        res = dict(frozen_audit) if backbone.loaded_digest == base_digest else {
            **frozen_audit, "passed": 1}
        return {**res, "pass_rate": res["passed"] / 3, "errors": {}, "generation_seconds": 0.0}

    base_digest = function_digest(stack_blocks([], template=files.states["a0"]))
    monkeypatch.setattr(drv, "_measure_coding_probe", fake_probe)
    out = tmp_path / "compose.json"
    _run(monkeypatch, mod, ToyCompose(), _crossed_argv(
        files, out, "--splits", "doc_guard", "--modes", "base,sum", "--repetition-penalty", "1.0",
        "--parity-source", src, "--coding-probe-path", he, "--humaneval-audit", "3"))
    saved = json.loads(out.read_text())
    assert [c["ids"] for c in calls] == [coding["audit_task_ids"]] * 3  # base + 2 diagonal sums
    ns = calls[0]["args"]
    assert (ns["coding_probe_max_new_tokens"], ns["coding_probe_batch_size"],
            ns["coding_probe_timeout"], ns["verifier_hash_seeds"]) == (384, 4, 10.0, "0")
    assert drv._first_hash_seed(SimpleNamespace(**ns)) == 0
    assert set(saved["humaneval"]["modes"]) == {"base", "sum:A0+B0", "sum:A1+B1"}
    assert saved["humaneval"]["modes"]["sum:A0+B0"]["active_blocks"] == ["A0", "B0"]
    he_rec = [c for c in saved["parity"]["checks"] if c["check"].startswith("coding_probe.frozen.audit")]
    assert he_rec[0]["status"] == "match" and he_rec[0]["enforced"] is False
    assert [c for c in saved["parity"]["checks"] if c["check"] == "config.coding_probe"][0]["status"] == "match"
    # The namespace is the source's settings, so what can differ is the local
    # HumanEval data behind them: refused before the model loads.
    for key, value in (("audit_task_ids", coding["audit_task_ids"][::-1]),
                       ("gate_task_ids", coding["gate_task_ids"][::-1]),
                       ("file", "HumanEvalPlus.jsonl.gz")):
        src_bad = _source_summary(tmp_path / f"src_{key}.json", mod, task_checks=checks,
                                  coding_probe={**coding, key: value})
        seen: dict = {}
        with pytest.raises(mod.ComposeParityError, match="config.coding_probe"):
            _run(monkeypatch, mod, ToyCompose(), _crossed_argv(
                files, tmp_path / f"o_{key}.json", "--splits", "doc_guard", "--modes", "base",
                "--repetition-penalty", "1.0", "--parity-source", src_bad,
                "--coding-probe-path", he, "--humaneval-audit", "3"), seen=seen)
        assert "cfgs" not in seen


def test_humaneval_and_interference_need_a_parity_source(tmp_path, files, capsys):
    mod = _load_script()
    out = tmp_path / "c.json"
    for argv, message in (
        (["--humaneval-audit", "3"], "--humaneval-audit needs --parity-source"),
        (["--interference"], "--interference KL on the HumanEval audit needs --parity-source"),
        (["--humaneval-modes", "base"], "--humaneval-modes needs --humaneval-audit"),
    ):
        with pytest.raises(SystemExit):
            mod.main([str(a) for a in _crossed_argv(files, out, *argv)])
        assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 4.4 Function digest (mutation: a raw digest, or a missing scale fold)
# ---------------------------------------------------------------------------
def test_function_digest_survives_grow_rank() -> None:
    v1 = _rand_state(4, 8.0, 7)
    grown = _grow(v1, 21)  # real HybridLlmBackbone.grow_rank: rank 8, alpha 8
    assert grown.rank == 8 and grown.alpha == 8.0
    old = slice_block(grown, 0, 4)
    for key in KEYS:
        # The raw tensors differ (grow_rank doubled B) ...
        assert torch.equal(grown.layers[key][1][:, :4], v1.layers[key][1] * 2.0)
        assert not torch.equal(old.layers[key][1], v1.layers[key][1])
    # ... the function does not.
    assert function_digest(old) == function_digest(v1)
    assert raw_digest(old) != raw_digest(v1)
    assert function_digest(slice_block(v1, 0, 4)) == function_digest(v1)
    # The crossed sum A + B[4:8) is the in-run candidate, bit for bit.
    summed = stack_blocks([v1, slice_block(grown, 4, 8)])
    assert function_digest(summed) == function_digest(grown)
    for key in KEYS:
        assert torch.equal(summed.layers[key][0], grown.layers[key][0])
        assert torch.equal(summed.layers[key][1], grown.layers[key][1])
    # Scale is part of the function; A and B are both covered.
    assert function_digest(AdapterState(4, 16.0, v1.layers)) != function_digest(v1)
    other = v1.clone()
    other.layers["q_proj"] = (other.layers["q_proj"][0] + 1e-6, other.layers["q_proj"][1])
    assert function_digest(other) != function_digest(v1)


def test_expect_a_digest_checks_the_a_part_of_every_b_file(tmp_path, monkeypatch, files, capsys):
    mod = _load_script()
    out = tmp_path / "c.json"
    _run(monkeypatch, mod, ToyCompose(), _crossed_argv(
        files, out, "--modes", "base", "--expect-a-digest", files.a0))
    saved = json.loads(out.read_text())
    b_info = [b for b in saved["config"]["blocks"] if b["role"] == "B"]
    assert all(b["a_part"]["matches_expected"] is True for b in b_info)
    assert all(b["a_part"]["function_digest"] == function_digest(files.states["a0"]) for b in b_info)
    assert saved["config"]["crossed"]["expect_a_digest"]["function_digest"] == function_digest(
        files.states["a0"])
    # A B file grown from another stage-A adapter is refused.
    argv = _crossed_argv(files, out, "--modes", "base", "--expect-a-digest", files.a0)
    argv[argv.index(f"1={files.b1}:4:8")] = f"1={files.b_other}:4:8"
    with pytest.raises(SystemExit):
        mod.main([str(a) for a in argv])
    assert "--expect-a-digest: the A part [0, 4) of" in capsys.readouterr().err
    # So is a B range with no A part in front of it.
    argv = _crossed_argv(files, out, "--modes", "base", "--expect-a-digest", files.a0)
    argv[argv.index(f"1={files.b1}:4:8")] = f"1={files.b1}:0:4"
    with pytest.raises(SystemExit):
        mod.main([str(a) for a in argv])
    assert "no A part" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Crossed modes, row cache, null rows, mechanism flag
# ---------------------------------------------------------------------------
def test_crossed_mode_parsing() -> None:
    mod = _load_script()
    diag = mod.crossed_pairs("diagonal", 4, 4)
    assert diag == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert len(mod.crossed_pairs("all", 4, 4)) == 16 and mod.crossed_pairs("none", 4, 4) == []
    assert mod.crossed_pairs("diagonal", 4, 0) == []
    modes = mod.parse_crossed_modes("base,only,sum", 2, 2, mod.crossed_pairs("diagonal", 2, 2))
    assert modes == ["base", "only:A0", "only:A1", "only:B0", "only:B1", "sum:A0+B0", "sum:A1+B1"]
    assert mod.parse_crossed_modes("sum:A1+B0,base,base", 2, 2, []) == ["sum:A1+B0", "base"]
    assert mod.parse_crossed_modes("only", 2, 0, []) == ["only:A0", "only:A1"]
    for bad in ("oracle", "only:A2", "sum:B0+A0", "sum:A0+B5", "only:0", "sum"):
        if bad == "sum":
            assert mod.parse_crossed_modes(bad, 2, 2, []) == []
            continue
        with pytest.raises(ValueError):
            mod.parse_crossed_modes(bad, 2, 2, diag)
    assert mod.crossed_active("base") == ()
    assert mod.crossed_active("only:B3") == ("B3",)
    assert mod.crossed_active("sum:A0+B2") == ("A0", "B2")


def test_crossed_flag_errors(tmp_path, files, capsys):
    mod = _load_script()
    out = tmp_path / "c.json"
    cases = [
        (["--block", f"0={files.a0}", "--a-block", f"0={files.a1}", "--out", out], "exclusive"),
        (["--out", out], "required: --block"),
        (["--a-block", f"0={files.a0}", "--a-block", f"1={files.a1}", "--out", out], "same stage"),
        (["--a-block", f"0={files.a0}", "--b-block", f"0={files.b0}:4:8", "--out", out], "different stages"),
        (["--a-block", f"0={files.a0}", "--b-block", f"1={files.b0}", "--out", out], "START:END"),
        (["--a-block", f"0={files.b0}", "--out", out], "give the A block"),
        (["--block", f"0={files.a0}", "--interference", "--out", out], "need --a-block"),
        (["--block", f"0={files.a0}", "--nll-pairs", "all", "--out", out], "needs --a-block"),
        (["--a-block", f"0={files.a0}", "--null-batch-size", "1", "--out", out], "go together"),
        (["--a-block", f"0={files.a0}", "--pairs-a", files.a0, "--out", out], "need --interference"),
        (["--block", f"0={files.a0}", "--mechanism", "sparse", "--out", out],
         "--mechanism sparse needs --a-block/--b-block"),
        (["--block", f"0={files.a0}", "--sparse-decode", "csr", "--out", out],
         "--sparse-decode needs --mechanism sparse"),
        (["--block", f"0={files.a0}", "--repetition-penalty", "0", "--out", out], "must be > 0"),
    ]
    for argv, message in cases:
        with pytest.raises(SystemExit):
            mod.main([str(a) for a in argv])
        assert message in capsys.readouterr().err, message


def test_rows_are_cached_by_active_function_digests(tmp_path, monkeypatch, files):
    mod = _load_script()
    bb = ToyCompose()
    out = tmp_path / "c.json"
    argv = _crossed_argv(files, out, "--splits", "dev", "--modes", "only:A0,only:A1")
    argv[argv.index(f"0={files.a1}")] = f"0={files.a0}"  # A1 is the same block as A0
    _run(monkeypatch, mod, bb, argv)
    saved = json.loads(out.read_text())
    assert saved["modes"]["only:A1"]["active_digests"] == saved["modes"]["only:A0"]["active_digests"]
    # only:A1 came from the cache: one generation pass over the dev split.
    assert sum(b["size"] for b in bb.batches) == 4
    strip = lambda rows: [{k: v for k, v in r.items() if k != "active_blocks"} for r in rows]  # noqa: E731
    assert strip(saved["modes"]["only:A1"]["rows"]) == strip(saved["modes"]["only:A0"]["rows"])
    assert {tuple(r["active_blocks"]) for r in saved["modes"]["only:A1"]["rows"]} == {("A1",)}


def test_null_rows_rescore_the_api0_splits_one_task_per_batch(tmp_path, monkeypatch, files):
    mod = _load_script()

    def policy(task, prompt, digest, batch_len):
        # A batch partner flips one stage-A dev task: the flip floor.
        if task.task_id.startswith("dev_episode_log_004"):
            return 4 if batch_len == 1 else 0
        return _default_policy(task, prompt, digest, batch_len)

    bb = ToyCompose(policy)
    out = tmp_path / "c.json"
    _run(monkeypatch, mod, bb, _crossed_argv(
        files, out, "--splits", "dev,locked,doc_guard", "--modes", "base,only",
        "--null-batch-size", "1", "--null-modes", "only:A0,only:B0,sum:A1+B1"))
    saved = json.loads(out.read_text())
    null = saved["null"]
    assert null["batch_size"] == 1 and null["splits"] == ["dev", "locked"]
    assert list(null["modes"]) == ["only:A0", "only:B0", "sum:A1+B1"]
    n_api0 = 4 + 6
    null_batches = bb.batches[-3 * n_api0:]
    assert all(b["size"] == 1 and not any(b["api"]) for b in null_batches)
    for mode in ("only:A0", "only:B0"):
        assert null["modes"][mode]["vs_regular"] == {
            "n_tasks": n_api0, "n_tasks_changed": 1, "abs_check_change": 4, "net_check_change": 4,
        }
        assert [r["split"] for r in null["modes"][mode]["rows"]] == ["dev"] * 4 + ["locked"] * 6
    # sum:A1+B1 was not a generation mode here: no regular rows to compare.
    assert "vs_regular" not in null["modes"]["sum:A1+B1"]
    assert saved["config"]["null"] == {"batch_size": 1, "modes": ["only:A0", "only:B0", "sum:A1+B1"]}


# ---------------------------------------------------------------------------
# Interference: held-out NLL, sleep-pair NLL, KL, rho
# ---------------------------------------------------------------------------
def _toy_scorer(mod, bb, blocks, *, max_seq_len=60000):
    args = SimpleNamespace(max_new_tokens=64, batch_size=2, max_seq_len=max_seq_len)
    return mod.Scorer(bb, blocks, next(iter(blocks.values())), None, args, legacy=False)


def test_heldout_nll_is_the_reference_under_the_exact_eval_prompt() -> None:
    mod = _load_script()
    bb = ToyCompose()
    a0, b0 = _rand_state(4, 8.0, 31), _rand_state(4, 4.0, 32)
    scorer = _toy_scorer(mod, bb, {"A0": a0, "B0": b0})
    task = tasks_for_stages(make_repo_api_suite()["dev"], [1])[0]
    prompt, completion = mod.reference_pair(bb, task)
    assert prompt == build_repo_api_prompt(bb, task) and API_MARK not in prompt
    assert completion == "```python\n" + task.reference_code.strip() + "\n```" + "~"
    p100, c100 = mod.reference_pair(bb, task, api100=True)
    assert p100 == build_repo_api_prompt(bb, with_api_context(task)) and c100 == completion
    assert api_excerpt(1).strip() in p100
    res = scorer.nll("heldout_api0", task.task_id, (prompt, completion), ("A0", "B0"))
    # Independent: the stacked delta on the wrappers, cross-entropy on the completion tokens.
    bb.load_adapter_state(stack_blocks([a0, b0]), activate_name="check")
    enc = bb.tokenize_pair(prompt, completion, max_length=60000)
    ids = torch.tensor([enc["input_ids"]])
    labels = torch.tensor([enc["labels"]])
    with torch.no_grad():
        logits = bb.model(input_ids=ids).logits
    want = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)
    assert res["tokens"] == int((labels != -100).sum())
    assert res["nll"] == pytest.approx(float(want), rel=1e-6)
    assert "truncated_from" not in res
    # A different active set gives a different number; the same set is cached.
    other = scorer.nll("heldout_api0", task.task_id, (prompt, completion), ("A0",))
    assert other["nll"] != res["nll"]
    n_cached = len(scorer.nll_cache)
    assert scorer.nll("heldout_api0", task.task_id, (prompt, completion), ("A0", "B0")) == res
    assert len(scorer.nll_cache) == n_cached
    # A completion cut by max_seq_len is flagged.
    short = _toy_scorer(mod, ToyCompose(), {"A0": a0, "B0": b0}, max_seq_len=200)
    cut = short.nll("heldout_api0", task.task_id, (prompt, completion), ())
    assert cut["truncated_from"] == len(completion) and cut["tokens"] < len(completion)


def test_rho_is_the_other_stage_over_own_stage_response() -> None:
    mod = _load_script()
    bb = ToyCompose()
    blocks = {"A0": _rand_state(2, 4.0, 41), "B0": _rand_state(3, 2.0, 42)}
    scorer = _toy_scorer(mod, bb, blocks)
    pairs_a = [("ab", "cdcdcd~"), ("efg", "hh~")]
    pairs_b = [("mnop", "qrqr~"), ("uv", "wxwxwxw~"), ("z", "yy~")]
    rho = mod.rho_report(bb, scorer, ["A0"], ["B0"], pairs_a, pairs_b, 60000)
    # Independent: capture each wrapper's input under the base, apply the dense delta.
    bb.load_adapter_state(stack_blocks([], template=blocks["A0"]), activate_name="base")

    def response(pairs):
        seen = {k: [] for k in KEYS}
        hooks = [w.register_forward_hook(lambda m, i, o, k=k: seen[k].append(i[0].detach()))
                 for k, w in bb.wrappers.items()]
        n = 0
        with torch.no_grad():
            for pair in pairs:
                batch = bb.collate_pairs([pair])
                n += int(batch["attention_mask"].sum())
                bb.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        for h in hooks:
            h.remove()
        out = {}
        for name, state in blocks.items():
            for key in KEYS:
                a, b = state.layers[key]
                delta = (state.alpha / state.rank) * (b.double() @ a.double())
                x = torch.cat([t.reshape(-1, 8) for t in seen[key]]).double()
                out[(name, key)] = float(((x @ delta.t()) ** 2).sum() / n) ** 0.5
        return out

    on_a, on_b = response(pairs_a), response(pairs_b)
    for key in KEYS:
        assert rho["A0"]["per_module"][key] == pytest.approx(on_b[("A0", key)] / on_a[("A0", key)], rel=1e-5)
        assert rho["B0"]["per_module"][key] == pytest.approx(on_a[("B0", key)] / on_b[("B0", key)], rel=1e-5)
    assert rho["B0"]["by_type"] == {k: rho["B0"]["per_module"][k] for k in KEYS}
    assert rho["B0"]["own_stage"] == "B" and rho["A0"]["own_stage"] == "A"
    assert rho["B0"]["n_tokens"] == {"own": sum(len(p) + len(c) for p, c in pairs_b),
                                     "other": sum(len(p) + len(c) for p, c in pairs_a)}
    # A block with no response on its own inputs has no ratio.
    zero = {"A0": blocks["A0"], "B0": AdapterState(3, 2.0, {k: (a, b * 0) for k, (a, b) in blocks["B0"].layers.items()})}
    rho0 = mod.rho_report(bb, _toy_scorer(mod, bb, zero), ["A0"], ["B0"], pairs_a, pairs_b, 60000)
    assert rho0["B0"]["median"] is None and rho0["B0"]["per_module"]["q_proj"] is None


def _problems(n=3):
    return [
        HumanEvalProblem(task_id=f"HumanEval/{i}", prompt=f"def f{i}(x):\n    \"\"\"plus {i}\"\"\"\n",
                         entry_point=f"f{i}", canonical_solution=f"    return x + {i}\n",
                         test="def check(c):\n    pass\n")
        for i in range(n)
    ]


def test_kl_is_base_to_mode_on_the_canonical_completion() -> None:
    mod = _load_script()
    bb = ToyCompose()
    blocks = {"A0": _rand_state(4, 8.0, 51), "B0": _rand_state(4, 8.0, 52)}
    scorer = _toy_scorer(mod, bb, blocks)
    problems = _problems()
    scorer.load((), "base")
    cache, self_kl = mod.kl_entries(bb, problems, topk=mod.KL_TOPK, max_length=60000)
    assert self_kl["mean"] == pytest.approx(0.0, abs=1e-6)
    scorer.load(("A0", "B0"), "sum")
    res = mod.kl_vs_cache(bb, problems, cache)
    # Independent: VOCAB (32) < 64, so top-64 KL is the full KL(base || mode).
    assert VOCAB < mod.KL_TOPK
    total, n_total = 0.0, 0
    for problem in problems:
        prompt, completion = canonical_pair(bb, problem)
        batch = bb.collate_pairs([(prompt, completion)])
        rows = (batch["labels"][0, 1:] != -100).nonzero(as_tuple=True)[0]
        with torch.no_grad():
            bb.load_adapter_state(stack_blocks([], template=blocks["A0"]), activate_name="b")
            lp = torch.log_softmax(bb.model(input_ids=batch["input_ids"]).logits[0, rows].double(), -1)
            bb.load_adapter_state(stack_blocks([blocks["A0"], blocks["B0"]]), activate_name="s")
            lq = torch.log_softmax(bb.model(input_ids=batch["input_ids"]).logits[0, rows].double(), -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        assert res["per_problem"][problem.task_id]["kl"] == pytest.approx(float(kl.mean()), rel=1e-4)
        assert res["per_problem"][problem.task_id]["n_positions"] == int(rows.numel())
        total += float(kl.sum())
        n_total += int(rows.numel())
    assert res["mean"] == pytest.approx(total / n_total, rel=1e-4) and res["n_positions"] == n_total


def test_read_pairs_jsonl(tmp_path) -> None:
    mod = _load_script()
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"prompt": "p1", "completion": "c1<eos>"}) + "\n\n"
                    + json.dumps({"prompt": "p2", "completion": "c2<eos>", "extra": 1}) + "\n")
    assert mod.read_pairs_jsonl(path) == [("p1", "c1<eos>"), ("p2", "c2<eos>")]
    # The driver's --init-promoted-pairs reader takes the same file.
    assert mod._driver()._read_pairs_jsonl(path) == mod.read_pairs_jsonl(path)
    path.write_text(json.dumps({"prompt": "p1"}) + "\n")
    with pytest.raises(ValueError, match="prompt"):
        mod.read_pairs_jsonl(path)
    path.write_text("\n")
    with pytest.raises(ValueError, match="no pairs"):
        mod.read_pairs_jsonl(path)


def test_crossed_interference_end_to_end_schema(tmp_path, monkeypatch, files):
    mod = _load_script()
    he = _he_file(tmp_path / "he" / "HumanEval.jsonl.gz")
    coding = _coding_cfg(mod, he)
    checks, _ = _frozen_doc_checks(mod)
    src = _source_summary(tmp_path / "src.json", mod, task_checks=checks, coding_probe=coding,
                          max_seq_len=60000)
    pa = tmp_path / "stageA_pairs.jsonl"
    pb = tmp_path / "stageB_pairs.jsonl"
    pa.write_text("".join(json.dumps({"prompt": f"a{i}", "completion": f"x{i}y~"}) + "\n" for i in range(3)))
    pb.write_text("".join(json.dumps({"prompt": f"b{i}", "completion": f"zz{i}~"}) + "\n" for i in range(2)))
    out = tmp_path / "compose.json"
    bb = ToyCompose()
    _run(monkeypatch, mod, bb, _crossed_argv(
        files, out, "--splits", "dev,extra_dev,probation,locked,doc_guard", "--max-seq-len", "60000",
        "--repetition-penalty", "1.0", "--parity-source", src, "--coding-probe-path", he,
        "--interference", "--pairs-a", pa, "--pairs-b", pb))
    saved = json.loads(out.read_text())
    gen = ["base", "only:A0", "only:A1", "only:B0", "only:B1", "sum:A0+B0", "sum:A1+B1"]
    assert list(saved["modes"]) == gen and saved["config"]["modes"] == gen
    for mode in gen:
        assert saved["modes"][mode]["active_digests"] == [
            function_digest(s) for s in _mode_states(files, mode)]
    inter = saved["interference"]
    sums = [f"sum:A{i}+B{j}" for i in range(2) for j in range(2)]
    assert list(inter["modes"]) == ["base", "only:A0", "only:A1", "only:B0", "only:B1", *sums]
    assert len(inter["tasks"]) == 16
    assert {v["stage"] for v in inter["tasks"].values()} == {0, 1}
    assert sum(1 for v in inter["tasks"].values() if v["split"] == "locked") == 6
    for mode, entry in inter["modes"].items():
        assert set(entry["heldout_api0"]) == set(inter["tasks"])
        assert ("heldout_api100" in entry) == (mode in ("base", "sum:A0+B0", "sum:A1+B1"))
        assert ("kl_humaneval" in entry) == (mode in ("sum:A0+B0", "sum:A1+B1"))
        assert len(entry["pairs_a"]) == 3 and len(entry["pairs_b"]) == 2
    kl = inter["modes"]["sum:A0+B0"]["kl_humaneval"]
    assert set(kl["per_problem"]) == set(coding["audit_task_ids"]) and kl["mean"] > 0
    assert inter["kl"]["problems"] == coding["audit_task_ids"]
    assert set(inter["rho"]) == {"A0", "A1", "B0", "B1"}
    assert inter["pairs"]["a"]["n"] == 3 and inter["pairs"]["b"]["n"] == 2
    # Held-out api0 numbers of a sum differ from its parts' (the deltas act).
    t0 = next(iter(inter["tasks"]))
    vals = {m: inter["modes"][m]["heldout_api0"][t0]["nll"] for m in ("base", "only:A0", "sum:A0+B0")}
    assert len(set(vals.values())) == 3
    # The interference block landed after the base mode, before the others:
    # every regular generation mode is in the file and parity passed.
    assert saved["parity"]["n_mismatches"] == 0
    assert saved["config"]["interference"] is True and saved["config"]["crossed"]["nll_pairs"] == "all"


def _mode_states(files, mode):
    a = {"A0": files.states["a0"], "A1": files.states["a1"]}
    b = {
        "B0": slice_block(HybridLlmBackbone.load_adapter_file(files.b0), 4, 8),
        "B1": slice_block(HybridLlmBackbone.load_adapter_file(files.b1), 4, 8),
    }
    names = [] if mode == "base" else ([mode[5:]] if mode.startswith("only:") else mode[4:].split("+"))
    return [{**a, **b}[n] for n in names]


# ---------------------------------------------------------------------------
# Defaults unchanged: the section-9 usage reproduces efab520 exactly
# ---------------------------------------------------------------------------
def _old_script(tmp_path):
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:scripts/compose_adapters_eval.py"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"cannot read the {BASE_COMMIT} compose script: {proc.stderr}")
    path = tmp_path / "compose_adapters_eval_base.py"
    path.write_text(proc.stdout)
    return _load_script(path, name="compose_adapters_eval_base")


def _untimed(saved):
    for entry in saved["modes"].values():
        entry.pop("seconds")
    return saved


@pytest.mark.parametrize(
    "argv",
    [
        # Section 9 (docs/EXPERIMENTS.md): v1 + a stage-B candidate tuned from base.
        ["--block", "0={a0}", "--block", "1={a1}", "--modes", "base,only:0,sum,only:1",
         "--splits", "dev,extra_dev,probation,locked"],
        # Defaults: locked only, base,sum,oracle; a grown file cut into its blocks.
        ["--block", "0={b0}:0:4", "--block", "1={b0}:4:8"],
        # The whole-grown-file warning, one stage, oracle.
        ["--block", "1={b0}", "--modes", "oracle,only:1", "--splits", "probation,locked",
         "--stages", "1", "--batch-size", "3"],
    ],
)
def test_default_usage_is_byte_identical_to_efab520(tmp_path, monkeypatch, capsys, files, argv):
    old = _old_script(tmp_path)
    new = _load_script()
    argv = [a.format(a0=files.a0, a1=files.a1, b0=files.b0) for a in argv]
    runs = {}
    for name, mod in (("old", old), ("new", new)):
        bb = ToyCompose()
        out = tmp_path / f"{name}.json"
        seen: dict = {}

        def load(cfg, seen=seen, bb=bb):
            seen["cfg"] = cfg
            return bb

        monkeypatch.setattr(mod.HybridLlmBackbone, "load", staticmethod(load))
        monkeypatch.setattr(mod, "RealPytestVerifier", FakeVerifier)
        monkeypatch.setattr("sys.argv", ["compose_adapters_eval.py", *argv, "--out", str(out)])
        mod.main()
        stdout = re.sub(r"loaded (\S+) in [0-9.]+s", r"loaded \1", capsys.readouterr().out)
        runs[name] = (seen["cfg"], bb.calls, stdout, out.read_text())
    (cfg_o, calls_o, out_o, text_o), (cfg_n, calls_n, out_n, text_n) = runs["old"], runs["new"]
    assert cfg_n == cfg_o
    assert calls_n == calls_o
    assert out_n.replace(str(tmp_path / "new.json"), "OUT") == out_o.replace(str(tmp_path / "old.json"), "OUT")
    assert _untimed(json.loads(text_n)) == _untimed(json.loads(text_o))
    # Same text layout too (indent, key order), timings aside.
    strip = lambda t: re.sub(r'"seconds": [0-9.e-]+', '"seconds": 0', t)  # noqa: E731
    assert strip(text_n) == strip(text_o)


# ---------------------------------------------------------------------------
# 4.5 B independent of A under grow_mask (real Qwen2.5-Coder-0.5B, fp32 CPU)
# (mutation: the training mask not applied)
# ---------------------------------------------------------------------------
QWEN05 = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def _qwen05_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(
        isinstance(try_to_load_from_cache(QWEN05, name), str)
        for name in ("config.json", "model.safetensors", "tokenizer.json")
    )


USER_B = [
    ("Write `save_state(path, state)` that writes a dict to path atomically as JSON.",
     "```python\ndef save_state(path, state):\n    _atomic_write_json(Path(path), state)\n```"),
    ("Write `log_event(path, event)` appending one record to a JSONL log file.",
     "```python\ndef log_event(path, event):\n    _append_jsonl(Path(path), event)\n```"),
]
USER_QA = [("What is 2 + 3?", "5"), ("Name the Python keyword that defines a function.", "def")]
USER_GENERAL = [("Write `add(a, b)` returning the sum of two numbers.",
                 "```python\ndef add(a, b):\n    return a + b\n```")]


@pytest.fixture(scope="module")
def qwen05():
    if not _qwen05_cached():
        pytest.skip(f"{QWEN05} is not in the local HF cache")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        torch.set_num_threads(6)
        bb = HybridLlmBackbone.load(HybridBackboneConfig(
            model_id=QWEN05, load_in_4bit=False, compute_dtype="float32", device="cpu",
            local_files_only=True, adapter_rank=4, adapter_alpha=8.0, max_seq_len=256,
            gradient_checkpointing=True, repetition_penalty=1.0,
        ))
    v0 = bb.adapter_bank["v0"].clone()

    def pairs(users):
        return [(bb.format_prompt(u), c + bb.tokenizer.eos_token) for u, c in users]

    return SimpleNamespace(bb=bb, v0=v0, b=pairs(USER_B), qa=pairs(USER_QA), general=pairs(USER_GENERAL))


def _stage_b_block(env, a_seed: int, *, masked: bool):
    """The runner's grow_mask stage-B tune (frozen_rank 4, lr compensation 2,
    anchor on the grown snapshot, replay, KL distillation) on top of an A
    block with the given values; returns the trained B block."""
    bb = env.bb
    bb.load_adapter_state(env.v0, activate_name="v0")
    gen = torch.Generator().manual_seed(a_seed)
    for _key, w in sorted(bb.wrappers.items()):
        w.lora_A.data.copy_(torch.randn(w.lora_A.shape, generator=gen) * 0.05)
        w.lora_B.data.copy_(torch.randn(w.lora_B.shape, generator=gen) * 0.05)
    bb.grow_rank(4, seed=77)
    anchor = bb.snapshot_adapter(name="grown")
    kw = {"frozen_rank": 4, "lora_b_lr_scale": 2.0}
    if masked:
        kw["train_rank_mask"] = [0.0] * 4 + [1.0] * 4
    res = bb.tune(
        env.b, steps=4, lr=1e-3, batch_size=1, retention_examples=env.qa, retention_weight=0.2,
        anchor_state=anchor, anchor_weight=0.01, weight_decay=0.0, max_length=256,
        score_batch_size=2, seed=5, distill_examples=env.general, distill_weight=1.0,
        distill_topk=16, **kw,
    )
    assert not res.get("diverged")
    return {k: (w.lora_A.detach()[4:].clone(), w.lora_B.detach()[:, 4:].clone())
            for k, w in bb.wrappers.items()}


def _same(x, y) -> bool:
    return all(torch.equal(x[k][0], y[k][0]) and torch.equal(x[k][1], y[k][1]) for k in x)


def test_b_block_is_independent_of_the_a_values_under_the_training_mask(qwen05) -> None:
    masked_1 = _stage_b_block(qwen05, 1, masked=True)
    masked_2 = _stage_b_block(qwen05, 2, masked=True)
    # The B block moved (it trained) ...
    assert any(torch.count_nonzero(b) for _a, b in masked_1.values())
    # ... and is bitwise the same whatever the frozen A block holds.
    assert _same(masked_1, masked_2)
    # Control: without the mask the A block acts in training, and B differs.
    unmasked_1 = _stage_b_block(qwen05, 1, masked=False)
    unmasked_2 = _stage_b_block(qwen05, 2, masked=False)
    assert not _same(unmasked_1, unmasked_2)
