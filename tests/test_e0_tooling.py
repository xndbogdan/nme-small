"""Step 3 Gate 0: driver --stream-parity, scripts/export_stage_pairs.py and
scripts/e0_tax_report.py (the E0 Phase-0 tooling besides compose).

Numbers refer to section 4 "Gate 0" of .claude/v07b_wip/step3_design_review.md;
tests 1-5 live in tests/test_compose_e0.py.  Each test names the mutation it
must catch.  CPU only, no model: driver runs use the test fakes of
tests/test_repo_api_experiment.py / test_doc_guard.py / test_cartridge_driver.py,
the report reads synthetic summaries and compose JSONs.
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nme.hybrid_backbone import AdapterState
from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import make_repo_api_suite
from nme.idle_sleep import SleepEpisode, append_episode
from test_cartridge_driver import _cart_run_args, _cartridge_backbone, _diff_paths, _scrub
from test_doc_guard import RecordingBackbone, _all_tasks
from test_repo_api_experiment import (
    FakeBackbone,
    GrowableFakeBackbone,
    _driver_args,
    _fake_retention,
    _load_driver,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "efab520"


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(6)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _export_module():
    return _load_module(ROOT / "scripts" / "export_stage_pairs.py", "export_stage_pairs")


def _report_module():
    return _load_module(ROOT / "scripts" / "e0_tax_report.py", "e0_tax_report")


# ===========================================================================
# Driver: --stream-parity (plan 3.4; section 4 tests 6 and 7)
# ===========================================================================
def test_stream_parity_on_by_mechanism_and_flag() -> None:
    """Test 7: on for sparse or kv_cartridge with --stream-from, and for LoRA
    only with --stream-parity (mutation: LoRA always on, or never on)."""
    driver = _load_driver()
    on = driver._stream_parity_on
    src = Path("src.json")
    assert on(SimpleNamespace(mechanism="kv_cartridge", stream_from=src))
    assert on(SimpleNamespace(mechanism="sparse", stream_from=src))
    assert on(SimpleNamespace(mechanism="lora", stream_from=src, stream_parity=True))
    assert not on(SimpleNamespace(mechanism="lora", stream_from=src, stream_parity=False))
    assert not on(SimpleNamespace(mechanism="lora", stream_from=src))
    # Hand-built namespaces without --mechanism are LoRA runs.
    assert not on(SimpleNamespace(stream_from=src))
    assert on(SimpleNamespace(stream_from=src, stream_parity=True))
    for mechanism in ("lora", "kv_cartridge", "sparse"):
        for flag in (False, True):
            assert not on(SimpleNamespace(mechanism=mechanism, stream_from=None, stream_parity=flag))


def test_router_parity_skipped_records_name_the_router_checks() -> None:
    driver = _load_driver()
    src = {"nme": {"stage_history": [{"stage": 1, "sleep_cycles": [{"router": {"fingerprint": "b"}}],
                                      "routing": {"router": {"fingerprint": "b"}}}]}}
    compared = driver._router_parity_records(src, 1, copy.deepcopy(src["nme"]["stage_history"][0]))
    skipped = driver._router_parity_skipped(1, "grow_mask")
    assert [r["check"] for r in skipped] == [r["check"] for r in compared]
    assert [r["where"] for r in skipped] == [r["where"] for r in compared] == ["stage 1 router"] * 2
    assert all(r["status"] == "skipped" and r["reason"] == "no router (--stage-isolation grow_mask)"
               for r in skipped)


def test_apply_parity_names_the_mechanism_and_never_raises_on_skipped(tmp_path, capsys) -> None:
    driver = _load_driver()
    out = tmp_path / "summary.json"
    payload: dict = {}
    driver._apply_parity(payload, out, "SRC", "stage 0 router",
                         driver._router_parity_skipped(0, "grow_mask"), mechanism="lora")
    assert "stream parity (stage 0 router) vs SRC: skipped 2" in capsys.readouterr().out
    saved = json.loads(out.read_text())["stream_parity"]
    assert saved["n_mismatches"] == 0 and "failed_at" not in saved and len(saved["checks"]) == 2
    bad = [{"where": "frozen", "check": "x", "status": "mismatch", "detail": ["d"]}]
    with pytest.raises(driver.StreamParityError, match="this lora run diverged from its source run at frozen"):
        driver._apply_parity(payload, out, "SRC", "frozen", bad, mechanism="lora")
    # kv_cartridge (and every caller that predates --stream-parity): the old text.
    with pytest.raises(driver.StreamParityError) as info:
        driver._apply_parity({}, out, "SRC", "frozen", bad)
    assert str(info.value) == (
        "--stream-from SRC: this kv_cartridge run diverged from its source run at frozen:\n  x: d"
    )


def _run_nme(driver, tmp_path, name, args, suite, backbone):
    out_dir = tmp_path / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    payload: dict = {}
    result = driver.run_nme(
        backbone, suite, RealPytestVerifier(timeout=20.0), args, [0, 1],
        driver._build_retention_ctx(backbone), backbone.adapter_bank["v0"], out_dir, payload, out_path,
    )
    return result, out_path


def _with_routers(src_path: Path, dest: Path, fingerprints=("aaaa", "bbbb")) -> Path:
    """A copy of a router-less source summary that records route routers."""
    data = json.loads(src_path.read_text())
    for entry, fp in zip(data["nme"]["stage_history"], fingerprints):
        for cycle in entry["sleep_cycles"]:
            cycle["router"] = {"fingerprint": fp}
        entry["routing"] = {"router": {"fingerprint": fp}}
    dest.write_text(json.dumps(data))
    return dest


def test_grow_mask_stream_parity_skips_the_routers_and_route_still_enforces_them(tmp_path, monkeypatch) -> None:
    """Test 6: a LoRA --stream-parity grow_mask run records the routers as
    skipped and does not raise; under route a router mismatch still raises
    (mutation: skipping under route too; or not skipping under grow_mask, where
    "source has it, run lacks it" would stop every grow_mask arm)."""
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    train_ids = {t.task_id for t in suite["train"]}

    # A plain LoRA source run, then the same summary as if it had route routers.
    _src, src_plain = _run_nme(driver, tmp_path, "src", _driver_args(tmp_path), suite,
                               FakeBackbone(_all_tasks(suite), train_ids))
    src = _with_routers(src_plain, tmp_path / "src_route.json")

    bb = GrowableFakeBackbone(_all_tasks(suite), train_ids)
    args = _driver_args(tmp_path, stage_isolation="grow_mask", stream_from=src, stream_parity=True)
    result, out = _run_nme(driver, tmp_path, "gm", args, suite, bb)
    saved = json.loads(out.read_text())
    parity = saved["stream_parity"]
    assert parity["n_mismatches"] == 0 and "failed_at" not in parity
    assert [(r["where"], r["check"], r["status"]) for r in parity["checks"]] == [
        ("stage 0 practice", "practice.accepted[task_id, solution]", "match"),
        ("stage 0 router", "sleep_cycles[].router.fingerprint", "skipped"),
        ("stage 0 router", "routing.router.fingerprint", "skipped"),
        ("stage 1 practice", "practice.accepted[task_id, solution]", "match"),
        ("stage 1 router", "sleep_cycles[].router.fingerprint", "skipped"),
        ("stage 1 router", "routing.router.fingerprint", "skipped"),
    ]
    assert all(r["reason"] == "no router (--stage-isolation grow_mask)"
               for r in parity["checks"] if r["status"] == "skipped")
    # It really was a grow_mask run: stage 1 grew and trained with stage 0 masked.
    assert result["final_rank"] == 8 and bb.extra_calls[-1]["frozen_rank"] == 4
    # Stage 1's practice ran after the first sleep cycle: recorded, not enforced.
    assert parity["checks"][3].get("enforced") is False

    # Route: the same LoRA --stream-parity arm compares routers and stops on one.
    def route_args(**extra):
        return _cart_run_args(tmp_path, **extra)

    _r, route_src = _run_nme(driver, tmp_path, "route_src", route_args(), suite, _cartridge_backbone(suite))
    _r, ok_out = _run_nme(driver, tmp_path, "route_ok", route_args(stream_from=route_src, stream_parity=True),
                          suite, _cartridge_backbone(suite))
    checks = json.loads(ok_out.read_text())["stream_parity"]["checks"]
    assert [(r["where"], r["status"]) for r in checks if "router" in r["where"]] == [
        ("stage 0 router", "match")] * 2 + [("stage 1 router", "match")] * 2
    bad = json.loads(route_src.read_text())
    bad["nme"]["stage_history"][0]["routing"]["router"]["fingerprint"] = "0" * 16
    bad_path = tmp_path / "route_bad.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(driver.StreamParityError, match="this lora run diverged from its source run at stage 0 router"):
        _run_nme(driver, tmp_path, "route_bad", route_args(stream_from=bad_path, stream_parity=True),
                 suite, _cartridge_backbone(suite))


# --- main(): --stream-parity off is the efab520 run, call for call ----------
def _old_driver(tmp_path):
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:scripts/repo_api_experiment.py"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"cannot read the {BASE_COMMIT} driver: {proc.stderr}")
    # Its own ROOT (parents[1]) holds nothing but this file.
    path = tmp_path / "efab520" / "scripts" / "repo_api_experiment.py"
    path.parent.mkdir(parents=True)
    path.write_text(proc.stdout)
    return _load_module(path, "repo_api_experiment_efab520")


FLAGS = ("--extended-dev", "--log-gate-rows", "--normalize-feedback", "--verifier-hash-seeds", "0")


def _main_run(driver, tmp_path, monkeypatch, suite, *flags):
    """driver.main() on a RecordingBackbone; the same out path every time (the
    summary records it).  -> (generate calls, tune calls, backbone config, summary)."""
    counter = itertools.count()
    monkeypatch.setattr(driver, "new_episode_id", lambda task_id: f"{task_id}-{next(counter)}")
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    bb = RecordingBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]}, break_level=99)
    seen = {}

    def load(cfg):
        seen["cfg"] = cfg
        return bb

    monkeypatch.setattr(driver.HybridLlmBackbone, "load", staticmethod(load))
    out = tmp_path / "run" / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(out), "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct",
         "--bootstrap-samples", "200", "--max-new-tokens", "64", "--tune-steps", "16",
         "--tune-attempts", "1", "--verifier-timeout", "20", *flags],
    )
    driver.main()
    return bb.calls, bb.tune_calls, seen["cfg"], json.loads(out.read_text())


def test_stream_parity_off_is_the_efab520_run_call_for_call(tmp_path, monkeypatch) -> None:
    """A LoRA run without --stream-parity (with and without --stream-from) makes
    the efab520 driver's generate and tune calls, loads the same backbone
    config and writes the same summary, key for key (mutation: parity on for
    LoRA by default, or any new key or call on the default path)."""
    suite = make_repo_api_suite()
    new = _load_driver()
    _c, _t, _cfg, src_summary = _main_run(new, tmp_path, monkeypatch, suite, *FLAGS)
    src = tmp_path / "src.json"
    src.write_text(json.dumps(src_summary))
    old = _old_driver(tmp_path)
    for flags in (FLAGS, (*FLAGS, "--stream-from", str(src))):
        runs = {name: _main_run(mod, tmp_path, monkeypatch, suite, *flags)
                for name, mod in (("old", old), ("new", new))}
        (oc, ot, ocfg, osv), (nc, nt, ncfg, nsv) = runs["old"], runs["new"]
        assert oc and nc == oc
        assert ot and nt == ot
        assert ncfg == ocfg
        assert _scrub(nsv) == _scrub(osv), _diff_paths(_scrub(nsv), _scrub(osv))
        assert "stream_parity" not in nsv and "stream_parity" not in nsv["config"]


def test_stream_parity_on_checks_without_new_calls_and_stops_on_a_mismatch(tmp_path, monkeypatch, capsys) -> None:
    """--stream-parity adds checks only: the same generate and tune calls as the
    run without it; a frozen-block mismatch stops the LoRA run before any
    stage, naming the mechanism."""
    suite = make_repo_api_suite()
    driver = _load_driver()
    _c, _t, _cfg, src_summary = _main_run(driver, tmp_path, monkeypatch, suite, *FLAGS)
    src = tmp_path / "src.json"
    src.write_text(json.dumps(src_summary))
    off = _main_run(driver, tmp_path, monkeypatch, suite, *FLAGS, "--stream-from", str(src))
    on = _main_run(driver, tmp_path, monkeypatch, suite, *FLAGS, "--stream-from", str(src), "--stream-parity")
    assert on[0] == off[0] and on[1] == off[1] and on[2] == off[2]
    saved = on[3]
    assert saved["config"]["stream_parity"] is True
    parity = saved["stream_parity"]
    assert parity["source"] == str(src) and parity["n_mismatches"] == 0
    frozen = {r["check"]: r["status"] for r in parity["checks"] if r["where"] == "frozen"}
    assert frozen["frozen_locked.rows[task_id, code]"] == "match"
    assert frozen["base_retention"] == "match"
    # No router without --stage-isolation route.
    assert [r["status"] for r in parity["checks"] if "router" in r["where"]] == ["skipped"] * 4
    # Everything else is the run without the flag.
    rest = {k: v for k, v in saved.items() if k != "stream_parity"}
    rest["config"] = {k: v for k, v in saved["config"].items() if k != "stream_parity"}
    assert _scrub(rest) == _scrub(off[3]), _diff_paths(_scrub(rest), _scrub(off[3]))

    bad = copy.deepcopy(src_summary)
    bad["frozen_locked"]["rows"][0]["code"] += "\n# changed"
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(driver.StreamParityError, match="this lora run diverged from its source run at frozen"):
        _main_run(driver, tmp_path, monkeypatch, suite, *FLAGS, "--stream-from", str(bad_path), "--stream-parity")
    saved = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert saved["stream_parity"]["failed_at"] == "frozen" and "nme" not in saved
    capsys.readouterr()


def test_stream_parity_needs_stream_from(tmp_path, monkeypatch, capsys) -> None:
    driver = _load_driver()
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "s.json"),
                                     "--stream-parity"])
    with pytest.raises(SystemExit):
        driver.main()
    assert "--stream-parity needs --stream-from" in capsys.readouterr().err


# ===========================================================================
# scripts/export_stage_pairs.py (plan 3.6, design 5.5; section 4 test 8)
# ===========================================================================
def test_export_is_the_runner_batch_and_reads_back(tmp_path, monkeypatch) -> None:
    """Test 8: the exported stage pairs are the pairs the runner tuned that
    stage on (EOS appended once, by ``_episode_pair``), byte for byte the
    store's promoted-pair lines, and both readers read them back (mutation:
    EOS appended twice or not at all, another stage's or an unverified
    episode exported, a different line format)."""
    driver = _load_driver()
    exp = _export_module()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    bb = FakeBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]})
    _result, out = _run_nme(driver, tmp_path, "run", _driver_args(tmp_path), suite, bb)
    episodes = out.parent / "sleep_episodes.jsonl"
    summary = json.loads(out.read_text())
    tok = bb.tokenizer
    store_lines = (out.parent / "idle_sleep_state" / "promoted_replay.jsonl").read_text().splitlines(True)
    exported_text = ""
    for k, stage in enumerate((0, 1)):
        pairs, eps = exp.export_stage_pairs(episodes, stage, tok)
        assert pairs and [list(p) for p in pairs] == [list(p) for p in bb.tune_calls[k]["task_examples"]]
        assert all(c.endswith("<eos>") and not c.endswith("<eos><eos>") for _p, c in pairs)
        exp.check_against_summary(summary, stage, eps)
        path = tmp_path / f"s{stage}.jsonl"
        exp.write_pairs(path, pairs)
        assert driver._read_pairs_jsonl(path) == pairs
        compose = _load_module(ROOT / "scripts" / "compose_adapters_eval.py", "compose_for_export")
        assert compose.read_pairs_jsonl(path) == pairs
        exported_text += path.read_text()
    # Both stages were promoted: the store logged exactly these pairs, in order.
    assert exported_text == "".join(store_lines)

    # A hand-made log: EOS already present, unverified, other stage, malformed.
    log = tmp_path / "hand.jsonl"

    def ep(i, stage, completion, ok=True):
        return SleepEpisode(episode_id=f"e{i}", task_id=f"t{i}", stage=stage, prompt=f"p{i}",
                            completion=completion, diff="", verifier_pass=ok)

    for e in (ep(0, 0, "c0"), ep(1, 0, "c1<eos>"), ep(2, 0, "c2", ok=False), ep(3, 1, "c3"), ep(4, 0, "c4")):
        append_episode(log, e)
    with log.open("a") as handle:
        handle.write("{not json\n")
    pairs, eps = exp.export_stage_pairs(log, 0, SimpleNamespace(eos_token="<eos>"))
    assert pairs == [("p0", "c0<eos>"), ("p1", "c1<eos>"), ("p4", "c4<eos>")]
    assert [e.episode_id for e in eps] == ["e0", "e1", "e4"]
    with pytest.raises(ValueError, match="not the ones the run's sleep cycle trained on"):
        exp.check_against_summary(summary, 0, eps)


def test_export_main_checks_the_summary(tmp_path, monkeypatch, capsys) -> None:
    exp = _export_module()
    monkeypatch.setattr(exp, "load_tokenizer", lambda model_id, **_kw: SimpleNamespace(eos_token="<eos>"))
    log = tmp_path / "log.jsonl"
    for i, stage in enumerate((0, 0, 1)):
        append_episode(log, SleepEpisode(episode_id=f"e{i}", task_id=f"t{i}", stage=stage,
                                         prompt=f"p{i}", completion=f"c{i}", diff="", verifier_pass=True))
    summary = {"nme": {"stage_history": [
        {"stage": 0, "sleep_cycles": [{"event": "sleep_cycle", "episode_ids": ["e0", "e1"]}]},
        {"stage": 1, "sleep_cycles": [{"event": "sleep_cycle", "episode_ids": ["e2"]}]},
    ]}}
    spath = tmp_path / "summary.json"
    spath.write_text(json.dumps(summary))
    out = tmp_path / "out" / "a.jsonl"
    exp.main(["--episodes", str(log), "--stage", "0", "--model-id", "m", "--summary", str(spath),
              "--out", str(out)])
    assert "wrote 2 stage-0 pairs" in capsys.readouterr().out
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"completion": "c0<eos>", "prompt": "p0"}, {"completion": "c1<eos>", "prompt": "p1"},
    ]
    assert out.read_text().startswith('{"completion": "c0<eos>", "prompt": "p0"}\n')
    summary["nme"]["stage_history"][0]["sleep_cycles"][0]["episode_ids"] = ["e0"]
    spath.write_text(json.dumps(summary))
    with pytest.raises(SystemExit):
        exp.main(["--episodes", str(log), "--stage", "0", "--model-id", "m", "--summary", str(spath),
                  "--out", str(out)])
    assert "not the ones the run's sleep cycle trained on" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        exp.main(["--episodes", str(log), "--stage", "5", "--model-id", "m", "--out", str(out)])
    assert "no verified stage-5 episodes" in capsys.readouterr().err


# ===========================================================================
# scripts/e0_tax_report.py (plan 3.7, 5.3, 5.4; section 4 test 33)
# ===========================================================================
FAMS_A = ["dev"] * 2 + ["extra_dev"] * 4 + ["probation"] + ["locked"] * 3
FAMS_B = ["dev"] * 2 + ["probation"] + ["locked"] * 3
TASKS = {
    "A": [(f"a_{fam}_{i}", fam) for i, fam in enumerate(FAMS_A)],
    "B": [(f"b_{fam}_{i}", fam) for i, fam in enumerate(FAMS_B)],
}
STAGE = {"A": 0, "B": 1}
N_ATT = 4


def _zero(*_a):
    return 0.0


class Spec:
    """One synthetic arm-seed.  NLL: base 1 + 0.05 t; only own block = base -
    gain - g_noise; the other stage's block alone = base + cross; a sum = the
    own block's only + tax(i, j, t) on each stage's tasks.  Checks (of 4):
    base 2; own block 2 + pgain; sum k = own only - ptax(k, t)."""

    def __init__(self, *, gain=(0.5, 0.5), tax=(lambda i, j, t: 0.3, lambda i, j, t: 0.3),
                 g_noise=(_zero, _zero), cross=0.02, ptax=(lambda k, t: 0, lambda k, t: 0),
                 pgain=(lambda i, t: 1, lambda j, t: 1), doc=(37, 37, 37, 37), he_base=33,
                 he=(33, 33, 33, 33), kl=0.01, overlap=None, null_delta=0):
        self.gain, self.tax, self.g_noise, self.cross = gain, tax, g_noise, cross
        self.ptax, self.pgain, self.doc, self.he_base, self.he = ptax, pgain, doc, he_base, he
        self.kl, self.overlap, self.null_delta = kl, overlap, null_delta


def _nll(spec: Spec, mode: tuple, d: str, t: int) -> float:
    base = 1.0 + 0.05 * t
    di = 0 if d == "A" else 1

    def only(own_index):
        return base - spec.gain[di] - spec.g_noise[di](own_index, t)

    if mode[0] == "base":
        return base
    if mode[0] in ("A", "B"):
        return only(mode[1]) if mode[0] == d else base + spec.cross
    i, j = mode[1], mode[2]
    own = i if d == "A" else j
    return only(own) + spec.tax[di](i, j, t)


def _checks(spec: Spec, mode: tuple, d: str, t: int) -> int:
    di = 0 if d == "A" else 1
    if mode[0] == "base":
        return 2
    if mode[0] in ("A", "B"):
        return 2 + spec.pgain[di](mode[1], t) if mode[0] == d else 2
    k = mode[1]
    return 2 + spec.pgain[di](k, t) - spec.ptax[di](k, t)


def _mode_name(mode: tuple) -> str:
    if mode[0] == "base":
        return "base"
    if mode[0] in ("A", "B"):
        return f"only:{mode[0]}{mode[1]}"
    return f"sum:A{mode[1]}+B{mode[2]}"


def _write_compose(path: Path, spec: Spec) -> None:
    tasks = {tid: {"split": fam, "stage": STAGE[d]} for d in "AB" for tid, fam in TASKS[d]}
    nll_modes = ([("base",)] + [("A", i) for i in range(N_ATT)] + [("B", j) for j in range(N_ATT)]
                 + [("sum", i, j) for i in range(N_ATT) for j in range(N_ATT)])
    gen_modes = ([("base",)] + [("A", i) for i in range(N_ATT)] + [("B", j) for j in range(N_ATT)]
                 + [("sum", k, k) for k in range(N_ATT)])
    inter_modes = {}
    for mode in nll_modes:
        entry = {"heldout_api0": {tid: {"nll": _nll(spec, mode, d, t), "tokens": 50}
                                  for d in "AB" for t, (tid, _f) in enumerate(TASKS[d])}}
        if mode[0] == "base" or (mode[0] == "sum" and mode[1] == mode[2]):
            entry["heldout_api100"] = {tid: {"nll": 0.5 * _nll(spec, mode, d, t), "tokens": 900}
                                       for d in "AB" for t, (tid, _f) in enumerate(TASKS[d])}
        if mode[0] == "sum" and mode[1] == mode[2]:
            entry["kl_humaneval"] = {"mean": spec.kl, "n_positions": 100, "per_problem": {}}
        inter_modes[_mode_name(mode)] = entry

    def rows(mode, null=False):
        out = []
        for d in "AB":
            for t, (tid, fam) in enumerate(TASKS[d]):
                passed = _checks(spec, mode, d, t)
                if null and t == 0:
                    passed = max(0, passed - spec.null_delta)
                out.append({"task_id": tid, "split": fam, "stage": STAGE[d], "tests_passed": passed,
                            "tests_total": 4, "outcomes": [], "code": "", "active_blocks": []})
        return out

    doc_tids = [tid for d in "AB" for tid, fam in TASKS[d] if fam != "locked"]
    modes = {}
    for mode in gen_modes:
        entry = {"rows": rows(mode), "checks_by_split": {}, "summary_by_split": {}, "seconds": 1.0}
        if mode[0] == "base" or mode[0] == "sum":
            passed = 37 if mode[0] == "base" else spec.doc[mode[1]]
            cells = {tid: [4, 4] for tid in doc_tids}
            for tid in doc_tids[: 40 - passed]:
                cells[tid] = [3, 4]
            entry["doc_guard"] = {"passed": passed, "total": 40, "task_checks": cells}
        modes[_mode_name(mode)] = entry
    blocks = ([{"name": f"A{i}", "role": "A", "stage": 0, "path": f"/x/stageA/candidate_adapters/s0_t{i}.pt",
                "range": None, "rank": 4, "function_digest": f"fa{i}", "raw_digest": f"ra{i}"}
               for i in range(N_ATT)]
              + [{"name": f"B{j}", "role": "B", "stage": 1, "path": f"/x/stageB/candidate_adapters/s1_t{j}.pt",
                  "range": [4, 8], "rank": 4, "function_digest": f"fb{j}", "raw_digest": f"rb{j}"}
                 for j in range(N_ATT)])
    he_modes = {"base": {"passed": spec.he_base, "total": 40}}
    he_modes.update({f"sum:A{k}+B{k}": {"passed": spec.he[k], "total": 40} for k in range(N_ATT)})
    compose = {
        "config": {"blocks": blocks, "crossed": {
            "a_stage": 0, "b_stage": 1, "a_blocks": [f"A{i}" for i in range(N_ATT)],
            "b_blocks": [f"B{j}" for j in range(N_ATT)], "gen_pairs": "diagonal", "nll_pairs": "all"}},
        "parity": {"source": "SRC", "n_mismatches": 0, "checks": [
            {"where": "base", "check": "doc_guard.frozen.api100.task_checks", "status": "match"}]},
        "modes": modes,
        "humaneval": {"n": 40, "modes": he_modes},
        "interference": {
            "tasks": tasks, "a_stage": 0, "b_stage": 1, "modes": inter_modes,
            "rho": {"B0": {"median": 0.5, "by_type": {"q_proj": 0.5}, "own_stage": 1, "other_stage": 0}},
        },
        "null": {"batch_size": 1, "splits": list(dict.fromkeys(FAMS_A)), "modes": {
            "only:A0": {"rows": rows(("A", 0), null=True)},
            "only:B0": {"rows": rows(("B", 0), null=True)},
        }},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compose))


def _attempt(stage: int, k: int, *, cand: int, cur: int, n: int, spec: Spec, prev=None) -> dict:
    stats = {"new_stage": {"candidate_passed": cand, "current_passed": cur, "n": n, "n_checks": n}}
    if prev is not None:
        stats["previous_stages"] = {"candidate_passed": prev[0], "current_passed": prev[1], "n": 24, "n_checks": 24}
    train = {"task_loss_after": 0.001 * (k + 1)}
    if spec.overlap is not None and stage == 1:
        train["sparse"] = {"counterfactual_overlap": dict(spec.overlap)}
    return {"attempt": k, "stage": stage, "status": "edit_rejected",
            "edit_gate": {"accepted": False, "stats": stats},
            "doc_guard": {"candidate_passed": 37, "candidate_total": 40},
            "candidate_locked": {"summary": {"passed_checks": 6 + k, "total_checks": 12}},
            "train": train}


def _write_summary(path: Path, stage: int, spec: Spec) -> None:
    if stage == 0:
        attempts = [_attempt(0, k, cand=16 + k, cur=18, n=24, spec=spec) for k in range(N_ATT)]
    else:
        attempts = [_attempt(1, k, cand=4 * (k % 2), cur=0, n=8, spec=spec, prev=(17, 18)) for k in range(N_ATT)]
    summary = {
        "config": {"stage_isolation": "grow_mask", "stream_parity": True},
        "stream_parity": {"source": "SRC", "n_mismatches": 0, "checks": []},
        "nme": {"stage_history": [{"stage": stage, "sleep_cycles": [
            {"event": "sleep_cycle", "tune_attempts": attempts}]}]},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary))


def _write_arm(results: Path, arm: str, seed: int, spec: Spec, *, stage_a=True) -> None:
    run = lambda step: results / f"v07b_e0_{arm}_{step}_seed{seed}"  # noqa: E731
    if stage_a:
        _write_summary(run("stageA") / "summary.json", 0, spec)
    _write_summary(run("stageB") / "summary.json", 1, spec)
    _write_compose(run("compose") / "compose.json", spec)


def _noise(seed: int, scale: float):
    """Deterministic per-(i, j, t) noise, centred (mean exactly 0 over the
    table, so a quantity's point is its shift and only its CI is noisy)."""
    rng = np.random.default_rng(1000 + seed)
    table = rng.normal(0.0, scale, size=(N_ATT, N_ATT, 10))
    table -= table.mean()
    return lambda i, j, t: float(table[i, j, t])


LORA_PTAX_A = (0, 1, 3, 4, 6)  # 2 dev, 2 extra dev, the probation task: 5 of 40 checks
LORA_PTAX_B = (0, 1, 2)        # 2 dev, the probation task: 3 of 24 checks


def _lora(seed: int, **kw) -> Spec:
    """A LoRA arm with a clear tax in both directions and a clear own gain.
    Its pass tax sits on the same tasks in every seed (half of T_A, half of
    T_B), so under the one shared task draw its lower bound is above 0
    (V_pass): a replicate that misses all of them has probability 2^-10 / 2^-6."""
    na, nb = _noise(seed, 0.05), _noise(seed + 50, 0.05)
    defaults = dict(
        gain=(0.5, 0.5),
        tax=(lambda i, j, t: 0.3 + na(i, j, t), lambda i, j, t: 0.3 + nb(i, j, t)),
        g_noise=(lambda i, t: 0.02 * na(i, 0, t), lambda j, t: 0.02 * nb(0, j, t)),
        ptax=(lambda k, t: 1 if t in LORA_PTAX_A else 0, lambda k, t: 1 if t in LORA_PTAX_B else 0),
    )
    defaults.update(kw)
    return Spec(**defaults)


def _report(tmp_path, arms_specs: dict, seeds=(0, 1), **kw):
    report_mod = _report_module()
    results = tmp_path / "results"
    for arm, make in arms_specs.items():
        for s in seeds:
            _write_arm(results, arm, s, make(s))
    report, table = report_mod.build_report(list(arms_specs), list(seeds), results, route_layout=None, **kw)
    return report_mod, report, table


def test_report_quantities_match_a_hand_computation(tmp_path) -> None:
    """5.3 quantities on known inputs: the points are the plain means (tax over
    all 16 pairs and the stage's tasks, pass counts summed over the stage's
    tasks per diagonal pair), each family separately too."""
    mod, report, _t = _report(tmp_path, {"lora": _lora})
    q = report["quantities"]["lora"]
    want_tax_a = np.mean([[0.3 + _noise(s, 0.05)(i, j, t) for i in range(4) for j in range(4) for t in range(10)]
                          for s in (0, 1)])
    assert q["tax_A"]["point"] == pytest.approx(want_tax_a, abs=1e-12)
    assert q["gain_A"]["point"] == pytest.approx(
        np.mean([0.5 + 0.02 * _noise(s, 0.05)(i, 0, t) for s in (0, 1) for i in range(4) for t in range(10)]))
    # interaction_A = tax_A - cross on T_A (only:B on A tasks is base + 0.02).
    assert q["interaction_A"]["point"] == pytest.approx(want_tax_a - 0.02, abs=1e-12)
    assert q["cross_A"]["point"] == pytest.approx(0.02)
    # ptax_A: tasks 0, 1, 3, 4 and 6 lose one check in every diagonal pair -> 5 of 40.
    assert q["ptax_A"]["point"] == pytest.approx(5.0) and q["ptax_A"]["ci"][0] > 0
    assert q["ptax_B"]["point"] == pytest.approx(3.0) and q["ptax_B"]["ci"][0] > 0
    assert q["pgain_A"]["point"] == pytest.approx(10.0) and q["pgain_B"]["point"] == pytest.approx(6.0)
    # By family: two dev tasks (t0, t1), two extra dev tasks (t3, t4) and the probation task (t6).
    assert q["ptax_A"]["by_family"] == pytest.approx(
        {"dev": 2.0, "extra_dev": 2.0, "probation": 1.0, "locked": 0.0})
    assert set(q["tax_B"]["by_family"]) == {"dev", "probation", "locked"}
    # Per seed: 4 x 4 pair means.
    pairs = q["tax_A"]["per_seed"]["0"]["units"]
    assert np.asarray(pairs).shape == (4, 4)
    assert pairs[1][2] == pytest.approx(np.mean([0.3 + _noise(0, 0.05)(1, 2, t) for t in range(10)]))
    g = report["guards"]["lora"]
    assert g["doc_guard"]["mean_of_40"] == 37 and g["doc_guard"]["pass_fraction"] == 1.0
    assert g["humaneval"]["mean_delta_vs_base"] == 0 and g["kl_humaneval"]["mean"] == pytest.approx(0.01)
    assert report["quantities"]["lora"]["doc_guard_sum"]["point"] == pytest.approx(37.0)
    floor = report["diagnostics"]["null_flip_floor"]["lora"]["0"]
    assert floor["floor_A"] == 0 and floor["modes"]["only:A0"]["stage_A"]["n_tasks"] == 10


def test_report_bootstrap_is_deterministic_and_uses_the_preregistered_draws(tmp_path) -> None:
    """5.3 Bootstrap (RULES["bootstrap"]): default_rng(0); first the T_A and
    T_B tasks, once, shared by every seed; then per seed in ascending order
    the A attempts and the B attempts; the same report twice is identical
    (mutation: another generator seed or draw order, draws per arm, a task
    draw per seed)."""
    mod = _report_module()
    shapes = {1: {"a": 4, "b": 4, "A": 10, "B": 6}, 0: {"a": 4, "b": 4, "A": 10, "B": 6}}
    draws = mod.bootstrap_draws(shapes)
    rng = np.random.default_rng(0)
    tasks = {key: rng.integers(0, n, size=(10_000, n)) for key, n in (("A", 10), ("B", 6))}
    for s in (0, 1):
        for key, n in (("a", 4), ("b", 4)):
            assert np.array_equal(draws[s][key], rng.integers(0, n, size=(10_000, n)))
        for key in "AB":
            assert np.array_equal(draws[s][key], tasks[key])
    # A seed-2 extension leaves seeds 0 and 1's draws as they were.
    three = mod.bootstrap_draws({**shapes, 2: {"a": 3, "b": 4, "A": 10, "B": 6}})
    for s in (0, 1):
        for key in ("a", "b", "A", "B"):
            assert np.array_equal(three[s][key], draws[s][key])
    assert three[2]["a"].shape == (10_000, 3) and np.array_equal(three[2]["A"], tasks["A"])
    with pytest.raises(mod.ReportInputError, match="same tasks in every seed"):
        mod.bootstrap_draws({0: shapes[0], 1: {"a": 4, "b": 4, "A": 9, "B": 6}})
    _m, r1, t1 = _report(tmp_path / "x", {"lora": _lora, "sparse_contrast": _lora})
    _m, r2, t2 = _report(tmp_path / "y", {"lora": _lora, "sparse_contrast": _lora})
    strip = lambda r: json.loads(json.dumps(r).replace(str(tmp_path / "x"), "D").replace(str(tmp_path / "y"), "D"))  # noqa: E731
    assert strip(r1) == strip(r2) and t1 == t2
    assert r1["preregistration"]["n_boot"] == 10_000 and r1["preregistration"]["rng"] == "numpy.random.default_rng(0)"
    # Same draws for every arm: an identical arm differs from L by exactly 0.
    for q, d in r1["differences_vs_lora"]["sparse_contrast"].items():
        assert d["point"] == 0.0 and d["ci"] == [0.0, 0.0], q


def test_report_crossed_ci_is_wider_than_pair_level_when_one_a_attempt_carries_the_variance(tmp_path) -> None:
    """Test 33: all the variance in one A attempt -> the crossed bootstrap's CI
    is wider than a pair-level bootstrap's (mutation: resampling the 16 pairs
    as independent units)."""
    make = lambda s: _lora(s, tax=(lambda i, j, t: 1.0 if i == 0 else 0.0, lambda i, j, t: 0.3))  # noqa: E731
    _m, report, _t = _report(tmp_path, {"lora": make})
    tax = report["quantities"]["lora"]["tax_A"]
    crossed, pair_level = tax["ci"][1] - tax["ci"][0], tax["pair_level_ci"][1] - tax["pair_level_ci"][0]
    assert tax["point"] == pytest.approx(0.25)
    assert crossed > 1.5 * pair_level > 0


def test_report_one_task_draw_serves_every_seed(tmp_path) -> None:
    """5.3 Bootstrap: every seed scores the same held-out tasks, so a task is
    resampled once per replicate for all seeds.  A per-task tax that repeats
    in two seeds (no attempt variance) then has the CI of one seed; draws per
    seed would average two independent task draws and narrow the CI by about
    1/sqrt(2), as if there were 20 tasks (mutation: a task draw per seed)."""
    per_task = lambda s: _lora(s, tax=(lambda i, j, t: 0.3 if t in (2, 5) else 0.0,  # noqa: E731
                                       lambda i, j, t: 0.4 if t == 1 else -0.02))
    _m, one, _t = _report(tmp_path / "one", {"lora": per_task}, seeds=(0,))
    _m, two, _t = _report(tmp_path / "two", {"lora": per_task}, seeds=(0, 1))
    for q in ("tax_A", "tax_B"):
        a, b = one["quantities"]["lora"][q], two["quantities"]["lora"][q]
        assert a["point"] == pytest.approx(b["point"])
        assert b["ci"] == pytest.approx(a["ci"], abs=1e-12), q
        assert b["ci"][0] <= 0.0 < b["point"]  # tax_A: 2 of 10 tasks carry it, as in review p02
    assert two["readings"]["phase0"]["decision"] == "extend_to_seed_2"


def _sparse(seed: int, *, tax=0.0, tax_noise=0.0, gain=(0.5, 0.5), **kw) -> Spec:
    na, nb = _noise(seed + 7, tax_noise), _noise(seed + 9, tax_noise)
    return Spec(
        gain=gain, tax=(lambda i, j, t: tax + na(i, j, t), lambda i, j, t: tax + nb(i, j, t)),
        g_noise=(lambda i, t: 0.02 * _noise(seed, 0.05)(i, 0, t), lambda j, t: 0.02 * _noise(seed + 50, 0.05)(0, j, t)),
        **kw,
    )


def _readings(report, arm):
    return {d: report["readings"]["arms"][arm][d]["reading"] for d in "AB"}


def test_report_a_zero_sparse_tax_reads_e_never_n(tmp_path) -> None:
    """Test 33: a sparse tax of exactly 0 reads E, also with symmetric task
    flips in its pass counts; with a failed guard on top it reads
    inconclusive; never N (mutation: a default to N, which 5.4 forbids, or a
    pass rule that a zero tax with flips cannot meet, as design 6.3's
    near-zero-perturbation rule)."""
    _m, report, _t = _report(tmp_path / "clean", {"lora": _lora, "sparse_grad": lambda s: _sparse(s)})
    v = report["readings"]["V"]
    assert v["A"]["V"] and v["B"]["V"] and v["A"]["V_pass"] and v["B"]["V_pass"]
    assert v["A"]["wording"] == "verifier-visible tax"
    assert report["readings"]["phase0"]["decision"] == "proceed"
    assert _readings(report, "sparse_grad") == {"A": "E", "B": "E"}
    assert report["quantities"]["sparse_grad"]["tax_A"]["ci"] == [0.0, 0.0]
    # Symmetric flips: per diagonal pair one task loses a check, another gains
    # one (other tasks in each pair: the one task draw serves every seed).
    flips = (lambda k, t: 1 if t == k else (-1 if t == k + 4 else 0),
             lambda k, t: 1 if t == k % 3 else (-1 if t == k % 3 + 3 else 0))
    _m, report, _t = _report(tmp_path / "flips", {
        "lora": _lora, "sparse_grad": lambda s: _sparse(s, ptax=flips)})
    assert report["quantities"]["sparse_grad"]["ptax_A"]["point"] == 0.0
    assert report["quantities"]["sparse_grad"]["ptax_A"]["ci"][0] < 0 < report["quantities"]["sparse_grad"]["ptax_A"]["ci"][1]
    assert _readings(report, "sparse_grad") == {"A": "E", "B": "E"}
    # The same with the summed doc guard below 35/40: E and R need the guards,
    # N needs a tax: inconclusive, not N.
    _m, report, _t = _report(tmp_path / "flips_guard", {
        "lora": _lora, "sparse_grad": lambda s: _sparse(s, ptax=flips, doc=(33, 34, 33, 34))})
    assert _readings(report, "sparse_grad") == {"A": "inconclusive", "B": "inconclusive"}
    assert not report["readings"]["arms"]["sparse_grad"]["A"]["N"]["holds"]


def test_report_lora_tax_ci_including_zero_reads_no_measurable_tax(tmp_path) -> None:
    """Test 33 and the Phase-0 stop: a LoRA tax CI that includes 0 reads 'no
    measurable tax'; with a point <= 0 the decision is stop, with a point > 0
    extend to seed 2, and with seed 2 already in, ask the user."""
    def flat(shift):
        return lambda s: _lora(s, tax=(lambda i, j, t: shift + _noise(s, 0.3)(i, j, t),
                                       lambda i, j, t: shift + _noise(s + 50, 0.3)(i, j, t)))

    _m, report, _t = _report(tmp_path / "neg", {"lora": flat(-0.02), "sparse_grad": lambda s: _sparse(s)})
    tax = report["quantities"]["lora"]["tax_A"]
    assert tax["ci"][0] <= 0 <= tax["ci"][1] and tax["point"] < 0
    assert not report["readings"]["V"]["A"]["V"] and not report["readings"]["V"]["B"]["V"]
    assert _readings(report, "sparse_grad") == {"A": "no_measurable_lora_tax", "B": "no_measurable_lora_tax"}
    phase0 = report["readings"]["phase0"]
    assert phase0["decision"] == "stop" and phase0["borderline_cis"] == []
    assert phase0["statement"] == "no measurable LoRA stacking tax at 7B on these stages"
    assert report["claims"]["statements"] == []

    _m, report, _t = _report(tmp_path / "pos", {"lora": flat(0.03)})
    tax = report["quantities"]["lora"]["tax_A"]
    assert tax["ci"][0] <= 0 < tax["point"]
    assert report["readings"]["phase0"]["decision"] == "extend_to_seed_2"
    assert {b["ci_of"] for b in report["readings"]["phase0"]["borderline_cis"]} >= {"tax_A(L)"}

    _m, report, _t = _report(tmp_path / "ext", {"lora": flat(-0.02)}, seeds=(0, 1, 2))
    assert not report["readings"]["V"]["A"]["V"] and not report["readings"]["V"]["B"]["V"]
    assert report["readings"]["phase0"]["decision"] == "ask_user"
    assert report["readings"]["phase0"]["extended"] is True
    # Seed 2 already in and a CI still borderline: ask the user, never another
    # extension (mutation: the borderline check before the extended one).
    _m, report, _t = _report(tmp_path / "ext_border", {"lora": flat(0.02)}, seeds=(0, 1, 2))
    phase0 = report["readings"]["phase0"]
    assert {b["ci_of"] for b in phase0["borderline_cis"]} == {"tax_A(L)", "tax_B(L)"}
    assert phase0["decision"] == "ask_user" and phase0["extended"] is True
    # A run where only direction B has a tax proceeds on B alone.
    only_b = lambda s: _lora(s, tax=(lambda i, j, t: _noise(s, 0.3)(i, j, t) - 0.02,  # noqa: E731
                                     lambda i, j, t: 0.3 + _noise(s + 50, 0.05)(i, j, t)))
    _m, report, _t = _report(tmp_path / "b", {"lora": only_b})
    assert report["readings"]["phase0"]["decision"] == "proceed"
    assert report["readings"]["phase0"]["V_directions"] == ["B"]


def test_report_g_failure_reads_isolation_by_not_learning(tmp_path) -> None:
    """Test 33: an arm whose own gain is below half of LoRA's reads 'isolation
    by not learning', even with a zero tax (mutation: E without G)."""
    _m, report, _t = _report(tmp_path, {"lora": _lora, "sparse_random": lambda s: _sparse(s, gain=(0.1, 0.5))})
    reads = _readings(report, "sparse_random")
    assert reads == {"A": "isolation_by_not_learning", "B": "E"}
    g = report["readings"]["arms"]["sparse_random"]["A"]["G"]
    assert not g["holds"] and [c["holds"] for c in g["conditions"]] == [True, False]


def test_report_r_n_and_inconclusive_are_reachable(tmp_path) -> None:
    """5.4: R (clearly lower tax, not near 0), N (the same tax as LoRA), and
    inconclusive (a noisy tax that is neither) each read as such."""
    _m, report, _t = _report(tmp_path / "r", {"lora": _lora, "sparse_contrast": lambda s: _sparse(s, tax=0.12, tax_noise=0.02)})
    assert _readings(report, "sparse_contrast") == {"A": "R", "B": "R"}
    _m, report, _t = _report(tmp_path / "n", {"lora": _lora, "sparse_contrast": lambda s: _sparse(s, tax=0.3, tax_noise=0.05)})
    assert _readings(report, "sparse_contrast") == {"A": "N", "B": "N"}
    _m, report, _t = _report(tmp_path / "i", {"lora": _lora, "sparse_contrast": lambda s: _sparse(s, tax=0.1, tax_noise=2.0)})
    assert _readings(report, "sparse_contrast") == {"A": "inconclusive", "B": "inconclusive"}
    # A failed guard turns E into inconclusive (R needs the guards too).
    _m, report, _t = _report(tmp_path / "g", {"lora": _lora, "sparse_contrast": lambda s: _sparse(s, doc=(30, 30, 30, 30))})
    reads = _readings(report, "sparse_contrast")
    assert reads == {"A": "inconclusive", "B": "inconclusive"}
    conds = report["readings"]["arms"]["sparse_contrast"]["A"]["E"]["conditions"]
    assert [c["holds"] for c in conds if "doc" in c["condition"]] == [False, False]
    _m, report, _t = _report(tmp_path / "h", {"lora": _lora, "sparse_contrast": lambda s: _sparse(s, he=(30, 30, 30, 30))})
    assert _readings(report, "sparse_contrast") == {"A": "inconclusive", "B": "inconclusive"}


def test_report_claims_wording(tmp_path) -> None:
    """5.4 Claims: grad E in every V direction -> the isolation claim; only
    contrast E -> the data-aware claim; overlap < 5% everywhere -> 'sparse
    (disjoint by construction)'; R -> the 'reduces' versions."""
    low = {"q_proj": 0.01, "down_proj": 0.04}
    _m, report, _t = _report(tmp_path / "grad", {
        "lora": _lora, "sparse_contrast": lambda s: _sparse(s), "sparse_grad": lambda s: _sparse(s)})
    (claim,) = report["claims"]["statements"]
    assert claim["arm"] == "sparse_grad" and claim["claim"] == (
        "Parameter isolation eliminates the stacking tax without a router")
    assert "E1" in claim["status"]
    assert report["claims"]["notes"] == ["tax_A and tax_B are reported separately",
                                         "contrast protects only direction A"]
    _m, report, _t = _report(tmp_path / "contrast", {
        "lora": _lora, "sparse_contrast": lambda s: _sparse(s, overlap=low),
        "sparse_grad": lambda s: _sparse(s, tax=0.3, tax_noise=0.05)})
    (claim,) = report["claims"]["statements"]
    assert claim["claim"] == "sparse (disjoint by construction), data-aware selection eliminates the tax"
    assert report["claims"]["counterfactual_overlap_below_5pct"] == {"sparse_contrast": True, "sparse_grad": False}
    _m, report, _t = _report(tmp_path / "reduce", {
        "lora": _lora, "sparse_contrast": lambda s: _sparse(s, tax=0.12, tax_noise=0.02),
        "sparse_grad": lambda s: _sparse(s, tax=0.3, tax_noise=0.05)})
    (claim,) = report["claims"]["statements"]
    assert claim["claim"] == "disjoint, data-aware selection reduces the tax"
    _m, report, _t = _report(tmp_path / "both", {
        "lora": _lora, "sparse_contrast": lambda s: _sparse(s),
        "sparse_grad": lambda s: _sparse(s, tax=0.12, tax_noise=0.02, overlap={"q_proj": 0.2})})
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation reduces the stacking tax without a router",
        "disjoint, data-aware selection eliminates the tax",
    ]
    # Overlap below 5% in one module type only: no 'disjoint by construction'.
    _m, report, _t = _report(tmp_path / "mixed", {
        "lora": _lora, "sparse_grad": lambda s: _sparse(s, overlap={"q_proj": 0.01, "down_proj": 0.2})})
    assert report["claims"]["counterfactual_overlap_below_5pct"] == {"sparse_grad": False}
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation eliminates the stacking tax without a router"]
    _m, report, _t = _report(tmp_path / "low", {"lora": _lora, "sparse_grad": lambda s: _sparse(s, overlap=low)})
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation eliminates the stacking tax without a router (sparse supports: disjoint by "
        "construction, counterfactual overlap < 5% in every module type)"]


def test_report_v_reads_every_lora_seed_after_a_seed_2_extension(tmp_path) -> None:
    """5.1 / 5.4 Phase 0 (RULES["seeds"]): LoRA is extended to seed 2 when V
    is borderline; the sparse arms run on seeds 0, 1 only.  With --v-seeds
    0,1,2, V and the Phase-0 decision are read on every LoRA seed (as in the
    Phase-0 report) while the arms are compared with LoRA on the shared
    seeds, with the draws a report without seed 2 uses (mutation: V read on
    the arms' seeds, which reads every sparse direction 'no measurable LoRA
    tax' after a successful extension)."""
    mod = _report_module()
    results = tmp_path / "results"

    def lora(seed):
        if seed == 2:  # the extension seed carries a clear tax
            return _lora(seed, tax=(lambda i, j, t: 0.4 + _noise(seed, 0.05)(i, j, t),
                                    lambda i, j, t: 0.4 + _noise(seed + 50, 0.05)(i, j, t)))
        return _lora(seed, tax=(lambda i, j, t: 0.03 + _noise(seed, 0.3)(i, j, t),
                                lambda i, j, t: 0.03 + _noise(seed + 50, 0.3)(i, j, t)))

    for s in (0, 1, 2):
        _write_arm(results, "lora", s, lora(s))
    for s in (0, 1):
        _write_arm(results, "sparse_grad", s, _sparse(s))
    r01, _t = mod.build_report(["lora"], [0, 1], results, route_layout=None)
    assert r01["readings"]["phase0"]["decision"] == "extend_to_seed_2"
    assert [w for w in r01["warnings"] if "seed(s) [2] that V is not read on" in w]
    r012, _t = mod.build_report(["lora"], [0, 1, 2], results, route_layout=None)
    assert r012["readings"]["phase0"]["decision"] == "proceed"
    assert r012["readings"]["phase0"]["V_directions"] == ["A", "B"] and r012["warnings"] == []
    # Phase 1 on the arms' seeds, V on LoRA's: the Phase-0 reading, and the arm reads E.
    r, _t = mod.build_report(["lora", "sparse_grad"], [0, 1], results, route_layout=None, v_seeds=[0, 1, 2])
    assert r["readings"]["V"] == r012["readings"]["V"]
    assert r["readings"]["phase0"] == r012["readings"]["phase0"]
    assert r["readings"]["V_seeds"] == [0, 1, 2] and r["readings"]["arm_seeds"] == [0, 1]
    assert r["lora_on_v_seeds"]["seeds"] == [0, 1, 2]
    assert r["lora_on_v_seeds"]["quantities"]["tax_A"] == r012["quantities"]["lora"]["tax_A"]
    assert _readings(r, "sparse_grad") == {"A": "E", "B": "E"}
    assert set(r["quantities"]["lora"]["tax_A"]["per_seed"]) == {"0", "1"}
    assert {row["seed"] for row in r["lead_table"]["rows"] if row["arm"] == "lora"} == {0, 1, 2}
    assert r["warnings"] == []
    # The comparisons are the ones a report without seed 2 makes (same draws, LoRA on 0, 1).
    r_same, _t = mod.build_report(["lora", "sparse_grad"], [0, 1], results, route_layout=None)
    assert r["quantities"]["lora"] == r_same["quantities"]["lora"]
    assert r["differences_vs_lora"] == r_same["differences_vs_lora"]
    assert _readings(r_same, "sparse_grad") == {"A": "no_measurable_lora_tax", "B": "no_measurable_lora_tax"}
    with pytest.raises(mod.ReportInputError, match="must include every --seeds seed"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None, v_seeds=[0, 2])
    out = tmp_path / "r.json"
    mod.main(["--seeds", "0,1", "--v-seeds", "0,1,2", "--arm", "lora", "--arm", "sparse_grad",
              "--results-dir", str(results), "--route-layout", "", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["config"]["v_seeds"] == [0, 1, 2] and saved["readings"]["phase0"]["decision"] == "proceed"


def _q(point, lo, hi) -> dict:
    return {"point": float(point), "ci": [float(lo), float(hi)]}


def _hand_quantities(changes=None):
    """L: V and V_pass in both directions (tax 0.3, gain 0.5, ptax 3); m:
    reads E (zero tax, LoRA's gain, ptax around 0); diff: m - L.  ``changes``
    maps 'L.tax_A' / 'm.gain_A' / 'diff.tax_A' to a quantity."""
    lora = {f"{q}_{d}": v for d in "AB" for q, v in (
        ("tax", _q(0.3, 0.2, 0.4)), ("gain", _q(0.5, 0.4, 0.6)), ("ptax", _q(3, 1, 5)))}
    m = {f"{q}_{d}": v for d in "AB" for q, v in (
        ("tax", _q(0, 0, 0)), ("gain", _q(0.5, 0.4, 0.6)), ("ptax", _q(0, -1, 1)))}
    diff = {f"tax_{d}": _q(-0.3, -0.4, -0.2) for d in "AB"}
    for key, value in (changes or {}).items():
        who, name = key.split(".")
        {"L": lora, "m": m, "diff": diff}[who][name] = value
    return lora, m, diff


def _guard_block(mean_of_40=37.0, pass_fraction=1.0, he_delta=0.0) -> dict:
    return {"doc_guard": {"mean_of_40": mean_of_40, "pass_fraction": pass_fraction},
            "humaneval": {"mean_delta_vs_base": he_delta}}


def _hand_reading(mod, changes=None, d="A", guards=None):
    lora, m, diff = _hand_quantities(changes)
    g = mod.guard_conditions(_guard_block(), _guard_block()) if guards is None else guards
    return mod.arm_reading(d, m, lora, diff, mod.v_readings(lora), g)


def test_report_g_threshold_and_lower_bound_on_both_sides() -> None:
    """5.4 G_d(m): lower bound of gain_d(m) > 0 and point >= 0.5 x point
    gain_d(L), else 'isolation by not learning' (mutations: another share,
    the lower-bound clause dropped)."""
    mod = _report_module()
    assert _hand_reading(mod)["reading"] == "E"
    at = _hand_reading(mod, {"m.gain_A": _q(0.25, 0.1, 0.4)})  # exactly 0.5 x 0.5
    assert at["reading"] == "E" and at["G"]["holds"]
    below = _hand_reading(mod, {"m.gain_A": _q(0.25 - 1e-6, 0.1, 0.4)})
    assert below["reading"] == "isolation_by_not_learning"
    assert [c["holds"] for c in below["G"]["conditions"]] == [True, False]
    for lower in (-0.01, 0.0):  # a point well above half of LoRA's, a CI reaching 0
        wide = _hand_reading(mod, {"m.gain_A": _q(0.5, lower, 1.0)})
        assert wide["reading"] == "isolation_by_not_learning", lower
        assert [c["holds"] for c in wide["G"]["conditions"]] == [False, True]


def test_report_r_and_n_thresholds_on_both_sides() -> None:
    """5.4 R_d(m): upper bound of tax_d(m) - tax_d(L) < 0 and point tax_d(m)
    <= 0.5 x point tax_d(L); N_d(m): lower bound of tax_d(m) > 0.2 x point
    tax_d(L) and the difference's CI reaching 0 or above; otherwise
    inconclusive (mutations: other shares, a non-strict R bound)."""
    mod = _report_module()
    r_at = {"m.tax_A": _q(0.15, 0.1, 0.2), "diff.tax_A": _q(-0.15, -0.25, -0.05)}  # 0.15 = 0.5 x 0.3
    assert _hand_reading(mod, r_at)["reading"] == "R"
    r_above = dict(r_at, **{"m.tax_A": _q(0.15 + 1e-6, 0.1, 0.2)})
    reading = _hand_reading(mod, r_above)
    assert reading["reading"] == "inconclusive" and not reading["R"]["holds"]
    r_diff_at_0 = dict(r_at, **{"diff.tax_A": _q(-0.15, -0.25, 0.0)})
    assert _hand_reading(mod, r_diff_at_0)["reading"] == "N"
    n_at = {"m.tax_A": _q(0.25, 0.06 + 1e-6, 0.4), "diff.tax_A": _q(-0.05, -0.1, 0.05)}  # 0.06 = 0.2 x 0.3
    assert _hand_reading(mod, n_at)["reading"] == "N"
    n_below = dict(n_at, **{"m.tax_A": _q(0.25, 0.06 - 1e-6, 0.4)})
    reading = _hand_reading(mod, n_below)
    assert reading["reading"] == "inconclusive" and not reading["N"]["holds"]
    # E's tax bound: upper bound of tax_d(m) <= 0.2 x point tax_d(L).
    assert _hand_reading(mod, {"m.tax_A": _q(0.03, 0.0, 0.06)})["reading"] == "E"
    assert _hand_reading(mod, {"m.tax_A": _q(0.03, 0.0, 0.06 + 1e-6)})["reading"] == "R"


def test_report_v_and_v_pass_read_strict_lower_bounds() -> None:
    """5.4 V_d: lower bounds of tax_d(L) and gain_d(L) > 0; V_pass_d: lower
    bound of ptax_d(L) > 0, not its point (mutation: V_pass on the point)."""
    mod = _report_module()
    lora, _m, _d = _hand_quantities()
    v = mod.v_readings(lora)["A"]
    assert v["V"] and v["V_pass"] and v["wording"] == "verifier-visible tax"
    for ptax in (_q(2, -1, 5), _q(2, 0, 5)):
        lora, _m, _d = _hand_quantities({"L.ptax_A": ptax})
        v = mod.v_readings(lora)["A"]
        assert v["V"] and not v["V_pass"] and v["wording"] == "NLL-level interference"
        assert v["V_pass_condition"]["holds"] is False
    for key in ("L.tax_A", "L.gain_A"):
        lora, _m, _d = _hand_quantities({key: _q(0.3, 0.0, 0.6)})
        assert not mod.v_readings(lora)["A"]["V"], key
        assert mod.v_readings(lora)["B"]["V"]


def _guards(mod, doc, he=None) -> dict:
    """guards_of on hand-built diagonal pairs: doc[s] = passed (of 40) per
    pair; he[s] = HumanEval audit delta against base per pair."""
    views = {}
    for s, passed in doc.items():
        deltas = (he or {}).get(s, [0] * len(passed))
        views[s] = {
            "b_stage": 1, "kl_pairs": [],
            "doc_pairs": [{"pair": f"sum:A{k}+B{k}", "passed": p, "total": 40} for k, p in enumerate(passed)],
            "he_pairs": [{"pair": f"sum:A{k}+B{k}", "passed": 33 + dh, "total": 40, "base_passed": 33}
                         for k, dh in enumerate(deltas)],
        }
    return mod.guards_of(views, {s: {} for s in doc})


def test_report_guard_thresholds_on_both_sides() -> None:
    """5.4 guards: mean summed doc guard >= 35/40, per-pair doc-guard pass
    fraction >= LoRA's - 1/8, mean summed HumanEval audit >= base - 2; ties
    hold (mutations: another doc-guard minimum or fraction slack)."""
    mod = _report_module()
    lora = _guards(mod, {0: [37] * 4, 1: [37] * 4})
    assert lora["doc_guard"]["pass_fraction"] == 1.0

    def holds(doc, he=None):
        return [c["holds"] for c in mod.guard_conditions(_guards(mod, doc, he), lora)]

    assert holds({0: [35] * 4, 1: [35] * 4}) == [True, True, True]  # mean exactly 35/40
    assert holds({0: [34, 36, 35, 35], 1: [35, 35, 35, 36]})[0] is True  # mean 35.125
    assert holds({0: [34, 35, 34, 35], 1: [34, 35, 34, 35]})[0] is False  # mean 34.5
    assert holds({0: [34, 36, 36, 36], 1: [36] * 4})[1] is True  # 7/8 = LoRA's - 1/8
    assert holds({0: [34, 34, 37, 37], 1: [37] * 4})[1] is False  # 6/8
    assert holds({0: [37] * 4, 1: [37] * 4}, {0: [-2] * 4, 1: [-2] * 4})[2] is True  # exactly base - 2
    assert holds({0: [37] * 4, 1: [37] * 4}, {0: [-2] * 4, 1: [-2, -2, -2, -3]})[2] is False


def test_report_phase0_extends_only_where_more_seeds_can_make_v_hold() -> None:
    """5.4 Phase 0 (RULES["phase0"]): a CI with lower bound <= 0 < point asks
    for seed 2 only in a direction whose other V CI does not have a point <= 0
    (review p06: no tax anywhere and one borderline gain CI must stop, not
    spend 2.5 GPU h on seed 2); with seed 2 in, ask the user."""
    mod = _report_module()

    def lora(**kw):
        q = {"tax_A": _q(-0.05, -0.08, -0.02), "gain_A": _q(0.4, 0.3, 0.5),
             "tax_B": _q(-0.04, -0.07, -0.01), "gain_B": _q(0.02, -0.01, 0.06),
             "ptax_A": _q(0, -1, 1), "ptax_B": _q(0, -1, 1)}
        q.update(kw)
        return q

    def decide(q, seeds=(0, 1)):
        return mod.phase0_decision(mod.v_readings(q), q, list(seeds))

    d = decide(lora())
    assert d["decision"] == "stop" and d["borderline_cis"] == []
    assert d["v_ci_states"] == {"A": {"tax": "fails", "gain": "holds"}, "B": {"tax": "fails", "gain": "borderline"}}
    d = decide(lora(tax_A=_q(0.03, -0.01, 0.07)))
    assert d["decision"] == "extend_to_seed_2" and [b["ci_of"] for b in d["borderline_cis"]] == ["tax_A(L)"]
    d = decide(lora(tax_A=_q(0.03, -0.01, 0.07), gain_A=_q(0.02, -0.01, 0.05)))
    assert [b["ci_of"] for b in d["borderline_cis"]] == ["tax_A(L)", "gain_A(L)"]
    for gain_a in (_q(-0.01, -0.05, 0.03), _q(0.0, -0.05, 0.05)):  # V_A cannot hold
        d = decide(lora(tax_A=_q(0.03, -0.01, 0.07), gain_A=gain_a))
        assert d["decision"] == "stop" and d["borderline_cis"] == []
    assert decide(lora(tax_A=_q(0.0, -0.04, 0.04)))["decision"] == "stop"
    d = decide(lora(tax_A=_q(0.03, -0.01, 0.07)), seeds=(0, 1, 2))
    assert d["decision"] == "ask_user" and d["extended"] and d["borderline_cis"]
    assert decide(lora(), seeds=(0, 1, 2))["decision"] == "ask_user"


def test_report_e_pass_count_clause_decides(tmp_path) -> None:
    """5.4 E_d(m) pass counts: with V_pass_d, upper bound of ptax_d(m) < point
    ptax_d(L); without, mean ptax_d(m) <= mean ptax_d(L) + 1 (mutations: the
    clause dropped, either branch always taken, another slack, the lower
    bound instead of the upper)."""
    same = (lambda k, t: 1 if t in LORA_PTAX_A else 0, lambda k, t: 1 if t in LORA_PTAX_B else 0)
    # V_pass: zero NLL tax, but the same verifier checks lost as LoRA's: R, not E.
    _m, report, _t = _report(tmp_path / "vpass", {"lora": _lora, "sparse_grad": lambda s: _sparse(s, ptax=same)})
    q = report["quantities"]
    assert report["readings"]["V"]["A"]["V_pass"] and report["readings"]["V"]["B"]["V_pass"]
    assert q["sparse_grad"]["ptax_A"]["point"] == q["lora"]["ptax_A"]["point"] == 5.0
    assert _readings(report, "sparse_grad") == {"A": "R", "B": "R"}
    for d in "AB":
        conds = report["readings"]["arms"]["sparse_grad"][d]["E"]["conditions"]
        failing = [c["condition"] for c in conds if not c["holds"]]
        assert failing == [f"V_pass_{d}: upper bound of ptax_{d}(m) < point ptax_{d}(L)"], failing
    # No V_pass: LoRA has an NLL tax but loses no verifier check.
    zero = (lambda k, t: 0, lambda k, t: 0)
    flips = (lambda k, t: 1 if t == k else (-1 if t == k + 4 else 0),
             lambda k, t: 1 if t == k % 3 else (-1 if t == k % 3 + 3 else 0))
    plus_one = (lambda k, t: 1 if t == k else 0, lambda k, t: 1 if t == k % 3 else 0)  # exactly L + 1
    for name, ptax, want in (("loses", same, "R"), ("flips", flips, "E"), ("plus_one", plus_one, "E")):
        _m, report, _t = _report(tmp_path / name, {"lora": lambda s: _lora(s, ptax=zero),
                                                   "sparse_grad": lambda s, p=ptax: _sparse(s, ptax=p)})
        for d in "AB":
            v = report["readings"]["V"][d]
            assert v["V"] and not v["V_pass"] and v["wording"] == "NLL-level interference"
            (cond,) = [c for c in report["readings"]["arms"]["sparse_grad"][d]["E"]["conditions"]
                       if c["condition"].startswith("no V_pass")]
            assert cond["condition"] == f"no V_pass_{d}: mean ptax_{d}(m) <= mean ptax_{d}(L) + 1"
            assert cond["holds"] is (want == "E"), (name, d)
        assert _readings(report, "sparse_grad") == {"A": want, "B": want}, name
    assert report["quantities"]["sparse_grad"]["ptax_A"]["point"] == 1.0


def test_report_pass_clause_ties_are_ties_over_three_seeds(tmp_path) -> None:
    """RULES["count_ties"]: an arm whose mean ptax is exactly LoRA's + 1 meets
    the no-V_pass clause, also when the float 3-seed means put it one ulp
    above (5/3 against 2/3 + 1: 1.6666666666666667 > 1.6666666666666665;
    mutation: a plain float <=)."""
    def lora(s):  # ptax_A sums 0, 0, 8 over the 4 diagonal pairs: mean 2/3, lower bound 0
        return _lora(s, ptax=(lambda k, t: 1 if s == 2 and t in (0, 1) else 0, lambda k, t: 0))

    def arm(s):  # sums 4, 4, 12: mean 5/3
        return _sparse(s, ptax=(lambda k, t: 1 if t == 2 or (s == 2 and t in (0, 1)) else 0, lambda k, t: 0))

    _m, report, _t = _report(tmp_path, {"lora": lora, "sparse_grad": arm}, seeds=(0, 1, 2))
    q = report["quantities"]
    assert q["lora"]["ptax_A"]["point"] == pytest.approx(2 / 3)
    assert q["sparse_grad"]["ptax_A"]["point"] == pytest.approx(5 / 3)
    assert q["sparse_grad"]["ptax_A"]["point"] > q["lora"]["ptax_A"]["point"] + 1.0  # the rounding
    assert not report["readings"]["V"]["A"]["V_pass"]
    (cond,) = [c for c in report["readings"]["arms"]["sparse_grad"]["A"]["E"]["conditions"]
               if c["condition"].startswith("no V_pass")]
    assert cond["holds"] is True
    assert _readings(report, "sparse_grad") == {"A": "E", "B": "E"}


def test_report_v_needs_loras_own_gain(tmp_path) -> None:
    """5.4 V_d needs G_d(L): LoRA with a clear tax in A but no own NLL gain
    there (review 2.4: stage-A LoRA gains at 7B were at or below 0) has no
    V_A; Phase 0 proceeds on B alone and A reads 'no measurable LoRA tax'
    (mutation: V without the gain clause)."""
    _m, report, _t = _report(tmp_path, {"lora": lambda s: _lora(s, gain=(0.0, 0.5)),
                                        "sparse_grad": lambda s: _sparse(s)})
    gain, tax = report["quantities"]["lora"]["gain_A"], report["quantities"]["lora"]["tax_A"]
    assert gain["ci"][0] <= 0 <= gain["ci"][1] and tax["ci"][0] > 0
    v = report["readings"]["V"]
    assert not v["A"]["V"] and [c["holds"] for c in v["A"]["conditions"]] == [True, False]
    assert v["B"]["V"]
    assert report["readings"]["phase0"]["decision"] == "proceed"
    assert report["readings"]["phase0"]["V_directions"] == ["B"]
    assert _readings(report, "sparse_grad") == {"A": "no_measurable_lora_tax", "B": "E"}
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation eliminates the stacking tax without a router"]


def test_report_claims_need_every_direction_with_v(tmp_path) -> None:
    """5.4 Claims: sparse-grad must read E (or E/R for 'reduces') in every
    direction with V; a direction without V does not count (mutations: any
    direction instead of every one, every direction instead of the V ones)."""
    def grad(b_tax, b_noise):
        def make(s):
            spec = _sparse(s)
            nb = _noise(s + 9, b_noise)
            spec.tax = (lambda i, j, t: 0.0, lambda i, j, t: b_tax + nb(i, j, t))
            return spec
        return make

    _m, report, _t = _report(tmp_path / "en", {"lora": _lora, "sparse_grad": grad(0.3, 0.05)})
    assert _readings(report, "sparse_grad") == {"A": "E", "B": "N"}
    assert report["claims"]["statements"] == [] and report["claims"]["none"]
    _m, report, _t = _report(tmp_path / "er", {"lora": _lora, "sparse_grad": grad(0.12, 0.02)})
    assert _readings(report, "sparse_grad") == {"A": "E", "B": "R"}
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation reduces the stacking tax without a router"]
    only_b = lambda s: _lora(s, tax=(lambda i, j, t: _noise(s, 0.3)(i, j, t) - 0.02,  # noqa: E731
                                     lambda i, j, t: 0.3 + _noise(s + 50, 0.05)(i, j, t)))
    _m, report, _t = _report(tmp_path / "b", {"lora": only_b, "sparse_grad": lambda s: _sparse(s)})
    assert report["claims"]["V_directions"] == ["B"]
    assert _readings(report, "sparse_grad") == {"A": "no_measurable_lora_tax", "B": "E"}
    assert [c["claim"] for c in report["claims"]["statements"]] == [
        "Parameter isolation eliminates the stacking tax without a router"]


def test_report_claims_rules_on_hand_built_readings() -> None:
    """5.4 Claims on readings given directly: the per-direction rule for both
    arms, and 'counterfactual overlap < 5% in every module type' (mutation:
    any module type; 5% itself is not below 5%)."""
    mod = _report_module()
    both = {d: {"V": True} for d in "AB"}

    def reads(**arms):
        return {arm: {d: {"reading": r} for d, r in zip("AB", rr)} for arm, rr in arms.items()}

    def claims(readings, overlaps=None, v=both):
        out = mod.claims_of(readings, v, overlaps or {})
        return [s["claim"] for s in out["statements"]], out

    iso = "Parameter isolation eliminates the stacking tax without a router"
    assert claims(reads(sparse_grad=("E", "E")))[0] == [iso]
    assert claims(reads(sparse_grad=("E", "N")))[0] == []
    assert claims(reads(sparse_grad=("E", "inconclusive")))[0] == []
    assert claims(reads(sparse_grad=("R", "E")))[0] == [iso.replace("eliminates", "reduces")]
    assert claims(reads(sparse_contrast=("E", "N"), sparse_grad=("N", "N")))[0] == []
    assert claims(reads(sparse_contrast=("E", "R"), sparse_grad=("N", "N")))[0] == [
        "disjoint, data-aware selection reduces the tax"]
    v_a = {"A": {"V": True}, "B": {"V": False}}
    assert claims(reads(sparse_grad=("E", "no_measurable_lora_tax")), v=v_a)[0] == [iso]
    mixed = {"q_proj": [0.01, 0.02], "down_proj": [0.2, 0.01]}
    text, out = claims(reads(sparse_grad=("E", "E")), {"sparse_grad": mixed})
    assert text == [iso] and out["counterfactual_overlap_below_5pct"] == {"sparse_grad": False}
    text, out = claims(reads(sparse_grad=("E", "E")), {"sparse_grad": {"q_proj": [0.01], "down_proj": [0.05]}})
    assert text == [iso] and out["counterfactual_overlap_below_5pct"] == {"sparse_grad": False}
    text, out = claims(reads(sparse_grad=("E", "E")), {"sparse_grad": {"q_proj": [0.01], "down_proj": [0.049]}})
    assert text == [iso + " (sparse supports: disjoint by construction, counterfactual overlap < 5% in every "
                    "module type)"]
    text, out = claims(reads(sparse_contrast=("E", "E"), sparse_grad=("N", "N")), {"sparse_contrast": mixed})
    assert text == ["disjoint, data-aware selection eliminates the tax"]


def test_report_replicates_are_the_crossed_resampling_by_explicit_indexing() -> None:
    """5.3 Bootstrap, replicate by replicate: each replicate of a quantity is
    the mean over seeds of x[a_idx][:, b_idx][..., t_idx].mean() (pairs),
    x[a_idx][..., t_idx] (A attempts and diagonal pairs) or x[b_idx][..., t_idx]
    (B attempts), from bootstrap_draws, and the CI is its 2.5 and 97.5
    percentiles (mutations: the A draw reused for B, one draw for both axes
    of a pair, another CI level)."""
    mod = _report_module()
    rng = np.random.default_rng(7)
    n_att, n_ta, n_tb, n_boot = 4, 5, 4, 60
    views = {}
    for s in (0, 1):
        arrays = {}
        for d, n_t in (("A", n_ta), ("B", n_tb)):
            arrays[f"base_{d}"] = rng.normal(size=n_t)
            arrays[f"onlyA_{d}"] = rng.normal(size=(n_att, n_t))
            arrays[f"onlyB_{d}"] = rng.normal(size=(n_att, n_t))
            arrays[f"sum_{d}"] = rng.normal(size=(n_att, n_att, n_t))  # variance on every axis
            arrays[f"base100_{d}"] = rng.normal(size=n_t)
            arrays[f"sumdiag100_{d}"] = rng.normal(size=(n_att, n_t))
            for key in ("P_onlyA", "P_onlyB", "P_sumdiag"):
                arrays[f"{key}_{d}"] = rng.integers(0, 5, size=(n_att, n_t)).astype(float)
            arrays[f"P_base_{d}"] = rng.integers(0, 5, size=n_t).astype(float)
        tasks = {"A": [f"a{t}" for t in range(n_ta)], "B": [f"b{t}" for t in range(n_tb)]}
        views[s] = {"n_a": n_att, "n_b": n_att, "tasks": tasks, "arrays": arrays,
                    "family": {t: "dev" for d in "AB" for t in tasks[d]}}
    shapes = {s: {"a": n_att, "b": n_att, "A": n_ta, "B": n_tb} for s in views}
    draws = mod.bootstrap_draws(shapes, n_boot)
    entries, reps = mod.compute_quantities(views, draws)
    expect = {  # name: (task set, resampled axes, aggregation, x)
        "tax_A": ("A", "ab", "mean", lambda x: x["sum_A"] - x["onlyA_A"][:, None, :]),
        "tax_B": ("B", "ab", "mean", lambda x: x["sum_B"] - x["onlyB_B"][None, :, :]),
        "gain_A": ("A", "a", "mean", lambda x: x["base_A"][None, :] - x["onlyA_A"]),
        "gain_B": ("B", "b", "mean", lambda x: x["base_B"][None, :] - x["onlyB_B"]),
        "ptax_A": ("A", "a", "sum", lambda x: x["P_onlyA_A"] - x["P_sumdiag_A"]),
        "ptax_B": ("B", "a", "sum", lambda x: x["P_onlyB_B"] - x["P_sumdiag_B"]),
        "pgain_B": ("B", "b", "sum", lambda x: x["P_onlyB_B"] - x["P_base_B"][None, :]),
    }
    for name, (task_key, axes, agg, build) in expect.items():
        want = []
        for r in range(n_boot):
            per_seed = []
            for s in (0, 1):
                x, t_idx = build(views[s]["arrays"]), draws[s][task_key][r]
                if axes == "ab":
                    sub = x[draws[s]["a"][r]][:, draws[s]["b"][r]][..., t_idx]
                else:
                    sub = x[draws[s][axes][r]][..., t_idx]
                per_seed.append(sub.mean() * (len(t_idx) if agg == "sum" else 1.0))
            want.append(np.mean(per_seed))
        assert np.allclose(reps[name], want, rtol=0, atol=1e-12), name
        assert entries[name]["ci"] == pytest.approx(list(np.percentile(want, [2.5, 97.5])), abs=1e-12), name


def test_report_main_prints_the_lead_table_first(tmp_path, capsys) -> None:
    """5.3: the per-attempt dev table is printed before anything else; the JSON
    holds every row (in-run stage A, in-run stage B summed, compose only)."""
    mod = _report_module()
    results = tmp_path / "results"
    for s in (0, 1):
        _write_arm(results, "lora", s, _lora(s))
    out = tmp_path / "report.json"
    mod.main(["--seeds", "0,1", "--results-dir", str(results), "--route-layout", "", "--out", str(out)])
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("E0 per-attempt dev rates (plan 5.3 lead table")
    assert printed[-1] == f"wrote {out}"
    assert not any(line.lstrip().startswith("{") for line in printed)
    report = json.loads(out.read_text())
    rows = report["lead_table"]["rows"]
    assert len(rows) == 2 * (4 + 4 + 4 + 4)
    a0 = [r for r in rows if r["seed"] == 0 and r["source"] == "in_run_step1"]
    assert [(r["dev"], r["active"], r["improved"]) for r in a0] == [
        ([16, 24], [18, 24], False), ([17, 24], [18, 24], False), ([18, 24], [18, 24], False),
        ([19, 24], [18, 24], True)]
    b0 = [r for r in rows if r["seed"] == 0 and r["source"] == "in_run_step2_summed"]
    assert [r["previous_stages"] for r in b0][0] == {"candidate": [17, 24], "active": [18, 24]}
    only_b = [r for r in rows if r["seed"] == 0 and r["source"] == "compose_only" and r["stage"] == "B"]
    assert [(r["block"], r["dev"], r["active"]) for r in only_b][0] == ("B0", [6, 8], [4, 8])
    only_a = [r for r in rows if r["seed"] == 0 and r["source"] == "compose_only" and r["stage"] == "A"]
    assert [(r["block"], r["dev"], r["active"]) for r in only_a][0] == ("A0", [18, 24], [12, 24])
    fractions = {(f["stage"], f["source"]): (f["improved"], f["attempts"])
                 for f in report["lead_table"]["improved_fraction"]}
    assert fractions[("A", "in_run_step1")] == (2, 8) and fractions[("B", "in_run_step2_summed")] == (4, 8)
    assert fractions[("B", "compose_only")] == (8, 8)
    text = "\n".join(printed)
    assert "lora stage A in-run step 1: 2/8" in text


def test_report_rejects_inputs_the_rules_cannot_use(tmp_path) -> None:
    mod = _report_module()
    results = tmp_path / "results"
    for s in (0, 1):
        _write_arm(results, "lora", s, _lora(s))
    with pytest.raises(mod.ReportInputError, match="missing input: .*v07b_e0_lora_stageA_seed2"):
        mod.build_report(["lora"], [0, 1, 2], results, route_layout=None)
    with pytest.raises(mod.ReportInputError, match="'lora' arm"):
        mod.build_report(["sparse_grad"], [0], results, route_layout=None)
    path = results / "v07b_e0_lora_compose_seed1" / "compose.json"
    good = json.loads(path.read_text())
    bad = copy.deepcopy(good)
    bad["parity"]["checks"][0]["status"] = "mismatch"
    path.write_text(json.dumps(bad))
    with pytest.raises(mod.ReportInputError, match="base did not reproduce"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None)
    bad = copy.deepcopy(good)
    del bad["parity"]
    path.write_text(json.dumps(bad))
    with pytest.raises(mod.ReportInputError, match="no parity block"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None)
    bad = copy.deepcopy(good)
    del bad["interference"]["modes"]["sum:A1+B2"]
    path.write_text(json.dumps(bad))
    with pytest.raises(mod.ReportInputError, match="no heldout_api0 for sum:A1\\+B2"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None)
    # The seeds must score the same held-out tasks (one task draw serves every seed).
    bad = copy.deepcopy(good)
    del bad["interference"]["tasks"][TASKS["A"][4][0]]
    path.write_text(json.dumps(bad))
    with pytest.raises(mod.ReportInputError, match="lora seed 1: T_A/T_B differ from seed 0's"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None)
    path.write_text(json.dumps(good))
    spath = results / "v07b_e0_lora_stageB_seed0" / "summary.json"
    summary = json.loads(spath.read_text())
    summary["stream_parity"]["failed_at"] = "frozen"
    spath.write_text(json.dumps(summary))
    with pytest.raises(mod.ReportInputError, match="stream parity failed at frozen"):
        mod.build_report(["lora"], [0, 1], results, route_layout=None)


def test_report_shared_stage_a_and_reproduction_checks(tmp_path) -> None:
    """--stage-a-of reads an arm's step 1 from another arm (5.1: sparse-grad on
    the contrast A); the review-2.9 reproduction checks compare the route
    run's v1 (function digest) and v2's stage-B block (raw digest) with the
    E0 blocks of the same attempts, and step 1's attempts with the route's."""
    from nme.adapter_compose import function_digest, raw_digest, slice_block

    mod = _report_module()
    results = tmp_path / "results"
    for s in (0, 1):
        _write_arm(results, "lora", s, _lora(s))
        _write_arm(results, "sparse_contrast", s, _sparse(s))
        _write_arm(results, "sparse_grad", s, _sparse(s), stage_a=False)
    # The route source of seed 1 promoted stage A attempt 2 and stage B attempt 0.
    gen = torch.Generator().manual_seed(0)

    def state(rank, alpha):
        return AdapterState(rank=rank, alpha=alpha, step=0, name="x", metadata={}, layers={
            "m.q_proj": (torch.randn(rank, 3, generator=gen), torch.randn(5, rank, generator=gen))})

    v1, v2 = state(4, 8.0), state(8, 8.0)
    route = results / "v07b_route_seed1"
    (route / "idle_sleep_state" / "adapters").mkdir(parents=True)
    for name, st in (("v1", v1), ("v2", v2)):
        torch.save({"rank": st.rank, "alpha": st.alpha, "step": 0, "name": name, "metadata": {},
                    "layers": {k: {"A": a, "B": b} for k, (a, b) in st.layers.items()}},
                   route / "idle_sleep_state" / "adapters" / f"{name}.pt")
    (route / "idle_sleep_state" / "stage_blocks.json").write_text(json.dumps([
        {"adapter": "v1", "stage": 0, "start": 0, "end": 4}, {"adapter": "v2", "stage": 1, "start": 4, "end": 8}]))
    step1 = json.loads((results / "v07b_e0_lora_stageA_seed1" / "summary.json").read_text())
    src = copy.deepcopy(step1)
    attempts = src["nme"]["stage_history"][0]["sleep_cycles"][0]["tune_attempts"][:3]
    attempts[2]["status"] = "promoted"
    attempts[1]["train"]["task_loss_after"] = 0.5  # attempt 1 did not reproduce
    src["nme"]["stage_history"][0]["sleep_cycles"][0]["tune_attempts"] = attempts
    b_attempt = json.loads((results / "v07b_e0_lora_stageB_seed1" / "summary.json").read_text())
    b_attempt = b_attempt["nme"]["stage_history"][0]["sleep_cycles"][0]["tune_attempts"][0]
    b_attempt["status"] = "promoted"
    src["nme"]["stage_history"].append({"stage": 1, "sleep_cycles": [
        {"event": "sleep_cycle", "tune_attempts": [b_attempt]}]})
    (route / "summary.json").write_text(json.dumps(src))
    # E0 seed 1's compose blocks: A2 is v1 (same function), B0 is v2[4:8) bitwise.
    cpath = results / "v07b_e0_lora_compose_seed1" / "compose.json"
    compose = json.loads(cpath.read_text())
    blocks = {b["name"]: b for b in compose["config"]["blocks"]}
    blocks["A2"]["function_digest"] = function_digest(slice_block(v1, 0, 4))
    blocks["B0"]["raw_digest"] = raw_digest(slice_block(v2, 4, 8))
    blocks["B0"]["function_digest"] = function_digest(slice_block(v2, 4, 8))
    cpath.write_text(json.dumps(compose))

    report, _t = mod.build_report(["lora", "sparse_contrast", "sparse_grad"], [0, 1], results,
                                  stage_a_of={"sparse_grad": "sparse_contrast"})
    assert report["inputs"]["sparse_grad"]["0"]["stageA"].endswith("v07b_e0_sparse_contrast_stageA_seed0/summary.json")
    assert {r["arm"] for r in report["lead_table"]["rows"] if r["source"] == "in_run_step1"} == {
        "lora", "sparse_contrast", "sparse_grad"}
    repro = report["diagnostics"]["repro"]
    assert repro["0"]["status"] == "not_available"
    one = repro["1"]
    assert [(r["attempt"], r["equal"]) for r in one["stage_a_attempts"]] == [(0, True), (1, False), (2, True)]
    assert one["route_promoted_attempts"] == {"0": 2, "1": 0}
    assert one["adapters"]["A"]["function_digest_equal"] is True
    assert one["adapters"]["A"]["e0_block"] == "A2"
    assert one["adapters"]["B"]["raw_digest_equal"] is True and one["adapters"]["B"]["function_digest_equal"] is True
    assert one["adapters"]["stage_b_task_loss"] == [
        {"attempt": 0, "task_loss_after_e0": 0.001, "task_loss_after_route": 0.001, "equal": True}]


def test_report_reads_a_real_crossed_compose_json(tmp_path, monkeypatch) -> None:
    """The compose script's own output (toy backbone, every E0 flag: doc_guard
    split, HumanEval audit, --interference, null rows, --parity-source) is
    what the report reads: its numbers equal ones computed straight from the
    JSON (mutation: a schema drift between compose_adapters_eval.py and the
    report, e.g. rows keyed by task_id alone or another NLL field)."""
    from test_compose_e0 import (
        ToyCompose, _coding_cfg, _crossed_argv, _frozen_doc_checks, _grow, _he_file,
        _rand_state, _save, _source_summary,
    )
    from test_compose_e0 import _load_script as _load_compose
    from test_compose_e0 import _run as _run_compose

    cmod = _load_compose()
    drv = cmod._driver()
    he = _he_file(tmp_path / "he" / "HumanEval.jsonl.gz")
    coding = _coding_cfg(cmod, he)
    checks, _ = _frozen_doc_checks(cmod)
    src = _source_summary(tmp_path / "src.json", cmod, task_checks=checks, coding_probe=coding,
                          max_seq_len=60000)

    def fake_probe(backbone, problems, args):
        return {"passed": 2, "total": len(problems), "pass_rate": 2 / len(problems), "rows": [],
                "canonical_nll": 0.3, "errors": {}, "generation_seconds": 0.0}

    monkeypatch.setattr(drv, "_measure_coding_probe", fake_probe)
    d = tmp_path / "blocks"
    d.mkdir()
    a0, a1 = _rand_state(4, 8.0, 1), _rand_state(4, 8.0, 2)
    files = SimpleNamespace(a0=_save(a0, d / "s0_t0.pt"), a1=_save(a1, d / "s0_t1.pt"),
                            b0=_save(_grow(a0, 11), d / "s1_t0.pt"), b1=_save(_grow(a0, 12), d / "s1_t1.pt"))
    pa, pb = tmp_path / "stageA_pairs.jsonl", tmp_path / "stageB_pairs.jsonl"
    pa.write_text("".join(json.dumps({"prompt": f"a{i}", "completion": f"x{i}y~"}) + "\n" for i in range(3)))
    pb.write_text("".join(json.dumps({"prompt": f"b{i}", "completion": f"zz{i}~"}) + "\n" for i in range(2)))
    results = tmp_path / "results"
    out = results / "v07b_e0_lora_compose_seed0" / "compose.json"
    out.parent.mkdir(parents=True)
    _run_compose(monkeypatch, cmod, ToyCompose(), _crossed_argv(
        files, out, "--splits", "dev,extra_dev,probation,locked,doc_guard", "--max-seq-len", "60000",
        "--repetition-penalty", "1.0", "--parity-source", src, "--coding-probe-path", he,
        "--humaneval-audit", "3", "--interference", "--pairs-a", pa, "--pairs-b", pb,
        "--null-batch-size", "1", "--null-modes", "only:A0,only:B0"))
    compose = json.loads(out.read_text())
    _write_summary(results / "v07b_e0_lora_stageA_seed0" / "summary.json", 0, Spec())
    _write_summary(results / "v07b_e0_lora_stageB_seed0" / "summary.json", 1, Spec())

    mod = _report_module()
    report, table = mod.build_report(["lora"], [0], results, route_layout=None, n_boot=200)
    assert report["tasks"]["A"] and len(report["tasks"]["A"]) == 10 and len(report["tasks"]["B"]) == 6
    inter = compose["interference"]
    t_a, t_b = report["tasks"]["A"], report["tasks"]["B"]

    def nll(mode, t):
        return inter["modes"][mode]["heldout_api0"][t]["nll"]

    q = report["quantities"]["lora"]
    pairs = [(i, j) for i in range(2) for j in range(2)]
    assert q["tax_A"]["point"] == pytest.approx(
        np.mean([nll(f"sum:A{i}+B{j}", t) - nll(f"only:A{i}", t) for i, j in pairs for t in t_a]))
    assert q["tax_B"]["point"] == pytest.approx(
        np.mean([nll(f"sum:A{i}+B{j}", t) - nll(f"only:B{j}", t) for i, j in pairs for t in t_b]))
    assert q["gain_B"]["point"] == pytest.approx(
        np.mean([nll("base", t) - nll(f"only:B{j}", t) for j in range(2) for t in t_b]))
    assert q["api100_shift_A"]["point"] == pytest.approx(np.mean([
        inter["modes"][f"sum:A{k}+B{k}"]["heldout_api100"][t]["nll"] - inter["modes"]["base"]["heldout_api100"][t]["nll"]
        for k in range(2) for t in t_a]))

    def checks(mode, tids):
        rows = {(r["split"], r["task_id"]): r["tests_passed"] for r in compose["modes"][mode]["rows"]
                if r["split"] != "doc_guard"}
        return sum(rows[(inter["tasks"][t]["split"], t)] for t in tids)

    assert q["ptax_A"]["point"] == pytest.approx(
        np.mean([checks(f"only:A{k}", t_a) - checks(f"sum:A{k}+B{k}", t_a) for k in range(2)]))
    assert q["pgain_B"]["point"] == pytest.approx(
        np.mean([checks(f"only:B{j}", t_b) - checks("base", t_b) for j in range(2)]))
    g = report["guards"]["lora"]
    assert g["doc_guard"]["mean_of_40"] == pytest.approx(np.mean([
        40.0 * compose["modes"][f"sum:A{k}+B{k}"]["doc_guard"]["passed"]
        / compose["modes"][f"sum:A{k}+B{k}"]["doc_guard"]["total"] for k in range(2)]))
    assert g["humaneval"]["mean_delta_vs_base"] == 0.0
    assert g["kl_humaneval"]["mean"] == pytest.approx(np.mean(
        [inter["modes"][f"sum:A{k}+B{k}"]["kl_humaneval"]["mean"] for k in range(2)]))
    floor = report["diagnostics"]["null_flip_floor"]["lora"]["0"]
    assert floor["modes"]["only:A0"]["stage_A"]["n_tasks"] == 10 and floor["floor_A"] is not None
    assert set(report["diagnostics"]["rho"]["lora"]["0"]) == {"A0", "A1", "B0", "B1"}
    only = [r for r in report["lead_table"]["rows"] if r["source"] == "compose_only"]
    assert [(r["stage"], r["block"]) for r in only] == [("A", "A0"), ("A", "A1"), ("B", "B0"), ("B", "B1")]
    assert only[0]["active"] == [checks("base", [t for t in t_a if inter["tasks"][t]["split"] in ("dev", "extra_dev")]),
                                 4 * 6]
    assert report["warnings"] == []
