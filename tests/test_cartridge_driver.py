"""Driver integration of ``--mechanism kv_cartridge`` (scripts/repo_api_experiment.py).

CPU fakes only: no model is loaded.  The route-capable cartridge fake below
uses the real ``CartridgeState`` / ``CartridgeSlot`` (a state without a LoRA
``layers`` dict) and serves one slot per row, like ``KvCartridgeBackbone``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import make_repo_api_suite, tasks_for_stages
from nme.kv_cartridge import CartridgeConfig, CartridgeSlot, CartridgeState, KvCartridgeBackbone
from test_doc_guard import RecordingBackbone, _all_tasks
from test_doc_guard import _main as _doc_main
from test_repo_api_experiment import FakeBackbone, _driver_args, _fake_retention, _load_driver

API_MARK = "Repository API you must use"


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(6)


# ---------------------------------------------------------------------------
# A route-capable cartridge stand-in
# ---------------------------------------------------------------------------
N_LAYERS, N_KV, P, HEAD_DIM = 2, 1, 2, 4
SLOT_VALUES = N_LAYERS * 2 * N_KV * P * HEAD_DIM  # keys + values of one slot


def _slot(stage: int) -> CartridgeSlot:
    gen = torch.Generator().manual_seed(100 + int(stage))
    return CartridgeSlot(
        keys=[torch.randn(N_KV, P, HEAD_DIM, generator=gen) for _ in range(N_LAYERS)],
        values=[torch.randn(N_KV, P, HEAD_DIM, generator=gen) for _ in range(N_LAYERS)],
        logical_len=P,
        n_frozen=1,
        meta={"stage": int(stage), "init": "kv_full", "p": P, "T": P, "trained": False},
    )


class CartridgeFakeBackbone(FakeBackbone):
    """One slot per rank component; a row reads at most one slot (fixed mask >
    router > every non-empty slot, as ``KvCartridgeBackbone``) and raises on
    two.  A held-out task passes iff its row's slot was built for the task's
    stage; with the API source in the prompt it always passes (frozen reads)."""

    mechanism = "kv_cartridge"
    supports_multi_slot_rows = False
    tune_wants_stage = True
    wrappers: dict = {}

    def __init__(self, suite_tasks, train_ids):
        super().__init__(suite_tasks, train_ids, rank=1)
        self.slots: list[CartridgeSlot | None] = [None]
        self.rank_mask_fn = None
        self._fixed: list[float] | None = None
        self.adapter_bank = {"v0": self.snapshot_adapter(name="v0")}

    @property
    def rank(self) -> int:
        return len(self.slots)

    def n_adapter_params(self) -> int:
        return sum(s.n_values() for s in self.slots if s is not None)

    def grow_rank(self, k: int = 1, *, seed=None) -> int:
        if int(k) != 1:
            raise ValueError("one slot per stage")
        self.slots.append(None)
        return 1

    def snapshot_adapter(self, *, name=None, metadata=None):
        return CartridgeState(
            name=name or self.active_adapter_name,
            slots=[None if s is None else s.clone() for s in self.slots],
            step=int(self._step),
            metadata=dict(metadata or {}),
        )

    def load_adapter_state(self, state, *, activate_name=None):
        assert isinstance(state, CartridgeState) and not hasattr(state, "layers")
        self.slots = [None if s is None else s.clone() for s in state.slots]
        self._step = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name, path):
        state = self.adapter_bank[state_or_name] if isinstance(state_or_name, str) else state_or_name
        torch.save(state.to_payload(), str(path))

    @staticmethod
    def load_adapter_file(path):
        return CartridgeState.from_payload(torch.load(str(path), weights_only=True))

    @contextlib.contextmanager
    def fixed_rank_mask(self, mask):
        previous = self._fixed
        self._fixed = None if mask is None else [float(v) for v in mask]
        try:
            yield
        finally:
            self._fixed = previous

    def row_slots(self, prompts):
        if self._fixed is not None:
            masks = [self._fixed] * len(prompts)
        elif self.rank_mask_fn is not None:
            masks = [self.rank_mask_fn(p) for p in prompts]
        else:
            masks = [[1.0] * self.rank] * len(prompts)
        rows = []
        for mask in masks:
            on = [i for i, v in enumerate(mask) if v and self.slots[i] is not None]
            if len(on) > 1:
                raise RuntimeError(f"a row with slots {on}: multi-slot rows are not supported")
            rows.append(self.slots[on[0]] if on else None)
        return rows

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **_kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.extend(str(p) for p in plist)
        outputs = []
        for prompt, slot in zip(plist, self.row_slots(plist)):
            task = self._find_task(prompt)
            if task.task_id in self.train_ids:
                n = self.attempts.get(task.task_id, 0) + 1
                self.attempts[task.task_id] = n
                code = task.buggy_code if n == 1 else task.reference_code
            elif API_MARK in prompt:
                code = task.reference_code
            else:
                ok = slot is not None and int(slot.meta["stage"]) == int(task.stage)
                code = task.reference_code if ok else task.buggy_code
            outputs.append(f"```python\n{code}\n```")
        return outputs

    def tune(self, task_examples, *, stage, train_rank_mask=None, frozen_rank=0, steps=8, **_kw):
        on = range(self.rank) if train_rank_mask is None else [
            i for i, v in enumerate(train_rank_mask) if v
        ]
        targets = [i for i in on if i >= int(frozen_rank) and self.slots[i] is None]
        assert len(targets) == 1, targets
        self.slots[targets[0]] = _slot(stage)
        self._step += 1
        self.tune_calls.append(
            {"stage": int(stage), "slot_index": int(targets[0]), "frozen_rank": int(frozen_rank),
             "train_rank_mask": train_rank_mask, "task_examples": list(task_examples)}
        )
        return {
            "mechanism": "kv_cartridge", "stage": int(stage), "slot_index": int(targets[0]),
            "steps": 0, "n_params": self.n_adapter_params(),
            "task_loss_before": 0.5, "task_loss_after": 0.1,
            "retention_loss_before": 0.2, "retention_loss_after": 0.2,
            "loss_history": [], "seconds": 0.01, "peak_vram_gb": 0.0,
        }


def _cartridge_backbone(suite):
    return CartridgeFakeBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]})


# ---------------------------------------------------------------------------
# --mechanism lora is the default run, call for call
# ---------------------------------------------------------------------------
WALL_CLOCK_KEYS = {"timestamp", "created_at", "updated_at"}


def _scrub(value):
    """Drop wall-clock fields (timestamps, *seconds)."""
    if isinstance(value, dict):
        return {
            k: _scrub(v) for k, v in value.items()
            if k not in WALL_CLOCK_KEYS and not str(k).endswith("seconds")
        }
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _diff_paths(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += _diff_paths(a.get(k), b.get(k), f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff_paths(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def test_mechanism_lora_flag_is_the_default_run_call_for_call(tmp_path, monkeypatch) -> None:
    """``--mechanism lora`` makes the same generate and tune calls as no flag,
    loads the same backbone config through ``HybridLlmBackbone.load`` and
    writes the same summary (no new keys)."""
    suite = make_repo_api_suite()
    runs = {}
    for name, flags in (("default", ()), ("lora", ("--mechanism", "lora"))):
        counter = itertools.count()

        def spy(driver, mp, counter=counter):
            # Episode ids carry wall-clock time and a uuid: make them repeatable.
            mp.setattr(driver, "new_episode_id", lambda task_id: f"{task_id}-{next(counter)}")
            mp.setattr(
                driver.KvCartridgeBackbone, "load",
                staticmethod(lambda *a, **k: pytest.fail("a LoRA run loaded the cartridge backbone")),
            )

        bb = RecordingBackbone(_all_tasks(suite), {t.task_id for t in suite["train"]}, break_level=99)
        # The same out dir: the summaries record their paths.
        saved, cfg = _doc_main(
            tmp_path, monkeypatch, bb, "--extended-dev", "--log-gate-rows",
            "--normalize-feedback", "--verifier-hash-seeds", "0", *flags, spy=spy,
        )
        runs[name] = (bb.calls, bb.tune_calls, cfg, saved)
    d_calls, d_tunes, d_cfg, d_saved = runs["default"]
    l_calls, l_tunes, l_cfg, l_saved = runs["lora"]
    assert d_calls and l_calls == d_calls
    assert d_tunes and l_tunes == d_tunes
    assert l_cfg == d_cfg and d_cfg.target_modules == tuple(_load_driver().TARGET_MODULES)
    assert _scrub(l_saved) == _scrub(d_saved), _diff_paths(_scrub(l_saved), _scrub(d_saved))
    for saved in (d_saved, l_saved):
        assert "mechanism" not in saved["config"] and "stream_parity" not in saved
        assert not any(k.startswith("cartridge") for k in saved["config"])
        assert all("slot_stages" not in st for st in saved["nme"]["stage_history"])


# ---------------------------------------------------------------------------
# Flag validation
# ---------------------------------------------------------------------------
class _Stop(Exception):
    pass


def _cart_argv(src) -> list[str]:
    return [
        "--mechanism", "kv_cartridge", "--stage-isolation", "route", "--isolation-rank", "1",
        "--adapter-rank", "1", "--repetition-penalty", "1.0", "--no-isolation-lr-compensation",
        "--stream-from", str(src),
    ]


def _drop(argv, flag, n_values=1):
    i = argv.index(flag)
    return argv[:i] + argv[i + 1 + n_values:]


def _set(argv, flag, value):
    i = argv.index(flag)
    return argv[: i + 1] + [str(value)] + argv[i + 2:]


def _parse_main(tmp_path, monkeypatch, argv):
    """Run main() up to the suite build (after every flag check), or to the
    parser error.  Returns the parsed args."""
    driver = _load_driver()
    seen = {}
    real_parse = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        seen["args"] = real_parse(self, *a, **k)
        return seen["args"]

    def stop():
        raise _Stop

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    monkeypatch.setattr(driver, "make_repo_api_suite", stop)
    monkeypatch.setattr(
        "sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "out" / "s.json"), *argv]
    )
    with pytest.raises(_Stop):
        driver.main()
    return driver, seen["args"]


def test_kv_cartridge_flags_pass_validation_and_build_the_cartridge_config(tmp_path, monkeypatch) -> None:
    src = tmp_path / "src.json"
    src.write_text("{}")
    driver, args = _parse_main(tmp_path, monkeypatch, _cart_argv(src))
    assert args.mechanism == "kv_cartridge" and driver._mechanism_flag_errors(args) == []
    # Unset --cartridge-* flags take CartridgeConfig's defaults.
    assert driver._cartridge_config(args).to_dict() == CartridgeConfig().to_dict()
    driver, args = _parse_main(
        tmp_path, monkeypatch,
        _cart_argv(src) + ["--cartridge-init", "kv_trunc", "--cartridge-p", "128",
                           "--cartridge-train", "kl", "--cartridge-max-queries", "512"],
    )
    cfg = driver._cartridge_config(args)
    assert (cfg.init, cfg.p, cfg.train, cfg.max_queries) == ("kv_trunc", 128, "kl", 512)
    assert driver._mechanism_config(cfg) == {
        "mechanism": "kv_cartridge", "target_modules": [], "cartridge_init": "kv_trunc",
        "cartridge_p": 128, "cartridge_train": "kl", "cartridge_max_queries": 512,
        "cartridge": cfg.to_dict(),
    }
    # The default run: lora, no cartridge flags, nothing to complain about.
    driver, args = _parse_main(tmp_path, monkeypatch, [])
    assert args.mechanism == "lora" and driver._mechanism_flag_errors(args) == []
    assert all(getattr(args, f) is None for f in driver._CARTRIDGE_FLAGS)


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda a: _drop(a, "--stage-isolation"), "needs --stage-isolation route"),
        (lambda a: _set(a, "--stage-isolation", "grow_mask"), "needs --stage-isolation route"),
        (lambda a: _drop(a, "--isolation-rank"), "needs --isolation-rank 1"),  # default 4
        (lambda a: _set(a, "--isolation-rank", 2), "needs --isolation-rank 1"),
        (lambda a: _set(a, "--adapter-rank", 4), "needs --adapter-rank 1"),
        (lambda a: _drop(a, "--repetition-penalty"), "needs --repetition-penalty 1.0"),
        (lambda a: _set(a, "--repetition-penalty", 1.1), "needs --repetition-penalty 1.0"),
        (lambda a: a + ["--distill-weight", "1.0"], "needs --distill-weight 0"),
        (lambda a: a + ["--distill-measure"], "does not support --distill-measure"),
        (lambda a: _drop(a, "--no-isolation-lr-compensation", 0), "needs --no-isolation-lr-compensation"),
        (lambda a: _drop(a, "--stream-from"), "needs --stream-from"),
        (lambda a: a + ["--cartridge-p", "0"], "cartridge p and max_queries must be >= 1"),
        (lambda a: a + ["--cartridge-max-queries", "0"], "cartridge p and max_queries must be >= 1"),
        (lambda a: _drop(a, "--mechanism") + ["--cartridge-init", "am"],
         "--cartridge-init need --mechanism kv_cartridge"),
        (lambda a: _set(a, "--mechanism", "lora") + ["--cartridge-train", "kl", "--cartridge-p", "8"],
         "--cartridge-p, --cartridge-train need --mechanism kv_cartridge"),
    ],
    ids=[
        "no-route", "grow_mask", "isolation-rank-default", "isolation-rank-2", "adapter-rank-4",
        "penalty-default", "penalty-1.1", "distill-weight", "distill-measure",
        "lr-compensation", "no-stream-from", "p-0", "max-queries-0", "lora-cartridge-init",
        "lora-cartridge-flags",
    ],
)
def test_kv_cartridge_flag_rules(tmp_path, monkeypatch, capsys, edit, message) -> None:
    """Each case breaks exactly one rule of a valid kv_cartridge command line."""
    src = tmp_path / "src.json"
    src.write_text("{}")
    driver = _load_driver()
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(tmp_path / "out" / "s.json"), *edit(_cart_argv(src))],
    )
    with pytest.raises(SystemExit):
        driver.main()
    err = capsys.readouterr().err
    assert message in err
    error_line = err.strip().splitlines()[-1]
    assert error_line.count("; ") == 0, error_line  # one rule broken, one error


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--mechanism", "prefix"], "invalid choice"),
        (["--cartridge-init", "random"], "invalid choice"),
        (["--cartridge-train", "sgd"], "invalid choice"),
    ],
)
def test_mechanism_and_cartridge_choices(tmp_path, monkeypatch, capsys, argv, message) -> None:
    driver = _load_driver()
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "s.json"), *argv])
    with pytest.raises(SystemExit):
        driver.main()
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Forced-block audit: all_blocks is skipped for one-slot-per-row backbones
# ---------------------------------------------------------------------------
def test_forced_block_audit_records_all_blocks_as_skipped_without_multi_slot_rows(monkeypatch, capsys) -> None:
    driver = _load_driver()
    assert KvCartridgeBackbone.supports_multi_slot_rows is False
    suite = make_repo_api_suite()
    bb = _cartridge_backbone(suite)
    bb.slots = [_slot(0), _slot(1)]
    forwards: list = []

    def fake_probe(backbone, problems, args):
        # A forward under the current fixed mask: raises for a two-slot row.
        rows = backbone.row_slots(["x"] * len(problems))
        forwards.append(list(backbone._fixed))
        passed = sum(1 for r in rows if r is not None)
        return {"passed": passed, "total": len(problems), "pass_rate": passed / len(problems),
                "canonical_nll": 0.5, "rows": []}

    monkeypatch.setattr(driver, "_measure_coding_probe", fake_probe)
    runner = SimpleNamespace(
        router=object(),
        _read_stage_blocks=lambda: [{"stage": 0, "start": 0, "end": 1}, {"stage": 1, "start": 1, "end": 2}],
    )
    out = driver._forced_block_audit(bb, runner, {"audit": ["p"] * 4}, None)
    assert forwards == [[1.0, 0.0], [0.0, 1.0]]
    assert list(out) == ["stage_0", "stage_1", "all_blocks"]
    assert out["stage_0"]["passed"] == 4 and out["stage_1"]["mask"] == [0.0, 1.0]
    assert out["all_blocks"] == {
        "mask": [1.0, 1.0], "skipped": True, "reason": driver._ALL_BLOCKS_SKIP_REASON,
    }
    assert "multi-slot rows not supported" in out["all_blocks"]["reason"]
    assert "all_blocks forced on: skipped" in capsys.readouterr().out
    # What the skip avoids: the summed mask is a two-slot row.
    with bb.fixed_rank_mask([1.0, 1.0]), pytest.raises(RuntimeError, match="multi-slot"):
        fake_probe(bb, ["p"], None)


# ---------------------------------------------------------------------------
# Slot / stage bookkeeping after each run_once
# ---------------------------------------------------------------------------
def test_check_slot_stages_reads_the_stage_from_the_slot_not_its_index() -> None:
    driver = _load_driver()

    def check(slots, blocks):
        return driver._check_slot_stages(
            SimpleNamespace(slots=slots), SimpleNamespace(_read_stage_blocks=lambda: blocks)
        )

    assert check([None], []) == []
    # Stage A rejected: stage B owns slot 0.
    (rec,) = check([_slot(1)], [{"stage": 1, "start": 0, "end": 1}])
    assert rec == {"stage": 1, "start": 0, "end": 1, "slot_digests": [_slot(1).digest()]}
    assert len(check([_slot(0), _slot(1)], [{"stage": 0, "start": 0, "end": 1},
                                           {"stage": 1, "start": 1, "end": 2}])) == 2
    with pytest.raises(RuntimeError, match="was built for stage 0"):
        check([_slot(0)], [{"stage": 1, "start": 0, "end": 1}])
    with pytest.raises(RuntimeError, match="is empty"):
        check([_slot(0), None], [{"stage": 0, "start": 0, "end": 1}, {"stage": 1, "start": 1, "end": 2}])
    with pytest.raises(RuntimeError, match="belong to no recorded stage block"):
        check([_slot(0), _slot(1)], [{"stage": 0, "start": 0, "end": 1}])


# ---------------------------------------------------------------------------
# Parity checker on synthetic summaries
# ---------------------------------------------------------------------------
def _synthetic_summary() -> dict:
    probe = {
        "passed": 1, "total": 2, "pass_rate": 0.5, "canonical_nll": 0.25, "errors": {},
        "rows": [{"task_id": "HumanEval/1", "passed": True, "error": ""},
                 {"task_id": "HumanEval/2", "passed": False, "error": "AssertionError"}],
    }
    return {
        "base_retention": {"capability_correct": 42, "capability_correct_nll": 0.29595447704741673,
                           "heldout_qa_loss": 2.4665265732410693, "replay_qa_loss": 1.9777749861989702},
        "frozen_locked": {"rows": [
            {"task_id": "locked_a", "code": "def a():\n    return 1", "passed": False},
            {"task_id": "locked_b", "code": "def b():\n    return 2", "passed": False},
        ]},
        "doc_guard": {"frozen": {
            "api0": {"passed": 0, "task_checks": {"dev_a": [0, 4], "dev_b": [1, 4]}},
            "api100": {"passed": 7, "task_checks": {"dev_a": [4, 4], "dev_b": [3, 4]}},
        }},
        "coding_probe": {"frozen": {"gate": copy.deepcopy(probe), "audit": copy.deepcopy(probe)}},
        "nme": {"stage_history": [
            {"stage": 0,
             "practice": {"accepted": [{"task_id": "practice_0", "solution": "def p():\n    pass",
                                        "tests": "def test_p(): ..."}]},
             "sleep_cycles": [{"event": "sleep_cycle", "router": {"fingerprint": "aaaa"}}],
             "routing": {"router": {"fingerprint": "aaaa"}}},
            {"stage": 1,
             "sleep_cycles": [{"event": "sleep_cycle", "router": {"fingerprint": "bbbb"}}],
             "routing": {"router": {"fingerprint": "bbbb"}}},
        ]},
    }


def _statuses(records) -> dict[str, str]:
    return {r["check"]: r["status"] for r in records}


def test_frozen_parity_matches_and_flags_each_field() -> None:
    driver = _load_driver()
    src = _synthetic_summary()
    records = driver._frozen_parity_records(src, copy.deepcopy(src))
    assert _statuses(records) == {
        "base_retention": "match",
        "doc_guard.frozen.api0.task_checks": "match",
        "doc_guard.frozen.api100.task_checks": "match",
        "frozen_locked.rows[task_id, code]": "match",
        "coding_probe.frozen.gate[passed, rows, canonical_nll]": "match",
        "coding_probe.frozen.audit[passed, rows, canonical_nll]": "match",
    }
    assert all(r["where"] == "frozen" for r in records)
    assert [r.get("canonical_nll_abs_diff") for r in records[-2:]] == [0.0, 0.0]

    def flagged(mutate):
        run = copy.deepcopy(src)
        mutate(run)
        recs = driver._frozen_parity_records(src, run)
        return {r["check"]: r for r in recs if r["status"] != "match"}

    bad = flagged(lambda r: r["frozen_locked"]["rows"][1].update(code="def b():\n    return 3"))
    assert list(bad) == ["frozen_locked.rows[task_id, code]"]
    assert bad["frozen_locked.rows[task_id, code]"]["detail"][0].startswith("[1]: source ")
    bad = flagged(lambda r: r["doc_guard"]["frozen"]["api100"]["task_checks"].update(dev_b=[2, 4]))
    assert list(bad) == ["doc_guard.frozen.api100.task_checks"]
    assert bad["doc_guard.frozen.api100.task_checks"]["detail"] == ["dev_b: source [3, 4] != run [2, 4]"]
    bad = flagged(lambda r: r["coding_probe"]["frozen"]["audit"]["rows"][1].update(passed=True))
    assert list(bad) == ["coding_probe.frozen.audit[passed, rows, canonical_nll]"]
    # canonical_nll is compared exactly (GPU reruns of the frozen block
    # reproduce it bit for bit): any difference is a mismatch, with the size.
    bad = flagged(lambda r: r["coding_probe"]["frozen"]["gate"].update(canonical_nll=0.25 + 3e-3))
    assert list(bad) == ["coding_probe.frozen.gate[passed, rows, canonical_nll]"]
    gate = bad["coding_probe.frozen.gate[passed, rows, canonical_nll]"]
    assert gate["status"] == "mismatch" and gate["canonical_nll_abs_diff"] == pytest.approx(3e-3)
    assert gate["detail"][0].startswith("canonical_nll: source 0.25 != run 0.253")
    # So are the base retention scores (teacher-forced under v0, before any stage).
    bad = flagged(lambda r: r["base_retention"].update(heldout_qa_loss=2.4665265732410693 + 1e-12))
    assert list(bad) == ["base_retention"] and bad["base_retention"]["detail"][0].startswith("heldout_qa_loss")
    # Error text is not compared; NaN equals NaN.
    run = copy.deepcopy(src)
    run["coding_probe"]["frozen"]["gate"]["rows"][1]["error"] = "Timeout"
    gate = driver._frozen_parity_records(src, run)[4]
    assert gate["status"] == "match" and gate["canonical_nll_abs_diff"] == 0.0
    nan_src, nan_run = copy.deepcopy(src), copy.deepcopy(src)
    nan_src["base_retention"]["replay_qa_loss"] = float("nan")
    nan_run["base_retention"]["replay_qa_loss"] = float("nan")
    assert driver._frozen_parity_records(nan_src, nan_run)[0]["status"] == "match"
    # A field the source run did not record is not compared...
    old = copy.deepcopy(src)
    del old["coding_probe"], old["doc_guard"]["frozen"]["api0"], old["base_retention"]
    assert _statuses(driver._frozen_parity_records(old, copy.deepcopy(src))) == {
        "base_retention": "absent_in_source",
        "doc_guard.frozen.api0.task_checks": "absent_in_source",
        "doc_guard.frozen.api100.task_checks": "match",
        "frozen_locked.rows[task_id, code]": "match",
        "coding_probe.frozen.gate[passed, rows, canonical_nll]": "absent_in_source",
        "coding_probe.frozen.audit[passed, rows, canonical_nll]": "absent_in_source",
    }
    # ...but one this run lacks is a mismatch (e.g. --doc-guard dropped).
    bad = flagged(lambda r: r.pop("doc_guard"))
    assert set(bad) == {"doc_guard.frozen.api0.task_checks", "doc_guard.frozen.api100.task_checks"}
    assert "this run did not" in bad["doc_guard.frozen.api0.task_checks"]["detail"][0]


def test_practice_parity_compares_the_accepted_task_ids_and_solutions() -> None:
    driver = _load_driver()
    src = _synthetic_summary()
    practice = copy.deepcopy(src["nme"]["stage_history"][0]["practice"])
    (rec,) = driver._practice_parity_records(src, 0, practice)
    assert rec == {"where": "stage 0 practice", "check": "practice.accepted[task_id, solution]",
                   "status": "match"}
    changed = copy.deepcopy(practice)
    changed["accepted"][0]["solution"] = "def p():\n    return None"
    (rec,) = driver._practice_parity_records(src, 0, changed)
    assert rec["status"] == "mismatch" and rec["detail"][0].startswith("[0]: source ")
    # No practice in this run where the source had some, and the reverse.
    assert driver._practice_parity_records(src, 0, None)[0]["status"] == "mismatch"
    assert driver._practice_parity_records(src, 1, practice)[0]["status"] == "mismatch"
    # Neither run practised stage 1 (or stage 1 skipped practice): both empty.
    assert driver._practice_parity_records(src, 1, None)[0]["status"] == "match"
    assert driver._practice_parity_records(src, 1, {"accepted": []})[0]["status"] == "match"
    # A stage the source run never reached is not compared.
    assert driver._practice_parity_records(src, 2, None)[0]["status"] == "absent_in_source"
    # Practice after the first sleep cycle samples the promoted blocks: a
    # difference is recorded as mechanism-dependent, never as a mismatch.
    (rec,) = driver._practice_parity_records(src, 0, changed, enforce=False)
    assert rec["status"] == "mechanism_dependent" and rec["enforced"] is False and rec["detail"]
    (rec,) = driver._practice_parity_records(src, 0, practice, enforce=False)
    assert rec["status"] == "match" and rec["enforced"] is False


def test_router_parity_compares_each_stage_router_fingerprint() -> None:
    driver = _load_driver()
    src = _synthetic_summary()
    entry = copy.deepcopy(src["nme"]["stage_history"][1])
    assert _statuses(driver._router_parity_records(src, 1, entry)) == {
        "sleep_cycles[].router.fingerprint": "match", "routing.router.fingerprint": "match",
    }
    # The other stage's router is a mismatch on both fields.
    assert set(_statuses(driver._router_parity_records(src, 0, entry)).values()) == {"mismatch"}
    entry["sleep_cycles"][0]["router"]["fingerprint"] = "cccc"
    recs = driver._router_parity_records(src, 1, entry)
    assert _statuses(recs)["sleep_cycles[].router.fingerprint"] == "mismatch"
    assert recs[0]["detail"] == ['[0]: source "bbbb" != run "cccc"']
    recs = driver._router_parity_records(src, 1, entry, enforce=False)
    assert _statuses(recs) == {
        "sleep_cycles[].router.fingerprint": "mechanism_dependent", "routing.router.fingerprint": "match",
    }
    assert all(r["enforced"] is False for r in recs)
    # A source run without routers (not a route run): nothing to compare.
    plain = copy.deepcopy(src)
    for st in plain["nme"]["stage_history"]:
        st.pop("routing")
        st["sleep_cycles"][0].pop("router")
    assert set(_statuses(driver._router_parity_records(plain, 1, entry)).values()) == {"absent_in_source"}


def test_apply_parity_records_saves_and_fails_loudly(tmp_path, capsys) -> None:
    driver = _load_driver()
    src = _synthetic_summary()
    out = tmp_path / "summary.json"
    payload = copy.deepcopy(src)
    driver._apply_parity(payload, out, "SRC", "frozen", driver._frozen_parity_records(src, payload))
    printed = capsys.readouterr().out
    assert "stream parity (frozen) vs SRC: match 6" in printed
    saved = json.loads(out.read_text())["stream_parity"]
    assert saved["source"] == "SRC" and saved["n_mismatches"] == 0 and len(saved["checks"]) == 6
    assert "failed_at" not in saved

    # A mechanism-dependent difference is recorded and printed, never raised on.
    later = {"accepted": [{"task_id": "practice_9", "solution": "def q():\n    pass"}]}
    driver._apply_parity(
        payload, out, "SRC", "stage 1 practice",
        driver._practice_parity_records(src, 1, later, enforce=False),
    )
    printed = capsys.readouterr().out
    assert "mechanism_dependent 1" in printed and "not enforced" in printed
    saved = json.loads(out.read_text())["stream_parity"]
    assert saved["n_mismatches"] == 0 and "failed_at" not in saved and len(saved["checks"]) == 7

    entry = copy.deepcopy(src["nme"]["stage_history"][0])
    entry["routing"]["router"]["fingerprint"] = "ffff"
    with pytest.raises(driver.StreamParityError, match="at stage 0 router") as info:
        driver._apply_parity(
            payload, out, "SRC", "stage 0 router", driver._router_parity_records(src, 0, entry)
        )
    assert 'routing.router.fingerprint: source "aaaa" != run "ffff"' in str(info.value)
    saved = json.loads(out.read_text())["stream_parity"]
    assert saved["failed_at"] == "stage 0 router" and saved["n_mismatches"] == 1
    assert len(saved["checks"]) == 9
    assert isinstance(driver.StreamParityError("x"), RuntimeError)


# ---------------------------------------------------------------------------
# run_nme with a cartridge state (no ``layers``): review section 4, test 11
# ---------------------------------------------------------------------------
def _cart_run_args(tmp_path, **extra):
    args = _driver_args(tmp_path)
    for key, value in dict(
        stage_isolation="route", isolation_rank=1, adapter_rank=1, tune_attempts=1,
        isolation_lr_compensation=False, repetition_penalty=1.0, **extra,
    ).items():
        setattr(args, key, value)
    return args


def _run_nme(driver, tmp_path, name, args, suite):
    backbone = _cartridge_backbone(suite)
    out_dir = tmp_path / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    v0 = backbone.adapter_bank["v0"]
    payload: dict = {}
    result = driver.run_nme(
        backbone, suite, RealPytestVerifier(timeout=20.0), args, [0, 1],
        driver._build_retention_ctx(backbone), v0, out_dir, payload, out_path,
    )
    return backbone, result, out_path


def test_run_nme_with_a_cartridge_state_and_stream_parity(tmp_path, monkeypatch) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()

    # The LoRA route source run (same stand-in: the driver does not care).
    src_bb, src, src_path = _run_nme(driver, tmp_path, "src", _cart_run_args(tmp_path), suite)
    assert [c["stage"] for c in src_bb.tune_calls] == [0, 1]
    assert "stream_parity" not in json.loads(src_path.read_text())

    # The kv_cartridge arm pinned to it.
    args = _cart_run_args(tmp_path, mechanism="kv_cartridge", stream_from=src_path)
    bb, result, out_path = _run_nme(driver, tmp_path, "cart", args, suite)
    final = bb.snapshot_adapter()
    assert not hasattr(final, "layers")
    # Final rank and parameter count of the CartridgeState, written and saved.
    assert result["final_rank"] == 2 and result["final_adapter_params"] == 2 * SLOT_VALUES
    assert [s["stage"] for s in result["final_slots"]] == [0, 1]
    saved = json.loads(out_path.read_text())
    assert saved["nme"]["final_rank"] == 2
    assert saved["nme"]["final_adapter_params"] == 2 * SLOT_VALUES
    assert saved["nme"]["final_active_adapter"] == "v2"
    loaded = bb.load_adapter_file(out_path.parent / "adapter_nme_repo_api_final.pt")
    assert isinstance(loaded, CartridgeState) and loaded.n_params() == 2 * SLOT_VALUES
    # Streams were pinned; the runner passed the stage; slot i belongs to stage i.
    history = saved["nme"]["stage_history"]
    assert all(st["stream_solve"]["pinned_from"] == str(src_path) for st in history)
    assert [(c["stage"], c["slot_index"], c["frozen_rank"]) for c in bb.tune_calls] == [(0, 0, 0), (1, 1, 1)]
    assert [st["slot_stages"] for st in history] == [
        [{"stage": 0, "start": 0, "end": 1, "slot_digests": [_slot(0).digest()]}],
        [{"stage": 0, "start": 0, "end": 1, "slot_digests": [_slot(0).digest()]},
         {"stage": 1, "start": 1, "end": 2, "slot_digests": [_slot(1).digest()]}],
    ]
    assert [st["sleep_cycles"][0]["tune_attempts"][0]["status"] for st in history] == ["promoted"] * 2
    parity = saved["stream_parity"]
    assert parity["source"] == str(src_path) and parity["n_mismatches"] == 0
    assert [(r["where"], r["status"]) for r in parity["checks"]] == [
        ("stage 0 practice", "match"), ("stage 0 router", "match"), ("stage 0 router", "match"),
        ("stage 1 practice", "match"), ("stage 1 router", "match"), ("stage 1 router", "match"),
    ]
    # Locked results: the same as the source run's (the stand-in is deterministic).
    assert [r["code"] for r in result["rows"]] == [r["code"] for r in src["rows"]]
    assert result["summary"]["passed_checks"] == result["summary"]["total_checks"] == 24

    # A source whose stage-0 router differs stops the arm after that stage.
    bad = json.loads(src_path.read_text())
    bad["nme"]["stage_history"][0]["sleep_cycles"][0]["router"]["fingerprint"] = "0" * 16
    bad_path = tmp_path / "bad_src.json"
    bad_path.write_text(json.dumps(bad))
    args = _cart_run_args(tmp_path, mechanism="kv_cartridge", stream_from=bad_path)
    with pytest.raises(driver.StreamParityError, match="at stage 0 router"):
        _run_nme(driver, tmp_path, "cart_bad", args, suite)
    saved = json.loads((tmp_path / "cart_bad" / "summary.json").read_text())
    assert saved["stream_parity"]["failed_at"] == "stage 0 router"
    assert [st["stage"] for st in saved["nme"]["stage_history"]] == [0]

    # Practice after the first sleep cycle samples the promoted blocks (LoRA
    # vs slots): a source whose stage-1 practice differs does not stop the
    # arm.  The difference, and the stage-1 routers built from that practice,
    # are recorded as not enforced.
    def with_practice(stage):
        source = json.loads(src_path.read_text())
        source["nme"]["stage_history"][stage]["practice"] = {
            "accepted": [{"task_id": f"practice_s{stage}", "solution": "def p():\n    pass"}]
        }
        path = tmp_path / f"practice_s{stage}_src.json"
        path.write_text(json.dumps(source))
        return path

    args = _cart_run_args(tmp_path, mechanism="kv_cartridge", stream_from=with_practice(1))
    _bb, later, later_out = _run_nme(driver, tmp_path, "cart_later_practice", args, suite)
    parity = json.loads(later_out.read_text())["stream_parity"]
    assert parity["n_mismatches"] == 0 and "failed_at" not in parity
    assert [(r["where"], r["status"], r.get("enforced", True)) for r in parity["checks"]] == [
        ("stage 0 practice", "match", True), ("stage 0 router", "match", True),
        ("stage 0 router", "match", True), ("stage 1 practice", "mechanism_dependent", False),
        ("stage 1 router", "match", False), ("stage 1 router", "match", False),
    ]
    assert later["final_rank"] == 2
    # The same difference before any sleep cycle (practice under v0) stops it.
    args = _cart_run_args(tmp_path, mechanism="kv_cartridge", stream_from=with_practice(0))
    with pytest.raises(driver.StreamParityError, match="at stage 0 practice"):
        _run_nme(driver, tmp_path, "cart_early_practice", args, suite)


# ---------------------------------------------------------------------------
# main() end to end: a LoRA route source, then the cartridge arm pinned to it
# ---------------------------------------------------------------------------
# Stage 0 only (both stages run in the run_nme test above), to keep this fast.
ROUTE_FLAGS = (
    "--stage-isolation", "route", "--isolation-rank", "1", "--adapter-rank", "1",
    "--repetition-penalty", "1.0", "--doc-guard", "--normalize-feedback", "--verifier-hash-seeds", "0",
    "--stop-after-stage", "0",
)


def _run_main(tmp_path, monkeypatch, backbone, name, *flags):
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    loads: list[tuple] = []

    def lora_load(cfg):
        loads.append(("lora", cfg, None))
        return backbone

    def cartridge_load(cfg, cart_cfg=None):
        loads.append(("kv_cartridge", cfg, cart_cfg))
        return backbone

    monkeypatch.setattr(driver.HybridLlmBackbone, "load", staticmethod(lora_load))
    monkeypatch.setattr(driver.KvCartridgeBackbone, "load", staticmethod(cartridge_load))
    out = tmp_path / name / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(out), "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct",
         "--bootstrap-samples", "200", "--max-new-tokens", "64", "--tune-steps", "16",
         "--tune-attempts", "1", "--verifier-timeout", "20", *flags],
    )
    return driver, out, loads


def test_main_kv_cartridge_arm_end_to_end_with_parity(tmp_path, monkeypatch, capsys) -> None:
    suite = make_repo_api_suite()
    driver, src_path, loads = _run_main(tmp_path, monkeypatch, _cartridge_backbone(suite), "src", *ROUTE_FLAGS)
    driver.main()
    src = json.loads(src_path.read_text())
    assert [kind for kind, _c, _k in loads] == ["lora"]
    assert "mechanism" not in src["config"] and src["config"]["target_modules"] == list(driver.TARGET_MODULES)

    cart_flags = (
        *ROUTE_FLAGS, "--mechanism", "kv_cartridge", "--cartridge-init", "kv_full",
        "--no-isolation-lr-compensation", "--stream-from", str(src_path),
    )
    bb = _cartridge_backbone(suite)
    driver, out, loads = _run_main(tmp_path, monkeypatch, bb, "cart", *cart_flags)
    driver.main()
    printed = capsys.readouterr().out
    saved = json.loads(out.read_text())
    # The cartridge backbone was loaded with no target modules and the flags' config.
    ((kind, cfg, cart_cfg),) = loads
    assert kind == "kv_cartridge" and cfg.target_modules == () and cfg.adapter_rank == 1
    assert cfg.repetition_penalty == 1.0
    assert cart_cfg.to_dict() == CartridgeConfig(init="kv_full").to_dict()
    conf = saved["config"]
    assert conf["mechanism"] == "kv_cartridge" and conf["target_modules"] == []
    assert (conf["cartridge_init"], conf["cartridge_p"], conf["cartridge_train"]) == ("kv_full", 352, "none")
    assert conf["cartridge_max_queries"] == 8192 and conf["cartridge"] == cart_cfg.to_dict()
    assert conf["adapter_rank"] == 1 and conf["isolation_rank"] == 1 and conf["distill_weight"] == 0.0
    # Parity: frozen block (doc guard, frozen locked; no coding probe in either run),
    # then practice and routers per stage.
    parity = saved["stream_parity"]
    assert parity["n_mismatches"] == 0
    assert _statuses([r for r in parity["checks"] if r["where"] == "frozen"]) == {
        "base_retention": "match",
        "doc_guard.frozen.api0.task_checks": "match",
        "doc_guard.frozen.api100.task_checks": "match",
        "frozen_locked.rows[task_id, code]": "match",
        "coding_probe.frozen.gate[passed, rows, canonical_nll]": "absent_in_source",
        "coding_probe.frozen.audit[passed, rows, canonical_nll]": "absent_in_source",
    }
    assert [r["where"] for r in parity["checks"][6:]] == [
        "stage 0 practice", "stage 0 router", "stage 0 router",
    ]
    assert {r["status"] for r in parity["checks"][6:]} == {"match"}
    assert "stream parity (frozen) vs" in printed
    nme = saved["nme"]
    assert nme["final_rank"] == 1 and nme["final_adapter_params"] == SLOT_VALUES
    assert [st["slot_stages"][0]["stage"] for st in nme["stage_history"]] == [0]
    assert nme["final_slots"][0]["stage"] == 0
    assert nme["summary"] == src["nme"]["summary"] | {
        k: v for k, v in nme["summary"].items() if k.endswith("seconds")
    }
    assert nme["doc_guard_final"]["passed"] == nme["doc_guard_final"]["total"] == 40

    # A source whose frozen locked code differs stops the arm before any stage.
    bad = json.loads(src_path.read_text())
    bad["frozen_locked"]["rows"][0]["code"] += "\n# changed"
    bad_path = tmp_path / "bad_src.json"
    bad_path.write_text(json.dumps(bad))
    flags = list(cart_flags)
    flags[flags.index(str(src_path))] = str(bad_path)
    driver, out, _loads = _run_main(tmp_path, monkeypatch, _cartridge_backbone(suite), "cart_bad", *flags)
    with pytest.raises(driver.StreamParityError, match="at frozen"):
        driver.main()
    saved = json.loads(out.read_text())
    assert saved["stream_parity"]["failed_at"] == "frozen"
    assert saved["stream_parity"]["n_mismatches"] == 1 and "nme" not in saved
