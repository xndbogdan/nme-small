"""Driver and compose integration of ``--mechanism sparse`` (step 3, Gate 1).

Tests 14 (the argparse part), 29, 30, 31 and 32 of section 4 of
.claude/v07b_wip/step3_design_review.md, plus: main() and run_nme() with
``--mechanism sparse`` on a fake backbone that holds real
``SparseAdapterState``s; the LoRA and kv_cartridge driver paths call for call
against the Gate-0 driver (commit 57a1bea); ``bash -n`` on the Gate-1
launchers.  Each test names the mutation it must catch.

CPU only.  The route end-to-end test (29) and the B-independence test (32)
run the real runner / ``_tune`` on the tiny random Qwen2 of
test_sparse_selector.py; the compose tests run ``compose_adapters_eval.py``
end to end on a real ``SparseDeltaBackbone`` over the toy LM of
test_stage_isolation.py, with a scripted ``generate`` and a stand-in verifier.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import py_compile
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone
from nme.hybrid_repo_api import make_repo_api_suite
from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, new_episode_id
from nme.kv_cartridge import KvCartridgeBackbone
from nme.sparse_delta import (
    SPARSE_DECODES,
    SPARSE_KIND,
    SparseAdapterState,
    SparseConfig,
    SparseDeltaBackbone,
    SparseSlot,
    _replace_with_sparse_wrappers,
    mask_digest_of,
)
from test_cartridge_driver import (
    ROUTE_FLAGS,
    _Stop,
    _cart_argv,
    _cartridge_backbone,
    _diff_paths,
    _drop,
    _parse_main,
    _scrub,
    _set,
    _statuses,
)
from test_compose_e0 import (
    API_MARK,
    KEYS,
    FakeVerifier,
    _coding_cfg,
    _default_policy,
    _find_task,
    _frozen_doc_checks,
    _he_file,
    _load_script,
    _rand_state,
    _save,
    _source_summary,
)
from test_doc_guard import _all_tasks
from test_e0_tooling import FLAGS, _load_module, _main_run, _run_nme
from test_idle_sleep import make_runner, make_task
from test_repo_api_experiment import FakeBackbone, _driver_args, _fake_retention, _load_driver
from test_sparse_selector import OTHER, OWN, _random_supports, _slot_nonempty, _slot_state, _tiny
from test_stage_isolation import _LM, _Tok

ROOT = Path(__file__).resolve().parents[1]
GATE0_COMMIT = "57a1bea"  # step 3 Gate 0: the driver and compose before --mechanism sparse
LAUNCHERS = ("e0_sparse_stageA.sh", "e0_sparse_stageB.sh", "e1_sparse.sh", "sparse_smoke_7b.sh", "e0_compose.sh")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(6)


def _gate0_driver(tmp_path):
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{GATE0_COMMIT}:scripts/repo_api_experiment.py"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"cannot read the {GATE0_COMMIT} driver: {proc.stderr}")
    path = tmp_path / GATE0_COMMIT / "scripts" / "repo_api_experiment.py"
    path.parent.mkdir(parents=True)
    path.write_text(proc.stdout)
    return _load_module(path, f"repo_api_experiment_{GATE0_COMMIT}")


# ---------------------------------------------------------------------------
# Real sparse slots on two tiny shapes, and a driver backbone that holds them
# ---------------------------------------------------------------------------
FAKE_SHAPES = {"model.layers.0.self_attn.q_proj": (4, 4), "model.layers.0.self_attn.v_proj": (4, 4)}


def _fslot(stage: int, index: int, *, entries=None, meta=None) -> SparseSlot:
    """Slot ``index`` owns entries ``{2i, 2i+1}`` of every key (disjoint by
    construction) unless ``entries`` says otherwise."""
    e = sorted(entries) if entries is not None else [2 * index, 2 * index + 1]
    idx = torch.tensor(e, dtype=torch.int32)
    value = 0.1 * (int(stage) + 1) + 0.01 * int(index)
    return SparseSlot(
        idx={k: idx.clone() for k in FAKE_SHAPES},
        values={k: torch.full((len(e),), value) for k in FAKE_SHAPES},
        meta={"stage": int(stage), "select": "contrast"} if meta is None else dict(meta),
    )


def _fstate(*slots, name="s") -> SparseAdapterState:
    return SparseAdapterState(slots=list(slots), shapes=FAKE_SHAPES, name=name)


class SparseFakeBackbone(FakeBackbone):
    """Driver stand-in for ``SparseDeltaBackbone``: real ``SparseAdapterState``
    snapshots, one slot per rank component, every on slot acts on a row
    (fixed mask > router > all).  A held-out task passes iff one of its row's
    acting slots was built for the task's stage; with the API source in the
    prompt it always passes (frozen reads)."""

    mechanism = SPARSE_KIND
    supports_multi_slot_rows = True
    tune_wants_stage = True
    tune_wants_other_pairs = True
    wrappers: dict = {}
    shapes = FAKE_SHAPES

    def __init__(self, suite_tasks, train_ids):
        super().__init__(suite_tasks, train_ids, rank=1)
        self.slots: list[SparseSlot | None] = [None]
        self.slot_meta: list[dict | None] = [None]
        self.rank_mask_fn = None
        self._fixed: list[float] | None = None
        self.rows_served = 0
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
        self.slot_meta.append(None)
        return 1

    def snapshot_adapter(self, *, name=None, metadata=None):
        return SparseAdapterState(
            slots=[None if s is None else s.clone() for s in self.slots], shapes=FAKE_SHAPES,
            step=int(self._step), name=name or self.active_adapter_name, metadata=dict(metadata or {}),
        )

    def load_adapter_state(self, state, *, activate_name=None):
        assert isinstance(state, SparseAdapterState)
        self.slots = [None if s is None else s.clone() for s in state.slots]
        self.slot_meta = [None if s is None else dict(s.meta) for s in state.slots]
        self._step = int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name, path):
        state = self.adapter_bank[state_or_name] if isinstance(state_or_name, str) else state_or_name
        torch.save(state.to_payload(), str(path))

    @staticmethod
    def load_adapter_file(path):
        return SparseDeltaBackbone.load_adapter_file(path)

    @contextlib.contextmanager
    def fixed_rank_mask(self, mask):
        previous = self._fixed
        self._fixed = None if mask is None else [float(v) for v in mask]
        try:
            yield
        finally:
            self._fixed = previous

    def sparse_stats(self) -> dict:
        return {"rows": int(self.rows_served)}

    def _row_masks(self, prompts):
        if self._fixed is not None:
            return [self._fixed] * len(prompts)
        if self.rank_mask_fn is not None:
            return [self.rank_mask_fn(p) for p in prompts]
        return [[1.0] * self.rank] * len(prompts)

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **_kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompts.extend(str(p) for p in plist)
        outputs = []
        for prompt, mask in zip(plist, self._row_masks(plist)):
            self.rows_served += 1
            task = self._find_task(prompt)
            if task.task_id in self.train_ids:
                n = self.attempts.get(task.task_id, 0) + 1
                self.attempts[task.task_id] = n
                code = task.buggy_code if n == 1 else task.reference_code
            elif API_MARK in prompt:
                code = task.reference_code
            else:
                on = [i for i, v in enumerate(mask) if v and self.slots[i] is not None]
                ok = int(task.stage) in {int(self.slots[i].meta["stage"]) for i in on}
                code = task.reference_code if ok else task.buggy_code
            outputs.append(f"```python\n{code}\n```")
        return outputs

    def _new_slot(self, stage: int, target: int) -> SparseSlot:
        return _fslot(stage, target)

    def tune(self, task_examples, *, stage, other_pairs=None, train_rank_mask=None, frozen_rank=0,
             steps=8, **_kw):
        # SparseDeltaBackbone._tune's target rule.
        on = range(self.rank) if train_rank_mask is None else [
            i for i, v in enumerate(train_rank_mask) if v
        ]
        targets = [i for i in on if i >= int(frozen_rank) and self.slots[i] is None]
        assert len(targets) == 1, targets
        target = targets[0]
        slot = self._new_slot(int(stage), target)
        self.slots[target] = slot
        self.slot_meta[target] = dict(slot.meta)
        self._step += 1
        self.tune_calls.append({
            "stage": int(stage), "target": int(target), "frozen_rank": int(frozen_rank),
            "train_rank_mask": None if train_rank_mask is None else [float(v) for v in train_rank_mask],
            "task_examples": list(task_examples), "other_pairs": list(other_pairs or []),
        })
        return {
            "mechanism": SPARSE_KIND, "target_slot": int(target), "steps": 0,
            "n_params": self.n_adapter_params(), "task_loss_before": 0.5, "task_loss_after": 0.1,
            "retention_loss_before": 0.2, "retention_loss_after": 0.2, "loss_history": [],
            "seconds": 0.01, "peak_vram_gb": 0.0,
            "sparse": {"mask_digest": slot.mask_digest(), "counterfactual_overlap": {}},
        }


def _sparse_backbone(suite, cls=SparseFakeBackbone):
    return cls(_all_tasks(suite), {t.task_id for t in suite["train"]})


def _main_with(driver, tmp_path, monkeypatch, backbone, name, *flags):
    """``driver.main()`` with every backbone loader patched to return
    ``backbone``; repeatable episode ids.  -> (summary, loads, out path)."""
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    counter = itertools.count()
    monkeypatch.setattr(driver, "new_episode_id", lambda task_id: f"{task_id}-{next(counter)}")
    loads: list[tuple] = []

    def lora_load(cfg):
        loads.append(("lora", cfg, None))
        return backbone

    def cartridge_load(cfg, cart_cfg=None):
        loads.append(("kv_cartridge", cfg, cart_cfg))
        return backbone

    def sparse_load(cfg, sparse_cfg=None):
        loads.append(("sparse", cfg, sparse_cfg))
        return backbone

    monkeypatch.setattr(HybridLlmBackbone, "load", staticmethod(lora_load))
    monkeypatch.setattr(KvCartridgeBackbone, "load", staticmethod(cartridge_load))
    monkeypatch.setattr(SparseDeltaBackbone, "load", staticmethod(sparse_load))
    out = tmp_path / name / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(out), "--model-id", "Qwen/Qwen2.5-Coder-7B-Instruct",
         "--bootstrap-samples", "200", "--max-new-tokens", "64", "--tune-steps", "16",
         "--tune-attempts", "1", "--verifier-timeout", "20", *flags],
    )
    driver.main()
    return json.loads(out.read_text()), loads, out


# ===========================================================================
# 14 (argparse part): index_add is never a CLI value
# ===========================================================================
def test_14_sparse_decode_index_add_is_an_argparse_error(tmp_path, monkeypatch, capsys) -> None:
    """The driver and compose take csr / segment / ell only.  Mutation caught:
    ``index_add`` (the test-only reference kernel) added to the choices."""
    assert SPARSE_DECODES == ("csr", "segment", "ell")
    src = tmp_path / "src.json"
    src.write_text("{}")
    driver = _load_driver()
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "o" / "s.json"),
                                     *_sparse_argv(src), "--sparse-decode", "index_add"])
    with pytest.raises(SystemExit):
        driver.main()
    assert "argument --sparse-decode: invalid choice: 'index_add'" in capsys.readouterr().err
    for decode in SPARSE_DECODES:
        driver, args = _parse_main(tmp_path, monkeypatch, [*_sparse_argv(src), "--sparse-decode", decode])
        assert driver._sparse_config(args).decode == decode
    mod = _load_script()
    actions = {a.dest: a for a in mod.build_parser()._actions}
    assert tuple(actions["sparse_decode"].choices) == SPARSE_DECODES
    with pytest.raises(SystemExit):
        mod.main(["--mechanism", "sparse", "--sparse-decode", "index_add", "--adapter-rank", "1",
                  "--a-block", f"0={src}", "--out", str(tmp_path / "c.json")])
    assert "argument --sparse-decode: invalid choice: 'index_add'" in capsys.readouterr().err
    # The library refuses it too, naming why.
    with pytest.raises(ValueError, match="non-deterministic on GPU and test-only"):
        SparseConfig(decode="index_add")


# ===========================================================================
# 30. Driver validation
# ===========================================================================
def _sparse_argv(src, isolation: str = "grow_mask") -> list[str]:
    return [
        "--mechanism", "sparse", "--stage-isolation", isolation, "--isolation-rank", "1",
        "--adapter-rank", "1", "--no-isolation-lr-compensation", "--stream-from", str(src),
    ]


def _rule_files(tmp_path) -> SimpleNamespace:
    files = SimpleNamespace(src=tmp_path / "src.json")
    files.src.write_text("{}")
    files.sparse = tmp_path / "s0_t0.pt"
    torch.save(_fstate(_fslot(0, 0)).to_payload(), files.sparse)
    files.lora = _save(_rand_state(4, 8.0, 1), tmp_path / "lora.pt")
    files.other_kind = tmp_path / "cartridge.pt"
    torch.save({"kind": "kv_cartridge", "slots": []}, files.other_kind)
    files.garbage = tmp_path / "garbage.pt"
    files.garbage.write_bytes(b"not a torch file")
    return files


def test_30_valid_sparse_command_lines_build_the_sparse_config(tmp_path, monkeypatch) -> None:
    files = _rule_files(tmp_path)
    for isolation in ("grow_mask", "route"):
        driver, args = _parse_main(tmp_path, monkeypatch, _sparse_argv(files.src, isolation))
        assert args.mechanism == "sparse" and driver._mechanism_flag_errors(args) == []
        assert all(getattr(args, f) is None for f in driver._SPARSE_FLAGS)
        # Unset --sparse-* flags take SparseConfig's defaults.
        assert driver._sparse_config(args).to_dict() == SparseConfig().to_dict()
    # Every sparse flag, plus the LoRA knobs that apply to a sparse slot.
    driver, args = _parse_main(tmp_path, monkeypatch, [
        *_sparse_argv(files.src), "--sparse-select", "random", "--sparse-budget-rank", "2",
        "--sparse-budget-scale", "0.5", "--sparse-col-cap", "0", "--sparse-decode", "segment",
        "--distill-weight", "1.0", "--distill-measure", "--replay-weight", "0.3",
        "--anchor-weight", "0.02",
    ])
    assert driver._mechanism_flag_errors(args) == []
    cfg = driver._sparse_config(args)
    assert (cfg.select, cfg.budget_rank, cfg.budget_scale, cfg.col_cap, cfg.decode) == (
        "random", 2, 0.5, 0.0, "segment")
    assert driver._sparse_mechanism_config(cfg, ("q_proj", "v_proj"), 123) == {
        "mechanism": "sparse", "target_modules": ["q_proj", "v_proj"], "sparse_select": "random",
        "sparse_budget_rank": 2, "sparse_budget_scale": 0.5, "sparse_col_cap": 0.0,
        "sparse_decode": "segment", "sparse": cfg.to_dict(), "sparse_values_per_slot": 123,
    }
    # A sparse_delta --init-adapter passes (grow_mask: the stage-B arm).
    driver, args = _parse_main(tmp_path, monkeypatch, [*_sparse_argv(files.src), "--init-adapter",
                                                       str(files.sparse)])
    assert driver._sparse_init_kind_error(files.sparse) is None
    # The LoRA default: no sparse flags, nothing to complain about.
    driver, args = _parse_main(tmp_path, monkeypatch, [])
    assert args.mechanism == "lora" and driver._mechanism_flag_errors(args) == []
    assert all(getattr(args, f) is None for f in driver._SPARSE_FLAGS)
    # A namespace without any mechanism attribute is a LoRA run.
    assert driver._mechanism_flag_errors(_driver_args(tmp_path)) == []


SPARSE_RULES = [
    ("no-isolation", lambda a, f: _drop(a, "--stage-isolation"), "needs --stage-isolation grow_mask or route"),
    ("grow_freeze", lambda a, f: _set(a, "--stage-isolation", "grow_freeze"),
     "needs --stage-isolation grow_mask or route"),
    ("isolation-rank-default", lambda a, f: _drop(a, "--isolation-rank"), "needs --isolation-rank 1"),
    ("isolation-rank-2", lambda a, f: _set(a, "--isolation-rank", 2), "needs --isolation-rank 1"),
    ("adapter-rank-4", lambda a, f: _set(a, "--adapter-rank", 4), "needs --adapter-rank 1"),
    ("lr-compensation", lambda a, f: _drop(a, "--no-isolation-lr-compensation", 0),
     "needs --no-isolation-lr-compensation"),
    ("no-stream-from", lambda a, f: _drop(a, "--stream-from"), "needs --stream-from"),
    ("budget-rank-0", lambda a, f: a + ["--sparse-budget-rank", "0"],
     "--sparse-budget-rank must be an integer >= 1"),
    ("budget-scale-0", lambda a, f: a + ["--sparse-budget-scale", "0"],
     "--sparse-budget-scale must be finite and > 0"),
    ("budget-scale-nan", lambda a, f: a + ["--sparse-budget-scale", "nan"],
     "--sparse-budget-scale must be finite and > 0"),
    ("budget-scale-inf", lambda a, f: a + ["--sparse-budget-scale", "inf"],
     "--sparse-budget-scale must be finite and > 0"),
    ("col-cap-negative", lambda a, f: a + ["--sparse-col-cap=-1"],
     "--sparse-col-cap must be finite and >= 0"),
    ("col-cap-nan", lambda a, f: a + ["--sparse-col-cap", "nan"], "--sparse-col-cap must be finite and >= 0"),
    ("cartridge-flag", lambda a, f: a + ["--cartridge-p", "8"], "--cartridge-p need --mechanism kv_cartridge"),
    ("lora-sparse-select", lambda a, f: _drop(a, "--mechanism") + ["--sparse-select", "grad"],
     "--sparse-select need --mechanism sparse"),
    ("lora-sparse-flags",
     lambda a, f: _set(a, "--mechanism", "lora") + ["--sparse-decode", "ell", "--sparse-budget-rank", "2"],
     "--sparse-budget-rank, --sparse-decode need --mechanism sparse"),
    ("kv-cartridge-sparse-flag", lambda a, f: _cart_argv(f.src) + ["--sparse-col-cap", "2"],
     "--sparse-col-cap need --mechanism sparse"),
    ("route-init-adapter", lambda a, f: _set(a, "--stage-isolation", "route") + ["--init-adapter", str(f.sparse)],
     "--stage-isolation route does not support --init-adapter"),
    ("lora-init-adapter", lambda a, f: a + ["--init-adapter", str(f.lora)],
     "--mechanism sparse needs a sparse_delta --init-adapter, got kind None"),
    ("other-kind-init-adapter", lambda a, f: a + ["--init-adapter", str(f.other_kind)],
     "needs a sparse_delta --init-adapter, got kind 'kv_cartridge'"),
    ("garbage-init-adapter", lambda a, f: a + ["--init-adapter", str(f.garbage)], "cannot be read"),
]


@pytest.mark.parametrize("edit, message", [r[1:] for r in SPARSE_RULES], ids=[r[0] for r in SPARSE_RULES])
def test_30_sparse_flag_rules(tmp_path, monkeypatch, capsys, edit, message) -> None:
    """Each case breaks exactly one rule of a valid sparse command line and
    gets exactly one error, before any model loads.  Mutation caught: any
    dropped requirement, a sparse flag accepted with another mechanism, or a
    LoRA / other-kind / unreadable --init-adapter reaching the sparse loader."""
    files = _rule_files(tmp_path)
    driver = _load_driver()
    monkeypatch.setattr(SparseDeltaBackbone, "load", staticmethod(lambda *a, **k: pytest.fail("loaded")))
    monkeypatch.setattr(
        "sys.argv",
        ["repo_api_experiment.py", "--out", str(tmp_path / "out" / "s.json"),
         *edit(_sparse_argv(files.src), files)],
    )
    with pytest.raises(SystemExit):
        driver.main()
    err = capsys.readouterr().err
    assert message in err
    error_line = err.strip().splitlines()[-1]
    assert error_line.count("; ") == 0, error_line  # one rule broken, one error


def _parsed_args(tmp_path, monkeypatch, driver, argv):
    """The namespace main() parses from ``argv`` (no flag check runs)."""
    seen = {}
    real_parse = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        seen["args"] = real_parse(self, *a, **k)
        raise _Stop

    with monkeypatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", spy)
        mp.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "o" / "s.json"), *argv])
        with pytest.raises(_Stop):
            driver.main()
    return seen["args"]


def test_30_kv_cartridge_and_lora_flag_messages_are_the_gate0_drivers(tmp_path, monkeypatch, capsys) -> None:
    """``_mechanism_flag_errors`` (restructured for sparse) returns the Gate-0
    messages byte for byte on every non-sparse namespace, and main() prints
    the same error line.  Mutation caught: any reworded, reordered, dropped
    or added kv_cartridge / LoRA message."""
    old, new = _gate0_driver(tmp_path), _load_driver()
    base = dict(
        mechanism="kv_cartridge", stage_isolation="route", isolation_rank=1, adapter_rank=1,
        repetition_penalty=1.0, distill_weight=0.0, distill_measure=False,
        isolation_lr_compensation=False, stream_from="src.json", cartridge_init=None, cartridge_p=None,
        cartridge_train=None, cartridge_max_queries=None,
    )
    variants = [
        {}, {"stage_isolation": "grow_mask"}, {"isolation_rank": 4}, {"adapter_rank": 4},
        {"repetition_penalty": None}, {"repetition_penalty": 1.1}, {"distill_weight": 1.0},
        {"distill_measure": True}, {"isolation_lr_compensation": True}, {"stream_from": None},
        {"cartridge_p": 0}, {"cartridge_max_queries": 0}, {"cartridge_init": "kv_trunc", "cartridge_p": 128},
        {"stage_isolation": "none", "adapter_rank": 4, "stream_from": None, "distill_measure": True},
        {"mechanism": "lora"}, {"mechanism": "lora", "cartridge_init": "am"},
        {"mechanism": "lora", "cartridge_train": "kl", "cartridge_p": 8, "cartridge_max_queries": 9},
        {"mechanism": "lora", "stage_isolation": "none", "isolation_rank": 4, "adapter_rank": 4},
    ]
    for variant in variants:
        ns = SimpleNamespace(**{**base, **variant})
        assert new._mechanism_flag_errors(ns) == old._mechanism_flag_errors(ns), variant
    # A parsed namespace carries the sparse attributes as None: same messages.
    src = tmp_path / "src.json"
    src.write_text("{}")
    args = _parsed_args(tmp_path, monkeypatch, new, _drop(_cart_argv(src), "--stream-from") + ["--distill-measure"])
    assert all(getattr(args, f) is None for f in new._SPARSE_FLAGS)
    assert new._mechanism_flag_errors(args) == old._mechanism_flag_errors(args) and len(
        new._mechanism_flag_errors(args)) == 2
    argvs = [
        _drop(_cart_argv(src), "--stage-isolation"), _set(_cart_argv(src), "--adapter-rank", 4),
        _cart_argv(src) + ["--cartridge-p", "0", "--distill-weight", "1.0"],
        ["--cartridge-init", "am", "--cartridge-p", "4"], ["--mechanism", "kv_cartridge"],
    ]
    for argv in argvs:
        lines = []
        for mod in (old, new):
            monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", "--out", str(tmp_path / "o" / "s.json"),
                                             *argv])
            with pytest.raises(SystemExit):
                mod.main()
            lines.append(capsys.readouterr().err.strip().splitlines()[-1])
        assert lines[0] == lines[1], argv


# ===========================================================================
# 31. _check_sparse_slots
# ===========================================================================
def _check(driver, slots, *, isolation, blocks=(), generation=1, metas=None):
    state = _fstate(*slots)
    bb = SimpleNamespace(
        snapshot_adapter=lambda: state.clone(),
        slot_meta=metas if metas is not None else [None if s is None else dict(s.meta) for s in slots],
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(stage_isolation=isolation),
        store=SimpleNamespace(active_info=lambda: {"active": f"v{generation}", "generation": generation}),
        _read_stage_blocks=lambda: [dict(b) for b in blocks],
    )
    return driver._check_sparse_slots(bb, runner)


def _blocks(*triples):
    return [{"stage": s, "start": a, "end": b} for s, a, b in triples]


def test_31_check_sparse_slots_accepts_the_valid_layouts() -> None:
    driver = _load_driver()
    s0, s1, s0b = _fslot(0, 0), _fslot(1, 1), _fslot(0, 2)
    # grow_mask: v0, one promoted slot, a grown slot not yet trained (or rolled
    # back after evaluate-only), two stages.
    assert _check(driver, [None], isolation="grow_mask", generation=0) == [
        {"index": 0, "stage": None, "n_values": 0, "digest": None}]
    assert _check(driver, [s0], isolation="grow_mask") == [
        {"index": 0, "stage": 0, "n_values": 4, "digest": s0.digest()}]
    assert [r["stage"] for r in _check(driver, [s0, None], isolation="grow_mask")] == [0, None]
    assert [r["stage"] for r in _check(driver, [s0, s1], isolation="grow_mask", generation=2)] == [0, 1]
    # route: one block per stage; a revisit's block; a rolled-back grow.
    assert _check(driver, [None], isolation="route", generation=0) == [
        {"index": 0, "stage": None, "n_values": 0, "digest": None}]
    out = _check(driver, [s0, s1], isolation="route", blocks=_blocks((0, 0, 1), (1, 1, 2)), generation=2)
    assert [(r["index"], r["stage"], r["digest"]) for r in out] == [(0, 0, s0.digest()), (1, 1, s1.digest())]
    out = _check(driver, [s0, s1, s0b], isolation="route",
                 blocks=_blocks((0, 0, 1), (1, 1, 2), (0, 2, 3)), generation=3)
    assert [r["stage"] for r in out] == [0, 1, 0]
    assert [r["stage"] for r in _check(driver, [s0, None], isolation="route",
                                       blocks=_blocks((0, 0, 1)))] == [0, None]


@pytest.mark.parametrize(
    "slots, kw, message",
    [
        ([_fslot(0, 0), _fslot(1, 1, entries=(1, 2))], dict(isolation="grow_mask", generation=2),
         "sparse slots 0 and 1 overlap"),
        ([_fslot(0, 0), _fslot(1, 1, entries=(0, 5))], dict(isolation="route", generation=2,
                                                            blocks=_blocks((0, 0, 1), (1, 1, 2))),
         "sparse slots 0 and 1 overlap"),
        ([_fslot(0, 0), _fslot(1, 1)], dict(isolation="route", blocks=_blocks((0, 0, 1))),
         "slot(s) [1] hold values but belong to no recorded stage block"),
        ([_fslot(0, 0), _fslot(1, 1)], dict(isolation="route", generation=2, blocks=_blocks((0, 0, 1), (2, 1, 2))),
         "owns slot 1, which was built for stage 1"),
        ([_fslot(0, 0), None], dict(isolation="route", generation=2, blocks=_blocks((0, 0, 1), (1, 1, 2))),
         "owns slot 1, which is empty"),
        ([_fslot(0, 0, meta={"select": "grad"})], dict(isolation="grow_mask"), "meta.stage is None"),
        ([_fslot(0, 0, meta={"stage": "0"})], dict(isolation="route", blocks=_blocks((0, 0, 1))),
         "meta.stage is '0'"),
        ([_fslot(0, 0, meta={"stage": True})], dict(isolation="grow_mask"), "meta.stage is True"),
        ([_fslot(0, 0), None, _fslot(1, 2)], dict(isolation="grow_mask", generation=2),
         "slot 1 of 3 is empty at generation 2"),
        ([None, _fslot(1, 1)], dict(isolation="grow_mask", generation=1), "slot 0 of 2 is empty at generation 1"),
        ([_fslot(0, 0), None], dict(isolation="grow_mask", metas=[{"stage": 0}, {"stage": 1}]),
         "slot 1 is empty but carries meta"),
    ],
    ids=["overlap-grow_mask", "overlap-route", "stray-slot", "wrong-block-stage", "empty-block-slot",
         "missing-meta-stage", "str-meta-stage", "bool-meta-stage", "middle-empty", "empty-slot0-promoted",
         "empty-slot-with-meta"],
)
def test_31_check_sparse_slots_rejects(slots, kw, message) -> None:
    """Mutation caught: any dropped check, or the overlap's ValueError not
    re-raised as RuntimeError (the run must stop like a slot mismatch)."""
    driver = _load_driver()
    with pytest.raises(RuntimeError) as info:
        _check(driver, slots, **kw)
    assert type(info.value) is RuntimeError
    assert message in str(info.value) and str(info.value).startswith("sparse: ")


# ===========================================================================
# run_nme / main() with --mechanism sparse (fake backbone, real slot states)
# ===========================================================================
def _sparse_run_args(tmp_path, **extra):
    args = _driver_args(tmp_path)
    for key, value in dict(stage_isolation="grow_mask", isolation_rank=1, adapter_rank=1, tune_attempts=1,
                           **extra).items():
        setattr(args, key, value)
    return args


class OverlappingSparseFake(SparseFakeBackbone):
    """Stage 1's slot reuses slot 0's entries (a broken selector)."""

    def _new_slot(self, stage, target):
        return _fslot(stage, target, entries=(0, 1))


def test_run_nme_sparse_grow_mask_two_stages_records_and_checks_the_slots(tmp_path, monkeypatch) -> None:
    """A grow_mask sparse arm pinned to its LoRA source: stage 1 grows slot 1
    and trains it with slot 0 masked; ``sparse_slots`` after every stage,
    ``final_slots``, the saved sparse adapter; routers recorded as skipped.
    Mutation caught: ``_check_sparse_slots`` not called after run_once (no
    ``sparse_slots``, and the overlapping arm would not stop)."""
    driver = _load_driver()
    monkeypatch.setattr(driver, "evaluate_retention", _fake_retention)
    suite = make_repo_api_suite()
    src_bb = _sparse_backbone(suite)
    _src, src_path = _run_nme(driver, tmp_path, "src", _sparse_run_args(tmp_path), suite, src_bb)
    assert "stream_parity" not in json.loads(src_path.read_text())

    args = _sparse_run_args(tmp_path, isolation_lr_compensation=False, mechanism="sparse", stream_from=src_path)
    bb = _sparse_backbone(suite)
    result, out = _run_nme(driver, tmp_path, "sparse", args, suite, bb)
    saved = json.loads(out.read_text())
    calls = [(c["stage"], c["target"], c["frozen_rank"], c["train_rank_mask"]) for c in bb.tune_calls]
    assert calls == [(0, 0, 0, None), (1, 1, 1, [0.0, 1.0])]
    # Stage 1's selection sees the stage-0 stream pairs as "other" data.
    assert set(bb.tune_calls[0]["task_examples"]) <= set(bb.tune_calls[1]["other_pairs"])
    s0, s1 = _fslot(0, 0), _fslot(1, 1)
    history = saved["nme"]["stage_history"]
    assert [st["sparse_slots"] for st in history] == [
        [{"index": 0, "stage": 0, "n_values": 4, "digest": s0.digest()}],
        [{"index": 0, "stage": 0, "n_values": 4, "digest": s0.digest()},
         {"index": 1, "stage": 1, "n_values": 4, "digest": s1.digest()}],
    ]
    assert all(st["sparse_stats"]["rows"] > 0 for st in history)
    assert result["final_rank"] == 2 and result["final_adapter_params"] == 8
    assert result["final_slots"] == _fstate(s0, s1).summary()["slots"]
    assert saved["nme"]["final_slots"] == result["final_slots"] and saved["nme"]["sparse_stats"]["rows"] > 0
    final = SparseDeltaBackbone.load_adapter_file(out.parent / "adapter_nme_repo_api_final.pt")
    assert isinstance(final, SparseAdapterState) and [s.digest() for s in final.slots] == [
        s0.digest(), s1.digest()]
    parity = saved["stream_parity"]
    assert parity["n_mismatches"] == 0 and "failed_at" not in parity
    assert [(r["where"], r["status"]) for r in parity["checks"]] == [
        ("stage 0 practice", "match"), ("stage 0 router", "skipped"), ("stage 0 router", "skipped"),
        ("stage 1 practice", "match"), ("stage 1 router", "skipped"), ("stage 1 router", "skipped"),
    ]
    # Locked results equal the source's (the stand-in is deterministic).
    assert [r["code"] for r in result["rows"]] == [r["code"] for r in _src["rows"]]

    # A slot that overlaps an earlier one stops the run after that stage.
    bad = _sparse_backbone(suite, OverlappingSparseFake)
    with pytest.raises(RuntimeError, match="sparse: sparse slots 0 and 1 overlap"):
        _run_nme(driver, tmp_path, "overlap", args, suite, bad)
    assert [c["stage"] for c in bad.tune_calls] == [0, 1]


def test_main_sparse_route_arm_end_to_end_with_parity(tmp_path, monkeypatch, capsys) -> None:
    """main(): a LoRA route source, then the sparse route arm pinned to it.
    The sparse backbone is loaded through ``SparseDeltaBackbone.load`` with
    the target modules and the ``--sparse-*`` config; the config records the
    sparse settings (decode included); frozen, practice and router parity
    match.  Mutation caught: the LoRA loader used for sparse, a missing
    config entry, or no ``sparse_slots`` / ``final_slots``."""
    suite = make_repo_api_suite()
    driver = _load_driver()
    src, loads, src_path = _main_with(driver, tmp_path, monkeypatch, _sparse_backbone(suite), "src", *ROUTE_FLAGS)
    assert [kind for kind, _c, _k in loads] == ["lora"] and "mechanism" not in src["config"]
    assert "final_slots" not in src["nme"] and all("sparse_slots" not in st for st in src["nme"]["stage_history"])

    flags = (*ROUTE_FLAGS, "--mechanism", "sparse", "--no-isolation-lr-compensation", "--stream-from",
             str(src_path), "--sparse-select", "grad", "--sparse-decode", "segment")
    bb = _sparse_backbone(suite)
    driver = _load_driver()
    saved, loads, out = _main_with(driver, tmp_path, monkeypatch, bb, "sparse", *flags)
    printed = capsys.readouterr().out
    ((kind, cfg, sparse_cfg),) = loads
    assert kind == "sparse" and cfg.target_modules == tuple(driver.TARGET_MODULES)
    assert cfg.adapter_rank == 1 and cfg.repetition_penalty == 1.0
    assert sparse_cfg.to_dict() == SparseConfig(select="grad", decode="segment").to_dict()
    conf = saved["config"]
    n_values = int(sum(sparse_cfg.slot_budget(FAKE_SHAPES).values()))
    assert {k: conf[k] for k in driver._sparse_mechanism_config(sparse_cfg, (), 0)} == driver._sparse_mechanism_config(
        sparse_cfg, driver.TARGET_MODULES, n_values)
    assert conf["sparse_decode"] == "segment" and conf["sparse"]["delta_dtype"] == SparseConfig().delta_dtype
    assert conf["adapter_rank"] == 1 and conf["isolation_rank"] == 1
    assert not any(k.startswith("cartridge") for k in conf)
    assert f"sparse_delta: one slot per stage, {sparse_cfg.to_dict()}, {n_values} values per slot" in printed
    parity = saved["stream_parity"]
    assert parity["n_mismatches"] == 0
    assert _statuses([r for r in parity["checks"] if r["where"] == "frozen"])[
        "frozen_locked.rows[task_id, code]"] == "match"
    assert [(r["where"], r["status"]) for r in parity["checks"] if r["where"] != "frozen"] == [
        ("stage 0 practice", "match"), ("stage 0 router", "match"), ("stage 0 router", "match")]
    nme = saved["nme"]
    s0 = _fslot(0, 0)
    assert nme["stage_history"][0]["sparse_slots"] == [
        {"index": 0, "stage": 0, "n_values": 4, "digest": s0.digest()}]
    assert nme["final_slots"] == _fstate(s0).summary()["slots"] and nme["final_rank"] == 1
    assert [(c["stage"], c["target"]) for c in bb.tune_calls] == [(0, 0)]
    assert nme["summary"] == src["nme"]["summary"] | {
        k: v for k, v in nme["summary"].items() if k.endswith("seconds")}
    final = SparseDeltaBackbone.load_adapter_file(out.parent / "adapter_nme_repo_api_final.pt")
    assert isinstance(final, SparseAdapterState) and final.slots[0].digest() == s0.digest()


# ===========================================================================
# The LoRA and kv_cartridge paths are the Gate-0 driver's, call for call
# ===========================================================================
def test_lora_path_is_the_gate0_run_call_for_call(tmp_path, monkeypatch) -> None:
    """A LoRA run (two stages; and stage 0 with --stream-parity) makes the
    57a1bea driver's generate and tune calls, loads the same config and writes
    the same summary.  Mutation caught: a sparse key, call or check on the
    LoRA path (e.g. ``final_slots`` written for every mechanism)."""
    suite = make_repo_api_suite()
    old, new = _gate0_driver(tmp_path), _load_driver()
    src = tmp_path / "src.json"
    for flags in (FLAGS, (*FLAGS, "--stop-after-stage", "0", "--stream-from", str(src), "--stream-parity")):
        runs = {name: _main_run(mod, tmp_path, monkeypatch, suite, *flags)
                for name, mod in (("new", new), ("old", old))}
        (oc, ot, ocfg, osv), (nc, nt, ncfg, nsv) = runs["old"], runs["new"]
        assert oc and nc == oc
        assert ot and nt == ot
        assert ncfg == ocfg
        assert _scrub(nsv) == _scrub(osv), _diff_paths(_scrub(nsv), _scrub(osv))
        assert not any(k.startswith("sparse") or k == "mechanism" for k in nsv["config"])
        assert "final_slots" not in nsv["nme"] and "sparse_stats" not in nsv["nme"]
        assert all("sparse_slots" not in st for st in nsv["nme"]["stage_history"])
        if not src.exists():
            src.write_text(json.dumps(nsv))
    assert nsv["stream_parity"]["n_mismatches"] == 0


def test_kv_cartridge_path_is_the_gate0_run_call_for_call(tmp_path, monkeypatch) -> None:
    """The kv_cartridge arm (route, pinned to a LoRA route source) makes the
    57a1bea driver's generate and tune calls, loads the same configs and
    writes the same summary.  Mutation caught: the restructured mechanism
    branches changing the cartridge path (loader, config keys, final_slots,
    slot checks)."""
    suite = make_repo_api_suite()
    old, new = _gate0_driver(tmp_path), _load_driver()
    _src, _loads, src_path = _main_with(new, tmp_path, monkeypatch, _cartridge_backbone(suite), "src", *ROUTE_FLAGS)
    flags = (*ROUTE_FLAGS, "--mechanism", "kv_cartridge", "--cartridge-init", "kv_full",
             "--no-isolation-lr-compensation", "--stream-from", str(src_path))
    runs = {}
    for name, mod in (("old", old), ("new", new)):
        bb = _cartridge_backbone(suite)
        saved, loads, _out = _main_with(mod, tmp_path, monkeypatch, bb, "cart", *flags)
        runs[name] = (bb.prompts, bb.tune_calls, loads, saved)
    (op, ot, ol, osv), (np_, nt, nl, nsv) = runs["old"], runs["new"]
    assert op and np_ == op
    assert ot and nt == ot
    assert [(k, c, None if x is None else x.to_dict()) for k, c, x in nl] == [
        (k, c, None if x is None else x.to_dict()) for k, c, x in ol]
    assert nl[0][0] == "kv_cartridge"
    assert _scrub(nsv) == _scrub(osv), _diff_paths(_scrub(nsv), _scrub(osv))
    assert nsv["stream_parity"]["n_mismatches"] == 0 and nsv["nme"]["final_slots"][0]["stage"] == 0
    assert not any(k.startswith("sparse") for k in nsv["config"])


# ===========================================================================
# 29. Route end to end (tiny Qwen2, real runner and _tune)
# ===========================================================================
R_S0 = [("ledger alpha: sum the ledger rows", "def a():\n    return 1"),
        ("ledger beta: count the ledger rows", "def b():\n    return 2")]
R_S1 = [("widget gamma: paint the widget", "def c():\n    return 3"),
        ("widget delta: size the widget", "def d():\n    return 4")]
R_S0_REVISIT = [("ledger epsilon: total the ledger", "def e():\n    return 5")]
R_GENERAL = ("weather kappa: forecast for today", "sunny~")
R_REPLAY = ("weather lambda: rain tomorrow", "maybe~")
# Same length (no padding); lexically stage 0, stage 1 and neither.
R_PROBES = ["ledger rows sum", "widget paint it", "zzz qqq xxx yyy"]


def _append(eps: Path, stage: int, pairs, tag: str) -> None:
    for i, (prompt, completion) in enumerate(pairs):
        append_episode(eps, SleepEpisode(
            episode_id=new_episode_id(f"{tag}{i}"), task_id=f"{tag}{i}", stage=stage, prompt=prompt,
            completion=completion, diff=make_patch_diff("a", "b"), verifier_pass=True, verifier_score=1.0,
            verifier_tests_passed=1, verifier_tests_total=1, source="repo_api_stream",
        ))


def test_29_route_end_to_end_per_row_slots_forced_audit_and_a_revisit(tmp_path, monkeypatch) -> None:
    """Stage 0, stage 1, then stage 0 again under route: one slot per block;
    per-row routing serves each row its own stage's slots (equal to the
    fixed-mask forward of that row); the forced audit scores every stage's
    slots and ``all_blocks`` (multi-slot rows); the revisit trains a new slot
    with its own earlier slot on and frozen and the other stage's slot off.
    Mutation caught: the router ignored for sparse rows, ``all_blocks``
    skipped, or a revisit that masks its own earlier slot."""
    driver = _load_driver()
    bb = _tiny(select="contrast", budget_rank=1)
    dev0 = make_task("dev0", ("test_base0", "test_new0", "test_rev0"))
    dev1 = make_task("dev1", ("test_base1", "test_new1"))

    def outcome(b, task, name):
        stages = [m["stage"] for i, m in enumerate(b.slot_meta) if m is not None and _slot_nonempty(b, i)]
        return {"test_new0": stages.count(0) >= 1, "test_rev0": stages.count(0) >= 2,
                "test_new1": 1 in stages}.get(name, True)

    runner = make_runner(
        tmp_path, bb, gate_tasks_by_stage={0: [dev0], 1: [dev1]}, outcome_fn=outcome, tune_attempts=1,
        stage_isolation="route", old_stage_pairs="drop", isolation_rank=1, isolation_lr_compensation=False,
        tune_steps=2, distill_weight=1.0, max_seq_len=128, score_batch_size=1, seed=3, replay_pairs=[R_REPLAY],
    )
    runner.general_distill_pairs = [R_GENERAL]
    eps = tmp_path / "episodes.jsonl"
    _append(eps, 0, R_S0, "s0_")
    _append(eps, 1, R_S1, "s1_")
    tunes: list[dict] = []
    real_tune = bb._tune

    def spy(task_examples, **kw):
        tunes.append({"mask": bb._fixed_rank_mask, "frozen_rank": kw.get("frozen_rank", 0),
                      "stage": kw.get("stage"), "router": bb.rank_mask_fn})
        return real_tune(task_examples, **kw)

    monkeypatch.setattr(bb, "_tune", spy)
    digests = {}

    # Stage 0: the first block is the whole (one-slot) rank, trained unmasked.
    r0 = runner.run_once(check_resources=False)
    (a0,) = r0["tune_attempts"]
    assert a0["status"] == "promoted" and a0["isolation"]["block"] == {"stage": 0, "start": 0, "end": 1}
    assert a0["train"]["target_slot"] == 0 and tunes[-1]["mask"] is None and tunes[-1]["router"] is None
    assert [r["stage"] for r in driver._check_sparse_slots(bb, runner)] == [0]

    # Stage 1: grow one slot, train it with slot 0 masked.
    r1 = runner.run_once(check_resources=False)
    (a1,) = r1["tune_attempts"]
    assert a1["status"] == "promoted" and a1["isolation"]["block"] == {"stage": 1, "start": 1, "end": 2}
    assert "kept_on_frozen" not in a1["isolation"]["train_rank_mask"]
    assert (tunes[-1]["mask"], tunes[-1]["frozen_rank"], a1["train"]["target_slot"]) == ((0.0, 1.0), 1, 1)
    out = driver._check_sparse_slots(bb, runner)
    assert [r["stage"] for r in out] == [0, 1]
    digests = {r["index"]: r["digest"] for r in out}

    # Stage 0 again: slot 2, with its own slot 0 on (frozen) and slot 1 off.
    _append(eps, 0, R_S0_REVISIT, "s0_rev")
    r2 = runner.run_once(check_resources=False)
    (a2,) = r2["tune_attempts"]
    assert r2["stage"] == 0 and a2["status"] == "promoted"
    assert a2["isolation"]["block"] == {"stage": 0, "start": 2, "end": 3}
    assert a2["isolation"]["train_rank_mask"]["kept_on_frozen"] == [[0, 1]]
    assert (tunes[-1]["mask"], tunes[-1]["frozen_rank"], tunes[-1]["stage"]) == ((1.0, 0.0, 1.0), 2, 0)
    sp = a2["train"]["sparse"]
    assert a2["train"]["target_slot"] == 2 and sp["frozen_slots"] == [0, 1]
    assert sp["frozen_slot_digests_unchanged"] is True and sp["overlap_with_owned"] == 0
    out = driver._check_sparse_slots(bb, runner)
    assert [r["stage"] for r in out] == [0, 1, 0]
    assert {i: out[i]["digest"] for i in (0, 1)} == digests
    assert runner._read_stage_blocks() == [
        {"stage": 0, "start": 0, "end": 1}, {"stage": 1, "start": 1, "end": 2}, {"stage": 0, "start": 2, "end": 3}]

    # Per-row routing: one batch, each row its own stage's slots.
    assert [runner.router.route(p) for p in R_PROBES] == ["0", "1", "general"]
    assert bb.route_masks(R_PROBES) == [(1.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)]
    ids = torch.tensor([bb.tokenizer(p).input_ids for p in R_PROBES])
    bb._runtime.trace = []
    with torch.no_grad(), bb.routed(R_PROBES):
        routed = bb.model(input_ids=ids).logits
    trace, bb._runtime.trace = bb._runtime.trace, None
    assert {(path, tuple(sets)) for _k, path, sets in trace} == {("gather", ((0, 2), (1,), ()))}
    assert len(trace) == len(bb.wrappers)
    for row, mask in enumerate(([1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0])):
        with torch.no_grad(), bb.fixed_rank_mask(mask):
            want = bb.model(input_ids=ids[row:row + 1]).logits
        torch.testing.assert_close(routed[row:row + 1], want, rtol=1e-5, atol=1e-6)
    with torch.no_grad(), bb.fixed_rank_mask([1.0, 1.0, 1.0]):
        summed = bb.model(input_ids=ids[:1]).logits
    assert not torch.allclose(summed, routed[:1], rtol=1e-5, atol=1e-6)  # slot 1 would act

    # Forced audit: each stage's slots, then all of them in one row.
    seen: list = []

    def fake_probe(backbone, problems, args):
        backbone._runtime.trace = []
        with torch.no_grad():
            backbone.model(input_ids=ids[:1])
        sets = {tuple(s) for _k, _p, s in backbone._runtime.trace}
        backbone._runtime.trace = None
        seen.append((backbone._fixed_rank_mask, sets))
        return {"passed": 1, "total": 2, "pass_rate": 0.5, "canonical_nll": 0.5, "rows": []}

    monkeypatch.setattr(driver, "_measure_coding_probe", fake_probe)
    audit = driver._forced_block_audit(bb, runner, {"audit": ["p", "q"]}, None)
    assert list(audit) == ["stage_0", "stage_1", "all_blocks"]
    assert seen == [((1.0, 0.0, 1.0), {((0, 2),)}), ((0.0, 1.0, 0.0), {((1,),)}),
                    ((1.0, 1.0, 1.0), {((0, 1, 2),)})]
    assert audit["all_blocks"] == {"mask": [1.0, 1.0, 1.0], "passed": 1, "total": 2, "pass_rate": 0.5,
                                   "canonical_nll": 0.5}
    bb.rank_mask_fn = None


# ===========================================================================
# 32. Compose (sparse) and B independence of A for sparse
# ===========================================================================
SHAPES8 = {k: (8, 8) for k in KEYS}
SUPPORT_A, SUPPORT_A2 = range(0, 10), range(10, 20)
SUPPORT_B0, SUPPORT_B1 = range(20, 30), range(30, 40)


class ToySparseCompose(SparseDeltaBackbone):
    """A real ``SparseDeltaBackbone`` on the toy LM (load/stack/score are the
    real code); ``generate`` is scripted like test_compose_e0's ToyCompose."""

    def __init__(self, mod, policy=_default_policy, *, max_seq_len: int = 60000):
        torch.manual_seed(21)
        model = _LM()
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        cfg = SparseConfig(delta_dtype="float32", decode="csr")
        wrappers = _replace_with_sparse_wrappers(model, target_names=set(KEYS), sparse_config=cfg)
        self.mod = mod
        super().__init__(model, _Tok(), HybridBackboneConfig(adapter_rank=1, max_seq_len=max_seq_len, device="cpu"),
                         wrappers, device=torch.device("cpu"), sparse_config=cfg)
        self.policy = policy
        self.calls: list[tuple] = []
        self.loaded_digest = mod.sparse_digest(self.snapshot_adapter())

    def load_adapter_state(self, state, *, activate_name=None):
        super().load_adapter_state(state, activate_name=activate_name)
        self.loaded_digest = self.mod.sparse_digest(state)
        self.calls.append(("load", activate_name, self.loaded_digest, int(state.rank)))

    def generate(self, prompts, *, max_new_tokens=160, batch_size=4, stop_on_code_block=False, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        outs = []
        for prompt in plist:
            task = _find_task(prompt)
            k = int(self.policy(task, prompt, self.loaded_digest, len(plist)))
            code = task.reference_code if k else task.buggy_code
            outs.append(f"```python\n{code}\n# pass_n={k} api={API_MARK in prompt}\n```")
        self.calls.append(("generate", self.loaded_digest, len(plist)))
        return outs


def _cslot(entries, seed: int, stage: int) -> SparseSlot:
    gen = torch.Generator().manual_seed(seed)
    idx = torch.tensor(sorted(entries), dtype=torch.int32)
    return SparseSlot(idx={k: idx.clone() for k in KEYS},
                      values={k: torch.randn(len(idx), generator=gen) * 0.5 for k in KEYS},
                      meta={"stage": int(stage), "select": "contrast"})


@pytest.fixture
def sparse_files(tmp_path):
    """Stage-A files A0, A1 (one selection: same support, other values), a
    stage-A file of another selection, and stage-B candidate files [A, B]."""
    d = tmp_path / "blocks"
    d.mkdir()
    a0, a1, a_other = _cslot(SUPPORT_A, 1, 0), _cslot(SUPPORT_A, 2, 0), _cslot(SUPPORT_A2, 3, 0)
    b0, b1 = _cslot(SUPPORT_B0, 11, 1), _cslot(SUPPORT_B1, 12, 1)

    def save(name, *slots):
        state = SparseAdapterState(slots=list(slots), shapes=SHAPES8, step=2, name=name)
        torch.save(state.to_payload(), d / name)
        return d / name

    f = SimpleNamespace(dir=d)
    f.a0, f.a1, f.a_other = save("s0_t0.pt", a0), save("s0_t1.pt", a1), save("s0_other.pt", a_other)
    f.b0, f.b1 = save("s1_t0.pt", a0, b0), save("s1_t1.pt", a0, b1)
    f.b_from_a1 = save("s1_from_a1.pt", a1, b0)
    f.b_other = save("s1_other.pt", a_other, b0)
    f.b_overlap = save("s1_overlap.pt", a0, _cslot(range(5, 15), 13, 1))
    f.lora = _save(_rand_state(4, 8.0, 1), d / "lora.pt")
    return f


def _block_summary(d: Path, *, decode="csr", mechanism="sparse", delta_dtype=None) -> Path:
    cfg = {"mechanism": mechanism, "sparse_decode": decode,
           "sparse": {"delta_dtype": delta_dtype or SparseConfig().delta_dtype}}
    path = d / "summary.json"
    path.write_text(json.dumps({"config": cfg}))
    return path


def _compose_argv(f, out, *extra):
    return [
        "--model-id", "fake/model", "--verifier-hash-seeds", "0", "--max-new-tokens", "64",
        "--mechanism", "sparse", "--sparse-decode", "csr", "--adapter-rank", "1",
        "--a-block", f"0={f.a0}", "--a-block", f"0={f.a1}",
        "--b-block", f"1={f.b0}:1:2", "--b-block", f"1={f.b1}:1:2",
        "--out", out, *extra,
    ]


def _run_sparse(monkeypatch, mod, backbone, argv, *, seen=None):
    seen = {} if seen is None else seen

    def load(cfg, sparse_cfg=None):
        seen.setdefault("cfgs", []).append((cfg, sparse_cfg))
        return backbone

    monkeypatch.setattr(mod.SparseDeltaBackbone, "load", staticmethod(load))
    monkeypatch.setattr(mod.HybridLlmBackbone, "load",
                        staticmethod(lambda *a, **k: pytest.fail("a sparse compose loaded the LoRA backbone")))
    monkeypatch.setattr(mod, "RealPytestVerifier", FakeVerifier)
    mod.main([str(a) for a in argv])
    return seen


def _file_state(mod, path, lo=None, hi=None):
    raw = mod.load_sparse_file(path)
    return raw if lo is None else mod.sparse_slice(raw, lo, hi, name="x")


def test_32_sparse_compose_end_to_end(tmp_path, monkeypatch, sparse_files) -> None:
    """Crossed sparse compose with every Gate-0 measurement (doc guard,
    HumanEval audit, interference with rho and KL, parity).  A crossed pair's
    ``sum`` is the stage-B candidate's two-slot state (digest and logits);
    digests are raw; the output reads through e0_tax_report's compose_view.
    Mutation caught: B's slot range not taken, slots not concatenated in
    block order, or a LoRA function digest for sparse blocks."""
    f = sparse_files
    mod = _load_script()
    _block_summary(f.dir, decode="csr")
    he = _he_file(tmp_path / "he" / "HumanEval.jsonl.gz")
    coding = _coding_cfg(mod, he)
    checks, _ = _frozen_doc_checks(mod)
    frozen_audit = {"passed": 2, "total": 3, "canonical_nll": 0.25,
                    "rows": [{"task_id": t, "passed": i < 2, "error": ""}
                             for i, t in enumerate(coding["audit_task_ids"])]}
    src = _source_summary(tmp_path / "src.json", mod, task_checks=checks, coding_probe=coding, max_seq_len=60000,
                          extra={"coding_probe": {"frozen": {"audit": frozen_audit}}})
    pa, pb = tmp_path / "stageA_pairs.jsonl", tmp_path / "stageB_pairs.jsonl"
    pa.write_text("".join(json.dumps({"prompt": f"a{i}", "completion": f"x{i}y~"}) + "\n" for i in range(3)))
    pb.write_text("".join(json.dumps({"prompt": f"b{i}", "completion": f"zz{i}~"}) + "\n" for i in range(2)))
    probes = []

    def fake_probe(backbone, problems, args):
        probes.append(backbone.loaded_digest)
        return {**frozen_audit, "pass_rate": 2 / 3, "errors": {}, "generation_seconds": 0.0}

    monkeypatch.setattr(mod._driver(), "_measure_coding_probe", fake_probe)
    bb = ToySparseCompose(mod)
    out = tmp_path / "compose.json"
    seen = _run_sparse(monkeypatch, mod, bb, _compose_argv(
        f, out, "--splits", "dev,extra_dev,probation,locked,doc_guard", "--max-seq-len", "60000",
        "--repetition-penalty", "1.0", "--parity-source", src, "--coding-probe-path", he,
        "--humaneval-audit", "3", "--interference", "--pairs-a", pa, "--pairs-b", pb,
        "--expect-a-digest", f.a0))
    saved = json.loads(out.read_text())
    ((cfg, sparse_cfg),) = seen["cfgs"]
    assert cfg.adapter_rank == 1 and sparse_cfg.decode == "csr"
    states = {"A0": _file_state(mod, f.a0), "A1": _file_state(mod, f.a1),
              "B0": _file_state(mod, f.b0, 1, 2), "B1": _file_state(mod, f.b1, 1, 2)}
    digest = {n: mod.sparse_digest(s) for n, s in states.items()}
    blocks = {b["name"]: b for b in saved["config"]["blocks"]}
    assert list(blocks) == ["A0", "A1", "B0", "B1"]
    for name, b in blocks.items():
        assert b["function_digest"] == b["raw_digest"] == digest[name]
        assert b["range"] == ([1, 2] if name.startswith("B") else None) and b["rank"] == 1
    a_digest = mod.sparse_digest(states["A0"])
    for name in ("B0", "B1"):
        assert blocks[name]["a_part"] == {
            "range": [0, 1], "function_digest": a_digest, "support_digest": blocks["A0"]["support_digest"],
            "matches_expected": True}
    info = saved["config"]["sparse"]
    support = mask_digest_of({k: torch.tensor(list(SUPPORT_A), dtype=torch.int32) for k in KEYS})
    assert info["decode"] == "csr" and info["a_support_digest"] == support and info["pairs_checked"] == 4
    assert [s["status"] for s in info["block_sources"]] == ["match"] * 4
    gen = ["base", "only:A0", "only:A1", "only:B0", "only:B1", "sum:A0+B0", "sum:A1+B1"]
    assert list(saved["modes"]) == gen
    for mode in gen:
        names = mod.crossed_active(mode)
        assert saved["modes"][mode]["active_digests"] == [digest[n] for n in names]
    # sum:A0+B0 is the stage-B candidate file itself: same slots, same function.
    b0_file = _file_state(mod, f.b0)
    stacked = mod.stack_sparse([states["A0"], states["B0"]], template=states["A0"])
    assert mod.sparse_digest(stacked) == mod.sparse_digest(b0_file)
    assert any(c[0] == "load" and c[2] == mod.sparse_digest(b0_file) and c[3] == 2 for c in bb.calls)
    check = ToySparseCompose(mod)
    batch = check.collate_pairs([("ab", "cdcd~"), ("efgh", "ij~")])
    with torch.no_grad():
        check.load_adapter_state(stacked, activate_name="sum")
        y_sum = check.model(input_ids=batch["input_ids"]).logits
        check.load_adapter_state(b0_file, activate_name="file")
        y_file = check.model(input_ids=batch["input_ids"]).logits
        check.load_adapter_state(_file_state(mod, f.a0), activate_name="a")
        y_a = check.model(input_ids=batch["input_ids"]).logits
    assert torch.equal(y_sum, y_file) and not torch.equal(y_sum, y_a)
    # Base is one empty slot; the HumanEval audit ran on base and the diagonal sums.
    base = mod.sparse_digest(mod.stack_sparse([], template=states["A0"]))
    assert probes == [base, mod.sparse_digest(stacked), mod.sparse_digest(
        mod.stack_sparse([states["A1"], states["B1"]], template=states["A0"]))]
    assert saved["parity"]["n_mismatches"] == 0
    inter = saved["interference"]
    assert set(inter["rho"]) == {"A0", "A1", "B0", "B1"}
    assert all(inter["rho"][n]["median"] is not None for n in inter["rho"])
    assert inter["modes"]["sum:A0+B0"]["kl_humaneval"]["mean"] > 0
    # The frozen pre-registered report reads it.
    view = _load_module(ROOT / "scripts" / "e0_tax_report.py", "e0_tax_report").compose_view(saved, "sparse")
    assert view["a_names"] == ["A0", "A1"] and view["b_names"] == ["B0", "B1"]
    assert [b["name"] for b in view["blocks"]] == ["A0", "A1", "B0", "B1"]
    assert [p["pair"] for p in view["he_pairs"]] == ["sum:A0+B0", "sum:A1+B1"]
    assert all(p["kl"] is not None for p in view["kl_pairs"])


def _swap(argv, old, new):
    i = argv.index(old)
    return argv[:i] + [new] + argv[i + 1:]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda a, f: _swap(a, f"1={f.b1}:1:2", f"1={f.b_from_a1}:1:2") + ["--expect-a-digest", str(f.a0)],
         "--expect-a-digest: the A part [0, 1) of"),
        (lambda a, f: _swap(a, f"1={f.b1}:1:2", f"1={f.b_other}:1:2"),
         "sparse pair (A0, B1): A0's support"),
        (lambda a, f: _swap(a, f"0={f.a1}", f"0={f.a_other}"), "the A blocks have different supports"),
        (lambda a, f: _swap(a, f"1={f.b1}:1:2", f"1={f.b_overlap}:1:2"), "sparse pair (A0, B1) is not disjoint"),
        (lambda a, f: _swap(a, f"0={f.a1}", f"0={f.lora}"), "needs a sparse_delta adapter file, got a LoRA adapter"),
        (lambda a, f: _swap(a, f"0={f.a1}", f"0={f.b0}"), "has 2 slots: give the block's :START:END"),
        (lambda a, f: _swap(a, f"1={f.b1}:1:2", f"1={f.b1}:0:1"), "no A part"),
        (lambda a, f: _drop(a, "--sparse-decode"), "--mechanism sparse needs --sparse-decode"),
        (lambda a, f: _set(a, "--adapter-rank", 4), "--mechanism sparse needs --adapter-rank 1"),
        (lambda a, f: _set(a, "--sparse-decode", "index_add"), "invalid choice: 'index_add'"),
        (lambda a, f: _set(a, "--sparse-decode", "segment"), "comes from a run with sparse_decode 'csr'"),
    ],
    ids=["expect-a-digest", "a-support-not-b-owned", "a-supports-differ", "pair-overlap", "lora-file",
         "unranged-two-slot-a", "b-without-a-part", "no-decode", "adapter-rank-4", "index_add",
         "decode-mismatch"],
)
def test_32_sparse_compose_rejects_before_the_model_loads(tmp_path, monkeypatch, capsys, sparse_files,
                                                          edit, message) -> None:
    """Mutation caught: any dropped block check (raw-digest A check, the
    support check against B's owned set, the pairwise disjointness check, the
    LoRA-file refusal, the I5 kernel check)."""
    f = sparse_files
    _block_summary(f.dir, decode="csr")
    mod = _load_script()
    monkeypatch.setattr(mod.SparseDeltaBackbone, "load", staticmethod(lambda *a, **k: pytest.fail("loaded")))
    monkeypatch.setattr(mod.HybridLlmBackbone, "load", staticmethod(lambda *a, **k: pytest.fail("loaded")))
    with pytest.raises(SystemExit):
        mod.main([str(a) for a in edit(_compose_argv(f, tmp_path / "c.json", "--modes", "base"), f)])
    assert message in capsys.readouterr().err


def test_32_load_sparse_blocks_support_and_source_rules(tmp_path, sparse_files) -> None:
    """Without --expect-a-digest a B file trained against another A of the
    same selection is accepted (B depends on A's support only); the block
    files' run summary must be a sparse run with the same kernel and delta
    dtype, and a missing summary is reported, not guessed."""
    f = sparse_files
    mod = _load_script()
    cfg = SparseConfig(decode="csr")
    a_spec = [mod.parse_block(f"0={f.a0}"), mod.parse_block(f"0={f.a1}")]
    b_spec = [mod.parse_block(f"1={f.b0}:1:2"), mod.parse_block(f"1={f.b_from_a1}:1:2")]
    ns = SimpleNamespace(expect_a_digest=None)
    blocks, info, expected, sparse_info = mod.load_sparse_blocks(ns, a_spec, b_spec, cfg)
    assert expected is None and list(blocks) == ["A0", "A1", "B0", "B1"]
    assert [b["a_part"]["matches_expected"] for b in info if b["role"] == "B"] == [None, None]
    assert [s["status"] for s in sparse_info["block_sources"]] == ["no_source_summary"] * 4
    _block_summary(f.dir, decode="csr")
    assert [s["status"] for s in mod.load_sparse_blocks(ns, a_spec, b_spec, cfg)[3]["block_sources"]] == [
        "match"] * 4
    for kw, msg in (({"decode": "ell"}, "sparse_decode 'ell'"), ({"mechanism": "lora"}, "not a --mechanism sparse run"),
                    ({"delta_dtype": "float32" if SparseConfig().delta_dtype != "float32" else "float64"},
                     "its run used sparse delta_dtype")):
        _block_summary(f.dir, **kw)
        with pytest.raises(ValueError, match=msg):
            mod.load_sparse_blocks(ns, a_spec, b_spec, cfg)
    # A summary one directory up counts too (candidate_adapters/ next to summary.json).
    (f.dir / "summary.json").unlink()
    _block_summary(tmp_path, decode="segment")
    with pytest.raises(ValueError, match="comes from a run with sparse_decode 'segment'"):
        mod.load_sparse_blocks(ns, a_spec, b_spec, cfg)


def test_32_sparse_rho_is_the_dense_delta_response() -> None:
    """rho of sparse blocks equals an independent computation (inputs captured
    under the base, dense fp64 delta from the slots).  Mutation caught: a
    transposed delta, values scattered to the wrong entries, or the LoRA
    meter used for sparse blocks."""
    mod = _load_script()
    bb = ToySparseCompose(mod)
    a0 = SparseAdapterState(slots=[_cslot(SUPPORT_A, 1, 0)], shapes=SHAPES8, name="a0")
    b_file = SparseAdapterState(slots=[_cslot(SUPPORT_A, 1, 0), _cslot(SUPPORT_B0, 11, 1)], shapes=SHAPES8)
    blocks = {"A0": a0, "B0": mod.sparse_slice(b_file, 1, 2, name="B0")}
    args = SimpleNamespace(max_new_tokens=64, batch_size=2, max_seq_len=60000)
    scorer = mod.Scorer(bb, blocks, a0, None, args, legacy=False, sparse=True)
    pairs_a = [("ab", "cdcdcd~"), ("efg", "hh~")]
    pairs_b = [("mnop", "qrqr~"), ("uv", "wxwxwxw~"), ("z", "yy~")]
    rho = mod.rho_report(bb, scorer, ["A0"], ["B0"], pairs_a, pairs_b, 60000)
    bb.load_adapter_state(mod.stack_sparse([], template=a0), activate_name="base")

    def response(pairs):
        captured = {k: [] for k in KEYS}
        hooks = [w.register_forward_hook(lambda m, i, o, k=k: captured[k].append(i[0].detach()))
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
            (slot,) = state.slots
            for key in KEYS:
                delta = torch.zeros(64, dtype=torch.float64)
                delta[slot.idx[key].long()] = slot.values[key].double()
                x = torch.cat([t.reshape(-1, 8) for t in captured[key]]).double()
                out[(name, key)] = float(((x @ delta.view(8, 8).t()) ** 2).sum() / n) ** 0.5
        return out

    on_a, on_b = response(pairs_a), response(pairs_b)
    for key in KEYS:
        assert rho["A0"]["per_module"][key] == pytest.approx(on_b[("A0", key)] / on_a[("A0", key)], rel=1e-5)
        assert rho["B0"]["per_module"][key] == pytest.approx(on_a[("B0", key)] / on_b[("B0", key)], rel=1e-5)
    assert rho["B0"]["own_stage"] == "B" and rho["A0"]["own_stage"] == "A"


def _stage_b_slot(a_seed: int, *, masked: bool):
    """The runner's grow_mask stage-B tune (frozen_rank 1, anchor on the grown
    snapshot, replay, KL distillation, contrast selection) on top of an A slot
    with a fixed support and ``a_seed`` values; returns the trained B slot."""
    bb = _tiny(select="contrast", budget_rank=1)
    support = _random_supports(bb, 40, seed=3)
    bb.load_adapter_state(_slot_state(bb, [support], seed=a_seed, scale=0.2, meta={"stage": 0}),
                          activate_name="v1")
    bb.grow_rank(1)
    anchor = bb.snapshot_adapter(name="grown")
    res = bb.tune(
        OWN, train_rank_mask=[0.0, 1.0] if masked else None, stage=1, other_pairs=OTHER, steps=3, lr=1e-2,
        retention_examples=OTHER[:1], retention_weight=0.2, anchor_state=anchor, anchor_weight=0.01,
        frozen_rank=1, distill_examples=OTHER[1:], distill_weight=1.0, distill_topk=16, seed=5,
        max_length=128, score_batch_size=1,
    )
    assert res["target_slot"] == 1 and not res.get("diverged")
    return bb.snapshot_adapter().slots[1]


def _same_slot(x: SparseSlot, y: SparseSlot) -> bool:
    return all(torch.equal(x.idx[k], y.idx[k]) and torch.equal(x.values[k], y.values[k]) for k in x.idx)


def test_32_b_slot_is_independent_of_the_a_values_under_the_training_mask() -> None:
    """Sparse analogue of Gate-0 test 5.  Mutation caught: the training mask
    not applied in selection or training (the A values would act)."""
    masked_1 = _stage_b_slot(1, masked=True)
    masked_2 = _stage_b_slot(2, masked=True)
    assert any(torch.count_nonzero(v) for v in masked_1.values.values())  # it trained
    assert _same_slot(masked_1, masked_2)
    unmasked_1 = _stage_b_slot(1, masked=False)
    unmasked_2 = _stage_b_slot(2, masked=False)
    assert not _same_slot(unmasked_1, unmasked_2)


# ===========================================================================
# Launchers (never run here): they parse
# ===========================================================================
def _wip_dir() -> Path:
    for d in (ROOT / ".claude" / "v07b_wip", ROOT.parents[1] / "v07b_wip"):
        if (d / "e0_sparse_stageA.sh").is_file():
            return d
    pytest.skip("the Gate-1 launchers live in .claude/v07b_wip, which this checkout does not have")


@pytest.mark.parametrize("name", LAUNCHERS)
def test_launcher_parses_with_bash_n(name) -> None:
    path = _wip_dir() / name
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_sparse_smoke_script_compiles_and_tries_the_kernels_in_order(tmp_path) -> None:
    path = _wip_dir() / "sparse_smoke_7b.py"
    py_compile.compile(str(path), cfile=str(tmp_path / "smoke.pyc"), doraise=True)
    text = path.read_text()
    assert 'KERNEL_ORDER = ("csr", "segment", "ell")' in text and "index_add" not in text
    for name in LAUNCHERS[:3]:
        launcher = (_wip_dir() / name).read_text()
        assert "--sparse-decode" in launcher and "sparse_kernel.txt" in launcher


def test_sparse_smoke_checks_each_kernel_against_dense_and_frees_the_model() -> None:
    """Review findings on the GPU smoke: S4 never compared the gather
    kernels with the dense path (only repeatability, prefill fit and speed);
    S2 tried only the contrast selector (grad needs more pool doublings); a
    selector bound in main() kept the sparse 7B resident while the LoRA r4
    baseline loaded.  Pinned here: the per-kernel dense check gates the
    kernel choice, grad runs in S2 and in the stage-B layout, selectors live
    only inside a helper, and the baseline waits for a weakref check."""
    import ast

    text = (_wip_dir() / "sparse_smoke_7b.py").read_text()
    tree = ast.parse(text)
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    main_src = ast.get_source_segment(text, funcs["main"])
    # S4: gather_error against the fp64 CPU reference, a threshold, and a
    # FAIL that removes the kernel from the choice.
    assert "gather_error(" in ast.get_source_segment(text, funcs["gather_check"])
    assert "dense_slot_responses(" in ast.get_source_segment(text, funcs["gather_probe"])
    assert '"s4_gather_rel_err_max": 1e-4' in text
    assert 'ok &= rep.check(tag, "gather_matches_dense"' in main_src
    assert main_src.index("gather_check(bb, cases)") < main_src.index("u1 = timed_generate(")
    # S2 / S3b: the grad selector runs (stage A and the stage-B layout).
    assert main_src.count('select="grad"') == 2 and '"grad_selection_ran"' in main_src
    assert '"grad_selection_stage_b_ran"' in main_src
    # No SparseMaskSelector is constructed (or bound) in main(); the baseline
    # follows `del bb` and a weakref check that is part of the verdict.
    calls = [n for n in ast.walk(funcs["main"]) if isinstance(n, ast.Call)]
    assert not any(getattr(c.func, "id", None) == "SparseMaskSelector" for c in calls)
    assert "SparseMaskSelector(" in ast.get_source_segment(text, funcs["run_selection"])
    i_del = main_src.index("del bb")
    assert main_src.index("bb_ref = weakref.ref(bb)") < i_del < main_src.index("lora_baseline(")
    assert '"sparse_backbone_freed_before_lora_baseline", freed' in main_src
    assert 'c["step"] in ("S3", "S4")' in main_src
