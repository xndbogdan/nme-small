"""Driver integration of ``--stage-c`` (scripts/repo_api_experiment.py): a third
stage from a finished A+B state, on CPU fakes (no model, no pytest subprocess).

The module fixtures are the runs of the step-4 plan in small: a LoRA and a
cartridge A+B source run, a frozen-only run with stage C, and the stage-C runs
that continue from the two sources.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nme import adapter_routing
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
from nme.idle_sleep import append_episode, read_episodes
from nme.stage_c import STAGE_C, canonical_c_calls, make_stage_c_extra_dev, make_stage_c_suite
from test_cartridge_driver import CartridgeFakeBackbone, _diff_paths, _drop, _scrub, _set, _statuses
from test_compose_e0 import _he_file
from test_e0_tooling import _load_module
from test_idle_sleep import make_episode
from test_repo_api_experiment import FakeBackbone, _fake_retention, _load_driver

ROOT = Path(__file__).resolve().parents[1]
HEAD_COMMIT = "544249f"  # the driver before the stage-C flags
API_MARK = "Repository API you must use"
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"

SUITE, SUITE_C = make_repo_api_suite(), make_stage_c_suite()
TASKS = [t for part in (SUITE, SUITE_C) for ts in part.values() for t in ts] + [
    t for extra in (make_repo_api_extra_dev(), make_stage_c_extra_dev()) for ts in extra.values() for t in ts
]
TRAIN_IDS = {t.task_id for part in (SUITE, SUITE_C) for t in part["train"]}
BY_TESTS = {tests: t for t in TASKS for tests in (t.hidden_tests, t.visible_tests) if tests}


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class RefVerifier:
    """Stand-in for ``RealPytestVerifier``: a solution passes every test iff it
    starts with the reference solution of the task the tests belong to."""

    def __init__(self, *, timeout=12.0, work_root=None, hash_seeds=None):
        self.hash_seeds = hash_seeds

    def verify(self, solution_code, test_code, *, filename="test_solution.py"):
        ok = solution_code.startswith(BY_TESTS[test_code].reference_code.strip())
        names = hidden_test_names(test_code)
        return PytestResult(
            ok, 0 if ok else 1, len(names), len(names) if ok else 0, "", False,
            tuple((n, ok) for n in names),
        )


class _Recorder:
    """Records every generate call and tells a stage-C task from its stage-A
    twin (the same function name) by the module its prompt imports.  ``stale``
    names the train tasks whose answer keeps an old API name in dead code."""

    stale: tuple[str, ...] = ()

    def _find_task(self, prompt):
        stage_c = "nme.episode_records" in prompt
        (task,) = [
            t for t in TASKS
            if (int(t.stage) == STAGE_C) == stage_c and f"Required function: {t.function_name}\n" in prompt
        ]
        return task

    def generate(self, prompts, *, batch_size=4, **kw):
        plist = [prompts] if isinstance(prompts, str) else list(prompts)
        self.calls.append(Call(tuple(plist), None if self._fixed is None else tuple(self._fixed), int(batch_size)))
        out = super().generate(plist, batch_size=batch_size, **kw)
        return [
            o.removesuffix("\n```") + "\n\n\ndef _keep(ep):\n    return ep.verified\n```"
            if self._find_task(p).task_id in self.stale else o
            for p, o in zip(plist, out)
        ]


@dataclass(frozen=True)
class Call:
    prompts: tuple[str, ...]
    mask: tuple[float, ...] | None  # the fixed rank mask; None = the router's
    batch_size: int

    def batches(self) -> list[tuple[str, ...]]:
        n = self.batch_size
        return [self.prompts[i:i + n] for i in range(0, len(self.prompts), n)]


@dataclass
class OwnerState:
    """``owners[i]``: the stage whose tune trained rank component i."""

    owners: list = field(default_factory=lambda: [None] * 4)
    step: int = 0
    name: str = "v0"

    @property
    def rank(self) -> int:
        return len(self.owners)

    def clone(self, *, name=None):
        return OwnerState(list(self.owners), self.step, self.name if name is None else name)

    def n_params(self) -> int:
        return 100 * self.rank


class _RouteLora(FakeBackbone):
    """Stage-routed LoRA: a held-out task passes iff its row's mask (fixed >
    router > every component) switches on a component its stage trained; with the
    API source in the prompt it always passes.  ``learns``: the stages whose
    tune learns anything (the gates reject the others)."""

    tune_wants_stage = True
    wrappers: dict = {}

    def __init__(self, *, learns=(0, 1, STAGE_C)):
        super().__init__(TASKS, TRAIN_IDS)
        self.learns, self.owners = set(learns), [None] * 4
        self.rank_mask_fn = self._fixed = None
        self.calls: list[Call] = []
        self.adapter_bank = {"v0": self.snapshot_adapter(name="v0")}

    @property
    def rank(self) -> int:
        return len(self.owners)

    def n_adapter_params(self) -> int:
        return 100 * self.rank

    def grow_rank(self, k=1, *, seed=None) -> int:
        self.owners += [None] * int(k)
        return int(k)

    def snapshot_adapter(self, *, name=None, metadata=None):
        return OwnerState(list(self.owners), int(self._step), name or self.active_adapter_name)

    def load_adapter_state(self, state, *, activate_name=None):
        self.owners, self._step = list(state.owners), int(state.step)
        if activate_name is not None:
            self.active_adapter_name = str(activate_name)
        self.adapter_bank[self.active_adapter_name] = state.clone(name=self.active_adapter_name)

    def save_adapter(self, state_or_name, path):
        state = self.adapter_bank[state_or_name] if isinstance(state_or_name, str) else state_or_name
        Path(path).write_text(json.dumps([state.owners, state.step, state.name]))

    @staticmethod
    def load_adapter_file(path):
        return OwnerState(*json.loads(Path(path).read_text()))

    @contextlib.contextmanager
    def fixed_rank_mask(self, mask):
        previous = self._fixed
        self._fixed = None if mask is None else [float(v) for v in mask]
        try:
            yield
        finally:
            self._fixed = previous

    def _stages_on(self, prompt) -> set:
        mask = self._fixed or (self.rank_mask_fn or (lambda _p: [1.0] * self.rank))(prompt)
        assert len(mask) == self.rank
        return {owner for owner, v in zip(self.owners, mask) if v and owner is not None}

    def generate(self, prompts, **_kw):
        self.prompts.extend(prompts)
        out = []
        for prompt in prompts:
            task = self._find_task(prompt)
            ok = API_MARK in prompt or int(task.stage) in self._stages_on(prompt)
            if task.task_id in self.train_ids:
                ok = self.attempts.setdefault(task.task_id, 0) > 0
                self.attempts[task.task_id] += 1
            out.append(f"```python\n{task.reference_code if ok else task.buggy_code}\n```")
        return out

    def tune(self, task_examples, *, stage, train_rank_mask=None, frozen_rank=0, **kw):
        mask = train_rank_mask or [1.0] * self.rank
        assert mask == [0.0] * int(frozen_rank) + [1.0] * (self.rank - int(frozen_rank))
        self.tune_calls.append({
            "stage": int(stage), "task_examples": list(task_examples), "train_rank_mask": list(mask),
            "lora_b_lr_scale": kw.get("lora_b_lr_scale"),
        })
        if int(stage) in self.learns:
            self.owners[int(frozen_rank):] = [int(stage)] * (self.rank - int(frozen_rank))
        self._step += 1
        return {
            "steps": 1, "n_params": self.n_adapter_params(), "task_loss_before": 0.5,
            "task_loss_after": 0.1, "retention_loss_before": 0.2, "retention_loss_after": 0.2,
            "loss_history": [], "seconds": 0.01, "peak_vram_gb": 0.0,
        }


class RouteLoraBackbone(_Recorder, _RouteLora):
    pass


class SlotBackbone(_Recorder, CartridgeFakeBackbone):
    """The cartridge stand-in of tests/test_cartridge_driver.py: it raises on a
    row with two slots."""

    def __init__(self):
        self.calls: list[Call] = []
        super().__init__(TASKS, TRAIN_IDS)


# ---------------------------------------------------------------------------
# driver.main() on a fake backbone
# ---------------------------------------------------------------------------
def _drive(driver, out: Path, bb, *argv) -> SimpleNamespace:
    """One run.  ``error``: the parity error that ended it, else None;
    ``margins`` / ``probes``: the fixed masks (and tasks) of the member-margin
    and HumanEval measurements."""
    margins: list[tuple] = []
    probes: list = []
    counter = itertools.count()

    def fake_margins(backbone, tasks):
        margins.append((backbone._fixed, [(t.task_id, bool(t.api_excerpt)) for t in tasks]))
        return {"positions": [{"n": len(margins)}], "by_task": {}}

    def fake_probe(backbone, problems, args):
        probes.append(backbone._fixed)
        rows = [{"task_id": p.task_id, "passed": True, "error": ""} for p in problems]
        return {"passed": len(rows), "total": len(rows), "pass_rate": 1.0, "canonical_nll": 0.5, "rows": rows}

    error = None
    text = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(text):
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(driver, "RealPytestVerifier", RefVerifier)
        mp.setattr(driver, "evaluate_retention", _fake_retention)
        mp.setattr(driver, "_measure_coding_probe", fake_probe)
        mp.setattr(driver, "member_margins", fake_margins, raising=False)
        # Episode ids carry wall-clock time and a uuid: make them repeatable.
        mp.setattr(driver, "new_episode_id", lambda task_id: f"{task_id}-{next(counter)}")
        for cls in (driver.HybridLlmBackbone, driver.KvCartridgeBackbone):
            mp.setattr(cls, "load", staticmethod(lambda *a: bb))
        mp.setattr("sys.argv", [str(a) for a in ("repo_api_experiment.py", "--out", out, *argv)])
        try:
            driver.main()
        except driver.StreamParityError as exc:
            error = exc
    return SimpleNamespace(
        driver=driver, bb=bb, out=out, saved=json.loads(out.read_text()), printed=text.getvalue(),
        error=error, margins=margins, probes=probes,
    )


def _base_flags(he: Path) -> list:
    return [
        "--model-id", MODEL, "--repetition-penalty", "1.0", "--stage-isolation", "route", "--extended-dev",
        "--doc-guard", "--coding-probe", "2", "--coding-probe-audit", "2", "--coding-probe-path", he,
        "--bootstrap-samples", "200", "--max-new-tokens", "64", "--verifier-hash-seeds", "0",
    ]


TRAIN = [
    "--tune-steps", "16", "--tune-attempts", "1", "--doc-guard-log-all", "--log-gate-rows",
    "--log-candidate-locked", "--normalize-feedback",
]
CARTRIDGE = [
    "--mechanism", "kv_cartridge", "--isolation-rank", "1", "--adapter-rank", "1",
    "--no-isolation-lr-compensation",
]
STAGE_C_FLAGS = ["--stage-c", "--doc-guard-c"]
SUPERSEDE = ["--supersede", "2:0", "--supersede-serve", "base,new"]


def _summary(run) -> Path:
    return run.out.parent / "summary.json"


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage_c")
    he = _he_file(root / "he" / "HumanEval.jsonl.gz")
    return SimpleNamespace(root=root, driver=_load_driver(), base=_base_flags(he))


def _go(lab, name, bb, *argv):
    return _drive(lab.driver, lab.root / name / "summary.json", bb, *lab.base, *argv)


@pytest.fixture(scope="module")
def frozen_c(lab):
    return _go(lab, "frozen_c", RouteLoraBackbone(), "--frozen-only", *STAGE_C_FLAGS)


@pytest.fixture(scope="module")
def lora_ab(lab):
    return _go(lab, "lora_ab", RouteLoraBackbone(), *TRAIN)


@pytest.fixture(scope="module")
def slots_ab(lab, lora_ab):
    return _go(lab, "slots_ab", SlotBackbone(), *TRAIN, *CARTRIDGE, "--stream-from", _summary(lora_ab))


def _continue_flags(source, frozen_c) -> list:
    return [
        *TRAIN, *STAGE_C_FLAGS, "--init-state", source.out.parent, "--start-stage", "2",
        "--stage-c-parity-source", _summary(frozen_c), "--stage-c-views", "--forced-audit-stages", "2",
    ]


BLOCK_LR = ["--isolation-lr-reference", "block"]


@pytest.fixture(scope="module")
def lora_c(lab, lora_ab, frozen_c):
    return _go(
        lab, "lora_c", RouteLoraBackbone(), *_continue_flags(lora_ab, frozen_c), *BLOCK_LR, *SUPERSEDE
    )


@pytest.fixture(scope="module")
def slots_c(lab, slots_ab, frozen_c, lora_c):
    return _go(
        lab, "slots_c", SlotBackbone(), *_continue_flags(slots_ab, frozen_c), *CARTRIDGE, *SUPERSEDE,
        "--stream-from", _summary(lora_c), "--stream-parity",
    )


def _canonical_calls() -> dict[str, list]:
    """The held-out generate calls as the plan lists them, by name."""
    guard = (
        tasks_for_stages(SUITE["dev"], [0]) + make_repo_api_extra_dev()[0]
        + tasks_for_stages(SUITE["probation"], [0])
        + tasks_for_stages(SUITE["dev"], [1]) + tasks_for_stages(SUITE["probation"], [1])
    )
    calls = {"ab0_gate": guard, "ab0_locked": SUITE["locked"]}
    calls |= {k.replace("0", "100"): [with_api_context(t) for t in ts] for k, ts in calls.items()}
    for context in (0, 100):
        stage_c = canonical_c_calls(context)
        calls |= {f"c{context}_gate": stage_c["guard"], f"c{context}_locked": stage_c["locked"]}
    return calls


CALLS = _canonical_calls()
C_CALLS = ("c0_gate", "c0_locked", "c100_gate", "c100_locked")
AB_CALLS = ("ab0_gate", "ab0_locked", "ab100_gate", "ab100_locked")
FROZEN_BLOCK = [
    "ab0_locked", "c0_locked", "ab100_locked", "c100_locked", "ab100_gate", "ab0_gate", "c100_gate", "c0_gate",
]


def _names(run) -> list[str]:
    """Every generate call of a run by name: a canonical call, ``dev`` or
    ``probation`` (the runner's gates), ``stream <stage>`` or ``?``."""
    by_prompts = {
        tuple(build_repo_api_prompt(run.bb, t) for t in tasks): name for name, tasks in CALLS.items()
    }
    probation = {t.task_id for part in (SUITE, SUITE_C) for t in part["probation"]}
    dev = {t.task_id for ts in CALLS.values() for t in ts} - probation - {
        t.task_id for part in (SUITE, SUITE_C) for t in part["locked"]
    }
    names = []
    for call in run.bb.calls:
        tasks = [run.bb._find_task(p) for p in call.prompts]
        ids = {t.task_id for t in tasks}
        name = by_prompts.get(call.prompts)
        if name is None and ids <= TRAIN_IDS:
            name = f"stream {tasks[0].stage}"
        elif name is None:
            name = "dev" if ids <= dev else "probation" if ids <= probation else "?"
        names.append(name)
    return names


def _attempt(run) -> dict:
    (cycle,) = run.saved["nme"]["stage_history"][-1]["sleep_cycles"]
    (attempt,) = cycle["tune_attempts"]
    return attempt


# ---------------------------------------------------------------------------
# Off: the previous driver, call for call
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["lora", "slots"])
def test_without_stage_c_a_run_is_the_previous_drivers(
    lab, lora_ab, slots_ab, tmp_path, monkeypatch, arm
) -> None:
    """A routed run with both guards, all candidate logs and the forced-block
    audit: the same generate, tune and probe calls and the same summary, key
    for key, as the driver before the stage-C flags."""
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{HEAD_COMMIT}:scripts/repo_api_experiment.py"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"cannot read the {HEAD_COMMIT} driver: {proc.stderr}")
    path = tmp_path / HEAD_COMMIT / "scripts" / "repo_api_experiment.py"
    path.parent.mkdir(parents=True)
    path.write_text(proc.stdout)
    # A driver puts its own directories first on sys.path: undo that after the
    # test, or later tests would import the old scripts.
    monkeypatch.setattr(sys, "path", list(sys.path))
    driver = _load_module(path, f"repo_api_experiment_{HEAD_COMMIT}")
    new, bb, extra = (
        (lora_ab, RouteLoraBackbone(), []) if arm == "lora"
        else (slots_ab, SlotBackbone(), [*CARTRIDGE, "--stream-from", _summary(lora_ab)])
    )
    old = _drive(driver, tmp_path / "old" / "summary.json", bb, *lab.base, *TRAIN, *extra)
    assert new.error is None and old.error is None
    assert new.bb.calls and new.bb.calls == old.bb.calls
    assert len(new.bb.tune_calls) == 2 and new.bb.tune_calls == old.bb.tune_calls
    assert new.probes == old.probes

    def saved(run):
        return _scrub(json.loads(json.dumps(run.saved).replace(str(run.out.parent), "OUT")))

    assert saved(new) == saved(old), _diff_paths(saved(new), saved(old))
    assert list(new.saved) == list(old.saved) and list(new.saved["nme"]) == list(old.saved["nme"])


# ---------------------------------------------------------------------------
# On: stage C's tasks are calls of their own
# ---------------------------------------------------------------------------
def test_frozen_only_run_adds_the_stage_c_calls_and_changes_no_other(lab, frozen_c) -> None:
    plain = _go(lab, "frozen_ab", RouteLoraBackbone(), "--frozen-only")
    names = _names(frozen_c)
    assert names == FROZEN_BLOCK
    assert [c for c, name in zip(frozen_c.bb.calls, names) if name not in C_CALLS] == plain.bb.calls
    # Every key of the plain run is there with the same value, stage C apart.
    got, want = _scrub(frozen_c.saved), _scrub(plain.saved)
    assert set(got) - set(want) == {"doc_guard_c"}
    assert set(got["config"]) - set(want["config"]) == {
        "isolation_lr_reference", "stage_c", "doc_guard_c", "doc_guard_c_config", "stage_c_parity_source",
        "init_state", "stage_c_views", "supersede", "supersede_serve",
    }
    assert got["config"] | want["config"] == got["config"] | {
        "extended_dev_task_ids": want["config"]["extended_dev_task_ids"]
    }
    assert got["doc_guard"] == want["doc_guard"] and got["coding_probe"] == want["coding_probe"]
    assert got["base_retention"] == want["base_retention"]
    for key in ("frozen_locked", "frozen_locked_api100"):
        assert [r for r in got[key]["rows"] if r["stage"] != STAGE_C] == want[key]["rows"]
        assert [r["task_id"] for r in got[key]["rows"][6:]] == [t.task_id for t in SUITE_C["locked"]]


def test_stage_c_fingerprint_and_frozen_guard(frozen_c) -> None:
    info = frozen_c.saved["suite"]["stage_c"]
    source = ROOT / "nme" / "episode_records.py"
    assert info["api_source"] == "nme/episode_records.py"
    assert info["api_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert info["api_excerpt_sha256"] == hashlib.sha256(api_excerpt(STAGE_C).encode()).hexdigest()
    assert (info["stage"], info["family"], info["locked_hidden_checks"]) == (2, "episode_records", 12)
    assert {k: len(v) for k, v in info["task_ids"].items()} == {
        "train": 4, "dev": 2, "probation": 1, "locked": 3, "extra_dev": 4,
    }
    assert len(info["tasks_sha256"]) == 64
    guard = frozen_c.saved["doc_guard_c"]
    ids = [t.task_id for t in CALLS["c100_gate"]]
    assert guard["config"] == frozen_c.saved["config"]["doc_guard_c_config"] == {
        "task_ids": ids, "n_checks": 28, "reference": "frozen", "tolerance_checks": 2, "tolerance": 2 / 28,
        "context": "full stage-C API source in the prompt, no visible tests",
    }
    assert (guard["frozen"]["api100"]["passed"], guard["frozen"]["api0"]["passed"]) == (28, 0)
    for key in ("api0", "api100"):
        assert [r["task_id"] for r in guard["frozen"][key]["rows"]] == ids


def test_the_frozen_console_lines_hold_no_stage_c_locked_result(frozen_c) -> None:
    lines = [ln for ln in frozen_c.printed.splitlines() if "locked" in ln and ln.startswith("frozen")]
    assert len(lines) == 4 and all("(stages A, B)" in ln for ln in lines)
    assert [ln.split()[-1] for ln in lines if "API in prompt" in ln] == ["(24/24)"] * 2
    assert "/36)" not in frozen_c.printed
    assert frozen_c.saved["frozen_locked_api100"]["summary"]["total_checks"] == 36


def test_every_producer_repeats_the_canonical_stage_c_batches(frozen_c, lora_c, slots_c) -> None:
    """Batch composition moves greedy answers: every held-out stage-C prompt has
    the padding partner it has in the canonical calls, whoever asks."""
    names = _names(lora_c)
    gates = ["dev", "ab0_locked", "c0_locked", "ab100_gate", "c100_gate", "probation"]
    end = ["ab0_locked", "c0_locked", "ab100_locked", "c100_locked", "ab100_gate", "c100_gate", "c0_gate"]
    views = ["ab0_gate", *C_CALLS, *C_CALLS, *AB_CALLS, *C_CALLS]
    expected = [
        *FROZEN_BLOCK, "ab0_locked", "ab100_locked", "stream 2", "stream 2", "dev", "probation",
        *gates, *end, *views,
    ]
    assert names[:len(expected)] == expected
    # The cartridge's stream is pinned, and it has no A+C view.
    assert _names(slots_c)[:len(expected) - 6] == [n for n in expected if n != "stream 2"][:-4]
    for run in (frozen_c, lora_c, slots_c):
        prompts = {name: [build_repo_api_prompt(run.bb, t) for t in CALLS[name]] for name in C_CALLS}
        canonical = {b for ps in prompts.values() for b in Call(tuple(ps), None, 2).batches()}
        held_out = {p for ps in prompts.values() for p in ps}
        assert "?" not in _names(run)
        for call in run.bb.calls:
            assert all(b in canonical for b in call.batches() if held_out & set(b))


def test_a_run_from_scratch_leaves_stages_a_and_b_alone_and_retrieves_nothing_for_c(lab, lora_ab) -> None:
    run = _go(lab, "full", RouteLoraBackbone(), *TRAIN, *STAGE_C_FLAGS, *BLOCK_LR)
    names = _names(run)
    before_c = names.index("stream 2")
    ab = [c for c, name in zip(run.bb.calls[:before_c], names) if name not in C_CALLS]
    # The A+B run's calls up to its final doc guard, which it makes last.
    assert ab == lora_ab.bb.calls[:-1]
    assert run.bb.tune_calls[:2] == lora_ab.bb.tune_calls
    history = run.saved["nme"]["stage_history"]
    assert [st["retrieval_used_from_stage"] for st in history] == [[], [0], []]
    first = run.bb.calls[before_c].prompts
    assert list(first) == [build_repo_api_prompt(run.bb, t) for t in SUITE_C["train"]]
    wake_b = run.bb.calls[names.index("stream 1")].prompts[0]
    assert wake_b != build_repo_api_prompt(run.bb, tasks_for_stages(SUITE["train"], [1])[0])
    assert history[2]["family"] == "episode_records" and history[2]["active_after"] == "v3"
    assert run.saved["nme"]["summary"]["passed_checks"] == 36 and "init" not in run.saved["nme"]


def test_answers_with_an_old_name_are_not_trained_on(lab, lora_ab, frozen_c) -> None:
    bb = RouteLoraBackbone()
    bb.stale = tuple(t.task_id for t in SUITE_C["train"][:3])
    run = _go(lab, "stale", bb, *_continue_flags(lora_ab, frozen_c), *BLOCK_LR)
    solve = run.saved["nme"]["stage_history"][0]["stream_solve"]
    report = solve["pair_filter"]
    assert solve["n_visible_verified"] == report["n_visible_verified"] == 4
    assert (report["n_old_hits"], report["n_pairs"]) == (3, 1)
    assert [d["task_id"] for d in report["dropped"]] == list(bb.stale)
    assert all("return ep.verified" in d["code"] for d in report["dropped"])
    assert len(solve["records"]) == 4 and len(solve["verified_episode_ids"]) == 1
    logged = [e for e in read_episodes(run.out.parent / "sleep_episodes.jsonl") if e.stage == STAGE_C]
    assert [e.task_id for e in logged] == [SUITE_C["train"][3].task_id]
    (tune,) = run.bb.tune_calls
    assert len(tune["task_examples"]) == 1
    assert run.saved["route_check"]["n_pairs"] == 1
    assert "stream visible verified 1/4" in run.printed and "[3 more dropped: old API names]" in run.printed


# ---------------------------------------------------------------------------
# --init-state: continue from a finished A+B run
# ---------------------------------------------------------------------------
def _tree(root: Path) -> dict[str, str]:
    return {
        str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(root.rglob("*")) if f.is_file()
    }


def _copy_of(run, root: Path, edit=None) -> SimpleNamespace:
    """A copy of a finished run's out dir, with its summary changed by ``edit``."""
    out = shutil.copytree(run.out.parent, root) / "summary.json"
    if edit is not None:
        saved = json.loads(out.read_text())
        edit(saved)
        out.write_text(json.dumps(saved))
    return SimpleNamespace(out=out)


def test_init_state_copies_the_source_and_never_writes_to_it(lab, lora_ab, frozen_c, tmp_path) -> None:
    source = _copy_of(lora_ab, tmp_path / "source")
    before = _tree(source.out.parent)
    run = _go(lab, "copied", RouteLoraBackbone(), *_continue_flags(source, frozen_c), *BLOCK_LR)
    assert run.error is None and _tree(source.out.parent) == before
    init = run.saved["nme"]["init"]
    assert init["files_sha256"] == {
        k: v for k, v in before.items() if k == "sleep_episodes.jsonl" or k.startswith("idle_sleep_state/")
    }
    assert init["state"] == str(source.out.parent)
    assert (init["active"], init["rank"], init["n_source_cycles"]) == ("v2", 8, 2)
    assert (init["start_stage"], init["skipped_stages"]) == (2, [0, 1])
    assert init["router"]["stage_blocks"] == [
        {"stage": 0, "start": 0, "end": 4}, {"stage": 1, "start": 4, "end": 8},
    ]
    assert run.saved["config"]["init_state"] == str(source.out.parent)


@pytest.mark.parametrize("arm", ["lora", "slots"])
def test_a_continued_run_reproduces_its_source_and_reports_its_own_cycle(request, arm) -> None:
    run, source = (request.getfixturevalue(f"{arm}_{part}") for part in ("c", "ab"))
    saved, nme = run.saved, run.saved["nme"]
    assert run.error is None
    parity = saved["init_parity"]
    assert parity["source"] == str(source.out.parent) and parity["n_mismatches"] == 0
    assert _statuses([r for r in parity["checks"] if r["where"] == "init state"]) == {
        "nme.routing.router.fingerprint": "match",
        "nme.rows[task_id, code]": "match",
        "nme.locked_api100.rows[task_id, code]": "match",
    }
    frozen = _statuses([r for r in parity["checks"] if r["where"] == "frozen"])
    stage_c = {k for k in frozen if k.startswith("doc_guard_c.") or "stage C" in k}
    assert len(stage_c) == 4 and {frozen[k] for k in stage_c} == {"absent_in_source"}
    assert {v for k, v in frozen.items() if k not in stage_c} == {"match"}
    # The copied state has learned both skipped stages.
    assert sorted(nme["stage_rows"]) == ["0", "1", "2"]
    init = nme["init"]
    assert nme["stage_rows"]["0"] == nme["stage_rows"]["1"] == init["locked_before"]["rows"]
    assert [r["code"] for r in init["locked_before"]["rows"]] == [r["code"] for r in source.saved["nme"]["rows"]]
    assert [len(init[k]["rows"]) for k in ("locked_before", "locked_api100_before")] == [6, 6]
    assert len(nme["stage_rows"]["2"]) == 9
    # The copied history holds the source's two cycles: they are not this run's.
    assert [r["stage"] for r in nme["sleep_history"]] == [2]
    assert (nme["tune_attempts"], nme["promotions"], nme["promotion_attempts"]) == (1, 1, 1)
    assert [st["stage"] for st in nme["stage_history"]] == [2]
    assert nme["final_active_adapter"] == "v3" and nme["summary"]["passed_checks"] == 36


def test_a_lora_block_of_stage_c_trains_alone_at_the_block_learning_rate(lora_ab, lora_c) -> None:
    (tune,) = lora_c.bb.tune_calls
    assert tune["stage"] == 2 and tune["train_rank_mask"] == [0.0] * 8 + [1.0] * 4
    assert tune["lora_b_lr_scale"] == 12 / 4  # pregrow would give 12 / 8
    assert _attempt(lora_c)["isolation"]["effective_step_vs_fresh_block"] == 1.0
    assert lora_c.saved["config"]["isolation_lr_reference"] == "block"
    assert lora_c.saved["nme"]["init"]["router"]["fingerprint"] != lora_c.saved["route_check"]["router"]["fingerprint"]
    assert "isolation_lr_reference" not in lora_ab.saved["config"]


def test_a_cartridge_run_holds_three_slots_and_reproduces_its_stream_source(lora_c, slots_c) -> None:
    nme = slots_c.saved["nme"]
    assert [(s["stage"], s["start"], s["end"]) for s in nme["stage_history"][0]["slot_stages"]] == [
        (0, 0, 1), (1, 1, 2), (2, 2, 3),
    ]
    assert [s["stage"] for s in nme["final_slots"]] == [0, 1, 2]
    solve = nme["stage_history"][0]["stream_solve"]
    assert solve["pinned_from"] == str(_summary(lora_c)) and solve["pair_filter"]["n_pairs"] == 4
    parity = slots_c.saved["stream_parity"]
    assert parity["n_mismatches"] == 0 and {r["status"] for r in parity["checks"]} == {"match"}
    assert [r["where"] for r in parity["checks"]] == ["frozen"] * 11 + [
        "stage 2 practice", "stage 2 router", "stage 2 router",
    ]


def _first_code(rows) -> None:
    rows[0]["code"] += "\n# changed"


@pytest.mark.parametrize(
    "edit, where, check",
    [
        (lambda s: _first_code(s["frozen_locked"]["rows"]), "frozen", "frozen_locked.rows[task_id, code]"),
        (lambda s: _first_code(s["frozen_locked_api100"]["rows"]), "frozen",
         "frozen_locked_api100.rows[task_id, code]"),
        (lambda s: s["nme"]["routing"]["router"].update(fingerprint="0" * 16), "init state",
         "nme.routing.router.fingerprint"),
        (lambda s: _first_code(s["nme"]["rows"]), "init state", "nme.rows[task_id, code]"),
        (lambda s: _first_code(s["nme"]["locked_api100"]["rows"]), "init state",
         "nme.locked_api100.rows[task_id, code]"),
    ],
    ids=["frozen-block", "frozen-with-api", "router", "locked", "locked-with-api"],
)
def test_a_copied_state_that_differs_from_its_summary_stops_the_run(
    lab, lora_ab, frozen_c, tmp_path, edit, where, check
) -> None:
    source = _copy_of(lora_ab, tmp_path / "source", edit)
    run = _drive(
        lab.driver, tmp_path / "out" / "summary.json", RouteLoraBackbone(),
        *lab.base, *_continue_flags(source, frozen_c), *BLOCK_LR,
    )
    assert "--init-state" in str(run.error) and f"at {where}" in str(run.error)
    parity = run.saved["init_parity"]
    assert parity["failed_at"] == where and parity["n_mismatches"] == 1
    assert [r["check"] for r in parity["checks"] if r["status"] == "mismatch"] == [check]
    # Stopped before stage C: nothing was solved or tuned.
    assert "stream 2" not in _names(run) and run.bb.tune_calls == []
    assert "stage_history" not in run.saved.get("nme", {})


def test_a_copied_adapter_that_is_not_the_summarys_stops_the_run(lab, lora_ab, frozen_c, tmp_path) -> None:
    source = _copy_of(lora_ab, tmp_path / "source")
    adapters = source.out.parent / "idle_sleep_state" / "adapters"
    owners, step, name = json.loads((adapters / "v2.pt").read_text())
    (adapters / "v2.pt").write_text(json.dumps([[None] * 4 + owners[4:], step, name]))
    run = _drive(
        lab.driver, tmp_path / "out" / "summary.json", RouteLoraBackbone(),
        *lab.base, *_continue_flags(source, frozen_c), *BLOCK_LR,
    )
    assert run.saved["init_parity"]["failed_at"] == "init state"
    bad = [r for r in run.saved["init_parity"]["checks"] if r["status"] == "mismatch"]
    assert [r["check"] for r in bad] == ["nme.rows[task_id, code]"]


# ---------------------------------------------------------------------------
# --stage-c-parity-source
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "edit, check",
    [
        (lambda s: _first_code(s["doc_guard_c"]["frozen"]["api0"]["rows"]),
         "doc_guard_c.frozen.api0.rows[task_id, code]"),
        (lambda s: _first_code(s["doc_guard_c"]["frozen"]["api100"]["rows"]),
         "doc_guard_c.frozen.api100.rows[task_id, code]"),
        (lambda s: _first_code(s["frozen_locked"]["rows"][6:]), "frozen_locked.rows[stage C: task_id, code]"),
        (lambda s: _first_code(s["frozen_locked_api100"]["rows"][6:]),
         "frozen_locked_api100.rows[stage C: task_id, code]"),
    ],
    ids=["guard", "guard-with-api", "locked", "locked-with-api"],
)
def test_a_frozen_stage_c_answer_that_differs_stops_the_run(
    lab, lora_ab, frozen_c, lora_c, tmp_path, edit, check
) -> None:
    parity = lora_c.saved["stage_c_parity"]
    assert parity["source"] == str(_summary(frozen_c)) and parity["n_mismatches"] == 0
    assert [r["status"] for r in parity["checks"]] == ["match"] * 4
    source = _copy_of(frozen_c, tmp_path / "source", edit)
    run = _drive(
        lab.driver, tmp_path / "out" / "summary.json", RouteLoraBackbone(),
        *lab.base, *_continue_flags(lora_ab, source), *BLOCK_LR,
    )
    assert "--stage-c-parity-source" in str(run.error)
    parity = run.saved["stage_c_parity"]
    assert parity["failed_at"] == "frozen"
    assert [r["check"] for r in parity["checks"] if r["status"] == "mismatch"] == [check]
    assert _names(run) == FROZEN_BLOCK and "nme" not in run.saved


# ---------------------------------------------------------------------------
# The route check before the stage-C sleep cycle
# ---------------------------------------------------------------------------
def test_route_check_covers_every_canonical_call_and_does_not_halt_on_the_probes(lora_c) -> None:
    check = lora_c.saved["route_check"]
    assert check["own_stage"] == {name: [len(ts), len(ts)] for name, ts in CALLS.items()}
    assert check["misrouted"] == [] and not check["halted"] and check["n_pairs"] == 4
    assert "reading" not in check and set(check["router"]["stage_blocks"][0]) >= {"stage", "start", "end"}
    # The fake HumanEval prompts do not route to the base: recorded only.
    assert check["probes"]["humaneval_gate"] == {"1": 2}
    assert check["router"]["fingerprint"] == _attempt_router(lora_c)


def _attempt_router(run) -> str:
    return run.saved["nme"]["stage_history"][0]["sleep_cycles"][0]["router"]["fingerprint"]


@pytest.mark.parametrize(
    "call, index",
    [("ab0_gate", 0), ("ab100_gate", 8), ("c0_gate", 6), ("c100_locked", 1)],
    ids=["stage-a", "stage-b-with-api", "stage-c", "stage-c-with-api"],
)
def test_a_misrouted_prompt_halts_the_run_before_the_sleep_cycle(
    lab, lora_ab, frozen_c, tmp_path, call, index
) -> None:
    task = CALLS[call][index]
    prompt = build_repo_api_prompt(RouteLoraBackbone(), task)
    real = adapter_routing.LexicalStageRouter.route
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            adapter_routing.LexicalStageRouter, "route",
            lambda self, text: "general" if text == prompt else real(self, text),
        )
        run = _drive(
            lab.driver, tmp_path / "out" / "summary.json", RouteLoraBackbone(),
            *lab.base, *_continue_flags(lora_ab, frozen_c), *BLOCK_LR, *SUPERSEDE,
        )
    # A normal end: main() returned and the summary is complete up to here.
    assert run.error is None and "HALTED before the stage-C sleep cycle: 1 held-out prompt(s)" in run.printed
    check = run.saved["route_check"]
    assert check["halted"] and check["n_pairs"] == 4 and check["reading"] == "inconclusive (routing)"
    assert check["misrouted"] == [
        {"call": call, "task_id": task.task_id, "stage": int(task.stage), "routed_to": "general"}
    ]
    assert check["own_stage"][call] == [len(CALLS[call]) - 1, len(CALLS[call])]
    assert run.saved["elapsed_seconds"] > 0
    nme = run.saved["nme"]
    (entry,) = nme["stage_history"]
    assert entry["stage"] == 2 and entry["sleep_cycles"] == [] and "locked" not in entry
    assert entry["stream_solve"]["pair_filter"]["n_pairs"] == 4
    assert nme["active"]["active"] == "v2" and nme["sleep_history"] == []
    assert not {"rows", "stage_c_views", "supersede"} & set(nme) and "comparisons" not in run.saved
    assert run.bb.tune_calls == [] and _names(run)[-1] == "stream 2"


# ---------------------------------------------------------------------------
# --doc-guard-c gates; the state without a stage-C block
# ---------------------------------------------------------------------------
class MisreadingBackbone(RouteLoraBackbone):
    """A stage-C block makes stage-C prompts with the API source fail."""

    def generate(self, prompts, **kw):
        out = super().generate(prompts, **kw)
        for i, prompt in enumerate(prompts):
            task = self._find_task(prompt)
            if API_MARK in prompt and task.task_id not in TRAIN_IDS and task.stage in self._stages_on(prompt) & {2}:
                out[i] = f"```python\n{task.buggy_code}\n```"
        return out


def test_a_candidate_that_misreads_the_new_api_is_not_promoted(lab, lora_ab, lora_c, frozen_c) -> None:
    ok = _attempt(lora_c)["doc_guard"]
    part = ok["parts"]["stage_c"]
    assert ok["accepted"] and ok["main"]["accepted"] and part["accepted"] and part["gated"]
    assert (part["reference_passed"], part["candidate_passed"], part["candidate_total"]) == (28, 28, 28)
    assert part["stats"]["tolerance"] == 2 / 28
    assert [r["task_id"] for r in part["candidate_rows"]] == [t.task_id for t in CALLS["c100_gate"]]

    run = _go(
        lab, "misreads", MisreadingBackbone(), *_continue_flags(lora_ab, frozen_c), *BLOCK_LR, *SUPERSEDE
    )
    attempt = _attempt(run)
    assert attempt["edit_gate"]["accepted"] and attempt["promotion"]["accepted"]
    assert attempt["status"] == "promotion_rollback" and attempt["reason"] == "stage_c:doc_guard_drop>0.071"
    assert attempt["doc_guard"]["main"]["accepted"]
    nme = run.saved["nme"]
    assert nme["final_active_adapter"] == "v2" and nme["promotion_rollbacks"] == 1
    assert nme["doc_guard_c_final"]["api100"]["passed"] == 28 and nme["doc_guard_c_final"]["api0"]["passed"] == 0
    # Stage C has no block: forcing it on is the frozen model, and there is
    # nothing stage A could be superseded by.
    views = nme["stage_c_views"]["views"]
    assert views["forced_c"]["zero_mask"] and views["forced_c"]["mask"] == [0.0] * 8
    assert {c["copied_from"] for c in views["forced_c"]["calls"].values()} == {
        "doc_guard.frozen.api0.rows", "frozen_locked.rows", "doc_guard.frozen.api100.rows",
        "frozen_locked_api100.rows",
    }
    assert views["forced_ac"] == {
        "stages": [0, 2], "skipped": True, "reason": "stages [0, 2] do not all have a block",
    }
    assert {r["reason"] for r in nme["supersede"]["records"].values()} == {"new_stage_not_promoted"}


def test_the_final_stage_c_guard_is_scored_with_and_without_the_api(lora_c) -> None:
    final = lora_c.saved["nme"]["doc_guard_c_final"]
    assert final["adapter"] == "v3"
    for key, call in (("api100", "c100_gate"), ("api0", "c0_gate")):
        assert (final[key]["passed"], final[key]["total"]) == (28, 28)
        assert [r["task_id"] for r in final[key]["rows"]] == [t.task_id for t in CALLS[call]]


# ---------------------------------------------------------------------------
# --stage-c-views and --forced-audit-stages
# ---------------------------------------------------------------------------
def _mask(rank: int, *spans) -> list[float]:
    return [float(any(a <= i < b for a, b in spans)) for i in range(rank)]


@pytest.mark.parametrize("arm, width", [("lora", 4), ("slots", 1)])
def test_views_force_each_stages_block_on(request, arm, width) -> None:
    run = request.getfixturevalue(f"{arm}_c")
    record = run.saved["nme"]["stage_c_views"]
    rank, (a, b, c) = 3 * width, ((i * width, (i + 1) * width) for i in range(3))
    assert record["rank"] == rank
    assert [(x["stage"], x["start"], x["end"]) for x in record["stage_blocks"]] == [
        (0, *a), (1, *b), (2, *c),
    ]
    views = record["views"]
    masks = {
        "deployed": None, "frozen": _mask(rank), "forced_a": _mask(rank, a), "forced_b": _mask(rank, b),
        "forced_c": _mask(rank, c), "forced_ac": _mask(rank, a, c), "retire": _mask(rank),
    }
    if arm == "slots":  # one slot per row
        assert views.pop("forced_ac") == {
            "stages": [0, 2], "skipped": True, "reason": run.driver._ALL_BLOCKS_SKIP_REASON,
        }
        masks.pop("forced_ac")
    assert {k: v["mask"] for k, v in views.items()} == masks
    assert {k for k, v in views.items() if v["zero_mask"]} == {"frozen", "retire"}
    calls = {
        "deployed": C_CALLS + AB_CALLS, "frozen": C_CALLS + AB_CALLS, "forced_a": C_CALLS, "forced_b": C_CALLS,
        "forced_c": AB_CALLS, "forced_ac": C_CALLS, "retire": AB_CALLS,
    }
    assert {k: set(v["calls"]) for k, v in views.items()} == {k: set(calls[k]) for k in masks}
    # What each generated cell was generated under: the view's mask, on the
    # canonical call, and never the zero mask.
    forced = [(name, c.mask) for name, c in zip(_names(run), run.bb.calls) if c.mask is not None]
    assert forced == [
        (name, tuple(masks[view])) for view in ("forced_a", "forced_b", "forced_c", "forced_ac") if view in masks
        for name in calls[view]
    ]
    # The block answers its own stage's prompts only; with the API all are read.
    cells = {(k, n): (x["passed"], x["total"]) for k, v in views.items() for n, x in v["calls"].items()}
    assert cells["deployed", "c0_gate"] == (28, 28) and cells["forced_a", "c0_gate"] == (0, 28)
    assert cells["deployed", "ab0_gate"] == (40, 40) and cells["forced_c", "ab0_gate"] == (0, 40)
    assert cells["forced_c", "ab100_gate"] == (40, 40)


def test_view_cells_that_are_copied_name_their_rows(lab, lora_c) -> None:
    saved, views = lora_c.saved, lora_c.saved["nme"]["stage_c_views"]["views"]
    copied = {
        view: {n: c["copied_from"] for n, c in views[view]["calls"].items() if "copied_from" in c}
        for view in views
    }
    assert copied["frozen"] == lab.driver._FROZEN_CALL_ROWS and set(copied["frozen"]) == set(CALLS)
    # The final evaluation lacks one call: the views generate it.
    assert copied["deployed"] == lab.driver._FINAL_CALL_ROWS
    assert set(CALLS) - set(copied["deployed"]) == {"ab0_gate"}
    assert all(copied[v] == {} for v in ("forced_a", "forced_b", "forced_c", "forced_ac"))
    assert copied["retire"] == {n: lab.driver._FROZEN_CALL_ROWS[n] for n in AB_CALLS}
    for view in ("frozen", "deployed", "retire"):
        for name, path in copied[view].items():
            ids = [t.task_id for t in CALLS[name] if view != "retire" or t.stage == 0]
            rows = [r for r in lab.driver._dig(saved, *path.split(".")) if r["task_id"] in ids]
            cell = views[view]["calls"][name]
            assert [r["task_id"] for r in rows] == ids
            assert cell["rows"] == [{k: r[k] for k in cell["rows"][0]} for r in rows]
            assert {"task_id", "code", "tests_passed", "tests_total"} <= set(cell["rows"][0])
            assert cell["total"] == 4 * len(ids) and set(cell["task_checks"]) == set(ids)
    # Only the rows of exactly that call are copied.
    with pytest.raises(RuntimeError, match="does not hold the rows of one call"):
        lab.driver._recorded_call(saved, "frozen_locked.rows", CALLS["c0_gate"])
    with pytest.raises(RuntimeError, match="does not hold the rows of one call"):
        lab.driver._recorded_call(saved, "frozen_locked.rows", CALLS["c0_locked"][::-1])


def test_member_margins_are_scored_under_four_views(lora_c) -> None:
    views = lora_c.saved["nme"]["stage_c_views"]["views"]
    assert {v for v in views if "member_margins" in views[v]} == {"deployed", "frozen", "forced_a", "forced_b"}
    ids = [t.task_id for t in CALLS["c0_gate"] + CALLS["c0_locked"]]
    assert lora_c.margins == [
        (views[view]["mask"], [(i, api) for i in ids])
        for view in ("deployed", "frozen", "forced_a", "forced_b") for api in (False, True)
    ]
    assert views["frozen"]["member_margins"] == {
        "api0": {"positions": [{"n": 3}], "by_task": {}}, "api100": {"positions": [{"n": 4}], "by_task": {}},
    }


def test_a_stage_without_a_block_is_never_generated_under_a_zero_mask(lab, frozen_c) -> None:
    """The seed whose A+B run promoted nothing: stage C's block is the first."""
    source = _go(lab, "lora_none", RouteLoraBackbone(learns=()), *TRAIN)
    assert source.saved["nme"]["final_active_adapter"] == "v0"
    run = _go(lab, "first_block", RouteLoraBackbone(learns=(2,)), *_continue_flags(source, frozen_c), *BLOCK_LR)
    nme = run.saved["nme"]
    assert run.error is None and nme["init"]["active"] == "v0" and nme["init"]["rank"] == 4
    assert nme["final_active_adapter"] == "v1" and nme["init"]["router"]["stage_blocks"] == []
    record = nme["stage_c_views"]
    assert [(b["stage"], b["start"], b["end"]) for b in record["stage_blocks"]] == [(2, 0, 4)]
    for view in ("forced_a", "forced_b"):
        entry = record["views"][view]
        assert entry["zero_mask"] and entry["mask"] == [0.0] * 4
        assert {n: c["copied_from"] for n, c in entry["calls"].items()} == {
            n: lab.driver._FROZEN_CALL_ROWS[n] for n in C_CALLS
        }
        assert entry["member_margins"] == record["views"]["frozen"]["member_margins"] | {"copied_from": "frozen"}
    assert not record["views"]["forced_c"]["zero_mask"]
    assert record["views"]["forced_ac"]["reason"] == "stages [0, 2] do not all have a block"
    assert {c.mask for c in run.bb.calls} == {None, (1.0,) * 4}
    assert [mask for mask, _tasks in run.margins] == [None, None, [0.0] * 4, [0.0] * 4]


def test_forced_audit_stages_limits_the_block_audit(lora_ab, lora_c) -> None:
    assert set(lora_ab.saved["nme"]["coding_probe"]["audit_blocks_forced_on"]) == {
        "stage_0", "stage_1", "all_blocks",
    }
    assert list(lora_c.saved["nme"]["coding_probe"]["audit_blocks_forced_on"]) == ["stage_2"]
    assert [m for m in lora_c.probes if m is not None] == [_mask(12, (8, 12))]
    assert lora_c.saved["config"]["forced_audit_stages"] == [2]
    assert "forced_audit_stages" not in lora_ab.saved["config"]


# ---------------------------------------------------------------------------
# --supersede
# ---------------------------------------------------------------------------
def test_supersede_runs_last_and_never_reaches_stage_cs_own_gates(lab, lora_ab, frozen_c, lora_c) -> None:
    plain = _go(lab, "lora_c_plain", RouteLoraBackbone(), *_continue_flags(lora_ab, frozen_c), *BLOCK_LR)
    n = len(plain.bb.calls)
    assert lora_c.bb.calls[:n] == plain.bb.calls and lora_c.bb.tune_calls == plain.bb.tune_calls
    assert len(lora_c.bb.calls) > n
    got, want = (_scrub(r.saved["nme"]) for r in (lora_c, plain))
    paths = {"episodes_path", "state_dir"}
    assert {k: v for k, v in got.items() if k not in paths | {"supersede"}} == {
        k: v for k, v in want.items() if k not in paths
    }
    # Stage C's gate still saw stage A's dev tasks as old tasks.
    attempt = _attempt(lora_c)
    assert attempt["dev_tasks_seen"] == 14
    assert {t.task_id for t in SUITE["dev"]} <= set(attempt["dev_task_checks"])
    assert attempt["edit_gate"]["stats"]["previous_stages"]["n_tasks"] == 8
    state = lora_c.out.parent / "idle_sleep_state"
    assert json.loads((state / "active.json").read_text())["active"] == "v3"
    assert sorted(f.name for f in state.iterdir()) == sorted(
        f.name for f in (plain.out.parent / "idle_sleep_state").iterdir()
    )


@pytest.mark.parametrize("arm", ["lora", "slots"])
def test_supersede_records_both_serve_modes_and_the_views_that_show_them(request, arm) -> None:
    nme = request.getfixturevalue(f"{arm}_c").saved["nme"]
    record = nme["supersede"]
    assert (record["new"], record["old"], list(record["records"])) == (2, 0, ["base", "new"])
    for serve, target in (("base", None), ("new", "2")):
        entry = record["records"][serve]
        assert entry["serve"] == serve and entry["serve_map"] == {"0": target}
        assert entry["status"] == "would_promote" and entry["superseded_stage"] == 0 and entry["stage"] == 2
        ids = set(entry["dev_task_ids"])
        assert not ids & {t.task_id for t in tasks_for_stages(SUITE["dev"], [0])} and len(ids) == 8
        assert set(entry["doc_guard"]["parts"]) == {"stage_c"}
    # "a": what answers stage A's prompts; "c": what that carrier does to stage C's.
    assert record["cells"] == {
        "before": {"a": "deployed", "c": "forced_a"}, "base": {"a": "retire", "c": "frozen"},
        "new": {"a": "forced_c", "c": "deployed"},
    }
    views = nme["stage_c_views"]["views"]
    for cell in record["cells"].values():
        assert set(AB_CALLS) <= set(views[cell["a"]]["calls"]) and set(C_CALLS) <= set(views[cell["c"]]["calls"])
        assert "member_margins" in views[cell["c"]]


# ---------------------------------------------------------------------------
# The command lines of the step-4 plan (section 8), with stand-in source runs
# ---------------------------------------------------------------------------
P0 = """--local-files-only --seed 0
  --model-id Qwen/Qwen2.5-Coder-7B-Instruct --repetition-penalty 1.0 --frozen-only
  --stage-c --extended-dev --stage-isolation route
  --doc-guard --doc-guard-c --doc-guard-c-tolerance-checks 2
  --coding-probe 40 --coding-probe-tolerance 0.05 --coding-probe-audit 40
  --verifier-hash-seeds 0,1,2 --out $W/v07b_c_frozen/summary.json"""
L = """--local-files-only --seed $S
  --model-id Qwen/Qwen2.5-Coder-7B-Instruct --repetition-penalty 1.0
  --init-state $W/v07b_route_seed$S --start-stage 2 --stage-c
  --stage-c-parity-source $W/v07b_c_frozen/summary.json
  --doc-guard --doc-guard-tolerance 0.05 --doc-guard-log-all
  --doc-guard-c --doc-guard-c-tolerance-checks 2
  --tune-steps 48 --tune-attempts 4 --log-gate-rows --log-candidate-locked
  --stage-isolation route --isolation-lr-reference block
  --distill-weight 1.0 --distill-positions all --general-distill 24
  --coding-probe 40 --coding-probe-tolerance 0.05 --coding-probe-audit 40
  --verifier-hash-seeds 0,1,2 --normalize-feedback --extended-dev
  --stage-c-views --forced-audit-stages 2
  --out $W/v07b_c_lora_seed$S/summary.json"""
K = """--local-files-only --seed $S
  --model-id Qwen/Qwen2.5-Coder-7B-Instruct --repetition-penalty 1.0
  --mechanism kv_cartridge --cartridge-init am --cartridge-train none
  --isolation-rank 1 --adapter-rank 1 --lr 2e-2 --no-isolation-lr-compensation
  --init-state $W/v07b_cart_am_seed$S --start-stage 2 --stage-c
  --stage-c-parity-source $W/v07b_c_frozen/summary.json
  --stream-from $W/v07b_c_lora_seed$S/summary.json --stream-parity
  --doc-guard --doc-guard-tolerance 0.05 --doc-guard-log-all
  --doc-guard-c --doc-guard-c-tolerance-checks 2
  --tune-steps 48 --tune-attempts 1 --log-gate-rows --log-candidate-locked
  --stage-isolation route --distill-weight 0 --general-distill 24
  --coding-probe 40 --coding-probe-tolerance 0.05 --coding-probe-audit 40
  --coding-probe-path data/humaneval/HumanEval.jsonl.gz
  --verifier-hash-seeds 0,1,2 --normalize-feedback --extended-dev
  --stage-c-views --forced-audit-stages 2
  --out $W/v07b_c_cart_am_seed$S/summary.json"""

# payload["config"] of the A+B runs these lines start from (the settings a
# state depends on; the LoRA runs predate the ``mechanism`` key).
ROUTE_CONFIG = {
    "model_id": MODEL, "adapter_rank": 4, "max_rank": 4, "stage_isolation": "route", "isolation_rank": 4,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "repetition_penalty": 1.0, "verifier_hash_seeds": [0, 1, 2], "extended_dev": True,
    "max_new_tokens": 512, "batch_size": 2, "practice_tasks": 8,
}
CART_CONFIG = {
    **ROUTE_CONFIG, "mechanism": "kv_cartridge", "target_modules": [], "adapter_rank": 1, "isolation_rank": 1,
    "cartridge_init": "am", "cartridge_p": 352, "cartridge_train": "none", "cartridge_max_queries": 8192,
}


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def _plan_files(root: Path, seed: int) -> Path:
    """The files the command lines of one seed read, as small as they can be."""
    rows = [{"task_id": "t", "stage": STAGE_C, "code": "x"}]
    _write(root / "v07b_c_frozen" / "summary.json", {
        "frozen_locked": {"rows": rows}, "frozen_locked_api100": {"rows": rows},
        "doc_guard_c": {"frozen": {"api0": {"rows": rows}, "api100": {"rows": rows}}},
    })
    for name, config in (("route", ROUTE_CONFIG), ("cart_am", CART_CONFIG)):
        source = root / f"v07b_{name}_seed{seed}"
        _write(source / "summary.json", {
            "config": {**config, "seed": seed},
            "nme": {"rows": rows, "locked_api100": {"rows": rows}, "routing": {"router": {"fingerprint": "f"}}},
        })
        _write(source / "idle_sleep_state" / "processed_episodes.json", [])
        (source / "sleep_episodes.jsonl").write_text("")
    _write(root / f"v07b_c_lora_seed{seed}" / "summary.json", {
        "nme": {"stage_history": [{"stage": 2, "stream_solve": {"records": rows}}]},
    })
    return root


def _argv(text: str, root: Path, seed: int = 0) -> list[str]:
    return shlex.split(text.replace("$W", str(root)).replace("$S", str(seed)))


class _Parsed(Exception):
    pass


def _parse(monkeypatch, argv):
    """main() up to the end of its flag checks (or to its parser error)."""
    driver = _load_driver()

    def stop(args):
        raise _Parsed(args)

    # The first thing resolved after the checks and before the model loads.
    monkeypatch.setattr(driver, "_coding_probe_ctx", stop)
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", *argv])
    with pytest.raises(_Parsed) as info:
        driver.main()
    return info.value.args[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_planned_command_lines_parse(tmp_path, monkeypatch, seed) -> None:
    root = _plan_files(tmp_path, seed)
    args = _parse(monkeypatch, _argv(P0, root))
    assert args.stage_c and args.frozen_only and args.isolation_lr_reference == "pregrow"
    for text in (L, K):
        for extra in ([], SUPERSEDE):
            args = _parse(monkeypatch, [*_argv(text, root, seed), *extra])
            assert args.init_state == root / f"v07b_{'route' if text is L else 'cart_am'}_seed{seed}"
            assert args.start_stage == 2 and args.doc_guard_c_tolerance_checks == 2
            assert args.isolation_lr_reference == ("block" if text is L else "pregrow")
            assert (args.supersede, args.supersede_serve) == (("2:0", "base,new") if extra else (None, None))


def _refused(monkeypatch, capsys, argv, message) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "_coding_probe_ctx", lambda args: pytest.fail("the flags were accepted"))
    monkeypatch.setattr("sys.argv", ["repo_api_experiment.py", *argv])
    root = Path(argv[argv.index("--out") + 1]).parents[1]
    before = _tree(root)
    with pytest.raises(SystemExit):
        driver.main()
    assert message in capsys.readouterr().err
    assert _tree(root) == before  # refused before any file is written


@pytest.mark.parametrize(
    "line, edit, message",
    [
        (P0, lambda a: _drop(a, "--extended-dev", 0), "--stage-c needs --extended-dev"),
        (P0, lambda a: _drop(a, "--stage-isolation"), "--stage-c needs --stage-isolation route"),
        (P0, lambda a: _set(a, "--stage-isolation", "grow_mask"), "--stage-c needs --stage-isolation route"),
        (P0, lambda a: _drop(a, "--doc-guard", 0), "--stage-c needs --doc-guard"),
        (P0, lambda a: _drop(a, "--doc-guard-c", 0), "--stage-c needs --doc-guard-c"),
        (P0, lambda a: _drop(a, "--coding-probe"), "--stage-c needs --coding-probe N"),
        (P0, lambda a: [*a, "--stage-c-views"], "--frozen-only has no final state"),
        (L, lambda a: _drop(a, "--isolation-lr-reference"), "--stage-c needs --isolation-lr-reference block"),
        (L, lambda a: _set(a, "--isolation-lr-reference", "pregrow"),
         "--stage-c needs --isolation-lr-reference block"),
        (L, lambda a: [*a, "--no-isolation-lr-compensation"], "drop --no-isolation-lr-compensation"),
        (L, lambda a: _set(a, "--doc-guard-c-tolerance-checks", 28), "must be in [0, 28)"),
        (L, lambda a: _set(a, "--doc-guard-c-tolerance-checks", -1), "must be in [0, 28)"),
        (L, lambda a: _set(a, "--start-stage", 1), "--init-state needs --start-stage 2"),
        (L, lambda a: _set(a, "--start-stage", 3), "--init-state needs --start-stage 2"),
        (L, lambda a: [*a, "--init-adapter", a[a.index("--stage-c-parity-source") + 1]],
         "--stage-isolation route does not support --init-adapter"),
        (L, lambda a: [*a, "--practice-tasks", "8"], "needs --practice-stages"),
        (L, lambda a: [*a, "--practice-tasks", "8", "--practice-stages", "2"],
         "--practice-stages: stage 2 is outside [0, 1]"),
        (L, lambda a: _set(a, "--forced-audit-stages", "3"), "--forced-audit-stages: stages are [0, 1, 2]"),
        (L, lambda a: _set(a, "--forced-audit-stages", "c"), "must be comma-separated stage indices"),
        (L, lambda a: [*a, "--supersede", "2:0"], "--supersede and --supersede-serve need each other"),
        (L, lambda a: [*a, "--supersede-serve", "new"], "--supersede and --supersede-serve need each other"),
        (L, lambda a: [*a, "--supersede", "1:0", "--supersede-serve", "new"], "invalid choice"),
        (L, lambda a: [*a, "--supersede", "2:0", "--supersede-serve", "old"], "--supersede-serve must list"),
        (L, lambda a: [*a, "--supersede", "2:0", "--supersede-serve", "new,new"], "--supersede-serve must list"),
        (L, lambda a: [*_drop(a, "--stage-c-views", 0), *SUPERSEDE], "--supersede needs --stage-c-views"),
        (L, lambda a: _set(a, "--stage-c-parity-source", a[-1]), "file not found"),
        (L, lambda a: _set(a, "--out", a[a.index("--stage-c-parity-source") + 1]),
         "--stage-c-parity-source must not be the same file as --out"),
        (K, lambda a: _set(a, "--stage-c-parity-source", a[a.index("--stream-from") + 1]),
         "has no doc_guard_c.frozen.api0.rows"),
        (L, lambda a: _drop(a, "--stage-c", 0),
         "--doc-guard-c, --stage-c-parity-source, --stage-c-views, --init-state need(s) --stage-c"),
        (P0, lambda a: [*_drop(_drop(a, "--stage-c", 0), "--doc-guard-c", 0), *SUPERSEDE],
         "--supersede need(s) --stage-c"),
    ],
)
def test_stage_c_flag_rules(tmp_path, monkeypatch, capsys, line, edit, message) -> None:
    """Each case breaks one rule of a planned command line."""
    argv = [str(a) for a in edit(_argv(line, _plan_files(tmp_path, 0)))]
    if line is L:
        shutil.rmtree(tmp_path / "v07b_c_lora_seed0")  # the run's own out dir
    _refused(monkeypatch, capsys, argv, message)


def _config(**changes):
    def edit(source: Path) -> None:
        saved = json.loads((source / "summary.json").read_text())
        for key, value in changes.items():
            saved["config"].pop(key, None)
            if value is not None:
                saved["config"][key] = value
        (source / "summary.json").write_text(json.dumps(saved))

    return edit


def _without_rows(source: Path) -> None:
    saved = json.loads((source / "summary.json").read_text())
    del saved["nme"]["locked_api100"]
    (source / "summary.json").write_text(json.dumps(saved))


@pytest.mark.parametrize(
    "line, edit, message",
    [
        (L, lambda s: (s / "summary.json").unlink(), "no summary.json"),
        (L, lambda s: shutil.rmtree(s / "idle_sleep_state"), "no idle_sleep_state"),
        (L, lambda s: (s / "sleep_episodes.jsonl").unlink(), "no sleep_episodes.jsonl"),
        (L, _without_rows, "its summary has no nme.locked_api100.rows to reproduce"),
        (L, lambda s: append_episode(s / "sleep_episodes.jsonl", make_episode("late", stage=1)),
         "1 episode(s) no sleep cycle has processed"),
        (L, _config(seed=1), "seed is 1 there, 0 here"),
        (L, _config(adapter_rank=8), "adapter_rank is 8 there, 4 here"),
        (L, _config(max_new_tokens=256), "max_new_tokens is 256 there, 512 here"),
        (L, _config(repetition_penalty=1.1), "repetition_penalty is 1.1 there, 1.0 here"),
        (L, _config(verifier_hash_seeds=[0]), "verifier_hash_seeds is"),
        (L, _config(stage_isolation="grow_mask"), "stage_isolation is"),
        (L, _config(extended_dev=None), "extended_dev is"),
        (L, _config(mechanism="kv_cartridge", cartridge_p=352), "mechanism is"),
        (L, _config(cartridge_p=352), "cartridge_p is 352 there"),
        (L, _config(sparse_decode="csr"), "sparse_decode is"),
        (K, _config(cartridge_p=128), "cartridge_p is 128 there, 352 here"),
        (K, _config(cartridge_init="kv_trunc"), "cartridge_init is"),
        (K, _config(cartridge_max_queries=None), "cartridge_max_queries is"),
        (K, _config(sparse_budget_rank=4), "sparse_budget_rank is 4 there"),
    ],
)
def test_init_state_refuses_a_source_it_cannot_continue(
    tmp_path, monkeypatch, capsys, line, edit, message
) -> None:
    root = _plan_files(tmp_path, 0)
    argv = _argv(line, root)
    edit(Path(argv[argv.index("--init-state") + 1]))
    if line is L:
        shutil.rmtree(root / "v07b_c_lora_seed0")
    _refused(monkeypatch, capsys, argv, message)


@pytest.mark.parametrize("out", [".", "deeper", ".."])
def test_init_state_refuses_an_out_dir_that_holds_or_lies_in_its_source(
    tmp_path, monkeypatch, capsys, out
) -> None:
    """A run wipes its out dir's state, so the source must be a different tree."""
    root = _plan_files(tmp_path / "runs", 0)
    source = root / "v07b_route_seed0"
    argv = _set(_argv(L, root), "--out", source / out / "summary.json")
    _refused(monkeypatch, capsys, argv, "must not be the same directory or contain each other")
