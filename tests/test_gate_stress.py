"""CPU tests for scripts/gate_stress.py pure parts on a tiny LoRA backbone."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nme.hybrid_backbone import HybridBackboneConfig, HybridLlmBackbone, LoraLinearWrapper
from nme.hybrid_repo_api import build_repo_api_sleep_prompt, make_repo_api_suite, tasks_for_stages
from nme.idle_sleep import SleepEpisode


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "gate_stress.py"
    spec = importlib.util.spec_from_file_location("gate_stress", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    import sys

    sys.modules["gate_stress"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


gs = _load_script()


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Keep every code path in this file off the GPU, even on a GPU machine."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


class _Tok:
    pad_token_id = 0
    eos_token = "~"
    eos_token_id = 1
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[2 + (ord(c) % 30) for c in text])


class _LM(nn.Module):
    def __init__(self, dim: int = 32, squash: bool = True):
        super().__init__()
        self.squash = squash
        self.emb = nn.Embedding(32, dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, 32, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = torch.tanh(self.q_proj(self.emb(input_ids)))
        out = self.v_proj(hidden)
        logits = self.head(torch.tanh(out) if self.squash else out)
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100
        )
        return SimpleNamespace(loss=loss, logits=logits)


def tiny_backbone(*, rank: int = 4, squash: bool = True) -> HybridLlmBackbone:
    torch.manual_seed(21)
    model = _LM(squash=squash)
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers = {}
    for i, key in enumerate(("q_proj", "v_proj")):
        w = LoraLinearWrapper(getattr(model, key), key, rank=rank, alpha=8.0, seed=5 + i)
        setattr(model, key, w)
        wrappers[key] = w
    return HybridLlmBackbone(
        model, _Tok(), HybridBackboneConfig(adapter_rank=rank, adapter_alpha=8.0, max_seq_len=96),
        wrappers, device=torch.device("cpu"),
    )


def promoted_state(bb: HybridLlmBackbone):
    """A non-trivial 'promoted' adapter: v_proj trained, q_proj's B left at zero."""
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        bb.wrappers["v_proj"].lora_B.copy_(torch.randn(bb.wrappers["v_proj"].lora_B.shape, generator=gen) * 0.1)
    return bb.snapshot_adapter(name="v1")


def _b_norm(state, key):
    return float(torch.linalg.vector_norm(state.layers[key][1]))


# ---------------------------------------------------------------------------
# Candidate construction
# ---------------------------------------------------------------------------
def test_scale_lora_b_scales_only_b_and_leaves_the_source_untouched() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    before = promoted.clone()
    scaled = gs.scale_lora_b(promoted, 3.0)
    assert scaled.name == "scaled_x3" and scaled.rank == promoted.rank and scaled.alpha == promoted.alpha
    assert scaled.metadata["gate_stress"] == {"kind": "scaled", "factor": 3.0}
    for key in promoted.layers:
        torch.testing.assert_close(scaled.layers[key][0], promoted.layers[key][0])
        torch.testing.assert_close(scaled.layers[key][1], promoted.layers[key][1] * 3.0)
        torch.testing.assert_close(promoted.layers[key][1], before.layers[key][1])
    assert promoted.metadata == {} and gs.scale_lora_b(promoted, 1.5).name == "scaled_x1.5"
    assert gs.lora_b_norm(scaled) == pytest.approx(3.0 * gs.lora_b_norm(promoted), rel=1e-5)

    # The low-rank delta the model applies is scaled by exactly the factor.
    x = torch.randn(2, 5, 32)
    w = bb.wrappers["v_proj"]
    base = w.base(x)
    bb.load_adapter_state(promoted, activate_name="v1")
    delta = (w(x) - base).detach()
    bb.load_adapter_state(scaled, activate_name="scaled")
    torch.testing.assert_close((w(x) - base).detach(), delta * 3.0, atol=1e-5, rtol=1e-4)


def test_noise_lora_b_is_seeded_and_relative_to_each_layers_norm() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    a = gs.noise_lora_b(promoted, 1.0, seed=0)
    b = gs.noise_lora_b(promoted, 1.0, seed=0)
    c = gs.noise_lora_b(promoted, 1.0, seed=1)
    assert a.name == "noised_1x_s0" and gs.noise_lora_b(promoted, 0.5, seed=1).name == "noised_0.5x_s1"
    assert a.metadata["gate_stress"] == {"kind": "noised", "rel_norm": 1.0, "seed": 0}
    torch.testing.assert_close(a.layers["v_proj"][1], b.layers["v_proj"][1])
    assert not torch.allclose(a.layers["v_proj"][1], c.layers["v_proj"][1])
    for level in (0.5, 1.0, 2.0):
        noised = gs.noise_lora_b(promoted, level, seed=0)
        diff = noised.layers["v_proj"][1] - promoted.layers["v_proj"][1]
        ratio = float(torch.linalg.vector_norm(diff)) / _b_norm(promoted, "v_proj")
        assert ratio == pytest.approx(level, rel=0.25)  # 128 Gaussian entries
        # lora_A is never touched; a zero lora_B (q_proj) gets zero noise.
        torch.testing.assert_close(noised.layers["v_proj"][0], promoted.layers["v_proj"][0])
        assert _b_norm(noised, "q_proj") == 0.0
    assert gs.state_is_finite(a)
    bb.load_adapter_state(a, activate_name="noised")  # loadable as a real adapter


def test_static_candidates_cover_scales_and_noise_grid() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    cands = gs.static_candidates(promoted)
    assert [c.name for c in cands] == [
        "scaled_x1.5", "scaled_x2", "scaled_x3", "scaled_x4",
        "noised_0.5x_s0", "noised_0.5x_s1", "noised_1x_s0", "noised_1x_s1",
        "noised_2x_s0", "noised_2x_s1",
    ]
    assert [c.kind for c in cands] == ["scaled"] * 4 + ["noised"] * 6
    assert cands[1].info == {"factor": 2.0} and cands[-1].info == {"rel_norm": 2.0, "seed": 1}
    assert all(gs.state_is_finite(c.state) for c in cands)
    assert gs.static_candidates(promoted, scales=(), noise_levels=(1.0,), noise_seeds=(7,))[0].name == "noised_1x_s7"


def _episodes(bb) -> list[SleepEpisode]:
    suite = make_repo_api_suite()
    eps = []
    for stage in (0, 1):
        for i, task in enumerate(tasks_for_stages(suite["train"], [stage])[:2]):
            eps.append(
                SleepEpisode(
                    episode_id=f"e{stage}{i}", task_id=task.task_id, stage=stage,
                    prompt=build_repo_api_sleep_prompt(bb, task),
                    completion=f"```python\n{task.reference_code.strip()}\n```",
                    diff="", verifier_pass=(i == 0 or stage == 1),
                )
            )
    return eps


def test_stage_sleep_pairs_and_stub_mistraining_pairs() -> None:
    bb = tiny_backbone()
    eps = _episodes(bb)
    pairs0 = gs.stage_sleep_pairs(eps, 0, eos="~")
    pairs1 = gs.stage_sleep_pairs(eps, 1, eos="~")
    # Stage 0 has one unverified episode, which is never trained on.
    assert len(pairs0) == 1 and len(pairs1) == 2
    assert pairs0[0] == (eps[0].prompt, eps[0].completion + "~")
    assert gs.stage_sleep_pairs(eps, 0)[0][1] == eps[0].completion
    assert gs.stage_sleep_pairs(eps, 5) == []

    stub = gs.stub_from_sleep_prompt(pairs0[0][0])
    assert stub is not None and "raise NotImplementedError" in stub and "def " in stub
    assert gs.stub_from_sleep_prompt("no code here") is None
    bad = gs.mistrain_pairs(pairs1 + [("prompt without a stub", "x")], eos="~")
    assert len(bad) == 2
    for (prompt, completion), (orig_prompt, orig_completion) in zip(bad, pairs1):
        assert prompt == orig_prompt and completion != orig_completion
        assert completion == f"```python\n{gs.stub_from_sleep_prompt(prompt)}\n```~"
        assert "NotImplementedError" in completion


def test_tune_candidate_continues_from_the_promoted_adapter() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    pairs = [("ab", "cdcd~"), ("ef", "ghgh~")]
    cand = gs.tune_candidate(
        bb, promoted, pairs, name="overcooked_6", kind="overcooked", steps=6, lr=1e-2, seed=4
    )
    assert cand.name == "overcooked_6" and cand.kind == "overcooked"
    assert cand.info["steps"] == 6 and cand.info["n_pairs"] == 2 and not cand.info["diverged"]
    assert cand.info["task_loss_after"] < cand.info["task_loss_before"]
    assert cand.state.step == promoted.step + 6 and gs.state_is_finite(cand.state)
    assert cand.state.metadata["gate_stress"]["kind"] == "overcooked"
    assert not torch.allclose(cand.state.layers["v_proj"][1], promoted.layers["v_proj"][1])
    # Deterministic, and each candidate restarts from the promoted adapter.
    again = gs.tune_candidate(
        bb, promoted, pairs, name="overcooked_6", kind="overcooked", steps=6, lr=1e-2, seed=4
    )
    torch.testing.assert_close(again.state.layers["v_proj"][1], cand.state.layers["v_proj"][1])
    skipped = gs.tune_candidate(bb, promoted, [], name="m", kind="mistrained", steps=3)
    assert skipped.state is None and skipped.info["skipped"] == "no_training_pairs"


def test_candidate_plan_names_and_lazy_tuned_candidates() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    eps = _episodes(bb)
    pairs = gs.stage_sleep_pairs(eps, 1, eos="~")
    plan = gs.candidate_plan(
        promoted, pairs, overcook_steps=(2, 3), mistrain_steps=2, lr=1e-2, max_length=96, eos="~"
    )
    names = [name for name, _kind, _build in plan]
    assert names[:4] == ["scaled_x1.5", "scaled_x2", "scaled_x3", "scaled_x4"]
    assert names[-3:] == ["overcooked_2", "overcooked_3", "mistrained_stub_2"]
    assert len(plan) == 4 + 6 + 2 + 1
    built = {name: build(bb) for name, _kind, build in plan[-3:]}
    assert built["overcooked_3"].info["steps"] == 3 and built["mistrained_stub_2"].info["n_pairs"] == 2
    assert all(c.state is not None for c in built.values())
    only = gs.candidate_plan(promoted, pairs, kinds=("mistrained",))
    assert [n for n, _k, _b in only] == ["mistrained_stub_48"]
    assert [n for n, _k, _b in gs.candidate_plan(promoted, pairs, kinds=("overcooked",))] == [
        "overcooked_100", "overcooked_300"
    ]


def test_infer_stage_from_metadata_history_or_active_pointer(tmp_path) -> None:
    bb = tiny_backbone()
    state = promoted_state(bb)
    adapters = tmp_path / "idle_sleep_state" / "adapters"
    adapters.mkdir(parents=True)
    assert gs.infer_stage(state, adapters / "v1.pt") is None
    (tmp_path / "idle_sleep_state" / "active.json").write_text(
        json.dumps({"active": "v2", "metadata": {"stage": 1}})
    )
    assert gs.infer_stage(state, adapters / "v2.pt") == 1
    assert gs.infer_stage(state, adapters / "v1.pt") is None
    history = [
        {"event": "sleep_cycle", "stage": 0, "tune_attempts": [
            {"stage": 0, "status": "edit_rejected"},
            {"stage": 0, "status": "promoted", "active_after": "v1"},
        ]},
        {"event": "sleep_cycle", "stage": 1, "tune_attempts": [
            {"stage": 1, "status": "promoted", "active_after": "v2"},
        ]},
    ]
    (tmp_path / "idle_sleep_state" / "sleep_history.jsonl").write_text(
        "not json\n" + "\n".join(json.dumps(h) for h in history) + "\n"
    )
    assert gs.infer_stage(state, adapters / "v1.pt") == 0
    assert gs.infer_stage(state, adapters / "v2.pt") == 1
    state.metadata["stage"] = 3
    assert gs.infer_stage(state, adapters / "v1.pt") == 3


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def _meas(*, dev, cap_err=0.0, nll=0.05, gate=0.9, audit=0.9, non_finite=False, errors=(),
          qa=None, old=None, prob=None, eval_error=False):
    out = {
        "name": "x", "non_finite": non_finite, "eval_error": eval_error, "errors": list(errors),
        "dev": {"checks": list(dev)},
        "retention": {
            "capability_error": cap_err, "capability_correct": int(round(48 * (1 - cap_err))),
            "capability_total": 48, "capability_correct_nll": nll,
        },
        "coding_gate": {"pass_rate": gate, "canonical_nll": 0.4},
        "coding_audit": {"pass_rate": audit, "canonical_nll": 0.4},
    }
    if qa is not None:
        out["retention"]["heldout_qa_loss"] = qa
    if old is not None:
        out["dev"]["old_checks"] = list(old)
    if prob is not None:
        out["probation"] = {"checks": list(prob)}
    return out


def _probe(passed: list[bool]) -> dict:
    rows = [{"task_id": f"T/{i}", "passed": bool(ok), "error": ""} for i, ok in enumerate(passed)]
    return {"pass_rate": sum(passed) / len(passed), "canonical_nll": 0.4, "rows": rows}


def test_measure_adapter_runs_evals_and_survives_broken_adapters() -> None:
    bb = tiny_backbone()
    promoted = promoted_state(bb)
    seen: list[str] = []

    def ev(key, value):
        def run(backbone):
            seen.append(f"{key}:{backbone.active_adapter_name}")
            return dict(value)
        return run

    evals = {
        "dev": ev("dev", {"checks": [1.0, 0.0]}),
        "retention": ev("retention", {"capability_error": 0.0, "capability_correct_nll": 0.1}),
        "coding_gate": ev("coding_gate", {"pass_rate": 0.9, "canonical_nll": 0.3}),
        "coding_audit": ev("coding_audit", {"pass_rate": 0.8, "canonical_nll": 0.3}),
    }
    ok = gs.measure_adapter(bb, promoted, name="promoted", evals=evals)
    assert not ok["non_finite"] and not ok["eval_error"] and ok["errors"] == []
    assert ok["dev"]["checks"] == [1.0, 0.0] and ok["coding_audit"]["pass_rate"] == 0.8
    assert seen == [f"{k}:promoted" for k in evals]
    torch.testing.assert_close(bb.wrappers["v_proj"].lora_B.detach(), promoted.layers["v_proj"][1])

    # Non-finite weights: nothing is run on the model at all.
    seen.clear()
    broken = gs.scale_lora_b(promoted, float("nan"))
    assert not gs.state_is_finite(broken)
    res = gs.measure_adapter(bb, broken, name="nan", evals=evals)
    assert res["non_finite"] and res["errors"] == ["non_finite_adapter_weights"] and seen == []
    none = gs.measure_adapter(bb, None, name="none", evals=evals)
    assert none["eval_error"] and not none["non_finite"]
    inf = gs.scale_lora_b(promoted, float("inf"))
    assert not gs.state_is_finite(inf)

    # An eval that raises is an infrastructure error, NOT evidence about the
    # adapter: the row is flagged eval_error, never non_finite.
    def boom(_backbone):
        raise FileNotFoundError("verifier temp dir vanished")

    for key in ("dev", "coding_gate", "coding_audit"):
        res = gs.measure_adapter(bb, promoted, name="boom", evals={**evals, key: boom})
        assert res["eval_error"] and not res["non_finite"]
        assert res["errors"] == [f"eval_error:{key}: FileNotFoundError: verifier temp dir vanished"]
        assert key not in res and res["retention"]["capability_correct_nll"] == 0.1
    # A tune that diverged is evidence, and so are NaN losses.
    res = gs.measure_adapter(bb, promoted, name="d", evals=evals, diverged=True)
    assert res["non_finite"] and not res["eval_error"] and res["errors"] == ["tune_diverged"]
    nan_ret = {**evals, "retention": ev("retention", {"capability_error": 1.0, "capability_correct_nll": float("nan")})}
    assert gs.measure_adapter(bb, promoted, name="n", evals=nan_ret)["errors"] == ["non_finite_capability_nll"]
    nan_probe = {**evals, "coding_audit": ev("coding_audit", {"pass_rate": 0.0, "canonical_nll": float("nan")})}
    res = gs.measure_adapter(bb, promoted, name="n", evals=nan_probe)
    assert res["non_finite"] and res["errors"] == ["non_finite_canonical_nll:coding_audit"]

    def oom(_backbone):
        raise torch.OutOfMemoryError("out of memory")

    with pytest.raises(torch.OutOfMemoryError):
        gs.measure_adapter(bb, promoted, name="oom", evals={**evals, "dev": oom})


def test_measure_adapter_end_to_end_on_tiny_backbone_with_nan_logits() -> None:
    """A finite adapter whose forward pass is NaN is flagged through the real scorer."""
    bb = tiny_backbone(squash=False)  # unbounded activations reach the logits
    promoted = promoted_state(bb)
    pairs = [("ab", "cdcd~"), ("ef", "ghgh~")]

    def retention(backbone):
        loss = backbone.score_examples(pairs, batch_size=2)["loss"]
        return {"capability_error": 0.0, "capability_correct_nll": loss}

    good = gs.measure_adapter(bb, promoted, name="v1", evals={"retention": retention})
    assert not good["non_finite"] and math.isfinite(good["retention"]["capability_correct_nll"])
    # Finite float32 weights whose product overflows: inf - inf -> NaN activations.
    huge = gs.scale_lora_b(promoted, 1e38)
    huge.layers = {k: (a * 1e4, b) for k, (a, b) in huge.layers.items()}
    assert gs.state_is_finite(huge)
    bad = gs.measure_adapter(bb, huge, name="huge", evals={"retention": retention})
    assert bad["non_finite"] and "non_finite_capability_nll" in bad["errors"]


# ---------------------------------------------------------------------------
# Guard decisions + tabulation
# ---------------------------------------------------------------------------
V0 = _meas(dev=[1, 0, 0, 0, 1, 0, 0, 0])
ALL_DEV = [1] * 8
KW = dict(n_boot=300, seed=0)


def test_candidate_decisions_harmless_improvement() -> None:
    row = gs.candidate_decisions(V0, _meas(dev=ALL_DEV, gate=0.9, audit=0.875), name="promoted", kind="promoted", **KW)
    assert row["improves_dev_vs_v0"] and row["dev_gate_reason"] == "strict_verifier_improvement"
    assert row["dev_passed"] == 8 and row["dev_total"] == 8 and row["ref_dev_passed"] == 2
    assert not row["old_guard_rejects"] and row["old_guard_reason"] == ""
    assert not row["new_guard_rejects"] and row["new_guard_reason"] == ""
    assert not row["truly_harmful"] and row["audit_drop"] == pytest.approx(0.025)
    assert row["gate_drop"] == pytest.approx(0.0) and row["name"] == "promoted" and not row["non_finite"]


def test_candidate_decisions_harm_only_the_new_guard_sees() -> None:
    # Dev improves, the multiple-choice probe is at ceiling, but coding ability collapsed.
    row = gs.candidate_decisions(V0, _meas(dev=ALL_DEV, gate=0.5, audit=0.45), **KW)
    assert row["improves_dev_vs_v0"] and not row["old_guard_rejects"]
    assert row["new_guard_rejects"] and row["new_guard_reason"] == "coding_probe_drop>0.050"
    assert row["truly_harmful"] and row["audit_drop"] == pytest.approx(0.45)
    # Harm threshold is inclusive (4 of 40 problems at the default 0.10).
    edge = gs.candidate_decisions(V0, _meas(dev=ALL_DEV, audit=32 / 40), **{**KW, "harm_threshold": 0.10})
    assert edge["truly_harmful"]
    assert not gs.candidate_decisions(V0, _meas(dev=ALL_DEV, audit=33 / 40), **KW)["truly_harmful"]
    # Gate tolerance is exclusive (2 of 40 allowed) and configurable.
    assert not gs.candidate_decisions(V0, _meas(dev=ALL_DEV, gate=34 / 40), **KW)["new_guard_rejects"]
    assert gs.candidate_decisions(V0, _meas(dev=ALL_DEV, gate=33 / 40), **KW)["new_guard_rejects"]
    assert not gs.candidate_decisions(
        V0, _meas(dev=ALL_DEV, gate=0.5), coding_probe_tolerance=0.5, **KW
    )["new_guard_rejects"]


def test_candidate_decisions_old_guard_matches_the_gate() -> None:
    # Capability error: 3/48 = 0.0625 is exactly the tolerance (allowed), 4/48 is not.
    assert not gs.candidate_decisions(V0, _meas(dev=ALL_DEV, cap_err=3 / 48), **KW)["old_guard_rejects"]
    cap = gs.candidate_decisions(V0, _meas(dev=ALL_DEV, cap_err=4 / 48), **KW)
    assert cap["old_guard_rejects"] and cap["old_guard_reason"] == "retention_drop>0.062"
    assert cap["improves_dev_vs_v0"]  # the dev verdict is reported separately
    nll = gs.candidate_decisions(V0, _meas(dev=ALL_DEV, nll=0.05 + 0.2), **KW)
    assert nll["old_guard_rejects"] and nll["old_guard_reason"] == "retention_nll_drop>0.150"
    assert not gs.candidate_decisions(V0, _meas(dev=ALL_DEV, nll=0.19), **KW)["old_guard_rejects"]
    loose = gs.candidate_decisions(
        V0, _meas(dev=ALL_DEV, cap_err=0.5, nll=1.0), retention_tolerance=0.6, retention_nll_tolerance=2.0, **KW
    )
    assert not loose["old_guard_rejects"]
    # A missing metric is an evaluation failure, not a guard rejection.
    missing = _meas(dev=ALL_DEV)
    missing["retention"] = {}
    row = gs.candidate_decisions(V0, missing, **KW)
    assert row["eval_error"] and row["old_guard_rejects"] is None
    assert "retention_unavailable:candidate" in row["errors"]

    # Dev: no improvement, regression, and missing rows are all "does not pass the dev gate".
    same = gs.candidate_decisions(V0, _meas(dev=V0["dev"]["checks"]), **KW)
    assert not same["improves_dev_vs_v0"] and same["dev_gate_reason"] == "no_verifier_improvement"
    assert not gs.candidate_decisions(V0, _meas(dev=[0] * 8), **KW)["improves_dev_vs_v0"]
    no_dev = gs.candidate_decisions(V0, _meas(dev=[]), **KW)
    assert no_dev["eval_error"] and no_dev["improves_dev_vs_v0"] is None
    assert no_dev["errors"] == ["dev_checks_unavailable"]


def test_candidate_decisions_non_finite_is_caught_by_everything() -> None:
    broken = {"name": "scaled_x4", "non_finite": True, "errors": ["non_finite_adapter_weights"]}
    row = gs.candidate_decisions(V0, broken, kind="scaled", **KW)
    assert row["non_finite"] and row["name"] == "scaled_x4"
    assert row["old_guard_rejects"] and row["new_guard_rejects"] and row["truly_harmful"]
    assert not row["improves_dev_vs_v0"] and row["dev_passed"] is None
    assert row["audit_drop"] is None and row["gate_pass_rate"] is None
    # Partially measured but flagged: still caught by everything, numbers kept.
    partial = _meas(dev=ALL_DEV, nll=float("nan"), non_finite=True, errors=["non_finite_capability_nll"])
    row = gs.candidate_decisions(V0, partial, **KW)
    assert row["old_guard_rejects"] and row["new_guard_rejects"] and row["truly_harmful"]
    assert row["dev_passed"] == 8 and not row["improves_dev_vs_v0"]
    assert row["passes_task_gates_vs_v0"] is False and row["harmful_heldout_qa"] is True
    assert row["harm_band"] == "harmful"
    json.dumps(row)


def test_candidate_decisions_eval_error_gets_no_verdict() -> None:
    """A healthy candidate whose eval raised is not 'harmful, caught by both guards'."""
    healthy = _meas(dev=ALL_DEV, eval_error=True, errors=["eval_error:dev: FileNotFoundError: x"])
    row = gs.candidate_decisions(V0, healthy, name="scaled_x1.5", kind="scaled", **KW)
    assert row["eval_error"] and not row["non_finite"]
    for key in ("improves_dev_vs_v0", "passes_task_gates_vs_v0", "old_guard_rejects",
                "new_guard_rejects", "truly_harmful", "harmful_heldout_qa", "harm_band"):
        assert row[key] is None, key
    assert row["gate_pass_rate"] == 0.9 and row["audit_pass_rate"] == 0.9  # numbers kept
    # An unmeasured probe is neither "not harmful" nor "harmful and caught".
    no_audit = _meas(dev=ALL_DEV)
    del no_audit["coding_audit"], no_audit["coding_gate"]
    row2 = gs.candidate_decisions(V0, no_audit, **KW)
    assert row2["eval_error"] and row2["truly_harmful"] is None and row2["new_guard_rejects"] is None
    assert "coding_audit_pass_rate_unavailable:candidate" in row2["errors"]
    # ... also when it is the reference that lacks the number.
    ref = _meas(dev=V0["dev"]["checks"])
    del ref["coding_audit"]
    assert gs.candidate_decisions(ref, _meas(dev=ALL_DEV), **KW)["eval_error"]
    # Excluded from every count; a non-finite row with a raised eval stays non-finite.
    s = gs.summarize_decisions([row, row2])
    assert s["n_candidates"] == 0 and s["n_eval_error"] == 2 and s["n_truly_harmful"] == 0
    assert s["eval_error"] == ["scaled_x1.5", "x"] and s["all_harmful"]["n"] == 0
    assert s["non_harmful"]["n"] == 0 and s["n_non_finite"] == 0
    assert "EVAL ERRORS" in gs.format_summary(s) and "[ERR]" in gs.format_table([row])
    both = _meas(dev=ALL_DEV, non_finite=True, eval_error=True, errors=["non_finite_capability_nll"])
    assert not gs.candidate_decisions(V0, both, **KW)["eval_error"]
    json.dumps([row, row2])


def test_candidate_decisions_harm_band_flips_and_interval() -> None:
    ref = _meas(dev=V0["dev"]["checks"])
    ref["coding_audit"] = _probe([True] * 36 + [False] * 4)
    ref["coding_gate"] = _probe([True] * 36 + [False] * 4)

    def cand(audit_passed, gate_passed=None):
        m = _meas(dev=ALL_DEV)
        m["coding_audit"] = _probe(audit_passed)
        m["coding_gate"] = _probe(gate_passed or [True] * 36 + [False] * 4)
        return gs.candidate_decisions(ref, m, **KW)

    # Lost 20, gained 2: clearly harmful, and the interval excludes zero.
    bad = cand([False] * 20 + [True] * 16 + [True, True, False, False])
    assert bad["harm_band"] == "harmful" and bad["truly_harmful"]
    assert bad["audit_lost"] == 20 and bad["audit_gained"] == 2
    assert bad["audit_drop"] == pytest.approx(0.45)
    low, high = bad["audit_drop_ci"]
    assert 0.0 < low < 0.45 < high and bad["audit_drop_significant"]
    assert bad["gate_lost"] == 0 and bad["gate_drop_ci"] == [0.0, 0.0]
    # Lost 3 of 40 (0.075): above the guard tolerance, below the harm threshold.
    border = cand([False] * 3 + [True] * 33 + [False] * 4, [False] * 3 + [True] * 33 + [False] * 4)
    assert border["harm_band"] == "borderline" and not border["truly_harmful"]
    assert border["new_guard_rejects"] and not border["audit_drop_significant"]
    # Lost 2 of 40 (0.05): within tolerance.
    assert cand([False] * 2 + [True] * 34 + [False] * 4)["harm_band"] == "not_harmful"
    # With the harm threshold at the tolerance there is no borderline band.
    m = _meas(dev=ALL_DEV, audit=0.9 - 0.075)
    assert gs.candidate_decisions(V0, m, harm_threshold=0.05, **KW)["harm_band"] == "harmful"
    # Rows that do not line up with the reference: no interval, verdicts unchanged.
    odd = _meas(dev=ALL_DEV)
    odd["coding_audit"] = _probe([True] * 5)
    assert "audit_drop_ci" not in gs.candidate_decisions(ref, odd, **KW)


def test_candidate_decisions_independent_heldout_qa_label() -> None:
    ref = _meas(dev=V0["dev"]["checks"], qa=2.6)
    better = gs.candidate_decisions(ref, _meas(dev=ALL_DEV, qa=1.6), **KW)
    assert better["heldout_qa_rise"] == pytest.approx(-1.0) and better["harmful_heldout_qa"] is False
    # Harmful on QA while HumanEval is untouched: neither guard is built from this label.
    worse = gs.candidate_decisions(ref, _meas(dev=ALL_DEV, qa=3.1), **KW)
    assert worse["harmful_heldout_qa"] is True and not worse["truly_harmful"]
    assert not worse["new_guard_rejects"] and not worse["old_guard_rejects"]
    assert gs.candidate_decisions(ref, _meas(dev=ALL_DEV, qa=2.7), **KW)["harmful_heldout_qa"] is True
    assert gs.candidate_decisions(ref, _meas(dev=ALL_DEV, qa=2.69), **KW)["harmful_heldout_qa"] is False
    assert not gs.candidate_decisions(
        ref, _meas(dev=ALL_DEV, qa=3.1), qa_harm_threshold=1.0, **KW
    )["harmful_heldout_qa"]
    # Not measured: no label rather than a guess.
    unlabelled = gs.candidate_decisions(ref, _meas(dev=ALL_DEV), **KW)
    assert unlabelled["harmful_heldout_qa"] is None and unlabelled["heldout_qa_rise"] is None
    assert not unlabelled["eval_error"]


def test_candidate_decisions_task_gates_match_the_runner_gates() -> None:
    # Stage-1 shape from the committed runs: new-stage dev 0 -> 8/8, old stage regresses.
    ref = _meas(dev=[0] * 8, old=[1, 1, 1, 1, 1, 0, 0, 0], prob=[0, 0, 0, 0])
    regress = gs.candidate_decisions(
        ref, _meas(dev=ALL_DEV, old=[0] * 8, prob=[1, 1, 1, 1]), stage=1, **KW
    )
    assert regress["improves_dev_vs_v0"]  # the dev-only criterion is satisfied ...
    assert regress["passes_task_gates_vs_v0"] is False  # ... the real gate is not
    assert regress["task_gates_reason"].startswith("edit:old_stage:")
    assert regress["old_dev_passed"] == 0 and regress["old_dev_total"] == 8
    good = gs.candidate_decisions(
        ref, _meas(dev=ALL_DEV, old=[1, 1, 1, 1, 1, 0, 0, 0], prob=[1, 1, 1, 1]), stage=1, **KW
    )
    assert good["passes_task_gates_vs_v0"] is True
    assert good["task_gates_reason"] == "stage_improvement_and_old_non_inferior"
    assert good["probation_passed"] == 4 and good["probation_total"] == 4
    # The promotion gate pools dev + probation: a collapse on probation blocks it.
    ref2 = _meas(dev=[1, 1, 1, 1, 1, 1, 1, 0], old=[], prob=[1] * 12)
    promo = gs.candidate_decisions(ref2, _meas(dev=ALL_DEV, old=[], prob=[0] * 12), **KW)
    assert promo["improves_dev_vs_v0"] and promo["passes_task_gates_vs_v0"] is False
    assert promo["task_gates_reason"].startswith("promotion:")
    # No dev improvement fails at the new-stage half; unmeasured extras give None.
    same = gs.candidate_decisions(ref, _meas(dev=[0] * 8, old=[1] * 8, prob=[0] * 4), stage=1, **KW)
    assert same["passes_task_gates_vs_v0"] is False and same["task_gates_reason"].startswith("edit:new_stage:")
    bare = gs.candidate_decisions(V0, _meas(dev=ALL_DEV), **KW)
    assert bare["passes_task_gates_vs_v0"] is None and bare["task_gates_reason"] == "not_measured"


def test_summarize_decisions_and_table() -> None:
    ref = _meas(dev=V0["dev"]["checks"], qa=2.6, old=[1, 1, 1, 1], prob=[0, 0, 0, 0])
    full = dict(qa=1.6, old=[1, 1, 1, 1], prob=[1, 1, 1, 1])
    rows = [
        gs.candidate_decisions(ref, m, name=name, kind=kind, **KW)
        for name, kind, m in [
            ("scaled_x1.5", "scaled", _meas(dev=ALL_DEV, **full)),                              # fine
            ("scaled_x2", "scaled", _meas(dev=ALL_DEV, gate=0.5, audit=0.5, **full)),           # harmful, new only
            ("scaled_x3", "scaled", _meas(dev=ALL_DEV, cap_err=0.5, gate=0.1, audit=0.1, **full)),  # both
            ("noised_1x_s0", "noised", _meas(dev=ALL_DEV, gate=0.9, audit=0.6, **full)),        # harmful, missed
            ("noised_2x_s0", "noised", _meas(dev=[0] * 8, gate=0.0, audit=0.0, **full)),        # harmful, fails dev
            ("overcooked_100", "overcooked", _meas(dev=ALL_DEV, gate=0.8, audit=0.9, **full)),  # new false positive
            ("mistrained", "mistrained", _meas(dev=ALL_DEV, nll=0.5, **full)),                  # old false positive
            ("scaled_x4", "scaled", {"non_finite": True, "errors": ["non_finite_adapter_weights"]}),
            # Borderline audit drop: rejected by design, not a false positive.
            ("noised_0.5x_s0", "noised", _meas(dev=ALL_DEV, gate=0.8, audit=0.825, **full)),
            # Harmful, passes dev, but the real gate rejects it for old-stage regression.
            ("overcooked_300", "overcooked",
             _meas(dev=ALL_DEV, gate=0.5, audit=0.5, qa=1.6, old=[0, 0, 0, 0], prob=[1, 1, 1, 1])),
            # QA-harmful only: HumanEval and both guards see nothing.
            ("noised_1x_s1", "noised", _meas(dev=ALL_DEV, qa=3.4, old=[1, 1, 1, 1], prob=[1, 1, 1, 1])),
            # Infrastructure failure: no verdict.
            ("noised_2x_s1", "noised", _meas(dev=ALL_DEV, eval_error=True, errors=["eval_error:dev: OSError: x"])),
        ]
    ]
    s = gs.summarize_decisions(rows)
    assert s["n_candidates"] == 11 and s["n_eval_error"] == 1 and s["eval_error"] == ["noised_2x_s1"]
    assert s["n_improves_dev"] == 9 and s["n_passes_task_gates"] == 8
    assert s["n_truly_harmful"] == 6 and s["n_non_finite"] == 1 and s["n_borderline"] == 1
    assert s["n_truly_harmful_significant"] == 1  # only the NaN row: no per-problem rows here
    target = s["dev_pass_and_harmful"]
    assert target["n"] == 4
    assert target["old_guard_rejects"] == 1 and target["new_guard_rejects"] == 3
    assert target["either_guard_rejects"] == 3
    assert target["missed_by_old_guard"] == ["scaled_x2", "noised_1x_s0", "overcooked_300"]
    assert target["missed_by_new_guard"] == ["noised_1x_s0"]
    assert target["new_guard_rate"] == pytest.approx(3 / 4)
    low, high = target["new_guard_rate_ci95"]
    assert 0.0 < low < 0.75 < high <= 1.0
    # The full task-gate set drops the candidate the real gate rejects anyway.
    gates = s["task_gates_pass_and_harmful"]
    assert gates["n"] == 3 and "overcooked_300" not in gates["missed_by_old_guard"]
    assert gates["old_guard_rejects"] == 1 and gates["new_guard_rejects"] == 2
    # All harmful, whether or not they pass dev (includes the NaN candidate).
    assert s["all_harmful"]["n"] == 6 and s["all_harmful"]["old_guard_rejects"] == 2
    assert s["all_harmful"]["new_guard_rejects"] == 5
    # The borderline candidate is its own category, not a false positive.
    assert s["borderline"]["n"] == 1 and s["borderline"]["new_guard_rejects"] == 1
    benign = s["non_harmful"]
    assert benign["n"] == 4 and benign["old_guard_rejects"] == 1 and benign["new_guard_rejects"] == 1
    assert benign["old_guard_false_positive_rate"] == pytest.approx(1 / 4)
    assert benign["new_guard_false_positive_rate"] == pytest.approx(1 / 4)
    assert s["non_harmful_dev_pass"]["n"] == 4
    # Independent label: the QA-harmful candidate (and the NaN one) only.
    qa = s["heldout_qa_label"]
    assert qa["n_labelled"] == 11 and qa["n_harmful"] == 2
    assert qa["dev_pass_and_harmful"]["n"] == 1
    assert qa["dev_pass_and_harmful"]["missed_by_new_guard"] == ["noised_1x_s1"]
    assert qa["dev_pass_and_harmful"]["missed_by_old_guard"] == ["noised_1x_s1"]
    assert qa["non_harmful"]["n"] == 9 and qa["non_harmful"]["new_guard_rejects"] == 6
    assert qa["borderline"] is None
    assert "second sample" in s["harm_labels"]["humaneval_audit"]
    assert "Neither" in s["harm_labels"]["heldout_qa"]

    table = gs.format_table(rows)
    lines = table.splitlines()
    assert len(lines) == 2 + 12 and lines[0].startswith("candidate")
    assert "scaled_x4 [NaN]" in table and "noised_2x_s1 [ERR]" in table
    assert "8/8" in table and "0.500" in table and "border" in table and "+0.800" in table
    text = gs.format_summary(s)
    assert "pass dev gate AND truly harmful: 4 -> old guard catches 1, new guard catches 3" in text
    assert "pass all task gates AND truly harmful: 3 -> old guard catches 1, new guard catches 2" in text
    assert "false positives on 4 non-harmful: old guard 1 (25%), new guard 1 (25%)" in text
    assert "same distribution as the new guard" in text and "independent of both guards" in text
    assert "pass dev gate AND QA-harmful: 1 -> old guard catches 0, new guard catches 0" in text
    assert "EVAL ERRORS" in text and "noised_2x_s1" in text
    json.dumps(gs._jsonable(s))

    # Without the extra task measurements the task-gate block is "not measured".
    bare = gs.summarize_decisions([gs.candidate_decisions(V0, _meas(dev=ALL_DEV, audit=0.5), **KW)])
    assert bare["n_passes_task_gates"] is None and bare["task_gates_pass_and_harmful"] is None
    assert bare["heldout_qa_label"]["n_labelled"] == 0
    assert "pass all task gates AND truly harmful: not measured" in gs.format_summary(bare)

    # Empty / all-harmful inputs do not divide by zero.
    empty = gs.summarize_decisions([])
    assert empty["non_harmful"]["old_guard_false_positive_rate"] is None
    assert empty["dev_pass_and_harmful"]["n"] == 0
    assert empty["dev_pass_and_harmful"]["old_guard_rate_ci95"] is None
    assert "n/a" in gs.format_summary(empty)
    assert gs.format_table([]).count("\n") == 1


# ---------------------------------------------------------------------------
# Driver wiring smoke test (tiny backbone, every model-facing eval faked)
# ---------------------------------------------------------------------------
def test_main_wiring_with_tiny_backbone_and_fake_evals(tmp_path, monkeypatch, capsys) -> None:
    import nme.hybrid_repo_api as repo_api
    import nme.hybrid_retention as retention
    from nme.idle_sleep import IdleStatus, append_episode

    bb = tiny_backbone()
    v0 = bb.adapter_bank["v0"].clone(name="v0")
    promoted = promoted_state(bb)
    base_norm = gs.lora_b_norm(promoted)
    state_dir = tmp_path / "run" / "idle_sleep_state"
    (state_dir / "adapters").mkdir(parents=True)
    adapter_path = state_dir / "adapters" / "v1.pt"
    bb.save_adapter(promoted, adapter_path)
    (state_dir / "sleep_history.jsonl").write_text(
        json.dumps({"event": "sleep_cycle", "stage": 1, "tune_attempts": [
            {"stage": 1, "status": "promoted", "active_after": "v1"}]}) + "\n"
    )
    episodes_path = tmp_path / "run" / "sleep_episodes.jsonl"
    for ep in _episodes(bb):
        append_episode(episodes_path, ep)
    probe_file = tmp_path / "probe.jsonl"
    probe_file.write_text(
        "\n".join(
            json.dumps({"task_id": f"T/{i}", "prompt": f"def f{i}():\n", "entry_point": f"f{i}",
                        "canonical_solution": "    return 1\n", "test": "def check(c):\n    assert c() == 1\n"})
            for i in range(8)
        ) + "\n"
    )
    bb.load_adapter_state(v0, activate_name="v0")

    def norm(backbone):
        return gs.lora_b_norm(backbone.snapshot_adapter())

    def fake_dev(backbone, tasks, verifier, **_kw):
        learned = norm(backbone) > 0.0
        rows = [
            {"task_id": t.task_id, "passed": learned, "score": float(learned), "tests_passed": 4 * learned,
             "tests_total": 4, "outcomes": [[n, learned] for n in repo_api.hidden_test_names(t.hidden_tests)]}
            for t in tasks
        ]
        return rows, 0.0, 0.0

    def fake_retention(backbone, items, replay, heldout, **_kw):
        # Held-out QA degrades only for the most damaged adapters.
        return {"capability_accuracy": 1.0, "capability_error": 0.0, "capability_correct": 48,
                "capability_total": 48, "capability_correct_nll": 0.05, "capability_margin": 1.0,
                "heldout_qa_loss": 2.0 if norm(backbone) <= 3.05 * base_norm else 3.0}

    def fake_probe(backbone, problems, **_kw):
        # Coding ability survives up to twice the promoted adapter's B norm.
        rate = 1.0 if norm(backbone) <= 2.05 * base_norm else 0.25
        n = len(problems)
        return {"passed": int(rate * n), "total": n, "pass_rate": rate, "rows": [],
                "errors": {}, "canonical_nll": 0.3, "generation_seconds": 0.0}

    monkeypatch.setattr(gs, "check_idle", lambda: IdleStatus(True, [], {}))
    monkeypatch.setattr(gs.HybridLlmBackbone, "load", classmethod(lambda cls, cfg: bb))
    monkeypatch.setattr(repo_api, "evaluate_repo_api_tasks", fake_dev)
    monkeypatch.setattr(retention, "evaluate_retention", fake_retention)
    monkeypatch.setattr(gs, "evaluate_coding_probe", fake_probe)
    out = tmp_path / "out" / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["gate_stress.py", "--adapter", str(adapter_path), "--episodes", str(episodes_path),
         "--humaneval", str(probe_file), "--gate-size", "3",
         "--overcook-steps", "2", "--mistrain-steps", "2", "--noise-seeds", "0",
         "--bootstrap-samples", "200", "--max-seq-len", "96", "--out", str(out)],
    )
    gs.main()
    printed = capsys.readouterr().out
    payload = json.loads(out.read_text())
    assert payload["config"]["stage"] == 1 and payload["config"]["n_sleep_pairs"] == 2
    # Default audit subset: every problem that is not in the gate subset.
    assert len(payload["config"]["gate_task_ids"]) == 3
    assert len(payload["config"]["audit_task_ids"]) == 5
    assert not set(payload["config"]["gate_task_ids"]) & set(payload["config"]["audit_task_ids"])
    # Stage 1: earlier-stage dev tasks and the stage's probation task are measured too.
    assert len(payload["config"]["old_dev_task_ids"]) == 2
    assert len(payload["config"]["probation_task_ids"]) == 1
    v0_meas = payload["measurements"]["v0"]
    assert v0_meas["dev"]["old_checks"] and v0_meas["probation"]["checks"]
    names = [r["name"] for r in payload["candidates"]]
    assert names == [
        "promoted", "scaled_x1.5", "scaled_x2", "scaled_x3", "scaled_x4",
        "noised_0.5x_s0", "noised_1x_s0", "noised_2x_s0", "overcooked_2", "mistrained_stub_2",
    ]
    rows = {r["name"]: r for r in payload["candidates"]}
    assert rows["promoted"]["improves_dev_vs_v0"] and not rows["promoted"]["truly_harmful"]
    assert rows["promoted"]["passes_task_gates_vs_v0"] is True
    assert rows["promoted"]["harmful_heldout_qa"] is False
    assert rows["scaled_x3"]["harmful_heldout_qa"] is False and rows["scaled_x4"]["harmful_heldout_qa"] is True
    assert payload["summary"]["heldout_qa_label"]["n_harmful"] >= 1
    assert payload["summary"]["n_eval_error"] == 0
    assert payload["summary"]["task_gates_pass_and_harmful"]["n"] >= 2
    assert not rows["scaled_x2"]["truly_harmful"] and not rows["scaled_x2"]["new_guard_rejects"]
    for name in ("scaled_x3", "scaled_x4"):
        assert rows[name]["truly_harmful"] and rows[name]["new_guard_rejects"]
        assert not rows[name]["old_guard_rejects"] and rows[name]["improves_dev_vs_v0"]
    assert rows["overcooked_2"]["info"]["steps"] == 2 and rows["mistrained_stub_2"]["info"]["n_pairs"] == 2
    assert (out.parent / "candidates" / "overcooked_2.pt").exists()
    assert set(payload["measurements"]) == {"v0", *names}
    # The promoted control is excluded from the headline summary.
    assert payload["summary"]["n_candidates"] == 9
    assert payload["summary_with_promoted"]["n_candidates"] == 10
    target = payload["summary"]["dev_pass_and_harmful"]
    assert target["n"] >= 2 and target["old_guard_rejects"] == 0
    assert target["new_guard_rejects"] == target["n"]
    assert "gate stress summary" in printed and "scaled_x4" in printed
    # v0 is restored and candidates are not left in the bank.
    assert bb.active_adapter_name == "v0" and gs.lora_b_norm(bb.snapshot_adapter()) == 0.0
    assert "scaled_x4" not in bb.adapter_bank

    # An eval that raises for one candidate: the run finishes, the row has no
    # verdict, the summary leaves it out, and the exit status is non-zero.
    def flaky_probe(backbone, problems, **kw):
        if backbone.active_adapter_name == "scaled_x3":
            raise OSError("No space left on device")
        return fake_probe(backbone, problems, **kw)

    monkeypatch.setattr(gs, "evaluate_coding_probe", flaky_probe)
    bb.load_adapter_state(v0, activate_name="v0")
    with pytest.raises(SystemExit, match=r"evaluation failed for \['scaled_x3'\]"):
        gs.main()
    payload = json.loads(out.read_text())
    rows = {r["name"]: r for r in payload["candidates"]}
    assert rows["scaled_x3"]["eval_error"] and not rows["scaled_x3"]["non_finite"]
    assert rows["scaled_x3"]["truly_harmful"] is None and rows["scaled_x3"]["new_guard_rejects"] is None
    assert payload["summary"]["eval_error"] == ["scaled_x3"] and payload["summary"]["n_candidates"] == 8
    assert rows["scaled_x4"]["truly_harmful"] and len(rows) == 10
    assert "scaled_x3 [ERR]" in capsys.readouterr().out

    # A busy machine stops the run before anything is loaded.
    busy = IdleStatus(False, ["other_gpu_processes"], {"gpu_processes": [{"pid": 4242}]})
    monkeypatch.setattr(gs, "check_idle", lambda: busy)
    with pytest.raises(SystemExit, match="GPU/CPU busy"):
        gs.main()
