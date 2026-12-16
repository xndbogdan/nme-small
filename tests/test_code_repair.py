"""Tests for the unit-tested Python expression-repair hybrid benchmark."""

from __future__ import annotations

import numpy as np

from nme.code_repair import (
    CODE_ACTIONS,
    CODE_FEATURE_DIM,
    BinaryBottleneckAdapter,
    CodeAdapterConfig,
    CodeAdapterFixedPolicy,
    adapter_bce,
    apply_code_adapter_edit,
    evaluate_code_adapter_policy,
    evaluate_code_hindsight,
    evaluate_code_retrieval_bank,
    make_code_repair_task,
    make_instance,
    pretrain_code_backbone,
    run_code_adapter_episode_hindsight,
    task_arrays,
    train_code_bank_heads,
    verify_patch,
)


def test_expression_verifier_accepts_correct_patch_and_rejects_wrong_patch() -> None:
    rng = np.random.default_rng(0)
    inst = make_instance(rng, ("*", "-"), (3, 7))
    assert inst.features.shape == (CODE_FEATURE_DIM,)
    assert np.all(np.isfinite(inst.features))
    correct = 0 if inst.label >= 0.5 else 1
    assert verify_patch(inst, correct) is True
    assert verify_patch(inst, 1 - correct) is False
    # The correct choice is also verified on the visible-equivalent labels.
    task = make_code_repair_task(
        np.random.default_rng(1), ops_pool=("*", "-"), const_range=(3, 7),
        n_train=8, n_val=4, n_test=4, n_hidden=4,
    )
    Xtr, ytr = task_arrays(task, "train")
    assert Xtr.shape == (8, CODE_FEATURE_DIM)
    assert set(np.unique(ytr)).issubset({0.0, 1.0})


def test_code_backbone_pretrain_transform_and_save_load(tmp_path) -> None:
    backbone, source_tasks, history = pretrain_code_backbone(
        width=8, steps=6, n_tasks=2, task_seed=3, log_every=3,
    )
    assert backbone.width == 8 and len(source_tasks) == 2
    assert history["loss"] and np.isfinite(history["loss"][-1]["bce"])
    X, _ = task_arrays(source_tasks[0], "train")
    H = backbone.transform(X)
    assert H.shape == (len(X), 8) and np.all(np.isfinite(H))
    path = tmp_path / "code_backbone.npz"
    backbone.save(path)
    loaded = type(backbone).load(path)
    assert np.allclose(loaded.transform(X), H)


def test_binary_bottleneck_adapter_bce_rank_and_snapshot() -> None:
    backbone, source_tasks, _ = pretrain_code_backbone(
        width=8, steps=4, n_tasks=2, task_seed=5, log_every=4,
    )
    X, y = task_arrays(source_tasks[0], "train")
    H = backbone.transform(X)
    adapter = backbone.make_adapter(np.random.default_rng(6), max_rank=3, initial_rank=0)
    logits0 = adapter.logits(H).copy()
    assert adapter.add_rank(1, np.random.default_rng(7)) == 1
    assert np.allclose(adapter.logits(H), logits0)  # zero outgoing weight
    loss0 = adapter.train_steps(H, y, 1, lr=0.03)
    assert np.isfinite(loss0) and np.isfinite(adapter_bce(adapter, backbone, source_tasks[0], "val"))
    snap = adapter.snapshot()
    saved = adapter.logits(H).copy()
    adapter.l2 = 1e-2
    adapter.freeze_linear = True
    adapter.train_steps(H, y, 3, lr=0.03)
    adapter.restore(snap)
    assert adapter.l2 == 1e-4 and adapter.freeze_linear is False
    assert np.allclose(adapter.logits(H), saved)
    imp = adapter.rank_importance(H)
    assert imp.shape == (1,) and np.all(imp >= 0.0)
    assert adapter.prune_rank(1, H) == 1 and adapter.rank == 0


def test_code_adapter_episodes_hindsight_and_retrieval_summary() -> None:
    backbone, source_tasks, _ = pretrain_code_backbone(
        width=8, steps=4, n_tasks=2, task_seed=9, log_every=4,
    )
    task = make_code_repair_task(
        np.random.default_rng(10), ops_pool=("*", "-"), const_range=(3, 7),
        n_train=24, n_val=8, n_test=6, n_hidden=4,
    )
    cfg = CodeAdapterConfig(horizon=3, train_steps=4, max_rank=3, sleep_retrain_steps=2)
    for name in ("tune", "rank_up", "rank_down", "l2_up", "l2_down", "freeze_linear", "sleep", "stop"):
        s = evaluate_code_adapter_policy(
            CodeAdapterFixedPolicy(name), cfg, backbone, [task], evaluate_test=True
        )
        assert 0.0 <= s["mean_test_pass_rate"] <= 1.0
        assert set(s["action_distribution"]) == set(CODE_ACTIONS)
    h = evaluate_code_hindsight(cfg, backbone, [task], evaluate_test=True)
    assert "mean_test_pass_rate" in h and 0.0 <= h["mean_test_pass_rate"] <= 1.0
    tr = run_code_adapter_episode_hindsight(
        task, backbone, cfg, init_rng=np.random.default_rng(11),
        evaluate_test=True, record_trace=True,
    )
    assert tr["actions"].size >= 1 and "pass_rate" in tr["test_metrics"]
    bank = train_code_bank_heads(backbone, source_tasks, steps=4, seed=0)
    ret = evaluate_code_retrieval_bank(backbone, bank, [task], evaluate_test=True)
    assert "mean_test_pass_rate" in ret and ret["mean_steps"] == 0.0
