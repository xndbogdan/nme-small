from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from nme.adapter_compose import adapter_delta, block_scale, slice_block, stack_blocks
from nme.hybrid_backbone import AdapterState


def _state(rank: int, alpha: float, seed: int, name: str, keys=("l0", "l1")) -> AdapterState:
    gen = torch.Generator().manual_seed(seed)
    layers = {
        k: (torch.randn(rank, 5, generator=gen), torch.randn(3, rank, generator=gen)) for k in keys
    }
    return AdapterState(rank=rank, alpha=alpha, layers=layers, name=name)


def _grow(state: AdapterState, k: int, seed: int) -> AdapterState:
    """What LoraLinearWrapper.grow_rank + a tune of the new block produce:
    old B rescaled by new_rank/old_rank, a new block, alpha unchanged."""
    gen = torch.Generator().manual_seed(seed)
    r = state.rank
    layers = {}
    for key, (a, b) in state.layers.items():
        a_new = torch.cat([a, torch.randn(k, a.shape[1], generator=gen)], dim=0)
        b_new = torch.cat([b * (r + k) / r, torch.randn(b.shape[0], k, generator=gen)], dim=1)
        layers[key] = (a_new, b_new)
    return AdapterState(rank=r + k, alpha=state.alpha, layers=layers, name="grown")


def test_slice_block_keeps_each_block_contribution() -> None:
    v1 = _state(4, 8.0, 0, "v1")
    grown = _grow(v1, 4, 1)
    old = slice_block(grown, 0, 4)
    new = slice_block(grown, 4, 8)
    assert old.rank == new.rank == 4
    assert block_scale(old) == block_scale(new) == block_scale(grown) == 1.0
    for key in v1.layers:
        # The frozen stage-A block of a grown adapter is exactly stage A.
        assert torch.allclose(adapter_delta(old, key), adapter_delta(v1, key), atol=1e-5)
        assert torch.allclose(
            adapter_delta(old, key) + adapter_delta(new, key), adapter_delta(grown, key), atol=1e-5
        )
    with pytest.raises(ValueError):
        slice_block(grown, 4, 9)
    with pytest.raises(ValueError):
        slice_block(grown, 3, 3)


def test_stack_blocks_sums_deltas_across_scales() -> None:
    a = _state(4, 8.0, 2, "a")  # scale 2
    b = slice_block(_grow(_state(4, 8.0, 3, "x"), 4, 4), 4, 8)  # scale 1
    c = _state(2, 1.0, 5, "c")  # scale 0.5
    stacked = stack_blocks([a, b, c])
    assert stacked.rank == 10 and block_scale(stacked) == 1.0
    for key in a.layers:
        want = adapter_delta(a, key) + adapter_delta(b, key) + adapter_delta(c, key)
        assert torch.allclose(adapter_delta(stacked, key), want, atol=1e-4)
    one = stack_blocks([a])
    for key in a.layers:
        assert torch.allclose(adapter_delta(one, key), adapter_delta(a, key), atol=1e-5)


def test_stack_blocks_empty_is_the_base_and_checks_layers() -> None:
    a = _state(4, 8.0, 2, "a")
    empty = stack_blocks([], template=a)
    assert empty.rank == 0
    for key, (A, B) in empty.layers.items():
        assert tuple(A.shape) == (0, 5) and tuple(B.shape) == (3, 0)
        assert torch.count_nonzero(adapter_delta(empty, key)) == 0
    with pytest.raises(ValueError):
        stack_blocks([])
    with pytest.raises(ValueError):
        stack_blocks([a, _state(4, 8.0, 2, "z", keys=("l0", "l9"))])


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compose_adapters_eval.py"
    spec = importlib.util.spec_from_file_location("compose_adapters_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_compose_eval_block_specs_modes_and_routes() -> None:
    mod = _load_script()
    assert mod.parse_block("0=a/v1.pt") == (0, Path("a/v1.pt"), None)
    assert mod.parse_block("1=a/s1_t0.pt:4:8") == (1, Path("a/s1_t0.pt"), (4, 8))
    with pytest.raises(ValueError):
        mod.parse_block("a/v1.pt")
    assert mod.parse_modes("base,sum,oracle,only:1", {0, 1}) == ["base", "sum", "oracle", "only:1"]
    for bad in ("router", "only:2", "only:x"):
        with pytest.raises(ValueError):
            mod.parse_modes(bad, {0, 1})
    assert mod.route("base", 1, [0, 1]) == ()
    assert mod.route("sum", 1, [0, 1]) == (0, 1)
    assert mod.route("oracle", 1, [0, 1]) == (1,)
    assert mod.route("oracle", 1, [0]) == ()
    assert mod.route("only:0", 1, [0, 1]) == (0,)
    rows = [
        {"stage": 0, "tests_passed": 3, "tests_total": 4},
        {"stage": 1, "tests_passed": 1, "tests_total": 4},
        {"stage": 0, "tests_passed": 4, "tests_total": 4},
    ]
    assert mod.checks_by_stage(rows) == {"0": [7, 8], "1": [1, 4]}

    # Batch partners are per stage and the same in every mode.
    from types import SimpleNamespace as NS

    tasks = [NS(task_id=f"t{i}", stage=s) for i, s in enumerate((0, 0, 0, 1, 1, 1))]
    for mode in ("base", "sum", "oracle", "only:0"):
        groups = mod.batch_groups(mode, tasks, [0, 1])
        assert [[t.task_id for t in g] for g in groups.values()] == [
            ["t0", "t1", "t2"], ["t3", "t4", "t5"]
        ]
    assert list(mod.batch_groups("oracle", tasks, [0, 1])) == [("locked", 0, (0,)), ("locked", 1, (1,))]
    assert list(mod.batch_groups("sum", tasks, [0, 1])) == [
        ("locked", 0, (0, 1)), ("locked", 1, (0, 1))
    ]
    # Splits are batched apart too.
    splits = ["dev", "locked", "locked", "dev", "dev", "locked"]
    assert list(mod.batch_groups("base", tasks, [0, 1], splits)) == [
        ("dev", 0, ()), ("locked", 0, ()), ("dev", 1, ()), ("locked", 1, ()),
    ]


def test_compose_eval_splits() -> None:
    from nme.hybrid_repo_api import make_repo_api_extra_dev, make_repo_api_suite

    mod = _load_script()
    assert mod.parse_splits("dev,extra_dev,probation,locked") == list(mod.SPLITS)
    for bad in ("", "train", "dev,stream"):
        with pytest.raises(ValueError):
            mod.parse_splits(bad)
    suite, extra = make_repo_api_suite(), make_repo_api_extra_dev()
    pairs = mod.split_tasks(suite, extra, ["dev", "extra_dev", "probation", "locked"], [0, 1])
    counts = {}
    for split, task in pairs:
        counts[(split, int(task.stage))] = counts.get((split, int(task.stage)), 0) + 1
    assert counts == {
        ("dev", 0): 2, ("dev", 1): 2, ("extra_dev", 0): 4, ("probation", 0): 1,
        ("probation", 1): 1, ("locked", 0): 3, ("locked", 1): 3,
    }
    assert len({t.task_id for _s, t in pairs}) == len(pairs)
    rows = [
        {"split": "dev", "stage": 0, "tests_passed": 3, "tests_total": 4},
        {"split": "locked", "stage": 1, "tests_passed": 4, "tests_total": 4},
    ]
    assert mod.checks_by_split(rows) == {"dev": {"0": [3, 4]}, "locked": {"1": [4, 4]}}


def test_composed_adapter_matches_summed_wrapper_outputs() -> None:
    """The real LoRA layer: base + stacked blocks == base + each block's own output."""
    from nme.hybrid_backbone import LoraLinearWrapper

    torch.manual_seed(0)
    base = torch.nn.Linear(5, 3)

    def wrapper_out(state, x):
        w = LoraLinearWrapper(base, "l0", rank=4, alpha=8.0)
        a, b = state.layers["l0"]
        w.set_adapter(a, b, alpha=float(state.alpha))
        with torch.no_grad():
            return w(x)

    x = torch.randn(7, 5)
    with torch.no_grad():
        y0 = base(x)
    v1 = _state(4, 8.0, 0, "v1", keys=("l0",))
    grown = _grow(v1, 4, 1)
    grown.layers = {"l0": grown.layers["l0"]}
    stage_a = slice_block(grown, 0, 4)
    stage_b = slice_block(grown, 4, 8)
    other = _state(2, 1.0, 9, "c", keys=("l0",))
    # The stage-A block cut from the grown adapter acts exactly like v1.
    assert torch.allclose(wrapper_out(stage_a, x), wrapper_out(v1, x), atol=1e-5)
    # Stacking adds the blocks' contributions, whatever their scales.
    want = y0 + sum(wrapper_out(blk, x) - y0 for blk in (stage_a, stage_b, other))
    assert torch.allclose(wrapper_out(stack_blocks([stage_a, stage_b, other]), x), want, atol=1e-4)
    # The grown adapter itself equals its two stacked blocks.
    assert torch.allclose(wrapper_out(stack_blocks([stage_a, stage_b]), x), wrapper_out(grown, x), atol=1e-4)
    # The empty stack is the base layer.
    assert torch.allclose(wrapper_out(stack_blocks([], template=v1), x), y0, atol=1e-6)
