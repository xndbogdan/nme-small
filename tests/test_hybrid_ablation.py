"""CPU checks for the pre-paper replay/anchor ablation script helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "hybrid_ablation_replay_anchor.py"
    spec = importlib.util.spec_from_file_location("hybrid_ablation_replay_anchor", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeBackbone:
    def format_sft_pair(self, messages, completion):
        return (messages[-1]["content"], str(completion))


def test_ablation_retention_ctx_and_question() -> None:
    abl = _load_script()
    ctx = abl._build_retention_ctx(_FakeBackbone())
    assert len(ctx["capability_items"]) == 48
    assert len(ctx["replay_pairs"]) == 12
    assert len(ctx["heldout_pairs"]) == 12
    prompt, completion = ctx["replay_pairs"][0]
    assert prompt and completion
    doc = (abl.__doc__ or "").lower()
    assert "static joint" in doc and "replay" in doc and "anchor" in doc
    assert "no gating" in doc


def test_stagewise_ablation_verified_pairs_helper() -> None:
    import json
    import sys

    root = Path(__file__).resolve().parents[1]
    scripts = str(root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import hybrid_ablation_stagewise as stagewise
    from nme.hybrid_continual import make_continual_bugfix_suite

    ref = json.loads((root / "results" / "hybrid_continual" / "qwen25_coder_14b" / "summary.json").read_text())

    class _Fake:
        def format_sft_pair(self, messages, completion):
            return (messages[-1]["content"], str(completion))

    pairs = stagewise._verified_stage_pairs(_Fake(), ref, make_continual_bugfix_suite())
    assert sorted(pairs) == [0, 1, 2, 3]
    assert all(len(pairs[s]) == 4 for s in range(4))
    prompt, completion = pairs[0][0]
    assert "clamp_value" in prompt and completion.startswith("```python\n") and "<eos>" not in completion
