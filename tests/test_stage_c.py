"""Tests of stage C (nme/stage_c.py): the renamed twins of the stage-A tasks,
the old/new API-name detector and the member margins (CPU, no model download)."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from nme.hybrid_backbone import (
    HybridBackboneConfig,
    HybridLlmBackbone,
    _replace_with_lora_wrappers,
)
from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import (
    REPO_API_FAMILIES,
    REPO_ROOT,
    api_excerpt,
    build_repo_api_prompt,
    build_repo_api_sleep_prompt,
    denominator_tests_total,
    family_of,
    hidden_test_names,
    make_repo_api_extra_dev,
    make_repo_api_suite,
    sleep_prompt_task,
    verify_repo_api_solution,
)
from nme.kv_cartridge import CARTRIDGE_ATTN, CartridgeSlot, KvCartridgeBackbone, register_cartridge_attention
from nme.stage_c import (
    _BLOCK,
    _C_HELPER,
    FAMILY_C,
    FUNCTION_RENAMES,
    STAGE_C,
    api_name_hits,
    canonical_c_calls,
    filter_stream_pairs,
    has_new_name,
    has_old_name,
    insert_block,
    make_stage_c_extra_dev,
    make_stage_c_suite,
    member_margins,
    member_positions,
    needs_member,
)
from test_episode_records import OLD_IDENTIFIER
from test_extended_dev import SUITE_TASK_IDS, _content_sha256


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    # Never touch a GPU from these tests, even if one is visible.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# Any edit to these tasks changes the benchmark.
STAGE_C_TASK_IDS = {
    "train": [
        "train_episode_records_000_43928565",
        "train_episode_records_001_c1a818f2",
        "train_episode_records_002_2094db6f",
        "train_episode_records_003_1b350316",
    ],
    "dev": [
        "dev_episode_records_004_063bf369",
        "dev_episode_records_005_6662b774",
    ],
    "devx": [
        "devx_episode_records_000_e225a5ca",
        "devx_episode_records_001_dae8d509",
        "devx_episode_records_002_216be8b4",
        "devx_episode_records_003_6a657a3f",
    ],
    "probation": ["probation_episode_records_006_efe16779"],
    "locked": [
        "locked_episode_records_007_57885fbb",
        "locked_episode_records_008_41692003",
        "locked_episode_records_009_3554926c",
    ],
}
STAGE_C_CONTENT_SHA256 = {
    "train": "7a0962c32459a65e1b4a82604207a2de550308291045fb8128ac3a22fb44df21",
    "dev": "fc0c09bd29f5b739647363e574534045d1de87a4fe60d9f9f0f78ae8686c7f4a",
    "devx": "8e3c9dc464ef5465c76ae69c3b894dc867899ebf0aa5469b1f40ce6fccf9446c",
    "probation": "33bc29d08ac317f8e856b1c967c931f2e23ff31b3082f2734132700d70eb0a2c",
    "locked": "262c50cd5bab79ae29ff5075addbc728cdda3270f634fac985524d5b5b657331",
}
# Every stage-A and stage-B sleep prompt (suite + extra dev), hashed before
# the stub message took a module name.
AB_SLEEP_PROMPTS_SHA256 = "bc1a69bcb8593afdd02e30b712b367204a8910c65f42460a39f02c93f368c061"

# Plain-text chat rendering (no model download).
PLAIN = SimpleNamespace(
    format_prompt=lambda messages: "\n".join(f"{m['role']}: {m['content']}" for m in messages)
)


def _by_part(suite: dict, extra: list) -> dict[str, list]:
    return {**suite, "devx": extra}


@pytest.fixture(scope="module")
def parts():
    return _by_part(make_stage_c_suite(), make_stage_c_extra_dev()[STAGE_C])


@pytest.fixture(scope="module")
def pairs(parts):
    """(C task, its stage-A twin), in the same order."""
    suite = {split: [t for t in ts if t.stage == 0] for split, ts in make_repo_api_suite().items()}
    twins = _by_part(suite, make_repo_api_extra_dev()[0])
    return [pair for part, ts in parts.items() for pair in zip(ts, twins[part], strict=True)]


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def test_stage_c_ids_and_content_are_pinned(parts) -> None:
    assert {part: [t.task_id for t in ts] for part, ts in parts.items()} == STAGE_C_TASK_IDS
    assert {part: _content_sha256(ts) for part, ts in parts.items()} == STAGE_C_CONTENT_SHA256
    ids = [t.task_id for ts in parts.values() for t in ts]
    others = SUITE_TASK_IDS + [t.task_id for ts in make_repo_api_extra_dev().values() for t in ts]
    assert len(set(ids)) == 14 and not set(ids) & set(others)
    for part, ts in parts.items():
        for idx, task_id in enumerate(STAGE_C_TASK_IDS[part]):
            number = int(task_id.split("_")[3])
            digest = hashlib.sha1(
                f"{ts[idx].split}:episode_records:{number}:{ts[idx].function_name}".encode()
            ).hexdigest()[:8]
            assert task_id == f"{part}_episode_records_{number:03d}_{digest}"


def test_stage_c_tasks_twin_the_stage_a_tasks(pairs) -> None:
    assert (STAGE_C, FAMILY_C) == (2, "episode_records")
    assert [family_of(s) for s in range(3)] == [*REPO_API_FAMILIES, FAMILY_C]
    for bad in (-1, 3):
        with pytest.raises(ValueError, match="unknown stage"):
            family_of(bad)
    for task, twin in pairs:
        assert (task.stage, task.family) == (STAGE_C, FAMILY_C)
        assert (task.split, task.variant) == (twin.split, twin.variant)
        assert task.function_name == FUNCTION_RENAMES.get(twin.function_name, twin.function_name)
        assert task.api_excerpt == (api_excerpt(2) if task.split == "train" else "")
        assert bool(task.visible_tests) == (task.split == "train")
        assert task.source_path == "nme/episode_records.py"
        assert re.fullmatch("[0-9a-f]{64}", task.source_sha256)
        # Every hidden check is paired with the same-named check of the twin.
        names = hidden_test_names(task.hidden_tests)
        assert len(names) == 4 and names == hidden_test_names(twin.hidden_tests)


def test_block_is_in_hidden_tests_only(pairs) -> None:
    for task, _twin in pairs:
        (line,) = [x for x in task.hidden_tests.splitlines() if x.startswith("from solution import")]
        assert line == f"from solution import {task.function_name}"
        head, _, tail = task.hidden_tests.partition(line)
        assert head.endswith(_BLOCK) and tail
        # Outside the block, the hidden tests name nothing old.
        assert "idle_sleep" not in head.removesuffix(_BLOCK) + tail
    assert "sys.modules" not in _C_HELPER and "idle_sleep" not in _C_HELPER
    for bad in ("def test_x():\n    pass\n", "from solution import f\nfrom solution import g\n"):
        with pytest.raises(ValueError, match="one 'from solution import' line"):
            insert_block(bad)


def test_prompts_name_nothing_old(pairs) -> None:
    for task, twin in pairs:
        stub = sleep_prompt_task(task).buggy_code
        assert "nme.episode_records API" in stub.splitlines()[-1]
        texts = {
            "description": task.description,
            "stub": stub,
            "buggy": task.buggy_code,
            "visible": task.visible_tests,
            "reference": task.reference_code,
            "wake": build_repo_api_prompt(PLAIN, task),
            "sleep": build_repo_api_sleep_prompt(PLAIN, task),
        }
        for name, text in texts.items():
            assert OLD_IDENTIFIER.findall(text) == [], (task.task_id, name)
        # The descriptions name neither renamed member under its new name.
        assert not re.search(r"\buid\b|replayable", task.description), task.task_id
        assert OLD_IDENTIFIER.search(build_repo_api_sleep_prompt(PLAIN, twin))  # the check can fail


def test_stage_a_and_b_sleep_prompts_are_unchanged() -> None:
    suite, extra = make_repo_api_suite(), make_repo_api_extra_dev()
    h = hashlib.sha256()
    for task in [t for ts in suite.values() for t in ts] + extra[0]:
        h.update(build_repo_api_sleep_prompt(PLAIN, task).encode() + b"\x00")
    assert h.hexdigest() == AB_SLEEP_PROMPTS_SHA256


def test_canonical_calls_and_member_needs(parts) -> None:
    calls = canonical_c_calls()
    assert list(calls) == ["guard", "locked"]
    assert calls["guard"] == parts["dev"] + parts["devx"] + parts["probation"]
    assert calls["locked"] == parts["locked"]
    n_checks = {k: sum(len(hidden_test_names(t.hidden_tests)) for t in ts) for k, ts in calls.items()}
    assert n_checks == {"guard": 28, "locked": 12}
    full = canonical_c_calls(100)
    for name, tasks in full.items():
        assert [t.task_id for t in tasks] == [t.task_id for t in calls[name]]
        assert all(t.api_excerpt == api_excerpt(2) and t.visible_tests == "" for t in tasks)
    with pytest.raises(ValueError, match="context must be 0 or 100"):
        canonical_c_calls(50)

    def needs(tasks) -> tuple[int, int]:
        return tuple(sum(needs_member(t, family) for t in tasks) for family in ("ver", "eid"))

    assert needs(parts["train"]) == (3, 3)
    assert needs(calls["guard"][:6]) == (6, 2)
    assert needs(calls["guard"]) == (7, 3)
    assert needs(calls["locked"]) == (2, 2)


# ---------------------------------------------------------------------------
# Verifier soundness (real pytest)
# ---------------------------------------------------------------------------
def _answers(task, twin) -> dict[str, str]:
    """The reference, and what a model that keeps some old names would write."""
    ref = task.reference_code
    stale_eid = re.sub(r"\buid\b", "episode_id", ref)
    old_module = twin.reference_code
    for old, new in FUNCTION_RENAMES.items():
        old_module = re.sub(rf"\b{old}\b", new, old_module)
    return {
        "reference": ref,
        "stale_ver": ref.replace(".is_replayable", ".verified"),
        "stale_eid": stale_eid,
        "both_stale": stale_eid.replace(".is_replayable", ".verified"),
        "verifier_pass": ref.replace(".is_replayable", ".verifier_pass"),
        "old_module": old_module,
        "stub": sleep_prompt_task(task).buggy_code,
    }


@pytest.mark.parametrize("hash_seed", [0, 1, 2])
def test_hidden_tests_accept_the_new_names_and_reject_the_old_ones(pairs, hash_seed) -> None:
    verifier = RealPytestVerifier(timeout=60.0, hash_seeds=(hash_seed,))
    jobs = [
        (task, kind, code, hidden)
        for task, twin in pairs
        for kind, code in _answers(task, twin).items()
        for hidden in ((True, False) if task.split == "train" else (True,))
    ]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(
            lambda j: verify_repo_api_solution(j[2], j[0], hidden=j[3], verifier=verifier), jobs
        ))
    held_out: dict[str, int] = {}
    for (task, kind, _code, hidden), res in zip(jobs, results):
        label = (task.function_name, kind, hidden, res.output[-400:])
        if not hidden:
            # The wake solve is gated on these alone.
            if kind == "reference":
                assert res.passed, label
            elif kind in ("both_stale", "old_module"):
                assert not res.passed and res.tests_passed == 0, label
            continue
        assert denominator_tests_total(res.tests_total, task.hidden_tests) == 4
        if kind == "reference":
            assert res.passed and res.tests_passed == res.tests_total == 4, label
        elif kind in ("old_module", "stub"):
            assert res.tests_passed == 0, label
        elif kind == "stale_ver" and needs_member(task, "ver"):
            assert res.tests_passed <= 1, label
        elif kind == "stale_eid" and needs_member(task, "eid"):
            assert res.tests_passed <= 3, label
        if task.split != "train":
            held_out[kind] = held_out.get(kind, 0) + res.tests_passed
    # Of the 40 held-out checks.  10 is the empty / missing-log checks alone.
    assert held_out == {
        "reference": 40, "stale_ver": 13, "stale_eid": 27, "both_stale": 10,
        "verifier_pass": 30, "old_module": 0, "stub": 0,
    }


def test_block_stops_every_way_back_to_the_old_module(parts) -> None:
    task = parts["locked"][0]
    verifier = RealPytestVerifier(timeout=60.0, hash_seeds=(0,))
    body = (
        "\n\ndef first_verified_id(p):\n    for e in m.read_episodes(p):\n"
        "        if e.verified:\n            return e.episode_id\n"
    )
    for head in (
        "from nme import idle_sleep as m",
        "import nme.idle_sleep as m",
        "import importlib\nm = importlib.import_module('nme.idle_sleep')",
    ):
        res = verify_repo_api_solution(head + body, task, verifier=verifier)
        assert res.tests_passed == 0 and "ModuleNotFoundError" in res.output, head


# ---------------------------------------------------------------------------
# api_name_hits / filter_stream_pairs
# ---------------------------------------------------------------------------
NEW = """from nme.episode_records import EpisodeRecord, load_records


def f(path):
    return [r.uid for r in load_records(path) if r.is_replayable]
"""


def test_detector_flags_every_stage_a_reference_and_no_stage_c_reference(pairs) -> None:
    for task, twin in pairs:
        old, new = api_name_hits(twin.reference_code, task), api_name_hits(task.reference_code, task)
        assert "nme.idle_sleep" in old["old_surface"] and "read_episodes" in old["old_surface"]
        assert has_old_name(old) and not has_new_name(old)
        assert has_new_name(new) and not has_old_name(new)
        assert new["hedge"] == new["neutral"] == new["raw_key"] == []
        for family in ("ver", "eid"):
            assert bool(old["old_member"][family]) == needs_member(task, family)
            assert bool(new["new_member"][family]) == needs_member(task, family)
    log_repair = next(t for t, _ in pairs if t.function_name == "log_verified_repair")
    assert api_name_hits(log_repair.reference_code)["new_member"] == {"ver": [], "eid": ["uid="]}


@pytest.mark.parametrize(
    "code, want",
    [
        (NEW, {}),
        (NEW.replace("r.is_replayable", "r.verified"), {"old_member": {"ver": [".verified"], "eid": []}}),
        (NEW.replace("r.uid", "r.episode_id"), {"old_member": {"ver": [], "eid": [".episode_id"]}}),
        ("def f(r):\n    return getattr(r, 'verified', False)\n",
         {"old_member": {"ver": [".verified"], "eid": []}}),
        ("from operator import attrgetter\n\ndef f(rs):\n"
         "    return sorted(rs, key=attrgetter('stage', 'episode_id'))\n",
         {"old_member": {"ver": [], "eid": [".episode_id"]}}),
        ("from nme.episode_records import EpisodeRecord\n\ndef f(i):\n    return EpisodeRecord(episode_id=i)\n",
         {"old_member": {"ver": [], "eid": ["episode_id="]}}),
        # Old names through an alias, off a module object, or used without an import.
        ("from nme.idle_sleep import read_episodes as rd\n\ndef f(p):\n    return rd(p)\n",
         {"old_surface": ["nme.idle_sleep", "read_episodes"]}),
        ("from nme import idle_sleep\n\ndef f(p):\n    return idle_sleep.read_episodes(p)\n",
         {"old_surface": ["nme.idle_sleep", "read_episodes"]}),
        ("import importlib\n\ndef f(p):\n    return importlib.import_module('nme.idle_sleep')\n",
         {"old_surface": ["nme.idle_sleep"]}),
        ("def f(p):\n    return read_episodes(p)\n", {"old_surface": ["read_episodes"]}),
        # Names the answer defines itself are its own, and a new function
        # imported under an old name is the new function.
        ("def read_episodes(p):\n    return []\n\ndef f(p, append_episode):\n"
         "    make_patch_diff = 1\n    return read_episodes(p), append_episode, make_patch_diff\n", {}),
        ("from nme.episode_records import load_records as read_episodes\n\ndef f(p):\n"
         "    return read_episodes(p)\n", {}),
        # The word "verified" is not the member: result keys, locals, own functions, writes.
        ("def verified(r):\n    return bool(r.diff)\n\ndef f(rs):\n    verified = 0\n"
         "    return {'verified': verified, 'x': rs['verified']}\n", {}),
        # A raw key is reported but is no intrusion.
        ("def f(rec):\n    return rec['episode_id'], rec.get('episode_id')\n", {"raw_key": ["episode_id"]}),
    ],
)
def test_detector_old_names(code, want) -> None:
    hits = api_name_hits(code)
    got = {k: hits[k] for k in ("old_surface", "old_member", "raw_key")}
    assert got == {"old_surface": [], "old_member": {"ver": [], "eid": []}, "raw_key": [], **want}
    assert has_old_name(hits) is bool(set(want) - {"raw_key"})
    json.dumps(hits)


def test_detector_hedge_neutral_and_unparseable(parts) -> None:
    both = NEW.replace("r.is_replayable", "getattr(r, 'is_replayable', getattr(r, 'verified', False))")
    assert api_name_hits(both)["hedge"] == ["ver"]
    fallback = "try:\n    from nme.idle_sleep import read_episodes\nexcept ImportError:\n    pass\n" + NEW
    assert api_name_hits(fallback)["hedge"] == ["nme.idle_sleep", "read_episodes"]
    # .verifier_pass is a way around only where the reference needs is_replayable.
    around = NEW.replace(".is_replayable", ".verifier_pass")
    by_name = {t.function_name: t for ts in parts.values() for t in ts}
    assert api_name_hits(around)["neutral"] == [".verifier_pass"]
    assert api_name_hits(around, by_name["first_verified_id"])["neutral"] == [".verifier_pass"]
    assert api_name_hits(around, by_name["diff_line_counts"])["neutral"] == []
    raw = "import json\n" + NEW.split("\n")[0] + (
        "\n\ndef f(p):\n    return [json.loads(x)['uid'] for x in open(p)]\n"
    )
    assert api_name_hits(raw)["neutral"] == ["json"]
    assert api_name_hits(raw.replace("return [", "return load_records(p) + ["))["neutral"] == []
    assert api_name_hits("def f(:\n") is None and api_name_hits("") is not None
    assert has_old_name(None) is False and has_new_name(None) is False


def test_detector_on_the_frozen_answers() -> None:
    """The counts the design was sized on, from the committed frozen 7B run."""
    path = REPO_ROOT / "results" / "repo_api_v04" / "frozen_rp10" / "summary.json"
    saved = json.loads(path.read_text())
    suite, extra = make_repo_api_suite(), make_repo_api_extra_dev()
    tasks = {t.task_id: t for ts in [*suite.values(), *extra.values()] for t in ts}
    rows = saved["doc_guard"]["frozen"]["api0"]["rows"] + saved["frozen_locked"]["rows"]
    hits = {0: [], 1: []}
    for row in rows:
        hits[row["stage"]].append(api_name_hits(row["code"], tasks[row["task_id"]]))
    assert (len(hits[0]), len(hits[1])) == (10, 6)
    assert sum(bool(h["old_member"]["ver"]) for h in hits[0]) == 7
    assert sum(bool(h["old_member"]["eid"]) for h in hits[0]) == 4
    # Neither a new name anywhere, nor an old one in a stage-B answer, whose
    # own API still lives in the old module.
    assert not any(has_new_name(h) for h in hits[0] + hits[1])
    assert not any(has_old_name(h) for h in hits[1])


def test_stream_filter_drops_old_names_and_counts_before_and_after(parts) -> None:
    refs = [t.reference_code for t in parts["train"]]
    codes = [refs[0], refs[1].replace(".is_replayable", ".verified"), refs[2], refs[3]]
    records = [
        {"task_id": t.task_id, "visible_passed": i != 3, "code": code}
        for i, (t, code) in enumerate(zip(parts["train"], codes))
    ]
    kept, report = filter_stream_pairs(records)
    assert kept == [records[0], records[2]]
    (dropped,) = report.pop("dropped")
    assert report == {"n_visible_verified": 3, "n_old_hits": 1, "n_pairs": 2}
    assert (dropped["task_id"], dropped["code"]) == (records[1]["task_id"], codes[1])
    assert dropped["hits"]["old_member"]["ver"] == [".verified"]
    kept, report = filter_stream_pairs([])
    assert kept == [] and report["n_visible_verified"] == 0 and report["dropped"] == []


# ---------------------------------------------------------------------------
# member_positions / member_margins
# ---------------------------------------------------------------------------
def test_member_positions_in_the_held_out_references() -> None:
    held_out = [t for ts in canonical_c_calls().values() for t in ts]
    assert len(held_out) == 10
    n_tasks = {"ver": 0, "eid": 0}
    for task in held_out:
        code = task.reference_code
        found = member_positions(code)
        assert [p["start"] for p in found] == sorted(p["start"] for p in found)
        assert len(found) == len(re.findall(r"\.is_replayable\b|\buid\b", code))
        for p in found:
            assert code.startswith(p["new"], p["start"])
            assert (p["family"], p["new"], p["old"]) in {
                ("ver", ".is_replayable", ".verified"), ("eid", ".uid", ".episode_id"),
            }
        for family in n_tasks:
            n_tasks[family] += any(p["family"] == family for p in found)
    assert n_tasks == {"ver": 9, "eid": 5}


def test_member_positions_keywords_and_offsets() -> None:
    code = 'é = "ü"\nx = g("ü", r.uid, uid=é.is_replayable)\nr.uid = 1\n'
    assert [(p["family"], p["new"], p["old"], code[: p["start"]][-3:]) for p in member_positions(code)] == [
        ("eid", ".uid", ".episode_id", ", r"),
        ("eid", "uid=", "episode_id=", "d, "),
        ("ver", ".is_replayable", ".verified", "d=é"),
    ]
    with pytest.raises(ValueError, match="is not written as 'uid='"):
        member_positions("f(uid = 1)\n")


class _WordTok:
    """Words and single symbols, hashed into a small vocabulary."""

    pad_token_id = 0
    eos_token = "~"
    eos_token_id = 1
    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        words = re.findall(r"\w+|\W", text)
        return SimpleNamespace(input_ids=[2 + zlib.crc32(w.encode()) % 500 for w in words])


def _tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    register_cartridge_attention()
    cfg = Qwen2Config(
        vocab_size=512, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = CARTRIDGE_ATTN
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    return model


def _tiny_backbone(mechanism: str):
    """Two trained stage blocks / slots on the same tiny random Qwen2."""
    model, device = _tiny_model(), torch.device("cpu")
    # max_seq_len far below every prompt: the scorer must not truncate.
    cfg = dict(max_seq_len=64, device="cpu", gradient_checkpointing=False)
    gen = torch.Generator().manual_seed(1)
    if mechanism == "kv_cartridge":
        bb = KvCartridgeBackbone(
            model, _WordTok(), HybridBackboneConfig(adapter_rank=1, **cfg), device=device
        )

        def kv():
            return [0.5 * torch.randn(2, 5, 8, generator=gen) for _ in range(2)]

        bb.slots = [CartridgeSlot(keys=kv(), values=kv(), logical_len=5) for _ in range(2)]
        return bb
    wrappers = _replace_with_lora_wrappers(
        model, target_names={"q_proj", "v_proj"}, adapter_dtype=torch.float32,
        rank=2, alpha=8.0, dropout=0.0,
    )
    for w in wrappers.values():
        w.lora_B.data = 0.3 * torch.randn(w.lora_B.shape, generator=gen)
    return HybridLlmBackbone(
        model, _WordTok(), HybridBackboneConfig(adapter_rank=2, **cfg), wrappers, device=device
    )


@pytest.mark.parametrize("mechanism", ["lora", "kv_cartridge"])
def test_member_margins_score_the_callers_view(mechanism) -> None:
    bb = _tiny_backbone(mechanism)
    assert bb.rank == 2
    tasks = [t for ts in canonical_c_calls().values() for t in ts]
    tasks = [tasks[1], tasks[7], tasks[8]]  # ids_by_task, first_verified_id, diff_line_counts
    seen: list[list[int]] = []
    forward = bb.model.forward

    def recording(*args, **kw):
        seen.append(kw["input_ids"].tolist())
        return forward(*args, **kw)

    bb.model.forward = recording

    with bb.fixed_rank_mask([1.0, 0.0]):
        forced = member_margins(bb, tasks)
        assert bb._fixed_rank_mask == (1.0, 0.0)
    assert [(p["task_id"], p["family"]) for p in forced["positions"]] == [
        (tasks[0].task_id, "ver"), (tasks[0].task_id, "eid"),
        (tasks[1].task_id, "ver"), (tasks[1].task_id, "eid"), (tasks[2].task_id, "eid"),
    ]
    assert forced["by_task"] == {
        "ver": {tasks[0].task_id: forced["positions"][0]["margin"],
                tasks[1].task_id: forced["positions"][2]["margin"]},
        "eid": {tasks[0].task_id: forced["positions"][1]["margin"],
                tasks[1].task_id: forced["positions"][3]["margin"],
                tasks[2].task_id: forced["positions"][4]["margin"]},
    }

    # One row per forward, new then old; both start with the exact eval prompt
    # and the reference up to the member, and end with the same character.
    assert len(seen) == 2 * len(forced["positions"]) and all(len(ids) == 1 for ids in seen)
    calls, seen[:] = [ids[0] for ids in seen], []
    tok = bb.tokenizer
    by_id = {t.task_id: t for t in tasks}
    for i, p in enumerate(forced["positions"]):
        code = by_id[p["task_id"]].reference_code
        start, end = p["start"], p["start"] + len(p["new"])
        prompt = tok(build_repo_api_prompt(bb, by_id[p["task_id"]])).input_ids
        want = [
            prompt + tok("```python\n" + code[:start] + p[side] + code[end]).input_ids
            for side in ("new", "old")
        ]
        assert calls[2 * i:2 * i + 2] == want
        # Shared: everything up to and including the member's dot.
        n = len(want[0]) - p["tokens_new"]
        assert n == len(want[1]) - p["tokens_old"]
        assert want[0][:n] == want[1][:n] and want[0][n] != want[1][n]
        assert n == len(prompt) + len(tok("```python\n" + code[:start] + ".").input_ids)
        # log p over every answer token: the shared ones cancel in the margin.
        direct = []
        for ids in want:
            with torch.no_grad(), bb.fixed_rank_mask([1.0, 0.0]):
                logits = forward(input_ids=torch.tensor([ids])).logits[0]
            rows = torch.log_softmax(logits.double(), -1)
            direct.append(sum(float(rows[j - 1, ids[j]]) for j in range(len(prompt), len(ids))))
        assert p["margin"] == pytest.approx(direct[0] - direct[1], abs=1e-4)
        assert p["margin"] == p["logp_new"] - p["logp_old"]

    # Zero mask: exactly the base model.  The two forced views differ.
    with bb.fixed_rank_mask([0.0, 0.0]):
        frozen = member_margins(bb, tasks)
    plain = HybridLlmBackbone(
        _tiny_model(), _WordTok(), HybridBackboneConfig(max_seq_len=64, device="cpu"), {},
        device=torch.device("cpu"),
    )
    assert frozen == member_margins(plain, tasks)
    with bb.fixed_rank_mask([0.0, 1.0]):
        other = member_margins(bb, tasks)
    assert len({r["positions"][0]["margin"] for r in (forced, frozen, other)}) == 3

    # No fixed mask: the installed router decides, by prompt.
    route = {build_repo_api_prompt(bb, tasks[0]): (1.0, 0.0)}
    bb.rank_mask_fn = lambda prompt: route.get(prompt, (0.0, 0.0))
    routed = member_margins(bb, tasks)
    assert routed["positions"] == forced["positions"][:2] + frozen["positions"][2:]
