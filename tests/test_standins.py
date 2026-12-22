"""Section 21: task set 3, the six stand-ins and the rules."""

import ast
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import standins_eval as se  # noqa: E402

from nme import cross_api as ca  # noqa: E402
from nme.hybrid_bugfix import RealPytestVerifier  # noqa: E402
from nme.hybrid_repo_api import (  # noqa: E402
    hidden_test_names, make_repo_api_extra_dev, make_repo_api_suite, verify_repo_api_solution,
)

TASKS = ca.make_cross_api_tasks_3()
IDS = [t.function_name for t in TASKS]
VERIFIER = RealPytestVerifier(timeout=60.0, hash_seeds=(0,))
GUESSES = {"verifier_tests_passed": "tests_passed", "verifier_tests_total": "tests_total", "verifier_score": "score"}
DICT_ACCESS = re.compile(r"""\[\s*f?["'][\w ]+["']\s*\]|\.get\(\s*["']|["']\w+["']\s*:""")


def score(code, task):
    return verify_repo_api_solution(code, task, verifier=VERIFIER)


def test_set_3_is_fresh_and_names_no_member():
    assert len(TASKS) == len(set(IDS)) == 20
    old = [t for ts in make_repo_api_suite().values() for t in ts]
    old += [t for ts in make_repo_api_extra_dev().values() for t in ts]
    old += ca.make_cross_api_tasks() + ca.make_cross_api_tasks_2()
    assert not set(IDS) & {t.function_name for t in old}
    assert not {t.description for t in TASKS} & {t.description for t in old}
    # The sets already scored are unchanged.
    assert ca.tasks_sha256(ca.make_cross_api_tasks_2()).startswith("b052422d5114")
    for t in TASKS:
        assert len(hidden_test_names(t.hidden_tests)) == 4
        fields, store = ca.required_members(t)
        assert fields & ca.SET2_FIELDS and len(store) == 2
        prompt = t.user_message()
        for name in (ca.EPISODE_API | ca.STORE_API) - {"read_episodes", "AdapterStore"}:
            assert "_" not in name or name not in prompt, name
        assert "verifier" not in prompt


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_reference_passes_and_every_check_needs_both_apis(task):
    res = verify_repo_api_solution(
        task.reference_code, task, verifier=RealPytestVerifier(timeout=60.0, hash_seeds=(0, 1, 2)))
    assert res.passed and res.tests_total == 4, res.output
    fields, store = ca.required_members(task)
    guessed = task.reference_code
    for field in fields & ca.SET2_FIELDS:
        guessed = guessed.replace(field, GUESSES[field])
    (method,) = store - {"AdapterStore"}
    for wrong in (guessed, task.reference_code.replace(method, "get_" + method),
                  re.sub(r"\be\.(verifier_\w+)", r'e["\1"]', task.reference_code)):
        assert wrong != task.reference_code
        got = score(wrong, task)
        assert (got.tests_passed, got.tests_total) == (0, 4), got.output
    for value in ("None", "0", "1", "[]", "{}", "(0, 0)"):
        code = f"def {task.function_name}(episodes_path, state_dir):\n    return {value}\n"
        assert score(code, task).tests_passed == 0, value


def test_standins_are_what_their_kind_says():
    sources = se.sources()
    assert list(sources) == [n for names in ca.STANDIN_KINDS.values() for n in names]
    members = {n for n in ca.EPISODE_API | ca.STORE_API if "_" in n or n != n.lower()}
    for name, source in sources.items():
        words = set(re.findall(r"\w+", source))
        assert not (members | {"episode", "episodes", "adapter", "store", "score", "generation"}) & words, name
        if se.KIND[name] == "neutral":
            assert "def " not in source and "import" not in words and "```" not in source
            assert source.isascii()
        else:
            ast.parse(source)


def _backbone():
    transformers = pytest.importorskip("transformers")
    from nme.kv_cartridge import KvCartridgeBackbone

    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("the tokenizer is not cached")
    bb = KvCartridgeBackbone.__new__(KvCartridgeBackbone)
    bb.tokenizer = tok
    return bb


def test_every_standin_turn_has_the_same_length_and_is_closed():
    bb = _backbone()
    dicts = {}
    for name in se.KIND:
        ids = se.turn_ids(bb, name, 1277)
        text = bb.tokenizer.decode(ids)
        assert len(ids) == 1277 and text.startswith("<|im_start|>system\n") and text.endswith("<|im_end|>\n")
        assert text.count("<|im_end|>") == 1
        assert ("```" in text) == (se.KIND[name] != "neutral")
        dicts[name] = len(DICT_ACCESS.findall(text))
    assert min(dicts["idle_check"], dicts["gate_report"]) >= 12
    assert max(dicts[n] for n in ("physics", "ast_tools", "prose", "math")) <= 3, dicts
    with pytest.raises(ValueError, match="are needed"):
        se.turn_ids(bb, "prose", 5000)


def test_dict_style_tasks():
    rows = [{"task_id": str(i), "code": c} for i, c in enumerate((
        'x = [e["verifier_score"] for e in y]', 'x = e.get("stage", 0)', "x = e.verifier_score",
        'g = info["generation"]', "def (", 'r[-1]["limit"]'))]
    assert ca.dict_style_tasks(rows) == ["0", "1"]


def arm(passed):
    full, rest = divmod(passed, 4)
    checks = {str(i): [4 if i < full else rest if i == full else 0, 4] for i in range(20)}
    return {"passed": passed, "total": 80, "task_checks": checks}


def test_gate_rule():
    good = {"docs": arm(64), "joined": arm(56), "behind_a": arm(72), "frozen": arm(0), "a_alone": arm(8), "b_alone": arm(0)}
    assert ca.standins_gate(good)["go"]
    for bad in ({"docs": arm(63)}, {"joined": arm(57)}, {"behind_a": arm(71)}, {"frozen": arm(12)}, {"b_alone": arm(17)}):
        assert not ca.standins_gate({**good, **bad})["go"]


def test_verdict_rule():
    def verdict(prose, math, physics, tools, idle, report):
        names = ("prose", "math", "physics", "ast_tools", "idle_check", "gate_report")
        got = ca.standins_verdict(dict(zip(names, map(arm, (prose, math, physics, tools, idle, report)))))
        return got["branch"], got["dict_style_explanation"]

    assert verdict(72, 80, 80, 72, 56, 40) == ("independent", "supported")
    assert verdict(72, 71, 80, 80, 56, 40) == ("couple_or_recompute", "supported")
    assert verdict(80, 40, 80, 80, 80, 80) == ("couple_or_recompute", "contradicted")
    assert verdict(80, 80, 40, 40, 40, 40) == ("independent", "contradicted")
    assert verdict(80, 80, 80, 40, 40, 40) == ("independent", "open")
    assert verdict(80, 80, 80, 80, 80, 40) == ("independent", "open")


def test_phase_1_needs_a_matching_go():
    go = {"go": True, "tasks_sha256": "t", "standins_sha256": "s"}
    se.check_go(go, "t", "s")
    for record, tasks, turns in (({**go, "go": False}, "t", "s"), (go, "x", "s"), (go, "t", "x")):
        with pytest.raises(SystemExit):
            se.check_go(record, tasks, turns)


def test_amended_bars_are_quarters_of_the_gap():
    phase0 = {"docs": arm(66), "joined": arm(28), "behind_a": arm(62), "frozen": arm(0), "a_alone": arm(4), "b_alone": arm(0)}
    assert not ca.standins_gate(phase0)["go"]
    got = ca.standins_amendment(phase0)
    assert got["go"] and (got["recovers_at_least"], got["fails_at_most"]) == (54, 36)
    # Section 18's own numbers give section 18's bounds.
    old = ca.standins_amendment({**phase0, "joined": arm(24), "behind_a": arm(40)})
    assert (old["recovers_at_least"], old["fails_at_most"]) == (36, 28)
    for bad in ({"docs": arm(63)}, {"frozen": arm(17)}, {"behind_a": arm(28)}):
        assert not ca.standins_amendment({**phase0, **bad})["go"]
    names = ("prose", "math", "physics", "ast_tools", "idle_check", "gate_report")
    bars = {k: got[k] for k in ("recovers_at_least", "fails_at_most")}
    v = ca.standins_verdict(dict(zip(names, map(arm, (54, 60, 54, 62, 36, 53)))), **bars)
    assert v["branch"] == "independent"
    assert [v["levels"][n] for n in names] == ["recovers"] * 4 + ["fails", "partial"]
    v = ca.standins_verdict(dict(zip(names, map(arm, (53, 60, 54, 62, 36, 30)))), **bars)
    assert (v["branch"], v["dict_style_explanation"]) == ("couple_or_recompute", "supported")


def test_the_amended_record_is_the_one_phase_0_gives(tmp_path):
    root = Path(__file__).resolve().parents[1]
    got = se.amend(root / "results/repo_api_v06/standins/phase0.json", root / "docs/v06_standins_phase0.json",
                   tmp_path / "a.json")
    import json

    assert got == json.loads((root / "docs/v06_standins_amended.json").read_text())
    se.check_go(got, ca.tasks_sha256(TASKS), got["standins_sha256"])
