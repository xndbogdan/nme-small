"""CPU tests for the HumanEval coding retention probe (no network, no model)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest

from nme.coding_probe import (
    DEFAULT_HUMANEVAL_PATH,
    HumanEvalProblem,
    build_check_program,
    build_probe_prompt,
    canonical_pair,
    evaluate_coding_probe,
    extract_probe_solution,
    hoist_future_imports,
    load_humaneval,
    prompt_preamble,
    run_humaneval_check,
    split_humaneval,
    summarize_coding_probe,
)

ADD = HumanEvalProblem(
    task_id="Tiny/0",
    prompt='def add(a: int, b: int) -> int:\n    """Return a + b.\n    >>> add(1, 2)\n    3\n    """\n',
    entry_point="add",
    canonical_solution="    return a + b\n",
    test="def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n",
)
# The prompt carries an import and a helper the target function relies on.
DECODE = HumanEvalProblem(
    task_id="Tiny/1",
    prompt=(
        "from typing import List\n\n\n"
        "def shift(xs: List[int]) -> List[int]:\n"
        '    """Add one to every element."""\n'
        "    return [x + 1 for x in xs]\n\n\n"
        "def unshift(xs: List[int]) -> List[int]:\n"
        '    """Inverse of shift."""\n'
    ),
    entry_point="unshift",
    canonical_solution="    return [x - 1 for x in xs]\n",
    test="def check(candidate):\n    assert candidate(shift([1, 2, 3])) == [1, 2, 3]\n",
)
EVENS = HumanEvalProblem(
    task_id="Tiny/2",
    prompt='def evens(n: int):\n    """Even numbers below n."""\n',
    entry_point="evens",
    canonical_solution="    out = []\n    for i in range(n):\n        if i % 2 == 0:\n            out.append(i)\n    return out\n",
    test="def check(candidate):\n    assert candidate(5) == [0, 2, 4]\n    assert candidate(0) == []\n",
)
UPPER = HumanEvalProblem(
    task_id="Tiny/3",
    prompt='def shout(s: str) -> str:\n    """Upper-case s."""\n',
    entry_point="shout",
    canonical_solution="    return s.upper()\n",
    test="def check(candidate):\n    assert candidate('ab') == 'AB'\n",
)
PROBLEMS = [ADD, DECODE, EVENS, UPPER]


def _record(p: HumanEvalProblem) -> dict:
    return {
        "task_id": p.task_id, "prompt": p.prompt, "entry_point": p.entry_point,
        "canonical_solution": p.canonical_solution, "test": p.test,
    }


def _many(n: int) -> list[HumanEvalProblem]:
    return [
        HumanEvalProblem(f"Many/{i}", f"def f{i}():\n", f"f{i}", "    return 1\n", "def check(c):\n    assert c() == 1\n")
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Loader + split
# ---------------------------------------------------------------------------
def test_load_humaneval_plain_and_gzip(tmp_path) -> None:
    text = "\n".join(json.dumps(_record(p)) for p in PROBLEMS) + "\n\n"
    plain = tmp_path / "probe.jsonl"
    plain.write_text(text)
    packed = tmp_path / "probe.jsonl.gz"
    packed.write_bytes(gzip.compress(text.encode()))
    assert load_humaneval(plain) == PROBLEMS
    assert load_humaneval(packed) == PROBLEMS

    with pytest.raises(FileNotFoundError, match="fetch_humaneval"):
        load_humaneval(tmp_path / "missing.jsonl.gz")
    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(_record(ADD)) + "\n" + json.dumps(_record(ADD)) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_humaneval(dup)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"task_id": "x", "prompt": "p"}) + "\n")
    with pytest.raises(ValueError, match="missing fields"):
        load_humaneval(bad)


def test_split_is_deterministic_disjoint_and_file_order_independent() -> None:
    problems = _many(30)
    gate, audit = split_humaneval(problems, gate_size=8, audit_size=10)
    assert len(gate) == 8 and len(audit) == 10
    gate_ids, audit_ids = [p.task_id for p in gate], [p.task_id for p in audit]
    assert not set(gate_ids) & set(audit_ids)
    assert len(set(gate_ids)) == 8 and len(set(audit_ids)) == 10

    # No seed, and the file order does not matter.
    shuffled = list(problems)
    random.Random(3).shuffle(shuffled)
    gate2, audit2 = split_humaneval(shuffled, gate_size=8, audit_size=10)
    assert [p.task_id for p in gate2] == gate_ids
    assert [p.task_id for p in audit2] == audit_ids
    # Ordered by sha256 of the task id.
    digests = [hashlib.sha256(t.encode()).hexdigest() for t in gate_ids]
    assert digests == sorted(digests)
    assert max(digests) < min(hashlib.sha256(t.encode()).hexdigest() for t in audit_ids)

    # A smaller gate subset is a prefix; the audit subset ignores the gate size.
    gate3, audit3 = split_humaneval(problems, gate_size=3, audit_size=10)
    assert [p.task_id for p in gate3] == gate_ids[:3]
    assert [p.task_id for p in audit3] == audit_ids
    assert split_humaneval(problems, gate_size=0, audit_size=0) == ([], [])
    full_gate, full_audit = split_humaneval(problems, gate_size=20, audit_size=10)
    assert not {p.task_id for p in full_gate} & {p.task_id for p in full_audit}
    with pytest.raises(ValueError, match="exceeds"):
        split_humaneval(problems, gate_size=21, audit_size=10)
    with pytest.raises(ValueError):
        split_humaneval(problems, gate_size=-1, audit_size=1)


def test_split_defaults_are_40_each() -> None:
    gate, audit = split_humaneval(_many(100))
    assert len(gate) == 40 and len(audit) == 40


# ---------------------------------------------------------------------------
# Prompt + extraction
# ---------------------------------------------------------------------------
class _PromptBackbone:
    def format_prompt(self, messages, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "


def test_probe_prompt_and_canonical_pair() -> None:
    bb = _PromptBackbone()
    prompt = build_probe_prompt(bb, ADD)
    assert prompt.startswith("system: ") and prompt.endswith("assistant: ")
    assert ADD.prompt.strip() in prompt
    assert "one ```python code block" in prompt and "complete function" in prompt
    scored_prompt, completion = canonical_pair(bb, ADD)
    # The reply is forced up to the end of the signature/docstring, so only the
    # canonical body is scored.
    assert scored_prompt == prompt + "```python\n" + ADD.prompt
    assert completion == "    return a + b\n```"


FULL = "def add(a: int, b: int) -> int:\n    return a + b"


@pytest.mark.parametrize(
    "reply",
    [
        f"```python\n{FULL}\n```",
        f"Here is the function:\n\n```python\n{FULL}\n```\nIt adds numbers.",
        f"```py\n{FULL}\n```",
        f"```\n{FULL}\n```",
        f"```python\n{FULL}\n",  # fence never closed (token limit)
        FULL,  # no fence at all
        "```python\n    return a + b\n```",  # body only, indented
        "```python\nreturn a + b\n```",  # body only, not indented
        "    return a + b\n",  # bare body, raw completion style
        "```python\nimport math\n\ndef helper(x):\n    return x\n\n" + FULL.replace("a + b", "helper(a) + b") + "\n```",
        "```python\nprint('unrelated')\n```\n```python\n" + FULL + "\n```",  # second block has it
    ],
)
def test_extract_probe_solution_variants_pass(reply) -> None:
    code = extract_probe_solution(reply, ADD)
    assert "def add(" in code
    assert run_humaneval_check(ADD, code)["passed"], code


def test_extract_probe_solution_keeps_multiline_body_and_rejects_prose() -> None:
    body = "out = []\nfor i in range(n):\n    if i % 2 == 0:\n        out.append(i)\nreturn out"
    code = extract_probe_solution(f"```python\n{body}\n```", EVENS)
    assert code.startswith("def evens(n: int):")
    assert run_humaneval_check(EVENS, code)["passed"]

    assert extract_probe_solution("", ADD) == ""
    assert extract_probe_solution("   \n", ADD) == ""
    assert extract_probe_solution("I cannot help with that request.", ADD) == ""
    # A block defining some other function is read as a (useless) body: the
    # target then returns None and fails its tests rather than passing.
    other = extract_probe_solution("```python\ndef other(x):\n    return x\n```", ADD)
    assert not run_humaneval_check(ADD, other)["passed"]
    # A cut-off definition is handed on so the check reports a syntax error.
    truncated = extract_probe_solution("```python\ndef add(a, b):\n    return (a +\n", ADD)
    assert truncated.startswith("def add(a, b):")
    assert run_humaneval_check(ADD, truncated)["error"] == "syntax_error"


def test_prompt_preamble_keeps_imports_and_helpers_only() -> None:
    assert prompt_preamble(ADD) == ""
    pre = prompt_preamble(DECODE)
    assert "from typing import List" in pre and "def shift(" in pre
    assert "def unshift(" not in pre
    broken = HumanEvalProblem("T/x", "import os\nfrom math import pi\ndef f(:\n", "f", "", "")
    assert prompt_preamble(broken) == "import os\nfrom math import pi"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def test_run_humaneval_check_correct_wrong_and_infinite_loop() -> None:
    ok = run_humaneval_check(ADD, FULL)
    assert ok == {"passed": True, "error": "", "returncode": 0, "timed_out": False, "output": ""}

    wrong = run_humaneval_check(ADD, "def add(a, b):\n    return a - b")
    assert not wrong["passed"] and wrong["error"] == "assertion" and wrong["returncode"] != 0
    assert "AssertionError" in wrong["output"] and not wrong["timed_out"]

    loop = run_humaneval_check(ADD, "def add(a, b):\n    while True:\n        pass", timeout=1.0)
    assert not loop["passed"] and loop["error"] == "timeout"
    assert loop["timed_out"] and loop["returncode"] == 124


def test_run_humaneval_check_error_kinds() -> None:
    assert run_humaneval_check(ADD, "")["error"] == "empty"
    assert run_humaneval_check(ADD, "   \n")["error"] == "empty"
    assert run_humaneval_check(ADD, "def add(a, b)\n    return a + b")["error"] == "syntax_error"
    assert run_humaneval_check(ADD, "def plus(a, b):\n    return a + b")["error"] == "missing_function"
    boom = run_humaneval_check(ADD, "def add(a, b):\n    raise ValueError('nope')")
    assert boom["error"] == "exception" and "ValueError" in boom["output"]
    # The function exits the interpreter instead of returning: still a failure.
    bail = run_humaneval_check(ADD, "import sys\n\ndef add(a, b):\n    sys.exit(3)")
    assert not bail["passed"] and bail["error"] == "exception" and bail["returncode"] == 3
    # A print loop is stopped by the output-size limit or the timeout.
    spam = run_humaneval_check(ADD, "def add(a, b):\n    while True:\n        print('x' * 4096)", timeout=5.0)
    assert not spam["passed"] and spam["error"] in ("exception", "timeout")


WRONG = "def add(a, b):\n    return a - b"


@pytest.mark.parametrize(
    "code",
    [
        "import sys\nsys.exit(0)\n" + WRONG,
        WRONG + "\n\nif __name__ == '__main__':\n    print(add(1, 2))\n    exit()",
        "def add(a, b):\n    raise SystemExit(0)",
        "import os\n\ndef add(a, b):\n    os._exit(0)",
        "import sys\n\ndef add(a, b):\n    sys.exit()",
    ],
)
def test_run_humaneval_check_exit_status_zero_without_running_the_tests_fails(code) -> None:
    """Exit status 0 is not a pass unless check() actually returned."""
    res = run_humaneval_check(ADD, code)
    assert not res["passed"] and res["error"] == "early_exit" and res["returncode"] == 0
    assert "before check() completed" in res["output"]


def test_run_humaneval_check_needs_the_completion_token() -> None:
    # A harmless __main__ demo block does not stop the tests from running.
    demo = FULL + "\n\nif __name__ == '__main__':\n    print(add(1, 2))"
    assert run_humaneval_check(ADD, demo)["passed"]
    # Without the marker arguments the program still runs standalone.
    program = build_check_program(ADD, FULL)
    assert program.rstrip().endswith("_nme_done.write(_nme_sys.argv[2])")
    assert program.index("check(add)") < program.index("_nme_sys.argv")
    # Solution code cannot fake the token by writing files in its own directory.
    fake = "open('done.txt', 'w').write('x')\nimport sys\nsys.exit(0)\n" + WRONG
    assert run_humaneval_check(ADD, fake)["error"] == "early_exit"


def test_future_imports_in_the_reply_are_hoisted() -> None:
    reply = (
        "```python\nfrom __future__ import annotations\nfrom typing import List\n\n"
        "def add(a: int, b: int) -> int:\n    return a + b\n```"
    )
    code = extract_probe_solution(reply, ADD)
    assert code.startswith("from __future__ import annotations")
    res = run_humaneval_check(ADD, code)
    assert res["passed"], res["output"]
    program = build_check_program(ADD, code)
    assert program.startswith("from __future__ import annotations\n")
    assert program.count("from __future__") == 1

    stmts, rest = hoist_future_imports(
        '"""doc"""\nfrom __future__ import annotations, division\n'
        "from __future__ import (\n    generators as g,\n)\nimport os\nx = 1\n"
    )
    assert stmts == [
        "from __future__ import annotations, division",
        "from __future__ import generators as g",
    ]
    assert rest == '"""doc"""\nimport os\nx = 1'
    # Nothing to hoist, unparsable source: returned unchanged.
    assert hoist_future_imports("import os\n") == ([], "import os\n")
    assert hoist_future_imports("def (:\n") == ([], "def (:\n")
    # A __future__ import in the prompt preamble is hoisted and de-duplicated too,
    # and a wrong solution still fails for the right reason.
    fut = HumanEvalProblem(
        "Tiny/fut", "from __future__ import annotations\n\n\ndef add(a: int, b: int) -> int:\n",
        "add", "    return a + b\n", ADD.test,
    )
    assert run_humaneval_check(fut, fut.prompt + fut.canonical_solution)["passed"]
    assert build_check_program(fut, fut.prompt + fut.canonical_solution).count("from __future__") == 1
    assert run_humaneval_check(ADD, "from __future__ import annotations\n" + WRONG)["error"] == "assertion"


def test_run_humaneval_check_uses_prompt_helpers_and_canonical_solutions() -> None:
    # The reply repeats only the target function; the helper and the import
    # come from the prompt preamble.
    only_target = "def unshift(xs: List[int]) -> List[int]:\n    return [x - 1 for x in xs]"
    assert run_humaneval_check(DECODE, only_target)["passed"]
    for problem in PROBLEMS:
        assert run_humaneval_check(problem, problem.prompt + problem.canonical_solution)["passed"]


def test_run_humaneval_check_does_not_inherit_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NME_PROBE_SECRET", "hunter2")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "planted.py").write_text("VALUE = 1\n")
    leak = HumanEvalProblem(
        "Tiny/env", "def leak():\n", "leak", "",
        "def check(candidate):\n    assert candidate() == (None, False)\n",
    )
    code = (
        "import os, importlib.util\n\n"
        "def leak():\n"
        "    return (os.environ.get('NME_PROBE_SECRET'), importlib.util.find_spec('planted') is not None)\n"
    )
    res = run_humaneval_check(leak, code)
    assert res["passed"], res["output"]


# ---------------------------------------------------------------------------
# evaluate_coding_probe
# ---------------------------------------------------------------------------
class _ScriptedBackbone(_PromptBackbone):
    def __init__(self, replies: dict[str, str]):
        self.replies = replies
        self.generate_calls: list[dict] = []
        self.scored: list[tuple[str, str]] = []

    def generate(self, prompts, **kwargs):
        self.generate_calls.append({"n": len(prompts), **kwargs})
        out = []
        for prompt in prompts:
            (problem,) = [p for p in PROBLEMS if p.prompt.strip() in prompt]
            out.append(self.replies[problem.task_id])
        return out

    def score_examples(self, examples, *, batch_size=2, max_length=None):
        self.scored.extend(examples)
        self.score_kwargs = {"batch_size": batch_size, "max_length": max_length}
        return {"loss": 0.25, "tokens": 10.0, "perplexity": 1.28}


def test_evaluate_coding_probe_counts_rows_and_canonical_nll() -> None:
    bb = _ScriptedBackbone(
        {
            "Tiny/0": f"```python\n{FULL}\n```",
            "Tiny/1": "```python\n    return [x - 1 for x in xs]\n```",
            "Tiny/2": "```python\ndef evens(n):\n    return list(range(n))\n```",
            "Tiny/3": "Sorry, no code.",
        }
    )
    res = evaluate_coding_probe(bb, PROBLEMS, max_new_tokens=64, batch_size=3, timeout=5.0, max_length=256)
    assert res["passed"] == 2 and res["total"] == 4 and res["pass_rate"] == pytest.approx(0.5)
    assert res["rows"] == [
        {"task_id": "Tiny/0", "passed": True, "error": ""},
        {"task_id": "Tiny/1", "passed": True, "error": ""},
        {"task_id": "Tiny/2", "passed": False, "error": "assertion"},
        {"task_id": "Tiny/3", "passed": False, "error": "empty"},
    ]
    assert res["errors"] == {"assertion": 1, "empty": 1}
    assert res["canonical_nll"] == pytest.approx(0.25) and res["generation_seconds"] >= 0.0
    # Greedy decoding that stops at the closing code fence, like other callers.
    assert bb.generate_calls == [
        {"n": 4, "max_new_tokens": 64, "batch_size": 3, "stop_on_code_block": True}
    ]
    assert bb.scored == [canonical_pair(bb, p) for p in PROBLEMS]
    assert bb.score_kwargs == {"batch_size": 3, "max_length": 256}
    assert set(summarize_coding_probe(res)) == {
        "passed", "total", "pass_rate", "canonical_nll", "errors", "generation_seconds"
    }
    json.dumps(res)


def test_evaluate_coding_probe_empty_and_unscorable_backbone() -> None:
    import math

    class NoScore(_PromptBackbone):
        def generate(self, prompts, **kwargs):
            return [f"```python\n{FULL}\n```" for _ in prompts]

    empty = evaluate_coding_probe(NoScore(), [])
    assert empty["total"] == 0 and empty["pass_rate"] == 0.0 and empty["rows"] == []
    res = evaluate_coding_probe(NoScore(), [ADD])
    assert res["passed"] == 1 and res["pass_rate"] == 1.0
    assert math.isnan(res["canonical_nll"])


# ---------------------------------------------------------------------------
# Fetch script (injected downloader; never touches the network)
# ---------------------------------------------------------------------------
def _load_fetch():
    path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_humaneval.py"
    spec = importlib.util.spec_from_file_location("fetch_humaneval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_fetch_humaneval_verifies_sha_and_is_idempotent(tmp_path) -> None:
    fetch = _load_fetch()
    data = gzip.compress(b'{"task_id": "x"}\n')
    digest = hashlib.sha256(data).hexdigest()
    calls: list[str] = []

    def downloader(url, timeout):
        calls.append(url)
        return data

    dest = tmp_path / "nested" / "HumanEval.jsonl.gz"
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        fetch.fetch_humaneval(dest, sha256="0" * 64, downloader=downloader)
    assert not dest.exists() and len(calls) == 1

    first = fetch.fetch_humaneval(dest, sha256=digest, downloader=downloader)
    assert first["downloaded"] and dest.read_bytes() == data and len(calls) == 2
    second = fetch.fetch_humaneval(dest, sha256=digest, downloader=downloader)
    assert not second["downloaded"] and len(calls) == 2
    # A corrupted file is replaced, never trusted.
    dest.write_bytes(b"corrupt")
    third = fetch.fetch_humaneval(dest, sha256=digest, downloader=downloader)
    assert third["downloaded"] and dest.read_bytes() == data
    assert list(dest.parent.iterdir()) == [dest]

    assert fetch.HUMANEVAL_URL.startswith("https://raw.githubusercontent.com/openai/human-eval/")
    assert len(fetch.HUMANEVAL_SHA256) == 64 and fetch.USER_AGENT == "python-urllib"


@pytest.mark.skipif(
    not DEFAULT_HUMANEVAL_PATH.exists(), reason="run scripts/fetch_humaneval.py to enable"
)
def test_real_humaneval_file_matches_pin_and_canonical_solutions_pass() -> None:
    fetch = _load_fetch()
    assert fetch.sha256_file(DEFAULT_HUMANEVAL_PATH) == fetch.HUMANEVAL_SHA256
    problems = load_humaneval()
    assert len(problems) == 164
    gate, audit = split_humaneval(problems)
    assert len(gate) == 40 and len(audit) == 40
    assert not {p.task_id for p in gate} & {p.task_id for p in audit}
    bb = _PromptBackbone()
    for problem in gate[:6] + audit[:6]:
        # Body-only reply (the raw HumanEval completion) and a full-function reply.
        body_code = extract_probe_solution(problem.canonical_solution, problem)
        assert run_humaneval_check(problem, body_code)["passed"], problem.task_id
        full = f"```python\n{problem.prompt}{problem.canonical_solution}\n```"
        assert run_humaneval_check(problem, extract_probe_solution(full, problem))["passed"]
        assert problem.prompt.strip() in build_probe_prompt(bb, problem)


def test_distill_humaneval_is_disjoint_from_gate_and_audit() -> None:
    from nme.coding_probe import HumanEvalProblem, distill_humaneval, split_humaneval

    problems = [
        HumanEvalProblem(task_id=f"HumanEval/{i}", prompt=f"def f{i}():\n", entry_point=f"f{i}",
                         canonical_solution="    return 1\n", test="def check(c):\n    pass\n")
        for i in range(164)
    ]
    gate, audit = split_humaneval(problems, gate_size=40, audit_size=40)
    pool = distill_humaneval(problems, 24)
    ids = {p.task_id for p in pool}
    assert len(ids) == 24
    assert not ids & {p.task_id for p in gate} and not ids & {p.task_id for p in audit}
    assert [p.task_id for p in distill_humaneval(list(reversed(problems)), 24)] == [p.task_id for p in pool]
    assert distill_humaneval(problems, 0) == []
    with pytest.raises(ValueError):
        distill_humaneval(problems, 45)


def test_humaneval_check_hash_seed_pins_order_dependent_verdicts() -> None:
    from nme.coding_probe import HumanEvalProblem, run_humaneval_check

    problem = HumanEvalProblem(
        task_id="Probe/order", prompt='def tags():\n    """Return the tags."""\n',
        canonical_solution="    return ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']\n",
        test="def check(candidate):\n"
             "    assert candidate() == ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']\n",
        entry_point="tags",
    )
    code = "def tags():\n    return list({'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'})\n"
    # Pinned: the same verdict every time (1 order in 720 would pass).
    pinned = [run_humaneval_check(problem, code, hash_seed=3)["passed"] for _ in range(3)]
    assert pinned == [False, False, False]
    # The isolated child really sees the seed: its set order differs by seed.
    probe = "def tags():\n    import sys\n    raise SystemExit(repr(list({'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta'})))\n"
    outs = {seed: run_humaneval_check(problem, probe, hash_seed=seed)["output"] for seed in range(5)}
    assert len(set(outs.values())) > 1
    assert outs[2] == run_humaneval_check(problem, probe, hash_seed=2)["output"]
    # Order-independent code passes pinned and unpinned alike.
    good = "def tags():\n    return ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']\n"
    assert run_humaneval_check(problem, good, hash_seed=0)["passed"]
    assert run_humaneval_check(problem, good)["passed"]
