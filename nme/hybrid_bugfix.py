"""Real pytest-verified Python bug-fix benchmark for hybrid adapter NME.

Each task contains a buggy function, failing visible pytest tests, a reference
fix (for training only), and independent hidden pytest tests. Evaluation runs
the model-generated function under a real ``pytest`` subprocess; pass/fail is
based on the pytest exit code (with per-test counts parsed from JUnit XML for
smoother gating diagnostics). No binary candidate selection is involved.

Splits are generated from disjoint seeds and immutable templates:
  train (reference pairs), dev (edit-gate verifier), probation (promotion
  verification), locked (final held-out evaluation). Function names are
  unique per split and task index, so locked tasks never share an identifier
  with training examples.

The eight families are small but non-trivial Python repairs: clamp, interval
merge, duration parser, run-length encoder, list rotation, word counts, RPN
evaluator, and recursive dict flattening.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAMILIES = (
    "clamp_value",
    "merge_intervals",
    "parse_duration",
    "rle_encode",
    "rotate_list",
    "word_counts",
    "eval_rpn",
    "flatten_dict",
)


@dataclass(frozen=True)
class PytestResult:
    passed: bool
    returncode: int
    tests_total: int
    tests_passed: int
    output: str
    timed_out: bool = False
    outcomes: tuple[tuple[str, bool], ...] = ()

    @property
    def score(self) -> float:
        if self.timed_out:
            return 0.0
        if self.tests_total <= 0:
            return 1.0 if self.passed else 0.0
        return float(self.tests_passed) / float(self.tests_total)


@dataclass(frozen=True)
class BugFixTask:
    task_id: str
    family: str
    function_name: str
    buggy_code: str
    reference_code: str
    visible_tests: str
    hidden_tests: str
    split: str = ""
    stage: int = 0
    variant: int = 0

    def user_message(self, *, retrieved_example: str | None = None, feedback: str | None = None) -> str:
        parts = [
            "Fix the bug in this Python function so that all tests pass.",
            "Return ONLY the fixed function definition (plus any needed imports) in one ```python code block. Do not include tests and do not explain. Keep the exact function name and signature.",
            "",
            "Buggy function:",
            "```python",
            self.buggy_code.strip(),
            "```",
            "",
            "Visible tests (these currently fail):",
            "```python",
            self.visible_tests.strip(),
            "```",
        ]
        if retrieved_example:
            parts.extend(["", "Similar correct example:", retrieved_example.strip()])
        if feedback:
            parts.extend(["", "Previous attempt failed the visible pytest tests:", feedback.strip()])
        return "\n".join(parts)


def _fn(family: str, tag: str) -> str:
    return f"{family}_{tag}"


def _task_id(split: str, family: str, idx: int, seed: int) -> str:
    digest = hashlib.sha1(f"{split}:{family}:{idx}:{seed}".encode()).hexdigest()[:8]
    return f"{split}_{family}_{idx:03d}_{digest}"


def _make_family(family: str, fn: str, rng: np.random.Generator) -> tuple[str, str, str, str]:
    """Return (buggy_code, reference_code, visible_tests, hidden_tests)."""
    if family == "clamp_value":
        buggy = f'''def {fn}(value, low, high):
    if low > high:
        raise ValueError("low must be <= high")
    if value < low:
        return low
    if value > high:
        return low
    return value
'''
        reference = f'''def {fn}(value, low, high):
    if low > high:
        raise ValueError("low must be <= high")
    if value < low:
        return low
    if value > high:
        return high
    return value
'''
        visible = f'''import pytest
from solution import {fn}

def test_visible_inside():
    assert {fn}(5, 0, 10) == 5

def test_visible_low():
    assert {fn}(-2, 0, 10) == 0

def test_visible_high():
    assert {fn}(12, 0, 10) == 10
'''
        hidden = f'''import pytest
from solution import {fn}

def test_high():
    assert {fn}(12, 0, 10) == 10

def test_negative_range():
    assert {fn}(-5, -3, 7) == -3

def test_point():
    assert {fn}(4, 4, 4) == 4

def test_invalid_range():
    with pytest.raises(ValueError):
        {fn}(1, 5, 2)
'''
    elif family == "merge_intervals":
        buggy = f'''def {fn}(intervals):
    ordered = sorted(intervals)
    merged = []
    for start, end in ordered:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged
'''
        reference = f'''def {fn}(intervals):
    if not intervals:
        return []
    ordered = sorted((tuple(p) for p in intervals), key=lambda p: (p[0], p[1]))
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged
'''
        visible = f'''from solution import {fn}

def test_merge_overlap():
    assert {fn}([(1, 3), (2, 4)]) == [(1, 4)]

def test_empty():
    assert {fn}([]) == []

def test_nested_visible():
    assert {fn}([(1, 10), (2, 3)]) == [(1, 10)]
'''
        hidden = f'''from solution import {fn}

def test_nested_interval():
    assert {fn}([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]

def test_adjacent():
    assert {fn}([(1, 2), (2, 3)]) == [(1, 3)]

def test_unsorted():
    assert {fn}([(5, 6), (1, 2), (3, 4)]) == [(1, 2), (3, 4), (5, 6)]

def test_does_not_mutate():
    data = [(3, 4), (1, 2)]
    {fn}(data)
    assert data == [(3, 4), (1, 2)]
'''
    elif family == "parse_duration":
        buggy = f'''import re

def {fn}(text):
    total = 0
    for value, unit in re.findall(r"(\\d+)([hms])", text):
        if unit == "h":
            total += int(value) * 60
        elif unit == "m":
            total += int(value) * 60
        else:
            total += int(value) * 10
    return total
'''
        reference = f'''import re

def {fn}(text):
    text = text.strip()
    if not text:
        raise ValueError("empty duration")
    pos = 0
    total = 0
    for match in re.finditer(r"(\\d+)([hms])", text):
        if match.start() != pos:
            raise ValueError("invalid duration")
        value = int(match.group(1))
        unit = match.group(2)
        total += value * {{"h": 3600, "m": 60, "s": 1}}[unit]
        pos = match.end()
    if pos != len(text) or pos == 0:
        raise ValueError("invalid duration")
    return total
'''
        visible = f'''from solution import {fn}

def test_hours():
    assert {fn}("2h") == 7200

def test_minutes():
    assert {fn}("45m") == 2700

def test_seconds():
    assert {fn}("30s") == 30
'''
        hidden = f'''import pytest
from solution import {fn}

def test_mixed_units():
    assert {fn}("1h2m3s") == 3723

def test_spaces():
    assert {fn}(" 2m ") == 120

def test_invalid_garbage():
    with pytest.raises(ValueError):
        {fn}("2 hours")

def test_invalid_empty():
    with pytest.raises(ValueError):
        {fn}("")
'''
    elif family == "rle_encode":
        buggy = f'''def {fn}(text):
    if not text:
        return ""
    out = []
    prev = text[0]
    count = 0
    for ch in text:
        if ch == prev:
            count += 1
        else:
            out.append(f"{{prev}}{{count}}")
            prev = ch
            count = 1
    return "".join(out)
'''
        reference = f'''def {fn}(text):
    if not text:
        return ""
    out = []
    prev = text[0]
    count = 1
    for ch in text[1:]:
        if ch == prev:
            count += 1
        else:
            out.append(f"{{prev}}{{count}}")
            prev = ch
            count = 1
    out.append(f"{{prev}}{{count}}")
    return "".join(out)
'''
        visible = f'''from solution import {fn}

def test_basic():
    assert {fn}("aaabb") == "a3b2"

def test_empty():
    assert {fn}("") == ""
'''
        hidden = f'''from solution import {fn}

def test_single():
    assert {fn}("x") == "x1"

def test_mixed():
    assert {fn}("aabccccc") == "a2b1c5"

def test_capitals():
    assert {fn}("ZZa") == "Z2a1"
'''
    elif family == "rotate_list":
        buggy = f'''def {fn}(nums, k):
    if not nums:
        return []
    return nums[k:] + nums[:k]
'''
        reference = f'''def {fn}(nums, k):
    n = len(nums)
    if n == 0:
        return []
    k = k % n
    if k == 0:
        return list(nums)
    return list(nums[-k:]) + list(nums[:-k])
'''
        visible = f'''from solution import {fn}

def test_one():
    assert {fn}([1, 2, 3, 4], 1) == [4, 1, 2, 3]

def test_empty():
    assert {fn}([], 3) == []
'''
        hidden = f'''from solution import {fn}

def test_large_k():
    assert {fn}([1, 2, 3], 5) == [2, 3, 1]

def test_negative_k():
    assert {fn}([1, 2, 3, 4], -1) == [2, 3, 4, 1]

def test_zero_k():
    assert {fn}([1, 2], 0) == [1, 2]

def test_tuple_input_returns_list():
    assert {fn}((1, 2, 3), 1) == [3, 1, 2]
'''
    elif family == "word_counts":
        buggy = f'''def {fn}(text):
    counts = {{}}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda item: -item[1])
'''
        reference = f'''import re

def {fn}(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    counts = {{}}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))
'''
        visible = f'''from solution import {fn}

def test_basic():
    assert {fn}("b a b") == [("b", 2), ("a", 1)]

def test_single():
    assert {fn}("a a") == [("a", 2)]

def test_tie_visible():
    assert {fn}("b a") == [("a", 1), ("b", 1)]
'''
        hidden = f'''from solution import {fn}

def test_punctuation_and_case():
    assert {fn}("Hello, hello! world") == [("hello", 2), ("world", 1)]

def test_ties_alphabetical():
    assert {fn}("b a c") == [("a", 1), ("b", 1), ("c", 1)]

def test_empty():
    assert {fn}("") == []
'''
    elif family == "eval_rpn":
        buggy = f'''def {fn}(tokens):
    stack = []
    for tok in tokens:
        if tok in ("+", "-", "*", "/"):
            a = stack.pop()
            b = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
                stack.append(int(a / b))
        else:
            stack.append(int(tok))
    return stack[-1]
'''
        reference = f'''def {fn}(tokens):
    stack = []
    for tok in tokens:
        if tok in ("+", "-", "*", "/"):
            if len(stack) < 2:
                raise ValueError("invalid expression")
            b = stack.pop()
            a = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
                if b == 0:
                    raise ValueError("division by zero")
                stack.append(int(a / b))
        else:
            stack.append(int(tok))
    if len(stack) != 1:
        raise ValueError("invalid expression")
    return stack[0]
'''
        visible = f'''from solution import {fn}

def test_add():
    assert {fn}(["2", "3", "+"]) == 5

def test_mul():
    assert {fn}(["2", "3", "*"]) == 6

def test_subtract_visible():
    assert {fn}(["5", "2", "-"]) == 3
'''
        hidden = f'''import pytest
from solution import {fn}

def test_subtract_order():
    assert {fn}(["5", "2", "-"]) == 3

def test_nested_expression():
    assert {fn}(["2", "3", "4", "*", "+"]) == 14

def test_division_truncates():
    assert {fn}(["7", "2", "/"]) == 3

def test_division_by_zero():
    with pytest.raises(ValueError):
        {fn}(["1", "0", "/"])

def test_malformed():
    with pytest.raises(ValueError):
        {fn}(["1", "+"])
'''
    elif family == "flatten_dict":
        buggy = f'''def {fn}(data, prefix=""):
    out = {{}}
    for key, value in data.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                out[f"{{key}}.{{sub_key}}"] = sub_value
        else:
            out[key] = value
    return out
'''
        reference = f'''def {fn}(data, prefix=""):
    out = {{}}
    for key, value in data.items():
        name = f"{{prefix}}.{{key}}" if prefix else str(key)
        if isinstance(value, dict):
            out.update({fn}(value, name))
        else:
            out[name] = value
    return out
'''
        visible = f'''from solution import {fn}

def test_flat():
    assert {fn}({{"a": 1, "b": 2}}) == {{"a": 1, "b": 2}}

def test_one_level():
    assert {fn}({{"a": 1, "b": {{"c": 2}}}}) == {{"a": 1, "b.c": 2}}

def test_nested_visible():
    assert {fn}({{"a": {{"b": {{"c": 3}}}}}}) == {{"a.b.c": 3}}
'''
        hidden = f'''from solution import {fn}

def test_three_levels():
    assert {fn}({{"a": {{"b": {{"c": 3}}}}}}) == {{"a.b.c": 3}}

def test_prefix():
    assert {fn}({{"x": 1}}, prefix="root") == {{"root.x": 1}}

def test_empty():
    assert {fn}({{}}) == {{}}
'''
    else:
        raise ValueError(f"unknown family {family!r}")
    return buggy, reference, visible, hidden


def make_bugfix_task(
    family: str, *, idx: int, split: str, seed: int, rng: np.random.Generator | None = None
) -> BugFixTask:
    # Function names must be unique across splits: otherwise held-out tasks
    # would reuse the exact training function name (leakage).
    tag = f"{split}_{idx:03d}" if split else f"{idx:03d}"
    fn = _fn(family, tag)
    buggy, reference, visible, hidden = _make_family(family, fn, rng or np.random.default_rng(seed + idx))
    return BugFixTask(
        task_id=_task_id(split or "task", family, idx, seed),
        family=family,
        function_name=fn,
        buggy_code=buggy,
        reference_code=reference,
        visible_tests=visible,
        hidden_tests=hidden,
        split=split,
    )


def make_bugfix_suite(
    *,
    seed: int = 12_000,
    n_train: int = 24,
    n_dev: int = 8,
    n_probation: int = 8,
    n_locked: int = 12,
) -> dict[str, list[BugFixTask]]:
    """Build disjoint split tasks (family-cycled, deterministic seeds)."""
    counts = {
        "train": int(n_train),
        "dev": int(n_dev),
        "probation": int(n_probation),
        "locked": int(n_locked),
    }
    split_seed = {
        "train": seed,
        "dev": seed + 1_000,
        "probation": seed + 2_000,
        "locked": seed + 3_000,
    }
    suites: dict[str, list[BugFixTask]] = {}
    for split, n in counts.items():
        tasks = []
        for idx in range(n):
            family = FAMILIES[idx % len(FAMILIES)]
            task_rng = np.random.default_rng(split_seed[split] + idx * 101)
            tasks.append(
                make_bugfix_task(
                    family, idx=idx, split=split, seed=split_seed[split],
                    rng=task_rng,
                )
            )
        suites[split] = tasks
    return suites


def make_retention_examples() -> list[tuple[list[dict[str, str]], str]]:
    """Small general coding/chat capability retention set (prompt msgs, ref)."""
    qa = [
        (
            "What does the Python keyword `yield` do in one sentence?",
            "`yield` pauses a generator function and produces a value, resuming where it left off on the next iteration.",
        ),
        (
            "Write a Python expression that returns the length of the list `items`.",
            "len(items)",
        ),
        (
            "What is the time complexity of binary search on a sorted array of n items?",
            "O(log n)",
        ),
        (
            "How do you create an empty dictionary in Python?",
            "{}",
        ),
        (
            "What does `git status` show?",
            "It shows the working tree status: modified, staged, and untracked files.",
        ),
        (
            "Name two common Python data structures for storing key-value pairs.",
            "dict and collections.defaultdict",
        ),
        (
            "Write a Python expression to test whether integer n is even.",
            "n % 2 == 0",
        ),
        (
            "What does HTTP status code 404 mean?",
            "The requested resource was not found.",
        ),
        (
            "What is the purpose of a try/except block in Python?",
            "It handles exceptions raised in the try block with matching except handlers.",
        ),
        (
            "Give the Python expression to join strings in a list `parts` with commas.",
            "','.join(parts)",
        ),
        (
            "What is the result of `sorted({3, 1, 2})` in Python?",
            "[1, 2, 3]",
        ),
        (
            "What is the difference between a list and a tuple in Python?",
            "Lists are mutable; tuples are immutable.",
        ),
    ]
    return [
        ([{"role": "user", "content": q}], a) for q, a in qa
    ]


def _extract_named_function(source: str, function_name: str) -> str | None:
    try:
        tree = ast.parse(source)
    except Exception:
        return None
    func = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            func = node
            break
    if func is None:
        return None
    parts = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(source, node)
            if seg:
                parts.append(seg)
    seg = ast.get_source_segment(source, func)
    if seg:
        parts.append(seg)
    return "\n".join(parts).strip()


def extract_code_from_response(text: str, function_name: str) -> str:
    """Extract only the corrected function (plus imports) from a model response."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        m_unclosed = re.search(r"```(?:python|py)?\s*\n?(.*)", text, flags=re.S | re.I)
        if m_unclosed:
            blocks = [m_unclosed.group(1)]
    for source in [*blocks, text]:
        extracted = _extract_named_function(source, function_name)
        if extracted:
            return extracted
    if blocks:
        return blocks[0].split("```")[0].strip()
    match = re.search(
        rf"((?:^[ \t]*def[ \t]+{re.escape(function_name)}\b.*?(?=\n\S|\Z)))",
        text,
        flags=re.S | re.M,
    )
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_junit(xml_path: Path) -> tuple[int, int, tuple[tuple[str, bool], ...]]:
    if not xml_path.exists():
        return 0, 0, ()
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return 0, 0, ()
    total = 0
    failed = 0
    outcomes: list[tuple[str, bool]] = []
    for case in root.iter("testcase"):
        total += 1
        ok = not (
            case.find("failure") is not None
            or case.find("error") is not None
            or case.find("skipped") is not None
        )
        if not ok:
            failed += 1
        outcomes.append((str(case.attrib.get("name", f"test_{total}")), bool(ok)))
    return total, max(0, total - failed), tuple(outcomes)


_FEEDBACK_NORMALIZERS = (
    # pytest's wall-clock summary line only: "1 failed, 1 passed in 0.15s
    # (0:00:01)", with or without the "====" rule around it.
    (
        re.compile(
            r"(?m)^((?:=+ )?(?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|"
            r"xpassed|warnings?)(?:, )?)+|(?:=+ )?no tests ran) in \d+(?:\.\d+)?s"
            r"(?: \(\d+:\d{2}:\d{2}\))?(?= =+$|$)"
        ),
        r"\1 in 0.00s",
    ),
    # the verifier's random work directory and pytest's numbered tmp_path root
    (re.compile(r"nme_hybrid_pytest_[A-Za-z0-9_]+"), "nme_hybrid_pytest_x"),
    (re.compile(r"pytest-of-[^/\s'\"]+/pytest-\d+"), "pytest-of-user/pytest-0"),
    # object addresses in default reprs ("<Foo object at 0x7f...>")
    (re.compile(r"\bat 0x[0-9a-fA-F]{6,}\b"), "at 0x0"),
)


def normalize_pytest_feedback(text: str) -> str:
    """Strip run-to-run noise (durations, temp paths, addresses) from pytest output.

    The retry prompt embeds the failing run's pytest output.  Left raw, the
    wall-clock duration alone makes that prompt differ between otherwise
    identical runs, and a greedy retry can then pass in one run and fail in
    the next.
    """
    out = str(text)
    for pattern, repl in _FEEDBACK_NORMALIZERS:
        out = pattern.sub(repl, out)
    return out


class RealPytestVerifier:
    """Execute generated solution under a real pytest subprocess."""

    def __init__(
        self,
        *,
        timeout: float = 12.0,
        work_root: str | None = None,
        hash_seeds: tuple[int, ...] | None = None,
    ):
        self.timeout = float(timeout)
        self.work_root = work_root
        # Opt-in.  Python randomizes str hashing per process, so code whose
        # result depends on set iteration order (``list({...})``) passes or
        # fails by chance from one pytest subprocess to the next.  With
        # ``hash_seeds`` each verification runs once per seed, in order, under
        # ``PYTHONHASHSEED=<seed>`` and passes only if every run passes; the
        # first failing run is returned, so verdict and output are a function
        # of the code alone.  None keeps the inherited (random) behaviour.
        self.hash_seeds = tuple(int(s) for s in hash_seeds) if hash_seeds else None
        for seed in self.hash_seeds or ():
            if not 0 <= seed <= 4294967295:
                raise ValueError(f"hash seed {seed} outside [0, 4294967295]")

    def verify(self, solution_code: str, test_code: str, *, filename: str = "test_solution.py") -> PytestResult:
        if not solution_code or not solution_code.strip():
            return PytestResult(False, 2, 0, 0, "empty solution", False, ())
        if not self.hash_seeds:
            return self._verify_once(solution_code, test_code, hash_seed=None)
        result = None
        for seed in self.hash_seeds:
            result = self._verify_once(solution_code, test_code, hash_seed=seed)
            if not result.passed:
                break
        return result

    def _verify_once(self, solution_code: str, test_code: str, *, hash_seed: int | None) -> PytestResult:
        root = self.work_root
        if root is not None:
            Path(root).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="nme_hybrid_pytest_", dir=root
        ) as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "solution.py").write_text(solution_code + "\n")
            (tmp_path / "test_solution.py").write_text(test_code + "\n")
            xml_path = tmp_path / "result.xml"
            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            if hash_seed is not None:
                env["PYTHONHASHSEED"] = str(int(hash_seed))
            # Solution/test code may import real repo modules (e.g. the
            # repo-API adaptation benchmark imports nme.idle_sleep).
            env["PYTHONPATH"] = os.pathsep.join(
                [str(tmp_path), str(Path(__file__).resolve().parents[1])]
            )
            try:
                proc = subprocess.run(
                    [
                        sys.executable, "-m", "pytest", "-q", "--tb=short",
                        "--disable-warnings", "--junitxml", str(xml_path),
                        "test_solution.py",
                    ],
                    cwd=str(tmp_path),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                out = (proc.stdout or "") + (proc.stderr or "")
                total, passed, outcomes = _parse_junit(xml_path)
                if total == 0:
                    total, passed = 1, 1 if proc.returncode == 0 else 0
                    outcomes = (("pytest", proc.returncode == 0),)
                return PytestResult(
                    passed=bool(proc.returncode == 0),
                    returncode=int(proc.returncode),
                    tests_total=int(total),
                    tests_passed=int(passed),
                    output=out[-4000:],
                    timed_out=False,
                    outcomes=outcomes,
                )
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                return PytestResult(
                    False, 124, 0, 0, out[-2000:] + "\nTIMEOUT", timed_out=True,
                    outcomes=(),
                )

    def verify_task(self, solution_code: str, task: BugFixTask, *, hidden: bool = True) -> PytestResult:
        return self.verify(
            solution_code,
            task.hidden_tests if hidden else task.visible_tests,
        )
