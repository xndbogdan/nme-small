"""Pytest-verified practice-task generator for the repo-API suite.

A repo-API stage trains on 3-4 verified stream pairs, and some API members
never appear in any training completion.  This module lets the model invent
extra practice exercises at wake time (with the API source in the prompt, the
same information the wake prompt already has), and keeps only the ones that
survive real pytest:

  * the model's reference solution passes ALL of its own tests;
  * the same module with only the target function's body replaced by the
    sleep-prompt stub FAILS at least one test in a genuine test run (same
    number of collected tests, pytest exit code 1), so the tests demonstrably
    test the function (red -> green);
  * at least ``min_tests`` tests are collected;
  * the solution reads / calls the target API member (ast check);
  * the exercise does not collide with / copy a held-out task (dev, probation,
    locked of ALL stages): function name, identifier-insensitive source
    similarity, and behaviour (it must not pass a held-out task's hidden
    tests); and it is not a duplicate of a train or practice task.

Accepted exercises become ``RepoApiTask`` objects with ``split="practice"``,
so ``build_repo_api_sleep_prompt`` gives exactly the sleep-pair format the
stream uses (no API source, no tests, stubbed body), and ``SleepEpisode``
records with ``source="practice"``.

Held-out tasks are only ever used as a rejection filter; they are never shown
to the model.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from nme.hybrid_bugfix import PytestResult, RealPytestVerifier
from nme.hybrid_repo_api import (
    REPO_API_FAMILIES,
    RepoApiTask,
    _peak_vram_gb,
    _reset_peak_vram,
    api_excerpt,
    build_repo_api_sleep_prompt,
    has_function,
    verify_repo_api_solution,
)
from nme.idle_sleep import SleepEpisode, make_patch_diff, new_episode_id

PRACTICE_SPLIT = "practice"
PRACTICE_SOURCE = "practice"
PRACTICE_PROMPT_MARKER = "Invent ONE small, self-contained practice exercise"
PRACTICE_SYSTEM_PROMPT = (
    "You are a careful Python programmer writing practice exercises for this "
    "repository's private API. Follow the requested output format exactly. "
    "No explanation."
)
PRACTICE_OUTCOMES: tuple[str, ...] = (
    "accepted",
    "parse_error",
    "reference_failed",
    "stub_passed",
    "stub_error",
    "too_few_tests",
    "member_unused",
    "leak_name",
    "leak_similarity",
    "leak_behaviour",
    "duplicate",
)
HELDOUT_SPLITS: tuple[str, ...] = ("dev", "probation", "locked")
_PLACEHOLDER_FN = "_practice_fn_"
_STUB_MESSAGE = "implement using the repository nme.idle_sleep API"
_CALLABLE_KINDS = ("function", "class", "method", "property")
MEMBER_ORDERS: tuple[str, ...] = ("least_used", "callables_first")


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------
def _is_public(name: str) -> bool:
    return bool(name) and not name.startswith("_")


def _class_members(node: ast.ClassDef) -> list[tuple[str, str]]:
    members: list[tuple[str, str]] = []

    def add(name: str, kind: str) -> None:
        if _is_public(name) and name not in [m for m, _k in members]:
            members.append((name, kind))

    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            add(item.target.id, "field")
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    add(target.id, "field")
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = {
                d.id if isinstance(d, ast.Name) else d.attr if isinstance(d, ast.Attribute) else ""
                for d in item.decorator_list
            }
            is_property = bool(decorators & {"property", "cached_property"})
            add(item.name, "property" if is_property else "method")
    return members


def api_member_kinds_from_source(source: str) -> dict[str, str]:
    """``{member: kind}`` in source order; kind is one of
    ``function`` / ``class`` / ``method`` / ``property`` / ``field``."""
    tree = ast.parse(source)
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_public(node.name):
                out.setdefault(node.name, "function")
        elif isinstance(node, ast.ClassDef) and _is_public(node.name):
            out.setdefault(node.name, "class")
            for member, kind in _class_members(node):
                out.setdefault(f"{node.name}.{member}", kind)
    return out


def api_surface_from_source(source: str) -> list[str]:
    """Public API members of ``source`` in source order.

    Module functions are listed by name, classes by name (the constructor)
    followed by ``Class.member`` for every public dataclass field / class
    attribute, method and property.  Names starting with an underscore are
    skipped (so are instance attributes that only exist inside ``__init__``).
    """
    return list(api_member_kinds_from_source(source))


def api_surface(stage: int) -> list[str]:
    """Public API members in one stage's excerpt (deterministic, source order)."""
    return api_surface_from_source(api_excerpt(int(stage)))


def api_member_kinds(stage: int) -> dict[str, str]:
    return api_member_kinds_from_source(api_excerpt(int(stage)))


def solution_uses_member(code: str, member: str) -> bool:
    """True if ``code`` reads / calls ``member`` (ast check).

    ``"read_episodes"`` matches a ``read_episodes`` name or ``x.read_episodes``
    attribute.  ``"SleepEpisode.verified"`` matches a ``.verified`` attribute
    that is READ (``ast.Load``; types are not resolved).  Writing a field
    (``SleepEpisode(verified=...)`` keyword, ``ep.verified = ...``) does not
    count as using it: constructing an episode exercises the ``SleepEpisode``
    constructor member, not the fact that the field can be read back.  Import
    statements alone do not count either.
    """
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    owner, _, attr = str(member).rpartition(".")
    for node in ast.walk(tree):
        if not owner:
            if isinstance(node, ast.Name) and node.id == attr:
                return True
            if isinstance(node, ast.Attribute) and node.attr == attr:
                return True
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == attr
            and isinstance(node.ctx, ast.Load)
        ):
            return True
    return False


def member_usage_counts(members: Sequence[str], solutions: Sequence[str]) -> dict[str, int]:
    """How many of ``solutions`` read / call each member."""
    return {
        m: int(sum(1 for code in solutions if solution_uses_member(str(code), m)))
        for m in members
    }


def order_members_by_usage(
    members: Sequence[str],
    solutions: Sequence[str],
    kinds: dict[str, str] | None = None,
) -> list[str]:
    """Members read / called by the fewest of ``solutions`` first (stable).

    With ``kinds`` (``api_member_kinds``), functions / classes / methods /
    properties additionally come before plain data fields
    (``member_order="callables_first"``).
    """
    counts = member_usage_counts(members, solutions)

    def rank(m: str) -> int:
        if kinds is None:
            return 0
        return 0 if kinds.get(m, "function") in _CALLABLE_KINDS else 1

    return sorted(members, key=lambda m: (rank(m), counts[m]))


def trim_test_functions(tests: str, max_tests: int) -> str:
    """Keep the first ``max_tests`` top-level ``test_*`` functions (helpers stay)."""
    try:
        tree = ast.parse(tests)
    except Exception:
        return str(tests)
    lines = str(tests).splitlines()
    drop: list[tuple[int, int]] = []
    seen = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            seen += 1
            if seen > int(max_tests):
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                drop.append((start - 1, int(node.end_lineno)))
    for start, end in reversed(drop):
        while end < len(lines) and not lines[end].strip():
            end += 1
        del lines[start:end]
    return "\n".join(lines).rstrip() + "\n"


trim_test_functions.__test__ = False  # not a pytest test despite the name


# ---------------------------------------------------------------------------
# Request prompt
# ---------------------------------------------------------------------------
def format_practice_exercise(function_name: str, spec: str, solution: str, tests: str) -> str:
    """The strict reply format (also used for the in-prompt example)."""
    return "\n".join(
        [
            f"FUNCTION: {function_name}",
            f"SPEC: {' '.join(str(spec).split())}",
            "SOLUTION:",
            "```python",
            str(solution).strip(),
            "```",
            "TESTS:",
            "```python",
            str(tests).strip(),
            "```",
        ]
    )


def practice_request_message(
    stage: int,
    member: str,
    *,
    example_task: RepoApiTask | None = None,
    avoid_names: Sequence[str] = (),
    api_source: str | None = None,
    example_max_tests: int = 3,
    solved_example: tuple[RepoApiTask, str] | None = None,
) -> str:
    """User message asking for one practice exercise on ``member``.

    ``solved_example`` (opt-in, "variation" mode) is ``(stream task, the
    model's own visible-verified solution)``.  The request then asks for a
    variation of that solved exercise: same structure and the same rule for
    which records count, a different question built around ``member``.  The
    block shows the solution the model itself wrote and the task's VISIBLE
    tests, i.e. nothing the wake prompt did not already contain.
    """
    if example_task is not None and example_task.split != "train":
        raise ValueError(
            f"practice format example must be a train-split task, got {example_task.split!r}"
        )
    if solved_example is not None and solved_example[0].split != "train":
        raise ValueError(
            f"solved example must be a train-split task, got {solved_example[0].split!r}"
        )
    source = api_excerpt(int(stage)) if api_source is None else str(api_source)
    if solved_example is not None:
        intro = (
            f"{PRACTICE_PROMPT_MARKER} for the repository API shown below. The exercise is a "
            "VARIATION of the solved exercise at the end: keep its structure and its rule for which "
            "records count (if it only uses verified episodes, yours must too, in the same way), and "
            "change what is grouped, counted, filtered or returned so that it is built around the "
            "target API member."
        )
    else:
        intro = (
            f"{PRACTICE_PROMPT_MARKER} for the repository API shown below. The exercise is a "
            "single new Python function whose reference solution uses the target API member."
        )
    parts = [
        intro,
        "",
        f"Target API member: {member}",
        "",
        "Repository API (real code from this repo, importable as `nme.idle_sleep`):",
        "```python",
        source.strip(),
        "```",
        "",
        "Rules:",
        "- Pick a NEW descriptive snake_case function name."
        + (f" Do not reuse any of: {', '.join(avoid_names)}." if avoid_names else ""),
        f"- The solution is a complete Python module: it imports what it needs from "
        f"nme.idle_sleep, defines the function, and really uses `{member}`. Keep it "
        "small (under 25 lines) and deterministic.",
        "- The tests are a complete pytest file with exactly 3 short `test_*` functions. "
        "Import the function with `from solution import <function name>` and the API with "
        "`from nme.idle_sleep import ...`. Use the `tmp_path` fixture for every file "
        "or directory. Define any helper inside the test file.",
        "- The tests must fail when the function body is not implemented, and pass "
        "with your solution.",
    ]
    if solved_example is not None:
        solved_task, solved_code = solved_example
        parts.extend(
            [
                "- Build the test data with the same helper functions the solved exercise's "
                "tests use (copy the helpers you need into your test file).",
                "",
                "Solved exercise (invent a DIFFERENT one in this style):",
                format_practice_exercise(
                    solved_task.function_name,
                    solved_task.description,
                    str(solved_code),
                    trim_test_functions(solved_task.visible_tests, example_max_tests),
                ),
            ]
        )
    elif example_task is not None:
        parts.extend(
            [
                "",
                "Format example (an existing exercise for this API; invent a DIFFERENT one):",
                format_practice_exercise(
                    example_task.function_name,
                    example_task.description,
                    example_task.reference_code,
                    trim_test_functions(example_task.hidden_tests, example_max_tests),
                ),
            ]
        )
    parts.extend(
        [
            "",
            "Reply with exactly these four labelled parts and nothing else:",
            "FUNCTION: <function name>",
            "SPEC: <one or two sentences saying what the function does>",
            "SOLUTION:",
            "```python",
            "<reference solution module>",
            "```",
            "TESTS:",
            "```python",
            "<pytest file>",
            "```",
        ]
    )
    return "\n".join(parts)


def build_practice_request_prompt(
    backbone,
    stage: int,
    member: str,
    *,
    example_task: RepoApiTask | None = None,
    avoid_names: Sequence[str] = (),
    system_prompt: str = PRACTICE_SYSTEM_PROMPT,
    api_source: str | None = None,
    example_max_tests: int = 3,
    solved_example: tuple[RepoApiTask, str] | None = None,
) -> str:
    """Chat prompt asking the model for one practice exercise on ``member``."""
    return backbone.format_prompt(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": practice_request_message(
                    stage,
                    member,
                    example_task=example_task,
                    avoid_names=avoid_names,
                    api_source=api_source,
                    example_max_tests=example_max_tests,
                    solved_example=solved_example,
                ),
            },
        ]
    )


# ---------------------------------------------------------------------------
# Reply parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PracticeCandidate:
    function_name: str
    spec: str
    solution: str
    tests: str
    # True when the reply ended inside the tests block (token limit): the last,
    # possibly cut, top-level definition of the tests was dropped.
    truncated: bool = False


_FENCE_RE = re.compile(
    r"^[ \t]*```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)(^[ \t]*```[ \t]*$|\Z)",
    flags=re.S | re.M,
)
_LABELS = {
    "function": "function", "function name": "function", "name": "function",
    "spec": "spec", "specification": "spec", "description": "spec", "task": "spec",
    "solution": "solution", "reference": "solution", "reference solution": "solution",
    "tests": "tests", "test": "tests", "pytest": "tests", "pytest tests": "tests",
}
_LABEL_RE = re.compile(
    r"^[ \t]*(?:[#>*\-]+[ \t]*)*[*_`]*("
    + "|".join(sorted((re.escape(k) for k in _LABELS), key=len, reverse=True))
    + r")[*_`]*[ \t]*[:：][*_`]*[ \t]*",
    flags=re.I | re.M,
)
_BLOCK_TOKEN_RE = re.compile(r"\x00BLOCK(\d+)\x00")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _top_level_functions(tree: ast.Module) -> list[str]:
    return [
        n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def test_function_names(tests: str) -> list[str]:
    try:
        tree = ast.parse(tests)
    except Exception:
        return []
    return [n for n in _top_level_functions(tree) if n.startswith("test_")]


test_function_names.__test__ = False  # not a pytest test despite the name


def _drop_last_definition(code: str) -> str:
    """Cut ``code`` before its last top-level def / class (and its decorators)."""
    lines = str(code).splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"(?:async\s+def|def|class)\b", lines[i]):
            while i > 0 and lines[i - 1].startswith("@"):
                i -= 1
            return "\n".join(lines[:i]).rstrip()
    return ""


def parse_practice_reply(text: str) -> tuple[PracticeCandidate | None, str]:
    """Tolerant parser: reply text -> (candidate, "") or (None, reason)."""
    if not text or not str(text).strip():
        return None, "empty reply"
    blocks: list[str] = []
    unclosed: set[int] = set()

    def _stash(match: re.Match) -> str:
        blocks.append(match.group(2).strip("\n"))
        if not match.group(3):
            unclosed.add(len(blocks) - 1)
        return f"\x00BLOCK{len(blocks) - 1}\x00\n"

    prose = _FENCE_RE.sub(_stash, str(text))
    if not blocks:
        return None, "no fenced code blocks"

    # Walk labels and blocks in document order.
    events: list[tuple[int, str, Any]] = []
    for m in _LABEL_RE.finditer(prose):
        events.append((m.start(), "label", (_LABELS[m.group(1).lower()], m.end())))
    for m in _BLOCK_TOKEN_RE.finditer(prose):
        events.append((m.start(), "block", int(m.group(1))))
    events.sort(key=lambda e: e[0])
    fields: dict[str, str] = {}
    labelled_blocks: dict[str, int] = {}
    current: str | None = None
    for i, (_pos, kind, value) in enumerate(events):
        if kind == "label":
            current, end = value
            nxt = events[i + 1][0] if i + 1 < len(events) else len(prose)
            if current in ("function", "spec") and current not in fields:
                fields[current] = prose[end:nxt].strip()
        elif current in ("solution", "tests") and current not in labelled_blocks:
            labelled_blocks[current] = int(value)

    def _is_tests(code: str) -> bool:
        return bool(re.search(r"^def\s+test_", code, flags=re.M))

    sol_idx = labelled_blocks.get("solution")
    tests_idx = labelled_blocks.get("tests")
    if tests_idx is None:
        tests_idx = next(
            (i for i, b in enumerate(blocks) if i != sol_idx and _is_tests(b)), None
        )
    if sol_idx is None:
        sol_idx = next(
            (
                i for i, b in enumerate(blocks)
                if i != tests_idx and not _is_tests(b) and re.search(r"^def\s+\w+", b, flags=re.M)
            ),
            None,
        )
    if sol_idx is None:
        return None, "missing solution code block"
    if tests_idx is None:
        return None, "missing tests code block"
    solution, tests = blocks[sol_idx].strip(), blocks[tests_idx].strip()
    if sol_idx in unclosed:
        return None, "reply truncated inside the solution block"
    truncated = tests_idx in unclosed
    if truncated:
        # The reply hit the token limit inside the tests: the last definition
        # may have lost its assertions (and would pass vacuously), so drop it.
        tests = _drop_last_definition(tests)
        if not re.search(r"^def\s+test_", tests, flags=re.M):
            return None, "reply truncated inside the tests block"
    try:
        sol_tree = ast.parse(solution)
    except Exception as exc:
        return None, f"solution is not valid Python: {type(exc).__name__}: {exc}"
    try:
        tests_tree = ast.parse(tests)
    except Exception as exc:
        return None, f"tests are not valid Python: {type(exc).__name__}: {exc}"

    name = ""
    m_name = _IDENT_RE.search(fields.get("function", "").replace("def ", " "))
    if m_name:
        name = m_name.group(0)
    if not name:
        imported = [
            alias.name
            for node in ast.walk(tests_tree)
            if isinstance(node, ast.ImportFrom) and node.module == "solution"
            for alias in node.names
            if alias.name != "*"
        ]
        public = [n for n in _top_level_functions(sol_tree) if _is_public(n)]
        if len(set(imported)) == 1:
            name = imported[0]
        elif len(public) == 1:
            name = public[0]
    if not name:
        return None, "missing function name"
    if name.startswith("test_") or not name.isidentifier():
        return None, f"invalid function name: {name!r}"
    if not has_function(solution, name):
        return None, f"solution does not define function {name!r}"

    spec = " ".join(fields.get("spec", "").split())
    if not spec:
        fn_node = next(
            n for n in sol_tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
        )
        spec = " ".join((ast.get_docstring(fn_node) or "").split())
    if not spec:
        return None, "missing spec"
    return PracticeCandidate(name, spec[:600], solution, tests, truncated), ""


# ---------------------------------------------------------------------------
# Similarity / leak guard
# ---------------------------------------------------------------------------
def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


_SCOPE_NODES = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)


def _scope_bound(node: ast.AST) -> set[str]:
    """Identifiers bound directly in the scope ``node`` opens: parameters,
    assigned / loop / with / except / comprehension variables and the names of
    nested functions / classes.  Nested scopes are not entered; class bodies
    are skipped (their names are reached as attributes)."""
    bound: set[str] = set()
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            continue
        if isinstance(n, _SCOPE_NODES):
            continue
        if isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        stack.extend(ast.iter_child_nodes(n))
    return bound


class _Normalizer(ast.NodeTransformer):
    """Rename the task function to a placeholder and (``rename_locals``) every
    identifier the code binds itself to ``v0, v1, ...`` in order of first
    appearance, scope by scope (a name reused in two scopes gets two
    placeholders, exactly like two different names would).  Imported names
    (the API), builtins, attributes and keyword-argument names are kept."""

    def __init__(self, function_name: str | None, rename_locals: bool = True):
        self.function_name = function_name
        self.rename_locals = bool(rename_locals)
        self.scopes: list[dict[str, str | None]] = []
        self.count = 0

    def _push(self, node: ast.AST) -> None:
        bound = _scope_bound(node) if self.rename_locals else set()
        bound.discard(self.function_name or "")
        self.scopes.append({name: None for name in bound})

    def _name(self, name: str) -> str:
        if self.function_name and name == self.function_name:
            return _PLACEHOLDER_FN
        for scope in reversed(self.scopes):
            if name in scope:
                if scope[name] is None:
                    scope[name] = f"v{self.count}"
                    self.count += 1
                return str(scope[name])
        return name

    def _strip_doc(self, node):
        body = getattr(node, "body", None)
        if body and _is_docstring(body[0]):
            node.body = body[1:] or [ast.Pass()]
        return node

    def visit_Module(self, node):
        self._push(node)
        self.generic_visit(node)
        self.scopes.pop()
        return node

    def _visit_scope(self, node):
        self._push(node)
        self.generic_visit(node)
        self.scopes.pop()
        return node

    visit_Lambda = _visit_scope
    visit_ListComp = _visit_scope
    visit_SetComp = _visit_scope
    visit_DictComp = _visit_scope
    visit_GeneratorExp = _visit_scope

    def visit_FunctionDef(self, node):
        node.name = self._name(node.name)
        return self._strip_doc(self._visit_scope(node))

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node.name = self._name(node.name)
        self.generic_visit(node)
        return self._strip_doc(node)

    def visit_Name(self, node):
        node.id = self._name(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self._name(node.arg)
        node.annotation = None
        return node

    def visit_ExceptHandler(self, node):
        if node.name:
            node.name = self._name(node.name)
        self.generic_visit(node)
        return node

    def visit_Global(self, node):
        node.names = [self._name(n) for n in node.names]
        return node

    visit_Nonlocal = visit_Global


def normalize_solution(
    code: str, function_name: str | None = None, *, rename_locals: bool = True
) -> str:
    """ast-normalised source used for leak / duplicate comparison.

    Drops comments, formatting, docstrings, argument annotations and import
    statements (shared boilerplate), renames the task function to a placeholder
    and alpha-renames every identifier the code binds itself (parameters,
    locals, loop / comprehension variables, helper names) to ``v0, v1, ...``.
    Two solutions that differ only in those respects (the same function written
    with other variable names) normalise to the same text.  API names
    (imports, attributes, keyword-argument names) are kept.
    """
    try:
        tree = ast.parse(str(code))
    except Exception:
        return "\n".join(ln.strip() for ln in str(code).splitlines() if ln.strip())
    tree.body = [
        n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    if tree.body and _is_docstring(tree.body[0]):
        tree.body = tree.body[1:]
    tree = _Normalizer(function_name, rename_locals).visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree).strip()


def solution_similarity(norm_a: str, norm_b: str) -> float:
    """difflib ratio in [0, 1] over two ast-normalised sources."""
    if not norm_a and not norm_b:
        return 1.0
    return float(difflib.SequenceMatcher(None, norm_a, norm_b, autojunk=False).ratio())


def _max_similarity(
    norm: str, refs: Sequence[tuple[str, str]]
) -> tuple[float, str | None]:
    best, best_id = 0.0, None
    for ref_id, ref_norm in refs:
        sim = solution_similarity(norm, ref_norm)
        if sim > best:
            best, best_id = sim, ref_id
    return float(best), best_id


# ---------------------------------------------------------------------------
# Import repair
# ---------------------------------------------------------------------------
_STDLIB_MODULES = (
    "collections", "dataclasses", "functools", "hashlib", "itertools", "json",
    "math", "os", "pytest", "re", "shutil", "tempfile", "time", "uuid",
)
_FROM_IMPORTS = {
    "Path": "pathlib",
    "dataclass": "dataclasses", "asdict": "dataclasses", "field": "dataclasses",
    "timedelta": "datetime", "timezone": "datetime",
    "defaultdict": "collections", "Counter": "collections", "OrderedDict": "collections",
    **{
        name: "typing"
        for name in (
            "Any", "Callable", "Dict", "Iterable", "Iterator", "List", "Mapping",
            "Optional", "Sequence", "Set", "Tuple", "Union",
        )
    },
}


def _idle_sleep_public_names() -> set[str]:
    import nme.idle_sleep as mod

    # Only what the module defines itself, not what it happens to import.
    return {
        n for n in dir(mod)
        if _is_public(n) and getattr(getattr(mod, n), "__module__", None) == mod.__name__
    }


def _unbound_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names read anywhere in the module but never bound in it, and the subset
    of them that is used as ``name.attr``."""
    import builtins

    bound: set[str] = set()
    loaded: set[str] = set()
    attr_bases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            attr_bases.add(node.value.id)
    missing = {n for n in loaded - bound if not hasattr(builtins, n)}
    return missing, attr_bases & missing


def repair_missing_imports(code: str, *, extra_from: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """Add imports for names the code uses but never binds.

    The generating model often forgets ``from pathlib import Path`` or the
    ``nme.idle_sleep`` import in an otherwise correct exercise.  Only names
    with one obvious origin are repaired (common stdlib modules, a few
    ``from``-imports, and the public names of ``nme.idle_sleep``);
    ``extra_from`` maps further names to modules (the tests' ``solution``
    import).  The repaired code still has to pass real pytest to be accepted.
    Returns ``(code, added_import_lines)``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []
    missing, attr_bases = _unbound_names(tree)
    if not missing:
        return code, []
    api_names = _idle_sleep_public_names()
    added: list[str] = []
    for name in sorted(missing):
        if extra_from and name in extra_from:
            added.append(f"from {extra_from[name]} import {name}")
        elif name == "datetime":
            # ``datetime.datetime`` / ``datetime.timedelta`` means the module.
            module_use = any(
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "datetime"
                and n.attr in ("datetime", "timedelta", "timezone", "date")
                for n in ast.walk(tree)
            )
            added.append("import datetime" if module_use else "from datetime import datetime")
        elif name in _STDLIB_MODULES and name in attr_bases:
            added.append(f"import {name}")
        elif name in _FROM_IMPORTS:
            added.append(f"from {_FROM_IMPORTS[name]} import {name}")
        elif name in api_names:
            added.append(f"from nme.idle_sleep import {name}")
    if not added:
        return code, []
    # Insert after a module docstring and any ``from __future__`` imports.
    insert_at = 0
    for stmt in tree.body:
        if _is_docstring(stmt) and insert_at == 0 and stmt is tree.body[0]:
            insert_at = stmt.end_lineno or 0
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            insert_at = stmt.end_lineno or insert_at
        else:
            break
    lines = code.split("\n")
    lines[insert_at:insert_at] = added
    return "\n".join(lines), added



def heldout_tasks_of(suite: dict[str, list[RepoApiTask]]) -> list[RepoApiTask]:
    """dev + probation + locked tasks of ALL stages."""
    return [t for split in HELDOUT_SPLITS for t in suite.get(split, [])]


# ---------------------------------------------------------------------------
# Practice task / verification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PracticeTask:
    """An accepted practice exercise wrapping a ``RepoApiTask`` (split="practice")."""

    task: RepoApiTask
    member: str
    reference_result: PytestResult
    stub_result: PytestResult
    max_heldout_similarity: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def function_name(self) -> str:
        return self.task.function_name

    @property
    def stage(self) -> int:
        return int(self.task.stage)

    @property
    def family(self) -> str:
        return self.task.family

    @property
    def description(self) -> str:
        return self.task.description

    @property
    def reference_code(self) -> str:
        return self.task.reference_code

    @property
    def hidden_tests(self) -> str:
        return self.task.hidden_tests


def _stubbed_tree(code: str, function_name: str) -> tuple[ast.Module, ast.AST]:
    """Parse ``code`` and replace the body of top-level ``function_name`` by the
    sleep-prompt stub (``raise NotImplementedError(...)``)."""
    tree = ast.parse(str(code))
    target = next(
        (
            n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function_name
        ),
        None,
    )
    if target is None:
        raise ValueError(f"solution does not define function {function_name!r}")
    target.body = ast.parse(f"raise NotImplementedError({_STUB_MESSAGE!r})").body
    ast.fix_missing_locations(tree)
    return tree, target


def practice_stub(candidate: PracticeCandidate) -> str:
    """Imports + real signature + NotImplementedError: what the sleep prompt shows.

    Built from the ast (not line heuristics), so trailing comments, one-line
    defs, decorators and helper functions defined before the target cannot
    leak body lines into the prompt or lose the signature.  Helper functions
    are part of the answer and are not shown.
    """
    tree, target = _stubbed_tree(candidate.solution, candidate.function_name)
    imports = [
        ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    head = "\n".join(imports) + "\n\n\n" if imports else ""
    # Same raise line (double quotes) as the stream stub.
    body = ast.unparse(target).replace(repr(_STUB_MESSAGE), f'"{_STUB_MESSAGE}"')
    return head + body


def practice_red_stub(candidate: PracticeCandidate) -> str:
    """The solution module with ONLY the target function's body stubbed.

    This is what the red run executes: helpers, constants and imports stay, so
    a failing test can only be caused by the missing target body.
    """
    tree, _target = _stubbed_tree(candidate.solution, candidate.function_name)
    return ast.unparse(tree)


def heldout_behaviour_score(
    candidate: PracticeCandidate,
    heldout_tasks: Sequence[RepoApiTask],
    verifier: RealPytestVerifier,
    *,
    threshold: float = 1.0,
) -> tuple[float, str | None]:
    """Best fraction of a held-out task's hidden tests the candidate passes.

    For every held-out task the candidate solution is exposed under that
    task's function name and run against the task's hidden tests with the real
    verifier.  Stops at the first task whose fraction reaches ``threshold``.
    """
    best, best_id = 0.0, None
    for task in heldout_tasks:
        if not task.hidden_tests.strip() or task.function_name == candidate.function_name:
            continue
        aliased = (
            candidate.solution.rstrip()
            + f"\n\n\ndef {task.function_name}(*args, **kwargs):\n"
            + f"    return {candidate.function_name}(*args, **kwargs)\n"
        )
        res = verify_repo_api_solution(aliased, task, hidden=True, verifier=verifier)
        frac = (
            float(res.tests_passed) / float(res.tests_total)
            if int(res.tests_total) > 0 and not res.timed_out else 0.0
        )
        if frac > best:
            best, best_id = frac, task.task_id
        if best >= float(threshold):
            break
    return float(best), best_id


def candidate_to_task(
    candidate: PracticeCandidate, stage: int, *, variant: int = 0
) -> RepoApiTask:
    family = REPO_API_FAMILIES[int(stage)]
    digest = hashlib.sha1(
        f"{PRACTICE_SPLIT}:{family}:{candidate.function_name}:{candidate.solution}".encode()
    ).hexdigest()[:8]
    return RepoApiTask(
        task_id=f"{PRACTICE_SPLIT}_{family}_{int(variant):03d}_{digest}",
        family=family,
        stage=int(stage),
        split=PRACTICE_SPLIT,
        variant=int(variant),
        function_name=candidate.function_name,
        description=candidate.spec,
        api_excerpt="",
        # A non-train task's buggy_code is shown verbatim by the sleep prompt,
        # so storing the stub gives the same prompt shape as a stream pair.
        buggy_code=practice_stub(candidate),
        reference_code=candidate.solution,
        visible_tests="",
        hidden_tests=candidate.tests,
    )


def check_practice_candidate(
    candidate: PracticeCandidate,
    *,
    stage: int,
    member: str,
    verifier: RealPytestVerifier,
    heldout_tasks: Sequence[RepoApiTask],
    train_tasks: Sequence[RepoApiTask] = (),
    accepted: Sequence[PracticeTask] = (),
    leak_threshold: float = 0.9,
    duplicate_threshold: float = 0.9,
    min_tests: int = 2,
    variant: int = 0,
    behaviour_guard: bool = True,
    behaviour_leak_threshold: float = 1.0,
) -> tuple[str, str, PracticeTask | None, dict[str, Any]]:
    """Run every acceptance check on one parsed candidate.

    Returns ``(outcome, reason, practice_task_or_None, info)``; ``info`` always
    carries ``max_heldout_similarity``.  Static checks (leak guard, member use,
    duplicates, test count) run before the real pytest runs: reference (green),
    target-body stub (red) and, for candidates that survive both, the
    behavioural leak guard (the candidate must not pass all hidden tests of a
    held-out task of the same stage; ``max_heldout_test_pass_fraction`` is
    recorded).
    """
    # Forgotten imports are the most common reason an otherwise sound
    # exercise fails; repair the unambiguous ones before any check.
    solution, sol_imports = repair_missing_imports(candidate.solution)
    tests, test_imports = repair_missing_imports(
        candidate.tests, extra_from={candidate.function_name: "solution"}
    )
    if sol_imports or test_imports:
        candidate = replace(candidate, solution=solution, tests=tests)
    norm = normalize_solution(candidate.solution, candidate.function_name)
    heldout_refs = [
        (t.task_id, normalize_solution(t.reference_code, t.function_name))
        for t in heldout_tasks
    ]
    max_heldout, nearest_heldout = _max_similarity(norm, heldout_refs)
    info: dict[str, Any] = {
        "max_heldout_similarity": float(max_heldout),
        "nearest_heldout_task_id": nearest_heldout,
        "imports_repaired": {"solution": sol_imports, "tests": test_imports},
    }
    try:
        defined = set(_top_level_functions(ast.parse(candidate.solution)))
    except Exception:
        defined = set()
    defined.add(candidate.function_name)

    heldout_names = {t.function_name for t in heldout_tasks}
    clash = sorted(defined & heldout_names)
    if clash:
        return "leak_name", f"function name collides with a held-out task: {clash[0]}", None, info
    if any(norm == ref for _id, ref in heldout_refs):
        return "leak_similarity", "normalised solution equals a held-out reference", None, info
    if max_heldout > float(leak_threshold):
        return (
            "leak_similarity",
            f"similarity {max_heldout:.3f} to held-out {nearest_heldout} exceeds {float(leak_threshold):.2f}",
            None,
            info,
        )

    known_refs = [
        (t.task_id, normalize_solution(t.reference_code, t.function_name))
        for t in list(train_tasks) + [p.task for p in accepted]
    ]
    known_names = {t.function_name for t in train_tasks} | {p.function_name for p in accepted}
    max_known, nearest_known = _max_similarity(norm, known_refs)
    info["max_known_similarity"] = float(max_known)
    info["nearest_known_task_id"] = nearest_known
    if candidate.function_name in known_names:
        return "duplicate", f"function name already used: {candidate.function_name}", None, info
    if any(norm == ref for _id, ref in known_refs) or max_known > float(duplicate_threshold):
        return (
            "duplicate",
            f"similarity {max_known:.3f} to {nearest_known} exceeds {float(duplicate_threshold):.2f}",
            None,
            info,
        )

    if not solution_uses_member(candidate.solution, member):
        return "member_unused", f"solution does not reference {member}", None, info
    n_static_tests = len(test_function_names(candidate.tests))
    if n_static_tests < int(min_tests):
        return "too_few_tests", f"{n_static_tests} test functions (< {int(min_tests)})", None, info

    task = candidate_to_task(candidate, stage, variant=variant)
    ref = verify_repo_api_solution(candidate.solution, task, hidden=True, verifier=verifier)
    info["reference_tests_passed"] = int(ref.tests_passed)
    info["reference_tests_total"] = int(ref.tests_total)
    if not ref.passed or ref.tests_passed != ref.tests_total:
        reason = "timeout" if ref.timed_out else f"{ref.tests_passed}/{ref.tests_total} tests passed"
        info["reference_output_tail"] = str(ref.output)[-600:]
        return "reference_failed", f"reference solution fails its own tests ({reason})", None, info
    if int(ref.tests_total) < int(min_tests):
        return "too_few_tests", f"{ref.tests_total} tests collected (< {int(min_tests)})", None, info
    stub = verify_repo_api_solution(
        practice_red_stub(candidate), task, hidden=True, verifier=verifier
    )
    info["stub_tests_passed"] = int(stub.tests_passed)
    info["stub_tests_total"] = int(stub.tests_total)
    info["stub_returncode"] = int(stub.returncode)
    info["stub_raised_not_implemented"] = "NotImplementedError" in str(stub.output)
    if stub.passed:
        return "stub_passed", "all tests pass on the unimplemented stub", None, info
    # Red must be a genuine test failure: the same tests were collected and ran
    # (pytest exit code 1), not a collection / import error or a timeout.
    if (
        stub.timed_out
        or int(stub.returncode) != 1
        or int(stub.tests_total) != int(ref.tests_total)
        or int(stub.tests_passed) >= int(stub.tests_total)
    ):
        info["stub_output_tail"] = str(stub.output)[-600:]
        return (
            "stub_error",
            "stub run is not a genuine test failure "
            f"(returncode {stub.returncode}, {stub.tests_passed}/{stub.tests_total} tests passed, "
            f"reference collected {ref.tests_total})",
            None,
            info,
        )

    # Behavioural guard: one short pytest run per held-out task of THIS stage
    # (the source-similarity guard above covers the held-out tasks of all stages).
    stage_heldout = [t for t in heldout_tasks if int(t.stage) == int(stage)]
    if behaviour_guard and stage_heldout:
        frac, frac_id = heldout_behaviour_score(
            candidate, stage_heldout, verifier, threshold=behaviour_leak_threshold
        )
        info["max_heldout_test_pass_fraction"] = float(frac)
        info["nearest_heldout_behaviour_task_id"] = frac_id
        if frac >= float(behaviour_leak_threshold):
            return (
                "leak_behaviour",
                f"solution passes {frac * 100:.0f}% of the hidden tests of held-out {frac_id}",
                None,
                info,
            )

    practice = PracticeTask(
        task=task,
        member=str(member),
        reference_result=ref,
        stub_result=stub,
        max_heldout_similarity=float(max_heldout),
        metadata=dict(info),
    )
    return "accepted", "", practice, info


# ---------------------------------------------------------------------------
# Generation loop
# ---------------------------------------------------------------------------
def generate_practice_tasks(
    backbone,
    stage: int,
    verifier: RealPytestVerifier,
    *,
    heldout_tasks: Sequence[RepoApiTask],
    train_tasks: Sequence[RepoApiTask] = (),
    max_tasks: int = 8,
    attempts_per_member: int = 2,
    temperature: float = 0.8,
    seed: int = 0,
    max_new_tokens: int = 1400,
    batch_size: int = 2,
    leak_threshold: float = 0.9,
    duplicate_threshold: float = 0.9,
    min_tests: int = 2,
    members: Sequence[str] | None = None,
    seen_solutions: Sequence[str] | None = None,
    include_example: bool = True,
    max_samples: int | None = None,
    max_seconds: float | None = None,
    behaviour_guard: bool = True,
    example_max_tests: int = 3,
    member_order: str = "least_used",
    solved_examples: Sequence[tuple[RepoApiTask, str]] = (),
) -> tuple[list[PracticeTask], dict[str, Any]]:
    """Ask the model for practice exercises and keep the pytest-verified ones.

    Members are visited round-robin for up to ``attempts_per_member`` passes
    (members with the fewest accepted exercises first), ``batch_size`` prompts
    per ``backbone.generate`` call, until ``max_tasks`` are accepted.  At most
    ``len(members) * attempts_per_member`` candidates are sampled; ``max_samples``
    (candidates) and ``max_seconds`` (wall time, checked between generate
    calls) cap the cost further.  ``report["stopped_by"]`` says which limit
    ended the loop.

    ``heldout_tasks`` (dev + probation + locked of all stages) are used only by
    the leak guard.  ``train_tasks`` are used for de-duplication and for the
    single format example (the stage's train task whose example is shortest,
    tests trimmed to ``example_max_tests``).

    Member order, unless ``members`` is given (then that order is kept): the
    members read / called by the fewest solutions the stage already trains on
    come first.  Those are ``seen_solutions`` (default: this stage's train
    reference solutions; the experiment passes the verified stream
    completions) plus the practice solutions accepted so far, re-counted before
    every generate call, so an accepted exercise that also reads other members
    moves those back in the queue.  ``member_order="callables_first"``
    additionally puts functions / classes / methods / properties before plain
    data fields.  ``report["member_usage"]`` gives, per member, how many seen
    and how many accepted practice solutions use it.

    ``solved_examples`` (opt-in, "variation" mode): ``(stream task, verified
    solution code)`` pairs of this stage.  When given, every request asks for
    a variation of one of them (round-robin over the candidates, in order)
    instead of showing the fixed format example; see
    ``practice_request_message``.  Acceptance checks are unchanged.
    """
    if member_order not in MEMBER_ORDERS:
        raise ValueError(f"member_order must be one of {MEMBER_ORDERS}, got {member_order!r}")
    t_wall = time.perf_counter()
    stage = int(stage)
    bad = [t.task_id for t in train_tasks if t.split != "train"]
    if bad:
        raise ValueError(f"train_tasks must be train-split tasks, got {bad[:3]}")
    stage_train = [t for t in train_tasks if int(t.stage) == stage]
    solved_examples = [(t, str(code)) for t, code in solved_examples]
    bad = [t.task_id for t, _ in solved_examples if t.split != "train" or int(t.stage) != stage]
    if bad:
        raise ValueError(f"solved_examples must be train tasks of stage {stage}, got {bad[:3]}")
    surface = api_surface(stage)
    kinds = api_member_kinds(stage)
    if seen_solutions is None:
        seen_solutions = [t.reference_code for t in stage_train]
    seen_solutions = [str(c) for c in seen_solutions]
    explicit_members = members is not None
    if explicit_members:
        order = list(dict.fromkeys(str(m) for m in members))
    else:
        order = order_members_by_usage(
            surface, seen_solutions, kinds if member_order == "callables_first" else None
        )
    example = None
    if include_example and stage_train:
        example = min(
            stage_train,
            key=lambda t: len(
                format_practice_exercise(
                    t.function_name, t.description, t.reference_code,
                    trim_test_functions(t.hidden_tests, example_max_tests),
                )
            ),
        )
    base_avoid = [t.function_name for t in train_tasks]
    tokenizer = getattr(backbone, "tokenizer", None)

    def _reply_tokens(text: str) -> int | None:
        try:
            return int(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        except Exception:
            return None

    accepted: list[PracticeTask] = []
    candidates: list[dict[str, Any]] = []
    outcomes = {name: 0 for name in PRACTICE_OUTCOMES}
    accepted_per_member = {m: 0 for m in order}
    gen_s = 0.0
    verify_s = 0.0
    n_calls = 0
    _reset_peak_vram(backbone)
    peak = 0.0
    do_sample = float(temperature) > 0.0
    max_tasks = max(0, int(max_tasks))
    bs = max(1, int(batch_size))
    sample_cap = None if max_samples is None or int(max_samples) <= 0 else int(max_samples)
    time_cap = None if max_seconds is None or float(max_seconds) <= 0 else float(max_seconds)
    stopped_by = "attempts_exhausted"

    for attempt in range(max(0, int(attempts_per_member))):
        if len(accepted) >= max_tasks:
            stopped_by = "max_tasks"
        if stopped_by != "attempts_exhausted" or not order:
            break
        tried: set[str] = set()
        while len(tried) < len(order):
            remaining = max_tasks - len(accepted)
            if remaining <= 0:
                stopped_by = "max_tasks"
                break
            if sample_cap is not None:
                remaining = min(remaining, sample_cap - len(candidates))
                if remaining <= 0:
                    stopped_by = "max_samples"
                    break
            if time_cap is not None and time.perf_counter() - t_wall >= time_cap:
                stopped_by = "max_seconds"
                break
            queue = [m for m in order if m not in tried]
            if explicit_members:
                queue.sort(key=lambda m: accepted_per_member[m])
            else:
                usage_now = member_usage_counts(
                    queue, seen_solutions + [p.reference_code for p in accepted]
                )
                queue.sort(
                    key=lambda m: (
                        accepted_per_member[m],
                        0
                        if member_order != "callables_first"
                        or kinds.get(m, "function") in _CALLABLE_KINDS
                        else 1,
                        usage_now[m],
                    )
                )
            batch_members = queue[:min(bs, remaining)]
            tried.update(batch_members)
            avoid = base_avoid + [p.function_name for p in accepted]
            # Variation mode: candidate k is asked to vary solved example k.
            batch_solved = [
                solved_examples[(len(candidates) + j) % len(solved_examples)]
                if solved_examples else None
                for j in range(len(batch_members))
            ]
            prompts = [
                build_practice_request_prompt(
                    backbone, stage, m,
                    example_task=None if solved is not None else example,
                    avoid_names=avoid,
                    example_max_tests=example_max_tests,
                    solved_example=solved,
                )
                for m, solved in zip(batch_members, batch_solved)
            ]
            call_seed = int(seed) + n_calls
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "batch_size": bs,
                "do_sample": bool(do_sample),
                "seed": call_seed,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
            outputs = backbone.generate(prompts, **gen_kwargs)
            if isinstance(outputs, str):
                outputs = [outputs]
            gen_s += float(time.perf_counter() - t0)
            n_calls += 1
            peak = max(peak, _peak_vram_gb(backbone))
            t0 = time.perf_counter()
            for member, output, solved in zip(batch_members, list(outputs), batch_solved):
                row: dict[str, Any] = {
                    "member": member, "attempt": int(attempt), "seed": call_seed,
                    "reply_chars": int(len(str(output))),
                }
                if solved is not None:
                    row["solved_example_task_id"] = solved[0].task_id
                n_tokens = _reply_tokens(str(output))
                if n_tokens is not None:
                    row["reply_tokens"] = n_tokens
                    row["hit_token_limit"] = bool(n_tokens >= int(max_new_tokens))
                candidate, reason = parse_practice_reply(str(output))
                if candidate is None:
                    outcome, practice = "parse_error", None
                    row["reply_tail"] = str(output)[-300:]
                else:
                    outcome, reason, practice, info = check_practice_candidate(
                        candidate,
                        stage=stage,
                        member=member,
                        verifier=verifier,
                        heldout_tasks=heldout_tasks,
                        train_tasks=train_tasks,
                        accepted=accepted,
                        leak_threshold=leak_threshold,
                        duplicate_threshold=duplicate_threshold,
                        min_tests=min_tests,
                        variant=len(accepted),
                        behaviour_guard=behaviour_guard,
                    )
                    row["function_name"] = candidate.function_name
                    row["truncated"] = bool(candidate.truncated)
                    row.update(info)
                row["outcome"] = outcome
                row["reason"] = reason
                outcomes[outcome] += 1
                if practice is not None:
                    practice.metadata.update(
                        {"attempt": int(attempt), "seed": call_seed,
                         "temperature": float(temperature),
                         "truncated": bool(candidate.truncated)}
                    )
                    accepted.append(practice)
                    accepted_per_member[member] += 1
                    row["task_id"] = practice.task_id
                candidates.append(row)
            verify_s += float(time.perf_counter() - t0)

    if len(accepted) >= max_tasks:
        stopped_by = "max_tasks"
    covered = [m for m in order if accepted_per_member[m] > 0]
    usage_members = list(dict.fromkeys(list(surface) + list(order)))
    seen_usage = member_usage_counts(usage_members, seen_solutions)
    practice_usage = member_usage_counts(usage_members, [p.reference_code for p in accepted])
    report: dict[str, Any] = {
        "stage": stage,
        "family": REPO_API_FAMILIES[stage],
        "requested": max_tasks,
        "n_candidates": int(len(candidates)),
        "n_accepted": int(len(accepted)),
        "outcomes": outcomes,
        "members": list(order),
        "members_covered": covered,
        "members_uncovered": [m for m in order if accepted_per_member[m] == 0],
        "accepted_per_member": {m: int(n) for m, n in accepted_per_member.items() if n},
        # Training completions that read / call each member: "seen" = the
        # solutions the stage trains on anyway (stream), "practice" = accepted
        # practice solutions (any member they use, not only their target).
        "member_usage": {
            m: {"kind": kinds.get(m, ""), "seen": seen_usage[m], "practice": practice_usage[m]}
            for m in usage_members
        },
        "stopped_by": stopped_by,
        "accepted": [
            {
                "task_id": p.task_id,
                "function_name": p.function_name,
                "member": p.member,
                "description": p.description,
                "solution": p.reference_code,
                "tests": p.hidden_tests,
                "tests_passed": int(p.reference_result.tests_passed),
                "tests_total": int(p.reference_result.tests_total),
                "stub_tests_passed": int(p.stub_result.tests_passed),
                "stub_tests_total": int(p.stub_result.tests_total),
                "max_heldout_similarity": float(p.max_heldout_similarity),
                "max_heldout_test_pass_fraction": p.metadata.get(
                    "max_heldout_test_pass_fraction"
                ),
                "truncated": bool(p.metadata.get("truncated", False)),
            }
            for p in accepted
        ],
        "candidates": candidates,
        "config": {
            "max_tasks": max_tasks,
            "attempts_per_member": int(attempts_per_member),
            "temperature": float(temperature),
            "seed": int(seed),
            "max_new_tokens": int(max_new_tokens),
            "batch_size": bs,
            "leak_threshold": float(leak_threshold),
            "duplicate_threshold": float(duplicate_threshold),
            "min_tests": int(min_tests),
            "max_samples": sample_cap,
            "max_seconds": time_cap,
            "behaviour_guard": bool(behaviour_guard),
            "explicit_members": bool(explicit_members),
            "member_order": "explicit" if explicit_members else str(member_order),
            "example_max_tests": int(example_max_tests),
            "format_example_task_id": (
                example.task_id if example is not None and not solved_examples else None
            ),
            "mode": "variation" if solved_examples else "member",
            "solved_example_task_ids": [t.task_id for t, _ in solved_examples],
            "n_heldout_tasks": int(len(heldout_tasks)),
        },
        "generate_calls": int(n_calls),
        "generation_seconds": float(gen_s),
        "verify_seconds": float(verify_s),
        "peak_vram_gb": float(peak),
        "wall_seconds": float(time.perf_counter() - t_wall),
    }
    return accepted, report


# ---------------------------------------------------------------------------
# Sleep pair / episode conversion
# ---------------------------------------------------------------------------
def practice_sleep_pair(backbone, practice: PracticeTask) -> tuple[str, str]:
    """(prompt, completion) in the same format as a stream sleep pair."""
    prompt = build_repo_api_sleep_prompt(backbone, practice.task)
    completion = f"```python\n{practice.reference_code.strip()}\n```"
    return prompt, completion


def practice_episode(backbone, practice: PracticeTask) -> SleepEpisode:
    """``SleepEpisode`` (source="practice") for one accepted practice task."""
    prompt, completion = practice_sleep_pair(backbone, practice)
    ref = practice.reference_result
    task = practice.task
    metadata = {
        "family": task.family,
        "variant": int(task.variant),
        "practice": True,
        "member": practice.member,
        "function_name": task.function_name,
        "description": task.description,
        "tests": task.hidden_tests,
        "max_heldout_similarity": float(practice.max_heldout_similarity),
        "stub_tests_passed": int(practice.stub_result.tests_passed),
        "stub_tests_total": int(practice.stub_result.tests_total),
        "context_distilled": True,
        "wake_prompt_had_api": True,
    }
    for key, value in practice.metadata.items():
        metadata.setdefault(key, value)
    return SleepEpisode(
        episode_id=new_episode_id(task.task_id),
        task_id=task.task_id,
        stage=int(task.stage),
        prompt=prompt,
        completion=completion,
        diff=make_patch_diff(
            task.buggy_code, task.reference_code, filename=f"{task.function_name}.py"
        ),
        verifier_pass=bool(ref.passed),
        verifier_score=float(ref.score),
        verifier_tests_passed=int(ref.tests_passed),
        verifier_tests_total=int(ref.tests_total),
        source=PRACTICE_SOURCE,
        metadata=metadata,
    )
