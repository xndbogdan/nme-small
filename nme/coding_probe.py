"""Generative coding retention probe built on HumanEval (MIT licensed).

The 48-item multiple-choice capability probe (``nme/hybrid_retention.py``) sits
at 46-48/48 for every adapter and has never fired.  This probe is harder: the
model must *write* a standard-Python function that passes the problem's real
unit tests, so damage to general coding ability shows up as a lower pass rate.

Pieces:
  * ``HumanEvalProblem`` / ``load_humaneval`` (``scripts/fetch_humaneval.py``
    downloads the file; nothing here touches the network);
  * ``split_humaneval``: seed-free, file-order-independent disjoint ``gate`` and
    ``audit`` subsets (the gate subset may be used by the promotion guard, the
    audit subset is only ever reported);
  * ``build_probe_prompt`` / ``extract_probe_solution``;
  * ``run_humaneval_check``: prompt preamble + solution + test +
    ``check(entry_point)`` in a subprocess with a timeout;
  * ``evaluate_coding_probe``: greedy generation + execution + canonical NLL.

The subprocess is a timeout/resource-limited child process, not a security
sandbox (the same trust model as ``RealPytestVerifier``).  It gets a minimal
environment rather than the parent's, so it inherits strictly less than the
pytest verifier passes on.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from nme.hybrid_repo_api import _generate_texts, has_function

DEFAULT_HUMANEVAL_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "humaneval" / "HumanEval.jsonl.gz"
)
CODING_PROBE_SYSTEM_PROMPT = (
    "You are a careful Python programmer. Return only the requested code."
)
_REQUIRED_FIELDS = ("task_id", "prompt", "entry_point", "canonical_solution", "test")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", flags=re.S | re.I)
_UNCLOSED_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*)", flags=re.S | re.I)
# Child-process limits: address space and the size of any file it writes
# (stdout/stderr are redirected to files, so a print loop cannot fill the disk).
_LIMITS_HEADER = """\
try:
    import resource as _nme_resource
    for _nme_name, _nme_limit in (("RLIMIT_AS", {memory}), ("RLIMIT_FSIZE", {fsize})):
        try:
            _nme_resource.setrlimit(getattr(_nme_resource, _nme_name), (_nme_limit, _nme_limit))
        except Exception:
            pass
except Exception:
    pass
"""
# Positive proof that ``check(entry_point)`` returned: the parent passes a
# marker path and a per-run random token on the command line and the program
# writes the token only after the check.  Exit status 0 alone is not a pass (a
# reply can call ``sys.exit(0)`` / ``os._exit(0)`` before the tests run).
_DONE_FOOTER = """\
import io as _nme_io, sys as _nme_sys
if len(_nme_sys.argv) >= 3:
    with _nme_io.open(_nme_sys.argv[1], "w", encoding="utf-8") as _nme_done:
        _nme_done.write(_nme_sys.argv[2])
"""


@dataclass(frozen=True)
class HumanEvalProblem:
    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: str
    test: str


# ---------------------------------------------------------------------------
# Loading / splitting
# ---------------------------------------------------------------------------
def load_humaneval(path: str | Path = DEFAULT_HUMANEVAL_PATH) -> list[HumanEvalProblem]:
    """Read HumanEval problems from a ``.jsonl`` or ``.jsonl.gz`` file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found; run scripts/fetch_humaneval.py to download it"
        )
    opener = gzip.open if p.suffix == ".gz" else open
    problems: list[HumanEvalProblem] = []
    seen: set[str] = set()
    with opener(p, "rt", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            missing = [k for k in _REQUIRED_FIELDS if k not in payload]
            if missing:
                raise ValueError(f"{p}:{lineno}: missing fields {missing}")
            task_id = str(payload["task_id"])
            if task_id in seen:
                raise ValueError(f"{p}:{lineno}: duplicate task_id {task_id!r}")
            seen.add(task_id)
            problems.append(
                HumanEvalProblem(
                    task_id=task_id,
                    prompt=str(payload["prompt"]),
                    entry_point=str(payload["entry_point"]),
                    canonical_solution=str(payload["canonical_solution"]),
                    test=str(payload["test"]),
                )
            )
    return problems


def _split_key(problem: HumanEvalProblem) -> tuple[str, str]:
    return (hashlib.sha256(problem.task_id.encode("utf-8")).hexdigest(), problem.task_id)


def split_humaneval(
    problems: Sequence[HumanEvalProblem],
    *,
    gate_size: int = 40,
    audit_size: int = 40,
) -> tuple[list[HumanEvalProblem], list[HumanEvalProblem]]:
    """Deterministic disjoint ``(gate, audit)`` subsets, no seed.

    Problems are ordered by ``sha256(task_id)``; the gate subset is the first
    ``gate_size`` and the audit subset the last ``audit_size`` of that order.
    The result therefore does not depend on file order, a smaller gate subset
    is a prefix of a larger one, and the audit subset does not change when the
    gate size does.
    """
    gate_size, audit_size = int(gate_size), int(audit_size)
    if gate_size < 0 or audit_size < 0:
        raise ValueError("gate_size and audit_size must be >= 0")
    ordered = sorted(problems, key=_split_key)
    if gate_size + audit_size > len(ordered):
        raise ValueError(
            f"gate_size + audit_size = {gate_size + audit_size} exceeds the "
            f"{len(ordered)} available problems"
        )
    gate = ordered[:gate_size]
    audit = ordered[len(ordered) - audit_size:] if audit_size else []
    return gate, audit


def distill_humaneval(
    problems: Sequence[HumanEvalProblem],
    n: int,
    *,
    reserve_gate: int = 60,
    reserve_audit: int = 60,
) -> list[HumanEvalProblem]:
    """``n`` problems for general-coding distillation, disjoint from the probe.

    Same ``sha256(task_id)`` order as ``split_humaneval``; the first
    ``reserve_gate`` and last ``reserve_audit`` problems are never returned, so
    the result is disjoint from any gate subset up to ``reserve_gate`` and any
    audit subset up to ``reserve_audit`` problems.
    """
    n = int(n)
    if n <= 0:
        return []
    ordered = sorted(problems, key=_split_key)
    middle = ordered[int(reserve_gate): len(ordered) - int(reserve_audit)]
    if n > len(middle):
        raise ValueError(
            f"asked for {n} distillation problems, only {len(middle)} lie outside "
            "the reserved gate/audit ranges"
        )
    return middle[:n]


# ---------------------------------------------------------------------------
# Prompt / extraction
# ---------------------------------------------------------------------------
def build_probe_messages(problem: HumanEvalProblem) -> list[dict[str, str]]:
    content = (
        "Complete the following Python function.\n"
        "Return the complete function (the signature, any imports it needs and the "
        "full body) in one ```python code block. You may omit the docstring. "
        "Do not include tests and do not explain.\n\n"
        f"```python\n{problem.prompt.strip()}\n```"
    )
    return [
        {"role": "system", "content": CODING_PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_probe_prompt(backbone, problem: HumanEvalProblem) -> str:
    return backbone.format_prompt(build_probe_messages(problem))


def canonical_pair(backbone, problem: HumanEvalProblem) -> tuple[str, str]:
    """``(prompt, completion)`` for the teacher-forced canonical-solution NLL.

    The reply is forced to start with the code fence and the problem's own
    signature/docstring, so the NLL is measured on the canonical *body* only
    (the part the model has to come up with) instead of being diluted by
    tokens it can copy from the prompt.
    """
    prompt = build_probe_prompt(backbone, problem) + "```python\n" + problem.prompt
    completion = problem.canonical_solution.rstrip() + "\n```"
    return prompt, completion


def _reply_blocks(text: str) -> list[str]:
    blocks = _CODE_BLOCK_RE.findall(text)
    if not blocks:
        unclosed = _UNCLOSED_BLOCK_RE.search(text)
        blocks = [unclosed.group(1)] if unclosed else [text]
    return [b for b in blocks if b.strip()]


def _body_as_function(problem: HumanEvalProblem, block: str) -> str:
    """Treat ``block`` as a bare function body and attach it to the prompt."""
    body = textwrap.indent(textwrap.dedent(block.strip("\n")), "    ")
    return problem.prompt.rstrip() + "\n" + body.rstrip() + "\n"


def extract_probe_solution(text: str, problem: HumanEvalProblem) -> str:
    """Extract runnable code that defines ``problem.entry_point`` from a reply.

    Accepted reply shapes, in order: a code block (or bare text) that defines
    the function at top level -- returned whole, so imports and helpers the
    model wrote next to it are kept; a block holding only the function body,
    indented or not -- attached to the problem's own signature.  A block that
    names the function but does not parse (e.g. cut off by the token limit) is
    returned as is so the check reports a syntax error; anything else is "".
    """
    if not text or not text.strip():
        return ""
    blocks = _reply_blocks(str(text))
    for block in blocks:
        if has_function(block.strip(), problem.entry_point):
            return block.strip()
    for block in blocks:
        candidate = _body_as_function(problem, block)
        if has_function(candidate, problem.entry_point):
            return candidate.strip()
    for block in blocks:
        if re.search(rf"^\s*def\s+{re.escape(problem.entry_point)}\b", block, flags=re.M):
            return block.strip()
    return ""


def prompt_preamble(problem: HumanEvalProblem) -> str:
    """Everything in the prompt except the function to implement.

    That is the prompt's imports plus any helper it defines (a few HumanEval
    problems call a helper that only exists in the prompt), so a reply that
    repeats just the target function still runs.
    """
    source = problem.prompt
    try:
        tree = ast.parse(source)
    except SyntaxError:
        imports = re.findall(r"^(?:import|from)\s+\S.*$", source, flags=re.M)
        return "\n".join(imports)
    lines = source.splitlines()
    drop: set[int] = set()
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == problem.entry_point
        ):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            drop.update(range(first - 1, int(node.end_lineno or node.lineno)))
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip("\n")


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def hoist_future_imports(source: str) -> tuple[list[str], str]:
    """Split top-level ``from __future__ import ...`` statements off ``source``.

    Returns ``(future_statements, rest)``.  The composed check program puts a
    header and the prompt preamble before the solution, where a ``__future__``
    import would be a SyntaxError, so those statements are moved to the top of
    the program instead.  Source that does not parse, or a ``__future__``
    import that shares its line with another statement, is returned unchanged.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return [], source
    nodes = [
        n for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module == "__future__" and not n.level
    ]
    if not nodes:
        return [], source
    lines = source.splitlines()
    drop: set[int] = set()
    statements: list[str] = []
    for node in nodes:
        span = set(range(node.lineno - 1, int(node.end_lineno or node.lineno)))
        shared = any(
            other is not node
            and span & set(range(other.lineno - 1, int(other.end_lineno or other.lineno)))
            for other in tree.body
        )
        if shared:
            return [], source
        names = ", ".join(
            alias.name + (f" as {alias.asname}" if alias.asname else "") for alias in node.names
        )
        statements.append(f"from __future__ import {names}")
        drop.update(span)
    rest = "\n".join(line for i, line in enumerate(lines) if i not in drop)
    return statements, rest


def build_check_program(
    problem: HumanEvalProblem,
    code: str,
    *,
    memory_limit_mb: int = 4096,
    output_limit_mb: int = 16,
) -> str:
    header = _LIMITS_HEADER.format(
        memory=int(memory_limit_mb) * 1024 * 1024,
        fsize=int(output_limit_mb) * 1024 * 1024,
    )
    pre_future, preamble = hoist_future_imports(prompt_preamble(problem))
    code_future, solution = hoist_future_imports(str(code))
    future = list(dict.fromkeys(pre_future + code_future))
    return "\n\n".join(
        ["\n".join(future)] * bool(future)
        + [
            header,
            preamble.strip("\n"),
            solution.strip("\n"),
            problem.test.strip("\n"),
            f"check({problem.entry_point})",
            _DONE_FOOTER.rstrip("\n"),
        ]
    ) + "\n"


def _check_env(tmp: str) -> dict[str, str]:
    """Minimal child environment: nothing from the parent except PATH/locale."""
    env = {"HOME": tmp, "TMPDIR": tmp, "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("PATH", "LANG", "LC_ALL"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _tail(path: Path, limit: int = 2000) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-int(limit):].decode("utf-8", errors="replace")


def run_humaneval_check(
    problem: HumanEvalProblem,
    code: str,
    timeout: float = 10.0,
    *,
    memory_limit_mb: int = 4096,
    hash_seed: int | None = None,
) -> dict[str, Any]:
    """Run the problem's tests against ``code``; never raises on bad code.

    ``hash_seed`` (opt-in) pins ``PYTHONHASHSEED`` in the child so code that
    depends on set iteration order gets the same verdict on every run.

    Returns ``{"passed", "error", "returncode", "timed_out", "output"}`` where
    ``error`` is "" on success or one of ``empty``, ``syntax_error``,
    ``missing_function``, ``assertion``, ``exception``, ``timeout``,
    ``early_exit``.  A pass needs exit status 0 *and* the completion token the
    program writes after ``check(entry_point)`` returns, so code that ends the
    process with status 0 before the tests finish (``sys.exit(0)``,
    ``os._exit(0)``, an ``exit()`` in a ``__main__`` demo block) is
    ``early_exit``, not a pass.
    """

    def result(passed: bool, error: str, returncode: int, timed_out: bool = False, output: str = "") -> dict[str, Any]:
        return {
            "passed": bool(passed),
            "error": str(error),
            "returncode": int(returncode),
            "timed_out": bool(timed_out),
            "output": output,
        }

    if not code or not str(code).strip():
        return result(False, "empty", 2)
    try:
        ast.parse(str(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return result(False, "syntax_error", 2, output=repr(exc)[:500])
    if not has_function(str(code), problem.entry_point):
        return result(False, "missing_function", 2)
    program = build_check_program(problem, str(code), memory_limit_mb=memory_limit_mb)
    token = secrets.token_hex(16)
    # The marker lives outside the child's working directory.
    with tempfile.TemporaryDirectory(prefix="nme_coding_probe_") as tmp, \
            tempfile.TemporaryDirectory(prefix="nme_coding_probe_done_") as done_dir:
        tmp_path = Path(tmp)
        done_path = Path(done_dir) / "done.txt"
        (tmp_path / "program.py").write_text(program, encoding="utf-8")
        out_path = tmp_path / "stdout.txt"
        err_path = tmp_path / "stderr.txt"
        with out_path.open("wb") as out, err_path.open("wb") as err:
            # -I: isolated (no PYTHON* variables, no user site, cwd not on
            # sys.path).  A new session lets a timeout kill any children too.
            env = _check_env(str(tmp_path))
            flags = ["-I", "-B"]
            if hash_seed is not None:
                # -I would ignore PYTHONHASHSEED.  -s -P keeps the rest of its
                # isolation, and the minimal env carries no other PYTHON*
                # variable that -E would have dropped.
                env["PYTHONHASHSEED"] = str(int(hash_seed))
                flags = ["-s", "-P", "-B"]
            proc = subprocess.Popen(
                [sys.executable, *flags, "program.py", str(done_path), token],
                cwd=str(tmp_path),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            try:
                returncode = proc.wait(timeout=float(timeout))
            except subprocess.TimeoutExpired:
                # Not reaped yet, so the pid still names our child's own
                # process group: this cannot hit an unrelated process.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                proc.wait()
                return result(False, "timeout", 124, True, _tail(err_path) + "\nTIMEOUT")
        stderr = _tail(err_path)
        if returncode == 0:
            try:
                completed = done_path.read_text(encoding="utf-8") == token
            except OSError:
                completed = False
            if completed:
                return result(True, "", 0, output=_tail(out_path, 500))
            return result(
                False, "early_exit", 0,
                output=(stderr + "\nexit status 0 before check() completed").strip(),
            )
        last = next((ln for ln in reversed(stderr.splitlines()) if ln.strip()), "")
        if last.startswith("AssertionError"):
            kind = "assertion"
        elif last.startswith(("SyntaxError", "IndentationError", "TabError")):
            kind = "syntax_error"
        else:
            kind = "exception"
        return result(False, kind, returncode, output=stderr)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_coding_probe(
    backbone,
    problems: Sequence[HumanEvalProblem],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 4,
    timeout: float = 10.0,
    max_length: int | None = None,
    hash_seed: int | None = None,
) -> dict[str, Any]:
    """Greedy-generate a solution per problem, run its tests, score the canon.

    ``canonical_nll`` is the mean teacher-forced token NLL of the canonical
    solution body given the probe prompt (``backbone.score_examples``); it is
    NaN for an empty problem list or a backbone that cannot score.
    """
    problems = list(problems)
    if not problems:
        return {
            "passed": 0, "total": 0, "pass_rate": 0.0, "rows": [], "errors": {},
            "canonical_nll": float("nan"), "generation_seconds": 0.0,
        }
    prompts = [build_probe_prompt(backbone, p) for p in problems]
    t0 = time.perf_counter()
    outputs = _generate_texts(
        backbone, prompts, max_new_tokens=int(max_new_tokens), batch_size=int(batch_size)
    )
    gen_s = float(time.perf_counter() - t0)
    rows: list[dict[str, Any]] = []
    errors: dict[str, int] = {}
    for problem, output in zip(problems, outputs):
        code = extract_probe_solution(output, problem)
        check = run_humaneval_check(problem, code, float(timeout), hash_seed=hash_seed)
        rows.append(
            {
                "task_id": problem.task_id,
                "passed": bool(check["passed"]),
                "error": str(check["error"]),
            }
        )
        if check["error"]:
            errors[check["error"]] = errors.get(check["error"], 0) + 1
    score = getattr(backbone, "score_examples", None)
    if callable(score):
        kwargs: dict[str, Any] = {"batch_size": int(batch_size)}
        if max_length is not None:
            kwargs["max_length"] = int(max_length)
        canonical_nll = float(
            score([canonical_pair(backbone, p) for p in problems], **kwargs)["loss"]
        )
    else:
        canonical_nll = float("nan")
    passed = int(sum(1 for r in rows if r["passed"]))
    return {
        "passed": passed,
        "total": int(len(rows)),
        "pass_rate": float(passed / len(rows)),
        "rows": rows,
        "errors": errors,
        "canonical_nll": canonical_nll,
        "generation_seconds": gen_s,
    }


def summarize_coding_probe(result: dict[str, Any]) -> dict[str, Any]:
    """Compact view (no per-problem rows) for logs and gate entries."""
    keep = ("passed", "total", "pass_rate", "canonical_nll", "errors", "generation_seconds")
    return {k: result[k] for k in keep if k in result}
