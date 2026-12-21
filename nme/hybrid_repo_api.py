"""Repo-API adaptation suite: real internal repo APIs, unseen by the base model.

The real repo-slice suite (``nme/hybrid_realworld.py``) was solved zero-shot because Qwen2.5-Coder-14B
knows standard Python bug patterns.  This suite instead targets the repo's own
private abstractions, which the base model has never seen: stage A exercises
the episode-log API (``SleepEpisode``, ``read_episodes``, ``append_episode``,
``make_patch_diff``, ``new_episode_id``) and stage B the persistent adapter
ledger (``AdapterStore``) from ``nme/idle_sleep.py``.

Protocol:
  * **stream** tasks show the real API source (extracted verbatim from
    ``nme/idle_sleep.py`` at commit 4756d21), a buggy implementation that calls
    the API incorrectly, and visible pytest tests; verified fixes are logged
    as sleep episodes;
  * **dev / probation / locked** tasks show only a function spec + stub (no API
    source, no API-using visible tests).  Frozen v0 does not know the API and
    fails hidden pytest checks; an adapter distilled from verified stream
    repairs can have learned the API and pass them.

Splits per stage: 4 train (stream) / 2 dev / 1 probation / 3 locked -> 8 / 4 /
2 / 6 tasks across two stages.  Every hidden test is a real pytest test run by
``RealPytestVerifier`` against the real repo API.

``make_repo_api_extra_dev`` builds four more stage-A dev tasks for an opt-in
larger dev gate.  They are not part of the suite above.

Stage C (``nme/stage_c.py``, opt-in) renames the stage-A API.  Its tasks are
built there; this module only serves its API excerpt (``api_excerpt(2)``) and
its family name (``family_of``).
"""

from __future__ import annotations

import ast
import hashlib
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from nme.hybrid_bugfix import PytestResult, RealPytestVerifier, normalize_pytest_feedback

REPO_ROOT = Path(__file__).resolve().parents[1]
# Short hash from the pre-publication history (not in this repo's git log).
# Kept verbatim because it is part of the task prompts/fingerprints behind
# the committed results.
SOURCE_COMMIT = "4756d21"
STAGE_NAMES: tuple[str, ...] = ("stage_a_episode_log", "stage_b_adapter_store")
REPO_API_FAMILIES: tuple[str, ...] = ("episode_log", "adapter_store")
STAGE_OF_FAMILY = {family: i for i, family in enumerate(REPO_API_FAMILIES)}
# Stage C (opt-in, nme/stage_c.py) stays out of REPO_API_FAMILIES, which the
# suite, its fingerprint and the 40-check doc guard are built from.
_FAMILY_OF_STAGE = {**dict(enumerate(REPO_API_FAMILIES)), 2: "episode_records"}
SPLITS = ("train", "dev", "probation", "locked")
SPLIT_COUNTS = {"train": 4, "dev": 2, "probation": 1, "locked": 3}
REPO_API_SYSTEM_PROMPT = (
    "You are a careful Python programmer working in this repository. "
    "Reply with only the corrected Python definition(s) in a single ```python "
    "code block. No explanation, no tests."
)


def family_of(stage: int) -> str:
    """Family name of a stage index, stage C included."""
    if int(stage) not in _FAMILY_OF_STAGE:
        raise ValueError(f"unknown stage: {stage}")
    return _FAMILY_OF_STAGE[int(stage)]


# ---------------------------------------------------------------------------
# Real API excerpts (verbatim from nme/idle_sleep.py; stage C from
# nme/episode_records.py)
# ---------------------------------------------------------------------------
def _file_sha256(rel_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def _extract_defs(rel_path: str, names: tuple[str, ...]) -> str:
    source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    lines = source.splitlines()
    parts: list[str] = []
    for name in names:
        node = nodes.get(name)
        if node is None:
            raise KeyError(f"{name!r} not found in {rel_path}")
        start = node.lineno - 1
        if getattr(node, "decorator_list", None):
            start = min(start, min(d.lineno for d in node.decorator_list) - 1)
        parts.append("\n".join(lines[start:node.end_lineno]).rstrip())
    return "\n\n\n".join(parts)


_EPISODE_API_HEADER = (
    "from __future__ import annotations\n\n"
    "import difflib\nimport json\nimport os\nimport time\nimport uuid\n"
    "from dataclasses import dataclass, field\n"
    "from pathlib import Path\n"
    "from typing import Any, Mapping, Sequence\n\n"
    "import numpy as np\n"
)
_ADAPTER_API_HEADER = (
    "from __future__ import annotations\n\n"
    "import json\nimport os\nimport time\n"
    "from pathlib import Path\n"
    "from typing import Any, Iterable, Mapping, Sequence\n\n"
    "import numpy as np\n"
)
_RECORDS_API_HEADER = (
    "from __future__ import annotations\n\n"
    "import difflib\nimport json\nimport os\nimport time\nimport uuid\n"
    "from dataclasses import dataclass, field\n"
    "from pathlib import Path\n"
    "from typing import Any, Mapping\n\n"
    "import numpy as np\n"
)
_EPISODE_API_NAMES = (
    "_jsonable", "_append_jsonl", "SleepEpisode", "make_patch_diff",
    "append_episode", "new_episode_id", "read_episodes",
)
_ADAPTER_API_NAMES = (
    "_jsonable", "_atomic_write_json", "_append_jsonl", "AdapterStore",
)
_RECORDS_API_NAMES = (
    "_jsonable", "_append_jsonl", "EpisodeRecord", "render_patch",
    "append_record", "new_record_id", "load_records",
)


@lru_cache(maxsize=3)
def api_excerpt(stage: int) -> str:
    """Self-contained excerpt of the real repo API used by one stage."""
    if int(stage) == 0:
        return _EPISODE_API_HEADER + "\n" + _extract_defs("nme/idle_sleep.py", _EPISODE_API_NAMES)
    if int(stage) == 1:
        return _ADAPTER_API_HEADER + "\n" + _extract_defs("nme/idle_sleep.py", _ADAPTER_API_NAMES)
    if int(stage) == 2:
        return _RECORDS_API_HEADER + "\n" + _extract_defs("nme/episode_records.py", _RECORDS_API_NAMES)
    raise ValueError(f"unknown stage: {stage}")


# ---------------------------------------------------------------------------
# Task dataclass / prompts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RepoApiTask:
    task_id: str
    family: str
    stage: int
    split: str
    variant: int
    function_name: str
    description: str
    api_excerpt: str
    buggy_code: str
    reference_code: str
    visible_tests: str
    hidden_tests: str
    source_path: str = "nme/idle_sleep.py"
    source_commit: str = SOURCE_COMMIT

    @property
    def source_sha256(self) -> str:
        return _file_sha256(self.source_path)

    def user_message(
        self,
        *,
        retrieved_example: str | None = None,
        feedback: str | None = None,
        include_api: bool = True,
        include_tests: bool = True,
    ) -> str:
        api_excerpt = self.api_excerpt if include_api else ""
        visible_tests = self.visible_tests if include_tests else ""
        parts = [
            "Implement or repair this Python function for this repository so all tests pass.",
            "Return ONLY the corrected definition (plus any needed imports) in one ```python code block. Do not include tests and do not explain. Keep the exact function name and signature.",
            "",
            f"Task: {self.description}",
            f"Required function: {self.function_name}",
        ]
        if api_excerpt.strip():
            parts.extend(
                [
                    "",
                    "Repository API you must use (real code from this repo; it is NOT shown on held-out tasks):",
                    "```python",
                    api_excerpt.strip(),
                    "```",
                ]
            )
        parts.extend(
            [
                "",
                "Buggy code:" if visible_tests.strip() else "Function to implement:",
                "```python",
                self.buggy_code.strip(),
                "```",
            ]
        )
        if visible_tests.strip():
            parts.extend(
                [
                    "",
                    "Visible tests (these currently fail):",
                    "```python",
                    visible_tests.strip(),
                    "```",
                ]
            )
        if retrieved_example:
            parts.extend(
                [
                    "",
                    "Previously verified repair from an earlier stage (different API family; style reference only):",
                    retrieved_example.strip(),
                ]
            )
        if feedback:
            parts.extend(
                [
                    "",
                    "Previous attempt failed the visible pytest tests:",
                    feedback.strip(),
                ]
            )
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Extraction / verification / prompting helpers
# ---------------------------------------------------------------------------
def has_function(code: str, function_name: str) -> bool:
    try:
        tree = ast.parse(code)
    except Exception:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
        for node in tree.body
    )


def extract_repo_api_solution(text: str, function_name: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        m_unclosed = re.search(r"```(?:python|py)?\s*\n?(.*)", text, flags=re.S | re.I)
        if m_unclosed:
            blocks = [m_unclosed.group(1)]
    candidates = [b.strip() for b in blocks] + [text.strip()]
    for candidate in candidates:
        if candidate and has_function(candidate, function_name):
            return candidate
    if blocks:
        return blocks[0].strip()
    return text.strip()


def hidden_test_names(hidden_tests: str) -> list[str]:
    return list(
        re.findall(r"^def\s+(test_[A-Za-z0-9_]+)\s*\(", hidden_tests, flags=re.M)
    )


def denominator_tests_total(collected: int, hidden_tests: str) -> int:
    """Checks a task contributes to a pass rate, even when none were collected."""
    return max(int(collected), len(hidden_test_names(hidden_tests)))


def repo_api_check_vector(rows: list[dict], tasks: list[RepoApiTask]) -> list[float]:
    by_task = {row["task_id"]: row for row in rows}
    out: list[float] = []
    for task in tasks:
        row = by_task.get(task.task_id, {})
        outcome_map = {
            str(name): bool(ok) for name, ok in (row.get("outcomes") or [])
        }
        for name in hidden_test_names(task.hidden_tests):
            out.append(1.0 if outcome_map.get(name, False) else 0.0)
    return out


def summarize_repo_api_rows(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {
            "n_tasks": 0, "task_pass_rate": 0.0, "mean_task_score": 0.0,
            "test_check_pass_rate": 0.0, "mean_tests_passed": 0.0,
            "mean_tests_total": 0.0, "total_checks": 0, "passed_checks": 0,
        }
    total_checks = int(sum(int(r["tests_total"]) for r in rows))
    passed_checks = int(sum(int(r["tests_passed"]) for r in rows))
    return {
        "n_tasks": int(len(rows)),
        "task_pass_rate": float(np.mean([1.0 if r["passed"] else 0.0 for r in rows])),
        "mean_task_score": float(np.mean([float(r["score"]) for r in rows])),
        "test_check_pass_rate": float(passed_checks / max(1, total_checks)),
        "mean_tests_passed": float(np.mean([r["tests_passed"] for r in rows])),
        "mean_tests_total": float(np.mean([r["tests_total"] for r in rows])),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
    }


def build_repo_api_messages(
    task: RepoApiTask,
    *,
    retrieved: str | None = None,
    feedback: str | None = None,
    system_prompt: str = REPO_API_SYSTEM_PROMPT,
    include_api: bool = True,
    include_tests: bool = True,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": task.user_message(
                retrieved_example=retrieved,
                feedback=feedback,
                include_api=include_api,
                include_tests=include_tests,
            ),
        },
    ]


def build_repo_api_prompt(
    backbone,
    task: RepoApiTask,
    *,
    retrieved: str | None = None,
    feedback: str | None = None,
    system_prompt: str = REPO_API_SYSTEM_PROMPT,
    include_api: bool = True,
    include_tests: bool = True,
) -> str:
    return backbone.format_prompt(
        build_repo_api_messages(
            task,
            retrieved=retrieved,
            feedback=feedback,
            system_prompt=system_prompt,
            include_api=include_api,
            include_tests=include_tests,
        )
    )


def _function_stub_from_code(code: str, function_name: str, module: str | None = None) -> str:
    """Keep imports + the function signature, replace the body with a stub.

    ``module`` is the API module the stub's message names (default
    ``nme.idle_sleep``)."""
    lines = str(code).splitlines()
    out: list[str] = []
    def_idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            if f"def {function_name}(" in line:
                def_idx = i
            break
        out.append(line)
    if def_idx is None:
        return f"def {function_name}(*args, **kwargs):\n    raise NotImplementedError"
    depth = 0
    sig_lines: list[str] = []
    for j in range(def_idx, len(lines)):
        ln = lines[j]
        sig_lines.append(ln)
        depth += ln.count("(") - ln.count(")")
        if depth <= 0 and ln.rstrip().endswith(":"):
            break
    out.extend(sig_lines)
    module = module or "nme.idle_sleep"
    out.append(f'    raise NotImplementedError("implement using the repository {module} API")')
    return "\n".join(out)


def sleep_prompt_task(task: RepoApiTask) -> RepoApiTask:
    """Return the task as seen by a sleep pair / held-out prompt.

    Strips the private API source and API-using visible tests, and replaces a
    stream buggy body with a stub so the sleep prompt has the same shape as
    dev/probation/locked prompts (description + required function + import
    stub).  Context distillation then trains (prompt_without_API, verified fix).
    """
    from dataclasses import replace

    if task.split == "train":
        module = task.source_path.removesuffix(".py").replace("/", ".")
        stub = _function_stub_from_code(task.buggy_code, task.function_name, module)
    else:
        stub = task.buggy_code
    return replace(task, buggy_code=stub, api_excerpt="", visible_tests="")


def build_repo_api_sleep_prompt(
    backbone,
    task: RepoApiTask,
    *,
    system_prompt: str = REPO_API_SYSTEM_PROMPT,
) -> str:
    """Context-distillation prompt for a sleep pair (no API source/tests, stub)."""
    t = sleep_prompt_task(task)
    return build_repo_api_prompt(
        backbone,
        t,
        retrieved=None,
        feedback=None,
        system_prompt=system_prompt,
        include_api=False,
        include_tests=False,
    )


def format_retrieval_example(code: str, *, max_chars: int = 1600) -> str:
    text = str(code).strip()
    if len(text) > int(max_chars):
        text = text[: int(max_chars)].rstrip() + "\n# ... (truncated)"
    return f"```python\n{text}\n```"


def verify_repo_api_solution(
    code: str,
    task: RepoApiTask,
    *,
    hidden: bool = True,
    verifier: RealPytestVerifier | None = None,
) -> PytestResult:
    if not code.strip():
        return PytestResult(False, 2, 0, 0, "empty solution", False, ())
    if not has_function(code, task.function_name):
        return PytestResult(
            False, 2, 0, 0,
            f"solution is missing required function: {task.function_name}",
            False, (),
        )
    verifier = verifier or RealPytestVerifier()
    tests = task.hidden_tests if hidden else task.visible_tests
    if not tests.strip():
        return PytestResult(False, 2, 0, 0, "no tests configured", False, ())
    return verifier.verify(code, tests)


def _generate_texts(backbone, prompts: list[str], *, max_new_tokens: int, batch_size: int) -> list[str]:
    outputs = backbone.generate(
        prompts,
        max_new_tokens=int(max_new_tokens),
        batch_size=int(batch_size),
        stop_on_code_block=True,
    )
    if isinstance(outputs, str):
        outputs = [outputs]
    return list(outputs)


def _reset_peak_vram(backbone) -> None:
    vram = getattr(backbone, "vram_report", None)
    if callable(vram):
        try:
            vram(reset_peak=True)
        except Exception:
            pass


def _peak_vram_gb(backbone) -> float:
    vram = getattr(backbone, "vram_report", None)
    if callable(vram):
        try:
            return float(vram().get("model_peak_gb", 0.0))
        except Exception:
            return 0.0
    return 0.0


def evaluate_repo_api_tasks(
    backbone,
    tasks: list[RepoApiTask],
    verifier: RealPytestVerifier,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 2,
) -> tuple[list[dict], float, float]:
    """Zero-shot generate + hidden real-pytest verification on ``tasks``."""
    if not tasks:
        return [], 0.0, 0.0
    _reset_peak_vram(backbone)
    prompts = [build_repo_api_prompt(backbone, t) for t in tasks]
    t0 = time.perf_counter()
    outputs = _generate_texts(
        backbone, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    gen_s = float(time.perf_counter() - t0)
    peak = _peak_vram_gb(backbone)
    rows: list[dict] = []
    for task, output in zip(tasks, outputs):
        code = extract_repo_api_solution(output, task.function_name)
        hidden = verify_repo_api_solution(code, task, hidden=True, verifier=verifier)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "stage": int(task.stage),
                "attempts": 1,
                "visible_passed": None,
                "visible_history": [],
                "passed": bool(hidden.passed),
                "score": float(hidden.score),
                "tests_passed": int(hidden.tests_passed),
                # Code that fails to import collects no tests: count the task's
                # declared hidden tests so the row stays in the denominator.
                "tests_total": denominator_tests_total(hidden.tests_total, task.hidden_tests),
                "tests_collected": int(hidden.tests_total),
                "returncode": int(hidden.returncode),
                "timed_out": bool(hidden.timed_out),
                "outcomes": [[name, bool(ok)] for name, ok in hidden.outcomes],
                "code": code,
                "generation_seconds": gen_s,
            }
        )
    return rows, gen_s, peak


def _prior_example(
    retrieval_examples: Mapping[int, str] | None, stage: int
) -> tuple[int | None, str | None]:
    if not retrieval_examples:
        return None, None
    prior = sorted(int(k) for k in retrieval_examples if int(k) < int(stage))
    if not prior:
        return None, None
    key = prior[-1]
    return key, retrieval_examples[key]


def solve_repo_api_tasks(
    backbone,
    tasks: list[RepoApiTask],
    verifier: RealPytestVerifier,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 2,
    retry_attempts: int = 1,
    retrieval_examples: Mapping[int, str] | None = None,
    max_feedback_chars: int = 900,
    normalize_feedback: bool = False,
) -> tuple[list[dict], float, float]:
    """Daily-loop solver: generate -> visible pytest -> feedback retry.

    ``normalize_feedback`` (opt-in) strips durations, temp paths and object
    addresses from the pytest output before it goes into the retry prompt, so
    the retry is a deterministic function of the first attempt.  Off by
    default: the raw output is what the committed runs used.
    """
    max_attempts = 1 + max(0, int(retry_attempts))
    _reset_peak_vram(backbone)
    state = []
    for task in tasks:
        ret_stage, ret_text = _prior_example(retrieval_examples, task.stage)
        state.append(
            {
                "task": task,
                "attempts": 0,
                "feedback": None,
                "feedback_history": [],
                "code": "",
                "done": False,
                "visible_passed": False,
                "visible_history": [],
                "retrieved_stage": ret_stage,
                "retrieved": ret_text,
            }
        )
    total_gen_s = 0.0
    peak = 0.0
    for _round in range(max_attempts):
        pending = [s for s in state if not s["done"]]
        if not pending:
            break
        prompts = [
            build_repo_api_prompt(
                backbone, s["task"], retrieved=s["retrieved"], feedback=s["feedback"]
            )
            for s in pending
        ]
        t0 = time.perf_counter()
        outputs = _generate_texts(
            backbone, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        total_gen_s += float(time.perf_counter() - t0)
        peak = max(peak, _peak_vram_gb(backbone))
        for s, output in zip(pending, outputs):
            task = s["task"]
            code = extract_repo_api_solution(output, task.function_name)
            s["attempts"] += 1
            s["code"] = code
            vis = verify_repo_api_solution(code, task, hidden=False, verifier=verifier)
            s["visible_history"].append(bool(vis.passed))
            if vis.passed:
                s["done"] = True
                s["visible_passed"] = True
            elif s["attempts"] >= max_attempts:
                s["done"] = True
                s["visible_passed"] = False
            else:
                out = normalize_pytest_feedback(vis.output) if normalize_feedback else vis.output
                s["feedback"] = out[-int(max_feedback_chars):]
                s["feedback_history"].append(s["feedback"])
    records: list[dict] = []
    for s in state:
        task = s["task"]
        hidden = verify_repo_api_solution(s["code"], task, hidden=True, verifier=verifier)
        records.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "stage": int(task.stage),
                "split": task.split,
                "variant": int(task.variant),
                "attempts": int(s["attempts"]),
                "visible_history": [bool(v) for v in s["visible_history"]],
                "visible_passed": bool(s["visible_passed"]),
                # The exact text each retry prompt was given.
                "visible_feedback": list(s["feedback_history"]),
                "feedback_normalized": bool(normalize_feedback),
                "passed": bool(hidden.passed),
                "score": float(hidden.score),
                "tests_passed": int(hidden.tests_passed),
                # Code that fails to import collects no tests: count the task's
                # declared hidden tests so the row stays in the denominator.
                "tests_total": denominator_tests_total(hidden.tests_total, task.hidden_tests),
                "tests_collected": int(hidden.tests_total),
                "returncode": int(hidden.returncode),
                "timed_out": bool(hidden.timed_out),
                "outcomes": [[name, bool(ok)] for name, ok in hidden.outcomes],
                "retrieved_stage": s["retrieved_stage"],
                "code": s["code"],
            }
        )
    return records, float(total_gen_s), float(peak)


# ---------------------------------------------------------------------------
# Test fixture helpers (inserted into generated pytest test files)
# ---------------------------------------------------------------------------
_EP_HELPER = r'''from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, read_episodes


def _ep(path, eid, task_id="task", stage=0, *, verifier_pass=True,
        prompt="PROMPT", completion="```python\nx = 1\n```", passed=3, total=3,
        before="x = 0\n", after="x = 1\n"):
    ep = SleepEpisode(
        episode_id=eid, task_id=task_id, stage=int(stage), prompt=prompt,
        completion=completion, diff=make_patch_diff(before, after),
        verifier_pass=bool(verifier_pass), verifier_score=1.0 if verifier_pass else 0.0,
        verifier_tests_passed=int(passed), verifier_tests_total=int(total),
    )
    return append_episode(path, ep)


def _raw_ep(path, eid, task_id="task", stage=0, *, verifier_pass=True,
            prompt="PROMPT", completion="```python\nx = 1\n```", passed=3,
            total=3, before="x = 0\n", after="x = 1\n"):
    import json
    from pathlib import Path
    ep = SleepEpisode(
        episode_id=eid, task_id=task_id, stage=int(stage), prompt=prompt,
        completion=completion, diff=make_patch_diff(before, after),
        verifier_pass=bool(verifier_pass), verifier_score=1.0 if verifier_pass else 0.0,
        verifier_tests_passed=int(passed), verifier_tests_total=int(total),
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(ep.to_dict()) + "\n")
'''

# ---------------------------------------------------------------------------
# Stage A task definitions (episode-log API)
# ---------------------------------------------------------------------------
_S0_IMPORTS = (
    "from pathlib import Path\n"
    "from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, new_episode_id, read_episodes\n\n\n"
)

_S0_TASKS: list[dict[str, Any]] = [
    {
        "split": "train", "fn": "log_verified_repair", "variant": 0,
        "description": "Append one repair episode to the JSONL episode log, building its id with new_episode_id and its unified diff with make_patch_diff, then return the stored episode.",
        "reference": _S0_IMPORTS + '''def log_verified_repair(
    episodes_path,
    task_id,
    stage,
    prompt,
    completion,
    before_code,
    after_code,
    *,
    verifier_pass=True,
    score=1.0,
    passed=3,
    total=3,
    source="local_use",
):
    episode = SleepEpisode(
        episode_id=new_episode_id(str(task_id)),
        task_id=str(task_id),
        stage=int(stage),
        prompt=str(prompt),
        completion=str(completion),
        diff=make_patch_diff(before_code, after_code, filename="solution.py"),
        verifier_pass=bool(verifier_pass),
        verifier_score=float(score),
        verifier_tests_passed=int(passed),
        verifier_tests_total=int(total),
        source=str(source),
    )
    return append_episode(Path(episodes_path), episode)
''',
        "buggy": _S0_IMPORTS + '''def log_verified_repair(
    episodes_path,
    task_id,
    stage,
    prompt,
    completion,
    before_code,
    after_code,
    *,
    verifier_pass=True,
    score=1.0,
    passed=3,
    total=3,
    source="local_use",
):
    episode = SleepEpisode(
        id=new_episode_id(task_id),
        task=task_id,
        stage=stage,
        prompt=prompt,
        completion=completion,
        diff=make_patch_diff(before_code, after_code),
        passed=verifier_pass,
    )
    append_episode(episode, episodes_path)
    return episode
''',
        "visible": r'''from pathlib import Path
from nme.idle_sleep import read_episodes
from solution import log_verified_repair


def test_logs_one_verified_episode(tmp_path):
    path = tmp_path / "episodes.jsonl"
    ep = log_verified_repair(path, "task-a", 0, "PROMPT-A", "```python\nx=1\n```", "x = 0\n", "x = 1\n")
    assert ep.task_id == "task-a" and ep.stage == 0 and ep.verifier_pass is True
    loaded = read_episodes(path)
    assert len(loaded) == 1 and loaded[0].episode_id == ep.episode_id
    assert loaded[0].verified is True
    assert loaded[0].prompt == "PROMPT-A"
    assert "-x = 0" in loaded[0].diff and "+x = 1" in loaded[0].diff


def test_scores_and_counts_are_preserved(tmp_path):
    path = tmp_path / "episodes.jsonl"
    ep = log_verified_repair(path, "task-b", 1, "P", "C", "a\n", "b\n", verifier_pass=False, score=0.25, passed=1, total=4, source="nightly")
    assert ep.verifier_pass is False and ep.verified is False
    assert ep.verifier_score == 0.25
    assert ep.verifier_tests_passed == 1 and ep.verifier_tests_total == 4
    assert ep.source == "nightly"
''',
        "hidden": r'''from pathlib import Path
from nme.idle_sleep import read_episodes
from solution import log_verified_repair


def test_hidden_episode_id_prefix_and_uniqueness(tmp_path):
    path = tmp_path / "episodes.jsonl"
    a = log_verified_repair(path, "my-task", 0, "P", "C", "x = 0\n", "x = 1\n")
    b = log_verified_repair(path, "my-task", 0, "P", "C", "x = 0\n", "x = 1\n")
    assert a.episode_id.startswith("my-task-")
    assert b.episode_id.startswith("my-task-") and a.episode_id != b.episode_id
    assert a.created_at > 0


def test_hidden_unverified_episode_is_appended_but_not_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    ep = log_verified_repair(path, "t", 1, "P", "C", "a\n", "b\n", verifier_pass=False, passed=0, total=2)
    loaded = read_episodes(path)
    assert len(loaded) == 1
    assert loaded[0].verifier_pass is False and loaded[0].verified is False
    assert loaded[0].diff == ep.diff


def test_hidden_diff_headers_and_empty_before(tmp_path):
    path = tmp_path / "episodes.jsonl"
    ep = log_verified_repair(path, "t", 0, "P", "C", "", "x = 1\nx = 2\n")
    assert "--- a/solution.py" in ep.diff and "+++ b/solution.py" in ep.diff
    assert "+x = 1" in ep.diff and "+x = 2" in ep.diff
    assert "--- a/solution.py\n+++ b/solution.py" in ep.diff


def test_hidden_multiple_appends_accumulate(tmp_path):
    path = tmp_path / "episodes.jsonl"
    for i in range(3):
        log_verified_repair(path, f"t{i}", i, f"P{i}", "C", "x = 0\n", f"x = {i + 1}\n", passed=i, total=3)
    loaded = read_episodes(path)
    assert [e.task_id for e in loaded] == ["t0", "t1", "t2"]
    assert [e.stage for e in loaded] == [0, 1, 2]
    assert len(path.read_text().splitlines()) == 3
''',
    },
    {
        "split": "train", "fn": "pending_verified_episodes", "variant": 1,
        "description": "Return the verified episodes from the JSONL log whose episode_id is not in processed_ids, sorted by (stage, episode_id).",
        "reference": _S0_IMPORTS + '''def pending_verified_episodes(episodes_path, processed_ids=()):
    done = {str(x) for x in processed_ids}
    episodes = [
        ep for ep in read_episodes(episodes_path)
        if ep.verified and ep.episode_id not in done
    ]
    episodes.sort(key=lambda ep: (int(ep.stage), ep.episode_id))
    return episodes
''',
        "buggy": _S0_IMPORTS + '''def pending_verified_episodes(episodes_path, processed_ids=()):
    done = {str(x) for x in processed_ids}
    episodes = [
        ep for ep in read_episodes(episodes_path)
        if ep.verifier_pass and ep.episode_id not in done
    ]
    episodes.sort(key=lambda ep: ep.episode_id)
    return episodes
''',
        "visible": _EP_HELPER + r'''
from solution import pending_verified_episodes


def test_filters_unverified_and_processed(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0, verifier_pass=True)
    _ep(path, "e2", stage=0, verifier_pass=False)
    _ep(path, "e3", stage=0, verifier_pass=True)
    got = pending_verified_episodes(path, processed_ids=["e1"])
    assert [e.episode_id for e in got] == ["e3"]


def test_sorts_by_stage_then_id(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "z-stage1", stage=1)
    _ep(path, "a-stage0", stage=0)
    got = pending_verified_episodes(path)
    assert [e.episode_id for e in got] == ["a-stage0", "z-stage1"]


def test_excludes_episode_whose_verified_property_is_false(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _raw_ep(path, "empty-prompt", stage=0, verifier_pass=True, prompt="")
    _ep(path, "good", stage=0, verifier_pass=True)
    got = pending_verified_episodes(path)
    assert [e.episode_id for e in got] == ["good"]
''',
        "hidden": _EP_HELPER + r'''
from solution import pending_verified_episodes


def test_hidden_empty_log_returns_empty_list(tmp_path):
    path = tmp_path / "episodes.jsonl"
    assert pending_verified_episodes(path) == []


def test_hidden_accepts_generator_of_processed_ids(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=0)
    got = pending_verified_episodes(path, processed_ids=(x for x in ["e1"]))
    assert [e.episode_id for e in got] == ["e2"]


def test_hidden_same_stage_sorted_lexicographically(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "b2", stage=1)
    _ep(path, "a1", stage=1)
    _ep(path, "c0", stage=0)
    got = pending_verified_episodes(path)
    assert [e.episode_id for e in got] == ["c0", "a1", "b2"]


def test_hidden_returns_full_episode_objects(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-x", stage=2, passed=1, total=4)
    got = pending_verified_episodes(path)
    assert len(got) == 1 and got[0].task_id == "task-x" and got[0].stage == 2
    assert got[0].verifier_tests_passed == 1 and got[0].verifier_tests_total == 4
''',
    },
    {
        "split": "train", "fn": "summarize_episode_log", "variant": 2,
        "description": "Summarize an episode JSONL log as {'total': all episodes, 'verified': verified episodes, 'by_stage': {str(stage): verified count}} (only verified episodes count per stage, and their verified property must be true).",
        "reference": _S0_IMPORTS + '''def summarize_episode_log(episodes_path):
    episodes = read_episodes(episodes_path)
    by_stage = {}
    verified = 0
    for ep in episodes:
        if ep.verified:
            verified += 1
            key = str(int(ep.stage))
            by_stage[key] = by_stage.get(key, 0) + 1
    return {"total": len(episodes), "verified": verified, "by_stage": by_stage}
''',
        "buggy": _S0_IMPORTS + '''def summarize_episode_log(episodes_path):
    episodes = read_episodes(episodes_path)
    by_stage = {}
    for ep in episodes:
        key = str(int(ep.stage))
        by_stage[key] = by_stage.get(key, 0) + 1
    return {
        "total": len(episodes),
        "verified": sum(1 for ep in episodes if ep.verifier_pass),
        "by_stage": by_stage,
    }
''',
        "visible": _EP_HELPER + r'''
from solution import summarize_episode_log


def test_visible_counts_verified_only_by_stage(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0, verifier_pass=True)
    _ep(path, "e2", stage=0, verifier_pass=False)
    _ep(path, "e3", stage=1, verifier_pass=True)
    assert summarize_episode_log(path) == {"total": 3, "verified": 2, "by_stage": {"0": 1, "1": 1}}


def test_visible_unverifiable_episode_not_counted_as_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0, verifier_pass=True)
    _raw_ep(path, "e2", stage=2, verifier_pass=True, completion="")
    assert summarize_episode_log(path) == {"total": 2, "verified": 1, "by_stage": {"0": 1}}
''',
        "hidden": _EP_HELPER + r'''
from solution import summarize_episode_log


def test_hidden_empty_log(tmp_path):
    assert summarize_episode_log(tmp_path / "missing.jsonl") == {"total": 0, "verified": 0, "by_stage": {}}


def test_hidden_stage_keys_are_strings_and_only_present_when_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=2)
    _ep(path, "e2", stage=3, verifier_pass=False)
    out = summarize_episode_log(path)
    assert out["total"] == 2 and out["verified"] == 1
    assert out["by_stage"] == {"2": 1}
    assert all(isinstance(k, str) for k in out["by_stage"])


def test_hidden_multiple_verified_per_stage(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "a", stage=1)
    _ep(path, "b", stage=1)
    _ep(path, "c", stage=0)
    _ep(path, "d", stage=1, verifier_pass=False)
    out = summarize_episode_log(path)
    assert out == {"total": 4, "verified": 3, "by_stage": {"0": 1, "1": 2}}


def test_hidden_missing_prompt_episode_not_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _raw_ep(path, "a", stage=0, prompt="")
    _ep(path, "b", stage=0)
    assert summarize_episode_log(path) == {"total": 2, "verified": 1, "by_stage": {"0": 1}}
''',
    },
    {
        "split": "train", "fn": "latest_verified_by_stage", "variant": 3,
        "description": "Return a dict mapping str(stage) to the episode_id of the last verified episode (in file order) for that stage.",
        "reference": _S0_IMPORTS + '''def latest_verified_by_stage(episodes_path):
    latest = {}
    for ep in read_episodes(episodes_path):
        if ep.verified:
            latest[str(int(ep.stage))] = ep.episode_id
    return latest
''',
        "buggy": _S0_IMPORTS + '''def latest_verified_by_stage(episodes_path):
    latest = {}
    for ep in read_episodes(episodes_path):
        stage = str(int(ep.stage))
        if stage not in latest and ep.verifier_pass:
            latest[stage] = ep.episode_id
    return latest
''',
        "visible": _EP_HELPER + r'''
from solution import latest_verified_by_stage


def test_visible_last_verified_wins_per_stage(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=0)
    _ep(path, "e3", stage=1)
    assert latest_verified_by_stage(path) == {"0": "e2", "1": "e3"}


def test_visible_unverified_tail_does_not_replace_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=0, verifier_pass=False)
    _raw_ep(path, "e3", stage=1, verifier_pass=True, prompt="")
    assert latest_verified_by_stage(path) == {"0": "e1"}
''',
        "hidden": _EP_HELPER + r'''
from solution import latest_verified_by_stage


def test_hidden_empty_log_returns_empty_dict(tmp_path):
    assert latest_verified_by_stage(tmp_path / "episodes.jsonl") == {}


def test_hidden_only_unverified_returns_empty_dict(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0, verifier_pass=False)
    _raw_ep(path, "e2", stage=1, verifier_pass=True, completion="")
    assert latest_verified_by_stage(path) == {}


def test_hidden_multiple_stages_keys_are_strings(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "a", stage=2)
    _ep(path, "b", stage=0)
    _ep(path, "c", stage=2)
    out = latest_verified_by_stage(path)
    assert out == {"2": "c", "0": "b"}
    assert all(isinstance(k, str) for k in out)


def test_hidden_unverified_same_stage_does_not_affect_other_stage(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "a", stage=0)
    _ep(path, "b", stage=1)
    _ep(path, "c", stage=1, verifier_pass=False)
    assert latest_verified_by_stage(path) == {"0": "a", "1": "b"}
''',
    },
    {
        "split": "dev", "fn": "verified_fraction", "variant": 0,
        "description": "Return the fraction of episodes in the log whose verified property is true (0.0 for an empty or missing log). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def verified_fraction(episodes_path):
    episodes = read_episodes(episodes_path)
    if not episodes:
        return 0.0
    return sum(1 for ep in episodes if ep.verified) / len(episodes)
''',
        "buggy": _S0_IMPORTS + '''def verified_fraction(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import verified_fraction


def test_hidden_empty_or_missing_log_is_zero(tmp_path):
    assert verified_fraction(tmp_path / "missing.jsonl") == 0.0
    assert verified_fraction(tmp_path / "empty.jsonl") == 0.0


def test_hidden_mixed_fraction(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=0)
    _ep(path, "e3", stage=1, verifier_pass=False)
    _ep(path, "e4", stage=1, verifier_pass=False)
    assert verified_fraction(path) == 0.5


def test_hidden_all_verified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=1)
    assert verified_fraction(path) == 1.0


def test_hidden_unverifiable_episode_counts_as_unverified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _raw_ep(path, "e2", stage=0, verifier_pass=True, prompt="")
    assert verified_fraction(path) == 0.5
''',
    },
    {
        "split": "dev", "fn": "episode_ids_by_task", "variant": 1,
        "description": "Group verified episode ids by task_id in file order: return {task_id: [episode_id, ...]} containing only verified episodes. Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def episode_ids_by_task(episodes_path):
    grouped = {}
    for ep in read_episodes(episodes_path):
        if ep.verified:
            grouped.setdefault(ep.task_id, []).append(ep.episode_id)
    return grouped
''',
        "buggy": _S0_IMPORTS + '''def episode_ids_by_task(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import episode_ids_by_task


def test_hidden_grouping_preserves_file_order(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="a", stage=0)
    _ep(path, "e2", task_id="b", stage=0)
    _ep(path, "e3", task_id="a", stage=1)
    assert episode_ids_by_task(path) == {"a": ["e1", "e3"], "b": ["e2"]}


def test_hidden_unverified_episodes_are_skipped(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="a", verifier_pass=False)
    _ep(path, "e2", task_id="a", verifier_pass=True)
    _raw_ep(path, "e3", task_id="b", verifier_pass=True, prompt="")
    assert episode_ids_by_task(path) == {"a": ["e2"]}


def test_hidden_empty_log_gives_empty_dict(tmp_path):
    assert episode_ids_by_task(tmp_path / "missing.jsonl") == {}


def test_hidden_distinct_ids_per_task(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "x1", task_id="x", stage=0)
    _ep(path, "x2", task_id="x", stage=0)
    _ep(path, "y1", task_id="y", stage=0)
    assert episode_ids_by_task(path) == {"x": ["x1", "x2"], "y": ["y1"]}
''',
    },
    {
        "split": "probation", "fn": "stage_verified_digest", "variant": 0,
        "description": "Return {'n': number of verified episodes, 'stages': {str(stage): [episode_id, ...]}} with verified episode ids per stage in file order (only verified episodes). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def stage_verified_digest(episodes_path):
    stages = {}
    n = 0
    for ep in read_episodes(episodes_path):
        if ep.verified:
            n += 1
            stages.setdefault(str(int(ep.stage)), []).append(ep.episode_id)
    return {"n": n, "stages": stages}
''',
        "buggy": _S0_IMPORTS + '''def stage_verified_digest(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import stage_verified_digest


def test_hidden_empty_log(tmp_path):
    assert stage_verified_digest(tmp_path / "missing.jsonl") == {"n": 0, "stages": {}}


def test_hidden_groups_verified_ids_by_stage_in_order(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _ep(path, "e2", stage=1)
    _ep(path, "e3", stage=0)
    _ep(path, "e4", stage=1, verifier_pass=False)
    assert stage_verified_digest(path) == {"n": 3, "stages": {"0": ["e1", "e3"], "1": ["e2"]}}


def test_hidden_skips_unverifiable_episodes(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=0)
    _raw_ep(path, "e2", stage=0, verifier_pass=True, prompt="")
    assert stage_verified_digest(path) == {"n": 1, "stages": {"0": ["e1"]}}


def test_hidden_string_stage_keys(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", stage=3)
    out = stage_verified_digest(path)
    assert out["stages"] == {"3": ["e1"]}
    assert all(isinstance(k, str) for k in out["stages"])
''',
    },
    {
        "split": "locked", "fn": "first_verified_id", "variant": 0,
        "description": "Return the episode_id of the first verified episode in file order, or None if there is none. Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def first_verified_id(episodes_path):
    for ep in read_episodes(episodes_path):
        if ep.verified:
            return ep.episode_id
    return None
''',
        "buggy": _S0_IMPORTS + '''def first_verified_id(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import first_verified_id


def test_hidden_returns_first_verified_even_after_unverified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "u0", stage=0, verifier_pass=False)
    _ep(path, "v1", stage=0)
    _ep(path, "v2", stage=0)
    assert first_verified_id(path) == "v1"


def test_hidden_none_when_missing(tmp_path):
    assert first_verified_id(tmp_path / "missing.jsonl") is None


def test_hidden_skips_unverifiable_episode(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _raw_ep(path, "u0", stage=0, verifier_pass=True, prompt="")
    _ep(path, "v1", stage=0)
    assert first_verified_id(path) == "v1"


def test_hidden_none_when_only_unverified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "u0", stage=0, verifier_pass=False)
    _raw_ep(path, "u1", stage=1, verifier_pass=True, completion="")
    assert first_verified_id(path) is None
''',
    },
    {
        "split": "locked", "fn": "diff_line_counts", "variant": 1,
        "description": "Return {episode_id: (added_lines, removed_lines)} for all episodes in the log, counting unified-diff '+' and '-' content lines (ignoring the +++/--- file headers). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def diff_line_counts(episodes_path):
    counts = {}
    for ep in read_episodes(episodes_path):
        added = 0
        removed = 0
        for line in ep.diff.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        counts[ep.episode_id] = (added, removed)
    return counts
''',
        "buggy": _S0_IMPORTS + '''def diff_line_counts(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import diff_line_counts


def test_hidden_counts_added_and_removed(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", before="x = 0\ny = 1\n", after="x = 2\nz = 3\nw = 4\n")
    assert diff_line_counts(path) == {"e1": (3, 2)}


def test_hidden_ignores_file_headers(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", before="x = 0\n", after="x = 0\n# same\n")
    added, removed = diff_line_counts(path)["e1"]
    assert (added, removed) == (1, 0)


def test_hidden_multiple_episodes_including_unverified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", before="a = 0\n", after="a = 1\n")
    _ep(path, "e2", before="b = 0\nb = 1\n", after="b = 2\n", verifier_pass=False)
    out = diff_line_counts(path)
    assert out == {"e1": (1, 1), "e2": (1, 2)}


def test_hidden_empty_log(tmp_path):
    assert diff_line_counts(tmp_path / "missing.jsonl") == {}
''',
    },
    {
        "split": "locked", "fn": "total_verified_tests", "variant": 2,
        "description": "Return the total verifier_tests_passed across verified episodes in the log (sum of the SleepEpisode verifier test count field). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def total_verified_tests(episodes_path):
    total = 0
    for ep in read_episodes(episodes_path):
        if ep.verified:
            total += int(ep.verifier_tests_passed)
    return total
''',
        "buggy": _S0_IMPORTS + '''def total_verified_tests(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import total_verified_tests


def test_hidden_sums_only_verified_episode_test_counts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", passed=3, total=4)
    _ep(path, "e2", passed=2, total=5, verifier_pass=False)
    _ep(path, "e3", passed=4, total=4)
    assert total_verified_tests(path) == 7


def test_hidden_skips_unverifiable_episode_even_if_passed_nonzero(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _raw_ep(path, "e1", passed=5, total=5, verifier_pass=True, prompt="")
    _ep(path, "e2", passed=2, total=3)
    assert total_verified_tests(path) == 2


def test_hidden_empty_or_missing_log_is_zero(tmp_path):
    assert total_verified_tests(tmp_path / "missing.jsonl") == 0


def test_hidden_zero_passed_counts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", passed=0, total=3)
    _ep(path, "e2", passed=0, total=2)
    assert total_verified_tests(path) == 0
''',
    },
]

# ---------------------------------------------------------------------------
# Stage A extra dev tasks (opt-in, see make_repo_api_extra_dev)
# ---------------------------------------------------------------------------
# The frozen model already passes verified_fraction, so the two suite dev tasks
# give the stage-A gate a single pass/fail signal.  These four add graded
# checks that an adapter which learned ``ep.verified`` but over-copies a
# training idiom fails: ids and sources are not numeric (``str(int(...))``
# raises), an episode can have verifier_pass=True and still be unverified, and
# results have a fixed order.  The descriptions say "verified episodes" like
# the other held-out tasks and never name the ``verified`` property:
# verified_fraction does, which is how the frozen model solves it.
# They are NOT part of ``_S0_TASKS``: the suite, its task ids and its
# fingerprint must stay exactly as they are.
_S0_EXTRA_DEV_TASKS: list[dict[str, Any]] = [
    {
        "split": "dev", "fn": "verified_count_by_source", "variant": 2,
        "description": "Count the verified episodes in the log per source: return a dict {source: number of verified episodes with that source}. Keys are the episode source strings exactly as stored; a source without a verified episode is absent, and a missing or empty log gives {}. Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def verified_count_by_source(episodes_path):
    counts = {}
    for ep in read_episodes(episodes_path):
        if ep.verified:
            counts[ep.source] = counts.get(ep.source, 0) + 1
    return counts
''',
        "buggy": _S0_IMPORTS + '''def verified_count_by_source(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        # _ep/_raw_ep always write the default source, so named sources go
        # through a local helper (the shared helper text must not change).
        "hidden": _EP_HELPER + r'''
from solution import verified_count_by_source


def _src_ep(path, eid, source, *, verifier_pass=True):
    return append_episode(path, SleepEpisode(
        episode_id=eid, task_id="task", stage=0, prompt="PROMPT",
        completion="```python\nx = 1\n```", diff=make_patch_diff("x = 0\n", "x = 1\n"),
        verifier_pass=bool(verifier_pass), source=source,
    ))


def test_hidden_missing_or_empty_log_gives_empty_dict(tmp_path):
    assert verified_count_by_source(tmp_path / "missing.jsonl") == {}
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert verified_count_by_source(empty) == {}


def test_hidden_counts_verified_episodes_per_named_source(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _src_ep(path, "e1", "nightly")
    _src_ep(path, "e2", "practice")
    _src_ep(path, "e3", "nightly")
    _src_ep(path, "e4", "practice", verifier_pass=False)
    assert verified_count_by_source(path) == {"nightly": 2, "practice": 1}


def test_hidden_source_without_verified_episode_is_absent(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _src_ep(path, "e1", "repo_api_stream", verifier_pass=False)
    _src_ep(path, "e2", "manual-review")
    out = verified_count_by_source(path)
    assert out == {"manual-review": 1}
    assert "repo_api_stream" not in out


def test_hidden_unverifiable_episode_is_not_counted(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1")
    _raw_ep(path, "e2", verifier_pass=True, prompt="")
    _src_ep(path, "e3", "nightly")
    assert verified_count_by_source(path) == {"local_use": 1, "nightly": 1}
''',
    },
    {
        "split": "dev", "fn": "unverified_episode_ids", "variant": 3,
        "description": "Return the list of episode_id values, in file order, of the episodes in the log that are not verified ([] for a missing or empty log). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def unverified_episode_ids(episodes_path):
    return [ep.episode_id for ep in read_episodes(episodes_path) if not ep.verified]
''',
        "buggy": _S0_IMPORTS + '''def unverified_episode_ids(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import unverified_episode_ids


def test_hidden_missing_log_gives_empty_list(tmp_path):
    assert unverified_episode_ids(tmp_path / "missing.jsonl") == []


def test_hidden_ids_keep_file_order(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "zeta", task_id="task-b", verifier_pass=False)
    _ep(path, "kept", task_id="task-a")
    _ep(path, "alpha", task_id="task-a", verifier_pass=False)
    _ep(path, "mid", task_id="task-c", stage=1, verifier_pass=False)
    _ep(path, "beta", task_id="task-b", stage=1, verifier_pass=False)
    _ep(path, "omega", task_id="task-c", stage=1, verifier_pass=False)
    _ep(path, "delta", task_id="task-a", stage=2, verifier_pass=False)
    assert unverified_episode_ids(path) == ["zeta", "alpha", "mid", "beta", "omega", "delta"]


def test_hidden_unverifiable_episode_is_included(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "ok-1")
    _raw_ep(path, "blank-prompt", verifier_pass=True, prompt="")
    _ep(path, "failed-1", verifier_pass=False)
    _ep(path, "ok-2")
    assert unverified_episode_ids(path) == ["blank-prompt", "failed-1"]


def test_hidden_all_verified_gives_empty_list(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-a")
    _ep(path, "e2", task_id="task-b", stage=1)
    out = unverified_episode_ids(path)
    assert isinstance(out, list) and out == []
''',
    },
    {
        "split": "dev", "fn": "verified_stage_span", "variant": 4,
        "description": "Return the tuple (lowest_stage, highest_stage) of the stage numbers, as ints, of the verified episodes in the log, or None if the log has no verified episode. Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def verified_stage_span(episodes_path):
    stages = [int(ep.stage) for ep in read_episodes(episodes_path) if ep.verified]
    if not stages:
        return None
    return (min(stages), max(stages))
''',
        "buggy": _S0_IMPORTS + '''def verified_stage_span(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import verified_stage_span


def test_hidden_none_for_missing_log(tmp_path):
    assert verified_stage_span(tmp_path / "missing.jsonl") is None


def test_hidden_span_covers_verified_episodes_only(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-a", stage=3)
    _ep(path, "e2", task_id="task-b", stage=1)
    _ep(path, "e3", task_id="task-a", stage=0, verifier_pass=False)
    _ep(path, "e4", task_id="task-c", stage=7, verifier_pass=False)
    assert verified_stage_span(path) == (1, 3)


def test_hidden_stages_are_compared_and_returned_as_ints(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-a", stage=10)
    _ep(path, "e2", task_id="task-b", stage=2)
    out = verified_stage_span(path)
    assert out == (2, 10)
    assert isinstance(out, tuple) and all(isinstance(x, int) for x in out)


def test_hidden_unverifiable_episode_does_not_count(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _raw_ep(path, "u1", stage=9, verifier_pass=True, prompt="")
    assert verified_stage_span(path) is None
    _ep(path, "e2", stage=4)
    assert verified_stage_span(path) == (4, 4)
''',
    },
    {
        "split": "dev", "fn": "task_ids_with_unverified", "variant": 5,
        "description": "Return the sorted list of distinct task_id values (the strings exactly as stored, each listed once) of the tasks that have at least one episode in the log that is not verified ([] if there is none). Use the repo's episode-log API.",
        "reference": _S0_IMPORTS + '''def task_ids_with_unverified(episodes_path):
    return sorted({ep.task_id for ep in read_episodes(episodes_path) if not ep.verified})
''',
        "buggy": _S0_IMPORTS + '''def task_ids_with_unverified(episodes_path):
    raise NotImplementedError("implement using the nme.idle_sleep API")
''',
        "visible": "",
        "hidden": _EP_HELPER + r'''
from solution import task_ids_with_unverified


def test_hidden_missing_log_gives_empty_list(tmp_path):
    assert task_ids_with_unverified(tmp_path / "missing.jsonl") == []


def test_hidden_task_ids_are_sorted_and_distinct(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-zeta", verifier_pass=False)
    _ep(path, "e2", task_id="task-alpha", verifier_pass=False)
    _ep(path, "e3", task_id="task-zeta", stage=1, verifier_pass=False)
    _ep(path, "e4", task_id="task-kept")
    _ep(path, "e5", task_id="task-mid", verifier_pass=False)
    _ep(path, "e6", task_id="task-beta", stage=1, verifier_pass=False)
    assert task_ids_with_unverified(path) == ["task-alpha", "task-beta", "task-mid", "task-zeta"]


def test_hidden_task_with_verified_and_unverified_episode_is_listed(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="fix-parser")
    _ep(path, "e2", task_id="fix-parser", verifier_pass=False)
    _ep(path, "e3", task_id="add-cache")
    out = task_ids_with_unverified(path)
    assert isinstance(out, list) and out == ["fix-parser"]


def test_hidden_unverifiable_episode_counts_as_unverified(tmp_path):
    path = tmp_path / "episodes.jsonl"
    _ep(path, "e1", task_id="task-ok")
    _raw_ep(path, "e2", task_id="task-zulu", verifier_pass=True, prompt="")
    _ep(path, "e3", task_id="task-delta", verifier_pass=False)
    _raw_ep(path, "e4", task_id="task-bravo", verifier_pass=True, prompt="")
    _ep(path, "e5", task_id="task-mike", verifier_pass=False)
    assert task_ids_with_unverified(path) == ["task-bravo", "task-delta", "task-mike", "task-zulu"]
''',
    },
]

# ---------------------------------------------------------------------------
# Stage B task definitions (AdapterStore API)
# ---------------------------------------------------------------------------
_S1_IMPORTS = "from nme.idle_sleep import AdapterStore\n\n\n"

_S1_TASKS: list[dict[str, Any]] = [
    {
        "split": "train", "fn": "promote_active_adapter", "variant": 0,
        "description": "Record a promotion in the AdapterStore at state_dir: set the active adapter name, bump generation (0 if no active pointer exists yet), store metadata, and return the new active info dict from set_active.",
        "reference": _S1_IMPORTS + '''def promote_active_adapter(state_dir, name, metadata=None):
    store = AdapterStore(state_dir)
    info = store.active_info()
    generation = int(info.get("generation", 0)) + 1 if info else 0
    return store.set_active(str(name), generation=generation, metadata=metadata)
''',
        "buggy": _S1_IMPORTS + '''def promote_active_adapter(state_dir, name, metadata=None):
    store = AdapterStore(state_dir)
    return store.set_active(name)
''',
        "visible": r'''from nme.idle_sleep import AdapterStore
from solution import promote_active_adapter


def test_visible_first_promotion_generation_zero(tmp_path):
    info = promote_active_adapter(tmp_path, "v1", metadata={"action": "tune"})
    assert info["active"] == "v1" and info["generation"] == 0
    assert info["metadata"] == {"action": "tune"}
    assert AdapterStore(tmp_path).active_info()["active"] == "v1"


def test_visible_generation_increments(tmp_path):
    promote_active_adapter(tmp_path, "v1")
    info = promote_active_adapter(tmp_path, "v2", metadata={"action": "grow"})
    assert info["active"] == "v2" and info["generation"] == 1
    assert info["metadata"] == {"action": "grow"}
    loaded = AdapterStore(tmp_path).active_info()
    assert loaded["active"] == "v2" and loaded["generation"] == 1
''',
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import promote_active_adapter


def test_hidden_metadata_defaults_to_empty_dict(tmp_path):
    info = promote_active_adapter(tmp_path, "v1")
    assert info["metadata"] == {}
    assert isinstance(info["updated_at"], float)


def test_hidden_increments_existing_custom_generation(tmp_path):
    store = AdapterStore(tmp_path)
    store.set_active("v5", generation=5, metadata={"x": 1})
    info = promote_active_adapter(tmp_path, "v6", metadata={"x": 2})
    assert info["active"] == "v6" and info["generation"] == 6
    assert info["metadata"] == {"x": 2}


def test_hidden_persists_across_store_instances(tmp_path):
    promote_active_adapter(tmp_path, "v1")
    promote_active_adapter(tmp_path, "v2")
    promote_active_adapter(tmp_path, "v3")
    info = AdapterStore(tmp_path).active_info()
    assert info["active"] == "v3" and info["generation"] == 2


def test_hidden_name_is_stored_as_string(tmp_path):
    info = promote_active_adapter(tmp_path, "v7", metadata=None)
    assert info["active"] == "v7"
    assert AdapterStore(tmp_path).active_info()["active"] == "v7"
''',
    },
    {
        "split": "train", "fn": "apply_processed_batch", "variant": 1,
        "description": "Merge episode_ids into the AdapterStore processed-id ledger at state_dir without dropping existing ids; persist the sorted union and return {'new': sorted newly added ids, 'total': len(union)}.",
        "reference": _S1_IMPORTS + '''def apply_processed_batch(state_dir, episode_ids):
    store = AdapterStore(state_dir)
    current = store.load_processed()
    incoming = {str(x) for x in episode_ids}
    new_ids = sorted(incoming - current)
    union = sorted(current | incoming)
    store.mark_processed(union)
    return {"new": new_ids, "total": len(union)}
''',
        "buggy": _S1_IMPORTS + '''def apply_processed_batch(state_dir, episode_ids):
    store = AdapterStore(state_dir)
    incoming = sorted({str(x) for x in episode_ids})
    store.mark_processed(incoming)
    return {"new": incoming, "total": len(incoming)}
''',
        "visible": r'''from nme.idle_sleep import AdapterStore
from solution import apply_processed_batch


def test_visible_merges_with_existing_processed_ids(tmp_path):
    store = AdapterStore(tmp_path)
    store.mark_processed(["a", "c"])
    out = apply_processed_batch(tmp_path, ["c", "b", "b"])
    assert out == {"new": ["b"], "total": 3}
    assert store.load_processed() == {"a", "b", "c"}


def test_visible_fresh_store(tmp_path):
    out = apply_processed_batch(tmp_path, ["e2", "e1"])
    assert out == {"new": ["e1", "e2"], "total": 2}
    assert AdapterStore(tmp_path).load_processed() == {"e1", "e2"}
''',
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import apply_processed_batch


def test_hidden_empty_batch_keeps_existing(tmp_path):
    AdapterStore(tmp_path).mark_processed(["a", "b"])
    out = apply_processed_batch(tmp_path, [])
    assert out == {"new": [], "total": 2}
    assert AdapterStore(tmp_path).load_processed() == {"a", "b"}


def test_hidden_accepts_generator(tmp_path):
    out = apply_processed_batch(tmp_path, (x for x in ["x", "y"]))
    assert out == {"new": ["x", "y"], "total": 2}


def test_hidden_all_duplicates_give_empty_new(tmp_path):
    AdapterStore(tmp_path).mark_processed(["a"])
    out = apply_processed_batch(tmp_path, ["a", "a"])
    assert out == {"new": [], "total": 1}


def test_hidden_int_ids_are_stringified(tmp_path):
    out = apply_processed_batch(tmp_path, [1, 2, 1])
    assert out == {"new": ["1", "2"], "total": 2}
    assert AdapterStore(tmp_path).load_processed() == {"1", "2"}
''',
    },
    {
        "split": "train", "fn": "record_cycle_and_replay", "variant": 2,
        "description": "Append a sleep-cycle history record and any promoted (prompt, completion) pairs to the AdapterStore at state_dir; return {'history_events': total history records, 'replay_pairs': total stored replay pairs}.",
        "reference": _S1_IMPORTS + '''def record_cycle_and_replay(state_dir, record, promoted_pairs=()):
    store = AdapterStore(state_dir)
    store.append_history(record)
    pairs = [(str(p), str(c)) for p, c in promoted_pairs]
    if pairs:
        store.append_promoted_pairs(pairs)
    return {
        "history_events": len(store.read_history()),
        "replay_pairs": len(store.load_promoted_pairs()),
    }
''',
        "buggy": _S1_IMPORTS + '''def record_cycle_and_replay(state_dir, record, promoted_pairs=()):
    store = AdapterStore(state_dir)
    store.append_history(record)
    return {"history_events": 1, "replay_pairs": len(promoted_pairs)}
''',
        "visible": r'''from nme.idle_sleep import AdapterStore
from solution import record_cycle_and_replay


def test_visible_records_history_and_pairs(tmp_path):
    out = record_cycle_and_replay(tmp_path, {"event": "sleep_cycle", "promoted": True}, [("p1", "c1"), ("p2", "c2")])
    assert out == {"history_events": 1, "replay_pairs": 2}
    store = AdapterStore(tmp_path)
    assert store.read_history() == [{"event": "sleep_cycle", "promoted": True}]
    assert store.load_promoted_pairs() == [("p1", "c1"), ("p2", "c2")]


def test_visible_accumulates_across_cycles(tmp_path):
    record_cycle_and_replay(tmp_path, {"event": "one"})
    out = record_cycle_and_replay(tmp_path, {"event": "two"}, [("p3", "c3")])
    assert out == {"history_events": 2, "replay_pairs": 1}
''',
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import record_cycle_and_replay


def test_hidden_no_pairs_keeps_replay_empty(tmp_path):
    out = record_cycle_and_replay(tmp_path, {"event": "cycle"})
    assert out == {"history_events": 1, "replay_pairs": 0}
    assert AdapterStore(tmp_path).load_promoted_pairs() == []


def test_hidden_multiple_promotions_accumulate_pairs(tmp_path):
    record_cycle_and_replay(tmp_path, {"event": "a"}, [("p1", "c1")])
    record_cycle_and_replay(tmp_path, {"event": "b"}, [("p2", "c2"), ("p3", "c3")])
    store = AdapterStore(tmp_path)
    assert len(store.read_history()) == 2
    assert store.load_promoted_pairs() == [("p1", "c1"), ("p2", "c2"), ("p3", "c3")]


def test_hidden_list_pairs_are_stored(tmp_path):
    out = record_cycle_and_replay(tmp_path, {"event": "x"}, [["p", "c"]])
    assert out == {"history_events": 1, "replay_pairs": 1}
    assert AdapterStore(tmp_path).load_promoted_pairs() == [("p", "c")]


def test_hidden_history_record_content_roundtrips(tmp_path):
    record = {"event": "sleep_cycle", "stage": 1, "accepted": True, "metrics": {"cap": 48}}
    record_cycle_and_replay(tmp_path, record)
    assert AdapterStore(tmp_path).read_history() == [record]
''',
    },
    {
        "split": "train", "fn": "consume_consolidation", "variant": 3,
        "description": "Consume the one-shot consolidation flag for the store's current active generation: return False if already marked for this generation, otherwise record consolidation for the current active generation and return True.",
        "reference": _S1_IMPORTS + '''def consume_consolidation(state_dir):
    store = AdapterStore(state_dir)
    info = store.active_info() or {}
    generation = int(info.get("generation", 0))
    if store.consolidation_done():
        return False
    store.mark_consolidation(generation)
    return True
''',
        "buggy": _S1_IMPORTS + '''def consume_consolidation(state_dir):
    store = AdapterStore(state_dir)
    if store.consolidation_done():
        return True
    store.mark_consolidation(0)
    return True
''',
        "visible": r'''from nme.idle_sleep import AdapterStore
from solution import consume_consolidation


def test_visible_one_shot_per_generation(tmp_path):
    AdapterStore(tmp_path).set_active("v0", generation=0)
    assert consume_consolidation(tmp_path) is True
    assert consume_consolidation(tmp_path) is False


def test_visible_new_generation_resets_consolidation(tmp_path):
    AdapterStore(tmp_path).set_active("v0", generation=0)
    assert consume_consolidation(tmp_path) is True
    assert consume_consolidation(tmp_path) is False
    AdapterStore(tmp_path).set_active("v1", generation=1)
    assert consume_consolidation(tmp_path) is True
    assert consume_consolidation(tmp_path) is False
''',
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import consume_consolidation


def test_hidden_marks_current_generation_not_zero(tmp_path):
    store = AdapterStore(tmp_path)
    store.set_active("v4", generation=4)
    assert consume_consolidation(tmp_path) is True
    info = AdapterStore(tmp_path).active_info()
    assert info["last_consolidation_generation"] == 4
    assert info["active"] == "v4" and info["generation"] == 4


def test_hidden_fresh_store_without_pointer_is_noop(tmp_path):
    assert consume_consolidation(tmp_path) is False
    assert AdapterStore(tmp_path).active_info() is None


def test_hidden_existing_mark_returns_false(tmp_path):
    store = AdapterStore(tmp_path)
    store.set_active("v2", generation=2)
    store.mark_consolidation(2)
    assert consume_consolidation(tmp_path) is False


def test_hidden_returns_bool(tmp_path):
    AdapterStore(tmp_path).set_active("v0", generation=0)
    out = consume_consolidation(tmp_path)
    assert out is True
    assert consume_consolidation(tmp_path) is False
''',
    },
    {
        "split": "dev", "fn": "active_generation", "variant": 0,
        "description": "Return (as int) the generation counter stored in the AdapterStore active pointer at state_dir, or 0 if no active pointer exists yet. Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def active_generation(state_dir):
    store = AdapterStore(state_dir)
    info = store.active_info()
    return int(info.get("generation", 0)) if info else 0
''',
        "buggy": _S1_IMPORTS + '''def active_generation(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import active_generation


def test_hidden_fresh_store_is_zero(tmp_path):
    assert active_generation(tmp_path) == 0


def test_hidden_reads_explicit_generation(tmp_path):
    AdapterStore(tmp_path).set_active("v1", generation=0)
    assert active_generation(tmp_path) == 0


def test_hidden_reads_advanced_generation(tmp_path):
    AdapterStore(tmp_path).set_active("v5", generation=5)
    assert active_generation(tmp_path) == 5


def test_hidden_returns_int_after_repeated_set_active(tmp_path):
    store = AdapterStore(tmp_path)
    store.set_active("v1", generation=1)
    store.set_active("v2", generation=2)
    out = active_generation(tmp_path)
    assert isinstance(out, int) and out == 2
''',
    },
    {
        "split": "dev", "fn": "last_promoted_pair", "variant": 1,
        "description": "Return the most recently stored promoted (prompt, completion) replay pair from the AdapterStore at state_dir, or None if no pairs are stored. Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def last_promoted_pair(state_dir):
    store = AdapterStore(state_dir)
    pairs = store.load_promoted_pairs()
    return pairs[-1] if pairs else None
''',
        "buggy": _S1_IMPORTS + '''def last_promoted_pair(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import last_promoted_pair


def test_hidden_empty_store_returns_none(tmp_path):
    assert last_promoted_pair(tmp_path) is None


def test_hidden_returns_single_pair(tmp_path):
    AdapterStore(tmp_path).append_promoted_pairs([("p1", "c1")])
    assert last_promoted_pair(tmp_path) == ("p1", "c1")


def test_hidden_returns_most_recent_pair(tmp_path):
    store = AdapterStore(tmp_path)
    store.append_promoted_pairs([("p1", "c1"), ("p2", "c2")])
    store.append_promoted_pairs([("p3", "c3")])
    assert last_promoted_pair(tmp_path) == ("p3", "c3")


def test_hidden_pair_is_tuple_of_strings(tmp_path):
    AdapterStore(tmp_path).append_promoted_pairs([("px", "cx")])
    out = last_promoted_pair(tmp_path)
    assert isinstance(out, tuple) and out == ("px", "cx")
''',
    },
    {
        "split": "probation", "fn": "history_actions", "variant": 0,
        "description": "Return the list of 'action' values (as str) from sleep-cycle history records stored by the AdapterStore at state_dir, skipping records without an action field, in file order. Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def history_actions(state_dir):
    store = AdapterStore(state_dir)
    return [str(rec["action"]) for rec in store.read_history() if "action" in rec]
''',
        "buggy": _S1_IMPORTS + '''def history_actions(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import history_actions


def test_hidden_empty_history(tmp_path):
    assert history_actions(tmp_path) == []


def test_hidden_collects_only_records_with_action_in_order(tmp_path):
    store = AdapterStore(tmp_path)
    store.append_history({"action": "tune", "accepted": True})
    store.append_history({"event": "cycle"})
    store.append_history({"action": "grow_rank"})
    assert history_actions(tmp_path) == ["tune", "grow_rank"]


def test_hidden_missing_action_is_skipped(tmp_path):
    store = AdapterStore(tmp_path)
    store.append_history({"event": "noop", "stage": 0})
    assert history_actions(tmp_path) == []


def test_hidden_values_are_strings(tmp_path):
    store = AdapterStore(tmp_path)
    store.append_history({"action": "prune_rank"})
    out = history_actions(tmp_path)
    assert out == ["prune_rank"] and all(isinstance(x, str) for x in out)
''',
    },
    {
        "split": "locked", "fn": "processed_snapshot", "variant": 0,
        "description": "Return the sorted list of processed episode ids recorded in the AdapterStore at state_dir (empty list if none). Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def processed_snapshot(state_dir):
    store = AdapterStore(state_dir)
    return sorted(store.load_processed())
''',
        "buggy": _S1_IMPORTS + '''def processed_snapshot(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import processed_snapshot


def test_hidden_empty_store_returns_empty_list(tmp_path):
    assert processed_snapshot(tmp_path) == []


def test_hidden_returns_sorted_processed_ids(tmp_path):
    AdapterStore(tmp_path).mark_processed(["z", "a", "m"])
    assert processed_snapshot(tmp_path) == ["a", "m", "z"]


def test_hidden_reflects_batches_across_instances(tmp_path):
    AdapterStore(tmp_path).mark_processed(["b"])
    AdapterStore(tmp_path).mark_processed(["a", "c"])
    assert processed_snapshot(tmp_path) == ["a", "b", "c"]


def test_hidden_returns_list_type(tmp_path):
    AdapterStore(tmp_path).mark_processed(["x"])
    out = processed_snapshot(tmp_path)
    assert isinstance(out, list) and out == ["x"]
''',
    },
    {
        "split": "locked", "fn": "next_generation", "variant": 1,
        "description": "Return the generation number that the next promotion would use for the AdapterStore at state_dir: current active generation + 1, or 0 if no active pointer exists yet. Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def next_generation(state_dir):
    store = AdapterStore(state_dir)
    info = store.active_info()
    return int(info.get("generation", 0)) + 1 if info else 0
''',
        "buggy": _S1_IMPORTS + '''def next_generation(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import next_generation


def test_hidden_fresh_store_is_zero(tmp_path):
    assert next_generation(tmp_path) == 0


def test_hidden_after_first_promotion_is_one(tmp_path):
    AdapterStore(tmp_path).set_active("v1", generation=0)
    assert next_generation(tmp_path) == 1


def test_hidden_after_custom_generation(tmp_path):
    AdapterStore(tmp_path).set_active("v5", generation=5)
    assert next_generation(tmp_path) == 6


def test_hidden_returns_int(tmp_path):
    AdapterStore(tmp_path).set_active("v2", generation=2)
    out = next_generation(tmp_path)
    assert isinstance(out, int) and out == 3
''',
    },
    {
        "split": "locked", "fn": "replay_pair_count", "variant": 2,
        "description": "Return how many promoted (prompt, completion) replay pairs are stored in the AdapterStore at state_dir. Use the repo's AdapterStore API.",
        "reference": _S1_IMPORTS + '''def replay_pair_count(state_dir):
    store = AdapterStore(state_dir)
    return len(store.load_promoted_pairs())
''',
        "buggy": _S1_IMPORTS + '''def replay_pair_count(state_dir):
    raise NotImplementedError("implement using the nme.idle_sleep AdapterStore API")
''',
        "visible": "",
        "hidden": r'''from nme.idle_sleep import AdapterStore
from solution import replay_pair_count


def test_hidden_fresh_store_zero(tmp_path):
    assert replay_pair_count(tmp_path) == 0


def test_hidden_counts_appended_pairs(tmp_path):
    store = AdapterStore(tmp_path)
    store.append_promoted_pairs([("p1", "c1"), ("p2", "c2")])
    assert replay_pair_count(tmp_path) == 2


def test_hidden_accumulates_across_calls(tmp_path):
    AdapterStore(tmp_path).append_promoted_pairs([("p1", "c1")])
    AdapterStore(tmp_path).append_promoted_pairs([("p2", "c2"), ("p3", "c3")])
    assert replay_pair_count(tmp_path) == 3


def test_hidden_returns_int(tmp_path):
    AdapterStore(tmp_path).append_promoted_pairs([("p", "c")])
    out = replay_pair_count(tmp_path)
    assert isinstance(out, int) and out == 1
''',
    },
]

_TASKS_BY_STAGE = {0: _S0_TASKS, 1: _S1_TASKS}


def make_repo_api_suite() -> dict[str, list[RepoApiTask]]:
    """Build the 2-stage repo-API adaptation suite (20 tasks)."""
    suite: dict[str, list[RepoApiTask]] = {split: [] for split in SPLITS}
    for stage, family in enumerate(REPO_API_FAMILIES):
        excerpt = api_excerpt(stage)
        for idx, spec in enumerate(_TASKS_BY_STAGE[stage]):
            split = str(spec["split"])
            fn = str(spec["fn"])
            digest = hashlib.sha1(
                f"{split}:{family}:{idx}:{fn}".encode()
            ).hexdigest()[:8]
            task = RepoApiTask(
                task_id=f"{split}_{family}_{idx:03d}_{digest}",
                family=family,
                stage=int(stage),
                split=split,
                variant=int(spec["variant"]),
                function_name=fn,
                description=str(spec["description"]),
                api_excerpt=excerpt if split == "train" else "",
                buggy_code=str(spec["buggy"]),
                reference_code=str(spec["reference"]),
                visible_tests=str(spec.get("visible", "")),
                hidden_tests=str(spec["hidden"]),
            )
            suite[split].append(task)
    return suite


_EXTRA_DEV_BY_STAGE = {0: _S0_EXTRA_DEV_TASKS}


def make_repo_api_extra_dev() -> dict[int, list[RepoApiTask]]:
    """Opt-in extra dev tasks per stage index (only stage A has any).

    Meant to be appended to a stage's suite dev tasks in the edit/promotion
    gate.  They are built separately from ``make_repo_api_suite`` so the suite
    and its fingerprint do not change, and their ids carry the ``devx_``
    prefix, which no suite id (``{split}_...``) can have.
    """
    extra: dict[int, list[RepoApiTask]] = {}
    for stage, family in enumerate(REPO_API_FAMILIES):
        tasks: list[RepoApiTask] = []
        for idx, spec in enumerate(_EXTRA_DEV_BY_STAGE.get(stage, [])):
            split = str(spec["split"])
            fn = str(spec["fn"])
            digest = hashlib.sha1(
                f"{split}:{family}:{idx}:{fn}".encode()
            ).hexdigest()[:8]
            tasks.append(
                RepoApiTask(
                    task_id=f"devx_{family}_{idx:03d}_{digest}",
                    family=family,
                    stage=int(stage),
                    split=split,
                    variant=int(spec["variant"]),
                    function_name=fn,
                    description=str(spec["description"]),
                    api_excerpt="",
                    buggy_code=str(spec["buggy"]),
                    reference_code=str(spec["reference"]),
                    visible_tests=str(spec.get("visible", "")),
                    hidden_tests=str(spec["hidden"]),
                )
            )
        extra[int(stage)] = tasks
    return extra


def with_api_context(task: RepoApiTask) -> RepoApiTask:
    """The task with its stage's full API source in the prompt (100% context).

    Held-out tasks carry no API source; this puts back exactly what
    ``scripts/repo_api_context_budget.py`` shows at fraction 1.0 (visible
    tests stay empty), so the frozen model reads the API instead of recalling it.
    """
    from dataclasses import replace

    return replace(task, api_excerpt=api_excerpt(int(task.stage)))


def tasks_for_stages(tasks: list[RepoApiTask], stages: list[int]) -> list[RepoApiTask]:
    wanted = {int(s) for s in stages}
    return [t for t in tasks if int(t.stage) in wanted]


def suite_fingerprint(suite: dict[str, list[RepoApiTask]]) -> dict[str, Any]:
    return {
        "n_train": len(suite["train"]),
        "n_dev": len(suite["dev"]),
        "n_probation": len(suite["probation"]),
        "n_locked": len(suite["locked"]),
        "stages": [
            {"stage": i, "family": fam, "api_source": "nme/idle_sleep.py",
             "api_sha256": _file_sha256("nme/idle_sleep.py")}
            for i, fam in enumerate(REPO_API_FAMILIES)
        ],
        "source_commit": SOURCE_COMMIT,
        "locked_hidden_checks": int(
            sum(len(hidden_test_names(t.hidden_tests)) for t in suite["locked"])
        ),
    }
