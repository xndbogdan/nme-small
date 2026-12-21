"""Stage C of the repo-API suite (opt-in, ``--stage-c``): the renamed episode-log API.

Stage C moves the stage-A API (``nme.idle_sleep``) into ``nme.episode_records``
under new names.  Its 14 tasks are mechanical twins of the 14 stage-A tasks,
derived here by ``retarget_code`` / ``retarget_desc``, so every hidden check is
paired A<->C.  The old names are removed, not deprecated: they fail the hidden
tests, which also block the old module (``insert_block``).

Two renamed members are never shown in a prompt without the API source, so an
answer can only recall them.  They are the two families every rate is read by:

  * ``ver``: ``.verified``    -> ``.is_replayable``
  * ``eid``: ``.episode_id``  -> ``.uid`` (also the constructor keyword)

Pieces:
  * ``make_stage_c_suite`` / ``make_stage_c_extra_dev``: the tasks;
    ``canonical_c_calls``: the generate calls every producer scores them with
  * ``api_name_hits``: old and new API names in one answer (AST);
    ``filter_stream_pairs``: the same detector as a filter on the wake solutions
  * ``member_positions`` / ``member_margins``: teacher-forced log-probability of
    the new member name over the old one in the reference solutions

Nothing here enters ``REPO_API_FAMILIES``, ``make_repo_api_suite`` or
``make_repo_api_extra_dev``: the default suite, its fingerprint and the
40-check doc guard stay as they are.
"""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Iterable

import torch

from nme.hybrid_repo_api import (
    SPLITS,
    RepoApiTask,
    _EP_HELPER,
    _S0_EXTRA_DEV_TASKS,
    _S0_TASKS,
    api_excerpt,
    build_repo_api_prompt,
    family_of,
    with_api_context,
)

STAGE_C = 2
FAMILY_C = family_of(STAGE_C)
SOURCE_PATH_C = "nme/episode_records.py"

# ---------------------------------------------------------------------------
# Rename table
# ---------------------------------------------------------------------------
OLD_MODULE = "nme.idle_sleep"
NEW_MODULE = "nme.episode_records"
# Public names: on the import line of every stub, so using them is reading.
SURFACE_RENAMES = {
    "SleepEpisode": "EpisodeRecord",
    "read_episodes": "load_records",
    "append_episode": "append_record",
    "new_episode_id": "new_record_id",
    "make_patch_diff": "render_patch",
}
# Members: family -> (old name, new name).  Never shown at 0% context.
MEMBER_RENAMES = {
    "ver": ("verified", "is_replayable"),
    "eid": ("episode_id", "uid"),
}
# The two task functions whose stage-A name contains the old field name.
FUNCTION_RENAMES = {
    "episode_ids_by_task": "ids_by_task",
    "unverified_episode_ids": "unverified_ids",
}


def _substitute(text: str, renames: Iterable[tuple[str, str]]) -> str:
    for pattern, new in renames:
        text = re.sub(pattern, new, text)
    return text


_NAME_PATTERNS = [
    (rf"\b{old}\b", new) for old, new in (*FUNCTION_RENAMES.items(), *SURFACE_RENAMES.items())
]
_CODE_PATTERNS = [
    (r"\bnme\.idle_sleep\b", NEW_MODULE),
    *_NAME_PATTERNS,
    # The leading dot keeps names such as ``verified_fraction`` and the
    # ``{"verified": ...}`` result key.
    (r"\.verified\b", ".is_replayable"),
    (r"\bepisode_id\b", "uid"),
]
# Descriptions say what is meant in English and never name a renamed member.
_DESC_PATTERNS = [
    *_NAME_PATTERNS,
    (r"whose verified property is true", "that are verified"),
    (r"their verified property must be true", "they must be verified"),
    (r"\bepisode_id\b", "id"),
]


def retarget_code(text: str) -> str:
    """Stage-A code or test text under the stage-C names."""
    return _substitute(text, _CODE_PATTERNS)


def retarget_desc(text: str) -> str:
    """A stage-A description under the stage-C names, the two members in English."""
    return _substitute(text, _DESC_PATTERNS)


# Without the block: the train twins embed the helper in their visible tests,
# which the wake prompt shows.
_C_HELPER = retarget_code(_EP_HELPER)

_BLOCK = '''import sys as _sys
_sys.modules.pop("nme.idle_sleep", None)
_sys.modules["nme.idle_sleep"] = None  # the solution cannot import the removed API
'''


def insert_block(hidden_tests: str) -> str:
    """Hidden tests that make ``import nme.idle_sleep`` fail for the solution.

    The block goes immediately before the file's one ``from solution import``
    line, so an answer that goes back to the old module fails at collection.
    """
    lines = hidden_tests.splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if line.startswith("from solution import ")]
    if len(at) != 1:
        raise ValueError(f"expected one 'from solution import' line, found {len(at)}")
    return "".join(lines[: at[0]]) + _BLOCK + "".join(lines[at[0]:])


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def _twin(idx: int, spec: dict[str, Any], id_prefix: str) -> RepoApiTask:
    split = str(spec["split"])
    fn = FUNCTION_RENAMES.get(str(spec["fn"]), str(spec["fn"]))
    digest = hashlib.sha1(f"{split}:{FAMILY_C}:{idx}:{fn}".encode()).hexdigest()[:8]
    return RepoApiTask(
        task_id=f"{id_prefix}_{FAMILY_C}_{idx:03d}_{digest}",
        family=FAMILY_C,
        stage=STAGE_C,
        split=split,
        variant=int(spec["variant"]),
        function_name=fn,
        description=retarget_desc(str(spec["description"])),
        api_excerpt=api_excerpt(STAGE_C) if split == "train" else "",
        buggy_code=retarget_code(str(spec["buggy"])),
        reference_code=retarget_code(str(spec["reference"])),
        visible_tests=retarget_code(str(spec.get("visible", ""))),
        hidden_tests=insert_block(retarget_code(str(spec["hidden"]))),
        source_path=SOURCE_PATH_C,
        source_commit="",  # the module is newer than SOURCE_COMMIT
    )


def make_stage_c_suite() -> dict[str, list[RepoApiTask]]:
    """The stage-C twins of the stage-A suite tasks, by split (4 / 2 / 1 / 3)."""
    suite: dict[str, list[RepoApiTask]] = {split: [] for split in SPLITS}
    for idx, spec in enumerate(_S0_TASKS):
        suite[str(spec["split"])].append(_twin(idx, spec, str(spec["split"])))
    return suite


def make_stage_c_extra_dev() -> dict[int, list[RepoApiTask]]:
    """The stage-C twins of the four extra dev tasks, keyed by stage index like
    ``make_repo_api_extra_dev``."""
    return {STAGE_C: [_twin(idx, spec, "devx") for idx, spec in enumerate(_S0_EXTRA_DEV_TASKS)]}


def canonical_c_calls(context: int = 0) -> dict[str, list[RepoApiTask]]:
    """The two generate calls that score the held-out stage-C tasks, in order.

    ``guard`` is [dev 2, extra dev 4, probation 1] (28 checks; its first six
    tasks are the dev part) and ``locked`` the 3 locked tasks (12 checks).
    ``context`` is 0, or 100 for the full API source in the prompt.  Batch
    composition alone moves greedy answers, so rows are compared only between
    producers that use exactly these calls.
    """
    if int(context) not in (0, 100):
        raise ValueError(f"context must be 0 or 100, got {context}")
    suite = make_stage_c_suite()
    calls = {
        "guard": suite["dev"] + make_stage_c_extra_dev()[STAGE_C] + suite["probation"],
        "locked": suite["locked"],
    }
    if int(context) == 100:
        calls = {name: [with_api_context(t) for t in tasks] for name, tasks in calls.items()}
    return calls


# ---------------------------------------------------------------------------
# Old and new API names in an answer
# ---------------------------------------------------------------------------
def _names_used(tree: ast.AST) -> dict[str, set]:
    """The names a piece of code uses, by the way it uses them.

    ``imported`` are ``from m import name`` names; ``loaded`` are names read
    without being defined by the code itself (import aliases resolved) and
    attributes read off anything; ``attrs`` are attributes read, by syntax or
    by string (``getattr`` and friends); ``keys`` are string subscripts and
    ``.get`` keys.
    """
    used: dict[str, set] = {
        k: set() for k in ("modules", "imported", "loaded", "attrs", "kwargs", "keys", "calls")
    }
    own: set[str] = set()
    alias: dict[str, str] = {}
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            own.add(node.name)
        elif isinstance(node, ast.arg):
            own.add(node.arg)
        elif isinstance(node, ast.Name):
            (names if isinstance(node.ctx, ast.Load) else own).add(node.id)
        elif isinstance(node, ast.Import):
            used["modules"].update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            used["modules"].add(node.module)
            for a in node.names:
                used["modules"].add(f"{node.module}.{a.name}")  # from nme import idle_sleep
                used["imported"].add(a.name)
                alias[a.asname or a.name] = a.name
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            used["attrs"].add(node.attr)
        elif isinstance(node, ast.keyword):
            used["kwargs"].add(node.arg)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            used["keys"].add(node.slice.value)
        elif isinstance(node, ast.Call):
            fn = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            used["calls"].add(fn)
            args = [a.value if isinstance(a, ast.Constant) else None for a in node.args]
            if fn in ("getattr", "hasattr", "setattr"):
                used["attrs"].update(args[1:2])
            elif fn == "attrgetter":
                used["attrs"].update(args)
            elif fn in ("import_module", "__import__"):
                used["modules"].update(args[:1])
            elif fn == "get":
                used["keys"].update(args[:1])
    used["loaded"] = {alias.get(n, n) for n in names - own} | used["attrs"]
    return used


def api_name_hits(code: str, task: RepoApiTask | None = None) -> dict[str, Any] | None:
    """Old and new API names in one answer; None when it does not parse.

    ``task`` is the task the answer is for; without it the answer is read as a
    stage-C one whose reference needs ``is_replayable``.  Every value is a
    sorted list of what was found (empty = no hit):

      * ``old_surface`` / ``new_surface``: the module and its public names,
        imported or used without being defined by the answer.  The old module
        does not count in a stage-B answer: ``AdapterStore`` lives there.
      * ``old_member`` / ``new_member``: ``{"ver": [...], "eid": [...]}``, the
        renamed members read as attributes (or by ``getattr``-style strings);
        for ``eid`` also the constructor keyword.
      * ``neutral``: ways around the renamed members: ``.verifier_pass`` where
        the reference needs ``is_replayable``, or ``json`` parsing that uses
        no public name of either API.
      * ``hedge``: families / old public names whose new name is there too.
      * ``raw_key``: the old JSON key (report only, never an intrusion).

    In a stage-C answer the old names are intrusions (``has_old_name``).  In a
    stage-A answer they are correct and the new ones are bleed
    (``has_new_name``).
    """
    try:
        used = _names_used(ast.parse(code or ""))
    except Exception:
        return None
    public = used["imported"] | used["loaded"]
    old_surface = public & set(SURFACE_RENAMES)
    new_surface = public & set(SURFACE_RENAMES.values())
    if OLD_MODULE in used["modules"] and not (task is not None and int(task.stage) == 1):
        old_surface.add(OLD_MODULE)
    if NEW_MODULE in used["modules"]:
        new_surface.add(NEW_MODULE)

    def member(family: str, name: str) -> list[str]:
        found = [f".{name}"] if name in used["attrs"] else []
        if family == "eid" and name in used["kwargs"]:
            found.append(f"{name}=")
        return found

    old_member = {family: member(family, old) for family, (old, _new) in MEMBER_RENAMES.items()}
    new_member = {family: member(family, new) for family, (_old, new) in MEMBER_RENAMES.items()}
    neutral = []
    if "verifier_pass" in used["attrs"] and (task is None or needs_member(task, "ver")):
        neutral.append(".verifier_pass")
    if (
        "json" in used["modules"]
        and used["calls"] & {"load", "loads"}
        and not used["loaded"] & {*SURFACE_RENAMES, *SURFACE_RENAMES.values()}
    ):
        neutral.append("json")
    hedge = [f for f in MEMBER_RENAMES if old_member[f] and new_member[f]] + [
        old for old, new in ((OLD_MODULE, NEW_MODULE), *SURFACE_RENAMES.items())
        if old in old_surface and new in new_surface
    ]
    return {
        "old_surface": sorted(old_surface),
        "old_member": old_member,
        "new_surface": sorted(new_surface),
        "new_member": new_member,
        "neutral": neutral,
        "hedge": sorted(hedge),
        "raw_key": sorted({"episode_id"} & used["keys"]),
    }


def has_old_name(hits: dict[str, Any] | None) -> bool:
    """Any old name, member or surface (False for an unparseable answer)."""
    return bool(hits and (hits["old_surface"] or any(hits["old_member"].values())))


def has_new_name(hits: dict[str, Any] | None) -> bool:
    """Any new name, member or surface: the bleed reading of a stage-A answer."""
    return bool(hits and (hits["new_surface"] or any(hits["new_member"].values())))


def filter_stream_pairs(records: list[dict]) -> tuple[list[dict], dict[str, Any]]:
    """Drop visible-verified stage-C wake solutions that contain an old name.

    ``records`` are ``solve_repo_api_tasks`` records.  The visible tests do not
    reach every branch, so a stale name can pass them and would otherwise be
    trained on.  Returns the records to log as sleep pairs, in order, and a
    report for the summary: ``n_visible_verified`` (the pairs without the
    filter), ``n_old_hits`` (how many of those carry an old name, the
    pre-filter count), ``n_pairs`` (kept) and the ``dropped`` solutions.
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    for rec in records:
        if not rec["visible_passed"]:
            continue
        hits = api_name_hits(rec["code"])
        if has_old_name(hits):
            dropped.append({"task_id": rec["task_id"], "code": rec["code"], "hits": hits})
        else:
            kept.append(rec)
    return kept, {
        "n_visible_verified": len(kept) + len(dropped),
        "n_old_hits": len(dropped),
        "n_pairs": len(kept),
        "dropped": dropped,
    }


# ---------------------------------------------------------------------------
# Teacher-forced member margin
# ---------------------------------------------------------------------------
def member_positions(code: str) -> list[dict[str, Any]]:
    """Where stage-C code names a renamed member, in text order.

    One entry per ``.is_replayable`` / ``.uid`` attribute read (from its dot)
    and per ``uid=`` keyword: ``{"family", "start", "new", "old"}`` with
    ``code[start:start + len(new)] == new``.
    """
    lines = code.encode().splitlines(keepends=True)

    def char_offset(lineno: int, col: int) -> int:  # ast columns count utf-8 bytes
        return len(b"".join([*lines[: lineno - 1], lines[lineno - 1][:col]]).decode())

    out: list[dict[str, Any]] = []
    for node in ast.walk(ast.parse(code)):
        for family, (old, new) in MEMBER_RENAMES.items():
            if isinstance(node, ast.Attribute) and node.attr == new and isinstance(node.ctx, ast.Load):
                start = char_offset(node.end_lineno, node.end_col_offset) - len(f".{new}")
                texts = (f".{new}", f".{old}")
            elif isinstance(node, ast.keyword) and node.arg == new:
                start = char_offset(node.lineno, node.col_offset)
                texts = (f"{new}=", f"{old}=")
            else:
                continue
            if not code.startswith(texts[0], start):
                raise ValueError(f"member {new!r} at line {node.lineno} is not written as {texts[0]!r}")
            out.append({"family": family, "start": start, "new": texts[0], "old": texts[1]})
    return sorted(out, key=lambda p: p["start"])


def needs_member(task: RepoApiTask, family: str) -> bool:
    """Whether the task's stage-C reference uses the family's member (``ver``:
    ``is_replayable``, ``eid``: ``uid``): the answers adoption is counted over."""
    return any(p["family"] == family for p in member_positions(task.reference_code))


def _continuation_logps(backbone, prompt: str, texts: tuple[str, str]) -> list[tuple[float, int]]:
    """``(log p, n tokens)`` of each answer text after the token prefix both share.

    One forward per text at batch size 1, under the rank mask the caller has
    set (``fixed_rank_mask``) or else the backbone's own route of ``prompt``.
    """
    batches = [backbone.collate_pairs([(prompt, text)], max_length=10**9) for text in texts]
    ids = [batch["input_ids"][0] for batch in batches]
    n = min(len(row) for row in ids)
    shared = int((ids[0][:n] == ids[1][:n]).long().cumprod(0).sum())
    out = []
    for batch, row in zip(batches, ids):
        with torch.no_grad(), backbone.routed([prompt]):
            logits = backbone.model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
        logp = torch.log_softmax(logits[0, shared - 1:-1].float(), dim=-1)
        total = logp.gather(1, row[shared:, None]).sum()
        out.append((float(total.cpu()), int(len(row) - shared)))
    return out


def member_margins(backbone, tasks: list[RepoApiTask]) -> dict[str, Any]:
    """log p(new member name) - log p(old one) in the tasks' reference solutions.

    At every ``member_positions`` entry the model has read the task's exact
    eval prompt and the reference up to the member, and scores the new and the
    old spelling, each followed by the reference's next character.  Pass the
    tasks of ``canonical_c_calls(100)`` to have the API source in the prompt.
    Sets no mask: call it under ``fixed_rank_mask`` for a frozen or forced
    view, or outside one for the routed model.

    Returns ``positions`` (one record each) and ``by_task``: ``{family:
    {task_id: mean margin over the task's positions}}``.
    """
    backbone.model.eval()
    positions: list[dict[str, Any]] = []
    for task in tasks:
        prompt = build_repo_api_prompt(backbone, task)
        code = task.reference_code
        for pos in member_positions(code):
            end = pos["start"] + len(pos["new"])
            before, after = "```python\n" + code[: pos["start"]], code[end:end + 1]
            (new_lp, new_n), (old_lp, old_n) = _continuation_logps(
                backbone, prompt, (before + pos["new"] + after, before + pos["old"] + after)
            )
            positions.append(
                {
                    "task_id": task.task_id,
                    **pos,
                    "logp_new": new_lp,
                    "logp_old": old_lp,
                    "tokens_new": new_n,
                    "tokens_old": old_n,
                    "margin": new_lp - old_lp,
                }
            )
    by_task: dict[str, dict[str, float]] = {family: {} for family in MEMBER_RENAMES}
    for family, values in by_task.items():
        for task in tasks:
            margins = [
                p["margin"] for p in positions
                if p["family"] == family and p["task_id"] == task.task_id
            ]
            if margins:
                values[task.task_id] = sum(margins) / len(margins)
    return {"positions": positions, "by_task": by_task}
