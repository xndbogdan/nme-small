"""Tests of the stage-C API module (nme/episode_records.py) and its excerpt."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import re

import pytest

import nme.episode_records as er
from nme.hybrid_repo_api import (
    _RECORDS_API_HEADER,
    _RECORDS_API_NAMES,
    REPO_ROOT,
    _extract_defs,
    api_excerpt,
)
from nme.idle_sleep import SleepEpisode, append_episode, make_patch_diff, read_episodes

SOURCE_PATH = "nme/episode_records.py"
PUBLIC_NAMES = ("EpisodeRecord", "load_records", "append_record", "new_record_id", "render_patch")
# Every name the refactor removed.  ``verified`` counts only as a member: the
# task descriptions use the word on purpose.
OLD_IDENTIFIER = re.compile(
    r"idle_sleep|SleepEpisode|read_episodes|append_episode|new_episode_id|make_patch_diff"
    r"|episode_id|\.verified\b|\bdef verified\b"
)


def _record(**kw) -> er.EpisodeRecord:
    base = dict(
        uid="r1", task_id="task", stage=2, prompt="P", completion="C", diff="", verifier_pass=True
    )
    return er.EpisodeRecord(**{**base, **kw})


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------
def test_records_round_trip_through_the_log(tmp_path) -> None:
    path = tmp_path / "sub" / "log.jsonl"
    assert er.load_records(path) == []
    first = er.append_record(path, _record(uid="a", metadata={"k": [1, 2]}, verifier_score=0.5))
    second = er.append_record(path, _record(uid="b", created_at=12.5, verifier_pass=False))
    assert first.created_at > 0 and second.created_at == 12.5
    assert er.load_records(path) == [first, second]
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["uid"] for r in raw] == ["a", "b"]
    assert all("episode_id" not in r for r in raw)
    # Malformed lines are skipped, or raised with strict.
    with path.open("a") as handle:
        handle.write('{"uid": "c"}\n\nnot json\n')
    assert er.load_records(path) == [first, second]
    with pytest.raises(KeyError):
        er.load_records(path, strict=True)


def test_append_refuses_incomplete_records(tmp_path) -> None:
    path = tmp_path / "log.jsonl"
    for bad, exc, message in (
        (_record(prompt=" "), ValueError, "record prompt and completion must be non-empty"),
        (_record(completion=""), ValueError, "record prompt and completion must be non-empty"),
        (_record(verifier_pass=1), TypeError, "record verifier_pass must be a bool"),
        (_record(uid=""), ValueError, "uid must be non-empty"),
    ):
        with pytest.raises(exc, match=message):
            er.append_record(path, bad)
    assert not path.exists()
    with pytest.raises(ValueError, match="JSON boolean"):
        er.EpisodeRecord.from_dict({**_record().to_dict(), "verifier_pass": 1})


def test_fields_mirror_the_old_class_and_the_old_members_are_gone() -> None:
    new = [(f.name, f.default) for f in dataclasses.fields(er.EpisodeRecord)]
    old = [(f.name, f.default) for f in dataclasses.fields(SleepEpisode)]
    assert len(new) == 13
    assert new == [("uid", d) if n == "episode_id" else (n, d) for n, d in old]
    record = _record()
    for name in ("verified", "episode_id"):
        assert not hasattr(record, name) and not hasattr(er.EpisodeRecord, name)
        assert name not in record.to_dict()
    assert er.new_record_id("t").startswith("t-") and er.new_record_id("t") != er.new_record_id("t")


def test_is_replayable_equals_the_old_verified_property() -> None:
    n_true = 0
    for passed in (True, False):
        for prompt in ("P", " \n"):
            for completion in ("C", ""):
                new = _record(prompt=prompt, completion=completion, verifier_pass=passed)
                payload = new.to_dict()
                payload["episode_id"] = payload.pop("uid")
                old = SleepEpisode.from_dict(payload)
                assert new.is_replayable is old.verified
                n_true += new.is_replayable
    assert n_true == 1


def test_render_patch_equals_make_patch_diff() -> None:
    for before, after in (("x = 0\n", "x = 1\n"), ("", "a\nb\n"), ("a\nb\nc", "a\nc"), ("s", "s")):
        assert er.render_patch(before, after) == make_patch_diff(before, after)
        assert er.render_patch(before, after, filename="f.py") == make_patch_diff(
            before, after, filename="f.py"
        )


def test_neither_reader_reads_the_other_log(tmp_path) -> None:
    new_log, old_log = tmp_path / "new.jsonl", tmp_path / "old.jsonl"
    er.append_record(new_log, _record())
    payload = _record().to_dict()
    payload["episode_id"] = payload.pop("uid")
    append_episode(old_log, SleepEpisode.from_dict(payload))
    assert read_episodes(new_log) == [] and er.load_records(old_log) == []


def test_module_is_standalone_and_names_nothing_old() -> None:
    source = (REPO_ROOT / SOURCE_PATH).read_text()
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imported.add(node.module)
    assert not {m for m in imported if m.split(".")[0] == "nme"}
    assert OLD_IDENTIFIER.findall(source) == []


# ---------------------------------------------------------------------------
# api_excerpt(2)
# ---------------------------------------------------------------------------
def test_stage_c_excerpt_is_pinned() -> None:
    """The stage-C prompts, the C cartridge and the C doc guard are built from
    this text.  Moved once, by the G0.3 docstring revision of 2026-12-21 (from
    47e53a64f17a...); section 15 allows no second one."""
    assert hashlib.sha256(api_excerpt(2).encode()).hexdigest() == (
        "f9deb17635b6518c92b5824a25cc616af5631f1a1fd7a793383cee8bae0b32e0"
    )


def test_stage_c_excerpt_is_self_contained_and_names_nothing_old(tmp_path) -> None:
    assert OLD_IDENTIFIER.findall(api_excerpt(2)) == []
    ns: dict = {}
    exec(compile(api_excerpt(2), "<excerpt2>", "exec"), ns)
    assert all(name in ns for name in PUBLIC_NAMES)
    path = tmp_path / "log.jsonl"
    record = ns["EpisodeRecord"](
        uid=ns["new_record_id"]("t"), task_id="t", stage=0, prompt="P", completion="C",
        diff=ns["render_patch"]("a\n", "b\n"), verifier_pass=True,
    )
    ns["append_record"](path, record)
    (loaded,) = ns["load_records"](path)
    assert loaded.is_replayable and loaded.uid == record.uid


# ---------------------------------------------------------------------------
# Scope of a docstring revision (Phase 0, G0.3)
# ---------------------------------------------------------------------------
# Baseline of the excerpt's definitions, taken when the excerpt was first
# pinned.  Do not move it with a revision: it is what a revision is checked
# against.  Every definition's docstring ...
BASELINE_DOCSTRINGS = {
    "_jsonable": None,
    "_append_jsonl": None,
    "EpisodeRecord": "One logged local-use record: prompt, diff and real verifier outcome.",
    "EpisodeRecord.is_replayable":
        "True when the verifier passed and prompt and completion are non-empty.",
    "EpisodeRecord.to_dict": None,
    "EpisodeRecord.from_dict": None,
    "render_patch": "Unified diff of a repair against the buggy source.",
    "append_record": "Validate and append one record to a JSONL log.",
    "new_record_id": None,
    "load_records": "Read all valid records; malformed lines are skipped by default.",
}
# ... and the sha256 of its source without docstrings and blank lines (methods
# counted apart from their class).
BASELINE_CODE_SHA256 = {
    "<module>": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "_jsonable": "f1aa2aeb3017c710aacdcd4860d62694d41cfd92ccb43b35eda22821a41df767",
    "_append_jsonl": "8fd0191f6fdf0e26a6e537572fad2bfa926a254b13ce57a6810e4fcbfaefdbe1",
    "EpisodeRecord": "223f0380678b7c4b47337e54d21f4714f5bca9a16f768e1898a767fa865685df",
    "EpisodeRecord.is_replayable": "36a0331b6f45512b9853f2761c2e7dad408ffd820df1376ad8c82cfb666d8032",
    "EpisodeRecord.to_dict": "4d66be408c8269fc6de5b15df5b974d0d5fec796fda5b430411b0ca6335215dd",
    "EpisodeRecord.from_dict": "fca52bd9c4d36b33796e159792331e714e517aff82e1d39df8230a8a399e3880",
    "render_patch": "e3099f8b508728e89166f986fcdb5421df3293c75f393a1a88bf19c4115755a3",
    "append_record": "bc08af43bbcfe6c2660f4bf24ddd26d4743003df44626725b813ee9df8d8d688",
    "new_record_id": "fc562eb45a03407b13bcd130e3380ffc3f49199d8a6dcc0ec001d54448387437",
    "load_records": "7bbc88a708308efbb02eb34c5bd21092337276a1cd6791fe5215e4ae86f40838",
}
# The places that describe the two renamed members, plus the import header
# (_RECORDS_API_HEADER, which is not a definition).
REVISABLE_DOCSTRINGS = {
    "EpisodeRecord",
    "EpisodeRecord.is_replayable",
    "EpisodeRecord.to_dict",
    "EpisodeRecord.from_dict",
    "new_record_id",
}


def _definitions(source: str) -> dict[str, tuple[str | None, str]]:
    """Each class / function of ``source``: its docstring and the sha256 of its
    own lines (decorators included) without the docstring and blank lines."""
    lines = source.splitlines()
    owner: list[str | None] = ["<module>"] * len(lines)
    docs: dict[str, str | None] = {}

    def visit(body, prefix: str) -> None:
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            name = prefix + node.name
            docs[name] = ast.get_docstring(node, clean=False)
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            owner[start - 1:node.end_lineno] = [name] * (node.end_lineno - start + 1)
            if docs[name] is not None:
                first = node.body[0]
                owner[first.lineno - 1:first.end_lineno] = [None] * (first.end_lineno - first.lineno + 1)
            if isinstance(node, ast.ClassDef):
                visit(node.body, name + ".")

    visit(ast.parse(source).body, "")
    code = {name: hashlib.sha256() for name in ("<module>", *docs)}
    for line, name in zip(lines, owner):
        if name is not None and line.strip():
            code[name].update(line.encode() + b"\n")
    return {name: (docs.get(name), h.hexdigest()) for name, h in code.items()}


def _out_of_scope(source: str) -> set[str]:
    """What a revised excerpt changed beyond the docstrings it may change."""
    found = _definitions(source)
    changed = set(found) ^ {"<module>", *BASELINE_DOCSTRINGS}
    for name in set(found) - changed:
        doc, code = found[name]
        if code != BASELINE_CODE_SHA256[name]:
            changed.add(f"{name} (code)")
        if doc != BASELINE_DOCSTRINGS.get(name) and name not in REVISABLE_DOCSTRINGS:
            changed.add(f"{name} (docstring)")
    return changed


def test_doc_revision_stays_in_the_pre_registered_scope() -> None:
    defs = _extract_defs(SOURCE_PATH, _RECORDS_API_NAMES)
    assert api_excerpt(2) == _RECORDS_API_HEADER + "\n" + defs
    assert _out_of_scope(defs) == set()


def test_doc_revision_scope_check_sees_every_other_change() -> None:
    defs = _extract_defs(SOURCE_PATH, _RECORDS_API_NAMES)

    def revised(old: str, new: str) -> str:
        assert defs.count(old) == 1, old
        return defs.replace(old, new)

    for old, new in (
        ('"""One logged local-use record: prompt', '"""One logged record (``uid`` is its id): prompt'),
        ('"""Whether this is a verified episode: the verifier passed and prompt and',
         '"""True when the verifier passed and prompt and'),
        ("    def to_dict(self) -> dict[str, Any]:\n",
         '    def to_dict(self) -> dict[str, Any]:\n        """JSON payload; the id is under "uid"."""\n'),
        ('Mapping[str, Any]) -> "EpisodeRecord":\n',
         'Mapping[str, Any]) -> "EpisodeRecord":\n        """Inverse of ``to_dict``."""\n'),
        ("def new_record_id(task_id: str) -> str:\n",
         'def new_record_id(task_id: str) -> str:\n    """A new ``uid``."""\n'),
    ):
        assert _out_of_scope(revised(old, new)) == set(), new
    for old, new, want in (
        ('"""Unified diff of a repair', '"""Diff of a repair', {"render_patch (docstring)"}),
        ('    """Validate and append one record to a JSONL log."""\n', "", {"append_record (docstring)"}),
        ("def _jsonable(value: Any) -> Any:\n",
         'def _jsonable(value: Any) -> Any:\n    """JSON types."""\n', {"_jsonable (docstring)"}),
        ("self.verifier_pass is True", "bool(self.verifier_pass)",
         {"EpisodeRecord.is_replayable (code)"}),
        ("    uid: str\n", "    uid: str  # the record's id\n", {"EpisodeRecord (code)"}),
        ("def new_record_id(task_id: str)", "def new_record_id(task: str)", {"new_record_id (code)"}),
        ("uid must be non-empty", "uid is empty", {"append_record (code)"}),
        ("def render_patch(", "def patch(", {"render_patch", "patch"}),
    ):
        assert _out_of_scope(revised(old, new)) == want, new
