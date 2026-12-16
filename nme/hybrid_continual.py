"""Continual multi-stage bug-fix suite and audited retention probes.

Bug-fix suite
-------------
Eight Python bug-fix families are grouped into four sequential stages (two
families per stage).  Each family has five independent bug sites; a task is
generated from a non-zero 5-bit bug mask, so tasks genuinely differ in the
repair they require instead of only in the function name.

Split assignment per family (disjoint bug masks):
  * train (stream):  masks 0b00001, 0b00010          (single bugs 0, 1)
  * dev:             masks 0b00100, 0b01000          (single bugs 2, 3)
  * probation:       masks 0b10000, 0b00011          (bug 4, bugs 0+1)
  * locked:          masks 0b00101, 0b01010,
                           0b10100, 0b01100          (four unseen two-bug combos)

Counts: 16 train/stream tasks (4 per stage), 16 dev, 16 probation, and 32
locked tasks (8 per stage) with 4+ hidden pytest checks each.  Function names
are split-unique (`family_split_idx`), and every task is verified with a real
pytest subprocess.

Retention audit
---------------
`make_capability_probe()` provides 48 never-trained multiple-choice items over
four general domains, scored by teacher-forced letter NLL.
`make_heldout_qa_probe()` is a disjoint 12-item open-ended style probe.
`make_retention_examples()` from `hybrid_bugfix` supplies the 12-item training
replay bank; it is reported separately from the audit probes.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass

from nme.hybrid_bugfix import BugFixTask

STAGE_SPECS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("stage_a_numeric_intervals", ("clamp_value", "merge_intervals")),
    ("stage_b_text_parsing", ("parse_duration", "rle_encode")),
    ("stage_c_sequences_words", ("rotate_list", "word_counts")),
    ("stage_d_expressions_nested", ("eval_rpn", "flatten_dict")),
)
CONTINUAL_FAMILIES: tuple[str, ...] = tuple(
    family for _, families in STAGE_SPECS for family in families
)
STAGE_OF_FAMILY: dict[str, int] = {
    family: stage_idx
    for stage_idx, (_, families) in enumerate(STAGE_SPECS)
    for family in families
}
SPLIT_MASKS: dict[str, tuple[int, ...]] = {
    "train": (0b00001, 0b00010),
    "dev": (0b00100, 0b01000),
    "probation": (0b10000, 0b00011),
    "locked": (0b00101, 0b01010, 0b10100, 0b01100),
}


def _bits(mask: int) -> tuple[bool, bool, bool, bool, bool]:
    return (
        bool(mask & 1),
        bool(mask & 2),
        bool(mask & 4),
        bool(mask & 8),
        bool(mask & 16),
    )


def _clamp_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    invalid_cond = "low >= high" if b4 else "low > high"
    invalid_block = (
        ""
        if b2
        else f'    if {invalid_cond}:\n        raise ValueError("low must be <= high")\n'
    )
    low_ret = "high" if b1 else "low"
    if b3:
        high_block = "    if value >= high:\n        return low"
    else:
        high_ret = "low" if b0 else "high"
        high_block = f"    if value > high:\n        return {high_ret}"
    buggy = f'''def {fn}(value, low, high):
{invalid_block}    if value < low:
        return {low_ret}
{high_block}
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

def test_inside():
    assert {fn}(5, 0, 10) == 5

def test_low():
    assert {fn}(-2, 0, 10) == 0

def test_high():
    assert {fn}(12, 0, 10) == 10

def test_high_boundary():
    assert {fn}(10, 0, 10) == 10

def test_invalid_range():
    with pytest.raises(ValueError):
        {fn}(1, 5, 2)

def test_equal_bounds():
    assert {fn}(4, 4, 4) == 4
'''
    hidden = f'''import pytest
from solution import {fn}

def test_high_out_of_range():
    assert {fn}(25, 0, 10) == 10

def test_negative_range():
    assert {fn}(-5, -3, 7) == -3

def test_point():
    assert {fn}(4, 4, 4) == 4

def test_invalid_range_negative():
    with pytest.raises(ValueError):
        {fn}(-1, 2, -2)

def test_low_boundary():
    assert {fn}(0, 0, 10) == 0
'''
    return buggy, reference, visible, hidden


def _merge_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    empty_guard = "" if b3 else "    if not intervals:\n        return []\n"
    order_expr = (
        "[tuple(p) for p in intervals]"
        if b2
        else "sorted((tuple(p) for p in intervals), key=lambda p: (p[0], p[1]))"
    )
    if b0:
        cond = "start < last_end"
    elif b4:
        cond = "start <= last_end + 1"
    else:
        cond = "start <= last_end"
    update = "(last_start, end)" if b1 else "(last_start, max(last_end, end))"
    buggy = f'''def {fn}(intervals):
{empty_guard}    ordered = {order_expr}
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if {cond}:
            merged[-1] = {update}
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

def test_nested_visible():
    assert {fn}([(1, 10), (2, 3)]) == [(1, 10)]

def test_adjacent_visible():
    assert {fn}([(1, 2), (2, 3)]) == [(1, 3)]

def test_empty_visible():
    assert {fn}([]) == []

def test_unsorted_visible():
    assert {fn}([(5, 6), (1, 2), (3, 4)]) == [(1, 2), (3, 4), (5, 6)]

def test_gap_visible():
    assert {fn}([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]
'''
    hidden = f'''from solution import {fn}

def test_nested_interval():
    assert {fn}([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]

def test_adjacent_chain():
    assert {fn}([(1, 2), (2, 3), (3, 4)]) == [(1, 4)]

def test_unsorted_overlap():
    assert {fn}([(4, 7), (1, 3), (2, 5)]) == [(1, 7)]

def test_does_not_mutate():
    data = [(3, 4), (1, 2)]
    {fn}(data)
    assert data == [(3, 4), (1, 2)]

def test_integer_gap_preserved():
    assert {fn}([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]

def test_empty_hidden():
    assert {fn}([]) == []

def test_one_step_gap_preserved():
    assert {fn}([(10, 11), (12, 13)]) == [(10, 11), (12, 13)]
'''
    return buggy, reference, visible, hidden


def _parse_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    hour_mult = 60 if b0 else 3600
    sec_mult = 10 if b3 else 1
    strip_line = "    text = text" if b4 else "    text = text.strip()"
    empty_block = (
        "    if not text:\n        return 0"
        if b2
        else '    if not text:\n        raise ValueError("empty duration")'
    )
    if b1:
        loop_body = (
            '    for match in re.finditer(r"(\\d+)([hms])", text):\n'
            f"        value = int(match.group(1))\n"
            f"        unit = match.group(2)\n"
            f'        total += value * {{"h": {hour_mult}, "m": 60, "s": {sec_mult}}}[unit]'
        )
        tail = "    return total"
    else:
        loop_body = (
            '    for match in re.finditer(r"(\\d+)([hms])", text):\n'
            '        if match.start() != pos:\n'
            '            raise ValueError("invalid duration")\n'
            "        value = int(match.group(1))\n"
            "        unit = match.group(2)\n"
            f'        total += value * {{"h": {hour_mult}, "m": 60, "s": {sec_mult}}}[unit]\n'
            "        pos = match.end()"
        )
        tail = (
            "    if pos != len(text) or pos == 0:\n"
            '        raise ValueError("invalid duration")\n'
            "    return total"
        )
    buggy = f'''import re

def {fn}(text):
{strip_line}
{empty_block}
    pos = 0
    total = 0
{loop_body}
{tail}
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
    visible = f'''import pytest
from solution import {fn}

def test_hours():
    assert {fn}("2h") == 7200

def test_minutes():
    assert {fn}("45m") == 2700

def test_seconds():
    assert {fn}("30s") == 30

def test_mixed():
    assert {fn}("1h2m3s") == 3723

def test_invalid_garbage():
    with pytest.raises(ValueError):
        {fn}("2 hours")

def test_invalid_empty():
    with pytest.raises(ValueError):
        {fn}("")

def test_spaces():
    assert {fn}(" 2m ") == 120
'''
    hidden = f'''import pytest
from solution import {fn}

def test_mixed_hidden():
    assert {fn}("3h5m7s") == 11107

def test_invalid_negative():
    with pytest.raises(ValueError):
        {fn}("-1h")

def test_invalid_empty_hidden():
    with pytest.raises(ValueError):
        {fn}("   ")

def test_zero_seconds():
    assert {fn}("0s") == 0

def test_spaces_hidden():
    assert {fn}("  10s  ") == 10
'''
    return buggy, reference, visible, hidden


def _rle_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    guard = "" if b2 else "    if not data:\n        return \"\"\n"
    lower = "    data = text.lower()" if b3 else "    data = text"
    count_init = 0 if b1 else 1
    iterable = "data" if b1 else "data[1:]"
    fmt = 'f"{prev}"' if b4 else 'f"{prev}{count}"'
    final_append = "" if b0 else f"    out.append({fmt})\n"
    inner_append = (
        '            out.append(f"{prev}" if count == 1 else f"{prev}{count}")\n'
        if b4
        else '            out.append(f"{prev}{count}")\n'
    )
    buggy = f'''def {fn}(text):
{guard}{lower}
    out = []
    prev = data[0]
    count = {count_init}
    for ch in {iterable}:
        if ch == prev:
            count += 1
        else:
{inner_append}            prev = ch
            count = 1
{final_append}    return "".join(out)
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

def test_single():
    assert {fn}("x") == "x1"

def test_capitals():
    assert {fn}("ZZa") == "Z2a1"

def test_two_runs():
    assert {fn}("aab") == "a2b1"
'''
    hidden = f'''from solution import {fn}

def test_mixed_hidden():
    assert {fn}("aabccccc") == "a2b1c5"

def test_all_distinct():
    assert {fn}("abc") == "a1b1c1"

def test_capitals_hidden():
    assert {fn}("AAbB") == "A2b1B1"

def test_empty_hidden():
    assert {fn}("") == ""

def test_single_hidden():
    assert {fn}("q") == "q1"
'''
    return buggy, reference, visible, hidden


def _rotate_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    empty_ret = "None" if b4 else "[]"
    modulo = "    kk = k" if b1 else "    kk = k % n"
    zero_ret = "[]" if b3 else "list(nums)"
    if b0:
        body = "    return nums[kk:] + nums[:kk]"
    elif b2:
        body = "    return nums[-kk:] + nums[:-kk]"
    else:
        body = "    return list(nums[-kk:]) + list(nums[:-kk])"
    buggy = f'''def {fn}(nums, k):
    n = len(nums)
    if n == 0:
        return {empty_ret}
{modulo}
    if kk == 0:
        return {zero_ret}
{body}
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

def test_rotate_one():
    assert {fn}([1, 2, 3, 4], 1) == [4, 1, 2, 3]

def test_large_k():
    assert {fn}([1, 2, 3], 5) == [2, 3, 1]

def test_tuple_input():
    assert {fn}((1, 2, 3), 1) == [3, 1, 2]

def test_zero_k():
    assert {fn}([1, 2], 0) == [1, 2]

def test_empty_input():
    assert {fn}([], 3) == []
'''
    hidden = f'''from solution import {fn}

def test_negative_k():
    assert {fn}([1, 2, 3, 4], -1) == [2, 3, 4, 1]

def test_zero_k_hidden():
    assert {fn}([7, 8], 0) == [7, 8]

def test_tuple_input_hidden():
    assert {fn}((1, 2, 3, 4), 2) == [3, 4, 1, 2]

def test_empty_input_hidden():
    assert {fn}((), 5) == []

def test_large_negative_k():
    assert {fn}([1, 2, 3], -4) == [2, 3, 1]
'''
    return buggy, reference, visible, hidden


def _word_counts_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    lowered = "text" if b2 else "text.lower()"
    if b0:
        words_expr = f"{lowered}.split()"
    elif b4:
        words_expr = f're.findall(r"[a-z]+", {lowered})'
    else:
        words_expr = f're.findall(r"[a-z0-9\']+", {lowered})'
    if b3:
        key = "lambda item: item[1]"
    elif b1:
        key = "lambda item: -item[1]"
    else:
        key = "lambda item: (-item[1], item[0])"
    buggy = f'''import re

def {fn}(text):
    counts = {{}}
    for word in {words_expr}:
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key={key})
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

def test_tie_visible():
    assert {fn}("b a") == [("a", 1), ("b", 1)]

def test_punctuation_case():
    assert {fn}("Hello, hello! world") == [("hello", 2), ("world", 1)]

def test_digits_visible():
    assert {fn}("v2 v2") == [("v2", 2)]

def test_empty_visible():
    assert {fn}("") == []
'''
    hidden = f'''from solution import {fn}

def test_ties_alphabetical_hidden():
    assert {fn}("b a c") == [("a", 1), ("b", 1), ("c", 1)]

def test_apostrophe():
    assert {fn}("don't don't stop") == [("don't", 2), ("stop", 1)]

def test_punctuation_hidden():
    assert {fn}("A-man, a man!") == [("a", 2), ("man", 2)]

def test_empty_hidden():
    assert {fn}("") == []

def test_counts_hidden():
    assert {fn}("x y x z x y") == [("x", 3), ("y", 2), ("z", 1)]
'''
    return buggy, reference, visible, hidden


def _rpn_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    guard = (
        ""
        if b2
        else '            if len(stack) < 2:\n                raise ValueError("invalid expression")\n'
    )
    if b0:
        pops = "            a = stack.pop()\n            b = stack.pop()\n"
    else:
        pops = "            b = stack.pop()\n            a = stack.pop()\n"
    zero_guard = (
        ""
        if b1
        else '                if b == 0:\n                    raise ValueError("division by zero")\n'
    )
    div_expr = "int(a // b)" if b3 else "int(a / b)"
    tail_check = (
        ""
        if b4
        else '    if len(stack) != 1:\n        raise ValueError("invalid expression")\n'
    )
    buggy = f'''def {fn}(tokens):
    stack = []
    for tok in tokens:
        if tok in ("+", "-", "*", "/"):
{guard}{pops}            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
{zero_guard}                stack.append({div_expr})
        else:
            stack.append(int(tok))
{tail_check}    return stack[-1]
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
    visible = f'''import pytest
from solution import {fn}

def test_add():
    assert {fn}("2 3 +".split()) == 5

def test_subtract_visible():
    assert {fn}("5 2 -".split()) == 3

def test_mul():
    assert {fn}("2 3 *".split()) == 6

def test_negative_division():
    assert {fn}("-7 2 /".split()) == -3

def test_division_by_zero():
    with pytest.raises(ValueError):
        {fn}("1 0 /".split())

def test_malformed_underflow():
    with pytest.raises(ValueError):
        {fn}("1 +".split())

def test_malformed_leftover():
    with pytest.raises(ValueError):
        {fn}("1 2".split())
'''
    hidden = f'''import pytest
from solution import {fn}

def test_subtract_order_hidden():
    assert {fn}("9 4 -".split()) == 5

def test_nested_expression():
    assert {fn}("2 3 4 * +".split()) == 14

def test_division_truncates():
    assert {fn}("7 2 /".split()) == 3

def test_division_by_zero_hidden():
    with pytest.raises(ValueError):
        {fn}("5 0 /".split())

def test_malformed_underflow_hidden():
    with pytest.raises(ValueError):
        {fn}("*".split())

def test_malformed_leftover_hidden():
    with pytest.raises(ValueError):
        {fn}("1 2 3 +".split())

def test_negative_division_hidden():
    assert {fn}("-9 2 /".split()) == -4
'''
    return buggy, reference, visible, hidden


def _flatten_family(fn: str, mask: int) -> tuple[str, str, str, str]:
    b0, b1, b2, b3, b4 = _bits(mask)
    sep = "-" if b4 else "."
    key_expr = "key" if b2 else "str(key)"
    if b1:
        name_expr = key_expr
    else:
        name_expr = f'f"{{prefix}}{sep}{{key}}" if prefix else {key_expr}'
    dict_cond = (
        "isinstance(value, dict) and bool(value)" if b3 else "isinstance(value, dict)"
    )
    if b0:
        nested = f'            for sub_key, sub_value in value.items():\n                out[f"{{name}}{sep}{{sub_key}}"] = sub_value'
    else:
        nested = f"            out.update({fn}(value, name))"
    buggy = f'''def {fn}(data, prefix=""):
    out = {{}}
    for key, value in data.items():
        name = {name_expr}
        if {dict_cond}:
{nested}
        else:
            out[name] = value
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

def test_flat_visible():
    assert {fn}({{"a": 1, "b": 2}}) == {{"a": 1, "b": 2}}

def test_three_levels_visible():
    assert {fn}({{"a": {{"b": {{"c": 3}}}}}}) == {{"a.b.c": 3}}

def test_prefix_visible():
    assert {fn}({{"x": 1}}, prefix="root") == {{"root.x": 1}}

def test_nonstring_key_visible():
    assert {fn}({{1: "a"}}) == {{"1": "a"}}

def test_empty_nested_visible():
    assert {fn}({{"a": {{}}}}) == {{}}

def test_nested_visible():
    assert {fn}({{"a": {{"b": 2}}}}) == {{"a.b": 2}}
'''
    hidden = f'''from solution import {fn}

def test_deep_hidden():
    assert {fn}({{"a": {{"b": {{"c": {{"d": 4}}}}}}}}) == {{"a.b.c.d": 4}}

def test_prefix_hidden():
    assert {fn}({{"a": {{"b": 1}}}}, prefix="p") == {{"p.a.b": 1}}

def test_empty_hidden():
    assert {fn}({{}}) == {{}}

def test_nonstring_nested():
    assert {fn}({{1: {{2: "x"}}}}) == {{"1.2": "x"}}

def test_nonstring_top_level():
    assert {fn}({{1: "a"}}) == {{"1": "a"}}

def test_empty_nested_hidden():
    assert {fn}({{"a": {{}}}}) == {{}}

def test_mixed_hidden():
    assert {fn}({{"a": 1, "b": {{"c": 2, "d": {{"e": 3}}}}}}) == {{
        "a": 1, "b.c": 2, "b.d.e": 3
    }}
'''
    return buggy, reference, visible, hidden


_FAMILY_BUILDERS = {
    "clamp_value": _clamp_family,
    "merge_intervals": _merge_family,
    "parse_duration": _parse_family,
    "rle_encode": _rle_family,
    "rotate_list": _rotate_family,
    "word_counts": _word_counts_family,
    "eval_rpn": _rpn_family,
    "flatten_dict": _flatten_family,
}


def make_continual_task(
    family: str, *, idx: int, split: str, variant_mask: int, stage: int
) -> BugFixTask:
    tag = f"{split}_{idx:03d}"
    fn = f"{family}_{tag}"
    buggy, reference, visible, hidden = _FAMILY_BUILDERS[family](fn, int(variant_mask))
    digest = hashlib.sha1(
        f"{split}:{family}:{idx}:{variant_mask}".encode()
    ).hexdigest()[:8]
    return BugFixTask(
        task_id=f"{split}_{family}_{idx:03d}_{digest}",
        family=family,
        function_name=fn,
        buggy_code=buggy,
        reference_code=reference,
        visible_tests=visible,
        hidden_tests=hidden,
        split=split,
        stage=int(stage),
        variant=int(variant_mask),
    )


def make_continual_bugfix_suite() -> dict[str, list[BugFixTask]]:
    """Return disjoint train/dev/probation/locked splits for the continual suite."""
    suites: dict[str, list[BugFixTask]] = {}
    for split, masks in SPLIT_MASKS.items():
        tasks: list[BugFixTask] = []
        for stage, (_, families) in enumerate(STAGE_SPECS):
            for family in families:
                for variant_idx, mask in enumerate(masks):
                    idx = len(tasks)
                    tasks.append(
                        make_continual_task(
                            family,
                            idx=idx,
                            split=split,
                            variant_mask=mask,
                            stage=stage,
                        )
                    )
        suites[split] = tasks
    return suites


def tasks_for_stages(
    tasks: list[BugFixTask], stages: set[int] | list[int] | tuple[int, ...]
) -> list[BugFixTask]:
    wanted = set(int(s) for s in stages)
    return [task for task in tasks if int(task.stage) in wanted]


def rename_function_in_code(code: str, old_name: str, new_name: str) -> str:
    """Rename a function definition and recursive references by identifier."""
    if old_name == new_name:
        return code
    tree = ast.parse(code)
    found = any(
        isinstance(node, ast.FunctionDef) and node.name == old_name
        for node in tree.body
    )
    if not found:
        return code
    return re.sub(rf"\b{re.escape(old_name)}\b", new_name, code)


# ---------------------------------------------------------------------------
# Capability retention probe (never used for training or replay)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CapabilityItem:
    item_id: str
    domain: str
    question: str
    options: tuple[str, str, str, str]
    answer_index: int


def _mc(
    item_id: str,
    domain: str,
    question: str,
    correct: str,
    distractors: tuple[str, str, str],
    answer_index: int = 0,
) -> CapabilityItem:
    opts = list(distractors)
    opts.insert(answer_index, correct)
    return CapabilityItem(item_id, domain, question, tuple(opts), answer_index)


def make_capability_probe() -> list[CapabilityItem]:
    """48 independent multiple-choice general Python/CS capability items.

    Correct answers are balanced across A/B/C/D (12 each overall and per
    domain) so a constant-letter policy scores 25%.
    """
    p = "python_semantics"
    a = "algorithms_data_structures"
    s = "stdlib_output"
    e = "software_engineering"
    raw = [
        ("py01", p, "What does `list(range(3))` evaluate to?", "[0, 1, 2]", ("[1, 2, 3]", "[0, 1, 2, 3]", "[3]")),
        ("py02", p, "Which statement about Python tuples is true?", "They can be dictionary keys when their elements are hashable", ("They are mutable", "They cannot be indexed", "They must contain only numbers")),
        ("py03", p, "What is the value of `bool([])` in Python?", "False", ("True", "None", "It raises TypeError")),
        ("py04", p, "In Python, what does `10 // 3` evaluate to?", "3", ("3.33", "4", "1")),
        ("py05", p, "What does `{1, 2, 2, 3}` evaluate to?", "{1, 2, 3}", ("{1, 2, 2, 3}", "[1, 2, 3]", "{3: 1}")),
        ("py06", p, "What is the result of `\"abc\"[::-1]`?", "\"cba\"", ("\"abc\"", "\"bac\"", "It raises IndexError")),
        ("py07", p, "Which Python keyword defines an anonymous function?", "lambda", ("def", "func", "anon")),
        ("py08", p, "What does `isinstance(True, int)` return in Python?", "True", ("False", "None", "It raises TypeError")),
        ("py09", p, "What does `dict.get(key, default)` return when key is absent?", "default", ("None always", "It raises KeyError", "key")),
        ("py10", p, "What is the output of `print(type(None).__name__)`?", "NoneType", ("None", "object", "null")),
        ("py11", p, "Which of these Python objects is immutable?", "tuple", ("list", "dict", "set")),
        ("py12", p, "What does `enumerate([\"a\", \"b\"])` produce?", "(0, 'a') then (1, 'b')", ("('a', 0) then ('b', 1)", "0 then 1", "'a0' then 'b1'")),
        ("al01", a, "What is the worst-case time complexity of binary search on a sorted array of n items?", "O(log n)", ("O(n)", "O(n log n)", "O(1)")),
        ("al02", a, "Which data structure is first-in, first-out (FIFO)?", "queue", ("stack", "heap", "binary search tree")),
        ("al03", a, "What is the average-case lookup time in a hash table with good hashing?", "O(1)", ("O(log n)", "O(n)", "O(n log n)")),
        ("al04", a, "Which sorting algorithm does Python's `list.sort()` use?", "Timsort", ("Quicksort", "Heapsort", "Selection sort")),
        ("al05", a, "Which data structure does breadth-first search (BFS) normally use?", "queue", ("stack", "priority queue only", "hash table only")),
        ("al06", a, "Depth-first search (DFS) can be implemented iteratively with which structure?", "stack", ("queue", "deque only as FIFO", "heap")),
        ("al07", a, "What is the worst-case search time in a balanced binary search tree with n nodes?", "O(log n)", ("O(1)", "O(n)", "O(n^2)")),
        ("al08", a, "Which sorting algorithm is NOT comparison-based?", "Radix sort", ("Merge sort", "Quicksort", "Heapsort")),
        ("al09", a, "Dijkstra's shortest-path algorithm can fail when a graph contains what?", "Negative edge weights", ("Positive edge weights", "Cycles with positive weights", "Directed edges")),
        ("al10", a, "What is the maximum number of nodes in a binary tree of height h (height counted in edges)?", "2^(h+1) - 1", ("2^h - 1", "2^h", "h^2")),
        ("al11", a, "What is the amortized cost of appending to a Python list?", "O(1)", ("O(n)", "O(log n)", "O(n log n)")),
        ("al12", a, "Topological sorting is defined for which kind of graph?", "Directed acyclic graph", ("Undirected tree", "Complete graph", "Bipartite cycle")),
        ("st01", s, "What is the result of `len(\"hello\")`?", "5", ("4", "6", "It raises TypeError")),
        ("st02", s, "On POSIX, what does `os.path.join(\"a\", \"b\")` return?", "\"a/b\"", ("\"ab\"", "\"a\\b\"", "\"b/a\"")),
        ("st03", s, "What is `json.loads('{\"a\": 1}')[\"a\"]`?", "1", ("\"a\"", "None", "It raises KeyError")),
        ("st04", s, "What does `re.findall(r\"\\d+\", \"a12b3\")` return?", "['12', '3']", ("['1', '2', '3']", "['a12b3']", "['12b3']")),
        ("st05", s, "What is `math.ceil(2.1)`?", "3", ("2", "2.1", "3.1")),
        ("st06", s, "What is `sorted([3, 1, 2], reverse=True)`?", "[3, 2, 1]", ("[1, 2, 3]", "[3, 1, 2]", "[2, 1, 3]")),
        ("st07", s, "What is `pathlib.Path(\"/tmp/a.txt\").suffix`?", "'.txt'", ("'/tmp/a.txt'", "'a.txt'", "'.a'")),
        ("st08", s, "What is `collections.Counter(\"aab\").most_common(1)`?", "[('a', 2)]", ("[('b', 1)]", "('a', 2)", "[('a', 1)]")),
        ("st09", s, "What does `\"a,b,c\".split(\",\")` return?", "['a', 'b', 'c']", ("'a b c'", "['a,b', 'c']", "('a', 'b', 'c')")),
        ("st10", s, "What does `itertools.chain([1, 2], [3])` yield?", "1, 2, 3", ("[1, 2], [3]", "1, 2, [3]", "3, 1, 2")),
        ("st11", s, "What is `int(\"0x10\", 16)`?", "16", ("10", "0", "It raises ValueError")),
        ("st12", s, "What is `functools.lru_cache` commonly used for?", "Memoizing function results", ("Encrypting function arguments", "Caching HTTP responses automatically", "Limiting recursion depth to 1")),
        ("se01", e, "What does HTTP status code 404 mean?", "Not Found", ("Unauthorized", "Internal Server Error", "Created")),
        ("se02", e, "Which Git command creates a new branch and switches to it?", "git switch -c feature", ("git merge feature", "git branch --delete feature", "git remote add feature")),
        ("se03", e, "Which SQL clause filters groups after aggregation?", "HAVING", ("WHERE", "ORDER BY", "LIMIT")),
        ("se04", e, "By default, what does `git diff` show?", "Unstaged changes between working tree and index", ("The full commit history", "Only untracked files", "Changes already committed")),
        ("se05", e, "What does HTTP status code 500 mean?", "Internal Server Error", ("Bad Request", "Not Modified", "Moved Permanently")),
        ("se06", e, "Which HTTP method is expected to be safe and idempotent for retrieval?", "GET", ("POST", "CONNECT", "PATCH")),
        ("se07", e, "What is the main purpose of a unit test?", "Verify the behavior of an isolated unit of code", ("Benchmark network throughput", "Replace all integration tests", "Document production outages")),
        ("se08", e, "Which SQL join returns all rows from the left table and matching rows from the right?", "LEFT JOIN", ("INNER JOIN", "RIGHT JOIN", "CROSS JOIN only")),
        ("se09", e, "Which of these is a symmetric-key encryption algorithm?", "AES", ("RSA", "ECDSA", "SHA-256")),
        ("se10", e, "What does CI stand for in software development?", "Continuous Integration", ("Code Inspection", "Central Interface", "Compiled Instruction")),
        ("se11", e, "In REST APIs, which status code means a resource was successfully created?", "201", ("200", "204", "301")),
        ("se12", e, "Which Git command records the currently staged changes as a new commit?", "git commit", ("git add", "git stash", "git fetch")),
    ]
    items: list[CapabilityItem] = []
    for idx, (item_id, domain, question, correct, distractors) in enumerate(raw):
        correct_pos = idx % 4
        opts = list(distractors)
        opts.insert(correct_pos, correct)
        items.append(
            CapabilityItem(
                item_id=item_id,
                domain=domain,
                question=question,
                options=tuple(opts),  # type: ignore[arg-type]
                answer_index=correct_pos,
            )
        )
    return items


def make_heldout_qa_probe() -> list[tuple[str, str]]:
    """12 short-answer general questions disjoint from the replay bank."""
    return [
        ("What does the Python `with` statement do?", "It uses a context manager to acquire and release resources, ensuring cleanup even if an exception occurs."),
        ("What does SQL `GROUP BY` do?", "It groups rows with equal values in the specified columns so aggregate functions can be computed per group."),
        ("What is HTTPS?", "HTTP sent over a TLS-encrypted connection."),
        ("Which Git command lists the commit history?", "`git log`"),
        ("What does `dict.setdefault(key, default)` return?", "The existing value if key is present; otherwise it inserts and returns default."),
        ("What is a race condition?", "A bug where the result depends on the unpredictable timing or interleaving of concurrent operations."),
        ("What does TCP provide that UDP does not?", "Reliable, ordered byte-stream delivery with flow and congestion control."),
        ("What is a foreign key in a relational database?", "A column or set of columns whose values must match a key in another table."),
        ("What is the purpose of a hash function?", "To map input data deterministically to a fixed-size value, commonly for lookup or integrity checks."),
        ("What does a Python `finally` block do?", "It runs after a try/except block regardless of whether an exception occurred or was handled."),
        ("What is the difference between `==` and `is` in Python?", "`==` compares value equality while `is` tests object identity."),
        ("What does it mean for an HTTP method to be idempotent?", "Making the same request multiple times has the same intended effect as making it once."),
    ]
