
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

THINK_OPEN_ID = 34
THINK_CLOSE_ID = 35
THINK_CLOSE_TEXT = "[/THINK]"
THINK_OPEN_TEXT = "[THINK]"


@dataclass(frozen=True)
class Parsed:
    closed: bool
    think: str
    answer_region: str
    boxed: str | None
    boxed_in_think: bool


def last_boxed(text: str) -> str | None:
    best: str | None = None
    for m in re.finditer(r"\\boxed\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            c = text[i]
            if c == "\\":
                i += 2
                continue
            depth += c == "{"
            depth -= c == "}"
            i += 1
        if depth == 0:
            best = text[m.end() : i - 1].strip()
    return best


def split_think_ids(ids: Sequence[int]) -> tuple[list[int], list[int], bool]:
    ids = list(ids)
    try:
        close = ids.index(THINK_CLOSE_ID)
    except ValueError:
        start = 1 if ids and ids[0] == THINK_OPEN_ID else 0
        return ids[start:], [], False
    start = ids.index(THINK_OPEN_ID) + 1 if THINK_OPEN_ID in ids[:close] else 0
    return ids[start:close], ids[close + 1 :], True


def parse_ids(ids: Sequence[int], decode: Callable[[list[int]], str], require_think: bool = True) -> Parsed:
    if not require_think:
        text = decode(list(ids))
        return Parsed(True, "", text, last_boxed(text), False)
    think_ids, answer_ids, closed = split_think_ids(ids)
    think, answer = decode(think_ids), decode(answer_ids)
    return Parsed(closed, think, answer, last_boxed(answer) if closed else None,
                  closed and last_boxed(answer) is None and last_boxed(think) is not None)


def parse_text(text: str) -> Parsed:
    if THINK_CLOSE_TEXT not in text:
        return Parsed(False, text.removeprefix(THINK_OPEN_TEXT), "", None, False)
    think, answer = text.split(THINK_CLOSE_TEXT, 1)
    answer = answer.replace("</s>", "")
    return Parsed(True, think.removeprefix(THINK_OPEN_TEXT), answer, last_boxed(answer),
                  last_boxed(answer) is None and last_boxed(think) is not None)


_STRIP = [(r"\\left|\\right", ""), (r"\\!|\\,|\;|\\ ", ""), (r"\\dfrac|\\tfrac", r"\\frac"),
          (r"\^\{\\circ\}|\^\\circ", ""), (r"\s+", "")]


def _normalize(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    for pat, rep in _STRIP:
        s = re.sub(pat, rep, s)
    return s.rstrip(".").lower()


def _math_verify(pred: str, gold: str) -> bool:
    try:
        from math_verify import parse, verify

        g, p = parse(f"${gold}$"), parse(f"${pred}$")
        return bool(g and p and verify(g, p))
    except Exception:
        return False


def is_equivalent(pred: str | None, gold: str) -> bool:
    if pred is None or not pred.strip():
        return False
    if _math_verify(pred, gold):
        return True
    if _normalize(pred) == _normalize(gold):
        return True
    try:
        import sympy

        a, b = sympy.sympify(_normalize(pred)), sympy.sympify(_normalize(gold))
        return bool(a.is_number and b.is_number and sympy.simplify(a - b) == 0)
    except Exception:
        return False


def score_parsed(parsed: Parsed, gold: str) -> bool:
    return parsed.closed and is_equivalent(parsed.boxed, gold)
