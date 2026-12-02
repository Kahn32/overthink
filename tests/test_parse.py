
from __future__ import annotations

import pytest

from overthink.eval.parse import (
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    is_equivalent,
    last_boxed,
    parse_ids,
    parse_text,
    score_parsed,
    split_think_ids,
)

BOX_CASES = [
    (r"so \boxed{5}.", "5"),
    (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
    (r"\boxed{\dfrac{3}{4}}", r"\dfrac{3}{4}"),
    (r"\boxed{ 7 }", "7"),
    (r"first \boxed{3} then \boxed{5}", "5"),
    (r"\boxed{\text{yes}}", r"\text{yes}"),
    (r"\boxed{(1, 2)}", "(1, 2)"),
    (r"\boxed{[1,2)}", "[1,2)"),
    (r"\boxed{\{1,2\}}", r"\{1,2\}"),
    (r"\boxed{x^{2}+\frac{a}{b}}", r"x^{2}+\frac{a}{b}"),
    (r"\boxed {5}", "5"),
    (r"no box here", None),
    (r"\boxed{5", None),
    (r"\boxed 5", None),
    (r"\boxed{}", ""),
    (r"\boxed{4} and a broken \boxed{{5}", "4"),
    ("", None),
]


@pytest.mark.parametrize(("text", "expected"), BOX_CASES)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected



def test_split_ids_closed():
    think, ans, closed = split_think_ids([THINK_OPEN_ID, 7, 8, THINK_CLOSE_ID, 9, 2])
    assert (think, ans, closed) == ([7, 8], [9, 2], True)


def test_split_ids_unclosed_drops_leading_open():
    assert split_think_ids([THINK_OPEN_ID, 7, 8]) == ([7, 8], [], False)


def test_split_ids_without_open_marker():
    assert split_think_ids([7, THINK_CLOSE_ID, 9]) == ([7], [9], True)


def test_split_ids_uses_first_close_only():
    _, ans, _ = split_think_ids([THINK_OPEN_ID, 1, THINK_CLOSE_ID, 2, THINK_CLOSE_ID, 3])
    assert ans == [2, THINK_CLOSE_ID, 3]


def test_split_ids_empty():
    assert split_think_ids([]) == ([], [], False)


def test_parse_ids_uses_box_after_close_only():
    vocab = {7: r"think \boxed{9}", 9: r"final \boxed{5}", 2: ""}
    p = parse_ids([34, 7, 35, 9, 2], lambda ids: "".join(vocab[i] for i in ids))
    assert p.closed and p.boxed == "5" and not p.boxed_in_think


def test_parse_ids_box_only_in_think_is_not_an_answer():
    vocab = {7: r"think \boxed{5}", 9: "the answer is five", 2: ""}
    p = parse_ids([34, 7, 35, 9, 2], lambda ids: "".join(vocab[i] for i in ids))
    assert p.boxed is None and p.boxed_in_think
    assert not score_parsed(p, "5")


def test_parse_ids_unclosed_has_no_answer_even_with_box():
    vocab = {7: r"working \boxed{5}"}
    p = parse_ids([34, 7], lambda ids: "".join(vocab[i] for i in ids))
    assert not p.closed and p.boxed is None
    assert not score_parsed(p, "5")



def test_parse_text_basic():
    p = parse_text(r"[THINK]hmm \boxed{1}[/THINK]The answer is \boxed{2}.</s>")
    assert p.closed and p.boxed == "2" and p.think == r"hmm \boxed{1}"


def test_parse_text_box_only_inside_think_counts_wrong():
    p = parse_text(r"[THINK]so \boxed{2}[/THINK]It is two.</s>")
    assert p.boxed is None and p.boxed_in_think and not score_parsed(p, "2")


def test_parse_text_missing_box_wrong():
    p = parse_text("[THINK]x[/THINK]Two.</s>")
    assert p.boxed is None and not score_parsed(p, "2")


def test_parse_text_unclosed():
    p = parse_text(r"[THINK]loop loop \boxed{2}")
    assert not p.closed and not score_parsed(p, "2")


def test_parse_text_multiple_boxes_last_wins():
    p = parse_text(r"[THINK]a[/THINK]first \boxed{1}, final \boxed{2}")
    assert p.boxed == "2" and score_parsed(p, "2") and not score_parsed(p, "1")



EQ_TRUE = [
    ("5", "5"),
    ("5", "5.0"),
    ("1000", "1,000"),
    (r"\frac{1}{2}", "0.5"),
    (r"\frac{3}{4}", r"\dfrac{3}{4}"),
    (r"\frac{1}{3}", r"\tfrac{1}{3}"),
    (r"\frac34", r"\frac{3}{4}"),
    ("[1,2)", "[1,2)"),
    ("[1, 2)", "[1,2)"),
    ("A", r"\text{(A)}"),
    ("5", r"5\text{ cm}"),
    ("5", "x=5"),
    (r"\sqrt{2}", r"\sqrt2"),
    (r"2\pi", r"2\pi"),
    ("12", "12.0"),
    ("-3", "-3"),
    ("-3", "-3.0"),
    (r"\frac{\sqrt{3}}{2}", r"\dfrac{\sqrt{3}}{2}"),
    (r"x^2+1", r"1+x^2"),
]
EQ_FALSE = [
    ("5", "6"),
    ("-3", "3"),
    (r"\frac{1}{2}", "0.51"),
    ("(1,2]", "[1,2)"),
    ("5", ""),
    ("5", None),
    (r"\sqrt{2}", r"\sqrt{3}"),
    ("24", "42"),
]


@pytest.mark.parametrize(("gold", "pred"), EQ_TRUE)
def test_equivalent(gold, pred):
    assert is_equivalent(pred, gold)


@pytest.mark.parametrize(("gold", "pred"), EQ_FALSE)
def test_not_equivalent(gold, pred):
    assert not is_equivalent(pred, gold)



def test_math_verify_exception_means_not_verified(monkeypatch):
    import math_verify

    monkeypatch.setattr(math_verify, "parse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert not is_equivalent("5", "6")
    assert is_equivalent("5", "5")


def test_normalized_string_fallback(monkeypatch):
    import overthink.eval.parse as p

    monkeypatch.setattr(p, "_math_verify", lambda *a, **k: False)
    assert is_equivalent(r"\text{Evelyn}", "evelyn")
    assert is_equivalent(r"\left(1,2\right)", "(1,2)")


def test_sympy_numeric_fallback(monkeypatch):
    import overthink.eval.parse as p

    monkeypatch.setattr(p, "_math_verify", lambda *a, **k: False)
    assert is_equivalent("2+3", "5")
    assert not is_equivalent("2+3", "6")
    assert not is_equivalent("x+1", "y")


def test_unparseable_does_not_raise(monkeypatch):
    import overthink.eval.parse as p

    monkeypatch.setattr(p, "_math_verify", lambda *a, **k: False)
    assert not is_equivalent("((", "1")


def test_no_think_mode_uses_whole_output_as_answer():
    vocab = {1: "Work: ", 2: r"so \boxed{7}", 3: ""}
    p = parse_ids([1, 2, 3], lambda ids: "".join(vocab[i] for i in ids), require_think=False)
    assert p.closed and p.boxed == "7" and score_parsed(p, "7")
