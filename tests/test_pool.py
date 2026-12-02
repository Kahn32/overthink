from overthink.distill.data import PoolItem, decontaminate, is_single_answer, ngrams, normalize_text
from overthink.eval.data import Problem

Q = "Let f be a function such that f of x equals three x plus seven for every real number x and find f of two"


def item(q, gold="13", i="a-0"):
    return PoolItem(i, q, gold, 2, "algebra")


def test_ngrams_count():
    assert len(ngrams(normalize_text(Q), 13)) == len(normalize_text(Q)) - 12


def test_exact_and_ngram_overlap_removed_and_clean_kept():
    ev = [Problem("e", "math500", Q, "13")]
    exact = item(Q, i="x")
    shifted = item("Please answer: " + Q + " Thanks.", i="y")
    clean = item("A totally different question about triangles and circles that shares no long phrase", i="z")
    kept, removed = decontaminate([exact, shifted, clean], ev)
    assert [k.id for k in kept] == ["z"]
    assert {r["id"]: r["reason"] for r in removed} == {"x": "exact", "y": "13gram"}


def test_short_overlap_below_13_is_kept():
    ev = [Problem("e", "math500", Q, "13")]
    kept, _ = decontaminate([item("Let f be a function such that f of x equals three")], ev)
    assert len(kept) == 1


def test_single_answer_filter():
    assert is_single_answer(item("Compute 2+3."))
    assert not is_single_answer(item("Prove that 2+3=5."))
    assert not is_single_answer(item("(a) Find x. (b) Find y."))
    assert not is_single_answer(item("Compute.", gold="x" * 80))
