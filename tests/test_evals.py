import pytest

from evals.run_retrieval import found_ranks, is_hit, load_questions, mcnemar, summarize


def test_evidence_matches_across_line_breaks(chunks):
    assert found_ranks(chunks, [["多头注意力 并行\n计算"]]) == [2]
    assert found_ranks(chunks, [["不存在的内容", "学习率决定"], ["不存在的内容"]]) == [4, None]


def test_every_part_must_be_found():
    assert is_hit([1, 5])
    assert not is_hit([1, 6])
    assert not is_hit([1, None])
    assert summarize([[1], [1, 9], [None]]) == pytest.approx(
        {"hit@5": 1 / 3, "recall@5": 0.5, "candidates": 2 / 3}
    )


def test_paired_test():
    assert mcnemar([True, True, False, True], [True, False, False, False]) == (2, 0, 0.5)


@pytest.mark.parametrize("name", ["questions.jsonl", "questions_dev.jsonl"])
def test_questions_are_well_formed(name):
    questions = load_questions(name)
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(bool(q["evidence"]) == (q["type"] != "unanswerable") for q in questions)
    assert all(phrases and all(phrases) for q in questions for phrases in q["evidence"])
