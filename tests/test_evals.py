from evals.run_retrieval import first_hit, load_questions, mcnemar, summarize


def test_evidence_matches_across_line_breaks(chunks):
    assert first_hit(chunks, ["多头注意力 并行\n计算"]) == 2
    assert first_hit(chunks, ["不存在的内容"]) is None


def test_summary_and_paired_test():
    assert summarize([1, 4, None, 2]) == {"hit@1": 0.25, "hit@5": 0.75, "recall": 0.75, "mrr@5": 0.4375}
    assert summarize([12]) == {"hit@1": 0, "hit@5": 0, "recall": 1, "mrr@5": 0}
    assert mcnemar([1, 1, None, 2], [1, None, None, None]) == (2, 0, 0.5)


def test_questions_are_well_formed():
    questions = load_questions()
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(bool(q["evidence"]) == (q["type"] != "unanswerable") for q in questions)
