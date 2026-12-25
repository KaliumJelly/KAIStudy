from evals.run_retrieval import compare, load_questions, score, summarize


def test_chunk_and_file_hits_are_counted_separately(chunks):
    target, neighbour, other = chunks[1], chunks[0], chunks[3]
    assert score([other, neighbour, target], [target]) == {"chunk": 3, "file": 2}
    assert score([other], [target]) == {"chunk": None, "file": None}


def test_summary():
    result = summarize([1, 4, None, 2])
    assert (result["hit@1"], result["hit@3"], result["hit@5"]) == (0.25, 0.5, 0.75)
    assert result["mrr@10"] == 0.4375


def test_compare_counts_only_disagreements():
    assert compare([1, 1, None, 2], [1, None, None, None], 5) == {"wins": 2, "losses": 0, "p": 0.5}


def test_question_set_is_complete():
    questions = load_questions()
    assert len(questions) == 200
    assert all(q["question"] and q["references"] for q in questions)
