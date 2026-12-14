from argparse import Namespace

import pytest

from evaluations.evaluate_policy_qa_extended import answer_digest, coverage, score, write_json


def test_coverage_distinguishes_partial_and_complete_evidence():
    first = {"source": "借用规则.md", "section": "第二条 借用条件"}
    second = {"source": "借用规则.md", "section": "第三条 借用期限"}
    expected = {(item["source"], item["section"]) for item in (first, second)}

    assert coverage(expected, [first]) == "partial"
    assert coverage(expected, [first, second]) == "complete"
    assert coverage(expected, []) == "miss"
    assert coverage(set(), [first]) is None


def test_score_rejects_review_of_different_answer(tmp_path):
    results = tmp_path / "results.json"
    reviews = tmp_path / "reviews.json"
    summary = tmp_path / "summary.json"
    write_json(results, {
        "case_count": 1,
        "cases": [{"id": "example", "answer": "本次实际回答"}],
    })
    write_json(reviews, {
        "example": {"answer_sha256": answer_digest("另一次回答")},
    })

    with pytest.raises(ValueError, match="不对应这次实际回答"):
        score(Namespace(results=results, reviews=reviews, output=summary))

    assert not summary.exists()
