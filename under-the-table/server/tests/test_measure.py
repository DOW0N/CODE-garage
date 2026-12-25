import json

import pytest

from tools.measure import accuracy, measure, regressions


class FakeMatcher:
    def __init__(self, answers):
        self.answers = answers

    def lookup(self, question):
        from engine.matcher import Match
        answer = self.answers.get(question)
        return Match("high", 1.0, {"q": question, "answer": answer}) if answer else Match("mid", 0.9)

    def similar(self, question):
        return []


TESTS = [{"question": q, "expected": "네"} for q in ("문이 열렸나요?", "창이 열렸나요?", "불이 켜졌나요?")]


def test_counts_the_three_outcomes():
    matcher = FakeMatcher({"문이 열렸나요?": "네", "창이 열렸나요?": "아니오"})
    result = measure({"judge_tests": TESTS}, "dict", matcher=matcher)
    assert (result["match"], result["unresolved"], len(result["mismatch"])) == (1, 1, 1)
    assert result["mismatch"][0]["question"] == "창이 열렸나요?"
    assert accuracy(result) == 0.5


def test_llm_route(setup):
    game, llm, _ = setup()
    llm.reply = {"answer": "네", "fact_ids": [], "claims": 1}
    assert measure({"judge_tests": TESTS}, "llm", FakeMatcher({}), llm)["match"] == 3
    llm.fail = True
    result = measure({"judge_tests": TESTS}, "llm", FakeMatcher({}), llm)
    assert result["unresolved"] == 3 and accuracy(result) is None


@pytest.mark.parametrize("old,new,bad", [
    ({"match": 9, "mismatch": 1, "unresolved": 0}, {"match": 8, "mismatch": 2, "unresolved": 0}, True),
    ({"match": 9, "mismatch": 0, "unresolved": 1}, {"match": 9, "mismatch": 0, "unresolved": 1}, False),
    ({"match": 9, "mismatch": 0, "unresolved": 1}, {"match": 1, "mismatch": 0, "unresolved": 9}, True),
    (None, {"match": 1, "mismatch": 9, "unresolved": 0}, False),
])
def test_regression_against_the_saved_result(old, new, bad):
    baseline = {"dict": {"case_001": old}} if old else {}
    assert bool(regressions(baseline, "dict", {"case_001": new})) is bad
