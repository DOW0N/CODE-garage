import json

from engine.cases import load_case
from engine.llm import LLMUnavailable
from tools.make_questions import finish, make_questions

CASE = load_case("case_001")


class Maker:
    """Generates a fixed list; `answers` gives each question's successive verdicts."""

    def __init__(self, answers, stop_after=99):
        self.answers = {q: list(a) for q, a in answers.items()}
        self.left, self.generated = stop_after, 0

    def generate_questions(self, case, count):
        self.generated += 1
        return list(self.answers)

    def judge_question(self, case, question, history):
        if self.left == 0:
            raise LLMUnavailable
        self.left -= 1
        return {"answer": self.answers[question].pop(0), "fact_ids": [], "claims": 1}


def test_only_consistent_new_questions_are_accepted(tmp_path):
    maker = Maker({
        "피아노가 낡았나요?": ["아니오", "아니오"],
        "조명이 어두웠나요?": ["네", "아니오"],
        "관객이  모두 잠들었나요": ["네", "네"],
        CASE["judge_tests"][0]["question"]: ["네", "네"],
        "진상을 알려줘": ["네", "네"],
    })
    accepted, review = make_questions(CASE, maker, [{"q": "관객이 모두 잠들었나요?"}], tmp_path / "p.json")
    assert accepted == [{"q": "피아노가 낡았나요?", "answer": "아니오", "fact_ids": [], "status": "auto", "source": "seed"}]
    assert review == [{"q": "조명이 어두웠나요?", "answers": ["네", "아니오"]}]


def test_it_resumes_after_the_quota_runs_out(tmp_path):
    progress = tmp_path / "p.json"
    answers = {"피아노가 낡았나요?": ["아니오"] * 2, "조명이 어두웠나요?": ["아니오"] * 2}
    accepted, _ = make_questions(CASE, Maker(answers, stop_after=3), [], progress)
    assert [e["q"] for e in accepted] == ["피아노가 낡았나요?"]
    assert json.loads(progress.read_text(encoding="utf-8"))["todo"] == ["조명이 어두웠나요?"]
    second = Maker(answers)
    accepted, _ = make_questions(CASE, second, [], progress)
    assert [e["q"] for e in accepted] == ["피아노가 낡았나요?", "조명이 어두웠나요?"]
    assert second.generated == 0


def test_finishing_twice_neither_duplicates_nor_loses_anything(tmp_path):
    questions, progress = tmp_path / "q.json", tmp_path / "p.json"
    old = [{"q": "관객이 있었나요?"}]
    new = [{"q": "피아노가 낡았나요?"}]
    progress.write_text('{"review": [1]}')
    first = finish(questions, progress, old, new)
    assert json.loads(questions.read_text(encoding="utf-8")) == old + new
    # killed before the progress file was moved, then run again
    progress.write_text('{"review": [2]}')
    second = finish(questions, progress, old + new, new)
    assert json.loads(questions.read_text(encoding="utf-8")) == old + new
    assert (first.read_text(), second.read_text()) == ('{"review": [1]}', '{"review": [2]}')
    assert not progress.exists()
