import numpy as np
import pytest

import config
from engine.cases import ANSWERS, load_case, load_questions
from engine.matcher import Matcher, meaning_differs, normalize


@pytest.mark.parametrize("a,b", [
    ("봉투에 돈이 들어 있었나요?", "봉투에 돈이 안 들어 있었나요?"),
    ("봉투에 돈이 들어 있었나요?", "봉투에 돈이 안들어 있었나요?"),
    ("봉투에 돈이 들어 있었나요?", "봉투에 돈이 들어 있지 않았나요?"),
    ("남자는 살아 있나요?", "남자는 죽었나요?"),
    ("세 명이 있었나요?", "네 명이 있었나요?"), ("3명인가요?", "4명인가요?"),
    ("남자가 여자를 때렸나요?", "여자가 남자를 때렸나요?"),
    ("관객이 모두 잠들었나요?", "관객이 절반만 잠들었나요?"),
    ("아래층에서 물이 넘쳐서 거실이 젖었나요?", "거실 바닥이 젖었나요?"),
])
def test_meaning_differs(a, b):
    assert meaning_differs(a, b) and meaning_differs(b, a)


@pytest.mark.parametrize("a,b", [
    ("평범한 연주회였나요?", "특별한 연주회였나요?"), ("관객이 의사였나요?", "관객이 환자였나요?"),
    ("관객이 우울증 환자였나요?", "관객이 불면증 환자였나요?"), ("관객이 모두 잠든 척했나요?", "관객이 모두 잠들었나요?"),
    ("관객이 연주를 듣기 전에 잠들었나요?", "관객이 연주를 듣다가 잠들었나요?"),
    ("위층에서 물이 안 넘쳤나요?", "윗집이 물을 안 잠갔나요?"), ("옆집에서 물이 넘쳤나요?", "윗집에서 물이 넘쳤나요?"),
    ("침실 천장에서 물이 샜나요?", "거실 천장에서 물이 샜나요?"),
    ("거실은 위층 사람의 집인가요?", "위층은 다른 사람의 집인가요?"),
    ("여자가 우산을 썼나요?", "여자가 숨으려고 우산을 썼나요?"),
])
def test_one_changed_word_is_a_different_question(a, b):
    assert meaning_differs(a, b) and meaning_differs(b, a)


@pytest.mark.parametrize("a,b", [
    ("천장에서 물이 샜나요?", "천장에서 물이 새고 있었어?"), ("관객들이 실망했나요?", "관객이 실망한 건가요?"),
    ("윗집에서 물이 넘쳤나요?", "위층에서 물이 넘쳤어요?"), ("청중이 화가 났나요?", "관객이 화가 났나요?"),
    ("돈이 들어 있었나요?", "돈이 들었나요?"), ("안방에 있었나요?", "안방에 있나요?"),
    ("세 명이 있었나요?", "3명이 있었나요?"), ("두 사람은 아는 사이였나요?", "둘이 알던 사이야?"),
    ("관객이 모두 잠들었나요?", "관객이 잠들었나요?"),
    ("거실에서 우산을 썼나요?", "거실에서 우산을 쓰고 있었나요?"),
])
def test_meaning_is_the_same(a, b):
    assert not meaning_differs(a, b) and not meaning_differs(b, a)


CASE = {"keywords": [{"word": "누수", "synonyms": ["물이 샜"]}]}


def entry(q, answer="네", status="auto"):
    return {"q": q, "answer": answer, "fact_ids": [], "status": status, "source": "seed"}


def matcher(query_scores):
    """query_scores: [(entry, similarity to any new question)]"""
    entries = [e for e, _ in query_scores]
    size = len(entries) + 1

    def embed(texts):
        rows = np.zeros((len(texts), size))
        for row, text in zip(rows, texts):
            for i, (e, score) in enumerate(query_scores):
                if e["q"] == text:
                    row[i + 1], row[0] = np.sqrt(1 - score**2), score
                    break
            else:
                row[0] = 1
        return rows

    return Matcher(CASE, entries, embed)


HIGH, MID = config.SIM_A + 0.03, (config.SIM_A + config.SIM_B) / 2


def test_close_match_answers():
    found = matcher([(entry("문이 열렸나요?"), HIGH)]).lookup("문이 열려 있었나요?")
    assert (found.level, found.entry["answer"]) == ("high", "네")


def test_opposite_question_is_not_confirmed():
    assert matcher([(entry("문이 열렸나요?"), HIGH)]).lookup("문이 안 열렸나요?").level == "mid"


def test_unrelated_same_polarity_match_does_not_replace_the_closest():
    m = matcher([(entry("문이 열렸나요?"), HIGH + 0.1), (entry("창이 안 열렸나요?", "아니오"), HIGH)])
    assert m.lookup("문이 안 열렸나요?").level == "mid"


def test_close_rivals_with_different_answers_are_not_confirmed():
    m = matcher([(entry("봉투를 열었나요?"), HIGH), (entry("봉투를 찢었나요?", "아니오"), HIGH - 0.02)])
    assert m.lookup("봉투를 뜯었나요?").level == "mid"


def test_rival_that_clearly_means_something_else_is_ignored():
    m = matcher([(entry("문이 열렸나요?"), HIGH), (entry("문이 안 열렸나요?", "아니오"), HIGH)])
    found = m.lookup("문이 열려 있었나요?")
    assert (found.level, found.entry["answer"]) == ("high", "네")


def test_identical_text_is_confirmed_even_with_rivals():
    m = matcher([(entry("봉투를 열었나요?"), HIGH), (entry("봉투를 찢었나요?", "아니오"), HIGH)])
    assert m.lookup("봉투를  열었나요").level == "high"


def test_same_words_with_different_answers_are_not_confirmed():
    m = matcher([(entry("문이 열렸나요?"), HIGH), (entry("문이 열려 있었나요?", "아니오"), HIGH)])
    assert m.lookup("혹시 문이 열렸나요?").level == "mid"


def test_candidates_do_not_hint_at_the_truth():
    m = matcher([(entry("관객이 곯아떨어졌나요?"), MID), (entry("관객이 울었나요?"), MID)])
    m.case = {**CASE, "spoilers": ["곯아"]}
    assert [c["q"] for c in m.lookup("관객이 뭔가 했나요?").candidates] == ["관객이 울었나요?"]


def test_similar_questions_leave_out_unreviewed_ones():
    m = matcher([(entry("멀다?"), 0.1), (entry("가깝다?", "아니오"), MID), (entry("남의 글?", status="pending"), HIGH)])
    assert m.similar("새 질문?") == [{"q": "가깝다?", "answer": "아니오"}, {"q": "멀다?", "answer": "네"}]


def test_low():
    assert matcher([(entry("문이 열렸나요?"), config.SIM_B - 0.05)]).lookup("바다가 넓나요?").level == "low"


def test_candidates_do_not_leak_keywords_or_other_players_text():
    m = matcher([(entry("물이 샜나요?"), MID), (entry("욕해도 되나요?", status="pending"), MID),
                 *((entry(f"{w} 있었나요?"), MID) for w in ("책상이", "의자가", "창문이", "그림이"))])
    shown = [c["q"] for c in m.lookup("뭔가 있었나요?").candidates]
    assert len(shown) == 3 and "물이 샜나요?" not in shown and "욕해도 되나요?" not in shown
    assert "물이 샜나요?" in [c["q"] for c in m.lookup("누수가 있었나요?").candidates]


def test_added_question_is_found():
    m = matcher([(entry("문이 열렸나요?"), 0.1)])
    m.add(entry("고양이가 있었나요?", "아니오", "pending"))
    assert m.lookup("고양이가 있었나요").entry["answer"] == "아니오"


@pytest.mark.parametrize("case_id", ["case_000", "case_001"])
def test_question_dictionary(case_id):
    case = load_case(case_id)
    entries = load_questions(case_id)
    questions = [normalize(e["q"]) for e in entries]
    assert len(entries) >= 100 and len(set(questions)) == len(questions)
    assert not set(questions) & {normalize(t["question"]) for t in case["judge_tests"]}
    for e in entries:
        assert e["answer"] in ANSWERS and e["status"] == "auto" and e["source"] == "seed"
        assert all(1 <= n <= len(case["facts"]) for n in e["fact_ids"])
        assert e["fact_ids"] or e["answer"] in ("아니오", "중요하지 않습니다"), e["q"]


@pytest.mark.parametrize("a, b, same", [
    ("해적이랑 관련이 있나요?", "해적과 관련이 있나요?", True),
    ("일부러 불을 끈 건가요?", "일부러 불을 껐나요?", True),
    ("일부러 태운 건가요?", "일부러 태웠나요?", True),
    ("일부러 불을 켰나요?", "일부러 불을 껐나요?", False),
    ("요리사가 뇌물을 받았나요?", "요리사가 뇌물을 줬나요?", False),
])
def test_spoken_forms_match_without_blurring_the_meaning(a, b, same):
    assert meaning_differs(a, b) is not same
