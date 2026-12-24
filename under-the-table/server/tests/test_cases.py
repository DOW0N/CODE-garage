import json

import pytest

from engine.cases import ANSWERS, contains_keyword, load_case, public_view

IDS = ["case_000", "case_001"]
FACTS = {"tutorial": (2, 4), "easy": (3, 5), "normal": (5, 7), "hard": (7, 99)}
KEYWORDS = {"tutorial": (1, 1), "easy": (2, 2), "normal": (3, 3), "hard": (4, 99)}


@pytest.mark.parametrize("case_id", IDS)
def test_case_meets_the_content_rules(case_id):
    case = load_case(case_id)
    low, high = FACTS[case["difficulty"]]
    assert low <= len(case["facts"]) <= high
    low, high = KEYWORDS[case["difficulty"]]
    assert low <= len(case["keywords"]) <= high
    assert len(case["truth_options"]) == 4
    assert sum(o["correct"] for o in case["truth_options"]) == 1
    assert len(case["judge_tests"]) >= 20
    assert {t["expected"] for t in case["judge_tests"]} == set(ANSWERS)
    assert not contains_keyword(case, case["problem"] + case["title"])


@pytest.mark.parametrize("case_id", IDS)
def test_public_view_leaks_nothing(case_id):
    case = load_case(case_id)
    view = public_view(case)
    assert set(view) == {"id", "title", "difficulty", "problem", "keyword_count", "scene"}
    sent = json.dumps(view, ensure_ascii=False)
    for secret in [case["truth"], *case["facts"], *(k["word"] for k in case["keywords"])]:
        assert secret not in sent


@pytest.mark.parametrize("bad", ["../case_000", "case_999", "", "case_000.json"])
def test_unknown_case_id_is_rejected(bad):
    with pytest.raises(ValueError):
        load_case(bad)


def test_keyword_is_found_through_synonyms_and_spacing():
    case = load_case("case_001")
    assert contains_keyword(case, "관객이 불면 증이 있었나요?") == {0}
    assert contains_keyword(case, "관객들이 잠들었나요?") == {1}
    # "수면" inside "수면장애" is not a second keyword
    assert contains_keyword(case, "수면장애 환자를 위한 연주회였다") == {0}
    # a one-letter keyword must not match inside another word
    assert contains_keyword(case, "잠시 뒤 나갔나요?") == set()
