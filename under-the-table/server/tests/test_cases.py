import json
import re

import pytest

import config
from engine.cases import ANSWERS, contains_keyword, load_case, load_questions, public_view
from engine.checks import check_question
from engine.matcher import normalize

IDS = sorted(p.stem for p in config.CASES_DIR.glob("case_???.json"))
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
def test_dictionary_is_usable_and_never_repeats_a_judge_test(case_id):
    case, entries = load_case(case_id), load_questions(case_id)
    asked = [normalize(e["q"]) for e in entries]
    assert len(asked) == len(set(asked)) >= 100
    assert not set(asked) & {normalize(t["question"]) for t in case["judge_tests"]}
    for e in entries:
        assert check_question(e["q"]) is None and e["answer"] in ANSWERS, e
        assert set(e["fact_ids"]) <= set(range(1, len(case["facts"]) + 1)), e


@pytest.mark.parametrize("case_id", IDS)
def test_the_right_option_does_not_stand_out_and_wins_the_keywords(case_id):
    case = load_case(case_id)
    lengths = [len(o["text"]) for o in case["truth_options"]]
    assert max(lengths) <= 1.4 * min(lengths)
    assert contains_keyword(case, case["truth"]) == set(range(len(case["keywords"])))


@pytest.mark.parametrize("case_id", IDS)
def test_scene_prompt_is_ready_and_its_notes_stay_on_the_server(case_id):
    scene = load_case(case_id)["images"]["scene"]
    assert scene["file"] == f"{case_id}_scene.webp" and len(scene["prompt"]) > 100
    assert scene["prompt"] not in json.dumps(public_view(load_case(case_id)))


def test_web_app_knows_every_difficulty():
    source = (config.ROOT.parent / "web" / "src" / "text.ts").read_text(encoding="utf-8")
    names = set(re.findall(r"(\w+):", re.search(r"DIFFICULTY.*?= \{(.*?)\}", source).group(1)))
    assert {load_case(i)["difficulty"] for i in IDS} <= names == set(FACTS)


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
