import json
import re

import config

ANSWERS = ("네", "아니오", "그럴 수도 있습니다", "중요하지 않습니다")
REQUIRED = ("id", "title", "difficulty", "problem", "truth", "facts", "irrelevant", "keywords",
            "causal_chain", "truth_options", "characters", "hints", "judge_tests")


def load_case(case_id: str) -> dict:
    path = config.CASES_DIR / f"{case_id}.json"
    if not re.fullmatch(r"case_\d{3}", case_id) or not path.exists():
        raise ValueError(f"없는 사건입니다: {case_id!r}")
    case = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED if not case.get(key)]
    if missing:
        raise ValueError(f"{case_id}: 빠진 항목 {missing}")
    if sum(o["correct"] for o in case["truth_options"]) != 1:
        raise ValueError(f"{case_id}: truth_options의 정답은 1개여야 합니다")
    if any(t["expected"] not in ANSWERS for t in case["judge_tests"]):
        raise ValueError(f"{case_id}: judge_tests에 잘못된 답변이 있습니다")
    return case


def load_questions(case_id: str) -> list[dict]:
    return json.loads((config.CASES_DIR / f"{case_id}_questions.json").read_text(encoding="utf-8"))


def public_view(case: dict) -> dict:
    return {
        **{key: case[key] for key in ("id", "title", "difficulty", "problem")},
        "keyword_count": len(case["keywords"]),
        "scene": case.get("images", {}).get("scene", {}).get("file"),
    }


def squash(text: str) -> str:
    return re.sub(r"\s", "", text)


def contains_keyword(case: dict, text: str) -> set[int]:
    text, found = squash(text), set()
    words = [(squash(w), i) for i, k in enumerate(case["keywords"]) for w in [k["word"], *k["synonyms"]]]
    # 긴 낱말부터 찾아 지운다. "수면장애" 속의 "수면"을 다른 키워드로 세지 않기 위해서다
    for word, i in sorted(words, key=lambda pair: -len(pair[0])):
        # 한 글자 낱말은 "잠시" 같은 다른 낱말에 걸리므로 문장 안에서는 찾지 않는다
        if len(word) > 1 and word in text:
            found.add(i)
            text = text.replace(word, " ")
    return found
