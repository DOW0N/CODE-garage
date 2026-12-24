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
    text = squash(text)
    return {
        i for i, keyword in enumerate(case["keywords"])
        # 한 글자 낱말은 "잠시" 같은 다른 낱말에 걸리므로 문장 안에서는 찾지 않는다
        if any(len(squash(w)) > 1 and squash(w) in text for w in [keyword["word"], *keyword["synonyms"]])
    }
