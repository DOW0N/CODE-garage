"""판정 정확도 측정: python -m tools.measure [--route dict|llm] [--save] [case_id ...]"""
import argparse
import json
import sys
import time

import config
from engine.cases import load_case, load_questions
from engine.checks import check_question
from engine.llm import LLM, LLMUnavailable
from engine.matcher import Matcher
from engine.store import Store

BASELINE = config.ROOT / "accuracy_baseline.json"


def measure(case: dict, route: str, matcher=None, llm=None) -> dict:
    result = {"match": 0, "mismatch": [], "unresolved": 0}
    for test in case["judge_tests"]:
        question, got, via = test["question"], None, None
        if check_question(question) is None:
            if route == "dict":
                found = matcher.lookup(question)
                if found.level == "high":
                    got, via = found.entry["answer"], f"{found.entry['q']} ({found.score:.3f})"
            else:
                time.sleep(60 / config.LLM_PER_MINUTE)
                try:
                    got = llm.judge_question(case, question, [])["answer"]
                except LLMUnavailable:
                    pass
        if got is None:
            result["unresolved"] += 1
        elif got == test["expected"]:
            result["match"] += 1
        else:
            result["mismatch"].append({"question": question, "expected": test["expected"], "got": got, "via": via})
    return result


def accuracy(result: dict) -> float | None:
    """일치 ÷ (일치 + 불일치). 미해결은 넣지 않는다."""
    wrong = result["mismatch"] if isinstance(result["mismatch"], int) else len(result["mismatch"])
    judged = result["match"] + wrong
    return result["match"] / judged if judged else None


def regressions(baseline: dict, route: str, counts: dict) -> list[str]:
    """정확도가 떨어지거나 미해결이 늘어난 사건. 미해결도 보지 않으면 답을 안 할수록 점수가 좋아진다."""
    worse = []
    for case_id, new in counts.items():
        old = baseline.get(route, {}).get(case_id)
        if old and ((accuracy(new) or 0) < (accuracy(old) or 0) or new["unresolved"] > old["unresolved"]):
            worse.append(case_id)
    return worse


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--route", choices=["dict", "llm"], default="dict")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    llm = LLM(Store(config.DB_PATH))
    if args.route == "llm" and not llm.available():
        print("LLM 경로 미측정: GEMINI_API_KEY가 없거나 오늘 호출 상한에 도달했습니다")
        return 2
    counts = {}
    for case_id in args.cases or sorted(p.stem for p in config.CASES_DIR.glob("case_???.json")):
        case, matcher = load_case(case_id), None
        if args.route == "dict":
            from engine.embed import embed
            matcher = Matcher(case, load_questions(case_id), embed)
        result = measure(case, args.route, matcher, llm)
        rate = accuracy(result)
        print(f"{case_id}: 일치 {result['match']} / 불일치 {len(result['mismatch'])} / 미해결 {result['unresolved']}"
              f"  정확도 {'-' if rate is None else f'{rate:.0%}'}")
        for m in result["mismatch"]:
            print(f"  불일치: {m['question']} → {m['got']} (정답: {m['expected']}) ← {m['via']}")
        counts[case_id] = {**result, "mismatch": len(result["mismatch"])}

    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    worse = regressions(baseline, args.route, counts)
    if worse:
        print(f"기존보다 나빠진 사건: {', '.join(worse)}")
    if args.save:
        baseline.setdefault(args.route, {}).update(counts)
        BASELINE.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())
