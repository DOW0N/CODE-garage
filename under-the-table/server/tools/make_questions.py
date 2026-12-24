"""LLM으로 질문 사전을 늘린다: python -m tools.make_questions case_001 [--count 100]

할당량이 떨어지면 멈추고, 다시 실행하면 이어서 한다. 두 번 물어 답이 다른 질문은 review에 남긴다.
"""
import argparse
import json
import os
import time

import config
from engine.cases import load_case, load_questions
from engine.checks import check_question
from engine.llm import LLM, LLMUnavailable
from engine.matcher import normalize
from engine.store import Store


def _write(path, text: str) -> None:
    """쓰다가 멈춰도 원래 파일이 깨지지 않게 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def finish(path, progress, existing: list[dict], accepted: list[dict]):
    """사전에 합치고 진행 파일을 보관한다. 도중에 멈춰 다시 실행해도 중복되지 않는다."""
    seen = {normalize(e["q"]) for e in existing}
    merged = existing + [e for e in accepted if normalize(e["q"]) not in seen]
    _write(path, "[\n" + ",\n".join("  " + json.dumps(e, ensure_ascii=False) for e in merged) + "\n]\n")
    done = progress.with_name(f"{progress.stem}_{time.time_ns()}.done.json")
    progress.rename(done)
    return done


def make_questions(case: dict, llm, existing: list[dict], progress, count: int = 100) -> tuple[list, list]:
    def save():
        _write(progress, json.dumps(state, ensure_ascii=False, indent=2))

    if progress.exists():
        state = json.loads(progress.read_text(encoding="utf-8"))
    else:
        seen = {normalize(e["q"]) for e in existing} | {normalize(t["question"]) for t in case["judge_tests"]}
        todo = []
        for question in llm.generate_questions(case, count):
            if normalize(question) not in seen and check_question(question) is None:
                seen.add(normalize(question))
                todo.append(question)
        state = {"todo": todo, "accepted": [], "review": []}
        save()
    try:
        while state["todo"]:
            question = state["todo"][0]
            first, second = (llm.judge_question(case, question, []) for _ in range(2))
            if first["answer"] == second["answer"]:
                state["accepted"].append({"q": question, "answer": first["answer"], "fact_ids": first["fact_ids"],
                                          "status": "auto", "source": "seed"})
            else:
                state["review"].append({"q": question, "answers": [first["answer"], second["answer"]]})
            state["todo"].pop(0)
            save()
    except LLMUnavailable:
        pass
    return state["accepted"], state["review"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    case, existing = load_case(args.case_id), load_questions(args.case_id)
    progress = config.ROOT / "data" / f"{args.case_id}_make.json"
    try:
        accepted, review = make_questions(case, LLM(Store(config.DB_PATH)), existing, progress, args.count)
    except LLMUnavailable as error:
        raise SystemExit(f"LLM을 쓸 수 없습니다: {error}")
    left = len(json.loads(progress.read_text(encoding="utf-8"))["todo"])
    if left:
        raise SystemExit(f"{len(accepted)}개 완료, {left}개 남음. 할당량이 돌아오면 다시 실행하세요")
    done = finish(config.CASES_DIR / f"{args.case_id}_questions.json", progress, existing, accepted)
    print(f"{len(accepted)}개 추가. 답이 갈려 직접 확인할 질문 {len(review)}개: {done}")


if __name__ == "__main__":
    main()
