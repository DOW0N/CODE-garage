"""터미널에서 한 판 하기: python play.py [case_001] [--no-llm]"""
import argparse

import config
from engine.cases import load_case, load_questions, public_view
from engine.embed import embed
from engine.judge import Game
from engine.llm import LLM, LLMUnavailable
from engine.matcher import Matcher
from engine.store import Store


def pick(prompt: str) -> int | None:
    text = input(prompt).strip()
    return int(text) - 1 if text.isdecimal() else None


def answer(game: Game) -> int:
    if game.mode == "A":
        try:
            return report(game.submit_text(input("진상을 써 주세요: ")))
        except LLMUnavailable:
            print("이번에는 키워드와 진상 문장으로 발의합니다.")
    count = len(game.case["keywords"])
    options = game.lock_keywords([input(f"키워드 {i}/{count}: ") for i in range(1, count + 1)])
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        try:
            choice = pick("맞는 문장 번호: ")
            return report(game.submit_option(-1 if choice is None else choice))
        except ValueError as error:
            print(error)


def report(verdict) -> int:
    print(f"경감: {verdict.verdict} (+{verdict.penalty}분)")
    return verdict.penalty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id", nargs="?", default="case_000")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    case, store = load_case(args.case_id), Store(config.DB_PATH)
    llm = LLM(store)
    if args.no_llm:
        llm.paused_until = float("inf")
    game = Game(case, Matcher(case, load_questions(args.case_id) + store.pending(args.case_id), embed), llm, store, "local")

    view, total = public_view(case), 0
    print(f"[{view['title']}] {view['problem']}\n정답 키워드 {view['keyword_count']}개. 명령: /정답 /포기")
    while not game.solved:
        try:
            text = input("\n질문> ").strip()
            if text == "/포기":
                break
            if text == "/정답":
                total += answer(game)
                continue
            reply = game.ask(text)
            if reply.kind == "candidates":
                print(f"경감: {reply.text}")
                for i, question in enumerate(reply.candidates, 1):
                    print(f"  {i}. {question}")
                reply = game.choose(pick("번호 (없으면 엔터): "))
            total += reply.penalty
            score = "" if reply.score is None else f", 유사도 {reply.score:.2f}"
            print(f"경감: {reply.text}  [{reply.kind}, 경로 {reply.route or '-'}{score}, +{reply.penalty}분, 합계 {total}분]")
        except ValueError as error:
            print(error)
        except EOFError:
            break
    print(f"\n{'사건 해결' if game.solved else '포기'} (패널티 {total}분)\n진상: {case['truth']}")


if __name__ == "__main__":
    main()
