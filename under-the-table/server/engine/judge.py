import copy
import random
from dataclasses import dataclass, field
from itertools import permutations

import config
from engine.cases import RuleError, contains_keyword, squash
from engine.checks import check_question
from engine.llm import LLMUnavailable
from engine.matcher import meaning_differs, normalize

SPLIT = "질문을 나눠 주세요. 한 번에 두 가지까지만 물어볼 수 있습니다."
NOTICES = {
    "too_long": f"질문은 {config.MAX_QUESTION_CHARS}자까지 쓸 수 있습니다.",
    "not_question": "사건에 대해 궁금한 점을 질문해 주세요.",
    "open_question": "네/아니오로 답할 수 있게 물어봐 주세요.",
    "too_many_claims": SPLIT,
}
REPHRASE = "질문을 조금 다르게 해 보시겠어요?"


@dataclass
class Reply:
    kind: str  # answer | repeat | notice | candidates | unresolved
    text: str
    answer: str | None = None
    route: str | None = None  # dict | llm | candidate | unresolved
    score: float | None = None
    penalty: int = 0
    candidates: list[str] = field(default_factory=list)
    question: str | None = None  # 실제로 답한 질문 (후보를 골랐으면 그 후보)
    log_id: int | None = None  # 이의 제기에 쓴다


@dataclass
class Verdict:
    verdict: str  # 정답 | 오답 | 키워드 부족
    penalty: int
    mode: str


def _keywords_found(case: dict, words: list[str]) -> int:
    """빈칸 하나는 키워드 하나로만 센다. "수면장애"처럼 두 키워드에 걸리는 말은 유리한 쪽으로 배정한다."""
    fits = []
    for word in words:
        exact = {i for i, k in enumerate(case["keywords"])
                 if squash(word) in {squash(w) for w in [k["word"], *k["synonyms"]]}}
        fits.append(exact | contains_keyword(case, word))
    return max(sum(i in fit for i, fit in zip(order, fits)) for order in permutations(range(len(case["keywords"]))))


SAVED = ("mode", "history", "learned", "solved", "wrong_options_left", "_offer", "_options", "_keywords_ok", "_fallback")


class Game:
    """한 플레이어의 한 판. 타이머는 갖지 않고, 판정마다 더할 패널티(분)만 돌려준다."""

    def __init__(self, case, matcher, llm, store, player_id: str):
        self.case, self.llm, self.store, self.player_id = case, llm, store, player_id
        # 검수 전 LLM 답변은 이 판에서만 쓴다. 틀린 답이 다른 판으로 퍼지지 않게 한다
        self.matcher = copy.copy(matcher)
        self.mode = "A" if llm.available() else "B"
        self.history: list[dict] = []
        self.learned: list[dict] = []  # 이 판에서 LLM이 답해 사전에 더한 질문
        self.solved = False
        self.wrong_options_left = config.MAX_WRONG_OPTIONS
        self._offer = None  # 보여준 후보: (질문, 유사도, 후보 목록)
        self._options = None  # 공개한 진상 후보
        self._keywords_ok = False
        self._fallback = False

    def dump(self) -> dict:
        return {name: getattr(self, name) for name in SAVED}

    def restore(self, state: dict) -> None:
        for name in SAVED:
            setattr(self, name, state[name])
        for entry in self.learned:
            self.matcher.add(entry)

    @property
    def failed(self) -> bool:
        return self.wrong_options_left == 0

    @property
    def candidates(self) -> list[str]:
        return [c["q"] for c in self._offer[2]] if self._offer else []

    @property
    def options(self) -> list[str]:
        return [o["text"] for o in self._options or []]

    @property
    def fallback(self) -> bool:
        return self._fallback

    def _penalty(self, minutes: int) -> int:
        return 0 if self.case["difficulty"] == "tutorial" else minutes

    def _require_open(self) -> None:
        if self.solved:
            raise RuleError("이미 해결한 사건입니다")
        if self.failed:
            raise RuleError("발의 기회를 모두 썼습니다")
        if self._options is not None:
            raise RuleError("진상 문장을 먼저 골라 주세요")

    def _log(self, question, answer, route, score, fact_ids=()) -> int:
        return self.store.log(case_id=self.case["id"], player_id=self.player_id, question=question, answer=answer,
                       route=route, score=score, fact_ids=list(fact_ids))

    def _drop_offer(self) -> None:
        if self._offer:
            question, score, _ = self._offer
            self._log(question, None, "unresolved", score)
            self._offer = None

    # --- 질문 ---

    def ask(self, question: str) -> Reply:
        self._require_open()
        self._drop_offer()
        self._fallback = False
        question = question.strip()
        problem = check_question(question)
        if problem:
            return Reply("notice", NOTICES[problem])
        for past in self.history:
            if normalize(past["q"]) == normalize(question):
                return Reply("repeat", past["answer"], past["answer"])

        found = self.matcher.lookup(question)
        if found.level == "high":
            return self._answer(question, found.entry["answer"], found.entry["fact_ids"], "dict", found.score)
        try:
            result = self.llm.judge_question(self.case, question, self.history, self.matcher.similar(question))
        except LLMUnavailable:
            if found.candidates:
                self._offer = question, found.score, found.candidates
                return Reply("candidates", "혹시 이런 걸 물어보신 겁니까?", score=found.score,
                             candidates=self.candidates)
            self._log(question, None, "unresolved", found.score)
            return Reply("unresolved", REPHRASE, route="unresolved", score=found.score)
        if result["claims"] > config.MAX_CLAIMS:
            return Reply("notice", SPLIT)
        entry = {"q": question, "answer": result["answer"], "fact_ids": result["fact_ids"],
                 "status": "pending", "source": "llm_live"}
        if self.store.add_pending(self.case["id"], self.player_id, entry):
            self.matcher.add(entry)
            self.learned.append(entry)
        return self._answer(question, result["answer"], result["fact_ids"], "llm", found.score)

    def choose(self, index: int | None) -> Reply:
        """후보 질문을 고른다. None은 "아니요, 다시 물어볼게요"."""
        self._require_open()
        if index is None:
            self._drop_offer()
            return Reply("notice", REPHRASE)
        if self._offer is None or not 0 <= index < len(self._offer[2]):
            raise RuleError("보여드린 질문 중에서 골라 주세요")
        question, score, candidates = self._offer
        self._offer = None
        entry = candidates[index]
        return self._answer(entry["q"], entry["answer"], entry["fact_ids"], "candidate", score, typed=question)

    def _answer(self, question, answer, fact_ids, route, score, typed=None) -> Reply:
        log_id = self._log(typed or question, answer, route, score, fact_ids)
        if self._already_asked(question, answer):
            return Reply("repeat", answer, answer, route, score, question=question, log_id=log_id)
        self.history.append({"q": question, "answer": answer})
        return Reply("answer", answer, answer, route, score, self._penalty(config.QUESTION_PENALTY_MIN),
                     question=question, log_id=log_id)

    def _already_asked(self, question: str, answer: str) -> bool:
        # 답까지 같을 때만 반복으로 본다. 유사도만으로는 "열었나요"와 "찢었나요"를 구별하지 못한다
        past = [h["q"] for h in self.history if h["answer"] == answer and not meaning_differs(h["q"], question)]
        if not past:
            return False
        vectors = self.matcher.embed([question, *past])
        return bool((vectors[1:] @ vectors[0]).max() >= config.SIM_SAME)

    # --- 정답 발의 ---

    def _finish(self, verdict: str, mode: str) -> Verdict:
        self.solved = verdict == "정답"
        return Verdict(verdict, 0 if self.solved else self._penalty(config.WRONG_ANSWER_PENALTY_MIN), mode)

    def submit_text(self, text: str) -> Verdict:
        """A모드. LLM이 멈췄으면 LLMUnavailable을 내고, 그 발의만 lock_keywords로 이어 간다."""
        self._require_open()
        if self.mode != "A":
            raise RuleError("이 판은 키워드와 진상 문장으로 발의합니다")
        if not 0 < len(text.strip()) <= config.MAX_ANSWER_CHARS:
            raise RuleError(f"진상은 1~{config.MAX_ANSWER_CHARS}자로 써 주세요")
        self._drop_offer()
        try:
            result = self.llm.judge_answer(self.case, text, self.history)
        except LLMUnavailable:
            self._fallback = True
            raise
        self._fallback = False
        if result["verdict"] == "오답" or not result["chain_ok"]:
            return self._finish("오답", "A")
        missing = set(result["missing_keywords"]) - contains_keyword(self.case, text)
        return self._finish("키워드 부족" if missing else "정답", "A")

    def lock_keywords(self, words: list[str]) -> list[str]:
        """B모드 1단계. 키워드를 확정해야 진상 후보를 볼 수 있고, 본 뒤에는 되돌릴 수 없다."""
        self._require_open()
        if self.mode != "B" and not self._fallback:
            raise RuleError("이 판은 자유 문장으로 발의합니다")
        count = len(self.case["keywords"])
        if len(words) > count or any(len(w.strip()) > config.MAX_KEYWORD_CHARS for w in words):
            raise RuleError(f"키워드는 {count}개까지, 각각 {config.MAX_KEYWORD_CHARS}자까지 쓸 수 있습니다")
        self._drop_offer()
        self._keywords_ok = _keywords_found(self.case, words) == count
        self._options = random.sample(self.case["truth_options"], 4)
        return self.options

    def submit_option(self, index: int) -> Verdict:
        if self._options is None or not 0 <= index < len(self._options):
            raise RuleError("진상 문장을 골라 주세요")
        correct = self._options[index]["correct"]
        self._options, self._fallback = None, False
        if not correct:
            self.wrong_options_left -= 1
        return self._finish("오답" if not correct else "정답" if self._keywords_ok else "키워드 부족", "B")
