"""한 판에 타이머, 패널티 합산, 힌트, 저장을 더한다."""
import config
from engine.cases import RuleError, public_view
from engine.judge import Game, Reply
from engine.llm import LLMUnavailable
from engine.minigames import hint_text, new_minigame, restore_minigame


class Session:
    """요청마다 DB에서 되살리고 저장한다. 서버를 다시 켜도 진행 중인 판이 이어진다."""

    def __init__(self, row: dict, state: dict, game: Game, now):
        self.row, self.game, self.now = row, game, now
        self.penalty = state.get("penalty", 0)
        self.credit = state.get("credit", 0)  # LLM 장애로 기다린 시간은 기록에서 뺀다
        self.record = state.get("record", [])
        self.proposals = state.get("proposals", [])  # 플레이 기록 내보내기에만 쓴다
        self.minigame = restore_minigame(state["minigame"], now) if state.get("minigame") else None
        if "game" in state:
            game.restore(state["game"])

    def dump(self) -> dict:
        return {"penalty": self.penalty, "credit": self.credit, "record": self.record, "proposals": self.proposals,
                "game": self.game.dump(),
                "minigame": self.minigame and self.minigame.dump()}

    @property
    def elapsed(self) -> int:
        return round((self.row["finished_at"] or self.now()) - self.row["started_at"] - self.credit)

    def _require_open(self) -> None:
        if self.row["result"]:
            raise RuleError("이미 끝난 판입니다")

    def _end(self, result: str) -> None:
        self.row.update(result=result, finished_at=self.now())
        self.row["seconds"] = self.elapsed + self.penalty * 60

    # --- 질문 ---

    def _answered(self, reply: Reply) -> dict:
        self.penalty += reply.penalty
        if reply.kind == "answer":
            self.row["questions"] += 1
            self.record.append({"question": reply.question, "answer": reply.answer, "log_id": reply.log_id})
        # 판정 경로와 유사도는 보내지 않는다. LLM 상태가 드러나기 때문이다
        return {"kind": reply.kind, "text": reply.text, "answer": reply.answer, "penalty": reply.penalty,
                "log_id": reply.log_id}

    def ask(self, question: str) -> dict:
        self._require_open()
        start = self.now()
        reply = self.game.ask(question)
        if reply.kind in ("candidates", "unresolved"):
            self.credit += self.now() - start
        return self._answered(reply)

    def choose(self, index: int | None) -> dict:
        self._require_open()
        return self._answered(self.game.choose(index))

    # --- 정답 발의 ---

    def _judged(self, text: str, verdict) -> dict:
        self.proposals.append({"text": text, "verdict": verdict.verdict})
        self.penalty += verdict.penalty
        if self.game.solved or self.game.failed:
            self._end("solved" if self.game.solved else "gave_up")
        return {"kind": "verdict", "verdict": verdict.verdict, "penalty": verdict.penalty}

    def submit(self, text: str) -> dict:
        self._require_open()
        start = self.now()
        try:
            return self._judged(text, self.game.submit_text(text))
        except LLMUnavailable:
            self.credit += self.now() - start
            return {"kind": "fallback", "penalty": 0}

    def keywords(self, words: list[str]) -> dict:
        self._require_open()
        self.game.lock_keywords(words)
        return {"kind": "options", "penalty": 0}

    def option(self, index: int) -> dict:
        self._require_open()
        options = self.game.options
        return self._judged(options[index] if 0 <= index < len(options) else "", self.game.submit_option(index))

    def give_up(self) -> dict:
        self._require_open()
        self._end("gave_up")
        return {"kind": "gave_up"}

    # --- 힌트 ---

    def _require_hints(self) -> None:
        self._require_open()
        if self.game.options:
            raise RuleError("진상 문장을 먼저 골라 주세요")

    def hint(self) -> dict:
        self._require_hints()
        if self.row["hints"] >= len(self.game.case["hints"]):
            raise RuleError("넘겨줄 힌트가 더 없습니다")
        if self._hint_opens_in():
            raise RuleError("아직 힌트를 요청할 수 없습니다")
        if self.minigame is None or self.minigame.status != "playing":
            self.minigame = new_minigame(self.game.case, self.row["hints"] + 1, now=self.now)
        return {"kind": "minigame"}

    def answer_minigame(self, answer: str) -> dict:
        self._require_hints()
        if self.minigame is None:
            raise RuleError("진행 중인 미니게임이 없습니다")
        result = self.minigame.submit(answer)
        if result["status"] == "won":
            self.row["hints"] += 1
        return {"kind": "minigame", **result}

    def _hint_opens_in(self) -> int:
        if self.game.case["difficulty"] == "tutorial":
            return 0
        return max(0, config.HINT_UNLOCK_SEC - self.elapsed)

    # --- 화면 ---

    def view(self) -> dict:
        case, game, done = self.game.case, self.game, bool(self.row["result"])
        return {
            "id": self.row["id"], "case": public_view(case), "mode": game.mode, "fallback": game.fallback,
            "elapsed_seconds": self.elapsed, "penalty_minutes": self.penalty, "record": self.record,
            "questions": self.row["questions"], "candidates": game.candidates, "options": game.options,
            "wrong_options_left": game.wrong_options_left,
            "hints": [hint_text(case, level) for level in range(1, self.row["hints"] + 1)],
            "hint_count": len(case["hints"]), "hint_opens_in": self._hint_opens_in(),
            "minigame": self.minigame and self.minigame.view(),
            "result": self.row["result"], "record_seconds": self.row["seconds"],
            "truth": case["truth"] if done else None,
            "keywords": [k["word"] for k in case["keywords"]] if done else None,
        }
