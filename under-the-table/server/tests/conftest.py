import numpy as np
import pytest

from engine.cases import load_case
from engine.judge import Game
from engine.llm import LLMUnavailable
from engine.matcher import Matcher
from engine.store import Store


class FakeLLM:
    def __init__(self):
        self.up, self.calls, self.examples, self.reply, self.fail = True, [], [], None, False

    def available(self):
        return self.up

    def judge_question(self, case, question, history, examples=()):
        self.examples.append(list(examples))
        self.calls.append((question, list(history)))
        if self.fail or not self.up:
            raise LLMUnavailable
        return self.reply

    judge_answer = judge_question


def fake_embed(texts):
    """Similarity is set by a tag in the text: 가깝 = close to the stored question, 중간 = middling."""
    rows = {"가깝": (1.0, 0.0), "중간": (0.6, 0.8)}
    return np.array([rows.get(t[:2], (0.0, 1.0)) for t in texts])


@pytest.fixture
def setup(tmp_path):
    def build(case_id="case_001", llm_up=True, stored="가깝게 문이 열렸나요?", answer="네"):
        case, llm, store = load_case(case_id), FakeLLM(), Store(tmp_path / "g.db")
        llm.up = llm_up
        entries = [{"q": stored, "answer": answer, "fact_ids": [1], "status": "auto", "source": "seed"}]
        shared = Matcher(case, entries, fake_embed)
        game = Game(case, shared, llm, store, "p1")
        game.shared_matcher = shared
        return game, llm, store
    return build


@pytest.fixture
def routes():
    return lambda store: [r for (r,) in store.db.execute("select route from judge_log order by id")]
