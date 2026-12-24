import config
from engine.store import Store

ENTRY = {"q": "창문이 열렸나요?", "answer": "아니오", "fact_ids": [], "status": "pending", "source": "llm_live"}
DAY = 86400
NOON = 1_800_000_000


def test_pending_questions_are_limited_per_player_case_and_day(tmp_path):
    clock = [NOON]
    store = Store(tmp_path / "g.db", now=lambda: clock[0])
    for i in range(config.PENDING_PER_PLAYER_PER_DAY):
        assert store.add_pending("case_001", "p1", {**ENTRY, "q": f"{i}번 문이 열렸나요?"})
    assert not store.add_pending("case_001", "p1", ENTRY)
    assert store.add_pending("case_001", "p2", ENTRY)
    assert store.add_pending("case_000", "p1", ENTRY)
    clock[0] += DAY
    assert store.add_pending("case_001", "p1", {**ENTRY, "q": "내일 질문인가요?"})


def test_everything_survives_a_restart(tmp_path):
    path = tmp_path / "sub" / "g.db"
    store = Store(path, now=lambda: NOON)
    store.add_pending("case_001", "p1", ENTRY)
    store.count_llm_call()
    store.log(case_id="case_001", player_id="p1", question="질문?", answer=None, route="unresolved", score=0.5, fact_ids=[])
    again = Store(path, now=lambda: NOON)
    assert again.pending("case_001") == [ENTRY]
    assert again.llm_calls_today() == 1
    row = again.db.execute("select question, route, fact_ids from judge_log").fetchone()
    assert tuple(row) == ("질문?", "unresolved", "[]")
