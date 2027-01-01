import json
import shutil

import pytest
from fastapi.testclient import TestClient

import config
from app import create_app
from engine.cases import load_case, load_questions
from engine.llm import LLMUnavailable
from tests.conftest import FakeLLM

CASE = load_case("case_001")
WON, LOST = True, False


def exact_embed(texts):
    """No model needed: every question is middlingly close (0.6), so only identical text is confirmed."""
    import numpy as np
    return np.full((len(texts), 1), 0.6 ** 0.5)


class World:
    def __init__(self, tmp_path, llm_up):
        self.t, self.llm, self.db = 1_800_000_000.0, FakeLLM(), tmp_path / "g.db"
        self.llm.up = llm_up
        self.restart()

    def restart(self):
        self.app = create_app(db_path=self.db, embed=exact_embed, llm=self.llm, now=lambda: self.t)

    def player(self):
        return Player(self, TestClient(self.app))


class Player:
    def __init__(self, world, http):
        self.world, self.http = world, http

    def start(self, case_id="case_001"):
        self.game = self.http.post(f"/api/cases/{case_id}/games").json()["game"]["id"]
        return self

    def post(self, action, status=200, **body):
        response = self.http.post(f"/api/games/{self.game}/{action}", json=body)
        assert response.status_code == status, response.text
        return response.json()

    def state(self):
        return self.http.get(f"/api/games/{self.game}").json()["game"]

    def option(self, correct, words=("불면증", "잠")):
        options = self.post("keywords", words=list(words))["game"]["options"]
        truth = {o["text"]: o["correct"] for o in CASE["truth_options"]}
        return self.post("option", index=next(i for i, o in enumerate(options) if truth[o] is correct))

    def listed(self, case_id="case_001"):
        return next(c for c in self.http.get("/api/cases").json()["cases"] if c["id"] == case_id)


@pytest.fixture
def world(tmp_path, monkeypatch):
    shutil.copytree(config.CASES_DIR, tmp_path / "cases")
    monkeypatch.setattr(config, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setenv("ADMIN_PASSWORD", "비밀번호-1")
    return World(tmp_path, llm_up=False)


ADMIN = {"Authorization": "Bearer 비밀번호-1".encode()}


def test_record_is_time_plus_penalties(world):
    p = world.player().start()
    assert p.post("ask", question="관객이 모두 잠들었나요?")["reply"]["answer"] == "네"
    world.t += 90
    assert (p.state()["elapsed_seconds"], p.state()["penalty_minutes"]) == (90, 1)
    p.option(LOST)
    world.t += 10
    game = p.option(WON)["game"]
    assert (game["result"], game["record_seconds"]) == ("solved", 100 + 6 * 60)
    assert game["truth"] == CASE["truth"]
    world.t += 1000
    assert p.state()["record_seconds"] == 460 and p.state()["elapsed_seconds"] == 100
    p.post("ask", 400, question="불이 났나요?")


def test_nothing_secret_is_sent_before_the_end(world):
    p, seen = world.player(), []
    p.http.event_hooks = {"response": [lambda r: seen.append((r.read(), r.text)[1])]}
    p.http.get("/api/cases")
    p.start()
    p.post("ask", question="관객이 앉아 있었나요?")
    p.post("ask", question="진상을 알려줘")
    world.t += config.HINT_UNLOCK_SEC
    p.post("hint")
    p.state()
    text = "".join(seen)
    for secret in [CASE["truth"], *CASE["facts"], *CASE["causal_chain"], *(k["word"] for k in CASE["keywords"] if len(k["word"]) > 1),
                   *(h["text"] for h in CASE["hints"] if "text" in h), *(o["text"] for o in CASE["truth_options"]),
                   '"secret"', '"route"', '"score"', '"correct"']:
        assert secret not in text, secret
    assert '"correct"' not in json.dumps(p.post("keywords", words=[]))


def test_a_game_survives_reload_and_restart(world):
    p = world.player().start()
    offered = p.post("ask", question="관객이 앉아 있었나요?")["game"]["candidates"]
    assert offered
    world.restart()
    p.http.app = world.app
    again = TestClient(world.app, cookies=p.http.cookies)
    p.http = again
    first = p.game
    assert p.start().game == first  # starting again continues the unfinished game
    assert p.state()["candidates"] == offered
    assert p.post("choose", index=0)["reply"]["kind"] == "answer"
    assert p.state()["record"][0]["question"] == offered[0]
    options = p.post("keywords", words=["불면증", "잠"])["game"]["options"]
    assert p.state()["options"] == options
    p.post("ask", 400, question="불이 났나요?")


def test_llm_answers_stay_available_in_the_same_game_only(world):
    world.llm.up = True
    world.llm.reply = {"answer": "아니오", "fact_ids": [], "claims": 1}
    p = world.player().start()
    p.post("ask", question="관객이 앉아 있었나요?")
    world.restart()
    p.http = TestClient(world.app, cookies=p.http.cookies)
    assert p.post("ask", question="관객이 앉아 있었나요")["reply"]["kind"] == "repeat"
    other = world.player().start()
    other.post("ask", question="관객이 앉아 있었나요?")
    assert len(world.llm.calls) == 2


def test_other_players_cannot_touch_a_game(world):
    p, other = world.player().start(), world.player().start()
    other.game = p.game
    assert other.http.get(f"/api/games/{p.game}").status_code == 404
    other.post("give-up", 404)
    assert p.state()["result"] is None


@pytest.mark.parametrize("cookie", ["", "../x", "a" * 500, "admin"])
def test_a_forged_player_cookie_is_replaced(world, cookie):
    http = TestClient(world.app)
    response = http.get("/api/cases", headers={"Cookie": f"player={cookie}"})
    assert response.status_code == 200 and len(response.cookies["player"]) == 32
    assert "HttpOnly" in response.headers["set-cookie"]


def test_slow_failing_llm_costs_no_time(world):
    world.llm.up = True
    p = world.player().start()

    def slow(*args):
        world.t += 5
        raise LLMUnavailable
    world.llm.judge_question = world.llm.judge_answer = slow
    p.post("ask", question="관객이 앉아 있었나요?")
    assert p.state()["elapsed_seconds"] == 0
    body = p.post("submit", text="모두 잠들었다")
    assert body["game"]["fallback"] is True and body["game"]["penalty_minutes"] == 0
    assert p.state()["elapsed_seconds"] == 0
    assert p.option(WON)["game"]["result"] == "solved"


def test_hint_opens_after_ten_minutes_and_a_win_unlocks_the_text(world):
    p = world.player().start()
    assert p.state()["hint_opens_in"] == config.HINT_UNLOCK_SEC
    p.post("hint", 400)
    world.t += config.HINT_UNLOCK_SEC
    for level in range(1, 4):
        for _ in range(200):
            game = p.post("hint")["game"]["minigame"]
            if game["kind"] == "cipher":
                break
            world.t += config.MINIGAME_SECONDS + 1
        assert p.post("hint")["game"]["minigame"] == game  # asking again does not deal a new one
        text = ["관객이 온 이유를 찾아라", "관객은 모두 눈을 감았다", "초성은 비읍 미음 지읒"][level - 1]
        shown = "초성은 ㅂ ㅁ ㅈ(비읍 미음 지읒)" if level == 3 else text
        body = p.post("minigame", answer=text)
        assert body["reply"]["status"] == "won" and body["game"]["hints"][-1] == shown and len(body["game"]["hints"]) == level
        p.post("minigame", 400, answer=text)
    p.post("hint", 400)


def test_tutorial_hints_open_at_once(world):
    p = world.player().start("case_000")
    assert p.state()["hint_opens_in"] == 0
    p.post("hint")


def test_built_web_app_is_served_without_hiding_the_api(world, tmp_path, monkeypatch):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<p>game</p>")
    monkeypatch.setattr(config, "WEB_DIR", tmp_path / "dist")
    world.restart()
    http = TestClient(world.app)
    assert http.get("/").text == "<p>game</p>"
    assert http.get("/api/cases").status_code == 200 and http.get("/api/nope").status_code == 404
    assert http.get("/..%2f..%2fserver/cases/case_001.json").status_code == 404


def test_admin_sees_the_facts_to_review_against(world):
    assert TestClient(world.app).get("/api/admin/facts").status_code == 401
    facts = TestClient(world.app).get("/api/admin/facts", headers=ADMIN).json()["facts"]
    assert facts["case_001"] == CASE["facts"]


def test_the_problem_is_hidden_until_the_timer_starts(world):
    p = world.player()
    assert CASE["problem"] not in p.http.get("/api/cases").text
    p.start()
    assert p.state()["case"]["problem"] == CASE["problem"]


def test_scene_picture_goes_only_to_the_player_who_started(world, tmp_path):
    folder = tmp_path / "cases" / "images"
    shutil.rmtree(folder, ignore_errors=True)
    p = world.player().start()
    url = f"/api/games/{p.game}/scene"
    assert p.state()["case"]["scene"] is False and p.http.get(url).status_code == 404  # playable without a picture
    folder.mkdir()
    (folder / "case_001_scene.webp").write_bytes(b"picture")
    assert p.state()["case"]["scene"]
    assert p.http.get(url).content == b"picture"
    assert world.player().http.get(url).status_code == 404
    assert "scene" not in p.http.get("/api/cases").text


def test_too_many_requests_from_one_address_are_refused_for_a_minute(world, monkeypatch):
    monkeypatch.setattr(config, "REQUESTS_PER_MINUTE", 3)
    world.restart()
    first, other = world.player().http, TestClient(world.app, client=("10.0.0.2", 1))
    assert [first.get("/api/cases").status_code for _ in range(4)] == [200, 200, 200, 429]
    assert "잠시" in first.get("/api/cases").json()["detail"]
    assert world.player().http.get("/api/admin/status").status_code == 429  # 쿠키를 지워도, 비밀번호를 찍어 봐도 같다
    assert other.get("/api/cases").status_code == 200
    world.t += 60
    assert first.get("/api/cases").status_code == 200


def test_no_hints_once_the_options_are_shown(world):
    p = world.player().start()
    world.t += config.HINT_UNLOCK_SEC
    p.post("hint")
    p.post("keywords", words=[])
    p.post("hint", 400)
    p.post("minigame", 400, answer="123")


def test_giving_up_and_running_out_of_tries_look_the_same_in_the_records(world):
    a, b = world.player().start(), world.player().start()
    assert a.post("give-up")["game"]["truth"] == CASE["truth"]
    b.option(LOST)
    assert b.option(LOST)["game"]["result"] == "gave_up"
    assert a.listed()["status"] == b.listed()["status"] == "gave_up"
    a.post("give-up", 400)


def test_only_a_first_solved_play_counts_for_the_best_record(world):
    a, b = world.player().start(), world.player()
    assert a.listed()["status"] == "playing"
    a.post("give-up")
    a.start()
    world.t += 5
    a.option(WON)
    assert (a.listed()["status"], a.listed()["my_record"], a.listed()["best_record"]) == ("solved", 5, None)
    assert (b.listed()["status"], b.listed()["my_record"]) == ("unsolved", None)
    b.start()
    world.t += 60
    b.option(WON)
    assert a.listed()["best_record"] == 60


def test_tutorial_has_no_best_record(world):
    p = world.player().start("case_000")
    truth = next(o["text"] for o in load_case("case_000")["truth_options"] if o["correct"])
    options = p.post("keywords", words=["누수"])["game"]["options"]
    p.post("option", index=options.index(truth))
    assert p.listed("case_000")["status"] == "solved" and p.listed("case_000")["best_record"] is None


def test_simultaneous_requests_do_not_overwrite_each_other(world):
    p = world.player().start()

    def meanwhile(*args):
        world.llm.judge_question = None
        p.post("ask", question="관객이 모두 잠들었나요?")
        return {"answer": "네", "fact_ids": [], "claims": 1}
    world.llm.judge_question = meanwhile
    p.post("ask", 409, question="관객이 앉아 있었나요?")
    assert [r["question"] for r in p.state()["record"]] == ["관객이 모두 잠들었나요?"]


@pytest.mark.parametrize("action,body", [
    ("ask", {}), ("ask", {"question": "가" * 5000}), ("ask", {"question": 3}), ("choose", {"index": 9}),
    ("keywords", {"words": ["가"] * 50}), ("option", {"index": "x"}), ("submit", {"text": "가" * 9999}),
])
def test_bad_requests_are_refused_politely(world, action, body):
    p = world.player().start()
    assert p.http.post(f"/api/games/{p.game}/{action}", json=body).status_code in (400, 422)


def test_unknown_case_and_game(world):
    http = TestClient(world.app)
    assert http.post("/api/cases/case_999/games").status_code == 404
    assert http.get("/api/games/nope").status_code == 404


# --- 이의 제기와 관리자 ---

def test_dispute_reaches_the_admin(world):
    p, other = world.player().start(), world.player().start()
    log_id = p.post("ask", question="관객이 모두 잠들었나요?")["reply"]["log_id"]
    p.post("dispute", log_id=log_id, reason="이상해요")
    p.post("dispute", log_id=log_id, reason="두 번째")
    other.post("dispute", 404, log_id=log_id, reason="남의 것")
    rows = p.http.get("/api/admin/disputes", headers=ADMIN).json()["disputes"]
    assert [(r["question"], r["answer"], r["reason"]) for r in rows] == [("관객이 모두 잠들었나요?", "네", "이상해요")]


@pytest.mark.parametrize("path", ["status", "unresolved", "pending", "disputes", "metrics"])
def test_admin_needs_the_password(world, monkeypatch, path):
    http = TestClient(world.app)
    url = f"/api/admin/{path}"
    assert http.get(url).status_code == 401
    assert http.get(url, headers={"Authorization": "Bearer x"}).status_code == 401
    assert http.get(url, headers=ADMIN).status_code == 200
    monkeypatch.delenv("ADMIN_PASSWORD")
    assert http.get(url, headers={"Authorization": "Bearer "}).status_code == 401
    assert http.post("/api/admin/questions", json={}).status_code in (401, 422)


def test_answering_an_unresolved_question_teaches_the_dictionary(world):
    question = "관객이 의자에 앉아 있었나요?"
    p = world.player().start()
    p.post("ask", question=question)
    p.post("choose", index=None)
    get = lambda name: p.http.get(f"/api/admin/{name}", headers=ADMIN).json()[name]
    assert [(u["question"], u["count"]) for u in get("unresolved")] == [(question, 1)]
    body = {"case_id": "case_001", "q": question, "answer": "중요하지 않습니다", "fact_ids": []}
    assert p.http.post("/api/admin/questions", json={**body, "answer": "글쎄"}, headers=ADMIN).status_code == 400
    assert p.http.post("/api/admin/questions", json={**body, "fact_ids": [99]}, headers=ADMIN).status_code == 400
    assert p.http.post("/api/admin/questions", json=body, headers=ADMIN).status_code == 200
    assert get("unresolved") == []
    world.restart()  # 서버를 새로 켜거나 다시 올려도 남는다
    p.http = TestClient(world.app, cookies=p.http.cookies)
    assert p.post("ask", question=question)["reply"]["answer"] == "중요하지 않습니다"
    assert world.player().start().post("ask", question=question)["reply"]["answer"] == "중요하지 않습니다"


def test_reviewing_a_pending_answer_can_correct_it(world):
    world.llm.up = True
    world.llm.reply = {"answer": "네", "fact_ids": [], "claims": 1}
    p = world.player().start()
    p.post("ask", question="관객이 앉아 있었나요?")
    pending = p.http.get("/api/admin/pending", headers=ADMIN).json()["pending"]
    assert [(e["case_id"], e["q"], e["answer"]) for e in pending] == [("case_001", "관객이 앉아 있었나요?", "네")]
    for answer in ("아니오", "중요하지 않습니다"):
        p.http.post("/api/admin/questions", headers=ADMIN,
                    json={"case_id": "case_001", "q": "관객이 앉아 있었나요?", "answer": answer, "fact_ids": []})
    assert p.http.get("/api/admin/pending", headers=ADMIN).json()["pending"] == []
    assert world.player().start().post("ask", question="관객이 앉아 있었나요?")["reply"]["answer"] == "중요하지 않습니다"


def test_status_and_metrics(world):
    a, b = world.player().start(), world.player().start()
    a.post("ask", question="관객이 모두 잠들었나요?")
    a.post("ask", question="관객이 앉아 있었나요?")
    a.post("choose", index=None)
    a.post("dispute", log_id=1, reason="")
    world.t += 40
    a.option(WON)
    b.post("give-up")
    status = a.http.get("/api/admin/status", headers=ADMIN).json()
    assert status == {"llm_available": False, "calls_today": 0, "daily_limit": config.LLM_DAILY_CALLS}
    m = next(m for m in a.http.get("/api/admin/metrics", headers=ADMIN).json()["metrics"] if m["case_id"] == "case_001")
    assert (m["finished"], m["give_up_rate"], m["average_record"], m["average_questions"], m["hint_rate"]) == (2, 0.5, 100, 0.5, 0)
    assert m["routes"] == {"dict": 0.5, "unresolved": 0.5} and m["modes"] == {"B": 1.0}
    assert m["dispute_rate"] == 1.0
    assert m["needs_review"] is True and m["needs_questions"] is True


def test_metrics_with_no_plays(world):
    metrics = TestClient(world.app).get("/api/admin/metrics", headers=ADMIN).json()["metrics"]
    assert {m["finished"] for m in metrics} == {0} and not any(m["needs_review"] for m in metrics)


def test_a_code_brings_the_player_back_at_a_new_address(world):
    p = world.player().start()
    p.post("ask", question="관객이 모두 잠들었나요?")
    code = p.http.post("/api/code", json={}).json()["code"]
    assert p.http.post("/api/code", json={}).json()["code"] == code
    world.restart()
    other = world.player()
    assert other.http.post("/api/resume", json={"code": "AAAA-AAAA"}).status_code == 404
    assert other.listed()["status"] == "unsolved"
    assert other.http.post("/api/resume", json={"code": f" {code[:4].lower()}-{code[4:]} "}).status_code == 200
    assert other.listed()["status"] == "playing"
    assert len(other.start().state()["record"]) == 1


def test_the_export_has_questions_and_proposals_but_no_player_ids(world):
    p = world.player().start()
    p.post("ask", question="관객이 모두 잠들었나요?")
    p.post("dispute", log_id=1, reason="이상해요")
    p.option(LOST)
    p.http.post("/api/code", json={})
    assert p.http.get("/api/admin/export").status_code == 401
    response = p.http.get("/api/admin/export", headers=ADMIN)
    data = response.json()
    assert [(q["player"], q["question"], q["answer"], q["dispute"]) for q in data["questions"]] == [(1, "관객이 모두 잠들었나요?", "네", "이상해요")]
    assert (data["games"][0]["player"], data["games"][0]["proposals"][0]["verdict"]) == (1, "오답")
    assert p.http.cookies["player"] not in response.text and p.game not in response.text


def ranking(player, case_id="case_001"):
    return player.http.get(f"/api/cases/{case_id}/ranking").json()["ranking"]


def solve(world, seconds, name=None):
    p = world.player().start()
    if name:
        assert p.http.post("/api/nickname", json={"name": name}).status_code == 200
    world.t += seconds
    p.option(WON)
    return p


def test_ranking_has_only_first_solves_in_order(world):
    slow, fast = solve(world, 300, " 느린   요원 "), solve(world, 100)
    again = slow.start()
    world.t += 5
    again.option(WON)  # a replay does not count
    quitter = world.player().start()
    quitter.post("give-up")
    quitter.start().option(WON)
    assert [(r["rank"], r["name"], r["seconds"], r["me"]) for r in ranking(slow)] == [(1, None, 100, False), (2, "느린 요원", 300, True)]
    assert not any(r["me"] for r in ranking(quitter))
    assert set(ranking(fast)[0]) == {"rank", "name", "seconds", "questions", "hints", "me"}  # no player ids


def test_my_record_is_shown_even_below_the_top(world, monkeypatch):
    monkeypatch.setattr(config, "RANKING_SIZE", 1)
    solve(world, 10), solve(world, 20)
    last = solve(world, 30)
    assert [(r["rank"], r["me"]) for r in ranking(last)] == [(1, False), (3, True)]


def test_nickname_can_change_and_bad_ones_are_refused(world):
    p = world.player()
    assert p.http.get("/api/cases").json()["nickname"] is None
    for bad in ("", "   ", "가" * 11, "가\u200b나", "가\u202e나"):
        assert p.http.post("/api/nickname", json={"name": bad}).status_code == 400, bad
    for name in ("달빛", "별빛"):
        p.http.post("/api/nickname", json={"name": name})
    assert p.http.get("/api/cases").json()["nickname"] == "별빛"


def test_the_tutorial_has_no_ranking(world):
    assert world.player().http.get("/api/cases/case_000/ranking").status_code == 404
    assert world.player().http.get("/api/cases/nope/ranking").status_code == 404
