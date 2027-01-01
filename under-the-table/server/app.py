"""게임 서버: uvicorn app:create_app --factory"""
import hmac
import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from engine.cases import (ANSWERS, RuleError, load_case, load_questions, scene_path)
from engine.embed import embed as real_embed
from engine.judge import Game
from engine.llm import LLM
from engine.matcher import Matcher, normalize
from engine.session import Session
from engine.store import Store

YEAR = 365 * 24 * 3600


# 길이 상한은 과한 요청을 막는 용도다. 게임 규칙에 따른 제한과 안내는 엔진이 한다
class Question(BaseModel):
    question: str = Field(max_length=1000)


class Choice(BaseModel):
    index: int | None


class Text(BaseModel):
    text: str = Field(max_length=2000)


class Words(BaseModel):
    words: list[Annotated[str, Field(max_length=100)]] = Field(max_length=10)


class Option(BaseModel):
    index: int


class Answer(BaseModel):
    answer: str = Field(max_length=200)


class Dispute(BaseModel):
    log_id: int = Field(ge=1, lt=2**63)
    reason: str = Field(default="", max_length=500)


class Nickname(BaseModel):
    name: str = Field(max_length=100)


class Code(BaseModel):
    code: str = Field(max_length=50)


class Reviewed(BaseModel):
    case_id: str
    q: str = Field(min_length=2, max_length=config.MAX_QUESTION_CHARS)
    answer: str
    fact_ids: list[int]


def remember(request: Request, response: Response, player_id: str) -> None:
    response.set_cookie("player", player_id, max_age=YEAR, httponly=True, samesite="lax", secure=request.url.scheme == "https")


def player(request: Request, response: Response) -> str:
    """로그인 없이 익명 쿠키로 구분한다."""
    found = request.cookies.get("player", "")
    if re.fullmatch(r"[0-9a-f]{32}", found):
        return found
    new = uuid.uuid4().hex
    remember(request, response, new)
    return new


def admin(request: Request) -> None:
    password = os.environ.get("ADMIN_PASSWORD", "")
    # 헤더는 latin-1로 읽히므로 원래 바이트로 되돌려 비교한다
    given = request.headers.get("authorization", "").encode("latin-1")
    if not password or not hmac.compare_digest(given, f"Bearer {password}".encode()):
        raise HTTPException(401, "관리자 비밀번호가 필요합니다")


Player = Annotated[str, Depends(player)]


def create_app(db_path=None, embed=real_embed, llm=None, now=time.time) -> FastAPI:
    app = FastAPI(title="언더 더 테이블", openapi_url=None)
    store = Store(db_path or config.DB_PATH, now)
    llm = llm or LLM(store, now=now)
    cases = {p.stem: load_case(p.stem) for p in sorted(config.CASES_DIR.glob("case_???.json"))}

    def build_matcher(case_id: str) -> Matcher:
        reviewed = store.reviewed(case_id)
        entries = [e for e in load_questions(case_id) if normalize(e["q"]) not in reviewed]
        return Matcher(cases[case_id], [*entries, *reviewed.values()], embed)

    matchers = {case_id: build_matcher(case_id) for case_id in cases}
    dictionary_lock = threading.Lock()

    requests, minute = Counter(), 0

    @app.middleware("http")
    async def limit_requests(request: Request, call_next):
        """쿠키는 지우면 그만이라 접속 주소로 센다. shortcut: 이 프로세스의 메모리에만 센다, 서버를 여러 개로 늘리면 공유 저장소로 옮긴다"""
        nonlocal minute
        if request.url.path.startswith("/api/"):
            if minute != int(now() // 60):
                minute = int(now() // 60)
                requests.clear()
            address = request.client.host if request.client else ""
            requests[address] += 1
            if requests[address] > config.REQUESTS_PER_MINUTE:
                return JSONResponse({"detail": "요청이 너무 많습니다. 잠시 뒤에 다시 시도해 주세요"}, 429)
        return await call_next(request)

    @app.exception_handler(RuleError)
    def broken_rule(request, error):
        return JSONResponse({"detail": str(error)}, 400)

    def session(row: dict) -> Session:
        case_id = row["case_id"]
        return Session(row, json.loads(row["state"]), Game(cases[case_id], matchers[case_id], llm, store, row["player_id"]), now)

    def find(game_id: str, player_id: str) -> Session:
        row = store.game(game_id, player_id)
        if row is None or row["case_id"] not in cases:
            raise HTTPException(404, "없는 판입니다")
        return session(row)

    def act(game_id: str, player_id: str, action) -> dict:
        current = find(game_id, player_id)
        reply = action(current)
        if not store.save_game(current.row, current.dump()):
            raise HTTPException(409, "다른 요청을 처리하는 중입니다. 다시 시도해 주세요")
        return {"reply": reply, "game": current.view()}

    # --- 플레이어 ---

    @app.get("/api/cases")
    def list_cases(player_id: Player):
        mine, best = store.player_games(player_id), store.best_records()

        def item(case):
            games = [g for g in mine if g["case_id"] == case["id"]]
            results = {g["result"] for g in games}
            status = ("playing" if None in results else "solved" if "solved" in results
                      else "gave_up" if games else "unsolved")
            ranked = case["difficulty"] != "tutorial"
            # 상황 문장은 판을 시작해 타이머가 흐를 때 공개한다
            return {**{k: case[k] for k in ("id", "title", "difficulty")}, "status": status,
                    "my_record": min((g["seconds"] for g in games if g["result"] == "solved"), default=None),
                    "best_record": best.get(case["id"]) if ranked else None}
        return {"cases": [item(case) for case in cases.values()], "nickname": store.nickname(player_id)}

    @app.get("/api/cases/{case_id}/ranking")
    def ranking(case_id: str, player_id: Player):
        if case_id not in cases or cases[case_id]["difficulty"] == "tutorial":
            raise HTTPException(404, "순위표가 없는 사건입니다")
        return {"ranking": store.ranking(case_id, player_id), "nickname": store.nickname(player_id)}

    @app.post("/api/nickname")
    def nickname(body: Nickname, player_id: Player):
        name = " ".join(body.name.split())
        if not 0 < len(name) <= config.MAX_NICKNAME_CHARS or not name.isprintable():
            raise HTTPException(400, f"별명은 1~{config.MAX_NICKNAME_CHARS}자로 써 주세요")
        store.set_nickname(player_id, name)
        return {"nickname": name}

    @app.post("/api/cases/{case_id}/games")
    def start(case_id: str, player_id: Player):
        if case_id not in cases:
            raise HTTPException(404, "없는 사건입니다")
        game = Game(cases[case_id], matchers[case_id], llm, store, player_id)
        return {"game": session(store.start_game(player_id, case_id, game.mode, {"game": game.dump()})).view()}

    @app.get("/api/games/{game_id}")
    def show(game_id: str, player_id: Player):
        return {"game": find(game_id, player_id).view()}

    @app.get("/api/games/{game_id}/scene")
    def scene(game_id: str, player_id: Player):
        """그림도 상황 문장처럼 판을 시작한 플레이어에게만 보낸다."""
        path = scene_path(find(game_id, player_id).game.case)
        if path is None:
            raise HTTPException(404, "아직 그림이 없습니다")
        return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/games/{game_id}/ask")
    def ask(game_id: str, body: Question, player_id: Player):
        return act(game_id, player_id, lambda s: s.ask(body.question))

    @app.post("/api/games/{game_id}/choose")
    def choose(game_id: str, body: Choice, player_id: Player):
        return act(game_id, player_id, lambda s: s.choose(body.index))

    @app.post("/api/games/{game_id}/submit")
    def submit(game_id: str, body: Text, player_id: Player):
        return act(game_id, player_id, lambda s: s.submit(body.text))

    @app.post("/api/games/{game_id}/keywords")
    def keywords(game_id: str, body: Words, player_id: Player):
        return act(game_id, player_id, lambda s: s.keywords(body.words))

    @app.post("/api/games/{game_id}/option")
    def option(game_id: str, body: Option, player_id: Player):
        return act(game_id, player_id, lambda s: s.option(body.index))

    @app.post("/api/games/{game_id}/hint")
    def hint(game_id: str, player_id: Player):
        return act(game_id, player_id, Session.hint)

    @app.post("/api/games/{game_id}/minigame")
    def minigame(game_id: str, body: Answer, player_id: Player):
        return act(game_id, player_id, lambda s: s.answer_minigame(body.answer))

    @app.post("/api/games/{game_id}/give-up")
    def give_up(game_id: str, player_id: Player):
        return act(game_id, player_id, Session.give_up)

    @app.post("/api/games/{game_id}/dispute")
    def dispute(game_id: str, body: Dispute, player_id: Player):
        find(game_id, player_id)
        if not store.dispute(body.log_id, player_id, body.reason):
            raise HTTPException(404, "이의를 제기할 답변을 찾지 못했습니다")
        return {"ok": True}

    @app.post("/api/code")
    def my_code(player_id: Player):
        return {"code": store.player_code(player_id)}

    @app.post("/api/resume")
    def resume(body: Code, request: Request, response: Response):
        """쿠키는 접속 주소마다 따로라, 주소가 바뀌거나 다른 기기로 옮기면 코드로 같은 플레이어를 찾는다."""
        found = store.player_of(re.sub(r"[^0-9A-Z]", "", body.code.upper()))
        if found is None:
            raise HTTPException(404, "없는 코드입니다. 다시 확인해 주세요")
        remember(request, response, found)
        return {"ok": True}

    # --- 관리자 ---

    def unknown(case_id: str, question: str) -> bool:
        """검수가 끝난(사전에 있는) 질문은 할 일 목록에서 뺀다."""
        return case_id in cases and normalize(question) not in {normalize(e["q"]) for e in matchers[case_id].entries}

    @app.get("/api/admin/status", dependencies=[Depends(admin)])
    def llm_status():
        return {"llm_available": llm.available(), "calls_today": store.llm_calls_today(), "daily_limit": config.LLM_DAILY_CALLS}

    @app.get("/api/admin/facts", dependencies=[Depends(admin)])
    def facts():
        return {"facts": {case_id: case["facts"] for case_id, case in cases.items()}}

    @app.get("/api/admin/unresolved", dependencies=[Depends(admin)])
    def unresolved():
        return {"unresolved": [u for u in store.unresolved() if unknown(u["case_id"], u["question"])]}

    @app.get("/api/admin/pending", dependencies=[Depends(admin)])
    def pending():
        return {"pending": [{"case_id": c, **e} for c in cases for e in store.pending(c) if unknown(c, e["q"])]}

    @app.get("/api/admin/disputes", dependencies=[Depends(admin)])
    def disputes():
        return {"disputes": store.disputes()}

    @app.get("/api/admin/export", dependencies=[Depends(admin)])
    def export():
        return store.export()

    @app.get("/api/admin/metrics", dependencies=[Depends(admin)])
    def metrics():
        def item(case_id):
            m = store.case_metrics(case_id)
            return {"case_id": case_id, **m,
                    "needs_review": max(m["give_up_rate"] or 0, m["dispute_rate"] or 0) > config.REVIEW_RATE,
                    "needs_questions": m["routes"].get("unresolved", 0) > config.UNRESOLVED_RATE}
        return {"metrics": [item(case_id) for case_id in cases]}

    @app.post("/api/admin/questions", dependencies=[Depends(admin)])
    def review_question(body: Reviewed):
        """미해결 질문에 답을 달거나 검수 전 답변을 확정한다. 이미 있는 질문이면 답을 바꾼다."""
        if body.case_id not in cases:
            raise HTTPException(404, "없는 사건입니다")
        if body.answer not in ANSWERS or not set(body.fact_ids) <= set(range(1, len(cases[body.case_id]["facts"]) + 1)):
            raise HTTPException(400, "답변이나 사실 번호가 올바르지 않습니다")
        entry = {"q": body.q, "answer": body.answer, "fact_ids": body.fact_ids, "status": "verified", "source": "manual"}
        with dictionary_lock:
            store.save_reviewed(body.case_id, normalize(body.q), entry)
            matchers[body.case_id] = build_matcher(body.case_id)
        return {"entry": entry}

    if config.WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=config.WEB_DIR, html=True))

    return app
