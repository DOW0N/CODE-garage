import json
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import config

CODE_LETTERS = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # 헷갈리는 0·O, 1·I·L은 뺐다

SCHEMA = """
create table if not exists judge_log (
  id integer primary key, at real not null, case_id text not null, player_id text not null,
  question text not null, answer text, route text not null, score real, fact_ids text not null);
create table if not exists pending_questions (
  id integer primary key, day text not null, case_id text not null, player_id text not null, entry text not null);
create table if not exists games (
  id text primary key, player_id text not null, case_id text not null, mode text not null, first_play integer not null,
  started_at real not null, finished_at real, result text, seconds integer,
  questions integer not null default 0, hints integer not null default 0, state text not null,
  version integer not null default 0);
create unique index if not exists one_open_game on games (player_id, case_id) where finished_at is null;
create table if not exists disputes (log_id integer primary key, at real not null, reason text not null);
create table if not exists reviewed_questions (
  case_id text not null, question text not null, entry text not null, primary key (case_id, question));
create table if not exists player_codes (player_id text primary key, code text not null unique);
create table if not exists nicknames (player_id text primary key, name text not null);
create table if not exists llm_calls (day text primary key, count integer not null);
"""


class Store:
    def __init__(self, path, now=time.time):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.now, self._local = path, now, threading.local()
        self.db.execute("pragma journal_mode=wal")
        self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        """스레드마다 연결을 따로 둔다. 연결 하나를 나눠 쓰면 서로의 작업이 섞여 저장된다."""
        if not hasattr(self._local, "db"):
            self._local.db = sqlite3.connect(self.path)
            self._local.db.row_factory = sqlite3.Row
        return self._local.db

    def _rows(self, sql: str, *args) -> list[dict]:
        return [dict(row) for row in self.db.execute(sql, args)]

    def _day(self, zone: str) -> str:
        return datetime.fromtimestamp(self.now(), ZoneInfo(zone)).date().isoformat()

    def log(self, *, case_id, player_id, question, answer, route, score, fact_ids) -> int:
        """route: dict | llm | candidate | unresolved. 미해결 질문은 route = 'unresolved'로 모아 본다."""
        with self.db:
            return self.db.execute(
                "insert into judge_log (at, case_id, player_id, question, answer, route, score, fact_ids)"
                " values (?,?,?,?,?,?,?,?)",
                (self.now(), case_id, player_id, question, answer, route, score, json.dumps(fact_ids))).lastrowid

    def add_pending(self, case_id: str, player_id: str, entry: dict) -> bool:
        day = self._day("Asia/Seoul")
        with self.db:
            (count,) = self.db.execute(
                "select count(*) from pending_questions where day=? and case_id=? and player_id=?",
                (day, case_id, player_id)).fetchone()
            if count >= config.PENDING_PER_PLAYER_PER_DAY:
                return False
            self.db.execute("insert into pending_questions (day, case_id, player_id, entry) values (?,?,?,?)",
                            (day, case_id, player_id, json.dumps(entry, ensure_ascii=False)))
        return True

    def pending(self, case_id: str) -> list[dict]:
        rows = self.db.execute("select entry from pending_questions where case_id=? order by id", (case_id,))
        return [json.loads(entry) for (entry,) in rows]

    def save_reviewed(self, case_id: str, question: str, entry: dict) -> None:
        """관리자가 확정한 답. 사건 파일은 서버를 다시 올릴 때 덮이므로 기록과 함께 둔다. question은 정리한 글이다."""
        with self.db:
            self.db.execute("insert or replace into reviewed_questions values (?,?,?)",
                            (case_id, question, json.dumps(entry, ensure_ascii=False)))

    def reviewed(self, case_id: str) -> dict[str, dict]:
        return {r["question"]: json.loads(r["entry"])
                for r in self._rows("select question, entry from reviewed_questions where case_id=?", case_id)}

    # Gemini의 하루 할당량은 태평양 시간 자정에 초기화된다
    def count_llm_call(self) -> None:
        with self.db:
            self.db.execute("insert into llm_calls values (?, 1) on conflict (day) do update set count = count + 1",
                            (self._day("America/Los_Angeles"),))

    def llm_calls_today(self) -> int:
        row = self.db.execute("select count from llm_calls where day=?", (self._day("America/Los_Angeles"),)).fetchone()
        return row[0] if row else 0

    # --- 판 ---

    def start_game(self, player_id: str, case_id: str, mode: str, state: dict) -> dict:
        """끝나지 않은 판이 있으면 그 판을, 없으면 새 판을 돌려준다."""
        with self.db:
            self.db.execute(
                "insert or ignore into games (id, player_id, case_id, mode, first_play, started_at, state)"
                " values (?,?,?,?, not exists (select 1 from games where player_id=? and case_id=?), ?,?)",
                (uuid.uuid4().hex, player_id, case_id, mode, player_id, case_id, self.now(),
                 json.dumps(state, ensure_ascii=False)))
        return self._rows("select * from games where player_id=? and case_id=? and finished_at is null",
                          player_id, case_id)[0]

    def game(self, game_id: str, player_id: str) -> dict | None:
        rows = self._rows("select * from games where id=? and player_id=?", game_id, player_id)
        return rows[0] if rows else None

    def save_game(self, row: dict, state: dict) -> bool:
        """읽은 뒤 다른 요청이 먼저 저장했으면 저장하지 않고 False를 돌려준다."""
        with self.db:
            return self.db.execute(
                "update games set finished_at=?, result=?, seconds=?, questions=?, hints=?, state=?, version=version+1"
                " where id=? and version=?",
                (row["finished_at"], row["result"], row["seconds"], row["questions"], row["hints"],
                 json.dumps(state, ensure_ascii=False), row["id"], row["version"])).rowcount == 1

    def player_games(self, player_id: str) -> list[dict]:
        return self._rows("select case_id, result, seconds from games where player_id=?", player_id)

    def best_records(self) -> dict[str, int]:
        return {r["case_id"]: r["best"] for r in self._rows(
            "select case_id, min(seconds) best from games where first_play and result='solved' group by case_id")}

    def set_nickname(self, player_id: str, name: str) -> None:
        with self.db:
            self.db.execute("insert or replace into nicknames values (?,?)", (player_id, name))

    def nickname(self, player_id: str) -> str | None:
        rows = self._rows("select name from nicknames where player_id=?", player_id)
        return rows[0]["name"] if rows else None

    def ranking(self, case_id: str, player_id: str) -> list[dict]:
        """첫 플레이에 해결한 기록만 잰다. 순위 밖이어도 내 기록은 넣는다."""
        rows = self._rows(
            "select rank, seconds, questions, hints, name, r.player_id=? me from ("
            " select *, rank() over (order by seconds) rank from games where case_id=? and first_play and result='solved') r"
            " left join nicknames n on n.player_id = r.player_id where rank <= ? or me order by rank, finished_at",
            player_id, case_id, config.RANKING_SIZE)
        return [{**row, "me": bool(row["me"])} for row in rows]

    # --- 이어하기 코드 ---

    def player_code(self, player_id: str) -> str:
        with self.db:
            self.db.execute("insert or ignore into player_codes values (?,?)",
                            (player_id, "".join(secrets.choice(CODE_LETTERS) for _ in range(8))))
        return self._rows("select code from player_codes where player_id=?", player_id)[0]["code"]

    def player_of(self, code: str) -> str | None:
        rows = self._rows("select player_id from player_codes where code=?", code)
        return rows[0]["player_id"] if rows else None

    # --- 이의 제기와 관리자 ---

    def export(self) -> dict:
        """플레이 기록 전부. 플레이어 번호는 그대로 쿠키 값이라 순번으로 바꾼다."""
        games = self._rows("select * from games order by started_at")
        log = self._rows("select l.*, d.reason dispute from judge_log l left join disputes d on d.log_id = l.id order by l.id")
        names: dict[str, int] = {}
        for row in [*games, *log]:
            row["player"] = names.setdefault(row.pop("player_id"), len(names) + 1)
        for game in games:
            del game["id"], game["version"]
            game["proposals"] = json.loads(game.pop("state")).get("proposals", [])
        return {"games": games, "questions": log}

    def dispute(self, log_id: int, player_id: str, reason: str) -> bool:
        with self.db:
            if not self.db.execute("select 1 from judge_log where id=? and player_id=? and answer is not null",
                                   (log_id, player_id)).fetchone():
                return False
            self.db.execute("insert or ignore into disputes values (?,?,?)", (log_id, self.now(), reason))
        return True

    def disputes(self) -> list[dict]:
        return self._rows("select d.at, d.reason, l.id log_id, l.case_id, l.question, l.answer, l.route, l.score, l.fact_ids"
                          " from disputes d join judge_log l on l.id = d.log_id order by d.at desc")

    def unresolved(self) -> list[dict]:
        return self._rows("select case_id, question, count(*) count, max(at) last_at from judge_log"
                          " where route='unresolved' group by case_id, question order by count desc, last_at desc")

    def case_metrics(self, case_id: str) -> dict:
        def share(sql):
            counts = {r["name"]: r["n"] for r in self._rows(sql, case_id)}
            return {name: n / sum(counts.values()) for name, n in counts.items()}

        games = self._rows(
            "select count(*) finished, avg(result='gave_up') give_up_rate, avg(case when result='solved' then seconds end)"
            " average_record, avg(questions) average_questions, avg(hints > 0) hint_rate"
            " from games where case_id=? and finished_at is not null", case_id)[0]
        disputed = self._rows("select avg(d.log_id is not null) rate from judge_log l left join disputes d on d.log_id = l.id"
                              " where l.case_id=? and l.answer is not null", case_id)[0]["rate"]
        return {**games, "dispute_rate": disputed,
                "routes": share("select route name, count(*) n from judge_log where case_id=? group by route"),
                "modes": share("select mode name, count(*) n from games where case_id=? and finished_at is not null group by mode")}
