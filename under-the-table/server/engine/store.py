import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import config

SCHEMA = """
create table if not exists judge_log (
  id integer primary key, at real not null, case_id text not null, player_id text not null,
  question text not null, answer text, route text not null, score real, fact_ids text not null);
create table if not exists pending_questions (
  id integer primary key, day text not null, case_id text not null, player_id text not null, entry text not null);
create table if not exists llm_calls (day text primary key, count integer not null);
"""


class Store:
    def __init__(self, path, now=time.time):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db, self.now = sqlite3.connect(path), now
        self.db.executescript(SCHEMA)

    def _day(self, zone: str) -> str:
        return datetime.fromtimestamp(self.now(), ZoneInfo(zone)).date().isoformat()

    def log(self, *, case_id, player_id, question, answer, route, score, fact_ids) -> None:
        """route: dict | llm | candidate | unresolved. 미해결 질문은 route = 'unresolved'로 모아 본다."""
        with self.db:
            self.db.execute(
                "insert into judge_log (at, case_id, player_id, question, answer, route, score, fact_ids)"
                " values (?,?,?,?,?,?,?,?)",
                (self.now(), case_id, player_id, question, answer, route, score, json.dumps(fact_ids)))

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

    # Gemini의 하루 할당량은 태평양 시간 자정에 초기화된다
    def count_llm_call(self) -> None:
        with self.db:
            self.db.execute("insert into llm_calls values (?, 1) on conflict (day) do update set count = count + 1",
                            (self._day("America/Los_Angeles"),))

    def llm_calls_today(self) -> int:
        row = self.db.execute("select count from llm_calls where day=?", (self._day("America/Los_Angeles"),)).fetchone()
        return row[0] if row else 0
