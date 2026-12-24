"""게임 설정값. 숫자를 바꿀 때는 이 파일만 고친다."""
from pathlib import Path

ROOT = Path(__file__).parent
CASES_DIR = ROOT / "cases"
MODEL_DIR = ROOT / "models" / "multilingual-e5-small"
DB_PATH = ROOT / "data" / "game.db"

QUESTION_PENALTY_MIN = 1
WRONG_ANSWER_PENALTY_MIN = 5

MAX_QUESTION_CHARS = 100
MAX_CLAIMS = 2
MAX_KEYWORD_CHARS = 15
MAX_ANSWER_CHARS = 500
PENDING_PER_PLAYER_PER_DAY = 20
CANDIDATE_COUNT = 3

# 유사도 기준. tools/measure.py 결과를 보고 정한다.
SIM_A = 0.93
SIM_B = 0.88
CONFLICT_MARGIN = 0.01

LLM_MODEL = "gemini-3.8-flash"
LLM_TIMEOUT_SEC = 5
LLM_DAILY_CALLS = 200
LLM_RETRY_SEC = 600
