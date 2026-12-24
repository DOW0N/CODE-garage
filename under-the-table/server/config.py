"""게임 설정값. 숫자를 바꿀 때는 이 파일만 고친다."""
from pathlib import Path

ROOT = Path(__file__).parent
CASES_DIR = ROOT / "cases"
MODEL_DIR = ROOT / "models" / "ko-sroberta-multitask"
DB_PATH = ROOT / "data" / "game.db"

QUESTION_PENALTY_MIN = 1
WRONG_ANSWER_PENALTY_MIN = 5

MAX_QUESTION_CHARS = 100
MAX_CLAIMS = 2
MAX_KEYWORD_CHARS = 15
MAX_ANSWER_CHARS = 500
PENDING_PER_PLAYER_PER_DAY = 20
CANDIDATE_COUNT = 3

# 유사도 기준. 모델마다 다르므로 모델이나 사전을 바꾸면 tools/measure.py로 다시 정한다.
SIM_A = 0.80  # 이상이면 사전 답변으로 확정
SIM_B = 0.50  # 이상이면 후보 질문으로 제시
SIM_SAME = 0.85  # 이상이면 같은 질문의 다른 말투로 본다 (반복 질문, 후보 중복 제거)
CONFLICT_MARGIN = 0.10  # 1위와 이 차이 안에 답이 다른 질문이 있으면 확정하지 않는다

LLM_MODEL = "gemini-3.8-flash"
LLM_TIMEOUT_SEC = 5
LLM_MAKE_TIMEOUT_SEC = 120  # 질문 사전 제작용
LLM_DAILY_CALLS = 200
LLM_RETRY_SEC = 600
