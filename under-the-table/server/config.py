"""게임 설정값. 숫자를 바꿀 때는 이 파일만 고친다."""
from pathlib import Path

ROOT = Path(__file__).parent
CASES_DIR = ROOT / "cases"
MODEL_DIR = ROOT / "models" / "ko-sroberta-multitask"
WEB_DIR = ROOT.parent / "web" / "dist"  # npm run build 결과
# 모든 그림 지시문 끝에 그대로 붙이는 시리즈 화풍
IMAGE_STYLE = ("Style: 1980s-90s retro Japanese shoujo manga / city pop illustration, clean uniform line art, "
               "flat cel shading with minimal gradients, warm cream, beige and gold base palette with deep wine red "
               "and teal accents, moderate saturation, detailed classic interior backgrounds (gold moldings, wall "
               "sconces, checkered floors), cinematic wide-angle composition, 16:9, no text, no logos.")
# 폰에서는 양옆이 잘리고, 힌트 상자가 아래쪽을 가린다
IMAGE_LAYOUT = "Keep the main subject near the center of the frame and leave the lower quarter simple and uncluttered."
DB_PATH = ROOT / "data" / "game.db"

QUESTION_PENALTY_MIN = 1
WRONG_ANSWER_PENALTY_MIN = 5
MAX_WRONG_OPTIONS = 2  # B모드에서 틀린 진상 문장을 이만큼 고르면 실패로 끝난다

HINT_UNLOCK_SEC = 600
MINIGAME_SECONDS = 60
SAFE_TRIES = 8
MAX_HINT_SYLLABLES = 12  # 암호로 나오므로 1분 안에 풀 수 있는 길이로 쓴다

MAX_QUESTION_CHARS = 100
MAX_CLAIMS = 2
MAX_KEYWORD_CHARS = 15
MAX_ANSWER_CHARS = 500
MAX_NICKNAME_CHARS = 10
RANKING_SIZE = 10
PENDING_PER_PLAYER_PER_DAY = 20
REQUESTS_PER_MINUTE = 60  # 접속 주소 하나당. 한 집에서 여럿이 해도 걸리지 않을 만큼
CANDIDATE_COUNT = 3
EXAMPLE_COUNT = 6  # LLM에 함께 보내는 비슷한 사전 질문 수

# 유사도 기준. 모델마다 다르므로 모델이나 사전을 바꾸면 tools/measure.py로 다시 정한다.
SIM_A = 0.80  # 이상이면 사전 답변으로 확정
SIM_B = 0.50  # 이상이면 후보 질문으로 제시
SIM_SAME = 0.85  # 이상이면 같은 질문의 다른 말투로 본다 (반복 질문, 후보 중복 제거)

# 앞 모델이 실패하거나 제한 시간의 절반 안에 답하지 않으면 뒤 모델에도 묻는다. 3.1은 섞인 질문을 잘 맞히지만 가끔 멈추고,
# 3.5는 잘 멈추지 않는다. 큰 모델은 무료 등급이 분당 5회뿐이다
LLM_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
LLM_REASONING = "medium"  # low는 사실과 거짓이 섞인 질문을 거의 다 틀리고, high는 5초를 넘기기 쉽다
LLM_PER_MINUTE = 13  # 무료 등급은 분당 15회. 측정 도구가 이 속도로 부른다
LLM_TIMEOUT_SEC = 5
LLM_ANSWER_TIMEOUT_SEC = 10  # 정답 발의는 한 판에 몇 번뿐이라 더 기다린다
LLM_MAKE_TIMEOUT_SEC = 120  # 질문 사전 제작용
LLM_DAILY_CALLS = 500
LLM_RETRY_SEC = 600

# 관리자 지표에서 검토 대상으로 표시하는 기준
REVIEW_RATE = 0.20  # 포기율이나 이의 제기율
UNRESOLVED_RATE = 0.10
