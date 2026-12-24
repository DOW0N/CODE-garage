# 언더 더 테이블: 미스터리 케이스

테이블 아래 숨겨진 진실을, 질문 하나로 파헤치는 추리게임. 지금은 판정 엔진과 미니게임 2종까지 만들었고 터미널에서 플레이할 수 있다.

## 실행
```bash
cd under-the-table
python3 -m venv .venv && .venv/bin/pip install -r server/requirements.txt
cd server
../.venv/bin/python -m tools.get_model        # 임베딩 모델 받기 (약 440MB, 처음 한 번)
../.venv/bin/python play.py case_000          # 튜토리얼. LLM 없이 하려면 --no-llm
../.venv/bin/python -m pytest -q              # 테스트
../.venv/bin/python -m tools.measure          # 사전 경로 정확도
../.venv/bin/python -m tools.measure --route llm             # LLM 경로 정확도 (키 필요)
../.venv/bin/python -m tools.make_questions case_001         # LLM으로 질문 사전 늘리기 (키 필요)
```
Gemini 키는 환경 변수 `GEMINI_API_KEY`로 넣는다. 없으면 LLM 없이 동작한다.

## 구조
| 위치 | 내용 |
|---|---|
| `server/config.py` | 설정값 전부 |
| `server/cases/` | 사건 파일과 질문 사전 (**진상 포함**, 프론트엔드로 옮기지 않는다) |
| `server/engine/judge.py` | 한 판의 질문 판정과 정답 발의 |
| `server/engine/matcher.py` | 질문 사전 검색과 안전 규칙 |
| `server/engine/minigames.py` | 미니게임 2종(암호 해독, 금고 열기)과 힌트 문장 |
| `server/engine/llm.py` | Gemini 호출과 사용 가능 여부 |
| `server/data/` | 기록 DB (git 제외) |

사건, 질문 사전, 유사도 기준, 판정 프롬프트를 바꾸면 `tools.measure`를 다시 돌린다. 기존보다 나빠지면 종료 코드 1이 나온다.
결과를 새 기준으로 삼으려면 `--save`를 붙인다.

## 사건을 추가할 때
`spoilers`에는 후보 질문에 나오면 진상을 짐작하게 하는 낱말을 적는다. 플레이어가 먼저 말하기 전에는 그 낱말이 든 질문을 후보로 보여주지 않는다.
힌트 문장은 암호로도 나오므로 띄어쓰기를 빼고 12자 이내로 쓰고, 키워드를 넣지 않는다.
같은 뜻으로 볼 낱말은 `engine/matcher.py`의 `SYNONYMS`에 추가한다.

## 공개 전 확인
임베딩 모델 `jhgan/ko-sroberta-multitask`는 소개 페이지에 라이선스가 적혀 있지 않다. 공개 서비스에 쓰기 전에 확인해야 한다.
