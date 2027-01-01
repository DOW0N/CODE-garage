# 언더 더 테이블: 미스터리 케이스

테이블 아래 숨겨진 진실을, 질문 하나로 파헤치는 추리게임. 지금은 판정 엔진, 미니게임 2종, 서버, 화면까지 만들었다. 튜토리얼 1개와 사건 5개가 장면 그림과 함께 들어 있다.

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
게임은 이렇게 켠다. `web/dist`가 있으면 서버가 화면까지 함께 내보낸다. http://localhost:8000 에서 플레이하고, 관리자 화면은 http://localhost:8000/#/admin 이다.
```bash
(cd ../web && npm install && npm run build)
ADMIN_PASSWORD=길고-추측하기-어려운-값 ../.venv/bin/uvicorn app:create_app --factory --port 8000
```
화면을 고칠 때는 서버를 켜 둔 채 `web/`에서 `npm run dev`를 쓴다. 화면 테스트는 `npm test`다.

Gemini 키는 환경 변수 `GEMINI_API_KEY`로 넣는다. 없으면 LLM 없이 동작한다. 무료 등급은 `gemini-3.1-flash-lite` 기준 분당 15회까지이고, 넘치면 잠시 후보 질문 방식으로 돌아간다.
Gemini 정확도는 `python -m tools.measure --route llm case_002`로 잰다(사건 하나에 2~3분, 하루 상한 `LLM_DAILY_CALLS`에 포함된다).
`ADMIN_PASSWORD`가 없으면 관리자 API는 항상 거절한다.
접속 주소 하나당 1분에 60번(`REQUESTS_PER_MINUTE`)까지만 받는다. 호스팅 서비스의 프록시 뒤에서 켤 때는 `uvicorn`에 `--proxy-headers --forwarded-allow-ips`로 그 프록시 주소를 알려야 한다. 그러지 않으면 모든 사람이 한 주소로 세어진다.

## 친구와 시험하기 (윈도우)
`게임켜기.bat`을 두 번 누르면 파이썬과 모델까지 알아서 받고, 게임을 켠 뒤 임시 인터넷 주소를 보여준다. 이 저장소에서 바로 켜려면 먼저 `web/dist`를 만들어야 한다.
Gemini 키와 관리자 비밀번호는 `server/data/`에 저장된다. 키를 바꾸려면 `gemini_key.txt`를 지우고 다시 켠다. 주소는 켤 때마다 바뀐다.

## 인터넷 서버에 올리기
`Dockerfile`이 화면과 모델까지 넣은 이미지를 만든다. 메모리는 약 600MB를 쓴다. 서버는 하나만 켠다(기록이 SQLite 파일이다).
- 저장 공간(볼륨)을 `/app/server/data`에 붙인다. 없으면 다시 올릴 때 기록과 관리자가 확정한 답이 사라진다.
- 환경 변수: `GEMINI_API_KEY`, `ADMIN_PASSWORD`. 포트는 `PORT`(기본 8000).
- Railway는 Root Directory를 `/under-the-table`로, 설정 파일 경로를 `/under-the-table/railway.json`으로 정한다.

폰에서는 첫 화면의 "앱으로 설치"로 홈 화면에 넣는다. 스토어 앱이 아니라 웹 앱이라 인터넷이 있어야 한다.

관리자 화면의 "플레이 기록 내려받기"는 질문, 답, 이의 제기, 발의한 추리를 JSON 한 파일로 준다. 플레이어는 순번으로만 나온다. 답이 들어 있으니 플레이어에게 보내지 않는다.
접속 주소가 바뀌면 첫 화면의 "이어하기" 코드로 기록을 잇는다.

## API
게임 요청은 `{"reply": 이번 결과, "game": 판 전체 상태}`를 돌려준다. 규칙에 어긋나면 400, 같은 판에 요청이 겹치면 409이며 `detail`에 안내 문구가 있다.

| 요청 | 내용 |
|---|---|
| `GET /api/cases` | 사건 목록, 내 상태와 기록, 1위 기록 |
| `POST /api/cases/{사건}/games` | 시작. 끝나지 않은 판이 있으면 이어서 한다 |
| `GET /api/games/{판}` | 현재 상태 |
| `POST /api/games/{판}/ask` `{question}` | 질문 |
| `POST …/choose` `{index}` | 후보 질문 고르기 (`null`은 고르지 않음) |
| `POST …/submit` `{text}` | A모드 정답 발의 |
| `POST …/keywords` `{words}`, `…/option` `{index}` | B모드 정답 발의 1, 2단계 |
| `POST …/hint`, `…/minigame` `{answer}` | 힌트 요청, 미니게임 답 |
| `POST …/give-up`, `…/dispute` `{log_id, reason}` | 포기, 이의 제기 |
| `GET /api/cases/{사건}/ranking`, `POST /api/nickname` `{name}` | 첫 플레이 순위 10위까지와 내 순위, 별명 정하기 |
| `POST /api/code`, `POST /api/resume` `{code}` | 내 이어하기 코드, 코드로 기록 잇기 |
| `GET /api/admin/status`, `facts`, `unresolved`, `pending`, `disputes`, `metrics`, `export` | 관리자 조회 (`Authorization: Bearer 비밀번호`) |
| `POST /api/admin/questions` `{case_id, q, answer, fact_ids}` | 검수한 답을 `verified`로 사전에 저장 |

## 구조
| 위치 | 내용 |
|---|---|
| `server/config.py` | 설정값 전부 |
| `server/cases/` | 사건 파일과 질문 사전 (**진상 포함**, 프론트엔드로 옮기지 않는다) |
| `web/src/` | 화면. `text.ts`에 NPC 대사와 안내 문구가 있다 |
| `server/app.py` | API |
| `server/engine/session.py` | 타이머, 패널티 합산, 힌트, 판 저장 |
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

## 장면 그림
`python -m tools.image_prompts`가 사건별 지시문을 출력한다. 16:9로 뽑은 그림을 WebP로 바꿔 `server/cases/images/case_000_scene.webp`처럼 넣으면 바로 나온다. 그림이 없는 사건은 탁자 그림을 쓴다.
넣기 전에 진상이나 키워드를 암시하는 것이 없는지 확인하고, 사건 파일의 `image_facts`와 그림 관련 질문(판정 테스트 3개 이상)을 채운다.

## 공개 전 확인
- 기록 DB(`server/data/`)와 질문 사전(`server/cases/`)은 서버가 직접 고쳐 쓴다. 다시 배포해도 지워지지 않는 디스크에 둔다.
- 서버는 프로세스 하나로 띄운다. 여러 개면 관리자가 고친 사전이 다른 프로세스에 반영되지 않는다.
- HTTPS로 공개한다. 프록시 뒤라면 uvicorn에 `--proxy-headers`를 붙여야 쿠키가 HTTPS 전용으로 나간다.

임베딩 모델 `jhgan/ko-sroberta-multitask`는 소개 페이지에 라이선스가 적혀 있지 않다. 공개 서비스에 쓰기 전에 확인해야 한다.
