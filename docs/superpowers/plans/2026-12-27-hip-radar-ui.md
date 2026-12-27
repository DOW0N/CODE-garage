# 엉덩이 레이더 4~6단계 (화면·저장·모바일) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 완성된 게임 규칙 위에 세로 화면 웹앱을 만들어, 휴대폰에서 오프라인으로 한 판을 끝까지 플레이할 수 있게 한다.

**Architecture:** 화면은 `playerView`만 읽고 `step`만 호출한다. 시간이 걸린 규칙(신호 시점, 제한 시간, 해설, 튜토리얼, 저장 형식)은 React 밖의 순수 함수로 두어 Node로 테스트하고, React는 그리기와 시계만 맡는다.

**Tech Stack:** React 19, Vite 8, three.js 0.188, TypeScript 7, 일반 CSS 파일 하나, vite-plugin-pwa 2. 상태 관리·UI·애니메이션 라이브러리는 쓰지 않는다.

**Spec:** `docs/superpowers/specs/2026-12-27-hip-radar-design.md` (13~14장), 이전 계획 `docs/superpowers/plans/2026-12-27-hip-radar-core.md`

**범위 밖:** 앱 스토어 포장, 랭킹, 레이더 등급, 소리. 소리는 설계에 없으므로 만들지 않는다.

## Global Constraints
- 모든 파일은 `hip-radar/` 아래. `insight-world-cup/`은 건드리지 않는다.
- `src/game/`에는 React, DOM, `Date`, 타이머, `Math.random()`을 쓰지 않는다. `src/ui/`에서도 `Math.random()`을 쓰지 않는다.
- 화면은 `State.passengers`를 직접 읽지 않는다. 결과 화면의 해설만 예외이며 `reviewOf`를 거친다.
- 글자 크기는 `rem`. 터치 영역 44px 이상. 앉기 버튼이 가장 크다. 주요 버튼은 화면 아래쪽 절반에 둔다.
- 레이더 신호는 막대 개수로, 노선은 색과 번호로 함께 표시한다. 색만으로 구분하지 않는다.
- 공식 로고·노선도·안내 사인 디자인을 복제하지 않는다. 실존 회사·학교·브랜드 이름을 쓰지 않는다.
- 특정 집단을 웃음거리나 방해물로 그리지 않는다. "엉덩이"는 신호와 마스코트에만 쓰고, 신체를 강조해서 그리지 않는다.
- 애니메이션은 `transform`과 `opacity`만 쓴다. `prefers-reduced-motion`이면 끈다.
- 규칙이나 밸런스 값은 바꾸지 않는다. 매 Task 끝에 `npm run sim` 결과의 세 통과 기준이 그대로인지 확인한다(넷째 기준은 플레이 테스트로 넘겼다).

> **디자인 변경 (2026-12-27, Task 3):** 객차와 첫 화면을 three.js 3D로 그린다. `Person`, `Signal`, `Mascot`, `RouteBar`는 없애고 `paint.ts`(손그림 텍스처), `figures.ts`(사람, 소지품, 마스코트), `sets.ts`(객차, 언덕), `stage3d.ts`(카메라, 움직임, 정리)로 바꿨다. `Car.tsx`는 3D 위에 좌석 버튼과 말풍선을 겹친다. "애니메이션은 `transform`과 `opacity`만" 규칙은 CSS에만 적용한다.

## Review Focus
1. 자리 경쟁이나 급정거 중에 전화가 와서 화면을 벗어남 → 시간이 멈추고 돌아오면 남은 시간부터 이어진다 (Task 3)
2. 방금 뺏긴 자리를 누르거나 버튼을 연타함 → 오류 없이 "한발 늦었어요"가 뜨고, 다른 자리가 비어 있으면 누를 수 있다 (Task 3)
3. 저장소가 막혔거나 내용이 깨짐 → 게임은 되고, 깨진 부분만 초기화되어 다른 기록은 남는다 (Task 5)
4. 오늘의 출근길을 하다가 자정이 지남 → 시작한 날짜의 기록으로 남고, 새 날짜의 도전은 그대로 남아 있다 (Task 5)
5. 폭 320px, 글자 130% → 게임 화면의 버튼이 잘리지 않고 스크롤 없이 모두 보인다 (Task 7)

## 파일
| 파일 | 역할 |
|---|---|
| `src/game/radar.ts`, `step.ts`, `types.ts`, `create.ts` | 화면에 필요한 정보 추가 (Task 1) |
| `src/game/words.ts` | 행동·스캔 문구 |
| `src/game/timing.ts` | 단계별 제한 시간, 급정거 시점 |
| `src/game/review.ts` | 승객별 해설, 놓친 단서 |
| `src/game/tutorial.ts` | 튜토리얼 판과 안내 순서 |
| `index.html`, `vite.config.ts`, `tsconfig.app.json` | 앱 뼈대 |
| `src/ui/main.tsx`, `App.tsx`, `app.css` | 시작점, 화면 전환, 모양 |
| `src/ui/RouteBar.tsx`, `Car.tsx`, `Person.tsx`, `Signal.tsx`, `Mascot.tsx` | 노선 바, 객차, 승객, 신호, 마스코트 |
| `src/ui/Game.tsx`, `useClock.ts` | 한 판 진행 |
| `src/ui/Home.tsx`, `Ready.tsx`, `Result.tsx`, `Settings.tsx` | 나머지 화면 |
| `src/ui/storage.ts`, `haptic.ts` | 저장, 진동 |
| `tools/e2e.mjs` | 실제 브라우저로 한 판을 해 보는 확인 스크립트 |

화면 전환은 `App`의 상태 하나로 한다: `'home' | 'ready' | 'game' | 'result' | 'settings' | 'tutorial'`. 라우터는 쓰지 않는다.

---

### Task 1: 화면에 필요한 정보

지금 `playerView`에는 승객의 행동, 양보할 사람, 경쟁자가 앉는 시각이 없다. 놓친 단서를 판단할 기록도 없다.

**Files:** Create `src/game/words.ts`, `src/game/timing.ts`; Modify `src/game/{types,create,step,radar,contest}.ts`; Test `test/words.test.ts`, `test/timing.test.ts`, `test/radar.test.ts`, `test/step.test.ts`

**Interfaces — Produces:**
```ts
// types.ts: State.version은 2로 올린다
State['player']에 추가: noticed: number[]   // 중간 이상 신호를 2칸 이내에서 본 승객 id (중복 없음)

// radar.ts
SeatView에 추가: doing: string                // 지금 하는 행동
PlayerView에 추가:
  canSitPriority: boolean
  visitor: 'elder' | 'pregnant' | null        // yield 단계에서만
  contest: { row: Row; claimed: boolean; takenAt: number | null }[]  // contest 단계에서만. 그 외 []

// words.ts
doingOf(signal: Signal, trap: Trap | null, id: number): string
scanText(scan: { stations: number[]; trap: Trap | null }, stage: Stage): string

// timing.ts
phaseSeconds(s: State): number                // observe 8(앉으면 3) + 지연 5, move 3, contest 1.5, yield·over는 Infinity
stopAtSecond(s: State): number | null         // 이번 관찰에서 급정거가 뜨는 시각. 서 있고 아직 처리하지 않았을 때만
```
문구:
| 상황 | `doing` (id로 하나 고름) |
|---|---|
| 신호 없음 | 휴대폰을 보고 있다 / 눈을 감고 있다 / 창밖을 보고 있다 |
| 약함 | 시계를 확인한다 / 이어폰 한쪽을 뺀다 |
| 중간 | 노선도를 확인한다 / 자세를 고쳐 앉는다 |
| 강함 | 가방을 닫고 들썩인다 / 창밖 역 이름을 확인한다 / 휴대폰을 주머니에 넣는다 |
| 깜짝 기상 | 졸다가 깨어 두리번거린다 |
| 짐 정리 | 큰 가방을 정리한다 |
| 전화 통화 (강함일 때) | "응, 거의 다 왔어"라고 통화한다 |

함정은 행동이 달라서, 주의 깊게 읽는 사람은 스캔 없이도 의심할 수 있다. 함정의 거짓 신호가 뜨지 않은 구간에는 신호 없음의 문구를 쓴다.

| 스캔 결과 | `scanText` |
|---|---|
| 후보 1개 | 휴대폰에 "사당 하차" 알림이 보인다 |
| 후보 2개 | 휴대폰 지도에 사당, 방배가 보인다 |
| 강남 이후 | 휴대폰 지도의 목적지가 강남보다 멀다 |
| `wake` | 놀라서 깼을 뿐, 목적지는 강남보다 멀다 |
| `luggage` | 짐 이름표의 목적지가 강남보다 멀다 |
| `call` | 통화와 달리 휴대폰에는 "사당 하차" 알림이 보인다 |

"강남"은 `stage.stations`의 마지막 역 이름으로 만든다.

- [ ] **Step 1: 실패하는 테스트**
  - `takenAt`: 경쟁자 1명, 두 자리가 비면 노리는 자리에만 값이 있다. 찜한 자리면 `rivals[0].at + 0.3`. 경쟁자가 없거나 `takenAt > 1.5`면 `null`
  - `takenAt`과 실제 판정이 일치: 시드 200개에서 `takenAt - 0.01`에 누르면 앉고, `+ 0.01`에 누르면 못 앉는다
  - `noticed`: 칸 4의 플레이어가 `endObserve`할 때 칸 6의 중간 신호는 기록, 칸 7의 강함은 기록하지 않음, 약함은 기록하지 않음, 앉아 있으면 기록하지 않음
  - `visitor`는 `yield` 단계에서 역할, 다른 단계에서 `null`. `canSitPriority`는 `move` 단계, 칸 1, 빈 노약자석이 있을 때만 참
  - `phaseSeconds`: 8, 13(지연), 3(앉음), 8(앉음+지연), 이동 3, 경쟁 1.5, 양보 `Infinity`
  - `stopAtSecond`: 시드 200개에서 2 이상 `phaseSeconds - 1` 이하, 같은 상태는 같은 값, 앉아 있거나 처리했으면 `null`
  - 위 두 문구 표의 각 줄
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현. `takenAt`은 `resolveSlot`이 쓰는 경쟁자 시각 계산을 함수로 꺼내 함께 쓴다. 두 번 계산하지 않는다. `stopAtSecond = 2 + roll(seed, station, 'stopAt') × (phaseSeconds - 3)`.
- [ ] **Step 4:** `npm test && npm run check` PASS, `npm run sim`의 봇 점수가 이전과 같다(무작위 57.5 / 단서 110.4 / 완벽 112.3)
- [ ] **Step 5:** 커밋 `hip-radar: 화면에 필요한 정보 추가`

### Task 2: 앱 뼈대와 객차 화면

**Files:** Create `index.html`, `vite.config.ts`, `tsconfig.app.json`, `src/ui/{main,App,RouteBar,Car,Person,Signal,Mascot}.tsx`, `src/ui/app.css`; Modify `package.json`, `tsconfig.json`

**Interfaces — Consumes:** `playerView`, `Stage`, `lines.json`. **Produces:**
```tsx
<RouteBar stage={stage} arriving={number} />
<Car view={PlayerView} selected={number | null} onSelect={(seat: number) => void} />   // selected = 좌석 번호
<Person id={number} cues={string[]} signal={Signal} me?: boolean />
<Signal level={Signal} />                                                              // 막대 3개 중 level개를 채움
<Mascot size={number} />
```

- [ ] **Step 1:** 의존성: `react@^19.3.1 react-dom@^19.3.1 @fontsource-variable/noto-sans-kr`, 개발용 `vite@^8.3.6 @vitejs/plugin-react@^6.1.2 @types/react@^19.3.0 @types/react-dom@^19.3.0`. scripts에 `"dev": "vite"`, `"build": "npm run check && vite build"`, `"preview": "vite preview"`. `check`는 `tsc --noEmit && tsc --noEmit -p tsconfig.app.json`. 기존 `tsconfig.json`의 `include`는 `["src/game", "test", "tools"]`로 좁히고, `tsconfig.app.json`은 월드컵 게임의 것을 따르되 `resolveJsonModule`을 켠다. Vite `base`는 `'./'`.
- [ ] **Step 2:** 배치. `max-width: 480px` 가운데 정렬, 높이 `100dvh`(먼저 `100vh`를 적어 구형 브라우저를 대비).
  - 위: 노선 바(역 점 13개, 지난 역은 흐리게, 다음 역은 크게, 환승역은 노선 색 원 + `label`), "다음 역: 사당", 혼잡도 막대와 단어, 체력 막대와 숫자
  - 가운데: 격자 `minmax(12px, 24px) repeat(7, 1fr)`. 첫 열은 노약자석 3석 묶음, 나머지는 좌석. 순서는 위쪽 좌석 → 손잡이 칸 → 아래쪽 좌석. 오른쪽 끝에 문과 "문 앞 n명"
  - 좌석은 `<button>`. `aria-label` 예: `위쪽 3번 좌석, 강함 신호, 정장, 서류 가방`
  - 배려석은 좌석 색과 "배려석" 글자로 함께 표시한다. 승객의 역할은 표시하지 않는다.
- [ ] **Step 3:** 그림은 모두 인라인 SVG.
  - `Person`: 머리, 상체, 무릎 위 소지품. 옷 색은 `id`로 고른 차분한 색 6가지. 얼굴은 점 두 개. 소지품 12종은 `CUES`의 문구마다 작은 그림 하나. 서 있는 사람은 같은 그림의 축소형이고, 플레이어는 초록 테두리와 "나" 글자로 표시한다.
  - 강함이면 승객이 위아래로 3px 움직이고 레이더 파동이 빨라진다.
  - `Mascot`: 둥근 도형 두 개가 붙은 실루엣에 안테나와 파동. 표정은 단순하게, 신체로 보이는 세부 묘사는 넣지 않는다.
- [ ] **Step 4:** `App`은 `createRun('preview', stage)`를 그려 임시로 보여 준다. `npm run build` 성공.
- [ ] **Step 5:** Playwright로 360×740과 320×568을 찍어 직접 확인한다. 좌석 버튼의 폭과 높이가 44px 이상(두 폭 모두), 가로 스크롤 없음, 콘솔 오류 없음.
- [ ] **Step 6:** 커밋 `hip-radar: 앱 뼈대와 객차 화면`

### Task 3: 한 판 플레이

**Files:** Create `src/ui/Game.tsx`, `src/ui/useClock.ts`, `tools/e2e.mjs`; Modify `src/ui/App.tsx`, `src/ui/app.css`, `package.json`

**Interfaces — Consumes:** `step`, `playerView`, `phaseSeconds`, `stopAtSecond`, `scanText`. **Produces:**
```tsx
useClock(key: string, seconds: number, opts: { running: boolean; from?: number; onEnd: () => void }): () => number
  // 돌려주는 함수는 지난 초. key가 바뀌면 0부터(from이 있으면 그 값부터). running이 거짓이거나 화면이 숨으면 멈춘다
type Saved = { state: State; elapsed: number }
<Game initial={Saved} timed={boolean} onSave={(s: Saved) => void} onOver={(s: State) => void} />
```

동작:
- 역에 도착하면 1.2초 동안 안내를 보여 준 뒤 다음 단계의 시계를 시작한다: 역 이름, "환승역입니다", 내린 좌석 승객 수, 밀렸으면 "밀렸다!". 이때 버튼은 눌리지 않는다. 체력이 0이거나 강남이면 안내 뒤 `onOver`.
- 관찰: 좌석을 누르면 말풍선에 겉모습 단서와 `doing`이 뜨고, "스캔 (남은 횟수)"과 "찜하기" 버튼이 선택한 승객에게 적용된다. 스캔 결과는 말풍선에 `scanText`로 뜬다. 안내 방송 구간이면 "다음 역은 ○○입니다"를 보여 준다. 시간이 끝나면 `endObserve`. "바로 이동" 버튼으로 일찍 끝낼 수 있다.
- 급정거: `stopAtSecond`에 화면 가운데 "손잡이 잡기" 버튼이 0.8초 동안 뜬다. 관찰 시계는 계속 간다. 누르면 걸린 시간, 놓치면 `null`로 `grab`.
- 이동: ← →를 누르면 바로 `move`. 시간이 끝나면 `dir: 0`. 갈 수 없는 쪽은 비활성화하고 이유(꽉 참, 매우 혼잡)를 글자로 보여 준다. `canSitPriority`면 "노약자석에 앉기 (매너 -20)" 버튼이 나온다.
- 경쟁: 빈자리마다 앉기 버튼. 배려석이면 "(매너 -15)"를 표시한다. `takenAt`이 지나면 그 버튼은 "한발 늦었어요"로 바뀐다. 누른 시각이 `takenAt` 이하이거나 `takenAt`이 `null`이면 `sit`을 보낸다. 1.5초가 지나면 빈 누름으로 `sit`.
- 양보: 시간 제한 없이 "양보하기 (+20)"와 "계속 앉아 있기"를 같은 크기로 보여 준다. 배려석에서 임산부 승객일 때만 "(매너 -15)"를 표시한다.
- 앉기와 손잡이 버튼은 `pointerdown`에 반응한다. 키보드도 되도록 `click`도 받는다. 두 번째 입력은 `step`이 무시한다.
- `onSave`는 행동마다, 그리고 화면이 숨을 때 부른다.

- [ ] **Step 1:** 실패하는 확인 스크립트 `tools/e2e.mjs`를 쓴다(`npm run e2e`). `vite preview`를 띄우고 Playwright의 `page.clock`으로 시간을 넘긴다. Playwright는 저장소 의존성으로 추가하지 않고, 없으면 그 사실을 알리고 끝낸다.
  - 아무것도 누르지 않아도 한 판이 끝까지 가고 결과로 넘어간다
  - 매 구간 신호가 강한 쪽으로 이동하고 앉기를 누르면 한 번 이상 앉는다
  - **Review Focus 1:** 경쟁 단계에서 `visibilityState`를 `hidden`으로 바꾸고 60초를 보내도 경쟁 단계 그대로다. 돌아오면 남은 시간 뒤에 끝난다
  - **Review Focus 2:** `takenAt` 뒤에 누르면 "한발 늦었어요"가 보이고 상태가 유지된다. 앉기를 3번 연타해도 한 구간만 진행된다
  - 콘솔 오류 0건
- [ ] **Step 2:** `npm run build && npm run e2e` → FAIL
- [ ] **Step 3:** 구현. 시계는 `performance.now()`와 `setTimeout`으로 만들고, 남은 시간 막대는 CSS 애니메이션으로 그린다(매 프레임 React를 다시 그리지 않는다).
- [ ] **Step 4:** `npm test && npm run build && npm run e2e` → PASS
- [ ] **Step 5:** 커밋 `hip-radar: 한 판 플레이`, push
- [ ] **Step 6: 사용자 확인 지점.** 비공개 체험 페이지와 화면 캡처를 보내고, 승객 그림·읽기 쉬움·속도에 대한 의견을 받은 뒤 Task 4로 간다.

### Task 4: 결과와 승객별 해설

**Files:** Create `src/game/review.ts`, `src/ui/Result.tsx`; Modify `src/ui/App.tsx`; Test `test/review.test.ts`

**Interfaces — Produces:**
```ts
type ReviewItem = { who: number; station: number | null; cues: string[]; text: string; missed: boolean }
reviewOf(s: State): ReviewItem[]              // 놓친 단서 먼저, 그다음 내린 순서
<Result state={State} best={number | null} onAgain={() => void} onHome={() => void} />
```
- 좌석에서 내린 승객은 모두 포함한다. 유형이 그 역의 `mainType`과 같으면 "구로디지털단지에서 내렸어요. 노트북 백팩이 단서였어요", 다르면 "방배에서 내렸어요. 겉모습만으로는 알기 어려웠어요".
- `noticed`에 있지만 내리지 않은 함정은 포함한다: "내리지 않았어요. 졸다가 깼을 뿐이었어요" / "내리지 않았어요. 짐을 정리했을 뿐이었어요". 전화 통화 함정이 실제로 내렸으면 뒤에 "통화 때는 아직 멀었어요"를 붙인다.
- `missed` = `noticed`에 있고, 실제로 내렸고, 내린 뒤에 그 좌석에 앉은 사람이 플레이어가 아님. 이를 위해 `State.history` 항목에 `taken: boolean`(플레이어가 앉았는지)을 추가하고 `sitPlayer`에서 기록한다.
- 공유 글: `엉덩이 레이더 | 오늘의 출근길 12/27 | ★★☆ 84점 | 7구간 앉아 감`. 승객 정보는 넣지 않는다(같은 판을 할 사람을 위해). 기기 공유 기능이 없으면 복사하고 "복사했어요"를 보여 준다. 사용자가 공유를 취소하면 아무것도 하지 않는다.
- 노약자석에 앉았으면 "노약자석은 필요한 분을 위해 비워 두면 좋아요"를 보여 준다.

- [ ] **Step 1: 실패하는 테스트:** 위 문구 네 가지, 플레이어가 앉은 자리는 `missed === false`, 2칸 밖이라 `noticed`에 없으면 `false`, 놓친 항목이 먼저 온다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현. e2e에 결과 화면에 점수와 해설이 1개 이상 보이는지 추가
- [ ] **Step 4:** `npm test && npm run build && npm run e2e` → PASS
- [ ] **Step 5:** 커밋 `hip-radar: 결과와 승객별 해설`

### Task 5: 저장, 홈, 출발 준비, 오늘의 출근길

**Files:** Create `src/ui/{storage.ts,Home.tsx,Ready.tsx,Settings.tsx}`; Modify `src/ui/App.tsx`; Test `test/storage.test.ts`

**Interfaces — Produces:**
```ts
type Mode = { kind: 'daily'; date: string } | { kind: 'practice' }
type Data = {
  best: number | null                              // 별과 상관없이 가장 높은 점수. 연습도 포함
  daily: Record<string, { score: number | null; stars: number }>   // score null = 시작만 함
  settings: { haptic: boolean; textScale: 1 | 1.15 | 1.3; tutorialDone: boolean }
  run: { mode: Mode; saved: Saved } | null }
type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void }
load(store: Store): Data
save(store: Store, data: Data): boolean            // 저장하지 못하면 false
kstDate(now: Date): string                         // '2026-12-27'
startDaily(data: Data, date: string): { data: Data; mode: Mode }   // 이미 시작한 날짜면 mode는 practice
finish(data: Data, mode: Mode, score: Score): Data
```
- 항목별로 다른 키에 저장한다: `hip-radar:best`, `:daily`, `:settings`, `:run`. 하나가 깨져도 나머지는 읽힌다.
- `run`은 `state.version === 2`이고 `phase`가 있을 때만 이어간다. 아니면 버린다.
- 오늘의 출근길 시드는 `daily-${date}`, 연습은 `practice-${Date.now()}`. 오늘의 출근길을 이미 시작했으면 같은 시드로 연습한다.
- 홈: 마스코트와 제목, "이어하기"(진행 중일 때 가장 위), 오늘의 출근길(이미 했으면 점수), 연습 모드, 내 기록(최고 점수와 최근 7일), 배우기, 설정. 진행 중인 판이 있는데 새로 시작하면 "진행 중인 판이 사라져요"를 확인받는다.
- 저장하지 못하면 홈에 "이 브라우저에서는 기록이 저장되지 않아요"를 보여 준다.
- 출발 준비: 노선 바, 백팩 앞으로 메기 스위치("덜 밀리지만 이동이 0.5초 늦어요"), 규칙 5줄, 출발 버튼.
- 설정: 진동, 글자 크기, 데이터 출처와 기준 연월(`stage.source`, `stage.period`), 노선 색 출처, 기록 지우기(확인 후).

- [ ] **Step 1: 실패하는 테스트**
  - `kstDate(new Date('2026-12-27T15:00:00Z')) === '2026-12-28'`, `14:59:59Z`면 `'2026-12-27'`
  - 저장 후 읽으면 같다. 빈 저장소는 기본값(`best: null`, `haptic: true`, `textScale: 1`)
  - **Review Focus 3:** `getItem`이 예외를 던지면 기본값, `setItem`이 던지면 `false`. `:run`이 깨진 JSON이면 `run`만 `null`이고 `best`와 `daily`는 남는다. `:daily`가 배열이거나 숫자면 `{}`
  - 버전 1인 `run`은 버린다
  - **Review Focus 4:** 27일에 `startDaily` → 28일에 `finish` → 27일에 기록되고 28일은 비어 있다. 같은 날 두 번째 `startDaily`는 `practice`이며 첫 기록을 바꾸지 않는다
  - `finish`는 더 높은 점수일 때만 `best`를 바꾸고 `run`을 `null`로 만든다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현. e2e에 추가: 홈 → 출발 준비 → 한 구간 진행 → 새로고침 → 이어하기 → 같은 역, 같은 체력
- [ ] **Step 4:** `npm test && npm run build && npm run e2e` → PASS
- [ ] **Step 5:** 커밋 `hip-radar: 홈, 저장, 오늘의 출근길`

### Task 6: 튜토리얼

**Files:** Create `src/game/tutorial.ts`, `stages/tutorial.json`; Modify `src/ui/{App,Game}.tsx`; Test `test/tutorial.test.ts`

**Interfaces — Produces:**
```ts
createTutorial(stage: Stage): State           // 역 4개(출발 + 3), 정해진 배치
type Tip = 'tap' | 'scan' | 'claim' | 'move' | 'wait' | 'sit' | 'done'
tipFor(s: State, selected: number | null): Tip
```
- 무대는 신림 → 봉천 → 서울대입구 → 낙성대. `config`는 급정거, 지연, 방문 승객, 함정을 0으로 한 복사본.
- 배치: 칸 5 위쪽 대학생이 서울대입구에서 내린다(1구간 중간, 2구간 강함). 플레이어는 칸 4. 칸 5에는 아무도 없고 NPC 둘은 칸 1과 7에 둔다. 다른 좌석 승객은 낙성대 이후까지 간다. 새로 타는 승객은 없다.
- 순서: 표시된 승객 누르기 → 스캔 → 찜 → 오른쪽으로 이동 → 다음 구간 강함 확인 → 앉기 → 완료.
- `timed={false}`로 `Game`을 재사용한다. 앉을 때까지 시계가 멈춰 있고 안내한 버튼만 눌린다. 앉은 뒤에는 정상 속도다. 처음 플레이하면 튜토리얼을 먼저 권하고 건너뛸 수 있다. 튜토리얼 점수는 기록하지 않는다.

- [ ] **Step 1: 실패하는 테스트:** 안내대로 행동하면 `tipFor`가 위 순서로 바뀌고, 2번째 역에서 앉아 완주한다. `createTutorial`은 두 번 불러도 같다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현. e2e에 안내대로 끝까지 가는 확인을 추가
- [ ] **Step 4:** `npm test && npm run build && npm run e2e` → PASS
- [ ] **Step 5:** 커밋 `hip-radar: 튜토리얼`

### Task 7: 모바일 다듬기

**Files:** Create `src/ui/haptic.ts`, `public/{icon-192,icon-512,icon-maskable-512,apple-touch-icon}.png`, `public/favicon.svg`; Modify `vite.config.ts`, `index.html`, `src/ui/{main,Game,App}.tsx`, `src/ui/app.css`, `tools/e2e.mjs`

- [ ] **Step 1: 진동.** `buzz(kind: 'sit' | 'push' | 'stop' | 'strong', on: boolean): void`. `navigator.vibrate`가 없으면 아무것도 하지 않는다. 길이: 앉기 40ms, 밀림 25ms, 급정거 `[60, 40, 60]`, 강함 15ms. 강함은 2칸 이내에 새로 뜬 구간에 한 번만.
- [ ] **Step 2: 오프라인.** `vite-plugin-pwa@^2.0.0`을 `registerType: 'prompt'`로 쓴다. 자동 새로고침은 진행 중인 판을 끊으므로 쓰지 않는다. `globPatterns: ['**/*.{js,css,html,svg,png}']`. 글꼴은 파일이 많아 미리 받지 않고 `runtimeCaching`(`/\.woff2$/`, `CacheFirst`)으로 저장한다. 아직 받지 못한 글자는 기기 글꼴로 보인다. 새 버전이 있으면 홈에서만 "새 버전으로 바꾸기" 버튼을 보여 준다. manifest는 `name: '엉덩이 레이더'`, `display: 'standalone'`, `orientation: 'portrait'`, `lang: 'ko'`.
- [ ] **Step 3: 화면.** 휴대폰을 가로로 돌리면 "세로로 돌려 주세요"를 덮고 시계를 멈춘다. 노치 여백은 `env(safe-area-inset-*)`. 두 번 눌러 확대되지 않게 버튼에 `touch-action: manipulation`.
- [ ] **Step 4: e2e 추가**
  - **Review Focus 5:** 320×568, 글자 130%에서 관찰·이동·경쟁·양보 단계의 모든 버튼이 화면 안에 있고 폭과 높이가 44px 이상
  - 서비스 워커 설치 뒤 네트워크를 끊고 새로고침해도 한 판을 시작할 수 있다
  - CPU 4배 느리게(CDP)에서 관찰 단계 5초 동안 긴 작업(50ms 초과)이 3회 이하
- [ ] **Step 5:** `npm test && npm run build && npm run e2e` → PASS
- [ ] **Step 6:** 커밋 `hip-radar: 오프라인, 진동, 모바일 다듬기`, push. 체험 페이지를 갱신하고 플레이 테스트 질문을 함께 보낸다: 8초가 충분했는지, 단서를 읽고 앉았다고 느꼈는지(넷째 밸런스 기준을 대신함), 이동이 막혀 답답했는지, 헷갈린 표시가 있었는지.

**직접 확인할 수 없는 것:** 실제 구형 안드로이드와 아이폰의 동작, 진동 느낌, 설치 화면. 사용자의 기기 확인이 필요하다.
