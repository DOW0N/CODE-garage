# 엉덩이 레이더 1~3단계 (데이터·규칙·밸런스) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 화면 없이 한 판을 끝까지 돌릴 수 있는 게임 규칙을 만들고, 봇 3종 × 시드 1,000개로 "관찰력이 운을 이긴다"를 확인한다.

**Architecture:** `src/game/`은 `(상태, 행동) → 새 상태` 순수 함수다. 승객과 이벤트는 시작할 때 모두 만들고, 이후 난수는 `시드+키`로 뽑아 플레이어 행동의 영향을 받지 않는다. 봇과 나중의 화면은 같은 함수를 쓴다.

**Tech Stack:** TypeScript, Node 22.24 내장 테스트와 타입 제거 실행. 개발 의존성은 `typescript`, `@types/node`뿐이다.

**Spec:** `docs/superpowers/specs/2026-12-27-hip-radar-design.md`

**범위 밖:** 화면, 튜토리얼, 저장, PWA(설계 16장 4~7단계). Task 10의 기준을 통과한 뒤 별도 계획으로 쓴다.

## Global Constraints
- 모든 파일은 `hip-radar/` 아래에 둔다. `insight-world-cup/`은 건드리지 않는다.
- `src/game/`에서 React, DOM, `Date`, 타이머, `Math.random()`, 파일 읽기를 쓰지 않는다. 무대 데이터는 인자로 받는다.
- 상태는 `JSON.stringify` 왕복 후에도 같아야 한다. `Map`, `Set`, `undefined` 값, 함수를 넣지 않는다.
- 설계에서 [설정]인 값은 `config.ts`에만 둔다.
- 상대 경로 import에는 `.ts`를 붙인다. `enum`, `namespace`는 쓰지 않는다(Node가 직접 실행).
- 회사·학교·브랜드 이름은 가상으로 짓는다. 특정 집단을 웃음거리로 쓰는 문구 금지.
- 승하차 수치를 지어내지 않는다. 파일을 못 받으면 멈추고 사용자에게 알린다.
- 밸런스를 맞추려고 규칙을 바꾸지 않는다. Task 10에 적힌 값만 조정한다.

## Review Focus
1. 버튼 두 번 누르기 등 단계에 맞지 않는 행동 → 상태가 그대로다 (Task 5)
2. 반응 시간이 `NaN`, 음수, 제한 시간 초과 → 못 누른 것으로 처리한다 (Task 7)
3. 판 중간에 저장했다 복원 → 끝까지 같은 결과가 난다 (Task 8)
4. 찜한 승객이 내린 뒤 → 찜이 풀리고 다음에 앉은 사람에게 이어지지 않는다 (Task 7)
5. 매우 붐벼 다 못 타는 역 → 사람이 사라지거나 겹치지 않고 칸당 2명을 넘지 않는다 (Task 6)

## 파일
| 파일 | 역할 |
|---|---|
| `package.json`, `tsconfig.json`, `.gitignore` | 실행 환경 |
| `lines.json`, `stages/line2_morning.json` | 노선 색, 무대 |
| `tools/build-stage.ts` | 공공데이터 CSV → 무대 JSON |
| `src/game/config.ts` | [설정] 값 |
| `src/game/rng.ts` | 키 기반 난수 |
| `src/game/types.ts` | 공용 타입 |
| `src/game/create.ts` | 승객, 이벤트, 시작 상태 |
| `src/game/radar.ts` | 신호, 스캔, 플레이어가 볼 수 있는 정보 |
| `src/game/step.ts` | 단계 진행, 관찰, 이동, 도착 |
| `src/game/boarding.ts` | 승하차, 밀림, 양보 |
| `src/game/contest.ts` | 자리 경쟁, 빈 칸 채우기 |
| `src/game/score.ts` | 점수, 별 |
| `tools/bots.ts`, `tools/simulate.ts` | 봇, 시뮬레이션 |
| `test/*.test.ts`, `test/helpers.ts` | 테스트와 시험용 무대 |

---

### Task 1: 실행 환경, 난수, 설정, 타입

**Files:** Create `package.json`, `tsconfig.json`, `.gitignore`, `src/game/{rng,config,types}.ts`, `test/helpers.ts`; Test `test/rng.test.ts`

**Interfaces — Produces:**
```ts
// rng.ts
roll(seed: string, ...keys: (string | number)[]): number            // [0, 1)
rollInt(seed: string, min: number, max: number, ...keys): number    // 양 끝 포함
pickWeighted(weights: number[], r: number): number                  // 인덱스. 합이 0이면 Error

// types.ts
type PassengerType = 'it' | 'student' | 'transfer' | 'office'
type Trap = 'wake' | 'luggage' | 'call'
type Role = 'general' | 'fast' | 'phone' | 'elder' | 'pregnant'
type Signal = 0 | 1 | 2 | 3
type Station = { name: string; transfer: string | null; board: number; alight: number; mainType: PassengerType }
type Stage = { id: string; line: string; direction: string; source: string; period: string; stations: Station[] }
type Passenger = { id: number; role: Role; type: PassengerType; origin: number; alight: number
  cues: string[]; trap: Trap | null; trapOffset: number; scanStations: number[]; seatedAt: number | null }
type Seat = { kind: 'general' | 'pregnant' | 'priority'; row: 0 | 1; slot: number; who: number | null }  // priority의 slot은 1
type LegEvent = { stop: -1 | 1 | null; delay: boolean; notice: boolean; visitor: number | null }        // visitor = 승객 id
type Phase = 'observe' | 'move' | 'yield' | 'contest' | 'over'
type Rival = { who: number; at: number; prefers: 0 | 1 }
type State = {
  version: 1; seed: string; stage: Stage; config: Config; phase: Phase
  station: number                       // 마지막으로 떠난 역. 곧 도착할 역 = station + 1
  passengers: Passenger[]               // 인덱스 = id
  boarders: number[][]                  // 역별로 탈 승객 id (visitor 제외)
  events: LegEvent[]                    // 인덱스 = 도착역. 0번은 빈 이벤트
  seats: Seat[]; slots: number[][]      // slots[1..7], slots[0]은 빈 배열. 플레이어 id는 -1
  door: number[]
  player: { slot: number; seat: number | null; stamina: number; backpackFront: boolean
    scansLeft: number; scanned: number[]; claim: number | null; stopHandled: boolean
    seatedLegs: number; firstSeat: { station: number; priority: boolean } | null; manner: number; pushed: boolean }
  visitor: number | null                // yield 단계에서 앞에 선 승객
  rivals: Rival[]                       // contest 단계, 플레이어와 같은 칸의 경쟁자
  history: { station: number; who: number; seat: number }[]  // 하차한 좌석 승객
  ending: 'arrived' | 'exhausted' | null }
type Action =
  | { type: 'scan'; who: number } | { type: 'claim'; who: number | null }
  | { type: 'grab'; reaction: number | null } | { type: 'endObserve' }
  | { type: 'move'; dir: -1 | 0 | 1; at: number } | { type: 'sitPriority' }
  | { type: 'yield'; accept: boolean }
  | { type: 'sit'; presses: { row: 0 | 1; at: number }[] }   // 빈 배열 = 안 누름
```
`test/helpers.ts`: `testStage: Stage` — 설계 4장의 13개 역과 `mainType`, `board`·`alight`는 모두 1. 파일 맨 위에 "시험용 값, 실제 데이터 아님" 주석.

`config.ts`의 `CONFIG` (타입은 `Config = typeof CONFIG`, `as const` 없이):
```ts
{ observeSec: 8, seatedObserveSec: 3, delaySec: 5, moveSec: 3, backpackDelaySec: 0.5, sitSec: 1.5, grabSec: 0.8,
  claimBonusSec: 0.3, scansPerLeg: 2, slotCap: 2, doorCap: 10, doorKeep: 4,
  startSlot: 4, startStanding: 9, startPriority: 4, prioritySeats: 6, pregnantSeat: { row: 1, slot: 1 },
  boardersTotal: 40, transferFactor: 1.5, throughRate: 0.25, typeMatch: 0.8, trapRate: 0.15, scanExactRate: 0.5,
  crowdMax: [5, 10, 15], pushFactor: [0, 0.1, 0.25, 0.4], backpackPush: 0.5,
  reaction: { fast: 0.6, phone: 1.2, general: 1.8 }, reactionJitter: 0.2,
  stamina: { start: 100, max: 100, stand: -8, stop: -5, sit: 3 },
  score: { leg: 10, firstSeat: 3, stamina: 0.2 }, stars: [60, 90],
  manner: { priority: -20, pregnant: -15, pregnantRefuse: -15, yield: 20 },
  stopRate: 0.15, delayRate: 0.1, noticeRate: 0.2, visitorRate: 0.1, visitorMax: 2 }
```

- [ ] **Step 1:** 환경 파일 작성. scripts: `"test": "node --test test/*.test.ts"`, `"check": "tsc --noEmit"`, `"sim": "node tools/simulate.ts"`. tsconfig: `strict`, `module`/`moduleResolution: nodenext`, `target: es2023`, `noEmit`, `allowImportingTsExtensions`, `erasableSyntaxOnly`, `verbatimModuleSyntax`, `types: ["node"]`. `npm i -D typescript@~7.0.2 @types/node@^24.19.2` (월드컵 게임과 같은 버전).
- [ ] **Step 2: 실패하는 테스트**
```ts
test('같은 키는 같은 값', () => assert.equal(roll('a', 3, 'push'), roll('a', 3, 'push')))
test('키 경계가 섞이지 않는다', () => assert.notEqual(roll('a', 1, 23), roll('a', 12, 3)))
test('고르게 퍼진다', () => {
  const xs = Array.from({ length: 10000 }, (_, i) => roll('s', i))
  assert.ok(xs.every(x => x >= 0 && x < 1))
  for (let b = 0; b < 10; b++) {
    const n = xs.filter(x => Math.floor(x * 10) === b).length
    assert.ok(n > 850 && n < 1150, `${b}: ${n}`)
  }
})
test('가중치 0은 뽑히지 않는다', () => assert.equal(pickWeighted([0, 1, 0], 0), 1))
```
- [ ] **Step 3:** `npm test` → 모듈이 없어 FAIL
- [ ] **Step 4:** 구현. `roll`은 `[seed, ...keys].join('|')`을 해시한다.
```ts
let h = 0x811c9dc5
for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193)
h = Math.imul(h ^ (h >>> 16), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32
```
- [ ] **Step 5:** `npm test && npm run check` → PASS
- [ ] **Step 6:** 커밋 `hip-radar: 실행 환경, 시드 난수, 설정`

### Task 2: 무대 데이터와 노선 색

**Files:** Create `tools/build-stage.ts`, `lines.json`, `stages/line2_morning.json`; Test `test/stage.test.ts`

**Interfaces — Produces:** `buildStage(rows: string[][], period: string): Stage`, 명령 `node tools/build-stage.ts <csv 경로> <기준 연월>`

- [ ] **Step 1:** `update_environment`로 `datafile.seoul.go.kr` 허용을 요청한다. 허용되면 OA-12921의 `서울교통공사_역별 일별 시간대별 승하차인원_20251231.csv`를 스크래치패드의 새 폴더에 받는다. 원본은 커밋하지 않는다. **거절되면 이 Task의 2~6단계를 미루고 Task 3으로 간다**(이후 Task는 `testStage`로 가능). Task 10 전에는 반드시 해결해야 한다.
- [ ] **Step 2:** 인코딩, 머리글, 날짜 범위, 2호선 13개 역의 실제 표기를 확인한다. 역 이름의 괄호 표기 차이를 기록한다.
- [ ] **Step 3: 실패하는 테스트.** 실제 머리글을 그대로 쓴 작은 행 묶음으로 확인한다.
  - 평일만, 07-08시와 08-09시의 합만 쓴다
  - 다른 호선의 같은 이름 역(예: 1호선 신도림)은 제외한다
  - 13개 역 중 하나라도 없으면 역 이름을 담아 Error
  - 완성된 JSON: 역 13개, 순서와 환승이 설계 4장과 같음, `board`와 `alight`의 합이 각각 1(오차 0.001), 모든 값 > 0, `direction === '외선순환'`, `source`와 `period`가 비어 있지 않음
  - 무대에 나오는 모든 노선이 `lines.json`에 있고 색이 `/^#[0-9A-F]{6}$/`
- [ ] **Step 4:** 구현. JSON에는 보정 전 비율을 넣고, 환승역 1.5배는 Task 3에서 `config.transferFactor`로 곱한다. `source`에 데이터 이름과 "환승역 보정은 게임용 값"을 적는다. 공휴일은 평일에서 빼지 않고 그 사실을 주석으로 남긴다.
- [ ] **Step 5:** 역 순서, 환승, 노선 색(1·2·3·4·7호선, 신림선, 신분당선)을 공식 자료로 확인하고 `lines.json`에 `{ "2": { "name": "2호선", "label": "2", "color": "#……", "source": "URL" } }` 형식으로 쓴다. 공식 값을 못 찾은 노선은 사용자에게 보고한다. `source`에 "미확인"이라고 적는다.
- [ ] **Step 6:** `npm test && npm run check` → PASS. 커밋 `hip-radar: 2호선 출근길 무대 데이터`

### Task 3: 승객과 이벤트 생성

**Files:** Create `src/game/create.ts`; Test `test/create.test.ts`

**Interfaces — Consumes:** Task 1. **Produces:** `createRun(seed: string, stage: Stage, opts?: { backpackFront?: boolean; config?: Config }): State`, `lastStation(s: State): number`, 상수 `PLAYER = -1`

규칙:
- `last = stations.length - 1`, 강남 이후 = `last + 1`
- 함정부터 정한다(15%, 세 종류 같은 확률). `wake`, `luggage` → `alight = last + 1`. `call` → `alight ≥ origin + 3`에서 뽑고, 그런 역이 없으면 `wake`. `trapOffset`은 1~4.
- 함정이 아니면 25%는 `last + 1`, 나머지는 `alight` 비율(환승역 × `transferFactor`)로 `origin`보다 뒤의 역에서 뽑는다.
- 유형: 80%는 내릴 역의 `mainType`(강남 이후는 `office`), 20%는 나머지 셋 중 하나. 단서는 설계 7장 표에서 2개.
- `scanStations`: 함정과 강남 이후는 정답만. 그 외 50%는 정답만, 50%는 정답과 이웃 역 하나(`origin`보다 뒤, `last` 이하). 오름차순.
- 역 1~last-1의 탑승 인원 = `round(boardersTotal × 보정한 board 비율)`
- 시작: 일반석 14명, 노약자석 4명(`elder`, 자리는 시드), 서 있는 9명 = 플레이어(칸 4) + `fast` + `phone`(칸 4가 아닌 서로 다른 칸) + 일반 6명. 배려석의 첫 승객은 `pregnant`. NPC 둘은 `alight = last + 1`, 함정 없음. `elder`, `pregnant`도 함정 없음.
- 이벤트: 급정거를 먼저 뽑고, 아니면 지연을 뽑는다. `notice`는 환승역이면 항상, 아니면 20%. `visitor`는 역 1~last-1에서 10%, 앞에서부터 최대 2번, `elder`와 `pregnant` 반반.

- [ ] **Step 1: 실패하는 테스트** (시드 200개로 확인)
```ts
assert.deepEqual(createRun('s1', testStage), createRun('s1', testStage))
assert.notDeepEqual(createRun('s1', testStage).passengers, createRun('s2', testStage).passengers)
```
  - 모든 승객: `alight > origin`, `scanStations`에 `alight` 포함, 길이 1~2
  - `wake`·`luggage`는 `alight === 13`. `call`은 `alight - origin >= 3`이고 `alight <= 12`
  - 일반 승객의 함정 비율 0.12~0.18, 함정 아닌 승객의 유형 일치율 0.77~0.83
  - 일반석 14석이 차 있고, 노약자석은 4석, 서 있는 사람 9명, 칸당 2명 이하
  - 급정거와 지연이 함께 있는 구간 없음, visitor 2명 이하, 환승역은 모두 `notice`
  - `JSON.parse(JSON.stringify(s))`가 `s`와 `deepEqual`
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → `npm test && npm run check` PASS
- [ ] **Step 4:** 커밋 `hip-radar: 승객과 이벤트 생성`

### Task 4: 레이더와 플레이어 시야

**Files:** Create `src/game/radar.ts`; Test `test/radar.test.ts`

**Interfaces — Produces:**
```ts
signalOf(p: Passenger, arriving: number): Signal     // 앉지 않았으면 0
crowdLevel(s: State): 0 | 1 | 2 | 3                   // 칸 + 문 앞 공간 인원
type SeatView = { seat: number; row: 0 | 1; slot: number; kind: Seat['kind']; who: number | null
  signal: Signal; cues: string[]; scan: { stations: number[]; trap: Trap | null } | null }
type PlayerView = { arriving: number; last: number; phase: Phase; crowd: number; seats: SeatView[]
  slotCounts: number[]; player: State['player']; event: LegEvent; stationTypes: PassengerType[] }
playerView(s: State): PlayerView
```
`scan.stations`는 이미 지난 역을 뺀다. `event`는 이번 구간 것이며 `visitor`는 `null`로 가린다.

- [ ] **Step 1: 실패하는 테스트** (`seatedAt: 0`인 승객)
```ts
// 정상: alight 5
assert.deepEqual([1, 2, 3, 4, 5].map(a => signalOf(normal, a)), [0, 0, 1, 2, 3])
// wake, offset 2
assert.deepEqual([1, 2, 3].map(a => signalOf(wake, a)), [0, 3, 0])
// luggage, offset 2
assert.deepEqual([1, 2, 3, 4].map(a => signalOf(luggage, a)), [0, 2, 2, 0])
// call, alight 5
assert.deepEqual([2, 3, 4, 5].map(a => signalOf(call, a)), [0, 3, 2, 3])
```
  - 혼잡도 경계: 5→0, 6→1, 10→1, 11→2, 15→2, 16→3
  - 스캔 전 `scan === null`. `playerView` 결과 JSON에 `"alight"`, `"trapOffset"`, `"scanStations"` 문자열이 없다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → `npm test && npm run check` PASS
- [ ] **Step 4:** 커밋 `hip-radar: 레이더 신호와 스캔`

### Task 5: 관찰, 이동, 도착

**Files:** Create `src/game/step.ts`; Test `test/step.test.ts`

**Interfaces — Produces:** `step(s: State, a: Action): State` (입력을 바꾸지 않는다. 허용되지 않는 행동이면 **같은 참조**를 돌려준다), `arrive(s: State): State` (Task 6이 이어받는 지점)

규칙:
- 관찰: `scan`은 앉은 승객, 남은 횟수 있음, 아직 스캔하지 않음일 때만. `claim`은 일반석·배려석 승객 또는 `null`.
- `grab`: 급정거 구간에서 서 있고 아직 처리하지 않았을 때만. `0 ≤ reaction ≤ 0.8`이면 성공. 아니면 체력 -5, `stop` 방향 칸이 1~7이고 2명 미만이면 1칸 이동. 체력 0이면 즉시 `exhausted`. 처리하지 않은 채 `endObserve`하면 놓친 것으로 처리한다.
- `endObserve`: 서 있으면 `move`, 앉아 있으면 바로 `arrive`.
- `move`: `at + (백팩이면 0.5) ≤ 3`이고 옆 칸이 2명 미만, 혼잡도 3 미만이면 이동. 조건에 안 맞는 이동은 제자리로 처리하고 진행한다. 이어서 `fast`가 설계 9장대로 움직인다(양쪽 모두 가능하면 시드로 선택). 그다음 `arrive`.
- `sitPriority`: `move` 단계, 칸 1, 빈 노약자석이 있을 때. 매너 -20, `firstSeat.priority = true`. 이어서 `fast` 이동과 `arrive`.
- `arrive`: 체력 적용(상한 100). 일반석·배려석에 앉아 있었으면 `seatedLegs + 1`. `station + 1`, `stopHandled`와 `pushed` 초기화, 스캔 2회. 체력 0이면 `exhausted`(강남이어도 우선), 강남이면 `arrived`, 아니면 Task 6의 `board`를 부른다. Task 6 전에는 `phase: 'observe'`로 바로 넘긴다.

- [ ] **Step 1: 실패하는 테스트**
  - 서서 1구간: 체력 92. 앉아서 1구간: 90→93, 99→100
  - 급정거 `reaction: 0.8` → 체력 변화 없음. `0.81`, `null`, `NaN`, `-1` → -5
  - 앉아 있으면 급정거로 체력이 줄지 않는다
  - 같은 단계의 `endObserve` 두 번째 호출, 관찰 중 `move`, 이미 처리한 `grab`, 스캔 3회째, 같은 승객 재스캔 → `assert.equal(step(s, a), s)`
  - 백팩 켬: `at: 2.5` 이동 성공, `at: 2.51` 제자리. 끔: `at: 3` 성공
  - 칸 1에서 왼쪽, 칸 7에서 오른쪽, 2명 있는 칸, 혼잡도 3 → 제자리
  - `fast`가 옆 칸의 강함(함정 포함)으로 이동하고, 이미 강함 앞이면 그대로 있다
  - 노약자석: 칸 1에서만 가능. 매너 -20, 이후 구간에서 `seatedLegs`는 0, 체력은 +3
  - `Object.freeze`를 깊게 적용한 상태로 호출해도 오류가 없다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → `npm test && npm run check` PASS
- [ ] **Step 4:** 커밋 `hip-radar: 관찰, 이동, 도착`

### Task 6: 승하차, 밀림, 양보

**Files:** Create `src/game/boarding.ts`; Modify `src/game/step.ts`; Test `test/boarding.test.ts`

**Interfaces — Produces:** `board(s: State): State` (`yield` 또는 `contest` 단계로 끝난다), `answerYield(s: State, accept: boolean): State`. **Consumes:** Task 7의 `startContest(s: State): State`. Task 7 전에는 `contest` 단계만 설정하는 임시 함수를 `contest.ts`에 둔다.

순서:
1. `alight === station`인 사람이 좌석, 칸, 문 앞 공간에서 나간다. 좌석 승객은 `history`에 남긴다. 찜한 사람이면 찜은 **경쟁이 끝날 때까지** 유지한다.
2. 탑승: visitor는 항상 탄다. 일반 승객은 `door`가 10명이 될 때까지만 타고, 못 탄 사람은 이 판에서 빠진다.
3. visitor 자리: `elder` → 빈 노약자석. `pregnant` → 빈 배려석, 다음 빈 노약자석.
4. 탄 사람 > 내린 사람이면 칸 2부터 7 순서로 밀림을 계산한다. 확률 = `slot / 7 × pushFactor[혼잡도]`, 플레이어가 백팩을 앞으로 멨으면 × 0.5. 난수 키는 `(역, 'push', 사람 id)`. 한 사람은 최대 1칸. 플레이어가 밀리면 `pushed = true`.
5. visitor가 자리를 못 잡았고 플레이어가 앉아 있으면 `yield`, 서 있으면 visitor는 `door` 맨 앞에 서고 `contest`.
- 양보: visitor가 그 좌석에 앉고 플레이어는 그 좌석의 칸에 선다. 매너 +20. 칸이 꽉 찼으면 마지막 일반 승객을 `door`로 옮긴다(NPC는 옮기지 않는다. 일반 승객이 없을 때만 `phone`, `fast` 순서로 옮긴다).
- 거절: visitor는 `door` 맨 앞. 플레이어가 배려석에 앉았고 visitor가 `pregnant`일 때만 매너 -15.
- `door`에는 visitor 때문에 11명까지 있을 수 있다.

- [ ] **Step 1: 실패하는 테스트**
  - 하차한 사람은 어디에도 없고, 좌석 승객이면 `history`에 있다
  - 문 앞 공간 9명 + 탑승 5명 → 10명, 나머지는 어디에도 없다
  - 탄 사람 ≤ 내린 사람 → 아무도 밀리지 않는다. 칸 1은 밀리지 않는다. 2명이 있는 칸으로는 밀리지 않는다
  - 혼잡도 3, 칸 7에서 시드 2,000개의 밀림 비율 0.37~0.43, 백팩이면 0.17~0.23
  - 일반석에서 거절: 매너 0. 배려석에서 임산부 승객 거절: 추가 -15. 배려석에서 어르신 거절: 0
  - 양보: +20, `player.seat === null`, 칸은 그 좌석의 칸, 칸당 2명 이하
  - **Review Focus 5:** 시드 200개를 `boardersTotal: 120`으로 끝까지 진행하면서 매 단계 확인: 한 사람이 두 곳에 없고, 칸당 2명 이하, `door` 11명 이하 (Task 7이 끝나면 통과)
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → 마지막 항목을 뺀 테스트 PASS. 마지막 항목은 Task 7에서 추가한다
- [ ] **Step 4:** 커밋 `hip-radar: 승하차, 밀림, 양보`

### Task 7: 자리 경쟁

**Files:** Modify `src/game/contest.ts`, `src/game/step.ts`; Test `test/contest.test.ts`

**Interfaces — Produces:** `startContest(s: State): State`, `resolveContest(s: State, presses: { row: 0 | 1; at: number }[]): State`

- `startContest`: 플레이어 칸의 `rivals`를 채운다. `at = 기본 반응 + (2r - 1) × 0.2`, `prefers`도 시드로 정한다. 플레이어가 앉아 있거나 자기 칸에 빈 일반석·배려석이 없으면 바로 `resolveContest(s, [])`를 실행한다.
- `resolveContest`는 칸마다 아래 순서로 처리한다.
  1. 사건을 시간순으로 놓는다. 경쟁자 시각은 `at`이며, 노리는 좌석이 플레이어가 찜한 좌석이면 +0.3. 플레이어는 누른 시각. 동점이면 플레이어 먼저.
  2. `0 ≤ at ≤ 1.5`가 아닌 누름은 버린다.
  3. 플레이어가 누른 좌석이 비어 있으면 앉는다. 차 있으면 다음 누름을 본다.
  4. 경쟁자는 `prefers` 줄, 차 있으면 다른 줄에 앉는다. 둘 다 없으면 서 있는다.
  5. "찜한 좌석"은 이번 역에서 찜한 승객이 내린 좌석이다.
- 남은 빈자리는 역 번호와 좌석 번호 순서로 `door` 앞쪽 사람이 앉는다. 노약자석은 제외한다.
- 앉은 승객은 `seatedAt = station`. 플레이어의 첫 착석이면 `firstSeat = { station, priority: false }`. 배려석이면 매너 -15.
- `door`가 4명이 될 때까지 칸 7→1 순서로 2명 미만인 칸을 채운다.
- 찜한 승객이 더 이상 앉아 있지 않으면 `claim = null`. `rivals = []`, `phase = 'observe'`.

- [ ] **Step 1: 실패하는 테스트**
```ts
// 칸에 플레이어와 fast(at 0.6), 위쪽 좌석만 빔
sitAt(0.59) → 플레이어, sitAt(0.6) → 플레이어(동점), sitAt(0.61) → fast
// 같은 상황에서 찜했다면
sitAt(0.9) → 플레이어, sitAt(0.91) → fast
```
  - **Review Focus 2:** `at`이 `NaN`, `-0.1`, `1.51`, 누름 없음 → 플레이어는 앉지 못하고 같은 칸의 경쟁자가 앉는다
  - 일반 승객(1.6~2.0초)만 있으면 1.5초에 눌러도 플레이어가 앉는다
  - 두 자리가 비고 `fast`가 위쪽을 0.6초에 차지: `[{row:0,at:0.7},{row:1,at:0.9}]` → 플레이어는 아래쪽
  - 앞에 아무도 없는 좌석 → `door` 첫 사람. `door`도 비면 빈 채로 남고 다음 역에서 다시 경쟁한다
  - 노약자석이 비어도 일반 승객이 앉지 않는다
  - **Review Focus 4:** 찜한 승객이 내리고 다른 사람이 앉음 → `claim === null`, 다음 역 경쟁에서 0.3초 혜택 없음
  - Task 6의 Review Focus 5 테스트를 `boarding.test.ts`에 추가한다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → `npm test && npm run check` PASS
- [ ] **Step 4:** 커밋 `hip-radar: 자리 경쟁`

### Task 8: 점수와 전체 판 검증

**Files:** Create `src/game/score.ts`; Test `test/score.test.ts`, `test/run.test.ts`

**Interfaces — Produces:** `scoreOf(s: State): { total: number; seat: number; firstSeat: number; stamina: number; manner: number; stars: 0 | 1 | 2 | 3 }`

- [ ] **Step 1: 실패하는 테스트**
  - 역 1에서 앉아 완주, 체력 100, 매너 0 → `110 + 33 + 20 = 163`, 별 3
  - 노약자석만 앉음, 체력 100 → 보너스 0, 합계 `0 + 0 + 20 - 20 = 0`
  - 합계는 0보다 작아지지 않는다. 완주 59→별 1, 60→2, 89→2, 90→3. 녹초는 점수와 무관하게 별 0
  - 시드 100개, 시드로 고른 임의의 행동으로 끝까지: 12구간 안에 `over`가 되고, 같은 행동을 다시 넣으면 최종 상태가 `deepEqual`
  - **Review Focus 3:** 매 행동 뒤 `JSON.parse(JSON.stringify(s))`로 바꿔 끼워도 최종 상태가 같다
  - 행동이 서로 다른 두 판에서도 같은 시드면 `passengers`의 `alight`, `type`, `cues`, `trap`, `scanStations`와 `events`가 같다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현(합계는 마지막에 반올림) → `npm test && npm run check` PASS
- [ ] **Step 4:** 커밋 `hip-radar: 점수와 전체 판 검증`

### Task 9: 봇과 시뮬레이션

**Files:** Create `tools/bots.ts`, `tools/simulate.ts`; Test `test/bots.test.ts`

**Interfaces — Produces:**
```ts
type Plan = { scans: number[]; claim: number | null; dir: -1 | 0 | 1 }
type Remaining = (seat: SeatView) => number | null      // 남은 역 수 추정. null = 내리지 않음
planBy(view: PlayerView, remaining: Remaining): Plan
clueRemaining(view: PlayerView): Remaining               // PlayerView만 받는다
play(seed: string, stage: Stage, bot: 'random' | 'clue' | 'perfect', config?: Config): State
simulate(stage: Stage, seeds: number, config?: Config): Report[]
type Report = { bot: string; avgScore: number; finishRate: number; avgFirstSeat: number | null; noSeatRate: number; stars: [number, number, number, number] }
```
- `planBy`: 좌석 가치 = `1 / 남은 역`(추정이 `null`이거나, 거리 > 남은 역이면 0). 칸 가치 = 위·아래 합. 가장 높은 칸(같으면 가까운 칸, 그다음 번호가 작은 칸)으로 1칸 간다. 목표 칸에서 가치가 높은 승객을 찜한다. 노약자석은 무시한다.
- `clueRemaining`: 스캔했으면 후보의 평균과 함정 정보. 아니면 신호 3→1, 2→2, 1→3, 0 → 겉모습 유형의 주요 역 중 4역 이상 남은 가장 가까운 역(없으면 `null`). 겉모습 유형은 `cues`로 알아낸다.
- 단서 봇의 스캔: 2칸 이내, 신호가 강한 순서로 2명. 스캔한 뒤 새 `PlayerView`로 계획을 다시 세운다.
- 완벽 봇은 `planBy`에 실제 남은 역을 넣는다. 둘의 차이가 정보의 차이만 나타내게 하기 위해서다.
- 무작위 봇: 방향 셋을 같은 확률로, 누르는 시각은 0~1.5초, 스캔과 찜 없음.
- 급정거 성공률 50% / 90% / 90%. 앉기 0.6 ± 0.15초(단서, 완벽). 양보는 세 봇 모두 하지 않는다(매너 점수가 비교를 흐리지 않게).
- `simulate.ts`: 표와 기준별 통과 여부를 출력하고, 하나라도 실패하면 종료 코드 1. 인자로 시드 수를 받는다(기본 1000).

- [ ] **Step 1: 실패하는 테스트**
  - `planBy`: 칸 4에서 칸 5의 남은 역 1, 칸 3의 남은 역 3 → `dir === 1`. 칸 7의 남은 역 1(거리 3) → 무시
  - 같은 시드로 `simulate(testStage, 50)`을 두 번 실행하면 결과가 같다
  - 별 분포의 합이 시드 수와 같다
- [ ] **Step 2:** `npm test` → FAIL
- [ ] **Step 3:** 구현 → `npm test && npm run check` PASS. `npm run sim`이 1분 안에 끝난다
- [ ] **Step 4:** 커밋 `hip-radar: 봇 3종과 시뮬레이션`

### Task 10: 밸런스 조정과 보고

**Files:** Modify `src/game/config.ts`; Create `docs/superpowers/reports/hip-radar-balance.md`

- [ ] **Step 1:** Task 2의 실제 무대 데이터인지 확인하고 `npm run sim`을 실행해 처음 결과를 기록한다.
- [ ] **Step 2:** 기준과 비교한다.
  - 단서 봇 평균 ≥ 무작위 봇 × 1.5
  - 완주율: 단서 ≥ 90%, 무작위 50~70%
  - 완벽 봇 평균 ≥ 단서 봇 × 1.1
- [ ] **Step 3:** 못 맞추면 한 번에 한 값씩 조정한다. 먼저 `typeMatch`, `scanExactRate`, `trapRate`, `reaction`, `stamina`를 바꾼다. 그래도 안 되면 [제안] 값인 `boardersTotal`, `throughRate`, `pushFactor`, `stopRate`를 바꾼다. 매번 바꾼 값과 결과를 보고서에 남긴다.
- [ ] **Step 4:** 조정에 쓰지 않은 다른 시드 1,000개(`b-0`~`b-999`)로 다시 확인한다. 이를 위해 `simulate.ts`에 시드 앞글자를 두 번째 인자로 받게 한다.
- [ ] **Step 5:** 보고서에 봇별 평균 점수, 완주율, 평균 착석 역, 별 분포, 바꾼 설정값, 못 맞춘 기준을 쓴다. **못 맞춘 기준이 있으면 규칙을 바꾸지 말고 선택지를 제시하고 멈춘다.**
- [ ] **Step 6:** 바꾼 값을 설계 문서에도 반영한다. `npm test && npm run check && npm run sim` → 모두 통과. 커밋 `hip-radar: 밸런스 조정과 결과 보고` 후 push
