// 시험용 값, 실제 데이터 아님
import { CONFIG, type Config } from '../src/game/config.ts'
import { createRun, PLAYER } from '../src/game/create.ts'
import type { PassengerType, Stage, State } from '../src/game/types.ts'

const rows: [string, string | null, PassengerType][] = [
  ['신도림', '1호선', 'office'], ['대림', '7호선', 'transfer'], ['구로디지털단지', null, 'it'], ['신대방', null, 'office'],
  ['신림', '신림선', 'transfer'], ['봉천', null, 'office'], ['서울대입구', null, 'student'], ['낙성대', null, 'student'],
  ['사당', '4호선', 'transfer'], ['방배', null, 'office'], ['서초', null, 'office'], ['교대', '3호선', 'transfer'],
  ['강남', '신분당선', 'office'],
]

export const testStage: Stage = {
  id: 'test', line: '2호선', direction: '외선순환', source: '시험용', period: '시험용',
  stations: rows.map(([name, transfer, mainType]) => ({ name, transfer, mainType, board: 1, alight: 1 })),
}

/** 밸런스를 조정해도 규칙 테스트가 흔들리지 않게 고정한 값. */
export const testConfig: Config = {
  ...CONFIG, boardersTotal: 40, pushFactor: [0, 0.1, 0.25, 0.4], stopRate: 0.15,
  startPriority: 4, excuses: 0, scansPerLeg: 2, reaction: { fast: 0.6, phone: 1.2, general: 1.8 }, reactionJitter: 0.2, doorKeep: 4, crowdMax: [5, 10, 15], stamina: { ...CONFIG.stamina, stop: -5 },
}

/** 깊게 얼려서, 상태를 직접 고치는 코드가 있으면 오류가 나게 한다. */
export function freeze<T>(x: T): T {
  if (x && typeof x === 'object' && !Object.isFrozen(x)) { Object.freeze(x); Object.values(x).forEach(freeze) }
  return x
}

/** 이벤트와 새 승객이 없고, 아무도 도중에 내리지 않는 조용한 판. */
export function quietRun(seed = 'q'): State {
  const s = createRun(seed, testStage, { config: testConfig })
  s.events = s.events.map(() => ({ stop: null, delay: false, notice: false, visitor: null }))
  s.boarders = s.boarders.map(() => [])
  for (const p of s.passengers) Object.assign(p, { alight: 13, trap: null, scanStations: [13] })
  return s
}

/** 플레이어만 옮긴다. 자리가 없으면 그 칸의 일반 승객과 바꾼다. */
export function putPlayer(s: State, slot: number): State {
  s.slots[s.player.slot] = s.slots[s.player.slot].filter(id => id !== PLAYER)
  if (s.slots[slot].length >= 2) s.slots[s.player.slot].push(s.slots[slot].pop()!)
  s.slots[slot].push(PLAYER)
  s.player.slot = slot
  return s
}

export function seatPlayer(s: State, seat: number): State {
  s.slots[s.player.slot] = s.slots[s.player.slot].filter(id => id !== PLAYER)
  s.seats[seat].who = PLAYER
  s.player.seat = seat
  s.player.firstSeat = { station: s.station, priority: s.seats[seat].kind === 'priority' }
  return s
}
