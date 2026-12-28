import type { Config } from './config.ts'

/** 자주 내리는 역의 특징. far는 이 판의 마지막 역보다 멀리 가는 사람이다. */
export type PassengerType = 'far' | 'it' | 'student' | 'transfer' | 'office'
export type Trap = 'wake' | 'luggage' | 'call'
export type Role = 'general' | 'fast' | 'phone' | 'elder' | 'pregnant'
export type Signal = 0 | 1 | 2 | 3
export type Row = 0 | 1

export type Station = { name: string; transfer: string | null; board: number; alight: number; mainType: PassengerType }
export type Stage = { id: string; line: string; direction: string; source: string; period: string; stations: Station[] }

export type Passenger = {
  /** passengers 배열의 인덱스와 같다. */
  id: number
  role: Role
  type: PassengerType
  origin: number
  /** 마지막 역 번호 + 1이면 도착역 이후까지 간다. */
  alight: number
  cues: string[]
  trap: Trap | null
  trapOffset: number
  scanStations: number[]
  seatedAt: number | null
}

/** 노약자석(priority)의 slot은 1이다. */
export type Seat = { kind: 'general' | 'pregnant' | 'priority'; row: Row; slot: number; who: number | null }
export type LegEvent = { stop: -1 | 1 | null; delay: boolean; notice: boolean; visitor: number | null }
export type Phase = 'observe' | 'move' | 'yield' | 'contest' | 'over'
export type Rival = { who: number; at: number; prefers: Row }
export type Press = { row: Row; at: number }

export type State = {
  version: 3
  seed: string
  stage: Stage
  config: Config
  phase: Phase
  /** 마지막으로 떠난 역. 곧 도착할 역은 station + 1. */
  station: number
  passengers: Passenger[]
  /** 역별로 탈 승객 id. visitor는 events에 있다. */
  boarders: number[][]
  /** 인덱스 = 도착역. */
  events: LegEvent[]
  seats: Seat[]
  /** slots[1]~slots[7]에 서 있는 사람 id. 플레이어는 -1. */
  slots: number[][]
  door: number[]
  player: {
    slot: number
    seat: number | null
    stamina: number
    backpackFront: boolean
    scansLeft: number
    scanned: number[]
    claim: number | null
    stopHandled: boolean
    seatedLegs: number
    firstSeat: { station: number; priority: boolean } | null
    manner: number
    /** 막힌 칸으로 갈 때 쓰는 "잠시만요"가 남은 횟수 */
    excuses: number
    /** 곧 일어날 거라고 알려 준 승객. since = 알려 줄 때 마지막으로 떠난 역. */
    tells: { who: number; since: number }[]
    tellScore: { hits: number; streak: number; points: number }
    pushed: boolean
    /** 서 있을 때 2칸 이내에서 중간 이상 신호를 보인 승객. 결과 해설에 쓴다. */
    noticed: number[]
  }
  visitor: number | null
  rivals: Rival[]
  /** 좌석에서 내린 승객. taken은 그 자리에 플레이어가 앉았는지. */
  history: { station: number; who: number; seat: number; taken: boolean }[]
  ending: 'arrived' | 'exhausted' | null
}

export type Action =
  | { type: 'scan'; who: number }
  | { type: 'claim'; who: number | null }
  | { type: 'tell'; who: number }
  | { type: 'grab'; reaction: number | null }
  /** station은 화면이 보고 있던 역. 두 번 눌려도 다음 구간까지 넘기지 않게 한다. */
  | { type: 'endObserve'; station: number }
  | { type: 'move'; dir: -1 | 0 | 1; at: number }
  | { type: 'sitPriority' }
  | { type: 'yield'; accept: boolean }
  | { type: 'sit'; presses: Press[] }
