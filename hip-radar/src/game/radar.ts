import { contestView } from './contest.ts'
import { lastStation } from './create.ts'
import { doingOf } from './words.ts'
import type { LegEvent, Passenger, PassengerType, Phase, Row, Seat, Signal, State, Trap } from './types.ts'

/** 곧 도착할 역이 arriving일 때 레이더에 뜨는 신호. */
export function signalOf(p: Passenger, arriving: number): Signal {
  if (p.seatedAt === null) return 0
  const fakeFrom = p.seatedAt + p.trapOffset
  if (p.trap === 'wake') return arriving === fakeFrom ? 3 : 0
  if (p.trap === 'luggage') return arriving === fakeFrom || arriving === fakeFrom + 1 ? 2 : 0
  const left = p.alight - arriving + 1
  if (p.trap === 'call' && left === 3) return 3
  return left === 1 ? 3 : left === 2 ? 2 : left === 3 ? 1 : 0
}

export function crowdLevel(s: Pick<State, 'slots' | 'door' | 'config'>): 0 | 1 | 2 | 3 {
  const standing = s.slots.flat().length + s.door.length
  const i = s.config.crowdMax.findIndex(max => standing <= max)
  return (i < 0 ? 3 : i) as 0 | 1 | 2 | 3
}

export type SeatView = {
  seat: number; row: Row; slot: number; kind: Seat['kind']; who: number | null
  /** 모습으로 알 수 있는 어르신이나 임산부 */
  guest: 'elder' | 'pregnant' | null
  signal: Signal; doing: string; cues: string[]; scan: { stations: number[]; trap: Trap | null } | null
}
export type PlayerView = {
  arriving: number; last: number; phase: Phase; crowd: number; seats: SeatView[]
  slotCounts: number[]; doorCount: number; player: State['player']; event: LegEvent; stationTypes: PassengerType[]
  canSitPriority: boolean; visitor: { who: number; guest: SeatView['guest'] } | null; contest: ReturnType<typeof contestView>
}

/** 서 있는 칸에서 두 칸 안에 뜬 중간 이상 신호. */
export const nearSignals = ({ seats, player }: PlayerView) =>
  seats.filter(x => x.signal >= 2 && x.kind !== 'priority' && Math.abs(x.slot - player.slot) <= 2)

const guestOf = ({ role }: Passenger): SeatView['guest'] => role === 'elder' || role === 'pregnant' ? role : null

/** 플레이어가 볼 수 있는 정보만 담는다. 화면과 단서 봇은 이것만 읽는다. */
export function playerView(s: State): PlayerView {
  const arriving = s.station + 1
  const last = lastStation(s)
  return {
    arriving, last, phase: s.phase, crowd: crowdLevel(s),
    seats: s.seats.map((seat, i) => {
      const p = seat.who === null || seat.who < 0 ? null : s.passengers[seat.who]
      // 도착역 이후까지 가는 사람의 "곧 내림" 신호는 이 판에서 뜻이 없어 숨긴다
      const signal = !p || (!p.trap && p.alight > last) ? 0 : signalOf(p, arriving)
      return {
        seat: i, row: seat.row, slot: seat.slot, kind: seat.kind, who: seat.who, guest: p && guestOf(p), signal,
        doing: p ? doingOf(signal, p.trap, p.id, p.trap === 'call' && p.alight - arriving === 2) : '',
        cues: p?.cues ?? [],
        scan: p && s.player.scanned.includes(p.id)
          ? { stations: p.scanStations.filter(x => x >= arriving), trap: p.trap } : null,
      }
    }),
    slotCounts: s.slots.map(x => x.length),
    doorCount: s.door.length,
    player: s.player,
    event: { ...s.events[arriving] ?? s.events[0], visitor: null },
    stationTypes: s.stage.stations.map(x => x.mainType),
    canSitPriority: s.phase === 'move' && s.player.slot === 1 && s.seats.some(x => x.kind === 'priority' && x.who === null),
    visitor: s.phase === 'yield' ? { who: s.visitor!, guest: guestOf(s.passengers[s.visitor!]) } : null,
    contest: contestView(s),
  }
}
