import { PLAYER, SLOTS } from './create.ts'
import { leaveSlot, sitPlayer } from './place.ts'
import { roll } from './rng.ts'
import type { Press, Rival, Row, State } from './types.ts'

/** 칸 앞의 빈 좌석 인덱스. 노약자석은 경쟁 대상이 아니다. */
const openSeats = (d: State, slot: number) =>
  d.seats.flatMap((x, i) => x.slot === slot && x.kind !== 'priority' && x.who === null ? [i] : [])

function rivalsAt(d: State, slot: number): Rival[] {
  return d.slots[slot].filter(id => id !== PLAYER).map(who => {
    const { role } = d.passengers[who]
    const base = role === 'fast' || role === 'phone' ? d.config.reaction[role] : d.config.reaction.general
    return {
      who,
      at: base + (2 * roll(d.seed, d.station, 'react', who) - 1) * d.config.reactionJitter,
      prefers: (roll(d.seed, d.station, 'prefer', who) < 0.5 ? 0 : 1) as Row,
    }
  })
}

export function startContest(d: State): void {
  if (d.player.seat === null && openSeats(d, d.player.slot).length) {
    d.phase = 'contest'
    d.rivals = rivalsAt(d, d.player.slot)
  } else resolveContest(d, [])
}

export function resolveContest(d: State, presses: Press[]): void {
  for (let slot = 1; slot <= SLOTS; slot++) resolveSlot(d, slot, slot === d.player.slot && d.player.seat === null ? presses : [])

  // 남은 자리는 문 앞 사람이 앉는다
  for (let slot = 1; slot <= SLOTS; slot++) {
    for (const seat of openSeats(d, slot)) if (d.door.length) sit(d, d.door.shift()!, seat)
  }
  for (let slot = SLOTS; slot >= 1; slot--) {
    while (d.door.length > d.config.doorKeep && d.slots[slot].length < d.config.slotCap) d.slots[slot].push(d.door.shift()!)
  }

  if (!d.seats.some(x => x.who === d.player.claim)) d.player.claim = null
  d.rivals = []
  d.phase = 'observe'
}

function sit(d: State, who: number, seat: number): void {
  d.seats[seat].who = who
  d.passengers[who].seatedAt = d.station
}

const claimedSeat = (d: State) =>
  d.history.find(h => h.station === d.station && h.who === d.player.claim)?.seat

/** 경쟁자마다 노리는 줄과 앉는 시각. 찜한 좌석이면 늦어진다. */
function rivalTries(d: State, slot: number): { who: number; at: number; row: Row }[] {
  const open = openSeats(d, slot)
  return rivalsAt(d, slot).map(r => {
    const target = open.find(i => d.seats[i].row === r.prefers) ?? open[0]
    return { who: r.who, row: d.seats[target].row, at: r.at + (target === claimedSeat(d) ? d.config.claimBonusSec : 0) }
  })
}

/** 플레이어가 고를 수 있는 빈자리. takenAt = 가만히 있으면 뺏기는 시각. */
export function contestView(d: State): { row: Row; claimed: boolean; takenAt: number | null }[] {
  if (d.phase !== 'contest') return []
  const tries = rivalTries(d, d.player.slot).filter(t => t.at <= d.config.sitSec)
  return openSeats(d, d.player.slot).map(i => {
    const { row } = d.seats[i]
    return { row, claimed: i === claimedSeat(d), takenAt: tries.find(t => t.row === row)?.at ?? null }
  })
}

function resolveSlot(d: State, slot: number, presses: Press[]): void {
  const open = openSeats(d, slot)
  if (!open.length) return
  const seatIn = (row: Row) => open.find(i => d.seats[i].row === row && d.seats[i].who === null)

  const tries = [
    ...presses.filter(p => p.at >= 0 && p.at <= d.config.sitSec).map(p => ({ who: PLAYER, at: p.at, row: p.row })),
    ...rivalTries(d, slot),
  ]
  tries.sort((a, b) => a.at - b.at || a.who - b.who) // 플레이어는 -1이라 동점에서 먼저다

  for (const t of tries) {
    if (t.who === PLAYER) {
      const seat = seatIn(t.row)
      if (d.player.seat !== null || seat === undefined) continue
      leaveSlot(d)
      sitPlayer(d, seat)
    } else {
      const seat = seatIn(t.row) ?? seatIn(t.row === 0 ? 1 : 0)
      if (seat === undefined) continue
      d.slots[slot] = d.slots[slot].filter(id => id !== t.who)
      sit(d, t.who, seat)
    }
  }
}
