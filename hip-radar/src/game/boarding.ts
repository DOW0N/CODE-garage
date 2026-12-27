import { startContest } from './contest.ts'
import { PLAYER, SLOTS } from './create.ts'
import { shift } from './place.ts'
import { crowdLevel } from './radar.ts'
import { roll } from './rng.ts'
import type { State } from './types.ts'

/** 역에 도착한 뒤: 하차 → 탑승 → 밀림 → 양보 또는 자리 경쟁 */
export function board(d: State): void {
  const leaving = (id: number) => id !== PLAYER && d.passengers[id].alight === d.station
  let off = 0
  d.seats.forEach((seat, i) => {
    if (seat.who === null || !leaving(seat.who)) return
    d.history.push({ station: d.station, who: seat.who, seat: i, taken: false })
    seat.who = null
    off++
  })
  const stay = (ids: number[]) => ids.filter(id => {
    if (leaving(id)) off++
    return !leaving(id)
  })
  d.slots = d.slots.map(stay)
  d.door = stay(d.door)

  const boarding = d.boarders[d.station].slice(0, Math.max(0, d.config.doorCap - d.door.length))
  d.door.push(...boarding)
  const visitor = d.events[d.station].visitor
  const on = boarding.length + (visitor === null ? 0 : 1)

  // 자리를 못 찾은 방문 승객은 플레이어 앞(yield) 또는 문 앞에 선다
  const waiting = visitor !== null && !seatVisitor(d, visitor)
  const yields = waiting && d.player.seat !== null
  if (waiting && !yields) d.door.unshift(visitor)

  if (on > off) push(d)

  if (yields) { d.visitor = visitor; d.phase = 'yield' }
  else startContest(d)
}

function seatVisitor(d: State, who: number): boolean {
  const kinds = d.passengers[who].role === 'pregnant' ? ['pregnant', 'priority'] : ['priority']
  for (const kind of kinds) {
    const seat = d.seats.find(x => x.kind === kind && x.who === null)
    if (!seat) continue
    seat.who = who
    d.passengers[who].seatedAt = d.station
    return true
  }
  return false
}

function push(d: State): void {
  const factor = d.config.pushFactor[crowdLevel(d)]
  // 앞 칸부터 처리해서 한 사람이 두 번 밀리지 않는다
  for (let slot = 2; slot <= SLOTS; slot++) {
    for (const who of [...d.slots[slot]]) {
      const guard = who === PLAYER && d.player.backpackFront ? d.config.backpackPush : 1
      if (roll(d.seed, d.station, 'push', who) >= slot / SLOTS * factor * guard) continue
      if (shift(d, who, slot, -1) && who === PLAYER) d.player.pushed = true
    }
  }
}

export function answerYield(d: State, accept: boolean): void {
  const visitor = d.visitor!
  const seat = d.seats[d.player.seat!]
  d.visitor = null
  if (accept) {
    seat.who = visitor
    d.passengers[visitor].seatedAt = d.station
    if (d.slots[seat.slot].length >= d.config.slotCap) makeRoom(d, seat.slot)
    d.slots[seat.slot].push(PLAYER)
    d.player.slot = seat.slot
    d.player.seat = null
    d.player.manner += d.config.manner.yield
  } else {
    d.door.unshift(visitor)
    if (seat.kind === 'pregnant' && d.passengers[visitor].role === 'pregnant') d.player.manner += d.config.manner.pregnantRefuse
  }
  startContest(d)
}

/** 꽉 찬 칸에서 한 명을 문 앞으로 옮긴다. 경쟁 NPC는 다른 사람이 없을 때만 옮긴다. */
function makeRoom(d: State, slot: number): void {
  const ids = d.slots[slot]
  const role = (id: number) => d.passengers[id].role
  const who = ids.findLast(id => role(id) !== 'fast' && role(id) !== 'phone') ?? ids.find(id => role(id) === 'phone') ?? ids[0]
  d.slots[slot] = ids.filter(id => id !== who)
  d.door.push(who)
}
