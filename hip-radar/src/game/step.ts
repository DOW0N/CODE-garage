import { board } from './boarding.ts'
import { lastStation, PLAYER, SLOTS } from './create.ts'
import { crowdLevel, signalOf } from './radar.ts'
import { roll } from './rng.ts'
import type { Action, State } from './types.ts'

/** 허용되지 않는 행동이면 받은 상태를 그대로 돌려준다. */
export function step(s: State, a: Action): State {
  if (!allowed(s, a)) return s
  // 바뀌지 않는 큰 덩어리는 복사하지 않는다
  const { stage, config, boarders, events, ...rest } = s
  const d: State = { ...structuredClone(rest), stage, config, boarders, events }
  apply(d, a)
  return d
}

function allowed(s: State, a: Action): boolean {
  const { player, phase } = s
  switch (a.type) {
    case 'scan':
      return phase === 'observe' && player.scansLeft > 0 && !player.scanned.includes(a.who)
        && a.who >= 0 && s.seats.some(x => x.who === a.who)
    case 'claim':
      return phase === 'observe'
        && (a.who === null || a.who >= 0 && s.seats.some(x => x.who === a.who && x.kind !== 'priority'))
    case 'grab': return phase === 'observe' && stopPending(s)
    case 'endObserve': return phase === 'observe'
    case 'move': return phase === 'move'
    case 'sitPriority': return phase === 'move' && player.slot === 1 && emptyPriority(s) >= 0
    case 'yield': case 'sit': return false
  }
}

function apply(d: State, a: Action): void {
  switch (a.type) {
    case 'scan':
      d.player.scansLeft--
      d.player.scanned.push(a.who)
      return
    case 'claim':
      d.player.claim = a.who
      return
    case 'grab':
      grab(d, a.reaction)
      return
    case 'endObserve':
      if (stopPending(d)) grab(d, null)
      if (d.phase === 'over') return
      if (d.player.seat === null) d.phase = 'move'
      else { moveFast(d); arrive(d) }
      return
    case 'move': {
      const delay = d.player.backpackFront ? d.config.backpackDelaySec : 0
      const inTime = a.at >= 0 && a.at + delay <= d.config.moveSec
      if (a.dir !== 0 && inTime && crowdLevel(d) < 3) shift(d, PLAYER, d.player.slot, a.dir)
      moveFast(d)
      arrive(d)
      return
    }
    case 'sitPriority':
      leaveSlot(d)
      sitPlayer(d, emptyPriority(d))
      moveFast(d)
      arrive(d)
      return
  }
}

const stopPending = (s: State) =>
  s.events[s.station + 1].stop !== null && s.player.seat === null && !s.player.stopHandled

const emptyPriority = (s: State) => s.seats.findIndex(x => x.kind === 'priority' && x.who === null)

function grab(d: State, reaction: number | null): void {
  d.player.stopHandled = true
  if (reaction !== null && reaction >= 0 && reaction <= d.config.grabSec) return
  shift(d, PLAYER, d.player.slot, d.events[d.station + 1].stop!)
  changeStamina(d, d.config.stamina.stop)
}

function changeStamina(d: State, by: number): void {
  d.player.stamina = Math.max(0, Math.min(d.config.stamina.max, d.player.stamina + by))
  if (d.player.stamina === 0) { d.phase = 'over'; d.ending = 'exhausted' }
}

/** 옆 칸에 자리가 있으면 옮긴다. */
export function shift(d: State, who: number, from: number, dir: -1 | 1): boolean {
  const to = from + dir
  if (to < 1 || to > SLOTS || d.slots[to].length >= d.config.slotCap) return false
  d.slots[from] = d.slots[from].filter(id => id !== who)
  d.slots[to].push(who)
  if (who === PLAYER) d.player.slot = to
  return true
}

export function leaveSlot(d: State): void {
  d.slots[d.player.slot] = d.slots[d.player.slot].filter(id => id !== PLAYER)
}

/** 플레이어를 앉히고 첫 착석과 매너를 기록한다. */
export function sitPlayer(d: State, seat: number): void {
  const { kind } = d.seats[seat]
  d.seats[seat].who = PLAYER
  d.player.seat = seat
  d.player.firstSeat ??= { station: d.station, priority: kind === 'priority' }
  if (kind !== 'general') d.player.manner += d.config.manner[kind]
}

/** 재빠른 출근러는 옆 칸 좌석의 강함 신호를 보고 움직인다. */
function moveFast(d: State): void {
  const who = d.passengers.find(p => p.role === 'fast')!.id
  const slot = d.slots.findIndex(ids => ids.includes(who))
  if (slot < 0 || crowdLevel(d) === 3) return
  const strong = (n: number) => d.seats.some(x => x.slot === n && x.kind !== 'priority' && x.who !== null && x.who >= 0
    && signalOf(d.passengers[x.who], d.station + 1) === 3)
  if (strong(slot)) return
  const dirs = ([-1, 1] as const).filter(dir =>
    slot + dir >= 1 && slot + dir <= SLOTS && strong(slot + dir) && d.slots[slot + dir].length < d.config.slotCap)
  if (dirs.length) shift(d, who, slot, dirs[Math.floor(roll(d.seed, d.station, 'fastMove') * dirs.length)])
}

function arrive(d: State): void {
  const { player } = d
  const seat = player.seat === null ? null : d.seats[player.seat]
  if (seat && seat.kind !== 'priority') player.seatedLegs++
  d.station++
  Object.assign(player, { stopHandled: false, pushed: false, scansLeft: d.config.scansPerLeg })
  changeStamina(d, seat ? d.config.stamina.sit : d.config.stamina.stand)
  if (d.phase === 'over') return
  if (d.station === lastStation(d)) { d.phase = 'over'; d.ending = 'arrived'; return }
  board(d)
}
