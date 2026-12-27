import { PLAYER, SLOTS } from './create.ts'
import { roll } from './rng.ts'
import type { State } from './types.ts'

// 상태의 복사본(d)을 직접 고치는 함수들. step 안에서만 쓴다.

/** 옆 칸에 자리가 있으면 옮긴다. */
export function shift(d: State, who: number, from: number, dir: -1 | 1): boolean {
  const to = from + dir
  if (to < 1 || to > SLOTS || d.slots[to].length >= d.config.slotCap) return false
  d.slots[from] = d.slots[from].filter(id => id !== who)
  d.slots[to].push(who)
  if (who === PLAYER) d.player.slot = to
  return true
}

/** 막힌 옆 칸으로 "잠시만요" 하고 지나간다. 꽉 찼으면 그 칸의 한 사람과 자리를 바꾼다. */
export function excuse(d: State, dir: -1 | 1): void {
  const from = d.player.slot, to = from + dir
  if (d.player.excuses < 1 || to < 1 || to > SLOTS) return
  const there = d.slots[to]
  const other = there.length >= d.config.slotCap ? there[Math.floor(roll(d.seed, d.station, 'excuse') * there.length)] : null
  d.player.excuses--
  leaveSlot(d)
  if (other !== null) d.slots[from].push(other)
  d.slots[to] = [...there.filter(id => id !== other), PLAYER]
  d.player.slot = to
}

export function leaveSlot(d: State): void {
  d.slots[d.player.slot] = d.slots[d.player.slot].filter(id => id !== PLAYER)
}

/** 플레이어를 앉히고 첫 착석과 매너를 기록한다. */
export function sitPlayer(d: State, seat: number): void {
  const { kind } = d.seats[seat]
  d.seats[seat].who = PLAYER
  d.player.seat = seat
  const last = d.history.findLast(h => h.seat === seat)
  if (last) last.taken = true
  d.player.firstSeat ??= { station: d.station, priority: kind === 'priority' }
  if (kind !== 'general') d.player.manner += d.config.manner[kind]
}
