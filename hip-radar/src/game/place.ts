import { PLAYER, SLOTS } from './create.ts'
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
