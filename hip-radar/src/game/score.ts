import { lastStation } from './create.ts'
import type { State } from './types.ts'

export type Score = { total: number; seat: number; firstSeat: number; stamina: number; manner: number; tell: number; stars: 0 | 1 | 2 | 3 }

export function scoreOf(s: State): Score {
  const { score, stars: goals } = s.config
  const { firstSeat: first, seatedLegs, stamina: left, manner, tellScore } = s.player
  const seat = seatedLegs * score.leg
  const firstSeat = first && !first.priority ? (lastStation(s) - first.station) * score.firstSeat : 0
  const stamina = left * score.stamina
  const total = Math.max(0, Math.round(seat + firstSeat + stamina + manner + tellScore.points))
  const stars = s.ending === 'arrived' ? 1 + goals.filter(goal => total >= goal).length : 0
  return { total, seat, firstSeat, stamina, manner, tell: tellScore.points, stars: stars as Score['stars'] }
}
