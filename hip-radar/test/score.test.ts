import { test } from 'node:test'
import assert from 'node:assert/strict'
import { scoreOf } from '../src/game/score.ts'
import type { State } from '../src/game/types.ts'
import { quietRun } from './helpers.ts'

function ended(player: Partial<State['player']>, ending: State['ending'] = 'arrived'): State {
  const s = quietRun()
  return { ...s, phase: 'over', station: 12, ending, player: { ...s.player, ...player } }
}
test('첫 역에서 앉아 완주하면 163점, 별 2개', () => {
  const s = ended({ seatedLegs: 11, firstSeat: { station: 1, priority: false }, stamina: 100 })
  assert.deepEqual(scoreOf(s), { total: 163, seat: 110, firstSeat: 33, stamina: 20, manner: 0, tell: 0, stars: 2 })
})
test('노약자석만 앉으면 보너스가 없다', () => {
  const s = ended({ firstSeat: { station: 1, priority: true }, stamina: 100, manner: -20 })
  assert.deepEqual(scoreOf(s), { total: 0, seat: 0, firstSeat: 0, stamina: 20, manner: -20, tell: 0, stars: 1 })
})
test('점수는 0보다 작아지지 않는다', () => assert.equal(scoreOf(ended({ stamina: 4, manner: -30 })).total, 0))
test('별 기준', () => {
  const stars = (total: number) => scoreOf(ended({ stamina: 0, manner: total })).stars
  assert.deepEqual([89, 90, 169, 170].map(stars), [1, 2, 2, 3])
})
test('녹초면 점수와 상관없이 별이 없다', () => assert.equal(scoreOf(ended({ manner: 100 }, 'exhausted')).stars, 0))
