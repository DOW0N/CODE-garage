import { test } from 'node:test'
import assert from 'node:assert/strict'
import { clueRemaining, planBy, simulate } from '../tools/bots.ts'
import { playerView, type SeatView } from '../src/game/radar.ts'
import { quietRun, testStage } from './helpers.ts'

const plan = (left: Record<number, number>) =>
  planBy(playerView(quietRun()), seat => seat.row === 0 ? left[seat.slot] ?? null : null)

test('곧 비는 좌석 쪽으로 간다', () => {
  const p = plan({ 5: 1, 3: 3 })
  assert.equal(p.dir, 1)
  assert.equal(p.claim, quietRun().seats[4].who)
})
test('제때 닿을 수 없는 좌석은 무시한다', () => {
  assert.equal(plan({ 7: 1 }).dir, 0)
  assert.equal(plan({ 7: 3 }).dir, 1)
  assert.equal(plan({ 7: 1, 3: 3 }).dir, -1)
})
test('단서로 남은 역을 추정한다', () => {
  const view = playerView(quietRun()) // 곧 도착할 역 = 1
  const seat = (over: Partial<SeatView>): SeatView => ({ ...view.seats[0], signal: 0, cues: [], scan: null, ...over })
  const left = clueRemaining(view)
  assert.deepEqual([3, 2, 1].map(signal => left(seat({ signal: signal as 1 | 2 | 3 }))), [1, 2, 3])
  assert.equal(left(seat({ cues: ['전공 서적'] })), 6) // 서울대입구
  assert.equal(left(seat({ cues: ['노트북 백팩'] })), null) // 구로디지털단지는 2역 남음 → 신호가 없으니 아니다
  assert.equal(left(seat({ signal: 3, cues: ['목베개'] })), null) // 들썩여도 멀리 간다
  assert.equal(left(seat({ signal: 3, scan: { stations: [13], trap: 'wake' } })), null)
  assert.equal(left(seat({ signal: 3, scan: { stations: [3], trap: 'call' } })), 3)
  assert.equal(left(seat({ scan: { stations: [4, 5], trap: null } })), 4.5)
})
test('시뮬레이션은 다시 돌려도 같고 별 분포의 합은 판 수와 같다', () => {
  const a = simulate(testStage, 50)
  assert.deepEqual(simulate(testStage, 50), a)
  assert.deepEqual(a.map(r => r.bot), ['random', 'clue', 'perfect'])
  for (const r of a) assert.equal(r.stars.reduce((x, y) => x + y), 50)
})
