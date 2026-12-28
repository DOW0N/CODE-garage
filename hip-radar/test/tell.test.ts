import { test } from 'node:test'
import assert from 'node:assert/strict'
import { scoreOf } from '../src/game/score.ts'
import { step } from '../src/game/step.ts'
import type { State } from '../src/game/types.ts'
import { freeze, putPlayer, quietRun, seatPlayer } from './helpers.ts'

/** 왼쪽 1번에 앉은 판. 나머지 좌석의 승객은 alights에 적은 역에서 내린다. */
function seated(alights: Record<number, number> = {}): State {
  const s = seatPlayer(quietRun(), 0)
  for (const [seat, alight] of Object.entries(alights)) s.passengers[s.seats[+seat].who!].alight = alight
  return freeze(s)
}
const tell = (s: State, seat: number) => step(s, { type: 'tell', who: s.seats[seat].who! })
const next = (s: State) => step(s, { type: 'endObserve', station: s.station })
const result = (s: State) => { const { hits, streak, points } = s.player.tellScore; return [hits, streak, points] }

test('일찍 알려 줄수록 점수가 크다', () => {
  for (const [lead, points] of [[1, 1], [2, 2], [3, 4], [4, 12], [5, 14], [6, 16]]) {
    let s = tell(seated({ 2: lead }), 2)
    for (let i = 0; i < lead; i++) { assert.deepEqual(result(s), [0, 0, 0]); s = next(s) }
    assert.deepEqual(result(s), [1, 1, points], `${lead}역 전`)
    assert.deepEqual(s.player.tells, [])
  }
})
test('여섯 역 안에 내리지 않으면 빗나가고 연속 기록이 끊긴다', () => {
  let s = next(tell(seated({ 2: 1 }), 2))
  s = tell(s, 3)
  for (let i = 0; i < 5; i++) s = next(s)
  assert.equal(s.player.tells.length, 1)
  s = next(s)
  assert.deepEqual([result(s), s.player.tells], [[1, 0, 1], []])
})
test('연속으로 맞히면 1점씩, 최대 3점까지 더한다', () => {
  let s = seated({ 1: 1, 2: 2, 3: 3, 4: 4, 5: 5 })
  const points: number[] = []
  for (let seat = 1; seat <= 5; seat++) { s = next(tell(s, seat)); points.push(s.player.tellScore.points) }
  assert.deepEqual(points, [1, 3, 6, 10, 14])
})
test('구간마다 한 명만, 일반석에 앉아 있을 때만, 앉은 다른 승객만 알려 줄 수 있다', () => {
  const s = seated(), told = tell(s, 2)
  assert.equal(tell(told, 3), told)
  assert.equal(tell(next(told), 2).player.tells.length, 1) // 이미 알려 준 승객
  assert.equal(tell(next(told), 3).player.tells.length, 2)
  for (const who of [-1, s.passengers.findIndex(p => p.role === 'fast'), 9999]) assert.equal(step(s, { type: 'tell', who }), s)
  const elder = s.seats.find(x => x.kind === 'priority' && x.who !== null)!.who!
  assert.equal(step(s, { type: 'tell', who: elder }), s)
  const standing = putPlayer(quietRun(), 4)
  assert.equal(tell(standing, 2), standing)
  const base = quietRun(), free = base.seats.findIndex(x => x.kind === 'priority')
  const priority = seatPlayer(base, free)
  assert.equal(tell(priority, 2), priority)
})
test('종점에서 내리는 승객도 맞힌 것으로 친다', () => {
  const base = seatPlayer(quietRun(), 0)
  base.station = 11
  base.passengers[base.seats[2].who!].alight = 12
  const s = next(tell(base, 2))
  assert.deepEqual([s.ending, result(s), scoreOf(s).tell], ['arrived', [1, 1, 1], 1])
})
