import { test } from 'node:test'
import assert from 'node:assert/strict'
import { reviewOf, shareText } from '../src/game/review.ts'
import { step } from '../src/game/step.ts'
import type { State } from '../src/game/types.ts'
import { putPlayer, quietRun } from './helpers.ts'

/** 칸 4 왼쪽 승객이 대림(역 1)에서 내리는 판 */
function leaver(): { s: State; who: number } {
  const s = putPlayer(quietRun(), 4)
  const who = s.seats[3].who!
  Object.assign(s.passengers[who], { alight: 1, type: 'transfer', cues: ['환승 시간표 메모', '환승 안내 화면'] })
  s.slots[4] = [-1]
  return { s, who }
}
const ride = (s: State) => step(step(s, { type: 'endObserve', station: 0 }), { type: 'move', dir: 0, at: 3 })

test('겉모습이 역과 맞으면 단서를 알려 준다', () => {
  const { s, who } = leaver()
  const end = step(ride(s), { type: 'sit', presses: [] })
  assert.deepEqual(reviewOf(end), [{ who, station: 1, cues: s.passengers[who].cues, text: '대림에서 내렸어요. 환승 시간표 메모가 단서였어요', missed: true }])
})
test('겉모습이 역과 다르면 알기 어려웠다고 한다', () => {
  const { s, who } = leaver()
  s.passengers[who].type = 'office'
  assert.equal(reviewOf(ride(s))[0].text, '대림에서 내렸어요. 겉모습만으로는 알기 어려웠어요')
})
test('내가 앉은 자리는 놓친 단서가 아니다', () => {
  const { s } = leaver()
  const end = step(ride(s), { type: 'sit', presses: [{ row: 0, at: 0.1 }] })
  assert.equal(end.player.seat, 3)
  assert.equal(end.history[0].taken, true)
  assert.equal(reviewOf(end)[0].missed, false)
})
test('2칸 밖에서 내린 사람은 놓친 단서가 아니다', () => {
  const { s } = leaver()
  assert.equal(reviewOf(ride(putPlayer(s, 7)))[0].missed, false)
})
test('놓친 단서가 먼저, 나머지는 내린 순서다', () => {
  const s = quietRun()
  const [a, b, c] = [0, 1, 2].map(i => s.seats[i].who!)
  s.history = [a, b, c].map((who, i) => ({ station: i + 1, who, seat: i, taken: false }))
  s.player.noticed = [c]
  assert.deepEqual(reviewOf(s).map(r => r.who), [c, a, b])
})
test('속은 함정을 설명한다', () => {
  const s = quietRun()
  const [a, b, c] = [0, 1, 2].map(i => s.seats[i].who!)
  s.passengers[a].trap = 'wake'
  Object.assign(s.passengers[b], { trap: 'luggage', type: 'far', cues: ['목베개'] })
  Object.assign(s.passengers[c], { trap: 'call', alight: 4, type: 'office' })
  s.player.noticed = [a, b, c]
  s.history = [{ station: 4, who: c, seat: 2, taken: false }]
  assert.deepEqual(reviewOf(s).map(r => r.text), [
    '신림에서 내렸어요. 겉모습만으로는 알기 어려웠어요. 통화할 때는 아직 멀었어요',
    '내리지 않았어요. 졸다가 깼을 뿐이었어요',
    '내리지 않았어요. 짐을 정리했을 뿐이었어요. 목베개가 단서였어요',
  ])
})
test('노약자석 승객은 단서가 보이지 않으므로 뺀다', () => {
  const s = quietRun()
  s.history = [{ station: 1, who: s.seats[14].who ?? s.seats[15].who!, seat: 14, taken: false }]
  assert.deepEqual(reviewOf(s), [])
})
test('공유 글에는 승객 정보가 없다', () => {
  const score = { total: 84, seat: 70, firstSeat: 0, stamina: 14, manner: 0, tell: 0, stars: 2 } as const
  assert.equal(shareText('오늘의 출근길 12/27', score, 7), '엉덩이 레이더 | 오늘의 출근길 12/27 | ★★☆ 84점 | 7구간 앉아 감')
})
