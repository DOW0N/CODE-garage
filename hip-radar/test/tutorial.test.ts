import { test } from 'node:test'
import assert from 'node:assert/strict'
import { playerView } from '../src/game/radar.ts'
import { step } from '../src/game/step.ts'
import { createTutorial, TARGET_SEAT, TELL_SEAT, tipFor, tutorialAllows } from '../src/game/tutorial.ts'
import type { Action } from '../src/game/types.ts'
import { testStage } from './helpers.ts'

test('안내대로 하면 두 번째 역에서 앉아 완주한다', () => {
  let s = createTutorial(testStage)
  const who = s.seats[TARGET_SEAT].who!
  assert.deepEqual(s.stage.stations.map(x => x.name), ['신림', '봉천', '서울대입구', '낙성대'])
  assert.equal(tipFor(s, null), 'tap')
  assert.equal(tipFor(s, 0), 'tap')
  const go = (a: Action) => {
    assert.equal(tutorialAllows(s, TARGET_SEAT, a), true, JSON.stringify(a))
    const next = step(s, a)
    assert.notEqual(next, s)
    s = next
    return tipFor(s, TARGET_SEAT)
  }
  assert.equal(tipFor(s, TARGET_SEAT), 'scan')
  assert.equal(playerView(s).seats[TARGET_SEAT].signal, 2)
  assert.equal(go({ type: 'scan', who }), 'claim')
  assert.equal(go({ type: 'claim', who }), 'move')
  assert.equal(go({ type: 'endObserve', station: 0 }), 'move')
  assert.equal(go({ type: 'move', dir: 1, at: 0 }), 'wait')
  assert.equal(playerView(s).seats[TARGET_SEAT].signal, 3)
  assert.equal(go({ type: 'endObserve', station: 1 }), 'wait')
  assert.equal(go({ type: 'move', dir: 0, at: 3 }), 'sit')
  assert.deepEqual(playerView(s).contest, [{ row: 0, claimed: true, takenAt: null }])
  assert.equal(go({ type: 'sit', presses: [{ row: 0, at: 0 }] }), 'tell')
  assert.equal(s.player.seat, TARGET_SEAT)
  assert.equal(playerView(s).seats[TELL_SEAT].signal, 3)
  assert.equal(tutorialAllows(s, null, { type: 'endObserve', station: 2 }), false)
  assert.equal(go({ type: 'tell', who: s.seats[TELL_SEAT].who! }), 'done')
  go({ type: 'endObserve', station: 2 })
  assert.deepEqual([s.ending, s.player.tellScore.hits], ['arrived', 1])
})
test('안내하지 않은 행동은 막는다', () => {
  let s = createTutorial(testStage)
  const who = s.seats[TARGET_SEAT].who!, other = s.seats[0].who!
  const no = (a: Action, selected = TARGET_SEAT) => assert.equal(tutorialAllows(s, selected, a), false, JSON.stringify(a))
  no({ type: 'scan', who: other }); no({ type: 'claim', who }); no({ type: 'endObserve', station: 0 }); no({ type: 'scan', who }, 0)
  s = step(step(step(s, { type: 'scan', who }), { type: 'claim', who }), { type: 'endObserve', station: 0 })
  no({ type: 'move', dir: 0, at: 0 }); no({ type: 'move', dir: -1, at: 0 })
  s = step(step(s, { type: 'move', dir: 1, at: 0 }), { type: 'endObserve', station: 1 })
  no({ type: 'move', dir: 1, at: 0 })
  s = step(s, { type: 'move', dir: 0, at: 3 })
  no({ type: 'sit', presses: [] })
})
test('튜토리얼은 언제나 같다', () => assert.deepEqual(createTutorial(testStage), createTutorial(testStage)))
