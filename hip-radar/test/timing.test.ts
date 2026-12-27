import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRun } from '../src/game/create.ts'
import { phaseSeconds, stopAtSecond } from '../src/game/timing.ts'
import type { Phase } from '../src/game/types.ts'
import { quietRun, seatPlayer, testStage } from './helpers.ts'

test('단계별 제한 시간', () => {
  const s = quietRun()
  assert.equal(phaseSeconds(s), 8)
  s.events[1].delay = true
  assert.equal(phaseSeconds(s), 13)
  seatPlayer(s, 0)
  assert.equal(phaseSeconds(s), 13)
  s.events[1].delay = false
  assert.equal(phaseSeconds(s), 8)
  const at = (phase: Phase) => phaseSeconds({ ...s, phase })
  assert.deepEqual([at('move'), at('contest'), at('yield'), at('over')], [3, 1.5, Infinity, Infinity])
})
test('급정거는 관찰 도중에 뜨고 다시 계산해도 같다', () => {
  for (let i = 0; i < 200; i++) {
    const s = createRun(`t${i}`, testStage)
    s.events[1].stop = 1
    const at = stopAtSecond(s)!
    assert.ok(at >= 2 && at <= phaseSeconds(s) - 1, String(at))
    assert.equal(stopAtSecond(JSON.parse(JSON.stringify(s))), at)
  }
})
test('급정거가 없거나, 처리했거나, 앉아 있거나, 관찰이 아니면 없다', () => {
  const s = quietRun()
  assert.equal(stopAtSecond(s), null)
  s.events[1].stop = 1
  assert.notEqual(stopAtSecond(s), null)
  assert.equal(stopAtSecond({ ...s, phase: 'move' }), null)
  assert.equal(stopAtSecond({ ...s, player: { ...s.player, stopHandled: true } }), null)
  assert.equal(stopAtSecond(seatPlayer(s, 0)), null)
})
