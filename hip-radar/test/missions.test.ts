import { test } from 'node:test'
import assert from 'node:assert/strict'
import { achieved, missionAt, MISSIONS } from '../src/game/missions.ts'
import { play } from '../tools/bots.ts'
import { PLANS } from '../tools/build-stage.ts'
import { quietRun, seatPlayer, testStage } from './helpers.ts'

test('노선마다 서로 다른 미션이 세 개 있고, 다 모으면 더 없다', () => {
  assert.deepEqual(Object.keys(MISSIONS), PLANS.map(p => p.id))
  for (const [id, list] of Object.entries(MISSIONS)) {
    assert.equal(new Set(list.map(m => m.text)).size, 3)
    assert.equal(missionAt(id, 3), undefined)
  }
})
test('끝까지 가야 도장을 받고, 노약자석은 앉은 것으로 치지 않는다', () => {
  const sit = missionAt('line2_morning', 0), s = seatPlayer(quietRun(), 3)
  assert.equal(achieved(s, sit), false)
  s.ending = 'exhausted'
  assert.equal(achieved(s, sit), false)
  s.ending = 'arrived'
  assert.equal(achieved(s, sit), true)
  assert.equal(achieved(s, undefined), false)
  s.seats[3].kind = 'priority'
  assert.equal(achieved(s, sit), false)
})
test('스캔을 한 번이라도 쓰면 스캔 없이 앉기는 실패다', () => {
  const s = { ...seatPlayer(quietRun(), 3), ending: 'arrived' as const }, mission = missionAt('line5_morning', 1)
  assert.equal(achieved(s, mission), true)
  s.player.scanned = [1]
  assert.equal(achieved(s, mission), false)
})
test('단서를 읽으면 무작위보다 미션을 더 잘 해낸다', () => {
  // 스캔을 아끼는 미션은 봇이 스캔을 늘 쓰므로 뺀다
  const runs = (['random', 'clue'] as const).map(bot => Array.from({ length: 150 }, (_, i) => play(`m-${i}`, testStage, bot)))
  for (const m of Object.values(MISSIONS).flat().filter(m => !/스캔|백팩/.test(m.text))) {
    const [random, clue] = runs.map(r => r.filter(s => achieved(s, m)).length)
    assert.ok(clue > random * 1.2, `${m.text}: ${random} / ${clue}`)
  }
})
