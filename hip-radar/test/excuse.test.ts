import { test } from 'node:test'
import assert from 'node:assert/strict'
import { CONFIG } from '../src/game/config.ts'
import { createRun, PLAYER } from '../src/game/create.ts'
import { playerView } from '../src/game/radar.ts'
import { step } from '../src/game/step.ts'
import type { State } from '../src/game/types.ts'
import { freeze, putPlayer, quietRun, testStage } from './helpers.ts'

/** 4번 칸의 플레이어 옆, 5번 칸에 두 명이 서 있다. */
function blocked(excuses: number): State {
  const s = putPlayer(quietRun(), 4)
  s.phase = 'move'
  s.door = []
  const others = s.slots.flat().filter(id => id !== PLAYER)
  s.slots = [[], [], [], [], [PLAYER], others.slice(0, 2), [], []]
  s.player.excuses = excuses
  return s
}

test('판을 시작할 때 잠시만요를 두 번 쓸 수 있다', () => {
  assert.equal(createRun('x', testStage, { config: CONFIG }).player.excuses, 2)
})
test('꽉 찬 칸으로 가면 한 사람과 자리를 바꾸고 한 번 쓴다', () => {
  const s = freeze(blocked(2)), next = step(s, { type: 'move', dir: 1, at: 1 })
  assert.equal(next.player.slot, 5)
  assert.equal(next.player.excuses, 1)
  assert.equal(next.slots[5].length, 2)
  assert.equal(next.slots[4].length, 1)
  assert.deepEqual([...next.slots[4], ...next.slots[5]].sort(), [PLAYER, ...s.slots[5]].sort())
  assert.deepEqual(step(s, { type: 'move', dir: 1, at: 1 }), next)
})
test('다 썼거나, 늦었거나, 끝 칸이면 그대로 서 있다', () => {
  assert.equal(step(blocked(0), { type: 'move', dir: 1, at: 1 }).player.slot, 4)
  const late = step(blocked(2), { type: 'move', dir: 1, at: 9 })
  assert.deepEqual([late.player.slot, late.player.excuses], [4, 2])
  const edge = putPlayer(quietRun(), 7)
  edge.phase = 'move'; edge.player.excuses = 2
  const stay = step(edge, { type: 'move', dir: 1, at: 1 })
  assert.deepEqual([stay.player.slot, stay.player.excuses], [7, 2])
})
test('빈 칸으로 갈 때는 쓰지 않고, 매우 혼잡하면 빈 칸이어도 한 번 쓴다', () => {
  const free = step(blocked(2), { type: 'move', dir: -1, at: 1 })
  assert.deepEqual([free.player.slot, free.player.excuses], [3, 2])
  const s = blocked(1)
  s.config = { ...s.config, crowdMax: [0, 0, 0] }
  assert.equal(playerView(s).crowd, 3)
  const moved = step(s, { type: 'move', dir: -1, at: 1 })
  assert.deepEqual([moved.player.slot, moved.player.excuses], [3, 0])
  assert.equal(step({ ...s, player: { ...s.player, excuses: 0 } }, { type: 'move', dir: -1, at: 1 }).player.slot, 4)
})
