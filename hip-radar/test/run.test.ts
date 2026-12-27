import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRun } from '../src/game/create.ts'
import { roll, rollInt } from '../src/game/rng.ts'
import { step } from '../src/game/step.ts'
import type { Action, State } from '../src/game/types.ts'
import { freeze, testStage } from './helpers.ts'

/** 시드로 고른 임의의 행동. 허용되지 않는 행동도 섞인다. */
function randomAction(s: State, seed: string, n: number): Action {
  const int = (max: number) => rollInt(seed, 0, max, n, 'a')
  switch (s.phase) {
    case 'observe': {
      const who = s.seats[rollInt(seed, 0, 19, n, 'seat')].who
      return ([
        { type: 'endObserve', station: s.station }, { type: 'endObserve', station: s.station }, { type: 'grab', reaction: roll(seed, n, 'grab') },
        { type: 'scan', who: who ?? 0 }, { type: 'claim', who },
      ] as Action[])[int(4)]
    }
    case 'move': return int(5) === 0 ? { type: 'sitPriority' } : { type: 'move', dir: (int(2) - 1) as -1 | 0 | 1, at: 1 }
    case 'yield': return { type: 'yield', accept: int(1) === 1 }
    default: return { type: 'sit', presses: [{ row: int(1) as 0 | 1, at: 2 * roll(seed, n, 'press') }] }
  }
}
function playOut(seed: string, playSeed: string, between: (s: State) => State = s => s) {
  let s = createRun(seed, testStage)
  const actions: Action[] = []
  while (s.phase !== 'over') {
    assert.ok(actions.length < 1000)
    const a = randomAction(s, playSeed, actions.length)
    actions.push(a)
    s = between(step(freeze(s), a))
  }
  return { s, actions }
}

test('끝까지 진행되고, 같은 행동을 넣으면 같은 결과', () => {
  for (let i = 0; i < 100; i++) {
    const { s, actions } = playOut(`r${i}`, `p${i}`)
    assert.ok(s.ending && s.station <= 12)
    assert.deepEqual(actions.reduce(step, createRun(`r${i}`, testStage)), s)
  }
})
test('매 행동 뒤 저장했다 불러와도 결과가 같다', () => {
  for (let i = 0; i < 100; i++) {
    const save = (s: State): State => JSON.parse(JSON.stringify(s))
    assert.deepEqual(playOut(`r${i}`, `p${i}`, save).s, playOut(`r${i}`, `p${i}`).s)
  }
})
test('다르게 플레이해도 승객과 이벤트는 같다', () => {
  for (let i = 0; i < 100; i++) {
    const [a, b] = ['x', 'y'].map(p => playOut(`r${i}`, p + i).s)
    const fixed = (s: State) => s.passengers.map(({ seatedAt, ...rest }) => rest)
    assert.deepEqual(fixed(a), fixed(b))
    assert.deepEqual(a.events, b.events)
  }
})
