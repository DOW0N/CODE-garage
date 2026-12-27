import { test } from 'node:test'
import assert from 'node:assert/strict'
import { pickWeighted, roll, rollInt } from '../src/game/rng.ts'

test('같은 키는 같은 값', () => assert.equal(roll('a', 3, 'push'), roll('a', 3, 'push')))
test('키 경계가 섞이지 않는다', () => assert.notEqual(roll('a', 1, 23), roll('a', 12, 3)))
test('고르게 퍼진다', () => {
  const xs = Array.from({ length: 10000 }, (_, i) => roll('s', i))
  assert.ok(xs.every(x => x >= 0 && x < 1))
  for (let b = 0; b < 10; b++) {
    const n = xs.filter(x => Math.floor(x * 10) === b).length
    assert.ok(n > 850 && n < 1150, `${b}: ${n}`)
  }
})
test('정수 난수는 양 끝을 포함한다', () => {
  const xs = new Set(Array.from({ length: 200 }, (_, i) => rollInt('s', 1, 4, i)))
  assert.deepEqual([...xs].sort(), [1, 2, 3, 4])
})
test('가중치 0은 뽑히지 않는다', () => {
  assert.equal(pickWeighted([0, 1, 0], 0), 1)
  assert.equal(pickWeighted([0, 1, 0], 0.9999999), 1)
})
test('가중치 합이 0이면 오류', () => assert.throws(() => pickWeighted([0, 0], 0.5)))
