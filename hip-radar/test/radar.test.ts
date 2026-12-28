import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRun, PLAYER } from '../src/game/create.ts'
import { crowdLevel, playerView, signalOf } from '../src/game/radar.ts'
import type { Passenger } from '../src/game/types.ts'
import { putPlayer, quietRun, testConfig, testStage } from './helpers.ts'

const base: Passenger = {
  id: 0, role: 'general', type: 'office', origin: 0, alight: 5, cues: [], trap: null, trapOffset: 2, scanStations: [5], seatedAt: 0,
}
const signals = (p: Passenger, legs: number[]) => legs.map(a => signalOf(p, a))

test('정상 승객: 3역 전 약함, 2역 전 중간, 1역 전 강함', () =>
  assert.deepEqual(signals(base, [1, 2, 3, 4, 5]), [0, 0, 1, 2, 3]))
test('깜짝 기상: 한 구간만 강함', () =>
  assert.deepEqual(signals({ ...base, trap: 'wake', alight: 13 }, [1, 2, 3]), [0, 3, 0]))
test('짐 많은 사람: 두 구간 중간', () =>
  assert.deepEqual(signals({ ...base, trap: 'luggage', alight: 13 }, [1, 2, 3, 4]), [0, 2, 2, 0]))
test('전화 통화: 3역 전 강함, 이후 정상', () =>
  assert.deepEqual(signals({ ...base, trap: 'call' }, [2, 3, 4, 5]), [0, 3, 2, 3]))
test('함정 신호는 앉은 역부터 센다', () =>
  assert.deepEqual(signals({ ...base, trap: 'wake', alight: 13, seatedAt: 4 }, [2, 5, 6, 7]), [0, 0, 3, 0]))
test('서 있는 승객은 신호가 없다', () => assert.equal(signalOf({ ...base, seatedAt: null }, 5), 0))
test('강남 이후까지 가는 승객은 강남 전에 신호가 없다', () =>
  // 마지막 구간의 중간 신호는 "강남 다음 역"이라는 뜻이 되므로 표시하지 않는다
  assert.deepEqual([11, 12].map(a => playerViewSignal(a)), [0, 0]))

function playerViewSignal(arriving: number) {
  const s = createRun('v', testStage)
  s.station = arriving - 1
  const id = s.seats[0].who!
  Object.assign(s.passengers[id], { alight: 13, trap: null })
  return playerView(s).seats[0].signal
}

test('혼잡도 경계', () => {
  const s = createRun('v', testStage, { config: testConfig })
  const level = (n: number) => crowdLevel({ ...s, slots: [[], [PLAYER]], door: Array(n - 1).fill(0) })
  assert.deepEqual([5, 6, 10, 11, 15, 16].map(level), [0, 1, 1, 2, 2, 3])
})
test('스캔 전에는 세부 단서가 없고, 스캔하면 지난 역을 뺀 후보가 보인다', () => {
  const s = createRun('v', testStage)
  const id = s.seats[3].who!
  Object.assign(s.passengers[id], { alight: 5, trap: null, scanStations: [4, 5] })
  assert.equal(playerView(s).seats[3].scan, null)
  s.player.scanned.push(id)
  assert.deepEqual(playerView(s).seats[3].scan, { stations: [4, 5], trap: null })
  s.station = 4
  assert.deepEqual(playerView(s).seats[3].scan, { stations: [5], trap: null })
  s.passengers[id].trap = 'call'
  assert.equal(playerView(s).seats[3].scan!.trap, 'call')
})
test('숨은 정보가 시야에 새지 않는다', () => {
  for (let i = 0; i < 50; i++) {
    const s = createRun(`v${i}`, testStage)
    s.station = i % 11
    const text = JSON.stringify(playerView(s))
    for (const key of ['alight', 'trapOffset', 'scanStations', '"origin"', '"type"', '"role"']) assert.ok(!text.includes(key), key)
    assert.equal(playerView(s).event.visitor, null)
  }
})

test('양보할 사람과 노약자석 앉기는 해당 단계에서만 보인다', () => {
  const s = putPlayer(quietRun(), 1)
  const who = s.seats.find(x => x.kind === 'pregnant')!.who!
  assert.deepEqual(playerView({ ...s, visitor: who, phase: 'yield' }).visitor, { who, guest: 'pregnant' })
  assert.equal(playerView(s).visitor, null)
  assert.equal(playerView({ ...s, phase: 'move' }).canSitPriority, true)
  assert.equal(playerView(s).canSitPriority, false)
  assert.equal(playerView({ ...putPlayer(s, 2), phase: 'move' }).canSitPriority, false)
})
test('전화 통화 함정은 거짓 강함일 때 통화한다', () => {
  const s = createRun('v', testStage)
  Object.assign(s.passengers[s.seats[3].who!], { alight: 3, trap: 'call' })
  assert.match(playerView(s).seats[3].doing, /통화/)
  s.station = 2
  assert.doesNotMatch(playerView(s).seats[3].doing, /통화/)
})
