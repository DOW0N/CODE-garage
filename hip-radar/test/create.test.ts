import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRun, lastStation, PLAYER } from '../src/game/create.ts'
import { testConfig, testStage } from './helpers.ts'

const runs = Array.from({ length: 200 }, (_, i) => createRun(`c${i}`, testStage, { config: testConfig }))
const people = runs.flatMap(s => s.passengers)

test('같은 시드는 같은 판, 다른 시드는 다른 판', () => {
  assert.deepEqual(createRun('s1', testStage), createRun('s1', testStage))
  assert.notDeepEqual(createRun('s1', testStage).passengers, createRun('s2', testStage).passengers)
})
test('마지막 역은 강남(12)', () => assert.equal(lastStation(runs[0]), 12))
test('id는 배열 인덱스와 같다', () => {
  for (const s of runs) s.passengers.forEach((p, i) => assert.equal(p.id, i))
})
test('내릴 역은 탄 역보다 뒤이고 스캔 후보에 들어 있다', () => {
  for (const p of people) {
    assert.ok(p.alight > p.origin && p.alight <= 13)
    assert.ok(p.scanStations.includes(p.alight))
    assert.ok(p.scanStations.length >= 1 && p.scanStations.length <= 2)
    assert.ok(p.scanStations.every(x => x > p.origin))
  }
})
test('함정 종류마다 실제 내릴 역이 맞다', () => {
  for (const p of people.filter(p => p.trap)) {
    assert.deepEqual(p.scanStations, [p.alight])
    assert.ok(p.trapOffset >= 1 && p.trapOffset <= 4)
    if (p.trap === 'call') assert.ok(p.alight - p.origin >= 3 && p.alight <= 12)
    else assert.equal(p.alight, 13)
  }
})
test('함정 비율은 약 15%, 유형 일치율은 약 90%', () => {
  const general = people.filter(p => p.role === 'general')
  const trapRate = general.filter(p => p.trap).length / general.length
  assert.ok(trapRate > 0.12 && trapRate < 0.18, String(trapRate))
  const honest = general.filter(p => !p.trap)
  const match = honest.filter(p => p.type === (testStage.stations[p.alight]?.mainType ?? 'far')).length / honest.length
  assert.ok(match > 0.87 && match < 0.93, String(match))
})
test('멀리 가는 소지품을 가진 사람은 이 판에서 내리지 않는다', () => {
  const far = people.filter(p => p.type === 'far')
  assert.ok(far.length > 100)
  assert.ok(far.every(p => p.alight === 13))
})
test('일반 승객이 아니면 함정이 없고, 경쟁 NPC는 끝까지 간다', () => {
  for (const p of people.filter(p => p.role !== 'general')) {
    assert.equal(p.trap, null)
    if (p.role === 'fast' || p.role === 'phone') assert.equal(p.alight, 13)
  }
})
test('시작 배치', () => {
  for (const s of runs) {
    const ordinary = s.seats.filter(x => x.kind !== 'priority')
    assert.equal(ordinary.length, 14)
    assert.ok(ordinary.every(x => x.who !== null))
    const pregnant = s.seats.find(x => x.kind === 'pregnant')!
    assert.deepEqual([pregnant.row, pregnant.slot, s.passengers[pregnant.who!].role], [1, 1, 'pregnant'])
    const priority = s.seats.filter(x => x.kind === 'priority')
    assert.equal(priority.length, 6)
    assert.equal(priority.filter(x => x.who !== null).length, 4)
    const seated = s.seats.flatMap(x => x.who ?? [])
    assert.ok(seated.every(id => s.passengers[id].seatedAt === 0))
    assert.equal(s.slots.length, 8)
    assert.equal(s.slots.flat().length, 9)
    assert.ok(s.slots.every(x => x.length <= 2))
    assert.ok(s.slots[4].includes(PLAYER))
    const npcSlots = (['fast', 'phone'] as const).map(r => s.slots.findIndex(ids => ids.some(id => s.passengers[id]?.role === r)))
    assert.ok(npcSlots.every(n => n >= 1 && n !== 4) && npcSlots[0] !== npcSlots[1])
    assert.equal(s.slots.flat().filter(id => s.passengers[id]?.seatedAt === null).length, 8)
  }
})
test('탑승 인원은 환승역에서 1.5배', () => {
  const s = runs[0]
  assert.equal(s.boarders[1].length, Math.round(40 * 1.5 / 13)) // 11개 역 중 환승역 4개
  assert.equal(s.boarders[2].length, Math.round(40 / 13))
  assert.equal(s.boarders[0].length + s.boarders[12].length, 0)
  s.boarders.forEach((ids, st) => ids.forEach(id => assert.equal(s.passengers[id].origin, st)))
})
test('이벤트', () => {
  for (const s of runs) {
    assert.equal(s.events.length, 13)
    assert.ok(!s.events.some(e => e.stop && e.delay))
    assert.deepEqual(s.events[0], { stop: null, delay: false, notice: false, visitor: null })
    s.events.forEach((e, i) => { if (i > 0 && testStage.stations[i].transfer) assert.ok(e.notice) })
    const visitors = s.events.flatMap((e, i) => e.visitor === null ? [] : [[i, e.visitor]])
    assert.ok(visitors.length <= 3)
    for (const [i, id] of visitors) {
      assert.ok(i >= 1 && i <= 11 && s.passengers[id].origin === i)
      assert.ok(['elder', 'pregnant'].includes(s.passengers[id].role))
    }
  }
  const legs = runs.flatMap(s => s.events.slice(1))
  const stops = legs.filter(e => e.stop).length / legs.length
  assert.ok(stops > 0.13 && stops < 0.17, String(stops))
})
test('저장했다 읽어도 같다', () => {
  for (const s of runs) assert.deepEqual(JSON.parse(JSON.stringify(s)), s)
})

test('내릴 역은 하차 비율(환승역 1.5배)을 따르고 25%는 강남 이후까지 간다', () => {
  const honest = people.filter(p => p.role === 'general' && !p.trap && p.origin === 0)
  const share = (...stations: number[]) => honest.filter(p => stations.includes(p.alight)).length / honest.length
  assert.ok(Math.abs(share(13) - 0.25) < 0.03, String(share(13)))
  const ratio = share(1, 4, 8, 11, 12) / 5 / (share(2, 3, 5, 6, 7, 9, 10) / 7)
  assert.ok(ratio > 1.3 && ratio < 1.7, String(ratio))
})
