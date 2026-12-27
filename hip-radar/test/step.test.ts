import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PLAYER } from '../src/game/create.ts'
import { step } from '../src/game/step.ts'
import type { Action, State } from '../src/game/types.ts'
import { freeze, putPlayer, quietRun, seatPlayer } from './helpers.ts'

const end = (s: State): Action => ({ type: 'endObserve', station: s.station })
const go = (s: State, ...actions: (Action | 'end')[]) =>
  actions.reduce<State>((x, a) => step(x, a === 'end' ? end(x) : a), freeze(s))
const stay: Action = { type: 'move', dir: 0, at: 0 }
/** 플레이어 칸만 남기고 비운다. */
const alone = (slot: number) => {
  const s = putPlayer(quietRun(), slot)
  s.slots = s.slots.map((_, i) => i === slot ? [PLAYER] : [])
  return s
}
const withStop = (s: State, dir: -1 | 1 = 1) => { s.events[1].stop = dir; return s }

test('서서 가면 체력 -8, 앉아 가면 +3이고 100을 넘지 않는다', () => {
  const standing = go(quietRun(), 'end', stay)
  assert.deepEqual([standing.player.stamina, standing.station, standing.player.seatedLegs], [92, 1, 0])
  for (const [from, to] of [[90, 93], [99, 100]]) {
    const s = seatPlayer(quietRun(), 3)
    s.player.stamina = from
    const next = go(s, 'end')
    assert.deepEqual([next.player.stamina, next.player.seatedLegs, next.station], [to, 1, 1])
  }
})
test('급정거: 0.8초까지 성공', () => {
  assert.equal(go(withStop(alone(4)), { type: 'grab', reaction: 0.8 }).player.stamina, 100)
  for (const reaction of [0.81, null, NaN, -1]) {
    const next = go(withStop(alone(4)), { type: 'grab', reaction })
    assert.deepEqual([next.player.stamina, next.player.slot, next.slots[5]], [95, 5, [PLAYER]], String(reaction))
  }
})
test('급정거를 처리하지 않고 넘기면 놓친 것이다', () => {
  assert.equal(go(withStop(alone(4)), 'end').player.stamina, 95)
  assert.equal(go(withStop(alone(4)), { type: 'grab', reaction: 0.1 }, 'end').player.stamina, 100)
})
test('급정거로 밀릴 칸이 없거나 꽉 차면 제자리', () => {
  assert.equal(go(withStop(alone(7)), 'end').player.slot, 7)
  const s = withStop(alone(4))
  s.slots[5] = [20, 21]
  assert.equal(go(s, 'end').player.slot, 4)
})
test('앉아 있으면 급정거의 영향이 없다', () => {
  const s = withStop(seatPlayer(quietRun(), 3))
  s.player.stamina = 50
  assert.equal(go(s, 'end').player.stamina, 53)
})
test('급정거로 체력이 0이 되면 바로 끝난다', () => {
  const s = withStop(alone(4))
  s.player.stamina = 5
  const next = go(s, { type: 'grab', reaction: null })
  assert.deepEqual([next.phase, next.ending, next.player.stamina], ['over', 'exhausted', 0])
})
test('도착해서 체력이 0이면 강남이어도 녹초', () => {
  const finish = (stamina: number) => {
    const s = alone(4)
    s.station = 11
    s.player.stamina = stamina
    return go(s, 'end', stay)
  }
  assert.equal(finish(8).ending, 'exhausted')
  const ok = finish(9)
  assert.deepEqual([ok.phase, ok.ending, ok.station], ['over', 'arrived', 12])
})
test('단계에 맞지 않는 행동은 상태를 바꾸지 않는다', () => {
  const s = freeze(quietRun())
  const who = s.seats[0].who!
  const same = (x: State, a: Action) => assert.equal(step(x, a), x, JSON.stringify(a))
  same(s, { type: 'move', dir: 1, at: 0 })
  same(s, { type: 'grab', reaction: 0.1 })
  same(s, { type: 'sit', presses: [] })
  same(s, { type: 'yield', accept: true })
  same(s, { type: 'sitPriority' })
  same(s, { type: 'scan', who: 9999 })
  same(s, { type: 'scan', who: PLAYER })
  same(s, { type: 'claim', who: s.seats.find(x => x.kind === 'priority' && x.who !== null)!.who })
  const moving = go(s, 'end')
  assert.equal(moving.phase, 'move')
  same(moving, end(moving))
  same(moving, { type: 'scan', who })
  const grabbed = go(withStop(quietRun()), { type: 'grab', reaction: 0.1 })
  same(grabbed, { type: 'grab', reaction: null })
  const over = go({ ...s, phase: 'over' })
  same(over, end(over))
})
test('스캔은 구간마다 2회, 같은 승객은 한 번만', () => {
  const s = freeze(quietRun())
  const [a, b, c] = s.seats.map(x => x.who!)
  const one = step(s, { type: 'scan', who: a })
  assert.deepEqual([one.player.scansLeft, one.player.scanned], [1, [a]])
  assert.equal(step(one, { type: 'scan', who: a }), one)
  const two = step(one, { type: 'scan', who: b })
  assert.equal(step(two, { type: 'scan', who: c }), two)
  assert.equal(go(two, 'end', stay).player.scansLeft, 2)
})
test('찜은 바꾸거나 풀 수 있다', () => {
  const s = quietRun()
  const [a, b] = s.seats.map(x => x.who!)
  assert.equal(go(s, { type: 'claim', who: a }, { type: 'claim', who: b }).player.claim, b)
  assert.equal(go(s, { type: 'claim', who: a }, { type: 'claim', who: null }).player.claim, null)
})

const moved = (s: State, dir: -1 | 1, at = 0) => go(s, 'end', { type: 'move', dir, at }).player.slot
test('이동', () => {
  assert.equal(moved(alone(4), 1, 3), 5)
  assert.equal(moved(alone(4), -1), 3)
  assert.equal(moved(alone(4), 1, 3.01), 4)
  assert.equal(moved(alone(4), 1, NaN), 4)
  assert.equal(moved(alone(1), -1), 1)
  assert.equal(moved(alone(7), 1), 7)
})
test('백팩을 앞으로 메면 0.5초 늦다', () => {
  const s = alone(4)
  s.player.backpackFront = true
  assert.equal(moved(s, 1, 2.5), 5)
  assert.equal(moved(s, 1, 2.51), 4)
})
test('꽉 찬 칸이나 매우 혼잡이면 못 움직인다', () => {
  const full = alone(4)
  full.slots[5] = [20, 21]
  assert.equal(moved(full, 1), 4)
  const crowded = alone(4)
  crowded.slots[1] = [20, 21]; crowded.slots[2] = [22, 23]; crowded.slots[3] = [24]
  crowded.door = Array.from({ length: 10 }, (_, i) => 30 + i)
  assert.equal(moved(crowded, 1), 4)
})

test('출근러는 옆 칸의 강함 좌석 앞으로 간다. 함정에도 속는다', () => {
  const setup = (seatSlot: number, trap: 'wake' | null) => {
    const s = alone(1)
    const fast = s.passengers.find(p => p.role === 'fast')!.id
    s.slots[4] = [fast]
    Object.assign(s.passengers[s.seats[seatSlot - 1].who!], trap ? { trap, trapOffset: 1 } : { alight: 1 })
    return { s, slotOf: (x: State) => x.slots.findIndex(ids => ids.includes(fast)) }
  }
  for (const [seat, trap, expected] of [[5, null, 5], [3, 'wake', 3], [6, null, 4], [4, null, 4]] as const) {
    const { s, slotOf } = setup(seat, trap)
    if (seat === 4) s.passengers[s.seats[4].who!].alight = 1 // 옆 칸에도 강함이 있지만 이미 강함 앞
    const next = go(s, 'end', stay)
    const at = slotOf(next)
    // 자리가 나서 앉았으면 좌석의 칸으로 본다
    const seat2 = next.seats.find(x => x.who === s.slots[4][0])
    assert.equal(seat2?.slot ?? at, expected, `${seat} ${trap}`)
  }
})

test('노약자석: 칸 1에서만, 매너 -20, 구간 점수 없음', () => {
  const at = (slot: number) => go(alone(slot), 'end')
  const far = at(2)
  assert.equal(step(far, { type: 'sitPriority' }), far)
  const next = go(at(1), { type: 'sitPriority' })
  assert.equal(next.seats[next.player.seat!].kind, 'priority')
  assert.deepEqual([next.player.manner, next.player.seatedLegs, next.player.stamina], [-20, 0, 100])
  assert.equal(next.player.firstSeat!.priority, true)
  assert.ok(!next.slots.flat().includes(PLAYER))
  assert.equal(go(next, 'end').player.seatedLegs, 0)
})
test('노약자석이 꽉 차 있으면 앉을 수 없다', () => {
  const s = alone(1)
  for (const x of s.seats) x.who ??= 5
  const moving = go(s, 'end')
  assert.equal(step(moving, { type: 'sitPriority' }), moving)
})

test('앉아 있을 때 관찰 끝내기가 두 번 와도 한 구간만 간다', () => {
  const s = freeze(seatPlayer(quietRun(), 3))
  const next = step(s, end(s))
  assert.equal(next.station, 1)
  assert.equal(step(next, end(s)), next)
})
test('빈 좌석을 눌러도 스캔 횟수가 줄지 않는다', () => {
  const s = freeze(quietRun())
  const who = s.seats.find(x => x.who === null)!.who
  assert.equal(step(s, { type: 'scan', who: who as unknown as number }), s)
})
test('처리하지 않은 급정거로 체력이 0이 되면 이동 단계로 가지 않는다', () => {
  const s = withStop(alone(4))
  s.player.stamina = 5
  assert.deepEqual([go(s, 'end').phase, go(s, 'end').ending], ['over', 'exhausted'])
})
test('다음 구간의 급정거도 다시 대응해야 한다', () => {
  const s = withStop(alone(4))
  s.events[2].stop = 1
  const second = go(s, { type: 'grab', reaction: 0.1 }, 'end', stay)
  assert.equal(second.player.stamina, 92)
  assert.equal(go(second, 'end').player.stamina, 87)
})
test('출근러는 매우 혼잡하면 못 움직이고, 플레이어가 앉아 있어도 움직인다', () => {
  const setup = (crowd: number) => {
    const s = seatPlayer(quietRun(), 0)
    const fast = s.passengers.find(p => p.role === 'fast')!.id
    s.slots = s.slots.map((_, i) => i === 4 ? [fast] : [])
    s.door = Array.from({ length: crowd }, (_, i) => 900 + i)
    for (const id of s.door) s.passengers[id] = { ...s.passengers[0], id, seatedAt: null }
    Object.assign(s.passengers[s.seats[4].who!], { trap: 'wake', trapOffset: 1 })
    return go(s, 'end').slots.findIndex(ids => ids.includes(fast))
  }
  assert.equal(setup(0), 5)
  assert.equal(setup(15), 4)
})

test('서 있을 때 2칸 이내의 중간·강함 신호만 기억한다', () => {
  const make = () => {
    const s = alone(4)
    s.passengers[s.seats[5].who!].alight = 2 // 칸 6, 중간
    s.passengers[s.seats[6].who!].alight = 1 // 칸 7, 강함이지만 멀다
    s.passengers[s.seats[4].who!].alight = 3 // 칸 5, 약함
    return s
  }
  const s = make()
  const next = go(s, 'end')
  assert.deepEqual(next.player.noticed, [s.seats[5].who])
  const seated = seatPlayer(make(), 3)
  assert.deepEqual(go(seated, 'end').player.noticed, [])
})
test('같은 승객은 한 번만 기억한다', () => {
  const s = alone(4)
  s.passengers[s.seats[5].who!].alight = 2
  assert.equal(go(s, 'end', stay, 'end').player.noticed.length, 1)
})
