import { test } from 'node:test'
import assert from 'node:assert/strict'
import { answerYield, board } from '../src/game/boarding.ts'
import { CONFIG } from '../src/game/config.ts'
import { createRun, PLAYER } from '../src/game/create.ts'
import { rollInt } from '../src/game/rng.ts'
import { step } from '../src/game/step.ts'
import type { Action, Role, State } from '../src/game/types.ts'
import { putPlayer, quietRun, seatPlayer, testStage } from './helpers.ts'

/** 새 승객을 만들어 id를 돌려준다. */
function person(s: State, role: Role = 'general', origin = 1): number {
  s.passengers.push({ ...s.passengers[0], id: s.passengers.length, role, origin, alight: 13, trap: null, seatedAt: null })
  return s.passengers.length - 1
}
const people = (s: State, n: number) => Array.from({ length: n }, () => person(s))
const everywhere = (s: State) => [...s.seats.flatMap(x => x.who ?? []), ...s.slots.flat(), ...s.door]
const empty = (s: State) => { s.slots = s.slots.map(ids => ids.filter(id => id === PLAYER)); return s }
const at1 = (seed?: string) => { const s = quietRun(seed); s.station = 1; return s }

test('내릴 역이면 좌석, 칸, 문 앞에서 모두 내리고 좌석 하차는 기록에 남는다', () => {
  const s = at1()
  const seated = s.seats[2].who!
  const standing = s.slots.flat().find(id => s.passengers[id]?.role === 'general')!
  const [door] = people(s, 1)
  s.door = [door]
  for (const id of [seated, standing, door]) s.passengers[id].alight = 1
  board(s)
  for (const id of [seated, standing, door]) assert.ok(!everywhere(s).includes(id))
  assert.deepEqual(s.history, [{ station: 1, who: seated, seat: 2, taken: false }])
})
test('문 앞 공간이 10명이 되면 더 타지 못한다', () => {
  const s = empty(at1())
  s.door = people(s, 9)
  const late = people(s, 5)
  s.boarders[1] = late
  // 손잡이 칸 채우기 전의 상태를 보기 위해 칸을 막는다
  for (let i = 1; i <= 7; i++) while (s.slots[i].length < 2) s.slots[i].push(person(s))
  board(s)
  assert.equal(late.filter(id => everywhere(s).includes(id)).length, 1)
})

function pushRate(slot: number, backpack: boolean) {
  let pushed = 0
  for (let i = 0; i < 2000; i++) {
    const s = empty(putPlayer(at1(`push${i % 40}`), slot))
    s.seed = `push${i}`
    s.player.backpackFront = backpack
    // 혼잡도 3, 옆 칸은 비움
    for (const n of [1, 2, 3, 4]) if (n !== slot && n !== slot - 1) s.slots[n] = people(s, 2)
    s.door = people(s, 9)
    s.boarders[1] = people(s, 1)
    board(s)
    if (s.player.pushed) { pushed++; assert.equal(s.player.slot, slot - 1) }
    else assert.equal(s.player.slot, slot)
  }
  return pushed / 2000
}
test('매우 혼잡할 때 문 옆 칸의 밀림 확률은 40%, 백팩을 앞으로 메면 20%', () => {
  const normal = pushRate(7, false), backpack = pushRate(7, true)
  assert.ok(normal > 0.37 && normal < 0.43, String(normal))
  assert.ok(backpack > 0.17 && backpack < 0.23, String(backpack))
  const middle = pushRate(3, false) // 혼잡도 2라서 25% × 3/7
  assert.ok(middle > 0.08 && middle < 0.135, String(middle))
})
test('칸 1, 꽉 찬 옆 칸, 탄 사람이 많지 않을 때는 밀리지 않는다', () => {
  for (let i = 0; i < 60; i++) {
    const make = (slot: number) => {
      const s = empty(putPlayer(at1(), slot))
      s.seed = `n${i}`
      s.config = { ...s.config, pushFactor: [9, 9, 9, 9] }
      s.boarders[1] = people(s, 1)
      return s
    }
    const first = make(1)
    board(first)
    assert.equal(first.player.slot, 1)
    const full = make(7)
    full.config.pushFactor = [0, 0, 0, 0]
    full.slots[6] = people(full, 2)
    board(full)
    assert.equal(full.player.slot, 7)
    const even = make(7)
    even.passengers[even.seats[0].who!].alight = 1
    board(even)
    assert.equal(even.player.slot, 7)
    const more = make(7)
    board(more)
    assert.deepEqual([more.player.slot, more.player.pushed], [6, true])
  }
})

function withVisitor(role: 'elder' | 'pregnant', prepare: (s: State) => void = () => {}) {
  const s = at1()
  for (const x of s.seats) x.who ??= person(s, 'elder', 0) // 노약자석도 모두 채운다
  const who = person(s, role)
  s.events[1].visitor = who
  prepare(s)
  board(s)
  return { s, who }
}
const pregnantSeat = 7 // 아래쪽 줄 1번

test('맞는 빈 좌석이 있으면 먼저 앉는다', () => {
  const elder = withVisitor('elder', s => { s.seats[14].who = null })
  assert.equal(elder.s.seats[14].who, elder.who)
  assert.equal(elder.s.passengers[elder.who].seatedAt, 1)
  const pregnant = withVisitor('pregnant', s => { s.seats[14].who = null; s.seats[pregnantSeat].who = null })
  assert.equal(pregnant.s.seats[pregnantSeat].who, pregnant.who)
  const other = withVisitor('pregnant', s => { s.seats[14].who = null })
  assert.equal(other.s.seats[14].who, other.who)
})
test('플레이어가 서 있으면 양보 이벤트가 없고 방문 승객은 함께 탄다', () => {
  const { s, who } = withVisitor('elder')
  assert.notEqual(s.phase, 'yield')
  assert.ok(everywhere(s).includes(who))
})
test('양보하면 +20이고 그 좌석 앞에 선다', () => {
  const { s, who } = withVisitor('elder', s => { seatPlayer(s, 4); s.slots[5] = [person(s), person(s)] })
  assert.deepEqual([s.phase, s.visitor], ['yield', who])
  answerYield(s, true)
  assert.deepEqual([s.seats[4].who, s.player.seat, s.player.slot, s.player.manner, s.visitor], [who, null, 5, 20, null])
  assert.ok(s.slots[5].includes(PLAYER) && s.slots.every(x => x.length <= 2))
  assert.equal(new Set(everywhere(s)).size, everywhere(s).length)
})
test('양보할 때 NPC만 있는 칸이면 폰만 보는 직장인이 비켜 준다', () => {
  const { s } = withVisitor('elder', s => {
    seatPlayer(s, 4)
    const npc = (r: Role) => s.passengers.find(p => p.role === r)!.id
    s.slots = s.slots.map(ids => ids.filter(id => !['fast', 'phone'].includes(s.passengers[id]?.role)))
    s.slots[5] = [npc('phone'), npc('fast')]
  })
  answerYield(s, true)
  assert.ok(s.slots[5].some(id => s.passengers[id]?.role === 'fast'))
})
test('거절: 일반석은 벌점 없음, 배려석에서 임산부 승객이면 -15', () => {
  const refuse = (role: 'elder' | 'pregnant', seat: number) => {
    const { s, who } = withVisitor(role, s => { seatPlayer(s, seat) })
    answerYield(s, false)
    assert.equal(s.player.seat, seat)
    assert.ok(everywhere(s).includes(who))
    return s.player.manner
  }
  assert.equal(refuse('elder', 4), 0)
  assert.equal(refuse('pregnant', 4), 0)
  assert.equal(refuse('elder', pregnantSeat), 0)
  assert.equal(refuse('pregnant', pregnantSeat), -15)
})

test('아주 붐벼도 사람이 겹치거나 칸을 넘지 않는다', () => {
  for (let i = 0; i < 200; i++) {
    let s = createRun(`busy${i}`, testStage, { config: { ...CONFIG, boardersTotal: 120 } })
    for (let n = 0; s.phase !== 'over'; n++) {
      assert.ok(n < 60)
      const pick = (max: number) => rollInt(`busy${i}`, 0, max, n)
      const actions: Record<string, Action> = {
        observe: { type: 'endObserve', station: s.station },
        move: { type: 'move', dir: (pick(2) - 1) as -1 | 0 | 1, at: 0 },
        yield: { type: 'yield', accept: pick(1) === 1 },
        contest: { type: 'sit', presses: [{ row: pick(1) as 0 | 1, at: 0.5 }] },
      }
      s = step(s, actions[s.phase])
      const all = everywhere(s)
      assert.equal(new Set(all).size, all.length)
      assert.ok(all.includes(PLAYER))
      assert.ok(s.slots.every(x => x.length <= 2) && s.door.length <= 11)
    }
  }
})

test('방문 승객도 탄 사람으로 센다', () => {
  const { s } = withVisitor('elder', s => {
    empty(putPlayer(s, 5))
    s.config = { ...s.config, pushFactor: [9, 9, 9, 9] }
  })
  assert.equal(s.player.slot, 4)
})
test('기본 설정에서 양보 이벤트가 실제로 나온다', () => {
  let yields = 0
  for (let i = 0; i < 300; i++) {
    let s = createRun(`y${i}`, testStage)
    while (s.phase !== 'over') {
      if (s.phase === 'yield') yields++
      const actions: Record<string, Action> = {
        observe: { type: 'endObserve', station: s.station }, move: { type: 'move', dir: 0, at: 0 },
        yield: { type: 'yield', accept: false }, contest: { type: 'sit', presses: [{ row: 0, at: 0.3 }, { row: 1, at: 0.3 }] },
      }
      s = step(s, actions[s.phase])
    }
  }
  assert.ok(yields > 0)
})
