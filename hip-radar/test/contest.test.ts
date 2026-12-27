import { test } from 'node:test'
import assert from 'node:assert/strict'
import { resolveContest, startContest } from '../src/game/contest.ts'
import { PLAYER } from '../src/game/create.ts'
import { playerView } from '../src/game/radar.ts'
import { step } from '../src/game/step.ts'
import type { Press, Role } from '../src/game/types.ts'
import { putPlayer, quietRun } from './helpers.ts'

const UP = 2, DOWN = 9 // 칸 3의 위·아래 좌석
/** 칸 3에 플레이어와 role 한 명, 지정한 좌석이 방금 비었다. */
function setup(role: Role | null, seats: number[], seed = 'q') {
  const s = putPlayer(quietRun(seed), 3)
  s.station = 1
  s.slots = s.slots.map((_, i) => i === 3 ? [PLAYER] : [])
  const rival = role ? s.passengers.find(p => p.role === role && p.seatedAt === null)!.id : null
  if (rival !== null) s.slots[3].push(rival)
  const left = seats.map(i => {
    const who = s.seats[i].who!
    s.history.push({ station: 1, who, seat: i, taken: false })
    s.seats[i].who = null
    return who
  })
  startContest(s)
  return { s, rival, left }
}
/** 경쟁자의 반응 시간과 선호를 정해 놓고 겨룬다. */
function race(at: number, presses: Press[], opts: { seats?: number[]; prefers?: 0 | 1; claim?: boolean } = {}) {
  const { s, rival, left } = setup('fast', opts.seats ?? [UP])
  assert.equal(s.phase, 'contest')
  if (opts.claim) s.player.claim = left[0]
  const jitter = s.config.reactionJitter
  s.config = { ...s.config, reaction: { ...s.config.reaction, fast: s.config.reaction.fast + at - s.rivals[0].at } }
  assert.equal(jitter, 0.2)
  if (opts.prefers !== undefined) assert.equal(s.rivals[0].prefers, opts.prefers)
  resolveContest(s, presses)
  return { s, rival }
}
const up = (at: number): Press[] => [{ row: 0, at }]

test('빠른 쪽이 앉고 동점이면 플레이어', () => {
  // 부동소수점 오차를 피해 0.6 ± 0.01로 확인하고 동점은 실제 반응 시간으로 확인한다
  assert.equal(race(0.6, up(0.59)).s.seats[UP].who, PLAYER)
  const lost = race(0.6, up(0.61))
  assert.equal(lost.s.seats[UP].who, lost.rival)
  assert.equal(lost.s.player.seat, null)
  const { s } = setup('fast', [UP])
  resolveContest(s, up(s.rivals[0].at))
  assert.equal(s.seats[UP].who, PLAYER)
})
test('찜하면 0.3초 유리하다', () => {
  assert.equal(race(0.6, up(0.89), { claim: true }).s.seats[UP].who, PLAYER)
  const lost = race(0.6, up(0.91), { claim: true })
  assert.equal(lost.s.seats[UP].who, lost.rival)
})
test('잘못된 시간이나 1.5초 초과, 안 누름은 못 앉는다', () => {
  for (const presses of [up(NaN), up(-0.1), up(1.51), []]) {
    const { s, rival } = setup('general', [UP])
    resolveContest(s, presses)
    assert.equal(s.seats[UP].who, rival, JSON.stringify(presses))
  }
})
test('일반 승객뿐이면 1.5초에 눌러도 앉는다', () => {
  for (let i = 0; i < 50; i++) {
    const { s } = setup('general', [UP], `g${i}`)
    assert.ok(s.rivals[0].at >= 1.6 && s.rivals[0].at <= 2)
    resolveContest(s, up(1.5))
    assert.equal(s.player.seat, UP)
    assert.deepEqual(s.player.firstSeat, { station: 1, priority: false })
    assert.ok(!s.slots.flat().includes(PLAYER))
    assert.equal(s.phase, 'observe')
  }
})
test('두 자리: 고른 쪽을 놓쳐도 다른 쪽을 누를 수 있다', () => {
  let seen = 0
  for (let i = 0; i < 20; i++) {
    const { s, rival } = setup('fast', [UP, DOWN], `two${i}`)
    if (s.rivals[0].prefers !== 0) continue
    seen++
    resolveContest(s, [{ row: 0, at: 0.9 }, { row: 1, at: 1.1 }])
    assert.deepEqual([s.seats[UP].who, s.seats[DOWN].who], [rival, PLAYER])
  }
  assert.ok(seen > 0)
})
test('한 사람은 한 자리에만 앉는다', () => {
  const { s } = setup(null, [UP, DOWN])
  resolveContest(s, [{ row: 0, at: 0.2 }, { row: 1, at: 0.3 }])
  assert.deepEqual([s.seats[UP].who, s.seats[DOWN].who, s.player.seat], [PLAYER, null, UP])
})
test('앞에 아무도 없으면 문 앞 첫 사람이 앉고, 문 앞도 비면 다음에 다시 겨룬다', () => {
  const s = putPlayer(quietRun(), 5)
  s.station = 1
  s.slots = s.slots.map((_, i) => i === 5 ? [PLAYER] : [])
  const standing = s.passengers.filter(p => p.role === 'general' && p.seatedAt === null).map(p => p.id)
  s.seats[UP].who = null
  s.seats[DOWN].who = null
  s.door = [standing[0]]
  startContest(s)
  assert.equal(s.phase, 'observe')
  assert.deepEqual([s.seats[UP].who, s.seats[DOWN].who, s.door], [standing[0], null, []])
  assert.equal(s.passengers[standing[0]].seatedAt, 1)
  putPlayer(s, 3)
  startContest(s)
  assert.equal(s.phase, 'contest')
})
test('빈 노약자석에는 일반 승객이 앉지 않는다', () => {
  const s = quietRun()
  s.door = s.passengers.filter(p => p.role === 'general' && p.seatedAt === null).map(p => p.id)
  s.slots = s.slots.map((_, i) => i === 4 ? [PLAYER] : [])
  startContest(s)
  assert.equal(s.seats.filter(x => x.kind === 'priority' && x.who === null).length, 2)
})
test('배려석에 앉으면 매너 -15', () => {
  const s = putPlayer(quietRun(), 1)
  s.station = 1
  s.slots[1] = [PLAYER]
  s.seats[7].who = null
  startContest(s)
  resolveContest(s, [{ row: 1, at: 0.5 }])
  assert.deepEqual([s.player.seat, s.player.manner], [7, -15])
})
test('문 앞은 4명이 남을 때까지 문 쪽 빈 칸부터 채운다', () => {
  const s = quietRun()
  s.slots = s.slots.map((_, i) => i === 1 ? [PLAYER] : [])
  s.player.slot = 1
  s.door = [20, 21, 22, 23, 24, 25, 26]
  startContest(s)
  assert.equal(s.door.length, 4)
  assert.deepEqual([s.slots[7].length, s.slots[6].length, s.slots[5].length], [2, 1, 0])
})
test('찜한 승객이 내리면 찜이 풀려 다음 사람에게 이어지지 않는다', () => {
  const { s, left } = setup('general', [UP])
  s.player.claim = left[0]
  const next = step(s, { type: 'sit', presses: [] })
  assert.equal(next.player.claim, null)
  // 같은 자리가 다시 비어도 혜택이 없다
  next.seats[UP].who = null
  next.station = 2
  next.slots[3] = [PLAYER, next.passengers.find(p => p.role === 'fast')!.id]
  startContest(next)
  const at = next.rivals[0].at
  resolveContest(next, up(at + 0.01))
  assert.equal(next.player.seat, null)
})
test('찜한 승객이 아직 앉아 있으면 찜이 유지된다', () => {
  const s = quietRun()
  s.player.claim = s.seats[0].who
  startContest(s)
  assert.equal(s.player.claim, s.seats[0].who)
})

test('노리던 자리를 뺏긴 경쟁자는 다른 자리에 앉는다', () => {
  const { s, rival } = setup('fast', [UP, DOWN])
  const row = s.rivals[0].prefers
  resolveContest(s, [{ row, at: 0.1 }])
  assert.deepEqual([s.seats[row === 0 ? UP : DOWN].who, s.seats[row === 0 ? DOWN : UP].who], [PLAYER, rival])
})
test('첫 착석 기록은 다시 앉아도 바뀌지 않는다', () => {
  const { s } = setup(null, [UP])
  s.player.firstSeat = { station: 0, priority: true }
  resolveContest(s, up(0.1))
  assert.deepEqual([s.player.seat, s.player.firstSeat], [UP, { station: 0, priority: true }])
})

test('화면에 보이는 "뺏기는 시각"이 실제 판정과 같다', () => {
  for (let i = 0; i < 200; i++) {
    for (const claim of [false, true]) {
      const make = () => {
        const { s, left } = setup('fast', [UP, DOWN], `view${i}`)
        if (claim) s.player.claim = left[0]
        return s
      }
      const { contest } = playerView(make())
      assert.deepEqual(contest.map(c => c.claimed), [claim, false])
      const taken = contest.filter(c => c.takenAt !== null)
      assert.equal(taken.length, 1)
      const { row, takenAt } = taken[0]
      const press = (at: number) => { const s = make(); resolveContest(s, [{ row, at }]); return s.player.seat }
      assert.equal(press(takenAt! - 0.01), row === 0 ? UP : DOWN)
      assert.equal(press(takenAt! + 0.01), null)
    }
  }
})
test('제한 시간보다 느린 경쟁자나 경쟁자 없음은 뺏기는 시각이 없다', () => {
  for (const role of ['general', null] as const) {
    const { s } = setup(role, [UP])
    assert.deepEqual(playerView(s).contest, [{ row: 0, claimed: false, takenAt: null }])
  }
  assert.deepEqual(playerView(quietRun()).contest, [])
})
