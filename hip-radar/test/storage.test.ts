import { test } from 'node:test'
import assert from 'node:assert/strict'
import { EMPTY, finish, kstDate, load, save, startDaily, type Data, type Store } from '../src/ui/storage.ts'
import type { Score } from '../src/game/score.ts'
import { quietRun } from './helpers.ts'

const memory = (init: Record<string, string> = {}): Store & { all: Record<string, string> } => ({
  all: init, getItem(k) { return this.all[k] ?? null }, setItem(k, v) { this.all[k] = v },
})
const score = (total: number, stars: Score['stars'] = 1): Score => ({ total, stars, seat: 0, firstSeat: 0, stamina: 0, manner: 0, tell: 0 })
const full = (): Data => ({
  best: { line2_morning: 90, line5_morning: 40 }, daily: { '2026-12-27': { score: 84, stars: 2 } }, settings: { haptic: false, music: false, voice: false, effects: false, textScale: 1.3, tutorialDone: true },
  run: { mode: { kind: 'daily', date: '2026-12-27' }, saved: { state: quietRun(), elapsed: 2.5 } },
})

test('한국 날짜', () => {
  assert.equal(kstDate(new Date('2026-12-27T14:59:59Z')), '2026-12-27')
  assert.equal(kstDate(new Date('2026-12-27T15:00:00Z')), '2026-12-28')
})
test('저장한 것을 그대로 읽는다', () => {
  const store = memory()
  assert.equal(save(store, full()), true)
  assert.deepEqual(load(store), full())
})
test('처음에는 기본값이다', () => {
  assert.deepEqual(load(memory()), EMPTY)
  assert.deepEqual(EMPTY, { best: {}, daily: {}, settings: { haptic: true, music: true, voice: true, effects: true, textScale: 1, tutorialDone: false }, run: null })
})
test('저장소가 막혀 있어도 오류가 나지 않는다', () => {
  const blocked: Store = { getItem() { throw new Error('막힘') }, setItem() { throw new Error('막힘') } }
  assert.deepEqual(load(blocked), EMPTY)
  assert.equal(save(blocked, full()), false)
})
test('깨진 항목만 초기화한다', () => {
  const broken = (key: string, value: string) => { const m = memory(); save(m, full()); m.all[`hip-radar:${key}`] = value; return load(m) }
  assert.deepEqual(broken('run', '{oops'), { ...full(), run: null })
  for (const bad of ['[]', '3', 'null', '"x"']) assert.deepEqual(broken('daily', bad), { ...full(), daily: {} })
  assert.deepEqual(broken('daily', '{"2026-12-27":5,"x":{"score":1,"stars":1},"2026-12-26":{"score":null,"stars":0}}').daily, { '2026-12-26': { score: null, stars: 0 } })
  assert.deepEqual(broken('best', '"많음"').best, {})
  assert.deepEqual(broken('best', '{"line2_morning":"x","line3_morning":7}').best, { line3_morning: 7 })
  assert.deepEqual(broken('settings', '{"textScale":9,"haptic":"x","music":false,"tutorialDone":true}').settings, { haptic: true, music: false, voice: true, effects: true, textScale: 1, tutorialDone: true })
})
test('노선을 나누기 전의 최고 점수는 2호선 기록이 된다', () => {
  assert.deepEqual(load(memory({ 'hip-radar:best': '152' })).best, { line2_morning: 152 })
})
test('이어갈 수 없는 판은 버린다', () => {
  const withRun = (change: (s: Record<string, unknown>) => void) => {
    const data = full(), state = JSON.parse(JSON.stringify(data.run!.saved.state))
    change(state)
    data.run!.saved.state = state
    const m = memory(); save(m, data)
    return load(m)
  }
  assert.notEqual(withRun(() => {}).run, null)
  for (const change of [(s: Record<string, unknown>) => { s.version = 1 }, (s: Record<string, unknown>) => { delete s.phase }, (s: Record<string, unknown>) => { s.seats = null }, (s: Record<string, unknown>) => { s.station = 99 }]) {
    const data = withRun(change)
    assert.equal(data.run, null)
    assert.deepEqual(data.best, full().best)
  }
})
test('자정이 지나도 시작한 날짜에 기록된다', () => {
  const { data, mode } = startDaily(EMPTY, '2026-12-27')
  assert.deepEqual(data.daily, { '2026-12-27': { score: null, stars: 0 } })
  const after = finish(data, mode, 'line2_morning', score(70, 2))
  assert.deepEqual(after.daily, { '2026-12-27': { score: 70, stars: 2 } })
  assert.deepEqual(startDaily(after, '2026-12-28').mode, { kind: 'daily', date: '2026-12-28' })
})
test('같은 날 두 번째부터는 연습이고 첫 기록을 바꾸지 않는다', () => {
  const first = finish(startDaily(EMPTY, '2026-12-27').data, { kind: 'daily', date: '2026-12-27' }, 'line2_morning', score(70, 2))
  const again = startDaily(first, '2026-12-27')
  assert.deepEqual(again, { data: first, mode: { kind: 'practice' } })
  const end = finish(again.data, again.mode, 'line2_morning', score(99, 3))
  assert.deepEqual(end.daily, first.daily)
  assert.deepEqual(end.best, { line2_morning: 99 })
})
test('최고 점수는 노선마다 높을 때만 바뀌고, 끝난 판은 지워진다', () => {
  const end = finish(full(), { kind: 'practice' }, 'line5_morning', score(50))
  assert.deepEqual(end.best, { line2_morning: 90, line5_morning: 50 })
  assert.deepEqual(finish(full(), { kind: 'practice' }, 'line2_morning', score(50)).best, full().best)
  assert.equal(end.run, null)
  assert.deepEqual(finish(EMPTY, { kind: 'practice' }, 'line3_morning', score(0)).best, { line3_morning: 0 })
})
