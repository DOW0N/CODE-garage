import assert from 'node:assert/strict'
import { test } from 'node:test'
import { ANSWERS, type Game } from './api.ts'
import { clock, coach, say, shareText, splitKeywords } from './text.ts'

const game = {
  case: { title: '거실의 우산', difficulty: 'tutorial', keyword_count: 1 },
  questions: 0, hints: [], options: [], candidates: [], result: null, record_seconds: null, truth: '비밀 진상', keywords: ['비밀'],
} as unknown as Game

test('clock shows hours only when needed', () => {
  assert.deepEqual([0, 59.9, 600, 3599, 3661, -3].map(clock), ['00:00', '00:59', '10:00', '59:59', '1:01:01', '00:00'])
})

test('every answer is spoken with its exact wording', () => {
  for (const answer of ANSWERS) for (let i = 0; i < 30; i++) assert.ok(say({ kind: 'answer', answer }).startsWith(answer))
})

test('shared result never carries the truth', () => {
  const solved = shareText({ ...game, result: 'solved', record_seconds: 75, questions: 4, hints: ['비밀 힌트'] })
  assert.match(solved, /01:15 · 질문 4개 · 힌트 1개/)
  assert.doesNotMatch(solved, /비밀/)
  assert.match(shareText({ ...game, result: 'gave_up', record_seconds: 75 }), /기록 포기/)
})

test('keywords are marked inside the truth, longer ones first', () => {
  assert.deepEqual(splitKeywords('불면증이라 잠을 못 잔다', ['잠', '불면증']), ['', '불면증', '이라 ', '잠', '을 못 잔다'])
  assert.deepEqual(splitKeywords('없다', ['잠']), ['없다'])
})

test('coach follows the tutorial and stays out of real cases', () => {
  assert.match(coach(game)!, /비가 왔나요/)
  assert.match(coach({ ...game, options: ['가'] })!, /두 번/)
  assert.match(coach({ ...game, questions: 5, hints: ['가'] })!, /1개/)
  assert.equal(coach({ ...game, result: 'solved' }), null)
  assert.equal(coach({ ...game, case: { ...game.case, difficulty: 'easy' } }), null)
})
