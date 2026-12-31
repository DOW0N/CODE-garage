import assert from 'node:assert/strict'
import { test } from 'node:test'
import { clearDraft, loadDraft, saveDraft } from './draft.ts'

test('메모는 판마다 따로 남고 끝나면 지워진다', () => {
  const kept = new Map<string, string>()
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => kept.set(k, v), removeItem: (k: string) => kept.delete(k) },
  })
  saveDraft('a', { words: ['', '잠'], text: '모두 잤다' })
  assert.deepEqual(loadDraft('a'), { words: ['', '잠'], text: '모두 잤다' })
  assert.deepEqual(loadDraft('b'), { words: [], text: '' })
  clearDraft('a')
  assert.equal(kept.size, 0)
})

test('저장할 수 없는 브라우저에서도 멈추지 않는다', () => {
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, get: () => { throw new Error('막힘') } })
  saveDraft('a', { words: ['잠'], text: '' })
  assert.deepEqual(loadDraft('a'), { words: [], text: '' })
})
