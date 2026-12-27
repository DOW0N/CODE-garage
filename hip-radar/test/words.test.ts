import { test } from 'node:test'
import assert from 'node:assert/strict'
import { announceText, doingOf, scanText } from '../src/game/words.ts'
import type { Signal, Trap } from '../src/game/types.ts'
import { testStage } from './helpers.ts'

const all = (signal: Signal, trap: Trap | null = null) =>
  [...new Set(Array.from({ length: 12 }, (_, id) => doingOf(signal, trap, id)))].sort()

test('신호마다 행동 문구가 다르다', () => {
  assert.deepEqual(all(0), ['눈을 감고 있다', '창밖을 보고 있다', '휴대폰을 보고 있다'])
  assert.deepEqual(all(1), ['시계를 확인한다', '이어폰 한쪽을 뺀다'])
  assert.deepEqual(all(2), ['노선도를 확인한다', '자세를 고쳐 앉는다'])
  assert.deepEqual(all(3), ['가방을 닫고 들썩인다', '창밖 역 이름을 확인한다', '휴대폰을 주머니에 넣는다'])
})
test('함정은 거짓 신호가 뜬 구간에만 다른 행동을 한다', () => {
  assert.deepEqual(all(3, 'wake'), ['졸다가 깨어 두리번거린다'])
  assert.deepEqual(all(2, 'luggage'), ['큰 가방을 정리한다'])
  for (const trap of ['wake', 'luggage'] as const) assert.deepEqual(all(0, trap), all(0))
  assert.deepEqual(all(2, 'call'), all(2))
})
test('전화 통화는 거짓 강함일 때만 통화하고, 실제로 내릴 때는 정상 행동을 한다', () => {
  assert.equal(doingOf(3, 'call', 1, true), '"응, 거의 다 왔어"라고 통화한다')
  assert.equal(doingOf(3, 'call', 1, false), doingOf(3, null, 1))
})
test('스캔 문구', () => {
  const text = (stations: number[], trap: Trap | null = null) => scanText({ stations, trap }, testStage)
  assert.equal(text([8]), '휴대폰에 "사당 하차" 알림이 보인다')
  assert.equal(text([8, 9]), '휴대폰 지도에 사당, 방배가 보인다')
  assert.equal(text([13]), '휴대폰 지도의 목적지가 강남보다 멀다')
  assert.equal(text([13], 'wake'), '놀라서 깼을 뿐, 목적지는 강남보다 멀다')
  assert.equal(text([13], 'luggage'), '짐 이름표의 목적지가 강남보다 멀다')
  assert.equal(text([8], 'call'), '통화와 달리 휴대폰에는 "사당 하차" 알림이 보인다')
})
test('마지막 글자에 맞는 조사를 붙인다', () => {
  assert.equal(scanText({ stations: [7, 8], trap: null }, testStage), '휴대폰 지도에 낙성대, 사당이 보인다')
})
test('안내 방송 문구', () => {
  assert.equal(announceText({ name: '대림', transfer: '7호선' }, false), '다음 역은 대림, 대림역입니다. 7호선으로 갈아타실 분은 다음 역에서 내려 주세요.')
  assert.equal(announceText({ name: '사당', transfer: '4호선' }, true), '열차가 잠시 멈췄습니다. 다음 역은 사당, 사당역입니다. 4호선으로 갈아타실 분은 다음 역에서 내려 주세요.')
  assert.equal(announceText({ name: '고속터미널', transfer: '7호선, 9호선' }, false), '다음 역은 고속터미널, 고속터미널역입니다. 7호선, 9호선으로 갈아타실 분은 다음 역에서 내려 주세요.')
  assert.equal(announceText({ name: '서울역', transfer: null }, false), '다음 역은 서울역입니다.')
  assert.equal(announceText({ name: '봉천', transfer: null }, false), '다음 역은 봉천, 봉천역입니다.')
})
