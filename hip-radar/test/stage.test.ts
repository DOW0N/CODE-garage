import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { buildMonthly, buildStage, PLANS } from '../tools/build-stage.ts'
import { testStage } from './helpers.ts'
import type { Stage } from '../src/game/types.ts'

const header = '연번,수송일자,호선,역번호,역명,승하차구분,06시이전,06-07시간대,07-08시간대,08-09시간대,09-10시간대'.split(',')
// CSV에 실제로 나오는 괄호 표기를 섞었다
const names = ['신도림', '대림(구로구청)', '구로디지털단지', '신대방', '신림', '봉천', '서울대입구(관악구청)', '낙성대(강감찬)',
  '사당', '방배', '서초', '교대(법원.검찰청)', '강남']
const row = (date: string, line: string, name: string, kind: string, h7: number, h8: number) =>
  ['1', date, line, '0', name, kind, '999', '999', String(h7), String(h8), '999']
const day = (date: string) => names.flatMap(n => [row(date, '2호선', n, '승차', 1, 2), row(date, '2호선', n, '하차', 1, 1)])

test('평일 07~09시만 합산한다', () => {
  const stage = buildStage([header, ...day('2025-03-04'),
    row('2025-03-04', '2호선', '신도림', '승차', 10, 3), // 신도림 3 → 16
    row('2025-03-08', '2호선', '신도림', '승차', 500, 500), // 토요일
  ], '2025')
  assert.equal(stage.stations[0].board, 16 / (16 + 12 * 3))
  assert.equal(stage.stations[0].alight, 1 / 13)
  assert.equal(stage.period, '2025')
})
test('다른 호선의 같은 역은 뺀다', () => {
  const rows = [header, ...day('2025-03-04')]
  const other = row('2025-03-04', '1호선', '신도림', '승차', 500, 500)
  assert.deepEqual(buildStage([...rows, other], '2025'), buildStage(rows, '2025'))
})
test('빠진 역은 이름을 알려 준다', () => {
  const rows = day('2025-03-04').filter(r => r[4] !== '방배')
  assert.throws(() => buildStage([header, ...rows], '2025'), /방배/)
})

test('노선마다 자기 역만 모으고, 다른 노선 자료가 없으면 알려 준다', () => {
  const plan = PLANS.find(p => p.line === '4호선')!
  const rows = plan.stations.flatMap(([n]) => [row('2025-03-04', '4호선', `${n}(별명)`, '승차', 1, 1), row('2025-03-04', '4호선', n, '하차', 1, 1)])
  const stage = buildStage([header, ...rows, ...day('2025-03-04')], '2025', plan)
  assert.equal(stage.id, 'line4_morning')
  assert.equal(stage.line, '4호선')
  assert.deepEqual(stage.stations.map(s => s.board), Array(13).fill(1 / 13))
  assert.throws(() => buildStage([header, ...day('2025-03-04')], '2025', plan), /4호선 창동/)
})

test('월별 자료는 기간 안의 여러 호선명을 역마다 더한다', () => {
  const plan = PLANS.find(p => p.line === '1호선')!
  const head = ['사용월', '호선명', '지하철역', '07시-08시 승차인원', '07시-08시 하차인원', '08시-09시 승차인원', '08시-09시 하차인원']
  const rows = plan.stations.map(([n]) => ['202503', '경부선', n, '1', '1', '1', '1'])
  const extra = [['202512', '1호선', '서울역', '5', '0', '3', '0'], ['202601', '1호선', '서울역', '99', '9', '9', '9'], ['202503', '경인선', '구로', '99', '9', '9', '9']]
  const stage = buildMonthly([head, ...rows, ...extra], '2025.01~2025.12', plan)
  assert.equal(stage.stations[8].board, 10 / 34)
  assert.equal(stage.stations[0].board, 2 / 34)
  assert.equal(stage.stations[8].alight, 1 / 13)
  assert.throws(() => buildMonthly([head, ...rows.slice(1)], '2025.01~2025.12', plan), /1호선 구로/)
})
test('1호선부터 9호선까지 있다', () => {
  assert.deepEqual(PLANS.map(p => p.line).sort(), [1, 2, 3, 4, 5, 6, 7, 8, 9].map(n => `${n}호선`))
})

const stages: Stage[] = PLANS.map(p => JSON.parse(readFileSync(new URL(`../stages/${p.id}.json`, import.meta.url), 'utf8')))
const stage = stages[0]
test('무대 파일은 설계의 역 순서와 환승을 따른다', () => {
  const shape = (s: Stage) => s.stations.map(({ name, transfer, mainType }) => ({ name, transfer, mainType }))
  assert.deepEqual(shape(stage), shape(testStage))
  assert.equal(stage.direction, '외선순환')
  assert.ok(stage.source && stage.period)
})
test('무대 파일은 계획과 같고, 모두 13개 역이다', () => {
  stages.forEach((s, i) => {
    const { id, line, direction, stations } = PLANS[i]
    assert.deepEqual([s.id, s.line, s.direction], [id, line, direction])
    assert.deepEqual(s.stations.map(x => [x.name, x.transfer, x.mainType]), stations)
    assert.equal(new Set(s.stations.map(x => x.name)).size, 13)
    assert.equal(s.period, stage.period)
  })
})
test('무대 파일의 비율 합은 1이고 모두 양수', () => {
  for (const stage of stages) for (const key of ['board', 'alight'] as const) {
    const xs = stage.stations.map(s => s[key])
    assert.ok(xs.every(x => x > 0))
    assert.ok(Math.abs(xs.reduce((a, b) => a + b) - 1) < 0.001)
  }
})
test('무대에 나오는 노선은 모두 색이 있다', () => {
  const lines: { name: string; color: string }[] = Object.values(
    JSON.parse(readFileSync(new URL('../lines.json', import.meta.url), 'utf8')))
  for (const name of stages.flatMap(s => [s.line, ...s.stations.flatMap(x => x.transfer?.split(', ') ?? [])])) {
    assert.match(lines.find(l => l.name === name)?.color ?? '없음', /^#[0-9A-F]{6}$/, name)
  }
})
