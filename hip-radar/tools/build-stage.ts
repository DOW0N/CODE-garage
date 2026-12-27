// 사용법: node tools/build-stage.ts <OA-12921 CSV(cp949)> <기준 연월>  → stages/line2_morning.json
import { readFileSync, writeFileSync } from 'node:fs'
import type { PassengerType, Stage } from '../src/game/types.ts'

const LINE = '2호선'
const STATIONS: [string, string | null, PassengerType][] = [
  ['신도림', '1호선', 'office'], ['대림', '7호선', 'transfer'], ['구로디지털단지', null, 'it'], ['신대방', null, 'office'],
  ['신림', '신림선', 'transfer'], ['봉천', null, 'office'], ['서울대입구', null, 'student'], ['낙성대', null, 'student'],
  ['사당', '4호선', 'transfer'], ['방배', null, 'office'], ['서초', null, 'office'], ['교대', '3호선', 'transfer'],
  ['강남', '신분당선', 'office'],
]

export function buildStage(rows: string[][], period: string): Stage {
  const [header, ...body] = rows
  const col = (name: string) => {
    const i = header.indexOf(name)
    if (i < 0) throw new Error(`CSV에 "${name}" 열이 없습니다`)
    return i
  }
  const [date, line, station, kind, h7, h8] =
    ['수송일자', '호선', '역명', '승하차구분', '07-08시간대', '08-09시간대'].map(col)

  const sums = new Map<string, { 승차: number; 하차: number }>()
  for (const r of body) {
    if (r[line] !== LINE) continue
    // shortcut: 공휴일을 빼지 않는다. 비율만 쓰므로 영향이 작다. 요일별 무대를 만들 때 고친다.
    const weekday = new Date(`${r[date]}T00:00:00Z`).getUTCDay()
    if (weekday === 0 || weekday === 6) continue
    const name = r[station].replace(/\(.*\)$/, '')
    const sum = sums.get(name) ?? { 승차: 0, 하차: 0 }
    const count = Number(r[h7]) + Number(r[h8])
    if (!Number.isFinite(count)) throw new Error(`${r[date]} ${name}: 인원이 숫자가 아닙니다`)
    sum[r[kind] as '승차' | '하차'] += count
    sums.set(name, sum)
  }
  const found = STATIONS.map(([name]) => {
    const sum = sums.get(name)
    if (!sum) throw new Error(`CSV에 ${LINE} ${name}역이 없습니다`)
    return sum
  })
  const board = found.reduce((a, s) => a + s.승차, 0)
  const alight = found.reduce((a, s) => a + s.하차, 0)
  return {
    id: 'line2_morning', line: LINE, direction: '외선순환',
    source: '서울 열린데이터광장 OA-12921 서울교통공사 역별 일별 시간대별 승하차 인원 (평일 07~09시). 환승역 보정은 게임용 값',
    period,
    stations: STATIONS.map(([name, transfer, mainType], i) =>
      ({ name, transfer, mainType, board: found[i].승차 / board, alight: found[i].하차 / alight })),
  }
}

if (import.meta.main) {
  const [csv, period] = process.argv.slice(2)
  if (!csv || !period) throw new Error('사용법: node tools/build-stage.ts <csv> <기준 연월>')
  // 이 파일의 역 이름과 숫자에는 따옴표나 쉼표가 없다
  const rows = new TextDecoder('euc-kr').decode(readFileSync(csv)).split(/\r?\n/).map(l => l.split(','))
  writeFileSync(new URL('../stages/line2_morning.json', import.meta.url), JSON.stringify(buildStage(rows, period), null, 2) + '\n')
}
