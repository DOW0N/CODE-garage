// 사용법: node tools/build-stage.ts <OA-12921 CSV(cp949)> <기준 연월>  → stages/*.json
import { readFileSync, writeFileSync } from 'node:fs'
import type { PassengerType, Stage } from '../src/game/types.ts'

type Plan = { id: string; line: string; direction: string; stations: [string, string | null, PassengerType][] }

/** 모두 출근하는 쪽으로 13개 역. 환승 노선이 여럿이면 ', '로 잇는다. 안내 방송이 "~으로"로 끝나게 "선"으로 끝나는 노선을 뒤에 둔다. */
export const PLANS: Plan[] = [{ id: 'line2_morning', line: '2호선', direction: '외선순환', stations: [
  ['신도림', '1호선', 'office'], ['대림', '7호선', 'transfer'], ['구로디지털단지', null, 'it'], ['신대방', null, 'office'],
  ['신림', '신림선', 'transfer'], ['봉천', null, 'office'], ['서울대입구', null, 'student'], ['낙성대', null, 'student'],
  ['사당', '4호선', 'transfer'], ['방배', null, 'office'], ['서초', null, 'office'], ['교대', '3호선', 'transfer'],
  ['강남', '신분당선', 'office'],
] }, { id: 'line3_morning', line: '3호선', direction: '오금 방면', stations: [
  ['동대입구', null, 'student'], ['약수', '6호선', 'transfer'], ['금호', null, 'office'], ['옥수', '경의중앙선', 'transfer'],
  ['압구정', null, 'office'], ['신사', '신분당선', 'transfer'], ['잠원', null, 'office'], ['고속터미널', '7호선, 9호선', 'transfer'],
  ['교대', '2호선', 'transfer'], ['남부터미널', null, 'office'], ['양재', '신분당선', 'it'], ['매봉', null, 'it'],
  ['도곡', '수인분당선', 'transfer'],
] }, { id: 'line4_morning', line: '4호선', direction: '사당 방면', stations: [
  ['창동', '1호선', 'transfer'], ['쌍문', null, 'office'], ['수유', null, 'office'], ['미아', null, 'office'],
  ['미아사거리', null, 'office'], ['길음', null, 'office'], ['성신여대입구', '우이신설선', 'student'], ['한성대입구', null, 'student'],
  ['혜화', null, 'student'], ['동대문', '1호선', 'transfer'], ['동대문역사문화공원', '2호선, 5호선', 'transfer'],
  ['충무로', '3호선', 'transfer'], ['명동', null, 'office'],
] }, { id: 'line5_morning', line: '5호선', direction: '하남검단산·마천 방면', stations: [
  ['오목교', null, 'office'], ['양평', null, 'it'], ['영등포구청', '2호선', 'transfer'], ['영등포시장', null, 'office'],
  ['신길', '1호선', 'transfer'], ['여의도', '9호선', 'office'], ['여의나루', null, 'office'], ['마포', null, 'office'],
  ['공덕', '6호선, 공항철도, 경의중앙선', 'transfer'], ['애오개', null, 'office'], ['충정로', '2호선', 'transfer'],
  ['서대문', null, 'office'], ['광화문', null, 'office'],
] }, { id: 'line7_morning', line: '7호선', direction: '석남 방면', stations: [
  ['상봉', '경의중앙선, 경춘선', 'transfer'], ['면목', null, 'office'], ['사가정', null, 'office'], ['용마산', null, 'office'],
  ['중곡', null, 'office'], ['군자', '5호선', 'transfer'], ['어린이대공원', null, 'student'], ['건대입구', '2호선', 'transfer'],
  ['자양', null, 'office'], ['청담', null, 'office'], ['강남구청', '수인분당선', 'transfer'], ['학동', null, 'it'],
  ['논현', '신분당선', 'office'],
] }]

export function buildStage(rows: string[][], period: string, { id, line: LINE, direction, stations: STATIONS } = PLANS[0]): Stage {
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
    id, line: LINE, direction,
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
  for (const plan of PLANS) writeFileSync(new URL(`../stages/${plan.id}.json`, import.meta.url), JSON.stringify(buildStage(rows, period, plan), null, 2) + '\n')
}
