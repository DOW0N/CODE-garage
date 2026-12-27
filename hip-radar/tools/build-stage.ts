// 사용법: node tools/build-stage.ts <OA-12921 CSV> <OA-12252 CSV> <시작 연월~끝 연월, 예: 2025.01~2025.12>  → stages/*.json
import { readFileSync, writeFileSync } from 'node:fs'
import type { PassengerType, Stage } from '../src/game/types.ts'

type Plan = { id: string; line: string; direction: string
  /** 있으면 월별 자료(OA-12252)에서 이 호선명들을 더해 쓴다. OA-12921에는 9호선과 1호선 대부분이 없다. */
  monthly?: string[]
  stations: [string, string | null, PassengerType][] }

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
] }, { id: 'line1_morning', line: '1호선', direction: '소요산 방면', monthly: ['1호선', '경부선'], stations: [
  ['구로', null, 'it'], ['신도림', '2호선', 'transfer'], ['영등포', null, 'office'], ['신길', '5호선', 'transfer'],
  ['대방', '신림선', 'office'], ['노량진', '9호선', 'student'], ['용산', '경의중앙선', 'transfer'], ['남영', null, 'student'],
  ['서울역', '4호선, 공항철도, 경의중앙선', 'transfer'], ['시청', '2호선', 'office'], ['종각', null, 'office'],
  ['종로3가', '3호선, 5호선', 'transfer'], ['종로5가', null, 'office'],
] }, { id: 'line6_morning', line: '6호선', direction: '신내 방면', stations: [
  ['새절', null, 'office'], ['증산', null, 'student'], ['디지털미디어시티', '공항철도, 경의중앙선', 'it'], ['월드컵경기장', null, 'office'],
  ['마포구청', null, 'office'], ['망원', null, 'office'], ['합정', '2호선', 'transfer'], ['상수', null, 'student'],
  ['광흥창', null, 'student'], ['대흥', null, 'student'], ['공덕', '5호선, 공항철도, 경의중앙선', 'transfer'],
  ['효창공원앞', '경의중앙선', 'transfer'], ['삼각지', '4호선', 'office'],
] }, { id: 'line8_morning', line: '8호선', direction: '모란 방면', stations: [
  ['암사역사공원', null, 'office'], ['암사', null, 'office'], ['천호', '5호선', 'transfer'], ['강동구청', null, 'office'],
  ['몽촌토성', null, 'office'], ['잠실', '2호선', 'transfer'], ['석촌', '9호선', 'transfer'], ['송파', null, 'office'],
  ['가락시장', '3호선', 'transfer'], ['문정', null, 'it'], ['장지', null, 'it'], ['복정', '수인분당선', 'student'],
  ['남위례', null, 'office'],
] }, { id: 'line9_morning', line: '9호선', direction: '중앙보훈병원 방면', monthly: ['9호선', '9호선2~3단계'], stations: [
  ['노량진', '1호선', 'transfer'], ['노들', null, 'office'], ['흑석', null, 'student'], ['동작', '4호선', 'transfer'],
  ['구반포', null, 'office'], ['신반포', null, 'office'], ['고속터미널', '3호선, 7호선', 'transfer'], ['사평', null, 'office'],
  ['신논현', '신분당선', 'office'], ['언주', null, 'it'], ['선정릉', '수인분당선', 'transfer'], ['삼성중앙', null, 'it'],
  ['봉은사', null, 'office'],
] }]

export function buildStage(rows: string[][], period: string, plan = PLANS[0]): Stage {
  const [header, ...body] = rows
  const col = (name: string) => {
    const i = header.indexOf(name)
    if (i < 0) throw new Error(`CSV에 "${name}" 열이 없습니다`)
    return i
  }
  const [date, line, station, kind, h7, h8] =
    ['수송일자', '호선', '역명', '승하차구분', '07-08시간대', '08-09시간대'].map(col)

  const sums: Sums = new Map()
  for (const r of body) {
    if (r[line] !== plan.line) continue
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
  return toStage(sums, plan, period, '서울 열린데이터광장 OA-12921 서울교통공사 역별 일별 시간대별 승하차 인원 (평일 07~09시). 환승역 보정은 게임용 값')
}

/** 월별 합계라 주말이 섞여 있다. */
export function buildMonthly(rows: string[][], period: string, plan: Plan): Stage {
  const [header, ...body] = rows, [from, to] = period.replaceAll('.', '').split('~')
  const cols = (kind: string) => ['07시-08시', '08시-09시'].map(h => {
    const i = header.indexOf(`${h} ${kind}인원`)
    if (i < 0) throw new Error(`CSV에 "${h} ${kind}인원" 열이 없습니다`)
    return i
  })
  const on = cols('승차'), off = cols('하차'), sums: Sums = new Map()
  for (const r of body) {
    if (r[0] < from || r[0] > to || !plan.monthly!.includes(r[1])) continue
    const name = r[2].replace(/\(.*\)$/, ''), sum = sums.get(name) ?? { 승차: 0, 하차: 0 }
    const add = (is: number[]) => is.reduce((a, i) => a + Number(r[i]), 0)
    sum.승차 += add(on); sum.하차 += add(off)
    if (!Number.isFinite(sum.승차 + sum.하차)) throw new Error(`${r[0]} ${name}: 인원이 숫자가 아닙니다`)
    sums.set(name, sum)
  }
  return toStage(sums, plan, period, '서울 열린데이터광장 OA-12252 서울시 지하철 호선별 역별 시간대별 승하차 인원 (모든 요일 07~09시). 환승역 보정은 게임용 값')
}

type Sums = Map<string, { 승차: number; 하차: number }>

function toStage(sums: Sums, { id, line: LINE, direction, stations: STATIONS }: Plan, period: string, source: string): Stage {
  const found = STATIONS.map(([name]) => {
    const sum = sums.get(name)
    if (!sum) throw new Error(`CSV에 ${LINE} ${name}역이 없습니다`)
    return sum
  })
  const board = found.reduce((a, s) => a + s.승차, 0)
  const alight = found.reduce((a, s) => a + s.하차, 0)
  return {
    id, line: LINE, direction,
    source, period,
    stations: STATIONS.map(([name, transfer, mainType], i) =>
      ({ name, transfer, mainType, board: found[i].승차 / board, alight: found[i].하차 / alight })),
  }
}

if (import.meta.main) {
  const [csv, month, period] = process.argv.slice(2)
  if (!csv || !month || !period) throw new Error('사용법: node tools/build-stage.ts <OA-12921 csv> <OA-12252 csv> <2025.01~2025.12>')
  // 두 파일의 역 이름과 숫자에는 쉼표가 없다
  const read = (file: string) => new TextDecoder('euc-kr').decode(readFileSync(file)).replaceAll('"', '').split(/\r?\n/).map(l => l.split(','))
  const rows = read(csv), months = read(month)
  for (const plan of PLANS) writeFileSync(new URL(`../stages/${plan.id}.json`, import.meta.url), JSON.stringify(plan.monthly ? buildMonthly(months, period, plan) : buildStage(rows, period, plan), null, 2) + '\n')
}
