// 시험용 값, 실제 데이터 아님
import type { PassengerType, Stage } from '../src/game/types.ts'

const rows: [string, string | null, PassengerType][] = [
  ['신도림', '1호선', 'office'], ['대림', '7호선', 'transfer'], ['구로디지털단지', null, 'it'], ['신대방', null, 'office'],
  ['신림', '신림선', 'transfer'], ['봉천', null, 'office'], ['서울대입구', null, 'student'], ['낙성대', null, 'student'],
  ['사당', '4호선', 'transfer'], ['방배', null, 'office'], ['서초', null, 'office'], ['교대', '3호선', 'transfer'],
  ['강남', '신분당선', 'office'],
]

export const testStage: Stage = {
  id: 'test', line: '2호선', direction: '외선순환', source: '시험용', period: '시험용',
  stations: rows.map(([name, transfer, mainType]) => ({ name, transfer, mainType, board: 1, alight: 1 })),
}
