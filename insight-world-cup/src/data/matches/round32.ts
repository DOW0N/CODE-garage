import type { Match } from '../../types/match'

// [홈, 원정] 16경기. 1경기 승자와 2경기 승자가 16강에서 만난다.
// 메인 포스터 대진표 순서 그대로. 1~8경기가 왼쪽, 9~16경기가 오른쪽 블록이다.
const pairs: [string, string][] = [
  ['BRA', 'KOR'],
  ['JPN', 'NED'],
  ['ARG', 'AUS'],
  ['FRA', 'POL'],
  ['ENG', 'SEN'],
  ['POR', 'URU'],
  ['CRO', 'USA'],
  ['MAR', 'BEL'],
  ['GER', 'DEN'],
  ['ESP', 'SUI'],
  ['MEX', 'IRN'],
  ['ITA', 'SRB'],
  ['COL', 'KSA'],
  ['SWE', 'UKR'],
  ['CAN', 'GHA'],
  ['TUN', 'QAT'],
]

export const round32: Match[] = pairs.map(([home, away], i) => ({
  id: `R32-${i + 1}`,
  round: 'R32',
  home,
  away,
  winner: null,
}))
