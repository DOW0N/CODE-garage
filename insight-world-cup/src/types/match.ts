export type Stage = 'R32' | 'R16' | 'QF' | 'SF' | '3P' | 'F'

export const STAGE_NAMES: Record<Stage, string> = {
  R32: '32강',
  R16: '16강',
  QF: '8강',
  SF: '4강',
  '3P': '3위전',
  F: '결승',
}

export const LAST_ROUND = 10
// 16강 버전은 서버에서 5라운드(16강)부터 시작한다. 화면에는 1라운드부터 보여 준다
export const roundOffset = (room: { teams: string[] }) => (room.teams.length === 16 ? 4 : 0)

// 서버(supabase/006_rounds.sql)의 matches 표와 같은 모양
export interface Match {
  stage: Stage
  slot: number // 그 단계 안에서의 경기 번호
  game_round: number // 1~10 라운드
  home: string // 국가 코드
  away: string
  h1_home: number | null // 전반전 스코어 (전반 전에는 null)
  h1_away: number | null
  ft_home: number | null // 최종 스코어 (후반 전에는 null)
  ft_away: number | null
  late_goal: boolean // 후반 추가시간 결승골로 끝났는지
  winner: string | null
  // 핸디캡 (056): hcap_team(인기 팀)이 hcap골 차 이상으로 이겨야 그 팀 배팅이 맞는다. 0이면 핸디캡 없음
  hcap: number
  hcap_team: string | null
  // 배당 (승패와 무관, 사람들이 어디에 걸었는지로만 정해진다)
  half_home_odds: number | null // 하프타임에 공개: 인기 + 전반 스코어·사건 + 전반 전 배팅 쏠림. 하프타임 배팅은 이 배당으로 정산 (052)
  half_away_odds: number | null
  final_home_odds: number | null // 경기 끝나고 공개하는 전반 전 배당: 인기 + 전반 전 배팅 쏠림. 전반 전 배팅은 이 배당으로 정산 (052)
  final_away_odds: number | null
  // 배당을 정한 순간 팀별로 걸린 칩 (배당 옆 비율 막대용)
  half_home_chips: number | null
  half_away_chips: number | null
  final_home_chips: number | null
  final_away_chips: number | null
  // 하프타임 사건 (모두에게 공개): red = 퇴장, injury = 부상 교체. 그 팀은 후반 전력이 떨어진다
  half_event: 'red' | 'injury' | null
  half_event_team: string | null
  upset: boolean // 명성이 4 이상 낮은 팀이 이겼는지 (이변)
}
