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
}
