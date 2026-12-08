// 서버(supabase/013_predictions.sql)와 같은 규칙
export const CHANGE_ROUND = 8 // 8라운드 전반 전(4강 시작 전)에 변경 가능
export const CHANGE_COST = 3 // 바꾸는 항목당 (서버 025_score.sql)
export const NO_PREDICTION_PENALTY = 20 // 16강 시작까지 예측하지 않으면 (서버 029)

export interface Prediction {
  champion: string
  third: string
}

export interface Penalty {
  game_round: number
  reason: string
  amount: number
}

export interface FinalTitle {
  title: string // 예: '🕵️ 정보왕'
  nickname: string
  detail: string // 예: '7장 수집'
}

// 예측 점수는 고른 팀의 인기 순위로 정해진다 (서버 053 pred_points). 화면 안내용 범위
export const PREDICTION_RANGE = { champion: '20~80', third: '15~35' }

// 최종 점수 = 우승국 점수 + 3위 점수 + 남은 칩 + 정보 투자 (서버 027_no_picks.sql)
export interface RankRow {
  nickname: string
  champion: string | null
  third: string | null
  champ_pts: number
  third_pts: number
  chips: number // 남은 칩
  invested: number // 정보 카드에 쓴 칩
  score: number
  rank: number
}

export interface MyScore {
  chips: number
  invested: number
  score: number // 지금까지 확정된 점수 (3위 부분 점수 포함)
  champ_left: number // 아직 받을 수 있는 우승국 점수 (탈락하면 0)
  third_left: number // 아직 받을 수 있는 3위 점수
}
