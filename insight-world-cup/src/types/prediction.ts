// 서버(supabase/013_predictions.sql)와 같은 규칙
export const FIRST_PREDICTION_LAST_ROUND = 4 // 1~4라운드(16강 시작 전)에 무료 예측
export const CHANGE_ROUND = 8 // 8라운드 전반 전(4강 시작 전)에 변경 가능
export const CHANGE_COST = 5 // 바꾸는 항목당
export const NO_PREDICTION_PENALTY = 10 // 16강 시작까지 예측하지 않으면

export interface Prediction {
  champion: string
  third: string
}

export interface Penalty {
  game_round: number
  reason: string
  amount: number
}

export interface RankRow {
  nickname: string
  champion: string | null
  third: string | null
  tier: number // 1 둘 다 맞힘 / 2 우승국만 / 3 3위만 / 4 둘 다 틀림·예측 없음
  chips: number
  rank: number
}
