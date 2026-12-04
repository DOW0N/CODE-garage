// 서버(supabase/013_predictions.sql)와 같은 규칙
export const FIRST_PREDICTION_LAST_ROUND = 4 // 1~4라운드(16강 시작 전)에 무료 예측
export const CHANGE_ROUND = 8 // 8라운드 전반 전(4강 시작 전)에 변경 가능
export const CHANGE_COST = 3 // 바꾸는 항목당 (서버 025_score.sql)
export const NO_PREDICTION_PENALTY = 10 // 16강 시작까지 예측하지 않으면
export const EARLY_BONUS = { champion: 20, third: 10 } // 16강 전 예측을 유지해서 맞히면 (4강 전에 바꿔서 맞히면 절반)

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

export interface RankRow {
  nickname: string
  champion: string | null
  third: string | null
  tier: number // 1 둘 다 맞힘 / 2 우승국만 / 3 3위만 / 4 둘 다 틀림·예측 없음
  early_hits: number // 16강 전 예측을 끝까지 유지해서 맞힌 항목 수 (같은 등급이면 많은 쪽이 위)
  bonus: number // 적중 보너스 칩 (우승국 +20 / 3위 +10, 4강 전에 바꿔서 맞히면 절반)
  invested: number // 정보 카드에 쓴 칩 (점수에 다시 더한다)
  chips: number // 최종 점수 = 남은 칩 + 정보 투자 + 보너스
  rank: number
}
