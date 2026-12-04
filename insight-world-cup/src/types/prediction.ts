// 서버(supabase/013_predictions.sql)와 같은 규칙
export const FIRST_PREDICTION_LAST_ROUND = 4 // 1~4라운드(16강 시작 전)에 무료 예측
export const CHANGE_ROUND = 8 // 8라운드 전반 전(4강 시작 전)에 변경 가능
export const CHANGE_COST = 3 // 바꾸는 항목당 (서버 025_score.sql)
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

export interface FinalTitle {
  title: string // 예: '🕵️ 정보왕'
  nickname: string
  detail: string // 예: '7장 수집'
}

export const PICK_POINTS = 2 // 경기 승패 예측 1개 적중당
export const PREDICTION_POINTS = { champion: 50, third: 25 } // 16강 전 예측을 유지해서 맞히면 (4강 전에 바꿔서 맞히면 절반)

export interface MatchPick {
  stage: string
  slot: number
  pick: string
}

// 최종 점수 = 승패 적중 × 2 + 우승국 점수 + 3위 점수 + 남은 칩 + 정보 투자 (서버 026_picks_score.sql)
export interface RankRow {
  nickname: string
  champion: string | null
  third: string | null
  pick_hits: number
  champ_pts: number
  third_pts: number
  chips: number // 남은 칩
  invested: number // 정보 카드에 쓴 칩
  score: number
  rank: number
}

export interface MyScore {
  pick_hits: number
  chips: number
  invested: number
  score: number // 우승국·3위 점수는 대회가 끝나야 더해진다
  my_rank: number
  players: number
}
