// 서버(supabase/009_bets.sql)에도 같은 규칙이 있다. 바꿀 때는 둘 다 바꾼다.
export const MAX_BET_PER_WINDOW = 3 // 배팅 기회(전반 전, 하프타임)마다 최대 칩

export interface Bet {
  id: number
  stage: string // 경기 (stage + slot)
  slot: number
  game_round: number
  bet_window: 'pre' | 'half' // 전반 전 / 하프타임
  pick: string // 고른 국가 코드
  chips: number
  odds: number // 건 순간의 배당 (고정)
  payout: number | null // 경기가 끝나면 받을 칩, 소수 그대로 (틀리면 0)
}

// 실제로 받는 칩: 한 경기에서 받을 칩을 모두 더한 뒤 반올림한다 (서버 011_round_payout.sql 과 같은 규칙)
export const settledChips = (bets: Bet[]) => Math.round(bets.reduce((n, b) => n + (b.payout ?? 0), 0))
