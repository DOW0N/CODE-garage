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

// 칩은 소수 첫째 자리까지 쓴다 (서버 011_decimal_chips.sql). 더할 때 생기는 0.30000000000000004 같은 오차를 정리한다
export const chip = (n: number) => Math.round(n * 10) / 10

// 이 배팅들로 받은 칩 합계
export const settledChips = (bets: Bet[]) => chip(bets.reduce((n, b) => n + (b.payout ?? 0), 0))
