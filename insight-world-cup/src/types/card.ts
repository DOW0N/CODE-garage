export type Grade = 'S' | 'A' | 'B'

export const GRADES: Grade[] = ['S', 'A', 'B']

// 서버(supabase/004_cards.sql)에도 같은 가격이 있다. 바꿀 때는 둘 다 바꾼다.
export const CARD_PRICES: Record<Grade, number> = { S: 7, A: 5, B: 3 }

export interface MyCard {
  card_id: string // 예: 'S01'
  grade: Grade
  title: string
  body: string
}
