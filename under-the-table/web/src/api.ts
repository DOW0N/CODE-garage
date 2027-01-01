export type Answer = '네' | '아니오' | '그럴 수도 있습니다' | '중요하지 않습니다'
export const ANSWERS: Answer[] = ['네', '아니오', '그럴 수도 있습니다', '중요하지 않습니다']
export type Difficulty = 'tutorial' | 'easy' | 'normal' | 'hard'

export interface CaseItem {
  id: string
  title: string
  difficulty: Difficulty
  status: 'playing' | 'solved' | 'gave_up' | 'unsolved'
  my_record: number | null
  best_record: number | null
}

export interface RankingRow {
  rank: number
  name: string | null
  seconds: number
  questions: number
  hints: number
  me: boolean
}

interface MinigameBase {
  status: 'playing' | 'won' | 'lost'
  seconds_left: number
}
export type Minigame = MinigameBase &
  (
    | { kind: 'safe'; left: number; history: { guess: string; strikes: number; balls: number }[] }
    | { kind: 'cipher'; method: 'shift'; cipher: string; clue: string; key: number; order: string }
    | { kind: 'cipher'; method: 'number'; cipher: string; clue: string; table: Record<string, string> }
  )

export interface Game {
  id: string
  case: { id: string; title: string; difficulty: Difficulty; problem: string; keyword_count: number; scene: boolean }
  mode: 'A' | 'B'
  fallback: boolean
  elapsed_seconds: number
  penalty_minutes: number
  record: { question: string; answer: Answer; log_id: number }[]
  questions: number
  candidates: string[]
  options: string[]
  wrong_options_left: number
  hints: string[]
  hint_count: number
  hint_opens_in: number
  minigame: Minigame | null
  result: 'solved' | 'gave_up' | null
  record_seconds: number | null
  truth: string | null
  keywords: string[] | null
}

export interface Reply {
  kind: 'answer' | 'repeat' | 'notice' | 'candidates' | 'unresolved' | 'verdict' | 'fallback' | 'options' | 'gave_up' | 'minigame'
  text?: string
  answer?: Answer | null
  penalty?: number
  verdict?: '정답' | '오답' | '키워드 부족'
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export async function api<T>(path: string, body?: unknown, password?: string): Promise<T> {
  const headers: Record<string, string> = {}
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  // 헤더에는 한글을 넣을 수 없어 UTF-8 바이트를 한 글자씩 옮긴다
  if (password) headers.Authorization = 'Bearer ' + String.fromCharCode(...new TextEncoder().encode(password))
  let response: Response
  try {
    response = await fetch('/api' + path, {
      method: body === undefined ? 'GET' : 'POST',
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(0, '서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok)
    throw new ApiError(response.status, typeof data?.detail === 'string' ? data.detail : '요청을 처리하지 못했습니다. 다시 시도해 주세요.')
  return data as T
}
