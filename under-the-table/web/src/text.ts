import type { Difficulty, Game, Reply } from './api.ts'

export const DIFFICULTY: Record<Difficulty, string> = { tutorial: '튜토리얼', easy: '쉬움', medium: '보통', hard: '어려움' }
export const STATUS = { solved: '해결', gave_up: '포기', playing: '수사 중', unsolved: '미해결' }
export const caseNumber = (id: string) => 'No. ' + id.replace('case_', '')

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const parts = [Math.floor(s / 60) % 60, s % 60].map((n) => String(n).padStart(2, '0'))
  return s >= 3600 ? [Math.floor(s / 3600), ...parts].join(':') : parts.join(':')
}

// NPC 대사는 LLM으로 만들지 않고 여기서 고른다
const LINES = {
  start: ['어서 오십시오, 요원. 예, 아니오로 답할 수 있는 질문만 받겠습니다.', '사건 자료는 받으셨지요. 무엇이든 물어보십시오.'],
  네: ['네, 맞습니다.', '네. 제대로 보셨습니다.', '네, 그렇습니다.'],
  아니오: ['아니오, 그렇지 않습니다.', '아니오. 다른 쪽을 살펴보시지요.', '아니오, 사실과 다릅니다.'],
  '그럴 수도 있습니다': [
    '그럴 수도 있습니다. 맞는 부분과 틀린 부분이 섞여 있군요.',
    '그럴 수도 있습니다. 질문을 나눠서 물어보시겠습니까?',
  ],
  '중요하지 않습니다': ['중요하지 않습니다. 사건과는 관계없는 일입니다.', '중요하지 않습니다. 다른 단서를 찾아보시지요.'],
  candidates: ['혹시 이런 걸 물어보신 겁니까?', '이 중에 묻고 싶으신 것이 있습니까?'],
  unresolved: ['질문을 조금 다르게 해 보시겠어요?', '말씀을 잘 이해하지 못했습니다. 바꿔서 물어봐 주시겠습니까?'],
  오답: ['아쉽지만 진상과 다릅니다, 요원.', '그건 아닙니다. 기록을 다시 살펴보시지요.'],
  '키워드 부족': ['거의 다 왔습니다. 하지만 중요한 낱말이 빠졌습니다.', '방향은 맞습니다. 핵심 낱말이 아직 부족합니다.'],
  정답: ['훌륭합니다, 요원.', '완벽합니다. 사건을 해결하셨습니다.'],
  gave_up: ['여기까지군요. 진상을 알려 드리겠습니다.', '수고하셨습니다, 요원. 진상은 이렇습니다.'],
  fallback: ['이번에는 키워드와 진상 문장으로 발의해 주십시오.'],
  options: ['키워드를 접수했습니다. 진상을 골라 주십시오.'],
  broker: ['정보가 필요하다고? 공짜는 없지. 1분 줄게.', '왔군. 이걸 풀면 하나 알려 주지. 딱 1분이야.'],
  brokerWon: ['제법인데. 약속은 지키지.', '좋아, 거래 성립이야.'],
  brokerLost: ['시간 낭비했군. 다시 오든가.', '아쉽게 됐네. 새 문제는 얼마든지 있어.'],
}

export function line(event: keyof typeof LINES): string {
  const choices = LINES[event]
  return choices[Math.floor(Math.random() * choices.length)]
}

export function say(reply: Reply): string {
  switch (reply.kind) {
    case 'answer':
      return line(reply.answer!)
    case 'repeat':
      return `이미 확인한 내용입니다. 답은 "${reply.answer}"였습니다.`
    case 'verdict':
      return line(reply.verdict!)
    case 'candidates':
    case 'unresolved':
    case 'fallback':
    case 'options':
    case 'gave_up':
      return line(reply.kind)
    default:
      return reply.text ?? ''
  }
}

export function shareText(game: Game): string {
  const record = game.result === 'solved' ? clock(game.record_seconds!) : '포기'
  return `[언더 더 테이블] ${game.case.title}\n기록 ${record} · 질문 ${game.questions}개 · 힌트 ${game.hints.length}개`
}

/** 진상에서 키워드가 나온 자리를 나눈다. 홀수 번째 조각이 키워드다. */
export function splitKeywords(truth: string, keywords: string[]): string[] {
  const longest = keywords.toSorted((a, b) => b.length - a.length).map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  return truth.split(new RegExp(`(${longest.join('|')})`))
}

/** 튜토리얼에서 지금 할 일을 알려준다. */
export function coach(game: Game): string | null {
  if (game.case.difficulty !== 'tutorial' || game.result) return null
  if (game.options.length) return '진상이라고 생각하는 문장을 고르세요. 두 번 틀리면 사건이 끝납니다.'
  if (game.candidates.length) return '뜻이 같은 질문이 있으면 고르세요. 없으면 다시 물어봐도 됩니다. 패널티는 없습니다.'
  if (game.questions === 0) return '경감에게 "네" 또는 "아니오"로 답할 수 있는 질문을 해 보세요. 예: 그날 비가 왔나요?'
  if (game.questions < 3) return '좋습니다. 여자가 왜 우산을 폈는지, 왜 위층에 갔는지 좁혀 가며 물어보세요.'
  if (!game.hints.length) return '막히면 힌트를 요청하세요. 미니게임에서 이기면 힌트를 얻습니다.'
  return `진상을 알겠으면 정답 발의를 누르세요. 핵심 키워드 ${game.case.keyword_count}개가 필요합니다.`
}
