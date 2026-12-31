export interface Draft { words: string[]; text: string }

const key = (id: string) => `draft:${id}`

/** 새로고침해도 남도록 키워드 메모와 쓰던 추리를 이 기기에 둔다. 저장할 수 없는 브라우저에서는 그냥 비운 채로 시작한다. */
export function loadDraft(id: string): Draft {
  try {
    const saved = JSON.parse(localStorage.getItem(key(id)) ?? '{}')
    return { words: saved.words ?? [], text: saved.text ?? '' }
  } catch {
    return { words: [], text: '' }
  }
}

export function saveDraft(id: string, draft: Draft): void {
  try {
    if (draft.text || draft.words.some(Boolean)) localStorage.setItem(key(id), JSON.stringify(draft))
    else localStorage.removeItem(key(id))
  } catch { /* 저장 공간을 쓸 수 없으면 메모는 이 화면에만 남는다 */ }
}

export const clearDraft = (id: string) => saveDraft(id, { words: [], text: '' })
