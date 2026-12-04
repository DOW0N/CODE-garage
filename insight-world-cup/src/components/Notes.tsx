import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'

type Note = { mark: '' | 'up' | 'down' | 'q'; text: string }
const MARKS: [Note['mark'], string][] = [
  ['up', '⬆ 강함'],
  ['down', '⬇ 약함'],
  ['q', '❓ 의심'],
]

// 추리 메모장: 나라마다 나만 보는 표시와 메모. 이 휴대폰에만 저장한다
export default function Notes() {
  const { room, matches } = useRoomStore()
  const key = `iwc-notes-${room?.id}`
  const [notes, setNotes] = useState<Record<string, Note>>(() => {
    try {
      return JSON.parse(localStorage.getItem(key) ?? '{}')
    } catch {
      return {}
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(notes))
    } catch {
      // 저장이 막힌 브라우저에서는 이번 화면에만 유지
    }
  }, [key, notes])

  const losers = new Set(matches.filter((m) => m.winner).map((m) => (m.winner === m.home ? m.away : m.home)))
  const codes = Object.keys(COUNTRIES).sort((a, b) => Number(losers.has(a)) - Number(losers.has(b)))
  const update = (code: string, patch: Partial<Note>) =>
    setNotes((n) => ({ ...n, [code]: { ...(n[code] ?? { mark: '', text: '' }), ...patch } }))

  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">📝 추리 메모장</h2>
      <p className="muted text-xs">카드에서 얻은 단서를 나라별로 정리하세요. 이 휴대폰에만 저장되고 아무도 볼 수 없습니다.</p>
      <ul className="space-y-1.5">
        {codes.map((code) => {
          const n = notes[code] ?? { mark: '', text: '' }
          const out = losers.has(code)
          return (
            <li key={code} className={`rounded-lg bg-[var(--field)] p-2 ${out ? 'opacity-45' : ''}`}>
              <div className="flex items-center gap-2">
                <span className={`fi fi-${COUNTRIES[code].flag} rounded-sm`} aria-hidden="true" />
                <span className="font-bold text-sm flex-1">
                  {COUNTRIES[code].name}
                  {out && <span className="muted text-xs"> (탈락)</span>}
                </span>
                {MARKS.map(([m, label]) => (
                  <button
                    key={m}
                    onClick={() => update(code, { mark: n.mark === m ? '' : m })}
                    className={`text-xs rounded-md px-1.5 py-1 border ${n.mark === m ? 'border-[var(--gold)] gold font-bold' : 'border-[var(--line)] muted'}`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <input
                className="input !py-1.5 !text-sm mt-1.5"
                placeholder="메모 (예: 컨디션 좋음, 상위 8위 안)"
                value={n.text}
                maxLength={60}
                onChange={(e) => update(code, { text: e.target.value })}
              />
            </li>
          )
        })}
      </ul>
    </section>
  )
}
