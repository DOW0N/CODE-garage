import { useEffect, useState } from 'react'
import { COUNTRIES, withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'

type Note = { mark: '' | 'up' | 'down' | 'q'; text: string }
const MARKS: [Note['mark'], string][] = [
  ['up', '⬆ 강함'],
  ['down', '⬇ 약함'],
  ['q', '❓ 의심'],
]

// 추리 메모장: 나라마다 내 카드 단서를 자동으로 모아 보여 주고, 나만 보는 표시와 메모를 붙인다 (메모는 이 휴대폰에만 저장)
export default function Notes() {
  const { room, matches, myCards } = useRoomStore()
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
  // 카드 내용에 나라 코드가 나오면 그 나라의 단서로 모은다 (한 카드가 여러 나라에 들어갈 수 있다)
  const clues = (code: string) => myCards.filter((c) => new RegExp(`\\b${code}(?![A-Za-z])`).test(c.body))
  // 이번 대회 팀만: 살아 있는 팀 → 단서 많은 순, 탈락 팀은 아래로
  const codes = (room?.teams ?? Object.keys(COUNTRIES))
    .map((code) => ({ code, n: clues(code).length }))
    .sort((a, b) => Number(losers.has(a.code)) - Number(losers.has(b.code)) || b.n - a.n)
    .map((x) => x.code)
  // 단서·표시·메모가 있거나 이번 라운드에 경기하는 나라만 펼치고, 나머지는 접어 둔다 (32개국을 다 펼치면 너무 길다)
  const [showAll, setShowAll] = useState(false)
  const playing = new Set(matches.filter((m) => m.game_round === room?.round && !m.winner).flatMap((m) => [m.home, m.away]))
  const main = codes.filter((c) => clues(c).length > 0 || notes[c]?.mark || notes[c]?.text || playing.has(c))
  const rest = codes.filter((c) => !main.includes(c))
  const update = (code: string, patch: Partial<Note>) =>
    setNotes((n) => ({ ...n, [code]: { ...(n[code] ?? { mark: '', text: '' }), ...patch } }))

  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">📝 나라별 단서 · 메모</h2>
      <p className="muted text-xs">산 카드의 단서가 나라별로 자동으로 모입니다. 표시와 메모는 이 휴대폰에만 저장되고 아무도 볼 수 없습니다.</p>
      <ul className="space-y-1.5">
        {(showAll ? [...main, ...rest] : main).map((code) => {
          const n = notes[code] ?? { mark: '', text: '' }
          const out = losers.has(code)
          return (
            <li key={code} className={`rounded-lg bg-[var(--field)] p-2 ${out ? 'opacity-45' : ''}`}>
              <div className="flex items-center gap-2">
                <span className={`fi fi-${COUNTRIES[code].flag} rounded-sm`} aria-hidden="true" />
                <span className="font-bold text-sm flex-1">
                  {COUNTRIES[code].name}
                  {out && <span className="muted text-xs"> (탈락)</span>}
                  {clues(code).length > 0 && <span className="gold text-xs"> 🃏 {clues(code).length}</span>}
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
              {clues(code).length > 0 && (
                <ul className="mt-1.5 space-y-1">
                  {clues(code).map((c) => (
                    <li key={c.card_id} className="text-xs leading-snug flex gap-1.5">
                      <span className={`shrink-0 self-start font-bold rounded px-1 paper paper-${c.grade} !shadow-none`}>{c.grade}</span>
                      <span>{withNames(c.body)}</span>
                    </li>
                  ))}
                </ul>
              )}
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
      {rest.length > 0 && (
        <button onClick={() => setShowAll(!showAll)} className="btn btn-ghost w-full !py-1.5 text-sm" aria-expanded={showAll}>
          {showAll ? '접기 ▲' : `단서 없는 다른 나라 ${rest.length}개 보기 ▼`}
        </button>
      )}
    </section>
  )
}
