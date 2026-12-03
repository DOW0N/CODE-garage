import { useState } from 'react'
import { withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { CARD_PRICES, GRADES, MAX_S_PER_PLAYER, type Grade } from '../types/card'
import Chip from './Chip'

// 등급별 도장 문구 (포스터의 서류 스타일)
const STAMPS: Record<Grade, string> = { S: 'TOP SECRET', A: 'CONFIDENTIAL', B: 'REPORT' }

// 정보 카드: 내 칩, 등급별 구매 버튼(남은 장수, 매진), 내 카드 목록
export default function CardShop() {
  const { room, myChips, myCards, stock, buyCard } = useRoomStore()
  const betting = room?.stage === 'pre' || room?.stage === 'half' // 카드는 배팅 시간에만 살 수 있다
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const buy = async (grade: Grade) => {
    setBusy(true)
    setError(await buyCard(grade))
    setBusy(false)
  }

  return (
    <section className="panel space-y-3">
      <div className="flex justify-between items-center">
        <h2 className="font-title text-xl">🔍 정보 카드</h2>
        <span className="font-bold text-lg gold">
          <Chip size={18} /> {myChips}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2">
        {GRADES.map((g) => {
          const soldOut = stock[g] === 0
          const limitReached = g === 'S' && myCards.filter((c) => c.grade === 'S').length >= MAX_S_PER_PLAYER
          return (
            <button
              key={g}
              disabled={busy || !betting || soldOut || limitReached || myChips < CARD_PRICES[g]}
              onClick={() => buy(g)}
              className="paper p-2 text-center disabled:opacity-45 active:scale-95 transition"
            >
              <span className={`stamp grade-${g}`}>LEVEL {g}</span>
              <div className="font-title text-lg mt-1">{g}등급</div>
              <div className="font-bold">
                <Chip size={14} /> {CARD_PRICES[g]}
              </div>
              <div className="text-xs opacity-70">
                {soldOut ? '매진' : limitReached ? '1인 1장 완료' : `남은 ${stock[g]}장`}
              </div>
            </button>
          )
        })}
      </div>
      {!betting && <p className="muted text-sm">카드는 배팅 시간에만 살 수 있습니다.</p>}
      {error && <p className="text-[var(--danger)] text-sm">{error}</p>}

      <h3 className="font-bold text-sm muted">내 카드 {myCards.length}장 · 나만 볼 수 있음</h3>
      <ul className="space-y-2">
        {myCards.map((c) => (
          <li key={c.card_id} className="paper p-3 text-sm relative">
            <span className={`stamp grade-${c.grade} absolute top-2 right-2`}>{STAMPS[c.grade]}</span>
            <p className={`font-bold text-xs grade-${c.grade}`}>LEVEL {c.grade}</p>
            <p className="font-title text-base">{c.title}</p>
            <p className="mt-1 leading-relaxed">{withNames(c.body)}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}
