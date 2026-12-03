import { useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { CARD_PRICES, GRADES, MAX_S_PER_PLAYER, type Grade } from '../types/card'

// 카드 내용 속 국가 코드(예: BRA)를 한글 이름으로 바꾼다
const withNames = (text: string) => text.replace(/\b[A-Z]{3}\b/g, (code) => COUNTRIES[code]?.name ?? code)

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
    <section className="border rounded p-2 space-y-2">
      <div className="flex justify-between">
        <h2 className="font-bold">정보 카드</h2>
        <span className="font-bold">내 칩 {myChips}</span>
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
              className="bg-amber-600 text-white rounded p-2 text-sm disabled:opacity-40"
            >
              <div className="font-bold">{g}등급</div>
              <div>{CARD_PRICES[g]}칩</div>
              <div className="text-xs">{soldOut ? '매진' : limitReached ? '1인 1장 구매 완료' : `남은 ${stock[g]}장`}</div>
            </button>
          )
        })}
      </div>
      {!betting && <p className="text-sm text-gray-500">카드는 배팅 시간에만 살 수 있습니다.</p>}
      {error && <p className="text-red-600 text-sm">{error}</p>}

      <h3 className="font-bold text-sm">내 카드 {myCards.length}장 (나만 볼 수 있음)</h3>
      <ul className="space-y-2">
        {myCards.map((c) => (
          <li key={c.card_id} className="border rounded p-2 text-sm">
            <p className="font-bold">
              [{c.grade}] {c.title}
            </p>
            <p>{withNames(c.body)}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}
