import { useRef, useState } from 'react'
import { sounds } from '../lib/sound'
import { withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { CARD_PRICES, GRADES, MAX_S_PER_PLAYER, type Grade } from '../types/card'
import Chip from './Chip'
import ChipCounter from './ChipCounter'

// 등급별 도장 문구 (포스터의 서류 스타일)
const STAMPS: Record<Grade, string> = { S: 'TOP SECRET', A: 'CONFIDENTIAL', B: 'REPORT' }

// 정보 카드: 내 칩, 등급별 구매 버튼(남은 장수, 매진), 내 카드 목록
export default function CardShop() {
  const { userId, room, players, myChips, myCards, stock, buyCard, shareCard } = useRoomStore()
  const [sharing, setSharing] = useState<string | null>(null) // 공유 창을 연 카드
  const [shareTo, setShareTo] = useState('')
  const [shared, setShared] = useState<string | null>(null)
  // 공유 상대: 다른 플레이어 + 게임마스터
  const people = room
    ? [...players.filter((p) => p.user_id !== userId).map((p) => ({ id: p.user_id, name: p.nickname })), { id: room.gm_id, name: '게임마스터' }]
    : []
  const share = async (cardId: string) => {
    const err = await shareCard(cardId, shareTo)
    setError(err)
    if (!err) {
      setShared(`${people.find((p) => p.id === shareTo)?.name}에게 보냈습니다.`)
      setSharing(null)
      setShareTo('')
    }
  }
  const betting = room?.stage === 'pre' || room?.stage === 'half' // 카드는 배팅 시간에만 살 수 있다
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  // 처음 화면을 열 때 이미 있던 카드는 그대로, 새로 산 카드만 뒤집히며 등장한다
  const seenCards = useRef(new Set(myCards.map((c) => c.card_id)))
  const isNew = (id: string) => {
    if (seenCards.current.has(id)) return false
    setTimeout(() => seenCards.current.add(id), 1200)
    return true
  }

  const buy = async (grade: Grade) => {
    setBusy(true)
    const err = await buyCard(grade)
    setError(err)
    if (!err) sounds.card()
    setBusy(false)
  }

  return (
    <section className="panel space-y-3">
      <div className="flex justify-between items-center">
        <h2 className="font-title text-xl">🔍 정보 카드</h2>
        <span className="text-lg">
          <ChipCounter value={myChips} />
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
      {shared && <p className="gold text-sm">🔏 {shared}</p>}

      <h3 className="font-bold text-sm muted">내 카드 {myCards.length}장 · 나만 볼 수 있음</h3>
      <ul className="space-y-2">
        {myCards.map((c) => (
          <li key={c.card_id} className={`paper p-3 text-sm relative ${isNew(c.card_id) ? 'anim-card-in' : ''}`}>
            <span className={`stamp grade-${c.grade} absolute top-2 right-2`}>{STAMPS[c.grade]}</span>
            <p className={`font-bold text-xs grade-${c.grade}`}>LEVEL {c.grade}</p>
            <p className="font-title text-base">{c.title}</p>
            <p className="mt-1 leading-relaxed">{withNames(c.body)}</p>
            {sharing === c.card_id ? (
              <div className="flex gap-1.5 mt-2">
                <select
                  className="flex-1 min-w-0 rounded-md border border-[#3a2e1c]/30 bg-white/60 px-2 py-1.5"
                  value={shareTo}
                  onChange={(e) => setShareTo(e.target.value)}
                >
                  <option value="">누구에게 보낼까요?</option>
                  {people.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
                <button disabled={!shareTo} onClick={() => share(c.card_id)} className="btn btn-gold !py-1.5 !px-3 text-sm">
                  보내기
                </button>
                <button onClick={() => setSharing(null)} className="text-xs underline opacity-70">
                  취소
                </button>
              </div>
            ) : (
              <button
                onClick={() => {
                  setSharing(c.card_id)
                  setShared(null)
                }}
                className="mt-2 text-xs font-bold underline opacity-80"
              >
                🔏 이 카드 인증 공유하기 (귓속말)
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
