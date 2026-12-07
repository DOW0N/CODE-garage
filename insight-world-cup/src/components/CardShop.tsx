import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import confetti from 'canvas-confetti'
import { sounds } from '../lib/sound'
import { withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { CARD_PRICES, GRADES, MAX_S_PER_PLAYER, type Grade, type MyCard } from '../types/card'
import Chip from './Chip'
import ChipCounter from './ChipCounter'

// 등급별 도장 문구 (포스터의 서류 스타일)
const STAMPS: Record<Grade, string> = { S: 'TOP SECRET', A: 'CONFIDENTIAL', B: 'REPORT' }
// 등급별로 무엇을 알려 주는지 (036)
const HINTS: Record<Grade, string> = { S: '우승 후보', A: '여러 경기 승부', B: '이번 경기 힌트' }
// 등급 메달: S 금 · A 은 · B 동
const MEDALS: Record<Grade, string> = { S: '🥇', A: '🥈', B: '🥉' }

// 정보 카드: 내 칩, 등급별 구매 버튼(남은 장수, 매진), 내 카드 목록
export default function CardShop() {
  const { userId, room, players, myChips, myCards, stock, buyCard, shareCard } = useRoomStore()
  const [sharing, setSharing] = useState<string | null>(null) // 공유 창을 연 카드
  const [shareTo, setShareTo] = useState('')
  const [shared, setShared] = useState<string | null>(null)
  // 공유 상대: 다른 플레이어 + 게임마스터
  const people = room
    ? [
        ...players.filter((p) => p.user_id !== userId).map((p) => ({ id: p.user_id, name: p.nickname })),
        // 선수로 뛰는 게임마스터는 위 선수 목록에 이미 있다
        ...(room.gm_id === userId || players.some((p) => p.user_id === room.gm_id) ? [] : [{ id: room.gm_id, name: '게임마스터' }]),
      ]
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
  // (카드 칸은 card_id 로 한 번만 만들어지므로 등장 애니메이션도 한 번만 재생된다)
  const [firstCards] = useState(() => new Set(myCards.map((c) => c.card_id)))
  const isNew = (id: string) => !firstCards.has(id)

  const [reveal, setReveal] = useState<MyCard | null>(null) // S카드를 산 직후 화면 가득 공개
  const [waitingS, setWaitingS] = useState(false) // S카드를 샀고, 새 카드가 화면 데이터에 도착하기를 기다리는 중
  // 구매 직후의 갱신이 늦게 올 수 있으므로, 새 S카드가 목록에 나타나는 순간 공개한다 (렌더 중 상태 맞추기)
  const newS = waitingS ? myCards.find((c) => c.grade === 'S' && isNew(c.card_id)) : undefined // S는 1인 1장
  if (newS) {
    setWaitingS(false)
    setReveal(newS)
  }
  useEffect(() => {
    if (!reveal) return
    const gold = ['#f8dc86', '#e8b84a', '#d4a017', '#ffffff']
    setTimeout(() => confetti({ particleCount: 150, spread: 360, startVelocity: 35, colors: gold, origin: { x: 0.5, y: 0.45 } }), 700)
    setTimeout(() => confetti({ particleCount: 80, spread: 70, angle: 60, colors: gold, origin: { x: 0, y: 0.8 } }), 1000)
    setTimeout(() => confetti({ particleCount: 80, spread: 70, angle: 120, colors: gold, origin: { x: 1, y: 0.8 } }), 1000)
  }, [reveal])
  const buy = async (grade: Grade) => {
    setBusy(true)
    if (grade === 'S') setWaitingS(true)
    const err = await buyCard(grade)
    setError(err)
    if (err) setWaitingS(false)
    else sounds.card(grade)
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
              className={`paper paper-${g} p-2 text-center disabled:opacity-45 active:scale-95 transition`}
            >
              <span className={`stamp grade-${g}`}>LEVEL {g}</span>
              <div className="font-title text-lg mt-1">{g}등급</div>
              <div className="font-bold">
                <Chip size={14} /> {CARD_PRICES[g]}
              </div>
              <div className="text-xs">{HINTS[g]}</div>
              <div className="text-xs opacity-70">
                {limitReached
                  ? '1인 1장 완료'
                  : !soldOut
                    ? `남은 ${stock[g]}장`
                    : (room?.round ?? 0) < 5
                      ? '16강 때 입고'
                      : (room?.round ?? 0) < 7 && g !== 'S'
                        ? '8강 때 입고'
                        : '매진'}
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
          <li
            key={c.card_id}
            className={`paper paper-${c.grade} card-frame-${c.grade} p-3 text-sm relative ${c.grade !== 'B' ? 'shine' : ''} ${isNew(c.card_id) ? 'anim-card-in' : ''}`}
          >
            <span className={`stamp grade-${c.grade} absolute top-2 right-2`}>{STAMPS[c.grade]}</span>
            <p className={`font-bold text-xs grade-${c.grade} flex items-center gap-1.5`}>
              <span className="text-base leading-none">{MEDALS[c.grade]}</span> LEVEL {c.grade}
              {c.title.includes('퀴즈') && <span className="rounded-full bg-[#5b3bb5] text-white px-1.5 py-px text-[10px]">🧩 퀴즈</span>}
            </p>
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
      {reveal &&
        createPortal(
          <div
            role="dialog"
            aria-label="S등급 카드 공개"
            onClick={() => setReveal(null)}
            className="fixed inset-0 z-50 flex flex-col items-center justify-center gap-5 p-6 bg-black/80 overflow-hidden"
          >
            <div className="s-rays absolute w-[160vmax] h-[160vmax]" aria-hidden="true" />
            <p className="font-title text-3xl text-[#f8dc86] drop-shadow-[0_0_12px_#e8b84a] relative">🏆 TOP SECRET 입수!</p>
            <div className="paper paper-S shine anim-s-reveal relative w-full max-w-xs p-4 text-sm">
              <span className="stamp grade-S absolute top-2 right-2">{STAMPS.S}</span>
              <p className="font-bold text-xs grade-S">LEVEL S</p>
              <p className="font-title text-lg">{reveal.title}</p>
              <p className="mt-2 leading-relaxed text-base">{withNames(reveal.body)}</p>
            </div>
            <p className="text-white/70 text-sm relative">화면을 누르면 닫힙니다</p>
          </div>,
          document.body,
        )}
    </section>
  )
}
