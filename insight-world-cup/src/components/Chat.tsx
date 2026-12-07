import { useEffect, useRef, useState } from 'react'
import { withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { MAX_MESSAGE_LENGTH } from '../types/chat'

// 방 채팅: 전체 채팅 + 귓속말
export default function Chat() {
  const { userId, room, players, messages, sendMessage } = useRoomStore()
  const [body, setBody] = useState('')
  const [toId, setToId] = useState('') // '' = 전체
  const [error, setError] = useState<string | null>(null)
  const bottom = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'nearest' })
  }, [messages.length])

  if (!room) return null
  // 귓속말 상대: 게임마스터 + 다른 플레이어 (나는 빼고)
  // 게임마스터가 선수로 뛰면 선수 닉네임으로 한 번만 넣는다 (두 번 넣으면 목록이 겹친다)
  const gmPlays = players.some((p) => p.user_id === room.gm_id)
  const people = [...(gmPlays ? [] : [{ id: room.gm_id, name: '게임마스터' }]), ...players.map((p) => ({ id: p.user_id, name: p.nickname }))]
  const nameOf = (id: string) => people.find((p) => p.id === id)?.name ?? '(나간 사람)'

  const send = async () => {
    const err = await sendMessage(body, toId || null)
    setError(err)
    if (!err) setBody('')
  }

  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">💬 라커룸 채팅</h2>

      <div className="h-56 overflow-y-auto space-y-1 text-sm rounded-xl bg-[var(--field)] p-2">
        {messages.map((m) => {
          const whisper = m.to_id !== null
          const mine = m.sender_id === userId
          return (
            <p key={m.id} className={whisper ? 'text-[var(--whisper)]' : ''}>
              <span className="font-bold">
                {whisper && (mine ? `[귓속말 → ${nameOf(m.to_id!)}] ` : '[귓속말] ')}
                {m.sender_name}
                {mine && ' (나)'}:
              </span>{' '}
              {m.card_grade ? (
                // 공유된 카드: 서버가 보증한 진짜 정보
                <span className={`paper paper-${m.card_grade} block mt-1 p-2 text-xs`}>
                  <span className={`font-bold grade-${m.card_grade}`}>
                    🔏 인증된 카드 · LEVEL {m.card_grade} · {m.card_title}
                  </span>
                  <span className="block mt-0.5 text-sm">{withNames(m.body)}</span>
                </span>
              ) : (
                m.body
              )}
            </p>
          )
        })}
        <div ref={bottom} />
      </div>

      <select className="input" value={toId} onChange={(e) => setToId(e.target.value)}>
        <option value="">전체에게</option>
        {people
          .filter((p) => p.id !== userId)
          .map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}에게 귓속말
            </option>
          ))}
      </select>

      {/* 빠른 반응: 누르면 지금 고른 상대(전체 또는 귓속말)에게 바로 보낸다 */}
      <div className="flex gap-1.5 justify-between">
        {['👍', '😱', '🔥', '😂', '👏', '🤫'].map((e) => (
          <button
            key={e}
            onClick={async () => setError(await sendMessage(e, toId || null))}
            className="flex-1 rounded-lg bg-[var(--field)] border border-[var(--line)] py-1 text-lg active:scale-90 transition"
            aria-label={`${e} 보내기`}
          >
            {e}
          </button>
        ))}
      </div>

      <div className="flex gap-2">
        <input
          className="input flex-1 min-w-0"
          placeholder="메시지 입력"
          maxLength={MAX_MESSAGE_LENGTH}
          value={body}
          onChange={(e) => setBody(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && !e.nativeEvent.isComposing && send()}
        />
        <button onClick={send} className="btn btn-gold">
          보내기
        </button>
      </div>
      <p className="text-xs muted text-right">
        {body.length}/{MAX_MESSAGE_LENGTH}
      </p>

      {error && <p className="text-[var(--danger)] text-sm">{error}</p>}
    </section>
  )
}
