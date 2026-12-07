import { useState } from 'react'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'

// 마스터 코드로 연 상황실: 아무 선수(나 포함)에게 칩 주기. 이 방은 랭킹에서 빠진다 (서버 046)
export default function GmChips() {
  const { room, players } = useRoomStore()
  const [to, setTo] = useState('')
  const [amount, setAmount] = useState(10)
  const [msg, setMsg] = useState<string | null>(null)
  if (!room) return null
  const give = async () => {
    const { error } = await supabase.rpc('dev_give_chips', { p_room: room.id, p_user: to, p_amount: amount })
    const name = players.find((p) => p.user_id === to)?.nickname
    setMsg(error ? error.message : `${name}에게 ${amount}칩을 줬습니다.`)
    if (!error) void useRoomStore.getState().reload()
  }
  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">💰 칩 주기</h2>
      <p className="text-xs muted">마스터 코드로 연 상황실 전용. 칩을 주거나 상황실을 연 방은 전체 랭킹에 반영되지 않아요.</p>
      <select className="input" value={to} onChange={(e) => setTo(e.target.value)} aria-label="받을 선수">
        <option value="">받을 선수 고르기</option>
        {players.map((p) => (
          <option key={p.user_id} value={p.user_id}>
            {p.nickname}
          </option>
        ))}
      </select>
      <div className="grid grid-cols-4 gap-1.5">
        {[5, 10, 50, 100].map((n) => (
          <button key={n} onClick={() => setAmount(n)} className={`btn ${amount === n ? 'btn-gold' : 'btn-ghost'} !py-1.5 !px-0 text-sm`}>
            +{n}
          </button>
        ))}
      </div>
      <div className="flex gap-2">
        <input
          className="input flex-1 min-w-0"
          type="number"
          min={1}
          max={500}
          value={amount}
          onChange={(e) => setAmount(Number(e.target.value))}
          aria-label="칩 수 (1~500)"
        />
        <button disabled={!to || !(amount >= 1 && amount <= 500)} onClick={give} className="btn btn-gold shrink-0">
          칩 주기
        </button>
      </div>
      {msg && <p className="text-sm gold">{msg}</p>}
    </section>
  )
}
