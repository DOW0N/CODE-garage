import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'

interface Row {
  code: string
  players: number
  humans: number
  created_at: string
  mins?: number
}

// 모집 중인 공개 방 (서버 047). 10초마다 새로 읽고, 누르면 그 방에 바로 참가한다
export default function PublicRooms({ busy, onJoin }: { busy: boolean; onJoin: (code: string) => void }) {
  const [rows, setRows] = useState<Row[] | null>(null)
  useEffect(() => {
    // 몇 분 전에 만든 방인지는 읽어 온 순간 계산해 둔다
    const load = () =>
      void supabase.rpc('public_rooms').then(({ data }) =>
        setRows(((data ?? []) as Row[]).map((r) => ({ ...r, mins: Math.max(0, Math.round((Date.now() - new Date(r.created_at).getTime()) / 60000)) }))),
      )
    load()
    const t = setInterval(load, 10000)
    return () => clearInterval(t)
  }, [])
  const ago = (m = 0) => (m < 1 ? '방금' : `${m}분 전`)

  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">🌐 모집 중인 방</h2>
      {!rows ? (
        <p className="muted text-sm">불러오는 중...</p>
      ) : rows.length === 0 ? (
        <p className="muted text-sm">지금 모집 중인 공개 방이 없어요. 방을 만들고 대기실에서 "🌐 공개 방으로 올리기"를 눌러 보세요.</p>
      ) : (
        <ul className="space-y-1.5">
          {rows.map((r) => (
            <li key={r.code} className="flex items-center gap-2 rounded-xl border border-[var(--line)] bg-[var(--field)] px-3 py-2">
              <div className="flex-1 min-w-0">
                <p className="font-bold tabular-nums tracking-widest">{r.code}</p>
                <p className="text-xs muted">
                  👤 선수 {r.players}/10{r.humans > 0 && ` (사람 ${r.humans}명)`} · {ago(r.mins)}
                </p>
              </div>
              <button disabled={busy} onClick={() => onJoin(r.code)} className="btn btn-gold !py-1.5 !px-3 text-sm shrink-0">
                참가
              </button>
            </li>
          ))}
        </ul>
      )}
      <p className="text-xs muted">사람이 4명 이상 모인 게임만 🏅 랭킹에 올라가요.</p>
    </section>
  )
}
