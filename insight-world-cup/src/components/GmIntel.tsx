import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'

type Row = { rnk: number; code: string; power: number; cond: number; news: string | null; strength: number; alive: boolean }

// 게임마스터 전용: 숨겨진 실제 전력 순위표 (서버가 게임마스터에게만 보내 준다)
export default function GmIntel() {
  const room = useRoomStore((s) => s.room)
  const [open, setOpen] = useState(false)
  const [rows, setRows] = useState<Row[]>([])
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open || !room) return
    supabase.rpc('gm_strength', { p_room: room.id }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [open, room?.id, room?.round, room?.stage]) // eslint-disable-line react-hooks/exhaustive-deps

  const favorite = rows.find((r) => r.alive)
  return (
    <div>
      <button onClick={() => setOpen(!open)} className="btn btn-ghost text-sm w-full">
        {open ? '🔒 전력 순위표 닫기' : '🔒 전력 순위표 보기 (게임마스터만)'}
      </button>
      {open && (
        <div className="mt-2 text-xs">
          <p className="muted mb-1">플레이어에게 보여 주지 마세요. 실제 전력 = 기본 + 컨디션 + 팀 소식</p>
          {favorite && (
            <p className="font-bold gold mb-1">
              🏆 현재 우승 후보 (남은 팀 중 전력 1위): {COUNTRIES[favorite.code].name}
            </p>
          )}
          {error && <p className="text-[var(--danger)]">{error}</p>}
          <table className="w-full">
            <thead className="muted">
              <tr>
                <th className="text-left">순위</th>
                <th className="text-left">국가</th>
                <th>전력</th>
                <th>컨디션</th>
                <th className="text-left">팀 소식</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.code} className={r.alive ? '' : 'opacity-40 line-through'}>
                  <td>{r.rnk}</td>
                  <td className="whitespace-nowrap">
                    <span className={`fi fi-${COUNTRIES[r.code].flag} rounded-sm mr-1`} aria-hidden="true" />
                    {COUNTRIES[r.code].name}
                  </td>
                  <td className="text-center font-bold">{r.strength}</td>
                  <td className="text-center">{r.cond > 0 ? `+${r.cond}` : r.cond}</td>
                  <td>{r.news ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
