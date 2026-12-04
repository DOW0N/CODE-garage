import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'

type Row = { rnk: number; code: string; power: number; cond: number; news: string | null; strength: number; alive: boolean }

// 게임마스터 전용: 숨겨진 실제 전력 순위표 (서버가 게임마스터에게만 보내 준다)
export default function GmIntel() {
  const room = useRoomStore((s) => s.room)
  const [rows, setRows] = useState<Row[]>([])
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!room) return
    supabase.rpc('gm_strength', { p_room: room.id }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [room?.id, room?.round, room?.stage]) // eslint-disable-line react-hooks/exhaustive-deps

  const favorite = rows.find((r) => r.alive)
  return (
    <section className="cctv text-xs" aria-label="실제 전력 순위표">
      <p className="font-bold border-b border-[#16301f] pb-1.5">▣ STRENGTH MONITOR · 실제 전력 순위</p>
      <div className="mt-2">
        <p className="cctv-dim mb-1">// 실제 전력 = 기본 + 컨디션 + 팀 소식</p>
        {favorite && <p className="cctv-amber font-bold mb-1">▶ 현재 우승 후보 (남은 팀 중 1위): {COUNTRIES[favorite.code].name}</p>}
        {error && <p className="cctv-red">!! {error}</p>}
        <table className="w-full">
          <thead className="cctv-dim">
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
              <tr key={r.code} className={r.alive ? '' : 'cctv-dim line-through'}>
                <td>{r.rnk}</td>
                <td className="whitespace-nowrap">
                  <span className={`fi fi-${COUNTRIES[r.code].flag} rounded-sm mr-1`} aria-hidden="true" />
                  {COUNTRIES[r.code].name}
                </td>
                <td className="text-center font-bold">{r.strength}</td>
                <td className={`text-center ${r.alive && r.cond > 0 ? '' : r.alive && r.cond < 0 ? 'cctv-red' : ''}`}>
                  {r.cond > 0 ? `+${r.cond}` : r.cond}
                </td>
                <td className={r.alive && r.news ? 'cctv-amber' : ''}>{r.news ?? ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
