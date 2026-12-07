import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'

interface Row {
  place: number
  display_name: string
  rating: number
  avg_rank: number
  total_score: number
  games: number
  wins: number
  is_me: boolean
}

// 전체 랭킹 (서버 043): 누적 총점·평균 순위·레이팅 세 기준의 순위를 더해 작을수록 위
export default function Leaderboard({ onClose }: { onClose: () => void }) {
  const [rows, setRows] = useState<Row[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    void supabase.rpc('leaderboard', { p_limit: 100 }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [])
  const medal = (p: number) => (p === 1 ? '🥇' : p === 2 ? '🥈' : p === 3 ? '🥉' : p)

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3 max-h-[85vh] overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="전체 랭킹">
        <div className="flex justify-between items-center">
          <h2 className="font-title text-2xl">🏅 전체 랭킹</h2>
          <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
            ✕
          </button>
        </div>
        <p className="text-xs muted">
          종합 = 누적 총점 순위 + 평균 순위 순위 + 레이팅 순위 (합이 작을수록 위). 회원이 사람 4명 이상과 함께한 게임만 반영돼요 (🤖 제외).
        </p>
        {error && <p className="text-sm text-[var(--danger)]">{error}</p>}
        {!rows ? (
          <p className="muted text-sm">불러오는 중...</p>
        ) : rows.length === 0 ? (
          <p className="muted text-sm">아직 랭킹 기록이 없어요. 4명 이상 모여 첫 게임을 해 보세요!</p>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="muted text-xs text-left">
                <th className="py-1">종합</th>
                <th>닉네임</th>
                <th className="text-right">레이팅</th>
                <th className="text-right">평균순위</th>
                <th className="text-right">총점</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.display_name} className={`border-t border-[var(--line)] ${r.is_me ? 'gold font-bold' : ''}`}>
                  <td className="py-1.5 text-lg">{medal(r.place)}</td>
                  <td>
                    {r.display_name}
                    <span className="block text-[11px] muted font-normal">
                      {r.games}게임 · {r.wins}승
                    </span>
                  </td>
                  <td className="text-right tabular-nums">{r.rating}</td>
                  <td className="text-right tabular-nums">{r.avg_rank}위</td>
                  <td className="text-right tabular-nums">{r.total_score}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
