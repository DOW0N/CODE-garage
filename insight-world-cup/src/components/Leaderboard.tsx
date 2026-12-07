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

// 시즌 이름: '2026-12' → '2026년 12월'
const seasonName = (s: string) => `${s.slice(0, 4)}년 ${Number(s.slice(5))}월`
// 이번 시즌 (한국 시간 기준 달, 서버 season_of 와 같음)
const nowSeason = () => new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 7)

// 전체 랭킹 (서버 043·047): 시즌(매달 새로) 또는 누적. 총점·평균 순위·레이팅 세 기준의 순위를 더해 작을수록 위
export default function Leaderboard({ onClose }: { onClose: () => void }) {
  const [rows, setRows] = useState<Row[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [season, pickSeason] = useState(nowSeason) // 'all' = 누적
  const setSeason = (s: string) => {
    setRows(null) // 다른 시즌을 고르면 읽는 동안 "불러오는 중"
    pickSeason(s)
  }
  const [podium, setPodium] = useState<{ season: string; place: number; display_name: string }[]>([])
  useEffect(() => {
    void supabase.rpc('season_podium').then(({ data }) => setPodium(data ?? []))
  }, [])
  useEffect(() => {
    void supabase.rpc('leaderboard', { p_limit: 100, p_season: season }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [season])
  const medal = (p: number) => (p === 1 ? '🥇' : p === 2 ? '🥈' : p === 3 ? '🥉' : p)
  const past = [...new Set(podium.map((p) => p.season))] // 최근 순

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3 max-h-[85vh] overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="전체 랭킹">
        <div className="flex justify-between items-center">
          <h2 className="font-title text-2xl">🏅 전체 랭킹</h2>
          <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
            ✕
          </button>
        </div>
        <div className="flex gap-2">
          <select className="input flex-1" value={season} onChange={(e) => setSeason(e.target.value)} aria-label="시즌">
            <option value={nowSeason()}>🔥 이번 시즌 ({seasonName(nowSeason())})</option>
            {past.map((s) => (
              <option key={s} value={s}>
                지난 시즌 {seasonName(s)}
              </option>
            ))}
            <option value="all">📚 누적 (전체 기간)</option>
          </select>
        </div>
        <p className="text-xs muted">
          매달 1일 새 시즌이 시작돼요 (레이팅 1000부터). 종합 = 총점 순위 + 평균 순위 순위 + 레이팅 순위 (합이 작을수록 위). 회원이 사람 4명 이상과
          함께한 게임만 반영돼요 (🤖 제외).
        </p>
        {season === nowSeason() && past.length > 0 && (
          // 명예의 전당: 지난 시즌 1~3위
          <div className="rounded-xl border border-[var(--gold)] p-2 space-y-1">
            <p className="text-sm font-bold gold">🏛 명예의 전당</p>
            {past.map((s) => (
              <button key={s} onClick={() => setSeason(s)} className="block w-full text-left text-xs">
                <span className="muted">{seasonName(s)}</span>{' '}
                {podium
                  .filter((p) => p.season === s)
                  .map((p) => `${medal(p.place)} ${p.display_name}`)
                  .join('  ')}
              </button>
            ))}
          </div>
        )}
        {error && <p className="text-sm text-[var(--danger)]">{error}</p>}
        {!rows ? (
          <p className="muted text-sm">불러오는 중...</p>
        ) : rows.length === 0 ? (
          <p className="muted text-sm">
            {season === nowSeason() ? '이번 시즌 기록이 아직 없어요. 🌐 공개 방에서 4명 이상 모여 첫 게임을 해 보세요!' : '이 시즌 기록이 없어요.'}
          </p>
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
