import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'

interface Row {
  finished_at: string
  rank: number
  humans: number
  score: number
  rating_delta: number
  rating_after: number
}

// 내 전적 (서버 047): 랭킹에 반영된 게임(사람 4명 이상)의 순위·점수와 레이팅 변화 그래프
export default function MyHistory({ member, onClose }: { member: boolean; onClose: () => void }) {
  const [rows, setRows] = useState<Row[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tip, setTip] = useState<number | null>(null)
  useEffect(() => {
    void supabase.rpc('my_history', { p_limit: 30 }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows(((data ?? []) as Row[]).map((r) => ({ ...r, score: Number(r.score), rating_delta: Number(r.rating_delta), rating_after: Number(r.rating_after) })))
    })
  }, [])
  const date = (t: string) => new Date(t).toLocaleDateString('ko-KR', { month: 'numeric', day: 'numeric' })

  // 그래프: 오래된 게임 → 최근 게임 (왼쪽 → 오른쪽). 시작점 1000 포함
  const pts = rows ? [1000, ...[...rows].reverse().map((r) => r.rating_after)] : []
  const W = 300
  const H = 110
  const lo = Math.min(...pts, 1000) - 5
  const hi = Math.max(...pts, 1000) + 5
  const x = (i: number) => 8 + (i * (W - 16)) / Math.max(1, pts.length - 1)
  const y = (v: number) => 8 + ((hi - v) * (H - 16)) / Math.max(1, hi - lo)
  const chrono = rows ? [...rows].reverse() : []

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3 max-h-[85vh] overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="내 전적">
        <div className="flex justify-between items-center">
          <h2 className="font-title text-2xl">📈 내 전적</h2>
          <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
            ✕
          </button>
        </div>
        <p className="text-xs muted">
          사람 4명 이상 함께한 게임만 기록돼요 (🤖 제외).{' '}
          {!member && '가입하지 않으면 이 기기에서만 이어지고 🏅 랭킹에는 안 보여요. 👤 로그인 · 가입에서 회원이 되면 기록이 그대로 이어져요.'}
        </p>
        {error && <p className="text-sm text-[var(--danger)]">{error}</p>}
        {!rows ? (
          <p className="muted text-sm">불러오는 중...</p>
        ) : rows.length === 0 ? (
          <p className="muted text-sm">아직 기록된 게임이 없어요. 🌐 공개 방에서 사람 4명 이상 모여 한 판 해 보세요!</p>
        ) : (
          <>
            <div className="grid grid-cols-3 gap-2 text-center">
              <div>
                <p className="text-2xl font-bold tabular-nums">{rows[0].rating_after}</p>
                <p className="muted text-xs">지금 레이팅</p>
              </div>
              <div>
                <p className="text-2xl font-bold tabular-nums">{rows.length}</p>
                <p className="muted text-xs">게임 ({rows.filter((r) => r.rank === 1).length}승)</p>
              </div>
              <div>
                <p className="text-2xl font-bold tabular-nums">{(rows.reduce((n, r) => n + r.rank, 0) / rows.length).toFixed(1)}위</p>
                <p className="muted text-xs">평균 순위</p>
              </div>
            </div>
            <div>
              <p className="text-sm font-bold">레이팅 변화</p>
              <p className="muted text-xs h-4">
                {tip === null
                  ? '점을 누르면 자세히 보여요'
                  : tip === 0
                    ? '시작 1000'
                    : `${date(chrono[tip - 1].finished_at)} · ${chrono[tip - 1].rank}위 · ${chrono[tip - 1].rating_delta >= 0 ? '+' : '−'}${Math.abs(chrono[tip - 1].rating_delta)} → ${pts[tip]}`}
              </p>
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`레이팅 변화: ${pts.join(' → ')}`}>
                {/* 기준선 1000 */}
                <line x1="0" x2={W} y1={y(1000)} y2={y(1000)} stroke="var(--line)" strokeDasharray="3 3" />
                <text x={W - 2} y={y(1000) - 3} textAnchor="end" fontSize="9" fill="var(--muted)">
                  1000
                </text>
                <polyline points={pts.map((v, i) => `${x(i)},${y(v)}`).join(' ')} fill="none" stroke="var(--gold)" strokeWidth="2" strokeLinejoin="round" />
                {pts.map((v, i) => (
                  <g key={i} onPointerEnter={() => setTip(i)} onClick={() => setTip(i)} className="cursor-pointer">
                    <circle cx={x(i)} cy={y(v)} r="12" fill="transparent" />
                    <circle cx={x(i)} cy={y(v)} r={tip === i ? 5 : 4} fill="var(--gold)" stroke="var(--panel)" strokeWidth="2" />
                  </g>
                ))}
              </svg>
            </div>
            <ul className="text-sm divide-y divide-[var(--line)]">
              {rows.map((r) => (
                <li key={r.finished_at} className="flex items-center gap-2 py-1.5">
                  <span className="muted text-xs w-10 shrink-0">{date(r.finished_at)}</span>
                  <span className="font-bold w-10 shrink-0">{r.rank === 1 ? '🏆 1위' : `${r.rank}위`}</span>
                  <span className="flex-1 muted text-xs">사람 {r.humans}명 · {r.score}점</span>
                  <span className={`tabular-nums font-bold ${r.rating_delta >= 0 ? 'text-[#5ee09a]' : 'text-[var(--danger)]'}`}>
                    {r.rating_delta >= 0 ? '+' : '−'}
                    {Math.abs(r.rating_delta)}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  )
}
