import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'
import { withNames } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { chip } from '../types/bet'
import { roundOffset } from '../types/match'

// 카드 문장에서 맞았는지 확인할 수 있는 예상만 뽑는다. 결과: true 맞음 · false 틀림 · null 확인 불가
// shortcut: 정해진 세 문장(승리 예상·우승 후보 1순위·결승 예상 대진)만 채점, 다른 카드는 "확인 불가"로 둔다
function judge(body: string, winners: Map<string, string>, champion?: string, finalists?: string[]): boolean | null {
  const m = body.match(/([A-Z]{3}) vs ([A-Z]{3}) → ([A-Z]{3}) 승리 예상/)
  if (m) {
    const w = winners.get([m[1], m[2]].sort().join('-'))
    return w ? w === m[3] : null // 두 팀이 실제로 만나지 않았으면 확인 불가
  }
  const c = body.match(/우승 후보 1순위: ([A-Z]{3})/)
  if (c) return champion ? c[1] === champion : null
  const f = body.match(/결승 예상 대진: ([A-Z]{3}) vs ([A-Z]{3})/)
  if (f) return finalists ? [f[1], f[2]].every((x) => finalists.includes(x)) : null
  return null
}

// 대회 결과 리포트 (플레이어): 배팅 적중률, 카드 예상 채점, 라운드별 칩 증감 막대
export default function ResultReport() {
  const { room, matches, myBets, myCards, myPenalties } = useRoomStore()
  const [tip, setTip] = useState<number | null>(null)
  // 랭킹 반영 결과 (서버 043): 사람 4명 이상 게임만. 익명이면 가입 안내
  const [ranked, setRanked] = useState<{ rating_delta: number; member: boolean } | null>(null)
  const roomId = room?.id
  useEffect(() => {
    if (!roomId) return
    void Promise.all([supabase.rpc('my_game_result', { p_room: roomId }), supabase.auth.getUser()]).then(([{ data }, { data: u }]) => {
      const r = data?.[0] as { rating_delta: number } | undefined
      setRanked(r ? { rating_delta: Number(r.rating_delta), member: !u.user?.is_anonymous } : null)
    })
  }, [roomId])
  if (!room) return null
  const settled = myBets.filter((b) => b.payout !== null)
  const hits = settled.filter((b) => (b.payout ?? 0) > 0).length
  const staked = chip(settled.reduce((n, b) => n + b.chips, 0))
  const won = chip(settled.reduce((n, b) => n + (b.payout ?? 0), 0))

  const winners = new Map(matches.filter((m) => m.winner).map((m) => [[m.home, m.away].sort().join('-'), m.winner!]))
  const fin = matches.find((m) => m.stage === 'F' && m.winner)
  const graded = myCards.map((c) => ({ c, ok: judge(c.body, winners, fin?.winner ?? undefined, fin ? [fin.home, fin.away] : undefined) }))
  const checked = graded.filter((g) => g.ok !== null)
  const right = checked.filter((g) => g.ok).length

  // 라운드별 칩 증감 = 받은 칩 − 건 칩 − 패널티
  const off = roundOffset(room)
  const rounds = [...new Set(matches.map((m) => m.game_round))].sort((a, b) => a - b)
  const betNet = rounds.map((r) => chip(settled.filter((b) => b.game_round === r).reduce((n, b) => n + (b.payout ?? 0) - b.chips, 0)))
  const penOf = rounds.map((r) => chip(myPenalties.filter((p) => p.game_round === r).reduce((n, p) => n + Math.abs(p.amount), 0)))
  const net = rounds.map((_, i) => chip(betNet[i] - penOf[i]))
  const penTotal = chip(penOf.reduce((n, v) => n + v, 0))
  // 감점 이유별 합계 (예: 배팅 불참 (전반 전) ×9 −9). 서버 reason 글을 그대로 쓴다
  const penBy = new Map<string, { n: number; sum: number }>()
  for (const p of myPenalties) {
    const k = penBy.get(p.reason) ?? { n: 0, sum: 0 }
    penBy.set(p.reason, { n: k.n + 1, sum: chip(k.sum + Math.abs(p.amount)) })
  }
  const sign = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v)}`
  const max = Math.max(1, ...net.map(Math.abs))
  const W = 300
  const H = 120
  const mid = H / 2
  const step = W / Math.max(1, net.length)
  const bw = Math.min(18, step * 0.55)

  return (
    <section className="rounded-xl bg-[var(--field)] p-3 space-y-3" aria-label="내 결과 리포트">
      <h3 className="font-bold">📊 내 결과 리포트</h3>
      {ranked && (
        <p className="text-sm rounded-lg border border-[var(--gold)] p-1.5">
          🏅 랭킹 반영: 레이팅 {ranked.rating_delta >= 0 ? '+' : ''}
          {ranked.rating_delta}
          {!ranked.member && <span className="muted"> · 처음 화면에서 가입하면 이 기록이 랭킹에 올라가요</span>}
        </p>
      )}
      <div className="grid grid-cols-3 gap-2 text-center">
        <div>
          <p className="text-2xl font-bold tabular-nums">{settled.length ? Math.round((hits / settled.length) * 100) : 0}%</p>
          <p className="muted text-xs">배팅 적중 ({hits}/{settled.length})</p>
        </div>
        <div>
          <p className={`text-2xl font-bold tabular-nums ${won - staked >= 0 ? 'text-[#5ee09a]' : 'text-[var(--danger)]'}`}>
            {won - staked >= 0 ? '+' : ''}
            {chip(won - staked)}
          </p>
          <p className="muted text-xs">배팅 손익 ({staked}→{won})</p>
        </div>
        <div>
          <p className="text-2xl font-bold tabular-nums">{checked.length ? `${right}/${checked.length}` : '-'}</p>
          <p className="muted text-xs">{checked.length ? '카드 예상 적중' : '채점할 카드 없음'}</p>
        </div>
      </div>

      {net.length > 0 && (
        <div>
          <p className="text-sm font-bold">라운드별 칩 증감</p>
          {/* 막대는 배팅 손익에 감점까지 더한 값이라, 위의 "배팅 손익"과 다를 수 있음을 알린다 */}
          {penTotal > 0 && <p className="muted text-xs">막대 = 배팅 손익 − 감점 (배팅 불참·예측 미제출·예측 변경, 합계 −{penTotal}칩)</p>}
          <p className="muted text-xs h-4">
            {tip !== null
              ? `${rounds[tip] - off}라운드: ${sign(net[tip])}칩${penOf[tip] > 0 ? ` (배팅 ${sign(betNet[tip])} · 감점 −${penOf[tip]})` : ''}`
              : '막대를 누르면 자세히 보여요'}
          </p>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full"
            role="img"
            aria-label={`라운드별 칩 증감: ${net.map((v, i) => `${rounds[i] - off}라운드 ${v}`).join(', ')}`}
          >
            <line x1="0" x2={W} y1={mid} y2={mid} stroke="var(--line)" strokeWidth="1" />
            {net.map((v, i) => {
              const h = Math.max(2, (Math.abs(v) / max) * (mid - 6))
              const x = i * step + (step - bw) / 2
              // 끝만 둥글게: 기준선 쪽은 평평하게 그리도록 path 사용
              const r = Math.min(4, h, bw / 2)
              const d =
                v >= 0
                  ? `M${x},${mid} V${mid - h + r} Q${x},${mid - h} ${x + r},${mid - h} H${x + bw - r} Q${x + bw},${mid - h} ${x + bw},${mid - h + r} V${mid} Z`
                  : `M${x},${mid} V${mid + h - r} Q${x},${mid + h} ${x + r},${mid + h} H${x + bw - r} Q${x + bw},${mid + h} ${x + bw},${mid + h - r} V${mid} Z`
              return (
                <g key={i} onPointerEnter={() => setTip(i)} onClick={() => setTip(i)} className="cursor-pointer">
                  <rect x={i * step} y="0" width={step} height={H} fill="transparent" />
                  <path d={d} fill={v === 0 ? 'var(--line)' : v > 0 ? '#5ee09a' : 'var(--danger)'} opacity={tip === null || tip === i ? 1 : 0.45} />
                  <title>{`${rounds[i] - off}라운드 ${v >= 0 ? '+' : ''}${v}칩`}</title>
                </g>
              )
            })}
          </svg>
          <div className="flex text-[10px] muted">
            {net.map((_, i) => (
              <span key={i} className="flex-1 text-center">
                {rounds[i] - off}
              </span>
            ))}
          </div>
          {/* 막대를 누르지 않아도 감점이 있었던 라운드와 이유가 보이게 */}
          {penTotal > 0 && (
            <>
              <div className="flex text-[10px] text-[var(--danger)] tabular-nums" aria-hidden="true">
                {penOf.map((v, i) => (
                  <span key={i} className="flex-1 text-center">
                    {v > 0 ? `−${v}` : ''}
                  </span>
                ))}
              </div>
              <ul className="mt-1 text-xs space-y-0.5">
                {[...penBy].map(([reason, { n, sum }]) => (
                  <li key={reason} className="flex justify-between">
                    <span className="muted">
                      ⚠️ {reason}
                      {n > 1 ? ` ×${n}` : ''}
                    </span>
                    <span className="text-[var(--danger)] tabular-nums">−{sum}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}

      {checked.length > 0 && (
        <details>
          <summary className="text-sm font-bold cursor-pointer">🃏 카드 예상 채점 ({right}/{checked.length})</summary>
          <ul className="mt-1 space-y-1 text-xs">
            {checked.map(({ c, ok }, i) => (
              <li key={i} className="flex gap-1.5">
                <span>{ok ? '✅' : '❌'}</span>
                <span>{withNames(c.body)}</span>
              </li>
            ))}
          </ul>
          <p className="muted text-[11px] mt-1">승부 예상·우승 후보·결승 대진 카드만 채점합니다.</p>
        </details>
      )}
    </section>
  )
}
