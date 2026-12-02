import 'flag-icons/css/flag-icons.min.css'
import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { MAX_BET_PER_WINDOW, chip, settledChips, type Bet } from '../types/bet'
import { LAST_ROUND, STAGE_NAMES, type Match } from '../types/match'

function Team({ code, bold }: { code: string; bold: boolean }) {
  const c = COUNTRIES[code]
  return (
    <span className={`flex items-center gap-1 ${bold ? 'font-bold text-blue-600' : ''}`}>
      <span className={`fi fi-${c.flag}`} aria-hidden="true" />
      {c.name}
    </span>
  )
}

// onBet 이 있으면 배팅 버튼을 보여준다 (배팅 시간의 이번 라운드 경기, 플레이어만)
function MatchRow({ m, onBet }: { m: Match; onBet?: (pick: string) => void }) {
  // 최종 배당이 나오면 최종, 아니면 하프타임 배당. 전반 전에는 비공개
  const final = m.final_home_odds !== null
  const odds = final
    ? { home: m.final_home_odds, away: m.final_away_odds }
    : m.half_home_odds !== null
      ? { home: m.half_home_odds, away: m.half_away_odds }
      : null
  // 같은 팀·같은 배팅 기회·같은 배당에 여러 번 누른 배팅은 합쳐서 보여준다 (예: 브라질 3칩)
  const matchBets = useRoomStore((s) => s.myBets).filter((b) => b.stage === m.stage && b.slot === m.slot)
  const myBets: Bet[] = []
  for (const b of matchBets) {
    const same = myBets.find((x) => x.pick === b.pick && x.bet_window === b.bet_window)
    if (!same) myBets.push({ ...b })
    else same.chips += b.chips
  }
  const settled = matchBets.length > 0 && matchBets[0].payout !== null
  const done = m.ft_home !== null
  const score = done ? `${m.ft_home} : ${m.ft_away}` : m.h1_home !== null ? `${m.h1_home} : ${m.h1_away}` : 'vs'
  return (
    <li className="border rounded p-2">
      <div className="text-xs text-gray-500">
        {STAGE_NAMES[m.stage]} {m.stage === 'R32' || m.stage === 'R16' || m.stage === 'QF' || m.stage === 'SF' ? `${m.slot}경기` : ''}
      </div>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
        <Team code={m.home} bold={m.winner === m.home} />
        <span className="font-bold text-center">{score}</span>
        <span className="justify-self-end">
          <Team code={m.away} bold={m.winner === m.away} />
        </span>
      </div>
      <div className="flex justify-between text-sm font-bold text-amber-700">
        {odds ? (
          <>
            <span>{Number(odds.home)}배</span>
            <span>{final ? '최종 배당' : '하프타임 배당'}</span>
            <span>{Number(odds.away)}배</span>
          </>
        ) : (
          <span className="w-full text-center text-gray-500 font-normal">배당 비공개 (하프타임에 공개)</span>
        )}
      </div>
      <div className="text-xs text-gray-500 text-center">
        {done
          ? `전반 ${m.h1_home} : ${m.h1_away}${m.late_goal ? ' · 후반 추가시간 결승골!' : ''}`
          : m.h1_home !== null
            ? '전반 종료'
            : ''}
      </div>
      {onBet && (
        <div className="grid grid-cols-2 gap-2 mt-1">
          {[m.home, m.away].map((code) => (
            <button key={code} onClick={() => onBet(code)} className="bg-green-600 text-white rounded py-1 text-sm">
              {COUNTRIES[code].name}에 1칩 걸기
            </button>
          ))}
        </div>
      )}
      {myBets.length > 0 && (
        <p className="text-xs mt-1">
          내 배팅:{' '}
          {myBets
            .map(
              (b) =>
                `${COUNTRIES[b.pick].name} ${b.chips}칩(${b.bet_window === 'pre' ? '전반 전' : '하프타임'})`,
            )
            .join(' · ')}
          {settled && (
            <span className="font-bold">
              {' '}
              → 받은 칩 {settledChips(matchBets)} (건 칩 {matchBets.reduce((n, b) => n + b.chips, 0)})
            </span>
          )}
        </p>
      )}
    </li>
  )
}

const TIER_NAMES: Record<number, string> = { 1: '둘 다 적중', 2: '우승국만 적중', 3: '3위만 적중', 4: '적중 없음' }

// 경기 화면: 라운드, 배팅 남은 시간, 이번 라운드 경기, 지난 결과, 대회가 끝나면 최종 순위
export default function MatchBoard() {
  const { userId, room, matches, myBets, myPenalties, ranking, placeBet, advance } = useRoomStore()
  const [now, setNow] = useState(Date.now())
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [])

  const left = room?.deadline ? Math.max(0, Math.ceil((Date.parse(room.deadline) - now) / 1000)) : 0
  const timed = room?.stage === 'pre' || room?.stage === 'half' || room?.stage === 'result'

  // 시간이 끝나면 아무 휴대폰이나 서버에 "진행"을 요청한다. 서버가 시계를 확인하고 한 번만 진행한다.
  useEffect(() => {
    if (timed && left === 0 && now % 3000 < 1000) advance()
  }, [timed, left, now, advance])

  if (!room) return null
  const isGm = room.gm_id === userId
  const current = matches.filter((m) => m.game_round === room.round)
  const past = matches.filter((m) => room.stage === 'done' || m.game_round < room.round).reverse()
  const betting = (room.stage === 'pre' || room.stage === 'half') && !isGm && left > 0
  const roundBets = myBets.filter((b) => b.game_round === room.round)
  const usedNow = roundBets.filter((b) => b.bet_window === room.stage).reduce((n, b) => n + b.chips, 0)
  const staked = roundBets.reduce((n, b) => n + b.chips, 0)
  const won = matches
    .filter((m) => m.game_round === room.round)
    .reduce((n, m) => chip(n + settledChips(roundBets.filter((b) => b.stage === m.stage && b.slot === m.slot))), 0)
  const bet = async (m: Match, pick: string) => setError(await placeBet(m, pick, 1))
  const roundPenalties = myPenalties.filter((p) => p.game_round === room.round)
  const final = matches.find((m) => m.stage === 'F' && m.winner)
  const third = matches.find((m) => m.stage === '3P' && m.winner)

  return (
    <section className="border rounded p-2 space-y-2">
      {room.stage === 'done' ? (
        <div className="space-y-1">
          <h2 className="text-xl font-bold">대회 종료</h2>
          {final && <p className="text-lg font-bold">🏆 우승: {COUNTRIES[final.winner!].name}</p>}
          {third && <p className="font-bold">🥉 3위: {COUNTRIES[third.winner!].name}</p>}
          {!isGm && roundBets.length > 0 && (
            <p className="font-bold">
              결승 배팅: 건 칩 {staked} → 받은 칩 {won} ({won - staked >= 0 ? '+' : ''}
              {chip(won - staked)})
            </p>
          )}
          <h3 className="font-bold pt-2">최종 순위</h3>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-gray-500">
                <th>순위</th>
                <th>닉네임</th>
                <th>예측 (🏆 · 🥉)</th>
                <th className="text-right">칩</th>
              </tr>
            </thead>
            <tbody>
              {ranking.map((r) => (
                <tr key={r.nickname} className={r.rank === 1 ? 'font-bold text-amber-700' : ''}>
                  <td>{r.rank === 1 ? '👑 1' : r.rank}</td>
                  <td>{r.nickname}</td>
                  <td>
                    {r.champion ? `${COUNTRIES[r.champion].name} · ${COUNTRIES[r.third!].name}` : '예측 없음'}
                    <span className="block text-xs text-gray-500">
                      {TIER_NAMES[r.tier]}
                      {r.early_hits > 0 && ' · 일찍 적중 ⭐'}
                      {r.bonus > 0 && ` · 보너스 +${r.bonus}`}
                    </span>
                  </td>
                  <td className="text-right">{r.chips}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className="flex justify-between items-baseline">
            <h2 className="text-xl font-bold">
              {room.round}라운드 · {current[0] && STAGE_NAMES[current[0].stage]}
            </h2>
            <span className="text-2xl font-bold tabular-nums">
              {Math.floor(left / 60)}:{String(left % 60).padStart(2, '0')}
            </span>
          </div>
          <p className="text-sm">
            {room.stage === 'pre'
              ? room.round === LAST_ROUND
                ? '결승 시작 전 배팅 시간 (결승은 하프타임 배팅이 없습니다)'
                : '전반전 시작 전 배팅 시간'
              : room.stage === 'half'
                ? '하프타임 배팅 시간'
                : '최종 결과 확인 시간 · 끝나면 다음 라운드 배팅이 시작됩니다'}
            {left === 0 && (room.stage === 'result' ? ' · 다음 라운드 준비 중...' : ' · 경기 진행 중...')}
          </p>
          {betting && (
            <p className="text-sm font-bold">
              이번 배팅 기회에 남은 칩: {MAX_BET_PER_WINDOW - usedNow} / {MAX_BET_PER_WINDOW} (배당은 후반 종료 후 최종 확정)
            </p>
          )}
          <ul className="space-y-2">
            {current.map((m) => (
              <MatchRow
                key={m.stage + m.slot}
                m={m}
                onBet={betting && usedNow < MAX_BET_PER_WINDOW ? (pick) => bet(m, pick) : undefined}
              />
            ))}
          </ul>
          {room.stage === 'result' && !isGm && (
            <p className="font-bold">
              이번 라운드 배팅: 건 칩 {staked} → 받은 칩 {won} ({won - staked >= 0 ? '+' : ''}
              {chip(won - staked)})
            </p>
          )}
          {roundPenalties.map((p, i) => (
            <p key={i} className="text-sm text-red-600">
              ⚠ {p.reason} −{p.amount}칩
            </p>
          ))}
          {isGm && (
            <button
              onClick={async () => setError(await advance(true))}
              className="bg-gray-700 text-white px-4 py-2 rounded w-full"
            >
              바로 진행 (남은 시간 건너뛰기)
            </button>
          )}
          {error && <p className="text-red-600 text-sm">{error}</p>}
        </>
      )}

      {past.length > 0 && (
        <details open={room.stage === 'done'}>
          <summary className="font-bold cursor-pointer">지난 경기 결과 ({past.length})</summary>
          <ul className="space-y-2 mt-2">
            {past.map((m) => (
              <MatchRow key={m.stage + m.slot} m={m} />
            ))}
          </ul>
        </details>
      )}
    </section>
  )
}
