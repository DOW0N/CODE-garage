import 'flag-icons/css/flag-icons.min.css'
import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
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

function MatchRow({ m }: { m: Match }) {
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
      <div className="text-xs text-gray-500 text-center">
        {done
          ? `전반 ${m.h1_home} : ${m.h1_away}${m.late_goal ? ' · 후반 추가시간 결승골!' : ''}`
          : m.h1_home !== null
            ? '전반 종료'
            : ''}
      </div>
    </li>
  )
}

// 경기 화면: 라운드, 배팅 남은 시간, 이번 라운드 경기, 지난 결과
export default function MatchBoard() {
  const { userId, room, matches, advance } = useRoomStore()
  const [now, setNow] = useState(Date.now())
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [])

  const left = room?.deadline ? Math.max(0, Math.ceil((Date.parse(room.deadline) - now) / 1000)) : 0
  const betting = room?.stage === 'pre' || room?.stage === 'half'

  // 배팅 시간이 끝나면 아무 휴대폰이나 서버에 "진행"을 요청한다. 서버가 시계를 확인하고 한 번만 진행한다.
  useEffect(() => {
    if (betting && left === 0 && now % 3000 < 1000) advance()
  }, [betting, left, now, advance])

  if (!room) return null
  const isGm = room.gm_id === userId
  const current = matches.filter((m) => m.game_round === room.round)
  // 후반이 끝나면 바로 다음 라운드가 시작되므로, 다음 라운드 전반 전 배팅 시간 동안 직전 라운드 최종 결과를 펼쳐 보여준다
  const showLast = room.stage === 'pre' && room.round > 1
  const last = showLast ? matches.filter((m) => m.game_round === room.round - 1) : []
  const past = matches
    .filter((m) => room.stage === 'done' || m.game_round < room.round - (showLast ? 1 : 0))
    .reverse()
  const final = matches.find((m) => m.stage === 'F' && m.winner)
  const third = matches.find((m) => m.stage === '3P' && m.winner)

  return (
    <section className="border rounded p-2 space-y-2">
      {room.stage === 'done' ? (
        <div className="space-y-1">
          <h2 className="text-xl font-bold">대회 종료</h2>
          {final && <p className="text-lg font-bold">🏆 우승: {COUNTRIES[final.winner!].name}</p>}
          {third && <p className="font-bold">🥉 3위: {COUNTRIES[third.winner!].name}</p>}
        </div>
      ) : (
        <>
          {last.length > 0 && (
            <div className="space-y-2 pb-2 border-b">
              <h3 className="font-bold">{room.round - 1}라운드 최종 결과</h3>
              <ul className="space-y-2">
                {last.map((m) => (
                  <MatchRow key={m.stage + m.slot} m={m} />
                ))}
              </ul>
            </div>
          )}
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
              : '하프타임 배팅 시간'}
            {left === 0 && ' · 경기 진행 중...'}
          </p>
          <ul className="space-y-2">
            {current.map((m) => (
              <MatchRow key={m.stage + m.slot} m={m} />
            ))}
          </ul>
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
