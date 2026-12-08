import 'flag-icons/css/flag-icons.min.css'
import { useEffect, useRef, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { sounds } from '../lib/sound'
import { useRoomStore } from '../store/roomStore'
import Boot from './Boot'
import Chip from './Chip'
import ChipCounter from './ChipCounter'
import ResultReport from './ResultReport'
import RoundSplash from './RoundSplash'
import GoalCelebration from './GoalCelebration'
import Jersey from './Jersey'
import { MAX_BET_PER_WINDOW, chip, settledChips, type Bet } from '../types/bet'
import { LAST_ROUND, STAGE_NAMES, roundOffset, type Match } from '../types/match'

const CONTINENT_ICON: Record<string, string> = { 유럽: '🌍', 아프리카: '🌍', 아시아: '🌏', 남미: '🌎', 북중미: '🌎' }

// rank: FIFA 랭킹 (계산 퀴즈 카드를 풀 때 바로 보이게 이름 옆에 늘 표시)
function Team({ code, bold, rank }: { code: string; bold: boolean; rank?: number | null }) {
  const c = COUNTRIES[code]
  return (
    <span className={`flex items-center gap-1 font-semibold min-w-0 ${bold ? 'text-[var(--win)]' : ''}`}>
      <span className={`fi fi-${c.flag} rounded-sm shadow shrink-0`} aria-hidden="true" />
      <span className="shrink-0 flex">
        <Jersey kit={c.kit} code={code} />
      </span>
      <span className="truncate">{c.name}</span>
      {rank != null && <span className="shrink-0 text-[11px] font-normal muted tabular-nums">{rank}위</span>}
    </span>
  )
}

// 문자 중계: 스코어에 맞춰 골 시간을 만든다. 경기마다 늘 같은 값이 나오도록 경기 정보로 정한 의사 난수를 쓴다
function goalLog(m: Match) {
  if (m.h1_home === null || m.h1_away === null) return []
  let seed = [...`${m.stage}${m.slot}${m.home}${m.away}`].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7)
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32)
  const goals: { min: number; extra: number; team: string }[] = []
  const add = (n: number, team: string, lo: number, hi: number) => {
    for (let i = 0; i < n; i++) goals.push({ min: lo + Math.floor(rnd() * (hi - lo + 1)), extra: 0, team })
  }
  add(m.h1_home, m.home, 1, 45)
  add(m.h1_away, m.away, 1, 45)
  if (m.ft_home !== null && m.ft_away !== null) {
    let sh = m.ft_home - m.h1_home
    let sa = m.ft_away - m.h1_away
    if (m.late_goal && m.winner) {
      if (m.winner === m.home) sh--
      else sa--
      goals.push({ min: 90, extra: 1 + Math.floor(rnd() * 5), team: m.winner })
    }
    add(sh, m.home, 46, 89)
    add(sa, m.away, 46, 89)
  }
  return goals.sort((a, b) => a.min - b.min || a.extra - b.extra)
}

// onBet 이 있으면 배팅 버튼을 보여준다 (배팅 시간의 이번 라운드 경기, 플레이어만)
// pending: 서버에 저장 중인 배팅의 나라 (그동안 모든 배팅 버튼을 잠깐 막는다)
function MatchRow({ m, onBet, pending }: { m: Match; onBet?: (pick: string) => void; pending?: string | null }) {
  const info = useRoomStore((x) => x.countryInfo)
  const [open, setOpen] = useState(false) // 대륙·감독·걸린 칩 비율·골 기록은 눌러야 펼친다
  // 경기가 끝나면 전반 전 배당(+ 하프타임 배당 한 줄 더), 하프타임에는 하프타임 배당. 전반 전에는 비공개 (052)
  const final = m.final_home_odds !== null
  const odds = final
    ? { home: m.final_home_odds, away: m.final_away_odds }
    : m.half_home_odds !== null
      ? { home: m.half_home_odds, away: m.half_away_odds }
      : null
  // 배당 옆 비율 막대: 그 배당을 정한 순간 팀별로 걸린 칩
  const hc = Number((final ? m.final_home_chips : m.half_home_chips) ?? 0)
  const ac = Number((final ? m.final_away_chips : m.half_away_chips) ?? 0)
  const homeShare = hc + ac > 0 ? Math.round((hc / (hc + ac)) * 100) : 50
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
  // 핸디캡 (056): 인기 팀(fav)이 hcap골 차 이상으로 이겨야 fav 배팅 적중, 아니면 상대(dog) 배팅 적중
  const fav = m.hcap > 0 ? m.hcap_team : null
  const dog = fav === m.home ? m.away : m.home
  const covered = fav && done ? (fav === m.home ? m.ft_home! - m.ft_away! : m.ft_away! - m.ft_home!) >= m.hcap : null
  return (
    <li className="rounded-xl border border-[var(--line)] bg-[var(--field)] p-2.5">
      <div className="text-xs muted flex justify-between">
        <span>
          {STAGE_NAMES[m.stage]} {m.stage === 'R32' || m.stage === 'R16' || m.stage === 'QF' || m.stage === 'SF' ? `${m.slot}경기` : ''}
        </span>
        <span className="flex items-center gap-2">
          {m.upset && <span className="upset font-bold">😱 이변!</span>}
          <button onClick={() => setOpen(!open)} className="underline" aria-expanded={open}>
            {open ? '접기 ▲' : '상세 ▼'}
          </button>
        </span>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-1">
        <Team code={m.home} bold={m.winner === m.home} rank={info[m.home]?.fifa_rank} />
        <span className="font-title text-xl text-center tabular-nums">{score}</span>
        <span className="justify-self-end min-w-0 max-w-full">
          <Team code={m.away} bold={m.winner === m.away} rank={info[m.away]?.fifa_rank} />
        </span>
        {/* 대륙·감독·FIFA 랭킹 (공개 정보) */}
        {open && [m.home, m.away].map((c, i) =>
          info[c] ? (
            <span key={c} className={`text-[11px] muted ${i ? 'col-start-3 justify-self-end' : 'col-start-1'}`}>
              {CONTINENT_ICON[info[c].continent] ?? ''} {info[c].continent} · {info[c].coach_local ? '자국 감독' : '외국인 감독'}
                          </span>
          ) : null,
        )}
      </div>
      <div className="flex justify-between text-sm font-bold gold mt-1">
        {odds ? (
          <>
            <span>{Number(odds.home)}배</span>
            <span className="text-xs muted self-center">{final ? '전반 전 배당' : '하프타임 배당'}</span>
            <span>{Number(odds.away)}배</span>
          </>
        ) : (
          <span className="w-full text-center muted font-normal text-xs">🔒 배당 비공개 (하프타임에 공개)</span>
        )}
      </div>
      {/* 하프타임 배팅은 하프타임 배당으로 정산되므로 경기가 끝나도 같이 보여 준다 (결승은 하프타임 배팅 없음) */}
      {final && m.stage !== 'F' && m.half_home_odds !== null && (
        <div className="flex justify-between text-xs gold opacity-80">
          <span>{Number(m.half_home_odds)}배</span>
          <span className="muted">하프타임 배당</span>
          <span>{Number(m.half_away_odds)}배</span>
        </div>
      )}
      {fav && (
        <p className="mt-1 text-center text-xs rounded-md border border-[var(--line)] px-1.5 py-1">
          ⚖️ 핸디캡 {m.hcap}골: <b>{COUNTRIES[fav].name}</b>에 걸면 {m.hcap}골 차 이상으로 이겨야 적중, 그 밖에는 <b>{COUNTRIES[dog].name}</b> 배팅이 적중
          {covered !== null && (
            <>
              {' '}
              → 결과: <b className="gold">{COUNTRIES[covered ? fav : dog].name}</b> 배팅 적중
            </>
          )}
        </p>
      )}
      {odds && open && (
        <div className="mt-1" aria-label={`걸린 칩 ${COUNTRIES[m.home].name} ${hc}칩, ${COUNTRIES[m.away].name} ${ac}칩`}>
          {hc + ac > 0 ? (
            <>
              <div className="flex h-2 rounded-full overflow-hidden bg-[var(--line)]">
                <div className="bg-[var(--gold)]" style={{ width: `${homeShare}%` }} />
                <div className="bg-[#5b8def]" style={{ width: `${100 - homeShare}%` }} />
              </div>
              <div className="flex justify-between text-[11px] muted mt-0.5">
                <span>
                  {homeShare}% · {hc}칩
                </span>
                <span>걸린 칩 비율</span>
                <span>
                  {ac}칩 · {100 - homeShare}%
                </span>
              </div>
            </>
          ) : (
            <p className="text-[11px] muted text-center">아직 걸린 칩이 없어 인기 기본 배당 그대로</p>
          )}
        </div>
      )}
      <div className="text-xs muted text-center">
        {done
          ? `전반 ${m.h1_home} : ${m.h1_away}${m.late_goal ? ' · 후반 추가시간 결승골!' : ''}`
          : m.h1_home !== null
            ? '전반 종료'
            : ''}
      </div>
      {m.half_event && m.half_event_team && (
        <p className="mt-1 text-center text-xs font-bold text-[#e5484d]">
          {m.half_event === 'red'
            ? `🟥 하프타임 사건: ${COUNTRIES[m.half_event_team].name} 선수 퇴장! 후반 10명으로 싸웁니다`
            : `🚑 하프타임 사건: ${COUNTRIES[m.half_event_team].name} 주전 선수 부상 교체 (후반 전력 하락)`}
        </p>
      )}
      {open && goalLog(m).length > 0 && (
        <p className="text-[11px] muted text-center mt-0.5">
          ⚽{' '}
          {goalLog(m)
            .map((g) => `${g.min}${g.extra ? `+${g.extra}` : ''}' ${COUNTRIES[g.team].name}`)
            .join(' · ')}
        </p>
      )}
      {onBet && (
        <div className="grid grid-cols-2 gap-2 mt-1">
          {[m.home, m.away].map((code) => (
            <button
              key={code}
              onClick={() => onBet(code)}
              disabled={!!pending}
              aria-busy={pending === code}
              className="btn btn-bet !py-2 !px-2 text-sm min-w-0 disabled:opacity-60"
            >
              {/* 긴 나라 이름(사우디아라비아 등)도 버튼 밖으로 넘치지 않게 */}
              <span className="flex items-center justify-center gap-1 min-w-0">
                {pending === code ? (
                  '배팅 중…'
                ) : (
                  <>
                    <Boot size={20} /> <span className="truncate">{COUNTRIES[code].name}</span> <Chip size={15} />1
                  </>
                )}
              </span>
            </button>
          ))}
        </div>
      )}
      {myBets.length > 0 && (
        <p className="text-xs mt-1.5">
          <span className="muted">내 배팅</span>{' '}
          {myBets
            .map(
              (b) =>
                `${COUNTRIES[b.pick].name} ${b.chips}칩(${b.bet_window === 'pre' ? '전반 전' : '하프타임'})`,
            )
            .join(' · ')}
          {settled && (
            <span className="font-bold gold">
              {' '}
              → 받은 칩 {settledChips(matchBets)} (건 칩 {matchBets.reduce((n, b) => n + b.chips, 0)})
            </span>
          )}
        </p>
      )}
    </li>
  )
}


// 경기 화면: 라운드, 배팅 남은 시간, 이번 라운드 경기, 지난 결과, 대회가 끝나면 최종 순위
export default function MatchBoard() {
  const { userId, room, matches, myBets, myChips, myPenalties, myScore, ranking, titles, placeBet, advance, gmNotice, gmPause, gmRematch, goToRoom, players } =
    useRoomStore()
  // 시상대 1·2·3번째 자리의 순위: 공동 2위가 있으면 그다음 순위(4위)가 세 번째 자리에 선다
  const podium = [...new Set(ranking.map((x) => x.rank))].sort((a, b) => a - b).slice(0, 3)
  const thirdWinner = matches.find((x) => x.stage === '3P')?.winner // 3위 예측 적중 vs 4강 진출 부분 점수 구분
  const [noticeText, setNoticeText] = useState('')
  const [splashUntil, setSplashUntil] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  const [error, setError] = useState<string | null>(null)
  // 누르는 순간 "배팅 중…" (서버 저장까지 1~3초 걸려서, 안 눌린 줄 알고 또 누르지 않게)
  const [pending, setPending] = useState<{ key: string; pick: string } | null>(null)

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [])

  // 일시정지 중이면 보관해 둔 남은 시간('00:03:12.5')을 그대로 보여준다
  const paused = !!room?.paused_left
  const pausedLeft = room?.paused_left
    ? Math.ceil(room.paused_left.split(':').reduce((t, x) => t * 60 + Number(x), 0))
    : 0
  const left = paused ? pausedLeft : room?.deadline ? Math.max(0, Math.ceil((Date.parse(room.deadline) - now) / 1000)) : 0
  const timed = room?.stage === 'pre' || room?.stage === 'half' || room?.stage === 'result'

  // 경기 종료 연출 10초: 이 휴대폰이 "전반·후반·결승 종료" 소식을 받은 순간부터 10초 전체를 보여준다
  // (소식이 몇 초 늦게 와도 연출이 잘리지 않게. 서버가 마감을 10초 늘려 두어 배팅 시간은 거의 그대로)
  // 연출 도중에 앱을 다시 연 경우: 서버 시계 기준으로 남은 만큼만 (화면을 처음 그릴 때 한 번 계산)
  const [celebrateUntil, setCelebrateUntil] = useState(() => {
    const r = useRoomStore.getState().room
    if (!r?.deadline || (r.stage !== 'half' && r.stage !== 'result' && r.stage !== 'done')) return 0
    const left0 = (Date.parse(r.deadline) - Date.now()) / 1000
    const extra0 = r.stage === 'half' ? left0 - 300 : r.stage === 'result' ? left0 - 60 : left0
    return extra0 > 0 && extra0 <= 10 ? Date.now() + extra0 * 1000 : 0
  })
  const seen = useRef<string | null>(null)
  useEffect(() => {
    if (!room) return
    const key = `${room.round}-${room.stage}`
    const first = seen.current === null
    if (seen.current === key) return
    seen.current = key
    if (room.stage === 'pre') {
      // 라운드 시작 화면 2초 (처음 열었을 때는 1라운드가 막 시작된 경우만)
      const fresh = room.deadline && Date.parse(room.deadline) - Date.now() > 290_000
      if (!first || (room.round === 1 + roundOffset(room) && fresh)) {
        setSplashUntil(Date.now() + 2000)
        sounds.whistle()
      }
      return
    }
    if (!first && (room.stage === 'half' || room.stage === 'result' || room.stage === 'done')) setCelebrateUntil(Date.now() + 10_000)
  }, [room])

  // 배팅 마감 30초 전 알림: 배팅 시간마다 한 번 소리·진동 (타이머는 빨갛게 깜빡인다)
  const urgent = (room?.stage === 'pre' || room?.stage === 'half') && !paused && left > 0 && left <= 30
  const alarmed = useRef('')
  useEffect(() => {
    const key = `${room?.round}-${room?.stage}`
    if (!urgent || alarmed.current === key || room?.gm_id === userId) return
    alarmed.current = key
    sounds.alarm()
  }, [urgent, room, userId])

  // 시간이 끝나면 아무 휴대폰이나 서버에 "진행"을 요청한다. 서버가 시계를 확인하고 한 번만 진행한다.
  useEffect(() => {
    if (timed && !paused && left === 0 && now % 3000 < 1000) advance()
  }, [timed, paused, left, now, advance])

  if (!room) return null
  const runner = room.gm_id === userId // 진행 도구(바로 진행·일시정지·공지·다시 하기)는 선수로 뛰어도 쓴다
  const isGm = runner && !players.some((p) => p.user_id === userId) // 게임마스터 전용 화면 (선수로 뛰면 선수 화면)
  const current = matches.filter((m) => m.game_round === room.round)
  const past = matches.filter((m) => room.stage === 'done' || m.game_round < room.round).reverse()
  const betting = (room.stage === 'pre' || room.stage === 'half') && !isGm && left > 0
  const roundBets = myBets.filter((b) => b.game_round === room.round)
  const usedNow = roundBets.filter((b) => b.bet_window === room.stage).reduce((n, b) => n + b.chips, 0)
  const staked = roundBets.reduce((n, b) => n + b.chips, 0)
  const won = matches
    .filter((m) => m.game_round === room.round)
    .reduce((n, m) => chip(n + settledChips(roundBets.filter((b) => b.stage === m.stage && b.slot === m.slot))), 0)
  const bet = async (m: Match, pick: string) => {
    if (pending) return
    setPending({ key: m.stage + m.slot, pick })
    sounds.chip()
    const err = await placeBet(m, pick, 1)
    setPending(null)
    setError(err)
  }
  const roundPenalties = myPenalties.filter((p) => p.game_round === room.round)
  const final = matches.find((m) => m.stage === 'F' && m.winner)
  const third = matches.find((m) => m.stage === '3P' && m.winner)

  const celebrateLeft = Math.min(10, Math.ceil((celebrateUntil - now) / 1000))
  const celebration =
    celebrateLeft > 0 ? (
      <GoalCelebration
        title={room.stage === 'half' ? '전반 종료!' : room.stage === 'result' ? '경기 종료!' : '결승 종료!'}
        secondsLeft={celebrateLeft}
        final={room.stage === 'done'}
        upset={room.stage === 'result' && current.some((m) => m.upset)}
      />
    ) : null

  return (
    <section className="panel space-y-3">
      {celebration}
      {now < splashUntil && current[0] && (
        <RoundSplash
          round={room.round - roundOffset(room)}
          stageName={STAGE_NAMES[current[0].stage]}
          restock={room.round === 7 || (room.round === 5 && !roundOffset(room))}
        />
      )}
      {room.stage === 'done' ? (
        <div className="space-y-2">
          <img src="/mascot.png" alt="" className="w-20 h-20 mx-auto rounded-full ring-4 ring-[var(--gold)] shadow-lg" />
          <h2 className="font-title text-3xl text-center gold">🏆 FINAL CHAMPION</h2>
          <div className="grid grid-cols-2 gap-2 text-center">
            {final && (
              <div className="rounded-xl bg-[var(--field)] p-2">
                <p className="text-3xl">🏆</p>
                <p className="muted text-xs">우승</p>
                <Team code={final.winner!} bold />
              </div>
            )}
            {third && (
              <div className="rounded-xl bg-[var(--field)] p-2">
                <p className="text-3xl">🥉</p>
                <p className="muted text-xs">3위</p>
                <Team code={third.winner!} bold={false} />
              </div>
            )}
          </div>
          {!isGm && roundBets.length > 0 && (
            <p className="font-bold">
              결승 배팅: 건 칩 {staked} → 받은 칩 {won} ({won - staked >= 0 ? '+' : ''}
              {chip(won - staked)})
            </p>
          )}
          {!isGm && <ResultReport />}
          {/* 시상대: 1·2·3위 */}
          {ranking.length > 0 && (
            <div className="grid grid-cols-3 items-end gap-1.5 pt-2 text-center">
              {[2, 1, 3].map((place) => {
                const r = ranking.filter((x) => x.rank === podium[place - 1])
                const h = place === 1 ? 'h-24' : place === 2 ? 'h-16' : 'h-11'
                if (!r.length) return <div key={place} /> // 공동 순위로 자리가 비면 단상 없이 비워 둔다
                return (
                  <div key={place}>
                    {/* 공동이 많으면 "사람1 외 4명" (이름은 아래 최종 순위표에 다 나온다) */}
                    <p className="font-bold text-sm truncate">{r.length > 2 ? `${r[0].nickname} 외 ${r.length - 1}명` : r.map((x) => x.nickname).join(', ')}</p>
                    <p className="text-xs gold">
                      {r[0].score}점{r.length > 1 && ' · 공동'}
                    </p>
                    <div
                      className={`${h} anim-rise rounded-t-lg mt-1 flex items-start justify-center pt-1 font-title text-2xl ${place === 1 ? 'bg-gradient-to-b from-[#f8dc86] to-[#c48a17] text-[#1d1505]' : place === 2 ? 'bg-gradient-to-b from-[#e5e8ee] to-[#9aa3b2] text-[#1d1505]' : 'bg-gradient-to-b from-[#e3a36b] to-[#9a5b2e] text-[#1d1505]'}`}
                    >
                      {place === 1 ? '👑' : place}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
          {/* 엔딩 칭호 */}
          {titles.length > 0 && (
            <div className="grid grid-cols-2 gap-1.5">
              {titles.map((t) => (
                <div key={t.title} className="rounded-xl bg-[var(--field)] border border-[var(--line)] p-2 text-center">
                  <p className="font-bold text-sm gold">{t.title}</p>
                  <p className="font-bold">{t.nickname}</p>
                  <p className="text-xs muted">{t.detail}</p>
                </div>
              ))}
            </div>
          )}
          {room.next_room ? (
            <button onClick={async () => setError(await goToRoom(room.next_room!))} className="btn btn-gold w-full">
              🔁 같은 멤버로 새 게임 입장하기
            </button>
          ) : (
            runner && (
              <button onClick={async () => setError(await gmRematch())} className="btn btn-gold w-full">
                🔁 같은 멤버로 다시 하기
              </button>
            )
          )}
          {error && <p className="text-[var(--danger)] text-sm">{error}</p>}
          <h3 className="font-title text-xl pt-2">🏅 최종 순위</h3>
          <table className="w-full text-sm border-separate border-spacing-y-1">
            <thead>
              <tr className="text-left muted text-xs">
                <th>순위</th>
                <th>닉네임</th>
                <th>예측 (🏆 · 🥉)</th>
                <th className="text-right">점수</th>
              </tr>
            </thead>
            <tbody>
              {ranking.map((r) => (
                <tr key={r.nickname} className={r.rank === 1 ? 'font-bold gold' : ''}>
                  <td className="font-title text-lg">{['👑', '🥈', '🥉'][podium.indexOf(r.rank)] ?? r.rank}</td>
                  <td className="font-bold">{r.nickname}</td>
                  <td>
                    {r.champion ? `${COUNTRIES[r.champion].name} · ${COUNTRIES[r.third!].name}` : '예측 없음'}
                    <span className="block text-xs muted">
                      {r.champ_pts > 0 ? `🏆 +${r.champ_pts}` : '🏆 ✗'} ·{' '}
                      {r.third_pts > 0 && r.third !== thirdWinner ? `🥉 4강 진출 +${r.third_pts}` : r.third_pts > 0 ? `🥉 +${r.third_pts}` : '🥉 ✗'}
                    </span>
                  </td>
                  <td className="text-right whitespace-nowrap">
                    <span className="font-title text-lg">{r.score}점</span>
                    <span className="block text-[11px] muted">
                      칩 {r.chips} · 정보 {r.invested}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className="flex justify-between items-center">
            <div>
              <h2 className="font-title text-2xl">
                <span className="gold">{room.round - roundOffset(room)}R</span> · {current[0] && STAGE_NAMES[current[0].stage]}
              </h2>
              {!isGm && (
                <p className="text-sm mt-0.5">
                  <ChipCounter value={myChips} size={16} />
                </p>
              )}
              {myScore && !isGm && (
                <p className="text-xs font-bold">
                  📊 {myScore.score}점
                  {myScore.champ_left + myScore.third_left > 0 && (
                    <span className="muted font-normal">
                      {' '}
                      + 예측 대기 {myScore.champ_left > 0 && `🏆${myScore.champ_left}`}
                      {myScore.champ_left > 0 && myScore.third_left > 0 && '·'}
                      {myScore.third_left > 0 && `🥉${myScore.third_left}`}
                    </span>
                  )}
                </p>
              )}
            </div>
            <span
              className={`font-title text-3xl tabular-nums rounded-lg px-2.5 py-0.5 shadow-inner ${urgent ? 'timer-urgent' : 'text-[#f8dc86] bg-[#0b1430]'}`}
              aria-label={urgent ? `배팅 마감 ${left}초 전` : undefined}
            >
              {paused && '⏸ '}
              {Math.floor(left / 60)}:{String(left % 60).padStart(2, '0')}
            </span>
          </div>
          <p className="text-sm muted">
            {room.stage === 'pre'
              ? room.round === LAST_ROUND
                ? '결승 시작 전 배팅 시간 (결승은 하프타임 배팅이 없습니다)'
                : '전반전 시작 전 배팅 시간'
              : room.stage === 'half'
                ? '하프타임 배팅 시간'
                : '최종 결과 확인 시간 · 끝나면 다음 라운드 배팅이 시작됩니다'}
            {paused
              ? ' · ⏸ 게임마스터가 일시정지했습니다'
              : left === 0 && (room.stage === 'result' ? ' · 다음 라운드 준비 중...' : ' · 경기 진행 중...')}
          </p>
          {betting && (
            <p className="text-sm font-bold flex flex-wrap items-center gap-1">
              <span className="whitespace-nowrap">이번 배팅 기회</span>
              {Array.from({ length: MAX_BET_PER_WINDOW }, (_, i) => (
                <span key={i} className={i < MAX_BET_PER_WINDOW - usedNow ? '' : 'opacity-25'}>
                  <Chip size={16} />
                </span>
              ))}
              <span className="muted font-normal text-xs basis-full">{room.stage === 'half' ? '(지금 보이는 하프타임 배당으로 정산)' : '(전반 전 배당은 경기 끝나고 공개)'}</span>
            </p>
          )}
          <ul className="space-y-2">
            {current.map((m) => (
              <MatchRow
                key={m.stage + m.slot}
                m={m}
                onBet={betting && usedNow < MAX_BET_PER_WINDOW ? (pick) => bet(m, pick) : undefined}
                pending={pending ? (pending.key === m.stage + m.slot ? pending.pick : '-') : null}
              />
            ))}
          </ul>
          {room.stage === 'result' && !isGm && (
            <p className="font-bold rounded-xl bg-[var(--field)] p-2 text-center">
              이번 라운드 배팅: 건 칩 {staked} → 받은 칩 <span className="gold">{won}</span> ({won - staked >= 0 ? '+' : ''}
              {chip(won - staked)})
            </p>
          )}
          {roundPenalties.map((p, i) => (
            <p key={i} className="text-sm text-[var(--danger)]">
              <span className={`ref-card ${p.reason.startsWith('배팅 불참') ? 'ref-yellow' : 'ref-red'}`} />
              {p.reason} −{p.amount}칩
            </p>
          ))}
          {runner && (
            <div className="rounded-xl border border-dashed border-[var(--gold)] p-2 space-y-2">
              <p className="text-xs gold font-bold">🟨 게임마스터 도구</p>
              <div className="grid grid-cols-2 gap-2">
                <button onClick={async () => setError(await advance(true))} className="btn btn-ghost text-sm">
                  📣 바로 진행
                </button>
                <button onClick={async () => setError(await gmPause(!paused))} className="btn btn-ghost text-sm">
                  {paused ? '▶ 다시 시작' : '⏸ 일시정지'}
                </button>
              </div>
              <div className="flex gap-2">
                <input
                  className="input !py-2 flex-1 min-w-0 text-sm"
                  placeholder="전체 공지 (100자)"
                  maxLength={100}
                  value={noticeText}
                  onChange={(e) => setNoticeText(e.target.value)}
                />
                <button
                  onClick={async () => {
                    const err = await gmNotice(noticeText)
                    setError(err)
                    if (!err) setNoticeText('')
                  }}
                  className="btn btn-gold !px-3 text-sm"
                >
                  {noticeText ? '공지' : '내리기'}
                </button>
              </div>
            </div>
          )}
          {error && <p className="text-[var(--danger)] text-sm">{error}</p>}
        </>
      )}

      {past.length > 0 && (
        <details>
          <summary className="font-bold cursor-pointer muted">지난 경기 결과 ({past.length})</summary>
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
