import { useCallback, useEffect, useRef, useState } from 'react'
import Bracket from './components/Bracket'
import CardShop from './components/CardShop'
import Chat from './components/Chat'
import MatchBoard from './components/MatchBoard'
import Notes from './components/Notes'
import PredictionPanel from './components/PredictionPanel'
import ScoreCard from './components/ScoreCard'
import Intro from './components/Intro'
import GmPlayers from './components/GmPlayers'
import GmIntel from './components/GmIntel'
import GmChips from './components/GmChips'
import { supabase } from './lib/supabase'
import Rules from './components/Rules'
import ThemeToggle from './components/ThemeToggle'
import { isMuted, setMuted, setMusic } from './lib/sound'
import RulesIntro from './components/RulesIntro'
import PredictWarning from './components/PredictWarning'
import { useBack } from './lib/useBack'
import DevPanel from './components/DevPanel'
import Home from './pages/Home'
import Lobby from './pages/Lobby'
import { DEV_KEY, useRoomStore } from './store/roomStore'

// 하단 탭: 포스터 아래 다섯 요소 (정보 수집 · 정보 거래 · 배팅 · 심리전 · 최종 승리)
type Tab = 'match' | 'bracket' | 'intel' | 'predict' | 'control' | 'chat'
const TABS: [Tab, string, string][] = [
  ['match', '⚽', '경기'],
  ['bracket', '🗺️', '대진표'],
  ['intel', '🔍', '정보'],
  ['predict', '🏆', '예측·점수'],
  ['control', '🎛️', '상황실'], // 게임마스터만
  ['chat', '💬', '채팅'],
]

export default function App() {
  const { userId, room, players, messages, chatToast, init, leaveRoom, isDev } = useRoomStore()
  const [error, setError] = useState<string | null>(null)
  const [ready, setReady] = useState(false)
  const [tab, setTab] = useState<Tab>('match')
  const [showRules, setShowRules] = useState(false)
  // 시작 인트로: 앱을 열 때 한 번, 서버 접속을 기다리는 동안에도 보여 준다 (움직임 줄이기 설정이면 건너뜀)
  const [intro, setIntro] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches)
  const endIntro = useCallback(() => setIntro(false), []) // 다시 그려져도 인트로 타이머가 처음부터 다시 돌지 않게
  const [muted, setMutedState] = useState(isMuted())
  // 채팅 탭에 안 읽은 메시지 표시
  const [readCount, setReadCount] = useState(0)
  if (tab === 'chat' && readCount !== messages.length) setReadCount(messages.length) // 렌더 중 상태 맞추기 (React 권장 방식)
  const unread = Math.max(0, messages.length - readCount)

  useEffect(() => {
    init()
      .then(() => setReady(true))
      .catch((e) => setError(`서버 접속 실패: ${e.message}`))
  }, [init])

  const playing = room && room.phase !== 'lobby'
  // 배경음악: 배팅 시간(전반 전·하프타임)은 긴장감, 대기실·결과·시상은 신나는 음악, 처음 화면은 없음
  const musicKind = !room ? null : room.phase === 'playing' && (room.stage === 'pre' || room.stage === 'half') ? 'tense' : 'fun'
  useEffect(() => setMusic(musicKind), [musicKind])
  // 배팅 시간이 시작되면 짧게 진동 (앱을 보고 있을 때. 안 보고 있으면 🔔 알림이 대신 알려 준다)
  const bettingKey = room?.phase === 'playing' && (room.stage === 'pre' || room.stage === 'half') ? `${room.round}-${room.stage}` : null
  useEffect(() => {
    if (bettingKey) navigator.vibrate?.([200, 100, 200])
  }, [bettingKey])
  // 3D 연출 엔진은 게임이 시작되면 미리 받아 둔다 (첫 전반 종료 때 끊기지 않게)
  useEffect(() => {
    if (playing) void import('./lib/scene3d').catch(() => {})
  }, [playing])
  // 게임마스터가 선수로 뛰면 선수 화면 (진행 도구는 경기 탭에 그대로). 상황실은 잠기고, 서버 045도 막는다.
  // 잠긴 상황실 탭을 길게 누르거나 5번 연속 누르면 마스터 코드 → 게임 중에도 열린다 (서버 046, 그 방은 랭킹 제외)
  const gmHere = room?.gm_id === userId
  const gmPlaying = gmHere && players.some((p) => p.user_id === userId)
  const isGm = gmHere && !gmPlaying
  const controlOpen = isGm || (gmPlaying && isDev)
  const [codeOpen, setCodeOpen] = useState(false)
  const [code, setCode] = useState('')
  const [codeMsg, setCodeMsg] = useState<string | null>(null)
  const taps = useRef<number[]>([])
  const press = useRef<number | undefined>(undefined)
  const askCode = () => {
    setCodeMsg(null)
    setCodeOpen(true)
  }
  const tapControl = () => {
    const now = Date.now()
    taps.current = [...taps.current.filter((t) => now - t < 3000), now]
    if (taps.current.length >= 5) {
      taps.current = []
      askCode()
    }
  }
  const unlock = async () => {
    const { data, error } = await supabase.rpc('dev_unlock', { p_code: code })
    setCode('') // 코드는 화면에 남기지 않는다
    if (error) return setCodeMsg(error.message)
    if (!data) return setCodeMsg('코드가 맞지 않습니다.')
    sessionStorage.setItem(DEV_KEY, '1')
    useRoomStore.setState({ isDev: true })
    setCodeOpen(false)
    setTab('control')
  }
  // 게임마스터와 대회 종료 후에는 정보·예측 탭이 필요 없다
  const tabs = TABS.filter(
    ([t]) => !((isGm || room?.stage === 'done') && (t === 'intel' || t === 'predict')) && (t !== 'control' || gmHere),
  )
  // 대회가 끝나 정보·예측 탭이 사라지면 경기 탭으로
  const active = tabs.some(([t]) => t === tab) ? tab : 'match'
  const askLeave = () => !!room && confirm(`처음 화면으로 갈까요?\n방 코드 ${room.code}로 다시 들어올 수 있습니다.`)
  // 뒤로가기: 다른 탭이면 경기 탭으로, 경기 탭·대기실이면 처음 화면으로 갈지 묻는다
  useBack(ready && !!room, () => {
    if (playing && active !== 'match') {
      setTab('match')
      return true
    }
    if (!askLeave()) return true
    void leaveRoom()
    return false
  })

  return (
    <>
      <ThemeToggle />
      <DevPanel />
      {ready && room && (
        <div className="absolute top-3 left-3 z-20 flex gap-1.5">
          {/* 처음 화면으로: 방은 그대로 남고, 방 코드로 다시 들어올 수 있다 (대기실 플레이어는 명단에서 빠진다) */}
          <button
            onClick={() => askLeave() && leaveRoom()}
            className="btn btn-ghost !px-3 !py-1.5 text-sm"
            aria-label="처음 화면으로"
          >
            🏠
          </button>
          <button onClick={() => setShowRules(true)} className="btn btn-ghost !px-3 !py-1.5 text-sm" aria-label="규칙 보기">
            📖 규칙
          </button>
          <button
            onClick={() => {
              setMuted(!muted)
              setMutedState(!muted)
            }}
            className="btn btn-ghost !px-3 !py-1.5 text-sm"
            aria-label={muted ? '소리 켜기' : '소리 끄기'}
          >
            {muted ? '🔇' : '🔊'}
          </button>
        </div>
      )}
      {showRules && <Rules onClose={() => setShowRules(false)} />}
      {/* 게임 중에 다시 연 경우(방이 있음)에는 인트로 없이 바로 경기로 */}
      {intro && !(ready && room) && <Intro onDone={endIntro} />}
      {error ? (
        <p className="panel m-4 text-[var(--danger)]">{error}</p>
      ) : !ready ? (
        <p className="p-4 pt-16 text-center muted">경기장에 입장하는 중...</p>
      ) : !room ? (
        <Home />
      ) : room.phase === 'lobby' ? (
        <Lobby />
      ) : (
        <div className="p-3 pt-14 pb-24 max-w-md mx-auto space-y-3">
          {room.notice && (
            <p className="panel !py-2 text-center font-bold border-[var(--gold)]" role="status">
              📢 {room.notice}
            </p>
          )}
          {/* 경기 화면은 늘 켜 두어 타이머·연출이 다른 탭에서도 돌아가게 한다 */}
          <div className={active === 'match' ? '' : 'hidden'}>
            <MatchBoard />
          </div>
          {active === 'bracket' && <Bracket />}
          {active === 'intel' && (
            <>
              <CardShop />
              <Notes />
            </>
          )}
          {active === 'predict' && (
            <>
              <ScoreCard />
              <PredictionPanel key={room.round} />
            </>
          )}
          {active === 'control' &&
            (controlOpen ? (
              <>
                {isDev && <GmChips />}
                <GmPlayers />
                <GmIntel />
              </>
            ) : (
              <p className="panel text-center muted text-sm">🔒 선수로 뛰는 동안 상황실은 잠겨 있어요.</p>
            ))}
          {active === 'chat' && <Chat />}
        </div>
      )}
      {/* 새 채팅 미리 보기: 누르면 채팅 탭으로 */}
      {/* 게임 시작 규칙 설명: 첫 라운드 전반 전 배팅 시간에 방마다 한 번 */}
      {room && room.phase === 'playing' && room.stage === 'pre' && room.round === (room.teams.length === 16 ? 5 : 1) && (
        <RulesIntro key={room.id} roomId={room.id} short={room.teams.length === 16} />
      )}
      {/* 무료 예측 마감 라운드인데 예측이 비어 있으면 경고 (선수만. 선수로 뛰는 게임마스터는 진행 도구를 가리지 않는 띠) */}
      {playing && !isGm && <PredictWarning banner={gmPlaying} onPredict={() => setTab('predict')} />}
      {chatToast && playing && active !== 'chat' && (
        <button
          onClick={() => {
            setTab('chat')
            useRoomStore.setState({ chatToast: null })
          }}
          className="fixed top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 z-40 w-[calc(100%-3rem)] max-w-xs anim-fade-in rounded-2xl p-4 text-center bg-[#ffd93b] text-black shadow-[0_0_0_100vmax_rgba(0,0,0,0.55)]"
          aria-live="polite"
        >
          <p className="text-sm font-bold">💬 {chatToast.to_id ? `🤫 ${chatToast.sender_name}의 귓속말` : chatToast.sender_name}</p>
          <p className="mt-1 text-lg break-words line-clamp-3">{chatToast.card_title ? `🃏 ${chatToast.card_title}` : chatToast.body}</p>
          <p className="mt-2 text-xs opacity-70">눌러서 채팅 열기</p>
        </button>
      )}
      {codeOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4" role="dialog" aria-label="상황실 마스터 코드">
          <form
            className="cctv w-full max-w-xs space-y-2"
            onSubmit={(e) => {
              e.preventDefault()
              void unlock()
            }}
          >
            <p className="font-bold">🛠 상황실 마스터 코드</p>
            <input type="password" autoFocus className="input" value={code} onChange={(e) => setCode(e.target.value)} />
            <p className="text-xs opacity-80">열면 이 방은 전체 랭킹에 반영되지 않아요.</p>
            {codeMsg && <p className="cctv-red">{codeMsg}</p>}
            <div className="flex gap-2">
              <button type="button" onClick={() => setCodeOpen(false)} className="cctv-btn flex-1">
                취소
              </button>
              <button disabled={!code} className="cctv-btn flex-1">
                열기
              </button>
            </div>
          </form>
        </div>
      )}
      {playing && (
        <nav
          className="fixed bottom-0 inset-x-0 z-30 border-t border-[var(--panel-line)] bg-[var(--panel)] backdrop-blur pb-[env(safe-area-inset-bottom)]"
          aria-label="게임 메뉴"
        >
          <div className="max-w-md mx-auto flex">
            {tabs.map(([t, icon, label]) => (
              <button
                key={t}
                onClick={() => (t === 'control' && !controlOpen ? tapControl() : setTab(t))}
                onPointerDown={() => {
                  if (t === 'control' && !controlOpen) press.current = window.setTimeout(askCode, 700)
                }}
                onPointerUp={() => clearTimeout(press.current)}
                onPointerLeave={() => clearTimeout(press.current)}
                onContextMenu={(e) => t === 'control' && e.preventDefault()}
                className={`flex-1 py-2 flex flex-col items-center text-xs font-bold relative transition ${active === t ? 'gold' : 'muted opacity-75'}`}
                aria-current={active === t ? 'page' : undefined}
              >
                {/* 선택된 탭: 위쪽 금색 막대 + 아이콘을 크게 금색 동그라미 안에 */}
                {active === t && <span className="absolute top-0 inset-x-[22%] h-[3px] rounded-b bg-[var(--gold)]" aria-hidden="true" />}
                <span
                  className={`leading-none rounded-full transition-transform ${active === t ? 'text-2xl scale-110 bg-[var(--gold)]/20 px-2.5 py-1 -mt-1' : 'text-xl'}`}
                >
                  {t === 'control' && !controlOpen ? '🔒' : icon}
                </span>
                {label}
                {t === 'chat' && unread > 0 && active !== 'chat' && (
                  <span className="absolute top-1 right-[22%] min-w-4 h-4 px-1 rounded-full bg-[var(--danger)] text-white text-[10px] leading-4">
                    {unread}
                  </span>
                )}
              </button>
            ))}
          </div>
        </nav>
      )}
    </>
  )
}
