import { useEffect, useState } from 'react'
import Chat from '../components/Chat'
import Chip from '../components/Chip'
import PushToggle from '../components/PushToggle'
import Rules from '../components/Rules'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'
import { MAX_PLAYERS, MIN_PLAYERS } from '../types/player'

const BOT_NAMES_KEY = 'iwc-bot-names'
const BOT_LEVEL_KEY = 'iwc-bot-level'

// 대기실: 방 코드 공유, 참가자 명패, 게임마스터의 게임 시작 버튼
export default function Lobby() {
  const { userId, room, players, myChips, leaveRoom, startGame, gmKick } = useRoomStore()
  const [error, setError] = useState<string | null>(null)
  const [showRules, setShowRules] = useState(false)
  const [size, setSize] = useState<16 | 32>(32) // 대회 규모 (게임마스터가 킥오프 때 고른다)
  // 🤖 이름 (null: 입력창 닫힘). 이 기기에 기억해 두고 다음 방에서도 그대로 쓴다
  const [botNames, setBotNames] = useState<string[] | null>(null)
  const [botLevel, setBotLevel] = useState(2) // 1 쉬움 · 2 보통 · 3 어려움 (서버 035)
  const [invited, setInvited] = useState<string | null>(null) // 초대 링크 안내 문구
  const [total, setTotal] = useState(MIN_PLAYERS) // 🤖로 채울 총인원 (6~10, 서버 045)
  const [gmName, setGmName] = useState<string | null>(null) // 게임마스터 선수 닉네임 입력 (null: 아직 안 고침)
  // 공개 방이면 30초마다 "방장 아직 있어요" 신호. 2분 넘게 없으면 모집 목록에서 빠진다 (서버 049)
  const pingRoom = room && room.is_public && room.gm_id === userId ? room.id : null
  useEffect(() => {
    if (!pingRoom) return
    // rpc 는 then 을 불러야 실제로 보낸다 (그냥 버리면 요청이 안 나간다)
    const ping = () => void supabase.rpc('gm_ping', { p_room: pingRoom }).then(() => {})
    ping()
    const t = setInterval(ping, 30000)
    return () => clearInterval(t)
  }, [pingRoom])
  if (!room) return null
  const isGm = room.gm_id === userId // 대기실은 화면 전환과 상관없이 게임마스터가 킥오프한다
  // 🤖 인원 채우기: 게임마스터도 플레이어로 들어가고, 고른 총인원(6~10명)이 될 때까지 🤖 (서버 045)
  const gmPlaying = players.some((p) => p.user_id === userId)
  const myNickname = players.find((p) => p.user_id === userId)?.nickname ?? ''
  const minTotal = Math.max(MIN_PLAYERS, players.length + (gmPlaying ? 0 : 1))
  const target = Math.max(total, minTotal)
  const botsNeeded = target - players.length - (gmPlaying ? 0 : 1)
  const canFill = players.length + (gmPlaying ? 0 : 1) < MAX_PLAYERS
  const openNames = () => {
    let saved: string[] = []
    try {
      saved = JSON.parse(localStorage.getItem(BOT_NAMES_KEY) ?? '[]')
      setBotLevel(Number(localStorage.getItem(BOT_LEVEL_KEY)) || 2)
    } catch {
      /* 저장된 이름이 없으면 빈칸 */
    }
    setBotNames(Array.from({ length: Math.max(botsNeeded, 1) }, (_, i) => saved[i] ?? ''))
    if (botsNeeded < 1) setTotal(minTotal + 1)
  }
  // 총인원을 바꾸면 🤖 이름 칸 수도 맞춘다
  const pickTotal = (t: number) => {
    setTotal(t)
    const need = t - players.length - (gmPlaying ? 0 : 1)
    if (botNames) setBotNames(Array.from({ length: need }, (_, i) => botNames[i] ?? ''))
  }
  // 게임마스터도 선수로 참가 / 선수 닉네임 바꾸기 (대기실에서만)
  const gmJoin = async () => {
    const { error } = await supabase.rpc('gm_join', { p_room: room.id, p_nickname: gmName ?? myNickname })
    setError(error?.message ?? null)
    if (error) return
    setGmName(null)
    void useRoomStore.getState().reload()
  }
  const fill = async () => {
    const names = (botNames ?? []).map((n) => n.trim())
    const { error } = await supabase.rpc('gm_fill', { p_room: room.id, p_names: names, p_level: botLevel, p_total: target })
    setError(error?.message ?? null)
    if (error) return
    try {
      localStorage.setItem(BOT_NAMES_KEY, JSON.stringify(names))
      localStorage.setItem(BOT_LEVEL_KEY, String(botLevel))
    } catch {
      /* 기억 못 해도 게임에는 지장 없음 */
    }
    setBotNames(null)
    void useRoomStore.getState().reload() // 실시간 알림이 늦거나 안 와도 명단이 바로 보이게
  }

  const togglePublic = async () => {
    const next = !room.is_public
    useRoomStore.setState({ room: { ...room, is_public: next } }) // 누르는 즉시 바뀌게 (다시 읽기는 1~2초 걸린다)
    const { error } = await supabase.rpc('gm_set_public', { p_room: room.id, p_public: next })
    setError(error?.message ?? null)
    void useRoomStore.getState().reload() // 실패했으면 서버 값으로 되돌아온다
  }

  // 초대 링크: 누르면 방 코드가 채워진 참가 화면이 열린다. 휴대폰 공유 창(카톡 등), 안 되면 복사
  const invite = async () => {
    const url = `${location.origin}/?code=${room.code}`
    const text = `Insight World Cup 같이 해요! 방 코드 ${room.code}`
    try {
      if (navigator.share) {
        await navigator.share({ title: 'Insight World Cup', text, url })
        return
      }
      await navigator.clipboard.writeText(`${text}\n${url}`)
      setInvited('초대 링크를 복사했습니다. 카톡에 붙여 넣으세요.')
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setInvited(`이 주소를 보내 주세요: ${url}`)
    }
  }

  return (
    <div className="p-3 pt-14 max-w-md mx-auto space-y-3">
      {showRules && <Rules onClose={() => setShowRules(false)} />}
      <section className="panel text-center space-y-1">
        <img src="/mascot.png" alt="" className="w-16 h-16 mx-auto rounded-full ring-2 ring-[var(--gold)]" />
        <p className="muted text-sm">방 코드</p>
        <p className="font-title text-5xl tracking-[0.25em] gold">{room.code}</p>
        <p className="muted text-sm">
          {isGm ? '🟨 당신은 게임마스터입니다. 이 코드를 플레이어에게 알려 주세요.' : '게임마스터가 시작할 때까지 기다려 주세요.'}
        </p>
        <button onClick={invite} className="btn btn-gold w-full !mt-2">
          🔗 초대 링크 보내기
        </button>
        {invited && <p className="text-xs gold break-all">{invited}</p>}
        <PushToggle />
        {isGm && (
          // 공개 방: 처음 화면 "모집 중인 방" 목록에 보여서 모르는 사람도 바로 참가 (서버 047)
          <button role="switch" aria-checked={!!room.is_public} onClick={togglePublic} className={`btn ${room.is_public ? 'btn-gold' : 'btn-ghost'} w-full`}>
            🌐 {room.is_public ? '공개 중 · 처음 화면 목록에 보여요' : '공개 방으로 올리기'}
            <span className="block text-xs font-normal opacity-80">
              {room.is_public ? '누르면 비공개 (코드·초대 링크로만 참가)' : '모르는 사람도 "모집 중인 방"에서 바로 참가해요'}
            </span>
          </button>
        )}
      </section>

      <section className="panel space-y-2">
        <div className="flex justify-between items-baseline">
          <h2 className="font-title text-xl">참가 선수</h2>
          <span className="font-bold">
            <span className="gold">{players.length}</span>
            <span className="muted"> / {MAX_PLAYERS}</span>
          </span>
        </div>
        <ul className="grid grid-cols-2 gap-2">
          {players.map((p, i) => {
            const me = p.user_id === userId
            return (
              <li
                key={p.user_id}
                className={`rounded-xl px-3 py-2 border ${me ? 'border-[var(--gold)]' : 'border-[var(--line)]'} bg-[var(--field)]`}
              >
                <span className="muted text-xs mr-1">{i + 1}</span>
                <span className="font-bold">{p.nickname}</span>
                {isGm && (
                  <button
                    onClick={async () => setError(await gmKick(p.user_id))}
                    className="float-right text-xs muted hover:text-[var(--danger)]"
                    aria-label={`${p.nickname} 내보내기`}
                  >
                    ✕
                  </button>
                )}
                {me && (
                  <span className="block text-xs gold">
                    나 · <Chip size={12} /> {myChips}
                  </span>
                )}
              </li>
            )
          })}
        </ul>
        {isGm && (
          <div role="radiogroup" aria-label="대회 규모" className="grid grid-cols-2 gap-2">
            {(
              [
                [32, '32강', '10라운드 · 약 1시간 50분\n포스터 대진 32팀'],
                [16, '16강', '6라운드 · 약 1시간\n무작위 16팀'],
              ] as const
            ).map(([n, title, sub]) => (
              <button
                key={n}
                role="radio"
                aria-checked={size === n}
                onClick={() => setSize(n)}
                className={`btn ${size === n ? 'btn-gold' : 'btn-ghost'} flex flex-col items-center gap-0.5 !py-2`}
              >
                <span className="font-title text-xl leading-none">{title}</span>
                <span className="text-xs font-normal whitespace-pre-line">{sub}</span>
              </button>
            ))}
          </div>
        )}
        {isGm && (
          <div className="rounded-xl border border-dashed border-[var(--gold)] p-2 space-y-1.5">
            <p className="text-sm font-bold">🎮 {gmPlaying ? '내 선수 닉네임' : '게임마스터도 선수로 참가'}</p>
            <div className="flex gap-2">
              <input
                className="input flex-1 min-w-0"
                maxLength={12}
                placeholder="경기장에서 쓸 이름"
                value={gmName ?? myNickname}
                onChange={(e) => setGmName(e.target.value)}
              />
              <button
                disabled={!(gmName ?? myNickname).trim() || (gmPlaying && (gmName ?? myNickname) === myNickname)}
                onClick={gmJoin}
                className="btn btn-gold shrink-0 !px-3 text-sm"
              >
                {gmPlaying ? '바꾸기' : '참가'}
              </button>
            </div>
            <p className="text-xs muted">
              {gmPlaying ? '선수에서 빠지려면 명단에서 내 이름의 ✕ 를 누르세요.' : '진행 버튼은 그대로 쓰고 칩·배팅·예측도 함께 합니다. 공정하게 상황실(숨은 전력·선수 정보)은 볼 수 없어요.'}
            </p>
          </div>
        )}
        {isGm && canFill && botNames && (
          <div className="space-y-1">
            <p className="text-sm font-bold">총인원</p>
            <div role="radiogroup" aria-label="총인원" className="grid grid-cols-5 gap-1.5">
              {[6, 7, 8, 9, 10].map((t) => (
                <button
                  key={t}
                  role="radio"
                  aria-checked={target === t}
                  disabled={t < minTotal}
                  onClick={() => pickTotal(t)}
                  className={`btn ${target === t ? 'btn-gold' : 'btn-ghost'} !py-1.5 !px-0 text-sm`}
                >
                  {t}명
                </button>
              ))}
            </div>
            <div role="radiogroup" aria-label="🤖 난이도" className="grid grid-cols-3 gap-2">
              {(['쉬움', '보통', '어려움'] as const).map((label, i) => (
                <button
                  key={label}
                  role="radio"
                  aria-checked={botLevel === i + 1}
                  onClick={() => setBotLevel(i + 1)}
                  className={`btn ${botLevel === i + 1 ? 'btn-gold' : 'btn-ghost'} !py-1.5 text-sm`}
                >
                  {label}
                </button>
              ))}
            </div>
            {botNames.map((n, i) => (
              <label key={i} className="flex items-center gap-2">
                <span className="text-sm w-12 shrink-0">🤖 {i + 1}</span>
                <input
                  value={n}
                  maxLength={10}
                  placeholder={`봇${i + 1} (비우면 자동)`}
                  onChange={(e) => setBotNames(botNames.map((x, j) => (j === i ? e.target.value : x)))}
                  className="input flex-1 min-w-0"
                />
              </label>
            ))}
            <div className="grid grid-cols-2 gap-2">
              <button onClick={() => setBotNames(null)} className="btn btn-ghost">
                취소
              </button>
              <button onClick={fill} disabled={botsNeeded < 1} className="btn btn-gold">
                🤖 {botsNeeded}명 채우기
              </button>
            </div>
          </div>
        )}
        {isGm && canFill && !botNames && (
          <button onClick={openNames} className="btn btn-ghost w-full">
            🤖 {botsNeeded > 0 ? `부족한 인원 채우기 (${botsNeeded}명)` : '더 채우기 (최대 10명)'}
            <span className="block text-xs font-normal muted">게임마스터도 선수로 함께 합니다 (상황실은 닫혀요)</span>
          </button>
        )}
        {isGm ? (
          <button
            disabled={players.length < MIN_PLAYERS}
            onClick={async () => setError(await startGame(size))}
            className="btn btn-gold w-full"
          >
            {players.length < MIN_PLAYERS ? `${MIN_PLAYERS}명 이상 모이면 시작할 수 있습니다` : `🏟️ 킥오프! ${size}강 시작`}
          </button>
        ) : (
          <button onClick={leaveRoom} className="btn btn-ghost w-full">
            나가기
          </button>
        )}
        {error && <p className="text-[var(--danger)] text-sm">{error}</p>}
        <button onClick={() => setShowRules(true)} className="btn btn-ghost w-full">
          📖 처음이라면 규칙 보기 (1분)
        </button>
      </section>

      <Chat />
    </div>
  )
}
