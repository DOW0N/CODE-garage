import { useState } from 'react'
import Chat from '../components/Chat'
import Chip from '../components/Chip'
import Rules from '../components/Rules'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'
import { MAX_PLAYERS, MIN_PLAYERS } from '../types/player'

// 대기실: 방 코드 공유, 참가자 명패, 게임마스터의 게임 시작 버튼
export default function Lobby() {
  const { userId, room, players, myChips, leaveRoom, startGame, gmKick } = useRoomStore()
  const [error, setError] = useState<string | null>(null)
  const [showRules, setShowRules] = useState(false)
  const [size, setSize] = useState<16 | 32>(32) // 대회 규모 (게임마스터가 킥오프 때 고른다)
  if (!room) return null
  const isGm = room.gm_id === userId // 대기실은 화면 전환과 상관없이 게임마스터가 킥오프한다
  // 🤖 부족한 인원 채우기: 게임마스터도 플레이어로 들어가고, 6명이 될 때까지만 🤖 (서버 033)
  const gmPlaying = players.some((p) => p.user_id === userId)
  const botsNeeded = MIN_PLAYERS - players.length - (gmPlaying ? 0 : 1)
  const fill = async () => {
    const { error } = await supabase.rpc('gm_fill', { p_room: room.id })
    setError(error?.message ?? null)
    if (!error) useRoomStore.setState({ viewAsPlayer: true }) // 경기 화면은 플레이어로 (👀로 게임마스터 화면 전환)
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
        {isGm && botsNeeded > 0 && (
          <button onClick={fill} className="btn btn-ghost w-full">
            🤖 부족한 인원 채우기 ({botsNeeded}명)
            <span className="block text-xs font-normal muted">게임마스터도 플레이어로 함께 합니다</span>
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
