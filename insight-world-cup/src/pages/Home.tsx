import { useState } from 'react'
import { useRoomStore } from '../store/roomStore'

// 시작 화면(포스터) → 참가 화면(방 코드 + 닉네임 / 게임마스터 방 만들기)
export default function Home() {
  const { createRoom, joinRoom } = useRoomStore()
  const [started, setStarted] = useState(false)
  const [code, setCode] = useState('')
  const [nickname, setNickname] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const run = async (action: () => Promise<string | null>) => {
    setBusy(true)
    setError(await action())
    setBusy(false)
  }

  if (!started)
    return (
      <div className="min-h-screen bg-[#0b1430] flex flex-col items-center">
        <div className="relative w-full max-w-md">
          <img src="/poster.jpg" alt="Insight World Cup 포스터" className="w-full" />
          <span className="poster-glint" aria-hidden="true" />
        </div>
        <div className="sticky bottom-0 w-full max-w-md p-4 bg-gradient-to-t from-[#0b1430] via-[#0b1430]/90 to-transparent">
          <button onClick={() => setStarted(true)} className="btn btn-gold w-full text-lg font-title">
            게임 시작하기
          </button>
        </div>
      </div>
    )

  return (
    <div className="p-4 pt-14 max-w-md mx-auto space-y-4">
      <header className="text-center space-y-1">
        <img src="/mascot.png" alt="Insight World Cup 마스코트" className="w-24 h-24 mx-auto rounded-full ring-4 ring-[var(--gold)] shadow-lg" />
        <p className="text-xs tracking-[0.3em] gold">★ ★ ★ ★ ★</p>
        <h1 className="font-title text-4xl leading-tight">
          <span className="gold">INSIGHT</span>
          <br />
          WORLD CUP
        </h1>
        <p className="muted text-sm">정보를 모으고, 해석하고, 승리를 예측하라!</p>
      </header>

      <section className="panel space-y-3">
        <h2 className="font-title text-xl">⚽ 플레이어로 참가</h2>
        <label className="block text-sm space-y-1">
          <span className="muted">방 코드</span>
          <input
            className="input text-2xl tracking-[0.4em] text-center font-bold"
            placeholder="000000"
            inputMode="numeric"
            maxLength={6}
            value={code}
            onChange={(e) => setCode(e.target.value)}
          />
        </label>
        <label className="block text-sm space-y-1">
          <span className="muted">닉네임 (12자 이하)</span>
          <input
            className="input"
            placeholder="경기장에서 쓸 이름"
            maxLength={12}
            value={nickname}
            onChange={(e) => setNickname(e.target.value)}
          />
        </label>
        <button disabled={busy} onClick={() => run(() => joinRoom(code, nickname))} className="btn btn-gold w-full">
          참가하기
        </button>
      </section>

      <section className="panel space-y-2">
        <h2 className="font-title text-xl">🟨 게임마스터</h2>
        <p className="muted text-sm">방을 만들고 경기를 진행합니다. 다시 들어올 때는 방 코드만 입력하고 참가하기를 누르세요.</p>
        <button disabled={busy} onClick={() => run(createRoom)} className="btn btn-ghost w-full">
          방 만들기
        </button>
      </section>

      {error && <p className="panel !py-2 text-[var(--danger)] text-sm">{error}</p>}
    </div>
  )
}
