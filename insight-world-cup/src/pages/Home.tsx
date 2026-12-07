import { useEffect, useRef, useState } from 'react'
import Account from '../components/Account'
import DevStats from '../components/DevStats'
import Leaderboard from '../components/Leaderboard'
import MyHistory from '../components/MyHistory'
import PublicRooms from '../components/PublicRooms'
import { finishGoogleRedirect, loadAccount, type MyAccount } from '../lib/account'
import { supabase } from '../lib/supabase'
import { useBack } from '../lib/useBack'
import { DEV_KEY, useRoomStore } from '../store/roomStore'

// 시작 화면(포스터) → 참가 화면(방 코드 + 닉네임 / 게임마스터 방 만들기)
export default function Home() {
  const { createRoom, joinRoom, isDev } = useRoomStore()
  // 초대 링크(?code=123456)로 열면 방 코드를 채운 참가 화면부터. 주소창의 코드는 바로 지운다
  const [invited] = useState(() => {
    const c = new URLSearchParams(location.search).get('code')
    if (c) history.replaceState(history.state, '', location.pathname)
    return c && /^\d{6}$/.test(c) ? c : ''
  })
  // 구글 연결에서 돌아왔으면 결과 안내를 참가 화면에 보여 준다
  const [googleMsg] = useState(() => finishGoogleRedirect())
  const [started, setStarted] = useState(!!invited || !!googleMsg)
  useBack(started, () => {
    setStarted(false) // 뒤로가기: 참가 화면 → 포스터
    return false
  })
  const [code, setCode] = useState(invited)
  const [nickname, setNickname] = useState('')
  const [error, setError] = useState<string | null>(googleMsg)
  const [busy, setBusy] = useState(false)
  // 회원 계정 (서버 043): 닉네임을 랭킹 닉네임으로 미리 채운다. 구글에서 돌아와 닉네임이 없으면 계정 창을 연다
  const [account, setAccount] = useState<MyAccount | null>(null)
  const [panel, setPanel] = useState<'account' | 'ranking' | 'history' | 'stats' | null>(null)
  useEffect(() => {
    void loadAccount().then((a) => {
      setAccount(a)
      if (a?.display_name) setNickname((n) => n || a.display_name!)
      if (a?.is_member && !a.display_name) setPanel('account')
    })
  }, [])
  // 개발자 모드: 포스터의 축구공을 빠르게 5번 누르면 마스터 코드 입력창
  const taps = useRef<number[]>([])
  const [devOpen, setDevOpen] = useState(false)
  const [devCode, setDevCode] = useState('')
  const [devMsg, setDevMsg] = useState<string | null>(null)
  const tapBall = () => {
    const now = Date.now()
    taps.current = [...taps.current.filter((t) => now - t < 3000), now]
    if (taps.current.length >= 5) {
      taps.current = []
      setDevMsg(null)
      setDevOpen(true)
    }
  }
  const unlock = async () => {
    const { data, error } = await supabase.rpc('dev_unlock', { p_code: devCode })
    setDevCode('')
    if (error) return setDevMsg(error.message)
    if (!data) return setDevMsg('코드가 맞지 않습니다.')
    sessionStorage.setItem(DEV_KEY, '1')
    useRoomStore.setState({ isDev: true })
    setDevOpen(false)
  }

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
          {/* 포스터 속 축구공 자리 (WORLD CUP 글자 아래) */}
          <button
            onClick={tapBall}
            tabIndex={-1}
            aria-label="축구공"
            className="absolute left-[50.3%] top-[74.7%] w-[13%] aspect-square -translate-x-1/2 -translate-y-1/2 rounded-full"
          />
        </div>
        {devOpen && (
          <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4" role="dialog" aria-label="개발자 모드">
            <form
              className="cctv w-full max-w-xs space-y-2"
              onSubmit={(e) => {
                e.preventDefault()
                unlock()
              }}
            >
              <p className="font-bold">🛠 마스터 코드</p>
              <input type="password" autoFocus className="input" value={devCode} onChange={(e) => setDevCode(e.target.value)} />
              {devMsg && <p className="cctv-red">{devMsg}</p>}
              <div className="flex gap-2">
                <button type="button" onClick={() => setDevOpen(false)} className="cctv-btn flex-1">
                  닫기
                </button>
                <button disabled={!devCode} className="cctv-btn flex-1">
                  확인
                </button>
              </div>
            </form>
          </div>
        )}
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

      <div className="grid grid-cols-3 gap-2">
        <button onClick={() => setPanel('account')} className="btn btn-ghost text-sm truncate !px-2">
          👤 {account?.is_member ? (account.display_name ?? '내 계정') : '로그인 · 가입'}
        </button>
        <button onClick={() => setPanel('ranking')} className="btn btn-ghost text-sm !px-2">
          🏅 랭킹
        </button>
        <button onClick={() => setPanel('history')} className="btn btn-ghost text-sm !px-2">
          📈 내 전적
        </button>
      </div>
      {panel === 'account' && (
        <Account
          onClose={() => setPanel(null)}
          onChange={(a) => {
            setAccount(a)
            if (a?.display_name) setNickname(a.display_name)
          }}
        />
      )}
      {panel === 'ranking' && <Leaderboard onClose={() => setPanel(null)} />}
      {isDev && (
        <button onClick={() => setPanel('stats')} className="btn btn-ghost w-full text-sm">
          📊 운영 통계 (개발자 모드)
        </button>
      )}
      {panel === 'stats' && <DevStats onClose={() => setPanel(null)} />}
      {panel === 'history' && <MyHistory member={!!account?.is_member} onClose={() => setPanel(null)} />}

      <section className="panel space-y-3">
        <h2 className="font-title text-xl">⚽ 플레이어로 참가</h2>
        {invited && <p className="text-sm gold">🔗 초대받은 방입니다. 닉네임만 넣고 참가하세요!</p>}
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

      <PublicRooms
        busy={busy}
        onJoin={(c) => {
          setCode(c)
          if (!nickname.trim()) return setError('닉네임을 먼저 넣고 참가를 눌러 주세요. (위 "플레이어로 참가"에 방 코드를 채워 두었어요)')
          void run(() => joinRoom(c, nickname))
        }}
      />

      <section className="panel space-y-2">
        <h2 className="font-title text-xl">🟨 게임마스터</h2>
        <p className="muted text-sm">방을 만들고 경기를 진행합니다. 다시 들어올 때는 방 코드만 입력하고 참가하기를 누르세요.</p>
        <button disabled={busy} onClick={() => run(createRoom)} className="btn btn-ghost w-full">
          방 만들기
        </button>
      </section>

      {error && <p className={`panel !py-2 text-sm ${error.startsWith('✅') ? 'gold' : 'text-[var(--danger)]'}`}>{error}</p>}
    </div>
  )
}
