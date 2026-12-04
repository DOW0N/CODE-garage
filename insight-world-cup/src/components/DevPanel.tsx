import { useState } from 'react'
import { supabase } from '../lib/supabase'
import { DEV_KEY, useRoomStore } from '../store/roomStore'
import Intro from './Intro'

// 라운드 점프 목표 (서버 라운드 번호). 0: 한 단계만, 11: 대회 종료까지
const JUMPS: [string, number][] = [
  ['⏭ 다음', 0],
  ['8강', 7],
  ['4강', 8],
  ['결승', 10],
  ['🏁 종료', 11],
]

// 개발자 모드 (엔지니어링 모드): 마스터 코드를 넣은 기기에만 보이는 🛠 버튼
// 서버 함수(032)가 개발자인지 다시 확인하므로, 버튼이 보여도 다른 기기에서는 동작하지 않는다
export default function DevPanel() {
  const { isDev, room, userId, players, viewAsPlayer, createRoom } = useRoomStore()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [intro, setIntro] = useState(false)
  if (!isDev) return null
  const isGm = room?.gm_id === userId
  const amPlayer = players.some((p) => p.user_id === userId)

  const run = async (label: string, fn: () => Promise<string | null>) => {
    setBusy(true)
    setMsg(null)
    const e = await fn().catch((x: Error) => x.message)
    setMsg(e ? `✗ ${e}` : `✓ ${label}`)
    if (!e) setOpen(false) // 경기 화면을 가리지 않게, 잘 되면 메뉴를 닫는다 (실패하면 오류를 보여 주려고 열어 둔다)
    setBusy(false)
  }

  // 방 만들기 + 나와 가상 플레이어로 6명 채우기 → 대기실에서 32강/16강 고르고 킥오프
  const testRoom = async () => {
    const e = await createRoom()
    if (e) return e
    return fill(useRoomStore.getState().room?.id)
  }
  const fill = async (id?: string) => {
    const { error } = await supabase.rpc('dev_fill', { p_room: id })
    // 테스트 방에서는 나도 플레이어: 경기 화면을 플레이어로 보고(배팅·카드·예측), 진행은 🛠 점프로
    useRoomStore.setState({ viewAsPlayer: !error })
    return error?.message ?? null
  }

  // 게임마스터의 "바로 진행"을 목표 라운드의 전반 전 배팅 시간까지 반복한다
  const jump = async (target: number) => {
    for (let i = 0; i < 40; i++) {
      const { data: r } = await supabase.from('rooms').select('round, stage').eq('id', room!.id).single()
      if (!r || r.stage === 'done') return null
      if (i > 0 && (target === 0 || (r.round >= target && r.stage === 'pre'))) return null
      const { error } = await supabase.rpc('advance_game', { p_room: room!.id, p_round: r.round, p_stage: r.stage, p_force: true })
      if (error) return error.message
    }
    return null
  }

  const addChips = async () => {
    const { error } = await supabase.rpc('dev_chips', { p_room: room!.id, p_amount: 50 })
    if (error) return error.message
    const { data } = await supabase.from('player_chips').select('chips').eq('room_id', room!.id).maybeSingle()
    useRoomStore.setState({ myChips: Number(data?.chips ?? 0) })
    return null
  }

  const lock = async () => {
    const { error } = await supabase.rpc('dev_lock')
    if (error) return error.message
    sessionStorage.removeItem(DEV_KEY)
    useRoomStore.setState({ isDev: false }) // 테스트 방에서는 플레이어 화면 그대로 (🏠로 나가면 원래대로)
    return null
  }

  const playing = room?.phase === 'playing' && room.stage !== 'done'
  return (
    <>
      {intro && <Intro onDone={() => setIntro(false)} />}
      <button
        onClick={() => setOpen(!open)}
        className="fixed bottom-[calc(3.75rem+env(safe-area-inset-bottom))] left-2 z-40 rounded-full w-8 h-8 bg-black/70 text-sm opacity-70 shadow-lg ring-1 ring-[#3dff7a]/60"
        aria-label="개발자 모드"
        aria-expanded={open}
      >
        🛠
      </button>
      {open && <button aria-label="개발자 메뉴 닫기" onClick={() => setOpen(false)} className="fixed inset-0 z-30 cursor-default" />}
      {open && (
        // .cctv 의 position: relative 가 fixed 를 덮어쓰므로 바깥 div 로 고정한다. 🛠 오른쪽, 하단 메뉴 바로 위에 작게
        <div className="fixed bottom-[calc(3.75rem+env(safe-area-inset-bottom))] left-12 right-2 z-40 max-w-sm">
          <section className="cctv !p-1.5 space-y-1 text-xs" aria-label="개발자 모드 메뉴">
            <div className="flex flex-wrap gap-1">
              {!room && (
                <button disabled={busy} onClick={() => run('테스트 방을 만들었습니다', testRoom)} className="cctv-btn !px-1.5">
                  🧪 테스트 방 (나+가상 5명)
                </button>
              )}
              {room?.phase === 'lobby' && isGm && (
                <button disabled={busy} onClick={() => run('6명을 채웠습니다', () => fill(room.id))} className="cctv-btn !px-1.5">
                  🧪 가상으로 6명 채우기
                </button>
              )}
              {playing &&
                isGm &&
                JUMPS.filter(([, t]) => t === 0 || t > room.round).map(([label, t]) => (
                  <button
                    key={label}
                    disabled={busy}
                    onClick={() => run(`${label}(으)로 이동`, () => jump(t))}
                    className="cctv-btn !px-1.5"
                  >
                    {t === 0 || t === 11 ? label : `⏩ ${label}`}
                  </button>
                ))}
              {room && amPlayer && (
                <button disabled={busy} onClick={() => run('50칩 충전', addChips)} className="cctv-btn !px-1.5">
                  🪙 +50칩
                </button>
              )}
              {isGm && amPlayer && (
                <button
                  onClick={() => {
                    useRoomStore.setState({ viewAsPlayer: !viewAsPlayer })
                    setOpen(false)
                  }}
                  className="cctv-btn !px-1.5"
                >
                  👀 {viewAsPlayer ? 'GM 화면' : '플레이어 화면'}
                </button>
              )}
              <button
                onClick={() => {
                  setIntro(true)
                  setOpen(false)
                }}
                className="cctv-btn !px-1.5"
              >
                🎬 인트로
              </button>
              <button disabled={busy} onClick={() => run('개발자 모드를 껐습니다', lock)} className="cctv-btn !px-1.5">
                🔒 끄기
              </button>
            </div>
            {busy && <p className="cctv-amber">진행 중...</p>}
            {msg && <p className={msg.startsWith('✗') ? 'cctv-red' : ''}>{msg}</p>}
          </section>
        </div>
      )}
    </>
  )
}
