import { useEffect, useState } from 'react'
import { COUNTRIES, withNames } from '../data/countries'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'
import { roundOffset } from '../types/match'

type Row = {
  nickname: string
  chips: number
  invested: number
  champion: string | null
  third: string | null
  score: number
  champ_left: number
  third_left: number
  s_cards: number
  a_cards: number
  b_cards: number
  cards: string[]
  round_bets: string | null
}

const name = (code: string | null) => (code ? COUNTRIES[code].name : '-')
const STAGE_LABEL: Record<string, string> = { pre: '전반 전 배팅', half: '하프타임 배팅', result: '결과 확인', done: '대회 종료' }

// 게임마스터 상황실: CCTV 통제실 화면. 플레이어 한 명 = 카메라 한 대
// (칩·카드·예측·점수·이번 라운드 배팅은 서버가 게임마스터에게만 보내 준다)
export default function GmPlayers() {
  const room = useRoomStore((s) => s.room)
  const [rows, setRows] = useState<Row[]>([])
  const [show, setShow] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [manual, setManual] = useState(0) // 🔄 누른 횟수
  const done = room?.stage === 'done' // 끝나면 적중 여부는 최종 순위표에서 본다

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [])
  const every10s = Math.floor(now / 10_000) // 배팅 시간 중 카드 구매·배팅이 보이도록 10초마다 다시 읽는다
  useEffect(() => {
    if (!room) return
    supabase.rpc('gm_players', { p_room: room.id }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [room?.id, room?.round, room?.stage, every10s, manual]) // eslint-disable-line react-hooks/exhaustive-deps

  const clock = new Date(now).toLocaleTimeString('ko-KR', { hour12: false })
  return (
    <section className="cctv space-y-2 text-sm" aria-label="게임마스터 상황실">
      <div className="flex justify-between items-center border-b border-[#16301f] pb-1.5">
        <span className="font-bold">
          <span className="cctv-red cctv-rec" aria-hidden="true">
            ●
          </span>{' '}
          <span className="cctv-red">REC</span> 상황실
        </span>
        <span className="tabular-nums">{clock}</span>
      </div>
      <div className="flex justify-between items-center gap-2">
        <span>
          방 {room?.code} · <span className="cctv-amber">{room && room.round - roundOffset(room)}라운드</span> ·{' '}
          {STAGE_LABEL[room?.stage ?? ''] ?? ''}
        </span>
        <button onClick={() => setManual(manual + 1)} className="cctv-btn shrink-0 whitespace-nowrap">
          ⟳ 새로고침
        </button>
      </div>
      <p className="cctv-dim">// 기밀: 플레이어에게 보여 주지 마세요. 10초마다 자동 새로고침. 카메라를 누르면 보유 카드가 보입니다.</p>
      {error && <p className="cctv-red">!! {error}</p>}
      <ul className="space-y-1.5">
        {rows.map((r, i) => (
          <li key={r.nickname} className="cctv-cam">
            <button
              onClick={() => setShow(show === r.nickname ? null : r.nickname)}
              aria-expanded={show === r.nickname}
              className="w-full text-left"
            >
              <div className="flex justify-between items-baseline gap-2">
                <span className="truncate">
                  <span className="cctv-dim">카메라 {String(i + 1).padStart(2, '0')} ▸</span> <b className="text-base">{r.nickname}</b>
                </span>
                <span className="whitespace-nowrap">
                  <b className="text-lg tabular-nums">{Number(r.score)}</b>
                  <span className="cctv-dim">점</span>
                </span>
              </div>
              <p className="mt-1">
                🪙 칩 {Number(r.chips)} <span className="cctv-dim">·</span> 🕵️ 카드 S{r.s_cards}·A{r.a_cards}·B{r.b_cards}{' '}
                <span className="cctv-dim">({Number(r.invested)}칩)</span>
              </p>
              <p className="truncate">
                🏆 우승 예측: {name(r.champion)}{' '}
                {r.champion &&
                  !done &&
                  (Number(r.champ_left) > 0 ? (
                    <span className="cctv-dim">+{Number(r.champ_left)}점 대기</span>
                  ) : (
                    <span className="cctv-red">✗ 탈락</span>
                  ))}
              </p>
              <p className="truncate">
                🥉 3위 예측: {name(r.third)}{' '}
                {r.third &&
                  !done &&
                  (Number(r.third_left) > 0 ? (
                    <span className="cctv-dim">+{Number(r.third_left)}점 대기</span>
                  ) : (
                    <span className="cctv-red">✗ 탈락</span>
                  ))}
              </p>
              <p className="cctv-amber">👟 이번 라운드 배팅: {r.round_bets ? withNames(r.round_bets) : '없음'}</p>
            </button>
            {show === r.nickname && (
              <div className="mt-1.5 border-t border-[#16301f] pt-1.5">
                {r.cards.length ? (
                  <ul className="space-y-0.5">
                    {r.cards.map((c, k) => (
                      <li key={k}>&gt; {withNames(c)}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="cctv-dim">&gt; 보유 카드 없음</p>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
