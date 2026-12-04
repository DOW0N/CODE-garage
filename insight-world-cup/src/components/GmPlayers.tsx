import { useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'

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

// 게임마스터 상황실: 플레이어별 칩·정보 카드·예측·점수·이번 라운드 배팅 (서버가 게임마스터에게만 보내 준다)
export default function GmPlayers() {
  const room = useRoomStore((s) => s.room)
  const [rows, setRows] = useState<Row[]>([])
  const [show, setShow] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)
  const done = room?.stage === 'done' // 끝나면 적중 여부는 최종 순위표에서 본다

  // 단계가 바뀔 때, 그리고 배팅 시간 중 카드 구매·배팅이 보이도록 10초마다 다시 읽는다
  useEffect(() => {
    const t = setInterval(() => setTick((n) => n + 1), 10_000)
    return () => clearInterval(t)
  }, [])
  useEffect(() => {
    if (!room) return
    supabase.rpc('gm_players', { p_room: room.id }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [room?.id, room?.round, room?.stage, tick]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <section className="panel space-y-2">
      <div className="flex justify-between items-center">
        <h2 className="font-title text-xl">🎛️ 플레이어 현황</h2>
        <button onClick={() => setTick(tick + 1)} className="btn btn-ghost !py-1 !px-2 text-xs">
          🔄 새로고침
        </button>
      </div>
      <p className="text-xs muted">
        칩·카드·예측은 각자 비밀입니다. 플레이어에게 보여 주지 마세요. 10초마다 자동으로 갱신되고, 이름을 누르면 카드 내용이 보입니다.
      </p>
      {error && <p className="text-[var(--danger)] text-sm">{error}</p>}
      <ul className="space-y-1.5">
        {rows.map((r) => (
          <li key={r.nickname} className="rounded-xl bg-[var(--field)] border border-[var(--line)] p-2 text-sm">
            <button
              onClick={() => setShow(show === r.nickname ? null : r.nickname)}
              aria-expanded={show === r.nickname}
              className="w-full text-left"
            >
              <div className="flex justify-between items-baseline">
                <span className="font-bold underline decoration-dotted">{r.nickname}</span>
                <span>
                  <span className="font-title text-lg gold">{Number(r.score)}점</span>
                  {Number(r.champ_left) + Number(r.third_left) > 0 && (
                    <span className="text-xs muted">
                      {' '}
                      + 대기{' '}
                      {[Number(r.champ_left) > 0 && `🏆${Number(r.champ_left)}`, Number(r.third_left) > 0 && `🥉${Number(r.third_left)}`]
                        .filter(Boolean)
                        .join('·')}
                    </span>
                  )}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-2 text-xs mt-0.5">
                <span>🪙 칩 {Number(r.chips)}</span>
                <span>
                  🕵️ 카드 S{r.s_cards}·A{r.a_cards}·B{r.b_cards} ({Number(r.invested)}칩)
                </span>
                <span>
                  🏆 {name(r.champion)} {r.champion && Number(r.champ_left) === 0 && !done && '✗ 탈락'}
                </span>
                <span>
                  🥉 {name(r.third)} {r.third && Number(r.third_left) === 0 && !done && '✗ 탈락'}
                </span>
                <span className="col-span-2 muted">👟 이번 라운드 배팅: {r.round_bets ?? '없음'}</span>
              </div>
            </button>
            {show === r.nickname && (
              <div className="mt-1.5 text-xs border-t border-[var(--line)] pt-1.5">
                {r.cards.length ? (
                  <ul className="list-disc pl-4 space-y-0.5">
                    {r.cards.map((c, i) => (
                      <li key={i}>{c}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted">가진 카드 없음</p>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
