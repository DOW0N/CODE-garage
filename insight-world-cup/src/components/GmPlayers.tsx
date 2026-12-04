import { Fragment, useEffect, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { supabase } from '../lib/supabase'
import { useRoomStore } from '../store/roomStore'

type Row = {
  nickname: string
  chips: number
  invested: number
  pick_hits: number
  champion: string | null
  third: string | null
  score: number
  s_cards: number
  a_cards: number
  b_cards: number
  cards: string[]
}

// 게임마스터 전용 관리자 모드: 플레이어별 칩·정보 카드·예측·점수 (서버가 게임마스터에게만 보내 준다)
export default function GmPlayers() {
  const room = useRoomStore((s) => s.room)
  const [open, setOpen] = useState(false)
  const [rows, setRows] = useState<Row[]>([])
  const [show, setShow] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0) // 🔄 누르면 다시 읽기

  useEffect(() => {
    if (!open || !room) return
    supabase.rpc('gm_players', { p_room: room.id }).then(({ data, error }) => {
      setError(error?.message ?? null)
      setRows((data ?? []) as Row[])
    })
  }, [open, room?.id, room?.round, room?.stage, tick]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div>
      <button onClick={() => setOpen(!open)} className="btn btn-ghost text-sm w-full">
        {open ? '🔒 플레이어 현황 닫기' : '🔒 플레이어 현황 보기 (관리자 모드)'}
      </button>
      {open && (
        <div className="mt-2 text-xs space-y-1">
          <button onClick={() => setTick(tick + 1)} className="btn btn-ghost !py-1 text-xs w-full">
            🔄 새로고침 (단계가 바뀌면 자동)
          </button>
          <p className="muted">칩·카드는 각자 비밀입니다. 플레이어에게 보여 주지 마세요. 이름을 누르면 카드 내용이 보입니다.</p>
          {error && <p className="text-[var(--danger)]">{error}</p>}
          <table className="w-full">
            <thead className="muted">
              <tr>
                <th className="text-left">닉네임</th>
                <th>칩</th>
                <th>카드 S·A·B</th>
                <th>승패</th>
                <th className="text-left">🏆 · 🥉</th>
                <th className="text-right">점수</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <Fragment key={r.nickname}>
                  <tr className="cursor-pointer" onClick={() => setShow(show === r.nickname ? null : r.nickname)}>
                    <td className="font-bold underline decoration-dotted">{r.nickname}</td>
                    <td className="text-center">{Number(r.chips)}</td>
                    <td className="text-center whitespace-nowrap">
                      {r.s_cards}·{r.a_cards}·{r.b_cards}
                      <span className="muted"> ({Number(r.invested)}칩)</span>
                    </td>
                    <td className="text-center">{r.pick_hits}</td>
                    <td className="whitespace-nowrap">
                      {r.champion ? `${COUNTRIES[r.champion].name} · ${COUNTRIES[r.third!].name}` : '없음'}
                    </td>
                    <td className="text-right font-bold">{Number(r.score)}</td>
                  </tr>
                  {show === r.nickname && (
                    <tr>
                      <td colSpan={6} className="pb-2">
                        {r.cards.length ? (
                          <ul className="list-disc pl-4 space-y-0.5">
                            {r.cards.map((c, i) => (
                              <li key={i}>{c}</li>
                            ))}
                          </ul>
                        ) : (
                          <p className="muted">가진 카드 없음</p>
                        )}
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
