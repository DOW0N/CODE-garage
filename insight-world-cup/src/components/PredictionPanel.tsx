import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { roundOffset } from '../types/match'
import { CHANGE_COST, CHANGE_ROUND, PREDICTION_RANGE, NO_PREDICTION_PENALTY } from '../types/prediction'

// 최종 예측: 우승국 + 3위. 32강 버전은 16강 시작 전, 16강 버전은 8강 하프타임까지 무료. 4강 전반 전에 변경(항목당 3칩)
export default function PredictionPanel() {
  // App 에서 key={라운드} 로 그려서, 라운드가 바뀌면 고른 값과 "저장했습니다" 안내가 처음부터 다시 시작된다
  const { room, matches, myPrediction, myChips, setPrediction } = useRoomStore()
  const [picked, setChampion] = useState(myPrediction?.champion ?? '')
  const [pickedThird, setThird] = useState(myPrediction?.third ?? '')
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)
  const [busy, setBusy] = useState(false) // 서버 응답이 늦어도 눌렀다는 걸 보여 준다
  // 팀마다 맞히면 받는 점수 (인기 없는 팀일수록 큼, 서버 053)
  const [pts, setPts] = useState<Record<string, { champ: number; third: number }>>({})
  const roomId = room?.id
  useEffect(() => {
    if (!roomId) return
    void supabase.rpc('prediction_points', { p_room: roomId }).then(({ data }) =>
      setPts(Object.fromEntries(((data ?? []) as { code: string; champ: number; third: number }[]).map((r) => [r.code, { champ: Number(r.champ), third: Number(r.third) }]))),
    )
  }, [roomId])
  if (!room) return null

  const short = roundOffset(room) > 0 // 16강 버전
  // 무료 예측: 32강 버전 1~4라운드(16강 시작 전), 16강 버전 8강 라운드 하프타임까지 (서버 042)
  const firstWindow = room.round <= (short ? 7 : 4) && room.stage !== 'done' && !(short && room.round === 7 && room.stage === 'result')
  const changeWindow = room.round === CHANGE_ROUND && room.stage === 'pre'
  const open = firstWindow || changeWindow

  // 아직 탈락하지 않은 나라
  const losers = new Set(matches.filter((m) => m.winner).map((m) => (m.winner === m.home ? m.away : m.home)))
  const alive = room.teams.filter((c) => !losers.has(c))
  // 이미 탈락한 나라는 고르지 않은 것으로 본다
  const champion = alive.includes(picked) ? picked : ''
  const third = alive.includes(pickedThird) ? pickedThird : ''
  const cost = changeWindow
    ? (champion !== myPrediction?.champion ? CHANGE_COST : 0) + (third !== myPrediction?.third ? CHANGE_COST : 0)
    : 0

  const save = async () => {
    setBusy(true)
    const err = await setPrediction(champion, third)
    setBusy(false)
    setError(err)
    setSaved(!err)
  }

  const select = (value: string, onChange: (v: string) => void, kind: 'champ' | 'third') => (
    <select
      className="input"
      value={value}
      onChange={(e) => {
        onChange(e.target.value)
        setSaved(false)
      }}
    >
      <option value="">선택하세요</option>
      {alive.map((c) => (
        <option key={c} value={c}>
          {COUNTRIES[c].name}
          {pts[c] ? ` (맞히면 +${pts[c][kind]})` : ''}
        </option>
      ))}
    </select>
  )

  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-xl">🏆 최종 예측</h2>
      <p className="text-sm">
        내 예측: {myPrediction ? `🏆 ${COUNTRIES[myPrediction.champion].name} · 🥉 ${COUNTRIES[myPrediction.third].name}` : '없음'}
      </p>

      {open ? (
        <>
          <p className="text-sm muted">
            {firstWindow
              ? `${short ? '8강 하프타임 배팅까지' : '16강 시작 전까지'} 무료로 몇 번이든 바꿀 수 있습니다. 예측하지 않으면 ${short ? '4강' : '16강'} 시작 때 −${NO_PREDICTION_PENALTY}칩. 맞히면 인기 없는 팀일수록 점수가 큽니다 (우승국 ${PREDICTION_RANGE.champion}점, 3위 ${PREDICTION_RANGE.third}점, 팀 이름 옆 숫자). 3위로 찍은 팀이 4강에만 올라도 그 점수의 40% (4강 전에 바꾸면 절반, 부분 점수 없음).`
              : `4강 시작 전 마지막 변경 기회입니다. 바꾸는 항목당 ${CHANGE_COST}칩, 그대로 두면 무료. 바꾼 항목은 맞혀도 점수가 절반입니다 (팀 이름 옆 숫자의 절반).`}
          </p>
          <label className="block text-sm">
            🏆 우승국
            {select(champion, setChampion, 'champ')}
          </label>
          <label className="block text-sm">
            🥉 3위
            {select(third, setThird, 'third')}
          </label>
          <button disabled={busy || !champion || !third || champion === third || cost > myChips} onClick={save} className="btn btn-gold w-full">
            {busy ? '저장 중...' : myPrediction ? '예측 바꾸기' : '예측 저장'}
            {cost > 0 && ` (−${cost}칩)`}
          </button>
          {champion && champion === third && <p className="text-sm text-[var(--danger)]">우승국과 3위는 서로 달라야 합니다.</p>}
          {saved && <p className="text-sm gold">저장했습니다.</p>}
          {error && <p className="text-sm text-[var(--danger)]">{error}</p>}
        </>
      ) : (
        room.stage !== 'done' && (
          <p className="text-sm muted">
            {room.round < CHANGE_ROUND
              ? `다음 변경 기회: ${CHANGE_ROUND - roundOffset(room)}라운드(4강) 전반 전 배팅 시간`
              : '최종 예측이 확정되었습니다.'}
          </p>
        )
      )}
    </section>
  )
}
