import { useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import {
  CHANGE_COST,
  CHANGE_ROUND,
  EARLY_BONUS,
  FIRST_PREDICTION_LAST_ROUND,
  NO_PREDICTION_PENALTY,
} from '../types/prediction'

// 최종 예측: 우승국 + 3위. 16강 시작 전 무료, 4강 전반 전에 변경(항목당 5칩)
export default function PredictionPanel() {
  // App 에서 key={라운드} 로 그려서, 라운드가 바뀌면 고른 값과 "저장했습니다" 안내가 처음부터 다시 시작된다
  const { room, matches, myPrediction, myChips, setPrediction } = useRoomStore()
  const [picked, setChampion] = useState(myPrediction?.champion ?? '')
  const [pickedThird, setThird] = useState(myPrediction?.third ?? '')
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)
  if (!room) return null

  const firstWindow = room.round <= FIRST_PREDICTION_LAST_ROUND && room.stage !== 'done'
  const changeWindow = room.round === CHANGE_ROUND && room.stage === 'pre'
  const open = firstWindow || changeWindow

  // 아직 탈락하지 않은 나라
  const losers = new Set(matches.filter((m) => m.winner).map((m) => (m.winner === m.home ? m.away : m.home)))
  const alive = Object.keys(COUNTRIES).filter((c) => !losers.has(c))
  // 이미 탈락한 나라는 고르지 않은 것으로 본다
  const champion = alive.includes(picked) ? picked : ''
  const third = alive.includes(pickedThird) ? pickedThird : ''
  const cost = changeWindow
    ? (champion !== myPrediction?.champion ? CHANGE_COST : 0) + (third !== myPrediction?.third ? CHANGE_COST : 0)
    : 0

  const save = async () => {
    const err = await setPrediction(champion, third)
    setError(err)
    setSaved(!err)
  }

  const select = (value: string, onChange: (v: string) => void) => (
    <select
      className="border rounded p-2 w-full"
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
        </option>
      ))}
    </select>
  )

  return (
    <section className="border rounded p-2 space-y-2">
      <h2 className="font-bold">최종 예측 (우승국 · 3위)</h2>
      <p className="text-sm">
        내 예측:{' '}
        {myPrediction
          ? `🏆 ${COUNTRIES[myPrediction.champion].name} · 🥉 ${COUNTRIES[myPrediction.third].name}`
          : '없음'}
      </p>

      {open ? (
        <>
          <p className="text-sm text-gray-600">
            {firstWindow
              ? `16강 시작 전까지 무료로 몇 번이든 바꿀 수 있습니다. 예측하지 않으면 16강 시작 때 −${NO_PREDICTION_PENALTY}칩. 이 예측을 끝까지 유지해서 맞히면 보너스 2배 (우승국 +${EARLY_BONUS.champion}, 3위 +${EARLY_BONUS.third}).`
              : `4강 시작 전 마지막 변경 기회입니다. 바꾸는 항목당 ${CHANGE_COST}칩, 그대로 두면 무료. 바꾼 항목은 맞혀도 보너스가 절반입니다.`}
          </p>
          <label className="block text-sm">
            🏆 우승국
            {select(champion, setChampion)}
          </label>
          <label className="block text-sm">
            🥉 3위
            {select(third, setThird)}
          </label>
          <button
            disabled={!champion || !third || champion === third || cost > myChips}
            onClick={save}
            className="bg-purple-600 text-white px-4 py-2 rounded w-full disabled:opacity-50"
          >
            {myPrediction ? '예측 바꾸기' : '예측 저장'}
            {cost > 0 && ` (−${cost}칩)`}
          </button>
          {champion && champion === third && <p className="text-sm text-red-600">우승국과 3위는 서로 달라야 합니다.</p>}
          {saved && <p className="text-sm text-green-700">저장했습니다.</p>}
          {error && <p className="text-sm text-red-600">{error}</p>}
        </>
      ) : (
        room.stage !== 'done' && (
          <p className="text-sm text-gray-600">
            {room.round < CHANGE_ROUND
              ? `다음 변경 기회: ${CHANGE_ROUND}라운드(4강) 전반 전 배팅 시간`
              : '최종 예측이 확정되었습니다.'}
          </p>
        )
      )}
    </section>
  )
}
