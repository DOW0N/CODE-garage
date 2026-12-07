import { useState } from 'react'
import { useRoomStore } from '../store/roomStore'
import { NO_PREDICTION_PENALTY } from '../types/prediction'

// 무료 예측 마지막 라운드인데 우승국·3위를 아직 안 골랐으면 배팅 시간마다 한 번씩 경고 팝업
// 마감: 32강 버전 4라운드(16강 시작 전), 16강 버전 7라운드(8강) 하프타임까지 (PredictionPanel firstWindow 와 같은 규칙)
// banner: 선수로 뛰는 게임마스터는 진행 도구를 가리지 않게 위쪽 띠로, 라운드마다 한 번만
export default function PredictWarning({ onPredict, banner = false }: { onPredict: () => void; banner?: boolean }) {
  const { room, myPrediction } = useRoomStore()
  const [closed, setClosed] = useState('')
  if (!room || room.phase !== 'playing') return null
  const short = room.teams.length === 16
  const last = room.round === (short ? 7 : 4) && (room.stage === 'pre' || room.stage === 'half' || (!short && room.stage === 'result'))
  const missing = !myPrediction?.champion || !myPrediction?.third
  const key = banner ? `${room.id}-${room.round}` : `${room.id}-${room.round}-${room.stage}`
  if (!last || !missing || closed === key) return null
  const until = short ? '8강 하프타임' : '16강 시작 전'

  if (banner)
    return (
      <div className="fixed top-2 inset-x-0 z-40 px-3 flex justify-center pointer-events-none" role="alert">
        <div className="panel !p-2 w-full max-w-md flex items-center gap-2 border-2 border-[var(--danger)] pointer-events-auto">
          <p className="flex-1 text-xs">
            ⚠️ <b>최종 예측</b>을 아직 안 했어요. <b className="gold">{until}</b>까지{!myPrediction && ` 안 고르면 −${NO_PREDICTION_PENALTY}칩`}
          </p>
          <button
            onClick={() => {
              setClosed(key)
              onPredict()
            }}
            className="btn btn-gold !px-2 !py-1 text-xs shrink-0"
          >
            예측하기
          </button>
          <button onClick={() => setClosed(key)} className="btn btn-ghost !px-2 !py-1 text-xs shrink-0" aria-label="닫기">
            ✕
          </button>
        </div>
      </div>
    )

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-center justify-center p-4" role="alertdialog" aria-label="최종 예측 경고">
      <div className="panel w-full max-w-xs text-center space-y-2 border-2 border-[var(--danger)]">
        <p className="text-4xl">⚠️</p>
        <p className="font-title text-xl">최종 예측을 아직 안 했어요!</p>
        <p className="text-sm">
          <b>🏆 우승국</b>과 <b>🥉 3위</b>를 <b className="gold">{until}</b>까지 골라야 해요.
        </p>
        {!myPrediction && (
          <p className="text-sm text-[var(--danger)] font-bold">안 고르면 칩 −{NO_PREDICTION_PENALTY} 감점, 예측 점수도 못 받아요.</p>
        )}
        <div className="flex gap-2 pt-1">
          <button onClick={() => setClosed(key)} className="btn btn-ghost flex-1">
            나중에
          </button>
          <button
            onClick={() => {
              setClosed(key)
              onPredict()
            }}
            className="btn btn-gold flex-1"
          >
            지금 예측하기
          </button>
        </div>
      </div>
    </div>
  )
}
