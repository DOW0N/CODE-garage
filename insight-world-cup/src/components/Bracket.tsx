import { useRef, useState } from 'react'
import { COUNTRIES } from '../data/countries'
import { useRoomStore } from '../store/roomStore'
import { STAGE_NAMES, type Match, type Stage } from '../types/match'

// 각 단계의 경기 수
const STAGES: [Stage, number][] = [
  ['R32', 16],
  ['R16', 8],
  ['QF', 4],
  ['SF', 2],
  ['3P', 1],
  ['F', 1],
]

// 대진표: 경기가 진행될수록 승리팀이 올라간다. 내가 예측한 우승국은 금색, 3위는 동색으로 표시
// 확대: ➖➕ 버튼 또는 두 손가락으로 벌리기. 내 우승 예측 팀이 지나온 경기는 금색 테두리 + 위에 경로 요약
const ZOOM_MIN = 0.8
const ZOOM_MAX = 2.2
export default function Bracket() {
  const { room, matches, myPrediction } = useRoomStore()
  const [zoom, setZoom] = useState(1)
  const clamp = (z: number) => Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(z * 100) / 100))
  const pinch = useRef<{ d: number; z: number } | null>(null)
  const dist = (t: React.TouchList) => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY)
  const champ = myPrediction?.champion
  const path = champ ? matches.filter((m) => m.stage !== '3P' && (m.home === champ || m.away === champ)) : []
  const mark = (code: string) =>
    code === myPrediction?.champion ? 'ring-2 ring-[var(--gold)]' : code === myPrediction?.third ? 'ring-2 ring-[#cd7f32]' : ''

  const Side = ({ m, code }: { m: Match; code: string }) => (
    <span
      className={`flex items-center gap-1 rounded px-1 ${mark(code)} ${m.winner && m.winner !== code ? 'opacity-40' : ''} ${m.winner === code ? 'font-bold text-[var(--win)]' : ''}`}
    >
      <span className={`fi fi-${COUNTRIES[code].flag} rounded-sm`} aria-hidden="true" />
      <span className="truncate">{COUNTRIES[code].name}</span>
    </span>
  )

  return (
    <section className="panel space-y-3">
      <h2 className="font-title text-xl">🗺️ 대진표</h2>
      {myPrediction && (
        <p className="text-xs muted">
          <span className="inline-block w-3 h-3 rounded-sm ring-2 ring-[var(--gold)] align-middle mr-1" />내 우승 예측{' '}
          <span className="inline-block w-3 h-3 rounded-sm ring-2 ring-[#cd7f32] align-middle mx-1" />내 3위 예측
        </p>
      )}
      {champ && path.length > 0 && (
        <p className="text-xs rounded-lg border border-[var(--gold)] p-1.5">
          <span className="gold font-bold">🏆 {COUNTRIES[champ].name} 경로</span>{' '}
          {path.map((m) => `${STAGE_NAMES[m.stage]} ${!m.winner ? '⏳' : m.winner === champ ? '✅' : '❌'}`).join(' → ')}
        </p>
      )}
      <div className="flex items-center justify-end gap-1.5 text-sm">
        <span className="muted text-xs mr-auto">두 손가락으로 벌려 확대</span>
        <button onClick={() => setZoom(clamp(zoom - 0.2))} className="btn btn-ghost !px-2.5 !py-1" aria-label="축소">
          ➖
        </button>
        <button onClick={() => setZoom(1)} className="btn btn-ghost !px-2 !py-1 tabular-nums text-xs" aria-label="원래 크기">
          {Math.round(zoom * 100)}%
        </button>
        <button onClick={() => setZoom(clamp(zoom + 0.2))} className="btn btn-ghost !px-2.5 !py-1" aria-label="확대">
          ➕
        </button>
      </div>
      <div
        className="overflow-auto max-h-[68vh] -mx-1 px-1 space-y-3"
        style={{ touchAction: 'pan-x pan-y' }}
        onTouchStart={(e) => {
          if (e.touches.length === 2) pinch.current = { d: dist(e.touches), z: zoom }
        }}
        onTouchMove={(e) => {
          if (e.touches.length === 2 && pinch.current) setZoom(clamp((pinch.current.z * dist(e.touches)) / pinch.current.d))
        }}
        onTouchEnd={() => (pinch.current = null)}
      >
      <div className="space-y-3" style={{ zoom }}>
      {STAGES.filter(([stage]) => stage !== 'R32' || room?.teams.length !== 16).map(([stage, count]) => {
        const list = matches.filter((m) => m.stage === stage)
        return (
          <div key={stage}>
            <h3 className="font-bold text-sm gold mb-1">{STAGE_NAMES[stage]}</h3>
            <ul className="grid grid-cols-2 gap-1.5 text-xs">
              {Array.from({ length: count }, (_, i) => {
                const m = list.find((x) => x.slot === i + 1)
                return (
                  <li
                    key={i}
                    className={`rounded-lg bg-[var(--field)] border p-1.5 min-h-[44px] ${m && champ && (m.home === champ || m.away === champ) ? 'border-[var(--gold)] shadow-[0_0_10px_rgba(232,184,74,0.5)]' : 'border-[var(--line)]'}`}
                  >
                    {m ? (
                      <div className="grid grid-cols-[1fr_auto] gap-x-1 items-center">
                        <Side m={m} code={m.home} />
                        <span className="tabular-nums font-bold">{m.ft_home ?? ''}</span>
                        <Side m={m} code={m.away} />
                        <span className="tabular-nums font-bold">{m.ft_away ?? ''}</span>
                      </div>
                    ) : (
                      <span className="muted">미정</span>
                    )}
                  </li>
                )
              })}
            </ul>
          </div>
        )
      })}
      </div>
      </div>
    </section>
  )
}
