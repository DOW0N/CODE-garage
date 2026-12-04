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
export default function Bracket() {
  const { room, matches, myPrediction } = useRoomStore()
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
      {STAGES.filter(([stage]) => stage !== 'R32' || room?.teams.length !== 16).map(([stage, count]) => {
        const list = matches.filter((m) => m.stage === stage)
        return (
          <div key={stage}>
            <h3 className="font-bold text-sm gold mb-1">{STAGE_NAMES[stage]}</h3>
            <ul className="grid grid-cols-2 gap-1.5 text-xs">
              {Array.from({ length: count }, (_, i) => {
                const m = list.find((x) => x.slot === i + 1)
                return (
                  <li key={i} className="rounded-lg bg-[var(--field)] border border-[var(--line)] p-1.5 min-h-[44px]">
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
    </section>
  )
}
