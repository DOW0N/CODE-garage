import type { PlayerView, SeatView } from '../game/radar.ts'
import { Person } from './Person.tsx'
import { Signal, SIGNAL_NAMES } from './Signal.tsx'

const ROW_NAMES = ['위쪽', '아래쪽']
const isMine = (s: SeatView, view: PlayerView) => view.player.seat === s.seat

function seatLabel(s: SeatView, view: PlayerView) {
  const name = `${ROW_NAMES[s.row]} ${s.slot}번 좌석${s.kind === 'pregnant' ? ', 임산부 배려석' : ''}`
  if (isMine(s, view)) return `${name}, 내 자리`
  if (s.who === null) return `${name}, 빈자리`
  return `${name}, ${SIGNAL_NAMES[s.signal]}, ${s.cues.join(', ')}${view.player.claim === s.who ? ', 찜함' : ''}`
}

type Props = { view: PlayerView; selected: number | null; onSelect: (seat: number) => void }

export function Car({ view, selected, onSelect }: Props) {
  const row = (r: 0 | 1) => {
    const priority = view.seats.filter(s => s.row === r && s.kind === 'priority')
    return (
      <div className={`seats row${r}`}>
        <div className="priority" role="img" aria-label={`노약자석 ${priority.length}석 중 ${priority.filter(s => s.who === null).length}석 비어 있음`}>
          {priority.map(s => <i key={s.seat} className={isMine(s, view) ? 'mine' : s.who === null ? '' : 'taken'} />)}
          <span>노약자</span>
        </div>
        {view.seats.filter(s => s.row === r && s.kind !== 'priority').map(s => (
          <button key={s.seat} className="seat" data-kind={s.kind} data-claim={s.who !== null && view.player.claim === s.who}
            aria-label={seatLabel(s, view)} aria-pressed={selected === s.seat} onClick={() => onSelect(s.seat)}>
            <Signal level={s.signal} />
            <span className="cushion" />
            {s.who !== null && <Person id={Math.max(0, s.who)} cues={s.cues} signal={s.signal} me={isMine(s, view)} />}
            {s.kind === 'pregnant' && <small>배려석</small>}
            {s.who !== null && view.player.claim === s.who && <em>찜</em>}
          </button>
        ))}
      </div>
    )
  }
  return (
    <section className="car" aria-label="객차">
      {row(0)}
      <div className="aisle">
        <span />
        {view.slotCounts.slice(1).map((count, i) => {
          const slot = i + 1
          const here = view.player.seat === null && view.player.slot === slot
          const others = count - (here ? 1 : 0)
          return (
            <div key={slot} className={here ? 'slot here' : 'slot'} role="img" aria-label={`손잡이 칸 ${slot}, ${here ? '나, ' : ''}다른 사람 ${others}명`}>
              {here && <span className="standing"><Person id={0} cues={[]} me /><b>나</b></span>}
              {Array.from({ length: others }, (_, n) => <span key={n} className="standing"><Person id={slot * 3 + n} cues={[]} /></span>)}
            </div>
          )
        })}
      </div>
      <p className="door">문 앞 {view.doorCount}명 <span aria-hidden="true">▸ 문</span></p>
      {row(1)}
    </section>
  )
}
