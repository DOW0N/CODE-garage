import { useEffect, useRef, useState } from 'react'
import type { PlayerView, SeatView } from '../game/radar.ts'
import { GUESTS } from '../game/words.ts'
import { carStage, spots } from './stage3d.ts'

export const ROWS = ['왼쪽', '오른쪽']
const SIGNAL_NAMES = ['신호 없음', '약함', '중간', '강함']
const SOUNDS = ['', '흠?', '슬슬', '들썩!']

function seatLabel(s: SeatView, view: PlayerView) {
  const name = `${ROWS[s.row]} ${s.slot}번 좌석${s.kind === 'pregnant' ? ', 임산부 배려석' : ''}`
  if (view.player.seat === s.seat) return `${name}, 내 자리`
  if (s.who === null) return `${name}, 빈자리`
  return `${name}, ${SIGNAL_NAMES[s.signal]}, ${s.cues.join(', ')}${view.player.claim === s.who ? ', 찜함' : ''}${view.player.tells.some(t => t.who === s.who) ? ', 알려 줌' : ''}`
}

type Props = { line: string; view: PlayerView; selected: number | null; hint: number | null; onSelect: (seat: number) => void; moving: boolean; jolt: boolean }

/** 3D 객차 위에 투명한 좌석 버튼과 말풍선을 겹친다. */
export function Car({ line, view, selected, hint, onSelect, moving, jolt }: Props) {
  const el = useRef<HTMLElement>(null)
  const stage = useRef<ReturnType<typeof carStage>>(null)
  const [size, setSize] = useState([0, 0])
  const [flat, setFlat] = useState(false)

  useEffect(() => {
    const box = el.current!, s = stage.current = carStage(box, line, setFlat)
    const watch = new ResizeObserver(() => setSize([box.clientWidth, box.clientHeight]))
    watch.observe(box)
    return () => { watch.disconnect(); s.dispose() }
  }, [line])
  useEffect(() => { stage.current!.sync(view, moving) })
  useEffect(() => { if (jolt) stage.current!.shake() }, [jolt])

  const { player } = view, [w, h] = size
  const at = w && h ? spots(w, h) : null
  const mine = view.seats.find(s => s.seat === player.seat)
  const guest = at && mine && view.visitor && at.guest(mine.row, mine.slot)
  const priority = view.seats.filter(s => s.kind === 'priority')
  return (
    <section className={flat ? 'car flat' : 'car'} aria-label="객차" ref={el}>
      {at && ([0, 1] as const).map(row => (
        <div key={row} className={row ? 'seats r' : 'seats l'}>
          {view.seats.filter(s => s.row === row && s.kind !== 'priority').map(s => {
            const { headX, ...box } = at.seat(row, s.slot)
            const mine = player.seat === s.seat, open = view.contest.some(c => c.row === row) && s.slot === player.slot
            return (
              <button key={s.seat} className="seat" style={box} data-mine={mine} data-hint={hint === s.seat} data-signal={s.signal}
                aria-label={seatLabel(s, view)} aria-pressed={selected === s.seat} onClick={() => onSelect(s.seat)}>
                {selected === s.seat && <i className="ring" style={{ left: headX }} />}
                {s.signal > 0 && <span className={`pop s${s.signal}`}>
                  {SOUNDS[s.signal]}<u>{[1, 2, 3].map(n => <i key={n} className={n <= s.signal ? 'on' : ''} />)}</u>
                </span>}
                {open && <span className="pop open">빈자리!</span>}
                {s.who !== null && player.claim === s.who && <span className="claim">찜</span>}
                {s.who !== null && player.tells.some(t => t.who === s.who) && <span className="claim">알림</span>}
                {s.kind === 'pregnant' && <span className="care">배려석</span>}
                {flat && <span className="who">{mine ? '나' : s.who === null ? '빈자리' : s.cues[0]}</span>}
              </button>
            )
          })}
        </div>
      ))}
      {at && view.slotCounts.map((count, slot) => {
        if (!slot) return null
        const here = player.seat === null && player.slot === slot, { x, y } = at.slot(slot)
        return (
          <span key={slot} className={here ? 'slot here' : 'slot'} style={{ left: x, top: y }} role="img"
            aria-label={`손잡이 칸 ${slot}, ${here ? '나, ' : ''}다른 사람 ${count - +here}명`}>{here ? '나' : flat ? count : ''}</span>
        )
      })}
      {guest && <span className="slot guest" style={{ left: guest.x, top: guest.y }}>{GUESTS[view.visitor!.guest!]}</span>}
      <p className="edge left">노약자석 {priority.some(s => s.seat === player.seat) ? '내가 앉음' : `${priority.filter(s => s.who === null).length}석 빔`}</p>
      <p className="edge right">문 앞 {view.doorCount}명</p>
    </section>
  )
}
