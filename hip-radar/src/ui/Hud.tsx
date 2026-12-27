import type { CSSProperties } from 'react'
import { crowdLevel } from '../game/radar.ts'
import type { State } from '../game/types.ts'
import { lineOf } from './lines.ts'

const CROWD = ['여유', '보통', '혼잡', '매우 혼잡']

export function Hud({ state }: { state: State }) {
  const { stations, line } = state.stage
  const arriving = Math.min(state.station + 1, stations.length - 1)
  const next = stations[arriving], { stamina } = state.player, crowd = crowdLevel(state)
  return (
    <header className="hud" style={{ '--line': lineOf(line).color } as CSSProperties}>
      <ol aria-label={`${line} ${stations[0].name}에서 ${stations.at(-1)!.name}까지 ${stations.length}개 역 중 ${arriving + 1}번째 역으로 가는 중`}>
        {stations.map((s, i) => {
          const transfers = s.transfer?.split(', ').map(lineOf) ?? []
          return (
            <li key={s.name} className={i < arriving ? 'past' : i === arriving ? 'now' : ''}>
              <i /><span>{transfers.map(t => <b key={t.name} style={{ background: t.color, color: t.text }}>{t.label}</b>)}</span>
            </li>
          )
        })}
      </ol>
      <div className="row">
        <p className="next" data-long={next.name.length >= 8 ? 'very' : next.name.length >= 5}><small>{line} 다음 역</small>{next.name}</p>
        <div className="meters">
          <p data-low={stamina <= 30}>체력 <span className="bar"><i style={{ transform: `scaleX(${stamina / state.config.stamina.max})` }} /></span> {stamina}</p>
          <p>{CROWD.map((_, n) => <em key={n} className={n <= crowd ? 'on' : ''} />)} {CROWD[crowd]}</p>
        </div>
      </div>
    </header>
  )
}
