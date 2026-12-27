import type { Stage } from '../game/types.ts'
import { lineOf } from './lines.ts'

export function RouteBar({ stage, arriving }: { stage: Stage; arriving: number }) {
  const names = stage.stations.map(s => s.name)
  return (
    <ol className="route" aria-label={`${stage.line} ${names[0]}에서 ${names.at(-1)}까지. 다음 역 ${names[arriving] ?? names.at(-1)}`}>
      {stage.stations.map((s, i) => {
        const line = s.transfer ? lineOf(s.transfer) : null
        return (
          <li key={s.name} className={i < arriving ? 'past' : i === arriving ? 'next' : ''} title={s.name}>
            <i />
            {line && <b style={{ background: line.color }}>{line.label}</b>}
          </li>
        )
      })}
    </ol>
  )
}
