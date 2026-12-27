import { playerView } from '../game/radar.ts'
import type { State } from '../game/types.ts'
import { RouteBar } from './RouteBar.tsx'

const CROWD = ['여유', '보통', '혼잡', '매우 혼잡']

export function Hud({ state }: { state: State }) {
  const view = playerView(state)
  const next = state.stage.stations[Math.min(view.arriving, view.last)]
  const { stamina } = view.player
  return (
    <header className="hud">
      <RouteBar stage={state.stage} arriving={view.arriving} />
      <p className="next">다음 역 <strong>{next.name}</strong>{next.transfer && <span>{next.transfer} 환승</span>}</p>
      <div className="meters">
        <span className="crowd" data-level={view.crowd}>{[0, 1, 2, 3].map(n => <i key={n} className={n <= view.crowd ? 'on' : ''} />)}{CROWD[view.crowd]}</span>
        <span className="stamina" data-low={stamina <= 30}>체력 <i><b style={{ transform: `scaleX(${stamina / 100})` }} /></i> {stamina}</span>
      </div>
    </header>
  )
}
