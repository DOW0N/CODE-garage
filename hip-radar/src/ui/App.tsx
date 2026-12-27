import stage from '../../stages/line2_morning.json'
import { createRun } from '../game/create.ts'
import { playerView } from '../game/radar.ts'
import type { Stage } from '../game/types.ts'
import { Car } from './Car.tsx'
import { Hud } from './Hud.tsx'

export function App() {
  const s = createRun('preview', stage as Stage)
  s.station = 3
  return <main className="game"><Hud state={s} /><Car view={playerView(s)} selected={2} onSelect={() => {}} /></main>
}
