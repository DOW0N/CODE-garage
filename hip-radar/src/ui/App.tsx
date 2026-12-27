import { useCallback, useLayoutEffect, useRef, useState } from 'react'
import line2 from '../../stages/line2_morning.json'
import { createRun } from '../game/create.ts'
import { scoreOf } from '../game/score.ts'
import type { Stage, State } from '../game/types.ts'
import { Game } from './Game.tsx'
import { Home } from './Home.tsx'
import { Ready } from './Ready.tsx'
import { Result } from './Result.tsx'
import { Records, Settings } from './Settings.tsx'
import { EMPTY, finish, kstDate, load, save, startDaily, type Data, type Mode, type Saved, type Store } from './storage.ts'

const stage = line2 as Stage
// localStorage는 막힌 브라우저에서 읽기만 해도 오류가 나므로, load와 save의 오류 처리 안에서 부른다
const store: Store = { getItem: k => localStorage.getItem(k), setItem: (k, v) => localStorage.setItem(k, v) }

export type Kind = Mode['kind']
type Screen =
  | { at: 'home' | 'records' | 'settings' }
  | { at: 'ready'; kind: Kind }
  | { at: 'game'; mode: Mode; initial: Saved }
  | { at: 'result'; mode: Mode; state: State; again: () => void }

export function App() {
  const [data, setData] = useState(() => load(store))
  const [saved, setSaved] = useState(() => save(store, data))
  const [screen, setScreen] = useState<Screen>({ at: 'home' })
  // 화면이 꺼지기 직전에도 저장되도록 다시 그리기를 기다리지 않는다
  const latest = useRef(data)
  const update = useCallback((next: Data) => {
    latest.current = next
    setSaved(save(store, next))
    setData(next)
  }, [])

  useLayoutEffect(() => { document.documentElement.style.fontSize = `${data.settings.textScale * 100}%` }, [data.settings.textScale])

  function start(kind: Kind, backpackFront: boolean) {
    const date = kstDate(new Date())
    const { data: next, mode } = kind === 'daily' ? startDaily(latest.current, date) : { data: latest.current, mode: { kind } as Mode }
    const seed = kind === 'daily' ? `daily-${date}` : new URLSearchParams(location.search).get('seed') ?? `practice-${Date.now()}`
    const initial = { state: createRun(seed, stage, { backpackFront }), elapsed: 0 }
    update({ ...next, run: { mode, saved: initial } })
    setScreen({ at: 'game', mode, initial })
  }

  const mode = screen.at === 'game' ? screen.mode : null
  const saveRun = useCallback((run: Saved) => { if (mode) update({ ...latest.current, run: { mode, saved: run } }) }, [mode, update])
  const home = () => setScreen({ at: 'home' })

  switch (screen.at) {
    case 'home': return <Home data={data} saved={saved} today={kstDate(new Date())}
      onResume={() => data.run && setScreen({ at: 'game', mode: data.run.mode, initial: data.run.saved })}
      onReady={kind => setScreen({ at: 'ready', kind })} onOpen={at => setScreen({ at })} />
    case 'ready': return <Ready kind={screen.kind} played={kstDate(new Date()) in data.daily} losing={data.run !== null}
      onStart={backpack => start(screen.kind, backpack)} onBack={home} />
    case 'game': return <Game key={screen.initial.state.seed} initial={screen.initial} timed onSave={saveRun} onLeave={home}
      onOver={state => {
        update(finish(latest.current, screen.mode, scoreOf(state)))
        // 오늘의 출근길을 다시 하면 같은 판을 연습으로 한다
        const kind = state.seed.startsWith('daily-') ? 'daily' : 'practice'
        setScreen({ at: 'result', mode: screen.mode, state, again: () => start(kind, state.player.backpackFront) })
      }} />
    case 'result': return <Result state={screen.state} best={data.best} onAgain={screen.again} onHome={home}
      title={screen.mode.kind === 'daily' ? `오늘의 출근길 ${screen.mode.date.slice(5).replace('-', '/')}` : '연습 모드'} />
    case 'records': return <Records data={data} onBack={home} />
    case 'settings': return <Settings settings={data.settings} stage={stage} onBack={home}
      onChange={settings => update({ ...latest.current, settings })}
      onClear={() => update({ ...EMPTY, settings: latest.current.settings })} />
  }
}
