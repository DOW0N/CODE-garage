import { useRegisterSW } from 'virtual:pwa-register/react'
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createRun } from '../game/create.ts'
import { scoreOf } from '../game/score.ts'
import { createTutorial } from '../game/tutorial.ts'
import type { Stage, State } from '../game/types.ts'
import { Game } from './Game.tsx'
import { Home } from './Home.tsx'
import { Ready } from './Ready.tsx'
import { Result } from './Result.tsx'
import { Records, Settings } from './Settings.tsx'
import { EMPTY, finish, kstDate, load, save, startDaily, type Data, type Mode, type Saved, type Store } from './storage.ts'
import { locked, play, tune } from './sound.ts'
import { dailyStage, STAGES } from './stages.ts'
import { useVisible } from './useClock.ts'

const stage = STAGES[0]
// localStorage는 막힌 브라우저에서 읽기만 해도 오류가 나므로, load와 save의 오류 처리 안에서 부른다
const store: Store = { getItem: k => localStorage.getItem(k), setItem: (k, v) => localStorage.setItem(k, v) }

export type Kind = Mode['kind']
type Screen =
  | { at: 'tutorial' | 'learned' }
  | { at: 'home' | 'records' | 'settings' }
  | { at: 'ready'; kind: Kind }
  | { at: 'game'; mode: Mode; initial: Saved }
  | { at: 'result'; mode: Mode; state: State; again: () => void }

export function App() {
  const [data, setData] = useState(() => load(store))
  const [saved, setSaved] = useState(() => save(store, data))
  const [screen, setScreen] = useState<Screen>({ at: 'home' })
  const { needRefresh: [needRefresh], updateServiceWorker } = useRegisterSW()
  // 화면이 꺼지기 직전에도 저장되도록 다시 그리기를 기다리지 않는다
  const latest = useRef(data)
  const update = useCallback((next: Data) => {
    latest.current = next
    setSaved(save(store, next))
    setData(next)
  }, [])

  useLayoutEffect(() => { document.documentElement.style.fontSize = `${data.settings.textScale * 100}%` }, [data.settings.textScale])

  /** replay: 이미 끝낸 오늘의 출근길과 같은 판을 연습으로 다시 한다 */
  function start(kind: Kind, chosen: Stage, backpackFront: boolean, replay?: string) {
    const date = kstDate(new Date()), stage = kind === 'daily' ? dailyStage(date) : chosen
    const { data: next, mode } = kind === 'daily' ? startDaily(latest.current, date) : { data: latest.current, mode: { kind } as Mode }
    const seed = replay ?? (kind === 'daily' ? `daily-${date}` : new URLSearchParams(location.search).get('seed') ?? `practice-${Date.now()}`)
    const initial = { state: createRun(seed, stage, { backpackFront }), elapsed: 0 }
    update({ ...next, run: { mode, saved: initial } })
    setScreen({ at: 'game', mode, initial })
  }

  const mode = screen.at === 'game' ? screen.mode : null
  // 끝난 판은 결과 화면을 기다리지 않고 바로 기록한다
  const saveRun = useCallback((run: Saved) => {
    if (mode) update(run.state.phase === 'over' ? finish(latest.current, mode, run.state.stage.id, scoreOf(run.state)) : { ...latest.current, run: { mode, saved: run } })
  }, [mode, update])
  const [tutorial] = useState(() => ({ state: createTutorial(stage), elapsed: 0 }))
  const noSave = useCallback(() => {}, [])
  const { haptic, music, voice, effects } = data.settings, visible = useVisible()
  const [silent, setSilent] = useState(() => locked(data.settings))
  useEffect(() => {
    const sounds = { music, voice, effects }
    tune(sounds, visible)
    const tap = (e: MouseEvent) => {
      tune(sounds, visible, true)
      if ((e.target as Element).closest('button:enabled, input')) play('tap')
    }
    window.addEventListener('click', tap, true)
    return () => window.removeEventListener('click', tap, true)
  }, [music, voice, effects, visible])
  const home = () => setScreen({ at: 'home' })

  switch (screen.at) {
    case 'home': return <Home onWake={silent ? () => { setSilent(false); play('start') } : null} data={data} saved={saved} today={kstDate(new Date())}
      onUpdate={needRefresh ? () => updateServiceWorker(true) : null}
      onResume={() => data.run && setScreen({ at: 'game', mode: data.run.mode, initial: data.run.saved })}
      onReady={kind => setScreen({ at: 'ready', kind })} onOpen={at => setScreen({ at })} />
    case 'ready': return <Ready kind={screen.kind} played={kstDate(new Date()) in data.daily} losing={data.run !== null}
      onStart={(stage, backpack) => start(screen.kind, stage, backpack)} onBack={home} />
    case 'game': return <Game key={screen.initial.state.seed} initial={screen.initial} haptic={haptic} voice={voice} onSave={saveRun} onLeave={home}
      onOver={state => {
        const replay = state.seed.startsWith('daily-') ? state.seed : undefined
        setScreen({ at: 'result', mode: screen.mode, state, again: () => start('practice', state.stage, state.player.backpackFront, replay) })
      }} />
    case 'tutorial': return <Game initial={tutorial} tutorial haptic={haptic} voice={voice} onSave={noSave} onLeave={home} onOver={() => {
      update({ ...latest.current, settings: { ...latest.current.settings, tutorialDone: true } })
      setScreen({ at: 'learned' })
    }} />
    case 'learned': return (
      <main className="page">
        <h1>참 잘했어요!</h1>
        <p>이제 진짜 출근길이에요</p>
        <ul className="card rules">
          <li>실제 판에서는 <b>8초</b> 안에 살펴봐야 해요.</li>
          <li>졸다가 깼거나 짐을 정리할 뿐인 <b>헷갈리는 사람</b>도 있어요.</li>
          <li>앉은 뒤에는 구간마다 한 명씩 <b>알려 주기</b>를 할 수 있어요.</li>
          <li>급정거하면 <b>손잡이 잡기</b>를 바로 누르세요.</li>
        </ul>
        <div className="menu"><button className="big" onClick={() => setScreen({ at: 'ready', kind: 'daily' })}>오늘의 출근길</button><button className="wide" onClick={home}>처음으로</button></div>
      </main>
    )
    case 'result': return <Result state={screen.state} best={data.best[screen.state.stage.id]} onAgain={screen.again} onHome={home}
      title={screen.mode.kind === 'daily' ? `오늘의 출근길 ${screen.mode.date.slice(5).replace('-', '/')} ${screen.state.stage.line}` : `${screen.state.stage.line} 연습`} />
    case 'records': return <Records data={data} onBack={home} />
    case 'settings': return <Settings settings={data.settings} stage={stage} onBack={home}
      onChange={settings => update({ ...latest.current, settings })}
      onClear={() => update({ ...EMPTY, settings: latest.current.settings })} />
  }
}
