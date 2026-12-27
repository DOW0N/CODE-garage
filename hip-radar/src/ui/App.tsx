import { useCallback, useEffect, useRef, useState } from 'react'
import line2 from '../../stages/line2_morning.json'
import { createRun } from '../game/create.ts'
import { scoreOf } from '../game/score.ts'
import type { Stage, State } from '../game/types.ts'
import { Game } from './Game.tsx'
import { titleStage } from './stage3d.ts'

const stage = line2 as Stage

export function App() {
  const [run, setRun] = useState<State | null>(null)
  const [result, setResult] = useState<State | null>(null)
  const save = useCallback(() => {}, [])
  const start = () => {
    setResult(null)
    setRun(createRun(new URLSearchParams(location.search).get('seed') ?? `practice-${Date.now()}`, stage))
  }
  if (result) return <Result state={result} onAgain={start} onHome={() => { setRun(null); setResult(null) }} />
  if (run) return <Game key={run.seed} initial={{ state: run, elapsed: 0 }} timed onSave={save} onOver={setResult} />
  return <Home onStart={start} />
}

function Home({ onStart }: { onStart: () => void }) {
  const [help, setHelp] = useState(false)
  const el = useRef<HTMLDivElement>(null)
  useEffect(() => titleStage(el.current!), [])
  return (
    <main className="home">
      <div className="hill" ref={el} />
      <h1 className="logo"><span>엉덩이</span> <span>레이더</span></h1>
      <p className="tag">일어날 사람을 찾아라!</p>
      {help && <ul className="rules">
        <li>말풍선 막대가 많을수록 곧 내려요. <b>들썩!</b>이면 다음 역!</li>
        <li>승객을 누르면 단서가 보여요. 속이는 사람도 있으니 <b>스캔</b>해 보세요.</li>
        <li>역에 서기 전에 옆으로 한 칸 옮길 수 있어요. 곧 내릴 사람 앞에 서세요.</li>
        <li>자리가 나면 <b>앉기!</b>를 빨리 누르세요. <b>찜</b>해 두면 유리해요.</li>
      </ul>}
      <div className="menu">
        <button className="big" onClick={onStart}>연습 모드<small>신도림에서 강남까지</small></button>
        <button aria-expanded={help} onClick={() => setHelp(!help)}>{help ? '닫기' : '배우기'}</button>
      </div>
    </main>
  )
}

function Result({ state, onAgain, onHome }: { state: State; onAgain: () => void; onHome: () => void }) {
  const score = scoreOf(state), { player, stage } = state
  return (
    <main className="result">
      <h1>결과</h1>
      <p>{state.ending === 'arrived' ? `${stage.stations.at(-1)!.name}에 도착했어요!` : `${stage.stations[state.station].name}에서 체력이 다했어요`}</p>
      <p className="stars" role="img" aria-label={`별 ${score.stars}개`}>{[1, 2, 3].map(n => <span key={n} className={n <= score.stars ? 'on' : ''}>★</span>)}</p>
      <p className="total">{score.total}<small>점</small></p>
      <dl>
        <dt>앉아서 간 구간 {player.seatedLegs}</dt><dd>+{score.seat}</dd>
        <dt>첫 착석 보너스</dt><dd>+{score.firstSeat}</dd>
        <dt>남은 체력 {player.stamina}</dt><dd>+{score.stamina}</dd>
        <dt>매너</dt><dd>{score.manner > 0 && '+'}{score.manner}</dd>
      </dl>
      <div className="menu"><button className="big" onClick={onAgain}>다시 하기</button><button onClick={onHome}>처음으로</button></div>
    </main>
  )
}
