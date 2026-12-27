import { useState } from 'react'
import { missionAt } from '../game/missions.ts'
import type { Stage } from '../game/types.ts'
import type { Kind } from './App.tsx'
import { lineOf } from './lines.ts'
import { dailyStage, STAGES } from './stages.ts'
import { kstDate, type Data } from './storage.ts'

type Props = { kind: Kind; data: Data; losing: boolean; onStart: (stage: Stage, backpackFront: boolean) => void; onBack: () => void }

export const Stamps = ({ count }: { count: number }) =>
  <span className="stamps" role="img" aria-label={`도장 ${count}개`}>{[0, 1, 2].map(n => <i key={n} className={n < count ? 'on' : ''} />)}</span>

export function Ready({ kind, data, losing, onStart, onBack }: Props) {
  const [backpack, setBackpack] = useState(false)
  const [today] = useState(() => kstDate(new Date())), played = data.daily[today]
  const [stage, setStage] = useState(() => kind === 'daily' ? STAGES.find(s => s.line === played?.line) ?? dailyStage(today) : STAGES[0])
  const mission = missionAt(stage.id, data.stamps[stage.id] ?? 0)
  return (
    <main className="page">
      <h1>{kind === 'daily' ? '오늘의 출근길' : '연습 모드'}</h1>
      <fieldset className="card lines">
        <legend>노선 고르기</legend>
        {STAGES.map(s => {
          const from = s.stations[0].name, to = s.stations.at(-1)!.name, best = data.best[s.id], stamps = data.stamps[s.id] ?? 0
          return (
            <label key={s.id}>
              <input type="radio" name="line" checked={s === stage} onChange={() => setStage(s)}
                aria-label={`${s.line}, ${from}에서 ${to}까지, ${best === undefined ? '기록 없음' : `최고 ${best}점`}, 도장 ${stamps}개`} />
              <b style={{ background: lineOf(s.line).color }}>{lineOf(s.line).label}</b>
              <span>{from} → {to}</span>
              <small><Stamps count={stamps} />{best === undefined ? '-' : `${best}점`}</small>
            </label>
          )
        })}
      </fieldset>
      <p className="card mission" aria-live="polite">{mission ? <><span>미션: {mission.text}</span><b>해내고 끝까지 가면 도장!</b></> : <b>이 노선의 도장을 다 모았어요!</b>}</p>
      <label className="card check">
        <span>백팩 앞으로 메기<small>덜 밀리지만 이동이 0.5초 늦어요</small></span>
        <input type="checkbox" role="switch" checked={backpack} onChange={e => setBackpack(e.target.checked)} />
      </label>
      <details className="card">
        <summary>하는 법</summary>
        <ul className="rules">
          <li>말풍선 막대가 많을수록 곧 내려요. <b>들썩!</b>이면 다음 역!</li>
          <li>승객을 누르면 단서가 보여요. 헷갈리는 사람도 있으니 <b>스캔</b>해 보세요.</li>
          <li>역에 서기 전에 ▲▼로 한 칸. 곧 내릴 사람 앞에 서세요.</li>
          <li>자리가 나면 <b>앉기!</b>를 빨리 누르세요. <b>찜</b>해 두면 유리해요.</li>
          <li>앉은 뒤에는 곧 일어날 사람을 <b>알려 주기!</b> 일찍 맞힐수록 점수가 커요.</li>
          <li>서 있으면 체력이 줄어요. 0이 되면 끝!</li>
        </ul>
      </details>
      {kind === 'daily' && <p className="hint">{played ? '오늘 도전은 이미 했어요. 이제부터는 연습이에요.' : '한 노선만, 하루 한 번 기록돼요. 출발하면 오늘 도전을 쓴 거예요.'}</p>}
      {losing && <p className="hint warn">출발하면 진행 중인 판이 사라져요.</p>}
      <div className="menu depart"><button onClick={onBack}>뒤로</button><button className="big" onClick={() => onStart(stage, backpack)}>출발!</button></div>
    </main>
  )
}
