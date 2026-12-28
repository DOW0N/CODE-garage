import { useEffect, useRef, useState } from 'react'
import { missionAt } from '../game/missions.ts'
import type { Stage } from '../game/types.ts'
import type { Kind } from './App.tsx'
import { Place, placeOf } from './Place.tsx'
import { lineOf } from './lines.ts'
import { dailyStage, STAGES } from './stages.ts'
import { scenery } from './paint.ts'
import { kstDate, type Data } from './storage.ts'
import { themeOf } from './themes.ts'

type Props = { kind: Kind; data: Data; losing: boolean; onStart: (stage: Stage, backpackFront: boolean) => void; onBack: () => void }

export const Stamps = ({ count }: { count: number }) =>
  <span className="stamps" role="img" aria-label={`도장 ${count}개`}>{[0, 1, 2].map(n => <i key={n} className={n < count ? 'on' : ''} />)}</span>

/** 그 노선의 객차에서 보이는 창밖 풍경 */
function View({ line }: { line: string }) {
  const el = useRef<HTMLElement>(null), theme = themeOf(line)
  useEffect(() => { el.current!.prepend(scenery(theme).image); return () => el.current?.querySelector('canvas')?.remove() }, [theme])
  return <figure className="view" ref={el}><figcaption>{theme.name} 객차</figcaption></figure>
}

const route = ({ stations }: Stage) => `${stations[0].name}에서 ${stations.at(-1)!.name}까지`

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
        {STAGES.map(s => (
          <label key={s.id}>
            <input type="radio" name="line" checked={s === stage} onChange={() => setStage(s)} aria-label={`${s.line}, ${route(s)}, 도장 ${data.stamps[s.id] ?? 0}개`} />
            <b style={{ background: lineOf(s.line).color }}>{lineOf(s.line).label}</b>
            <Stamps count={data.stamps[s.id] ?? 0} />
          </label>
        ))}
      </fieldset>
      <p className="card mission" aria-live="polite"><strong>{stage.line} {route(stage)}</strong><small>{stage.id in data.best ? `최고 ${data.best[stage.id]}점` : '아직 안 해 본 노선'}</small>{mission ? <><span>미션: {mission.text}</span><b>해내고 끝까지 가면 도장!</b></> : <b>이 노선의 도장을 다 모았어요!</b>}</p>
      <View line={stage.line} />
      <label className="card check">
        <span>백팩 앞으로 메기<small>덜 밀리지만 이동이 0.5초 늦어요</small></span>
        <input type="checkbox" role="switch" checked={backpack} onChange={e => setBackpack(e.target.checked)} />
      </label>
      <details className="card">
        <summary>하는 법</summary>
        <ul className="rules">
          <li>말풍선 막대가 많을수록 곧 내려요. <b>들썩!</b>이면 다음 역!</li>
          <li>승객을 누르면 단서가 보여요. 헷갈리는 사람도 있으니 <b>스캔</b>해 보세요.</li>
          <li><b>소지품과 역 그림</b>을 맞혀 보세요. 대학 점퍼면 학교 역!
            <span className="legend">{(['office', 'it', 'student', 'transfer'] as const).map(t => <span key={t}><Place type={t} />{placeOf(t).name}</span>)}</span></li>
          <li>목베개나 뜨개질감이 있으면 멀리 가는 사람이에요. 들썩여도 안 내려요.</li>
          <li>역에 서기 전에 ▲▼로 한 칸. 곧 내릴 사람 앞에 서세요.</li>
          <li>길이 막히면 <b>잠시만요</b> 하고 지나가요. 한 판에 두 번!</li>
          <li>자리가 나면 <b>앉기!</b>를 빨리 누르세요. <b>찜</b>해 두면 유리해요.</li>
          <li>앉은 뒤에는 곧 일어날 사람을 <b>알려 주기!</b> 말풍선이 뜨기 전에 맞히면 점수가 훨씬 커요.</li>
          <li>서 있으면 체력이 줄어요. 0이 되면 끝!</li>
        </ul>
      </details>
      {kind === 'daily' && <p className="hint">{played ? '오늘 도전은 이미 했어요. 이제부터는 연습이에요.' : '한 노선만, 하루 한 번 기록돼요. 출발하면 오늘 도전을 쓴 거예요.'}</p>}
      {losing && <p className="hint warn">출발하면 진행 중인 판이 사라져요.</p>}
      <div className="menu depart"><button onClick={onBack}>뒤로</button><button className="big" onClick={() => onStart(stage, backpack)}>출발!</button></div>
    </main>
  )
}
