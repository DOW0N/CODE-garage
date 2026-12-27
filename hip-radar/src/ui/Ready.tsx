import { useState } from 'react'
import type { Stage } from '../game/types.ts'
import type { Kind } from './App.tsx'
import { lineOf } from './lines.ts'
import { dailyStage, STAGES } from './stages.ts'
import { kstDate } from './storage.ts'

type Props = { kind: Kind; played: boolean; losing: boolean; onStart: (stage: Stage, backpackFront: boolean) => void; onBack: () => void }

export function Ready({ kind, played, losing, onStart, onBack }: Props) {
  const [backpack, setBackpack] = useState(false)
  const [stage, setStage] = useState(() => kind === 'daily' ? dailyStage(kstDate(new Date())) : STAGES[0]), { stations } = stage
  return (
    <main className="page">
      <h1>{kind === 'daily' ? '오늘의 출근길' : '연습 모드'}</h1>
      {kind === 'practice' && <fieldset className="card lines">
        <legend>노선 고르기</legend>
        {STAGES.map(s => (
          <label key={s.id} style={{ background: lineOf(s.line).color }}>
            <input type="radio" name="line" aria-label={s.line} checked={s === stage} onChange={() => setStage(s)} />{lineOf(s.line).label}
          </label>
        ))}
      </fieldset>}
      <p>{stations[0].name}에서 {stations.at(-1)!.name}까지, {stage.line} {stations.length - 1}구간</p>
      <ul className="card rules">
        <li>말풍선 막대가 많을수록 곧 내려요. <b>들썩!</b>이면 다음 역!</li>
        <li>승객을 누르면 단서가 보여요. 헷갈리는 사람도 있으니 <b>스캔</b>해 보세요.</li>
        <li>역에 서기 전에 ▲▼로 한 칸. 곧 내릴 사람 앞에 서세요.</li>
        <li>자리가 나면 <b>앉기!</b>를 빨리 누르세요. <b>찜</b>해 두면 유리해요.</li>
        <li>앉은 뒤에는 곧 일어날 사람을 <b>알려 주기!</b> 일찍 맞힐수록 점수가 커요.</li>
        <li>서 있으면 체력이 줄어요. 0이 되면 끝!</li>
      </ul>
      <label className="card check">
        <span>백팩 앞으로 메기<small>덜 밀리지만 이동이 0.5초 늦어요</small></span>
        <input type="checkbox" role="switch" checked={backpack} onChange={e => setBackpack(e.target.checked)} />
      </label>
      {kind === 'daily' && <p className="hint">{played ? '오늘 도전은 이미 했어요. 같은 판을 연습으로 해요.' : '하루 한 번만 기록돼요. 출발하면 오늘 도전을 쓴 거예요.'}</p>}
      {losing && <p className="hint warn">출발하면 진행 중인 판이 사라져요.</p>}
      <div className="menu"><button className="big" onClick={() => onStart(stage, backpack)}>출발!</button><button className="wide" onClick={onBack}>뒤로</button></div>
    </main>
  )
}
