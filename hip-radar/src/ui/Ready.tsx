import { useState } from 'react'
import type { Kind } from './App.tsx'

type Props = { kind: Kind; played: boolean; losing: boolean; onStart: (backpackFront: boolean) => void; onBack: () => void }

export function Ready({ kind, played, losing, onStart, onBack }: Props) {
  const [backpack, setBackpack] = useState(false)
  return (
    <main className="page">
      <h1>{kind === 'daily' ? '오늘의 출근길' : '연습 모드'}</h1>
      <p>신도림에서 강남까지, 2호선 12구간</p>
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
      <div className="menu"><button className="big" onClick={() => onStart(backpack)}>출발!</button><button className="wide" onClick={onBack}>뒤로</button></div>
    </main>
  )
}
