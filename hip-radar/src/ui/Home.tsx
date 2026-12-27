import { useEffect, useRef } from 'react'
import { starText } from '../game/review.ts'
import type { Kind } from './App.tsx'
import { titleStage } from './stage3d.ts'
import { dailyStage } from './stages.ts'
import type { Data } from './storage.ts'

type Props = {
  /** 있으면 메뉴 대신, 소리를 켤 첫 누르기를 받는다 */
  onWake: (() => void) | null
  data: Data; saved: boolean; today: string; onUpdate: (() => void) | null
  onResume: () => void; onReady: (kind: Kind) => void; onOpen: (screen: 'records' | 'settings' | 'tutorial') => void
}

export const dayText = (date: string) => `${+date.slice(5, 7)}월 ${+date.slice(8)}일`
export const dayScore = (day: Data['daily'][string]) => day.score === null ? '끝까지 못 갔어요' : `${starText(day.stars)} ${day.score}점`

export function Home({ onWake, data, saved, today, onUpdate, onResume, onReady, onOpen }: Props) {
  const el = useRef<HTMLDivElement>(null)
  useEffect(() => titleStage(el.current!), [])
  const { run, settings: { tutorialDone: learned } } = data, day = data.daily[today]
  const playing = run?.mode.kind === 'daily' && run.mode.date === today
  const { stations } = run?.saved.state.stage ?? { stations: [] }
  return (
    <main className="home">
      <div className="hill" ref={el} />
      <h1 className="logo"><span>엉덩이</span> <span>레이더</span></h1>
      <p className="tag">일어날 사람을 찾아라!</p>
      {onWake ? <div className="menu"><button className="big go wake" onClick={onWake}>눌러서 시작!<small>소리가 나와요</small></button></div> : <div className="menu">
        {!saved && <p className="note">이 브라우저에서는 기록이 저장되지 않아요</p>}
        {onUpdate && <button className="wide" onClick={onUpdate}>새 버전으로 바꾸기</button>}
        {!learned && !run && <button className="big go" onClick={() => onOpen('tutorial')}>배우기<small>처음이라면 1분만!</small></button>}
        {run && <button className="big go" onClick={onResume}>이어하기<small>{run.mode.kind === 'daily' ? '오늘의 출근길' : `${run.saved.state.stage.line} 연습`}, {stations[run.saved.state.station].name}부터</small></button>}
        <button className="big" onClick={() => onReady('daily')}>오늘의 출근길<small>{dayText(today)} {dailyStage(today).line}, {playing ? '하는 중' : day ? dayScore(day) : '아직 안 했어요'}</small></button>
        <button className={learned || run ? '' : 'wide'} onClick={() => onReady('practice')}>연습 모드</button>
        {(learned || run) && <button onClick={() => onOpen('tutorial')}>배우기</button>}
        <button onClick={() => onOpen('records')}>내 기록</button>
        <button onClick={() => onOpen('settings')}>설정</button>
      </div>}
    </main>
  )
}
