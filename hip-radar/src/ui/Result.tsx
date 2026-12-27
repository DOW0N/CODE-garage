import { useState } from 'react'
import { reviewOf, shareText } from '../game/review.ts'
import { achieved, type Mission } from '../game/missions.ts'
import { scoreOf } from '../game/score.ts'
import type { State } from '../game/types.ts'

type Props = { state: State; mission: Mission | undefined; title: string; best: number | undefined; onAgain: () => void; onHome: () => void }

export function Result({ state, mission, title, best, onAgain, onHome }: Props) {
  const [notice, setNotice] = useState('')
  const score = scoreOf(state), review = reviewOf(state), { player, stage } = state
  const missed = review.filter(r => r.missed).length

  async function share() {
    const text = shareText(title, score, player.seatedLegs)
    try {
      if (navigator.share) return await navigator.share({ text })
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return // 사용자가 공유를 취소했다
    }
    try {
      await navigator.clipboard.writeText(text)
      setNotice('복사했어요')
    } catch { setNotice(text) }
  }

  return (
    <main className="page result">
      <h1>{title}</h1>
      <p>{state.ending === 'arrived' ? `${stage.stations.at(-1)!.name}에 도착했어요!` : `${stage.stations[state.station].name}에서 체력이 다했어요`}</p>
      <p className="stars" role="img" aria-label={`별 ${score.stars}개`}>{[1, 2, 3].map(n => <span key={n} className={n <= score.stars ? 'on' : ''}>★</span>)}</p>
      <p className="total">{score.total}<small>점</small></p>
      <p className="hint">{stage.line} 최고 점수 {best ?? score.total}점</p>
      {mission && <p className="card mission" data-done={achieved(state, mission)}><span>미션: {mission.text}</span>
        <b>{achieved(state, mission) ? '성공! 도장을 받았어요' : state.ending === 'arrived' ? '아쉬워요. 다시 도전해 보세요' : '끝까지 가야 도장을 받아요'}</b></p>}
      <dl className="card">
        <dt>앉아서 간 구간 {player.seatedLegs}</dt><dd>+{score.seat}</dd>
        <dt>첫 착석 보너스</dt><dd>+{score.firstSeat}</dd>
        <dt>알려 줘서 맞힌 사람 {player.tellScore.hits}</dt><dd>+{score.tell}</dd>
        <dt>남은 체력 {player.stamina}</dt><dd>+{Math.round(score.stamina)}</dd>
        <dt>매너</dt><dd>{score.manner > 0 && '+'}{score.manner}</dd>
      </dl>
      {player.firstSeat?.priority && <p className="hint">노약자석은 필요한 분을 위해 비워 두면 좋아요</p>}
      <div className="menu">
        <button className="big" onClick={onAgain}>다시 하기</button>
        <button onClick={share}>자랑하기</button><button onClick={onHome}>처음으로</button>
      </div>
      <p className="hint" role="status">{notice}</p>
      <section className="card review">
        <h2>누가 일어났을까?</h2>
        <p>{missed ? `가까이서 신호를 보고도 놓친 사람이 ${missed}명 있어요` : '가까이서 놓친 사람이 없어요'}</p>
        <ul>
          {review.map(r => (
            <li key={`${r.who}:${r.station}`} data-missed={r.missed}>
              {r.missed && <b>놓친 단서</b>}<span>{r.cues.join(', ')}</span><p>{r.text}</p>
            </li>
          ))}
        </ul>
      </section>
    </main>
  )
}
