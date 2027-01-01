import { type ReactNode, useState } from 'react'
import type { Game } from './api.ts'
import Ranking from './Ranking.tsx'
import { clock, shareText, splitKeywords } from './text.ts'
import { Scene } from './ui.tsx'

export default function Result({ game, speech, children }: { game: Game; speech: string; children: ReactNode }) {
  const [said] = useState(speech) // 다시 그려져도 대사가 바뀌지 않게 한다
  const [shared, setShared] = useState('')
  const solved = game.result === 'solved'

  async function share() {
    const text = shareText(game)
    try {
      if (navigator.share) await navigator.share({ text })
      else {
        await navigator.clipboard.writeText(text)
        setShared('결과를 복사했습니다.')
      }
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setShared('공유하지 못했습니다.')
    }
  }

  return (
    <main className="result">
      <div className="backdrop"><Scene game={game} /></div>
      <article className="paper">
        <span className={`stamp big ${game.result}`}>{solved ? '사건 해결' : '수사 종료'}</span>
        <h1>{game.case.title}</h1>
        <p className="speech"><b>경감</b> {said}</p>
        <dl>
          <div><dt>최종 기록</dt><dd>{solved ? clock(game.record_seconds!) : '포기'}</dd></div>
          <div><dt>걸린 시간</dt><dd>{clock(game.elapsed_seconds)}</dd></div>
          <div><dt>패널티</dt><dd>+{game.penalty_minutes}분</dd></div>
          <div><dt>질문</dt><dd>{game.questions}개</dd></div>
          <div><dt>힌트</dt><dd>{game.hints.length}개</dd></div>
        </dl>
        <h2>사건의 진상</h2>
        <p>{splitKeywords(game.truth!, game.keywords!).map((part, i) => (i % 2 ? <mark key={i}>{part}</mark> : part))}</p>
        <p className="muted">핵심 키워드: {game.keywords!.join(', ')}</p>
        <div className="actions">
          <button onClick={() => void share()}>결과 공유</button>
          <a className="button primary" href="#/">다른 사건 보기</a>
        </div>
        <p role="status">{shared}</p>
      </article>
      {game.case.difficulty !== 'tutorial' && (
        <section>
          <h2>순위표</h2>
          <Ranking caseId={game.case.id} />
        </section>
      )}
      {children}
    </main>
  )
}
