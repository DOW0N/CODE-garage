import { type FormEvent, useState } from 'react'
import type { Minigame as Data } from './api.ts'
import { Broker, Modal } from './ui.tsx'

export default function Minigame({ data, secondsLeft, line, error, busy, onAnswer, onRetry, onClose }: {
  data: Data
  secondsLeft: number
  line: string
  error: string
  busy: boolean
  onAnswer: (answer: string) => void
  onRetry: () => void
  onClose: () => void
}) {
  const [answer, setAnswer] = useState('')
  const playing = data.status === 'playing'

  function submit(e: FormEvent) {
    e.preventDefault()
    onAnswer(answer)
    if (data.kind === 'safe') setAnswer('')
  }

  return (
    <Modal title="브로커의 미니게임" className="minigame" onClose={onClose}>
      <h2>{data.kind === 'safe' ? '금고 열기' : '암호 해독'}</h2>
      <div className="broker">
        <Broker />
        <p className="speech">
          <b>브로커</b> <span aria-live="polite">{line}</span>
        </p>
      </div>
      {playing && (
        <div className="countdown">
          <span role="timer">남은 시간 {secondsLeft}초</span>
          <progress max={60} value={secondsLeft} aria-hidden="true" />
        </div>
      )}
      {data.kind === 'safe' ? (
        <>
          <p>서로 다른 숫자 3자리를 맞히세요. 자리까지 맞으면 S, 숫자만 맞으면 B입니다. 남은 기회 {data.left}번</p>
          <ol className="guesses">
            {data.history.map((h, i) => (
              <li key={i}>
                <b>{h.guess}</b> {h.strikes}S {h.balls}B
              </li>
            ))}
          </ol>
        </>
      ) : (
        <>
          <p className="cipher">{data.cipher}</p>
          <p>{data.clue} 기회는 한 번입니다.</p>
          {data.method === 'shift' ? (
            <p className="key">{[...data.order].join(' ')}</p>
          ) : (
            <p className="key">
              {Object.entries(data.table).map(([number, initial]) => (
                <span key={number}>
                  {number} = {initial}
                </span>
              ))}
            </p>
          )}
        </>
      )}
      {error && <p className="alert" role="alert">{error}</p>}
      {playing ? (
        <form className="ask" onSubmit={submit}>
          <input
            id="minigame-answer"
            aria-label="답"
            autoComplete="off"
            autoFocus
            required
            value={answer}
            onChange={(e) => setAnswer(e.target.value)}
            placeholder={data.kind === 'safe' ? '숫자 3자리' : '원래 문장'}
            {...(data.kind === 'safe'
              ? { inputMode: 'numeric' as const, maxLength: 3, pattern: '[0-9]{3}', title: '서로 다른 숫자 3자리' }
              : { maxLength: 100 })}
          />
          <button className="primary" disabled={busy}>제출</button>
        </form>
      ) : (
        <div className="actions">
          <button onClick={onClose}>사건으로 돌아가기</button>
          <button className="primary" disabled={busy} onClick={() => { setAnswer(''); onRetry() }}>새 문제로 다시 하기</button>
        </div>
      )}
      {playing && <button className="link" onClick={onClose}>사건 화면 보기 (시간은 계속 흐릅니다)</button>}
    </Modal>
  )
}
