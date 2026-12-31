import { type FormEvent, useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError, type Game, type Reply } from './api.ts'
import Minigame from './Minigame.tsx'
import { clearDraft, loadDraft, saveDraft } from './draft.ts'
import Result from './Result.tsx'
import { caseNumber, clock, coach, DIFFICULTY, line, say } from './text.ts'
import { Modal, Scene } from './ui.tsx'

type Panel = 'answer' | 'hints' | 'giveup' | 'minigame' | null

const TONE: Record<string, string> = {
  네: 'yes',
  아니오: 'no',
  '그럴 수도 있습니다': 'maybe',
  '중요하지 않습니다': 'skip',
}

export default function Play({ id }: { id: string }) {
  const [game, setGame] = useState<Game>()
  const [at, setAt] = useState(0) // game을 받은 시각
  const [now, setNow] = useState(0)
  const [speech, setSpeech] = useState(() => line('start'))
  const [tone, setTone] = useState('')
  const [penalty, setPenalty] = useState(0)
  const [broker, setBroker] = useState('')
  const [error, setError] = useState('')
  const [missing, setMissing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [panel, setPanel] = useState<Panel>(null)
  const [newHint, setNewHint] = useState(0)
  const [question, setQuestion] = useState('')
  const [words, setWords] = useState(() => loadDraft(id).words)
  const [text, setText] = useState(() => loadDraft(id).text)
  const [disputed, setDisputed] = useState<number[]>([])
  const [disputing, setDisputing] = useState<{ log_id: number; question: string }>()
  const input = useRef<HTMLInputElement>(null)
  const talk = useRef<HTMLElement>(null)

  const show = useCallback((next: Game) => {
    setGame(next)
    setAt(Date.now())
    setNow(Date.now())
  }, [])

  const refresh = useCallback(async () => {
    try {
      show((await api<{ game: Game }>(`/games/${id}`)).game)
      setError('')
    } catch (e) {
      setMissing((e as ApiError).status === 404)
      setError((e as Error).message)
    }
  }, [id, show])

  useEffect(() => {
    void refresh()
    // 휴대폰이 잠들었다 깨면 서버 시각에 다시 맞춘다
    const wake = () => document.visibilityState === 'visible' && void refresh()
    document.addEventListener('visibilitychange', wake)
    const timer = setInterval(() => setNow(Date.now()), 500)
    return () => {
      document.removeEventListener('visibilitychange', wake)
      clearInterval(timer)
    }
  }, [refresh])

  const done = Boolean(game?.result)
  useEffect(() => (done ? clearDraft(id) : saveDraft(id, { words, text })), [done, id, words, text])

  const passed = Math.max(0, (now - at) / 1000)
  const minigame = game?.minigame
  const minigameLeft = minigame ? Math.max(0, Math.ceil(minigame.seconds_left - passed)) : 0
  const timedOut = minigame?.status === 'playing' && passed > minigame.seconds_left + 1
  useEffect(() => {
    if (!timedOut) return
    setBroker(line('brokerLost'))
    void refresh()
  }, [timedOut, refresh])

  /** 성공하면 결과를, 거절되거나 연결이 끊기면 null을 돌려준다. */
  async function act(action: string, body: unknown = {}): Promise<{ reply: Reply; game: Game } | null> {
    if (busy) return null
    setBusy(true)
    setError('')
    try {
      const result = await api<{ reply: Reply; game: Game }>(`/games/${id}/${action}`, body)
      show(result.game)
      setPenalty(result.reply.penalty ?? 0)
      if (result.reply.kind !== 'minigame') {
        setSpeech(say(result.reply))
        setTone(TONE[result.reply.answer ?? ''] ?? '')
      }
      return result
    } catch (e) {
      const message = (e as Error).message
      // 요청은 처리됐는데 응답만 놓쳤을 수 있어 실제 상태를 다시 받는다
      await refresh()
      setError(message)
      return null
    } finally {
      setBusy(false)
    }
  }

  async function ask(e: FormEvent) {
    e.preventDefault()
    const result = await act('ask', { question })
    if (result && ['answer', 'repeat', 'candidates'].includes(result.reply.kind)) setQuestion('')
    input.current?.focus({ preventScroll: true })
    talk.current?.scrollIntoView({ block: 'nearest' }) // 폰에서 기록을 보다가 물어도 답이 보이게 한다
  }

  async function dealHint() {
    if (await act('hint')) {
      setBroker(line('broker'))
      setPanel('minigame')
    }
  }

  async function answerMinigame(answer: string) {
    const result = await act('minigame', { answer })
    const status = result?.game.minigame?.status
    if (status === 'won') {
      setPanel(null)
      setBroker(line('brokerWon'))
      setNewHint(result!.game.hints.length)
    } else if (status === 'lost') setBroker(line('brokerLost'))
  }

  async function propose(action: string, body: unknown) {
    const result = await act(action, body)
    if (result?.reply.kind === 'verdict') setPanel(null)
  }

  async function dispute(reason: string) {
    const target = disputing!
    setDisputing(undefined)
    try {
      await api(`/games/${id}/dispute`, { log_id: target.log_id, reason })
      setDisputed((ids) => [...ids, target.log_id])
    } catch (e) {
      setError((e as Error).message)
    }
  }

  if (!game)
    return (
      <main className="list">
        <p role="status">{error || '사건 파일을 여는 중입니다.'}</p>
        {error && !missing && <button onClick={() => void refresh()}>다시 시도</button>} <a href="#/">사건 목록으로</a>
      </main>
    )

  const record = (
    <section className="record">
      <h2>질문 기록 {game.record.length}개</h2>
      {!game.record.length && <p className="muted">아직 물어본 질문이 없습니다.</p>}
      <ol>
        {game.record.toReversed().map((r) => (
          <li key={r.log_id} className={TONE[r.answer]}>
            <span>{r.question}</span>
            <b>{r.answer}</b>
            <button className="link" disabled={disputed.includes(r.log_id)} onClick={() => setDisputing(r)} aria-label={`이의 제기: ${r.question}`}>
              {disputed.includes(r.log_id) ? '접수됨' : '이의 제기'}
            </button>
          </li>
        ))}
      </ol>
    </section>
  )
  const disputeForm = disputing && (
    <Modal title="이의 제기" onClose={() => setDisputing(undefined)}>
      <h2>이의 제기</h2>
      <p>"{disputing.question}"에 대한 답이 이상한가요? 운영자가 확인합니다. 지금 판의 답과 기록은 바뀌지 않습니다.</p>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          void dispute(String(new FormData(e.currentTarget).get('reason')))
        }}
      >
        <label>
          이유 (선택)
          <textarea name="reason" maxLength={500} rows={3} />
        </label>
        <div className="actions">
          <button type="button" onClick={() => setDisputing(undefined)}>취소</button>
          <button className="primary">보내기</button>
        </div>
      </form>
    </Modal>
  )

  if (game.result)
    return (
      <Result game={game} speech={say(game.result === 'solved' ? { kind: 'verdict', verdict: '정답' } : { kind: 'gave_up' })}>
        {error && <p className="alert" role="alert">{error}</p>}
        {record}
        {disputeForm}
      </Result>
    )

  const count = game.case.keyword_count
  const total = clock(game.elapsed_seconds + passed + game.penalty_minutes * 60)
  const costs = game.case.difficulty !== 'tutorial'
  const wrongCost = costs && <p className="cost">틀리거나 키워드가 부족하면 기록에 5분이 더해집니다.</p>
  const slots = Array.from({ length: count }, (_, i) => words[i] ?? '')
  const setWord = (i: number, value: string) => setWords(slots.map((w, j) => (i === j ? value : w)))
  const byKeywords = game.mode === 'B' || game.fallback
  const hintWait = Math.max(0, Math.ceil(game.hint_opens_in - passed))
  const hintsLeft = game.hints.length < game.hint_count
  const guide = coach(game)
  const errorLine = error && <p className="alert" role="alert">{error}</p>

  return (
    <main className="play">
      <header className="bar">
        <a href="#/" className="pill">사건 목록</a>
        <span className="pill title">{game.case.title}</span>
        <span className="pill" role="timer" aria-label="기록 (패널티 포함)">
          {total}
          {game.penalty_minutes > 0 && <small>패널티 {game.penalty_minutes}분 포함</small>}
        </span>
      </header>

      <div className="scene"><Scene game={game} /></div>

      <article className="paper case-card">
        <span className="case-top">
          <span>{caseNumber(game.case.id)}</span>
          <span>{DIFFICULTY[game.case.difficulty]}</span>
        </span>
        <h1>{game.case.title}</h1>
        <p>{game.case.problem}</p>
      </article>

      <section className="talk" ref={talk}>
        {guide && <p className="coach">{guide}</p>}
        <div className={`speech ${tone}`} aria-live="polite">
          <b>경감</b> {speech}
          {penalty > 0 && <em> +{penalty}분</em>}
        </div>
        {game.candidates.length > 0 && (
          <div className="candidates">
            {game.candidates.map((c, i) => (
              <button key={c} disabled={busy} onClick={() => void act('choose', { index: i })}>{c}</button>
            ))}
            <button className="link" disabled={busy} onClick={() => void act('choose', { index: null })}>
              아니요, 다시 물어볼게요
            </button>
          </div>
        )}
        {!panel && errorLine}
      </section>

      <form className="ask" onSubmit={(e) => void ask(e)}>
        <input
          id="question"
          ref={input}
          aria-label="질문"
          placeholder="예, 아니오로 답할 수 있는 질문"
          autoComplete="off"
          required
          maxLength={100}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button className="primary" disabled={busy}>{busy ? '확인 중' : '질문'}</button>
        <small>{question.length}/100자{costs && <span className="cost"> · 답을 들으면 +1분</span>}</small>
      </form>

      <section className="tools">
        <fieldset className="slots">
          <legend>핵심 키워드 {count}개</legend>
          {slots.map((w, i) => (
            <input key={i} id={`word-${i}`} aria-label={`키워드 ${i + 1} 메모`} placeholder="떠오른 낱말" maxLength={15} value={w} onChange={(e) => setWord(i, e.target.value)} />
          ))}
        </fieldset>
        <div className="buttons">
          <button className="danger" onClick={() => { setError(''); setPanel('answer') }}>정답 발의</button>
          {minigame?.status === 'playing' && minigameLeft > 0 ? (
            <button onClick={() => { setBroker(broker || line('broker')); setPanel('minigame') }}>미니게임 계속 ({minigameLeft}초)</button>
          ) : (
            <button disabled={busy || hintWait > 0 || !hintsLeft} onClick={() => void dealHint()}>
              {!hintsLeft ? '힌트를 모두 얻음' : hintWait ? `힌트 ${clock(hintWait)} 뒤` : `힌트 요청 (${game.hints.length + 1}/${game.hint_count})`}
            </button>
          )}
          <button disabled={!game.hints.length} onClick={() => setPanel('hints')}>힌트 노트 {game.hints.length}</button>
          <button className="danger" onClick={() => { setError(''); setPanel('giveup') }}>포기</button>
        </div>
      </section>

      {record}

      {game.options.length > 0 ? (
        <Modal title="진상 고르기" className="wide">
          <h2>진상을 고르세요</h2>
          <p>남은 기회 {game.wrong_options_left}번. 키워드는 이미 확정되었습니다.</p>
          {wrongCost}
          <div className="candidates">
            {game.options.map((o, i) => (
              <button key={o} disabled={busy} onClick={() => void propose('option', { index: i })}>{o}</button>
            ))}
          </div>
          {errorLine}
        </Modal>
      ) : panel === 'answer' && (
        <Modal title="정답 발의" onClose={() => setPanel(null)}>
          <h2>정답 발의</h2>
          {byKeywords ? (
            <form onSubmit={(e) => { e.preventDefault(); void propose('keywords', { words: slots }) }}>
              <p>핵심 키워드를 적으면 진상 후보 4개가 나옵니다. 제출한 뒤에는 키워드를 고칠 수 없고, 후보 하나를 꼭 골라야 합니다.</p>
              {wrongCost}
              {slots.map((w, i) => (
                <label key={i}>
                  키워드 {i + 1}
                  <input required maxLength={15} autoComplete="off" value={w} onChange={(e) => setWord(i, e.target.value)} />
                </label>
              ))}
              {errorLine}
              <div className="actions">
                <button type="button" onClick={() => setPanel(null)}>더 조사하기</button>
                <button className="danger" disabled={busy}>키워드 확정</button>
              </div>
            </form>
          ) : (
            <form onSubmit={(e) => { e.preventDefault(); void propose('submit', { text }) }}>
              <p>무슨 일이 왜 일어났는지 이어지게 적어 주세요. 핵심 키워드 {count}개가 들어가야 합니다.</p>
              {wrongCost}
              <label>
                사건의 진상
                <textarea required rows={6} maxLength={500} value={text} onChange={(e) => setText(e.target.value)} />
              </label>
              {errorLine}
              <div className="actions">
                <button type="button" onClick={() => setPanel(null)}>더 조사하기</button>
                <button className="danger" disabled={busy}>{busy ? '확인 중' : '발의하기'}</button>
              </div>
            </form>
          )}
        </Modal>
      )}
      {panel === 'minigame' && minigame && (
        <Minigame data={minigame} secondsLeft={minigameLeft} line={broker} error={error} busy={busy}
          onAnswer={(a) => void answerMinigame(a)} onRetry={() => void dealHint()} onClose={() => { setError(''); setPanel(null) }} />
      )}
      {panel === 'hints' && (
        <Modal title="힌트 노트" onClose={() => setPanel(null)}>
          <h2>힌트 노트</h2>
          <ol className="notes">{game.hints.map((h) => <li key={h}>{h}</li>)}</ol>
          <div className="actions"><button className="primary" onClick={() => setPanel(null)}>닫기</button></div>
        </Modal>
      )}
      {newHint > 0 && (
        <Modal title={`${newHint}번째 힌트`} className="hint-stage" onClose={() => setNewHint(0)}>
          <Scene game={game} />
          <div className="hint-top"><span className="pill">{game.case.title}</span><span className="pill">{total}</span></div>
          <p className="broker-line"><b>브로커</b> {broker}</p>
          <div className="hint-box">
            <h2>{newHint}번째 힌트</h2>
            <p>{game.hints[newHint - 1]}</p>
          </div>
          <button className="primary" onClick={() => setNewHint(0)}>수사 계속하기</button>
        </Modal>
      )}
      {panel === 'giveup' && (
        <Modal title="포기" onClose={() => setPanel(null)}>
          <h2>이 사건을 포기할까요?</h2>
          <p>진상이 공개되고 기록은 "포기"로 남습니다. 다시 풀 수는 있지만 1위 기록에는 오르지 않습니다.</p>
          {errorLine}
          <div className="actions">
            <button onClick={() => setPanel(null)}>계속 수사하기</button>
            <button className="danger" disabled={busy} onClick={() => void act('give-up')}>포기하고 진상 보기</button>
          </div>
        </Modal>
      )}
      {disputeForm}
    </main>
  )
}
