import { useCallback, useEffect, useState } from 'react'
import { api, type CaseItem, type Difficulty, type Game } from './api.ts'
import Install from './Install.tsx'
import Ranking, { NicknameForm } from './Ranking.tsx'
import Resume from './Resume.tsx'
import { caseNumber, clock, DIFFICULTY, STATUS } from './text.ts'
import { Modal, TableScene } from './ui.tsx'

export default function CaseList() {
  const [cases, setCases] = useState<CaseItem[]>()
  const [error, setError] = useState('')
  const [filter, setFilter] = useState<Difficulty | 'all'>('all')
  const [chosen, setChosen] = useState<CaseItem>()
  const [ranked, setRanked] = useState<CaseItem>()
  const [nickname, setNickname] = useState<string | null>(null)
  const [naming, setNaming] = useState(false)
  const [busy, setBusy] = useState(false)

  const load = useCallback(() => {
    api<{ cases: CaseItem[]; nickname: string | null }>('/cases').then(
      (data) => {
        setCases(data.cases)
        setNickname(data.nickname)
        setError('')
      },
      (e: Error) => setError(e.message),
    )
  }, [])
  useEffect(load, [load])

  async function start(item: CaseItem) {
    setBusy(true)
    try {
      const { game } = await api<{ game: Game }>(`/cases/${item.id}/games`, {})
      window.location.hash = `/game/${game.id}`
    } catch (e) {
      setChosen(undefined)
      setError((e as Error).message)
      setBusy(false)
    }
  }

  return (
    <main className="list">
      <header className="hero">
        <TableScene />
        <div>
          <h1>언더 더 테이블</h1>
          <p>예, 아니오로만 답하는 경감에게 물어 사건의 진상을 밝히세요.</p>
          <div className="hero-buttons">
            <button onClick={() => setNaming(true)}>{nickname ? `별명: ${nickname}` : '별명 정하기'}</button>
            <Resume onDone={load} />
            <Install />
          </div>
        </div>
      </header>
      <div className="filters" role="group" aria-label="난이도">
        {(['all', 'tutorial', 'easy', 'normal', 'hard'] as const).map((d) => (
          <button key={d} aria-pressed={filter === d} onClick={() => setFilter(d)}>
            {d === 'all' ? '전체' : DIFFICULTY[d]}
          </button>
        ))}
      </div>
      {error && (
        <p className="alert" role="alert">
          {error} <button onClick={load}>다시 불러오기</button>
        </p>
      )}
      {!cases && !error && <p className="muted">사건 파일을 가져오는 중입니다.</p>}
      <ul className="cases">
        {cases
          ?.filter((c) => filter === 'all' || c.difficulty === filter)
          .map((c) => (
            <li key={c.id}>
              <button className="paper" disabled={busy} onClick={() => (c.status === 'playing' ? start(c) : setChosen(c))}>
                <span className="case-top">
                  <span>{caseNumber(c.id)}</span>
                  <span>{DIFFICULTY[c.difficulty]}</span>
                </span>
                <strong>{c.title}</strong>
                <span className={`stamp ${c.status}`}>{STATUS[c.status]}</span>
                <span className="case-records">
                  <span>내 기록 {c.my_record === null ? '없음' : clock(c.my_record)}</span>
                  {c.difficulty !== 'tutorial' && <span>1위 {c.best_record === null ? '없음' : clock(c.best_record)}</span>}
                </span>
              </button>
              {c.difficulty !== 'tutorial' && <button aria-label={`${c.title} 순위표`} onClick={() => setRanked(c)}>순위표</button>}
            </li>
          ))}
      </ul>
      {cases && !cases.some((c) => filter === 'all' || c.difficulty === filter) && (
        <p className="muted">이 난이도의 사건은 아직 없습니다.</p>
      )}
      {ranked && (
        <Modal title="순위표" onClose={() => setRanked(undefined)}>
          <h2>{ranked.title} 순위표</h2>
          <Ranking caseId={ranked.id} />
          <div className="actions"><button onClick={() => setRanked(undefined)}>닫기</button></div>
        </Modal>
      )}
      {naming && (
        <Modal title="별명" onClose={() => setNaming(false)}>
          <h2>별명</h2>
          <NicknameForm current={nickname} onSaved={(name) => { setNickname(name); setNaming(false) }} />
        </Modal>
      )}
      {chosen && (
        <Modal title={chosen.title} onClose={() => setChosen(undefined)}>
          <h2>{chosen.title}</h2>
          <p>시작하면 사건이 공개되고 타이머가 흐릅니다. 화면을 닫아도 멈추지 않습니다.</p>
          {chosen.difficulty === 'tutorial' ? (
            <p>튜토리얼은 패널티가 없습니다. 편하게 물어보세요.</p>
          ) : (
            <p>질문 하나에 1분, 틀린 발의에 5분이 기록에 더해집니다.</p>
          )}
          {chosen.status !== 'unsolved' && <p>1위 기록에는 첫 플레이만 올라갑니다.</p>}
          <div className="actions">
            <button onClick={() => setChosen(undefined)}>돌아가기</button>
            <button className="primary" disabled={busy} onClick={() => start(chosen)}>
              수사 시작
            </button>
          </div>
        </Modal>
      )}
    </main>
  )
}
