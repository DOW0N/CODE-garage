import { type FormEvent, useCallback, useEffect, useState } from 'react'
import { ANSWERS, api, ApiError } from './api.ts'
import { clock } from './text.ts'

interface Item { case_id: string; question: string; answer?: string; fact_ids: number[]; note: string }
interface Metric {
  case_id: string; finished: number; give_up_rate: number | null; average_record: number | null; average_questions: number | null
  hint_rate: number | null; dispute_rate: number | null; routes: Record<string, number>; modes: Record<string, number>
  needs_review: boolean; needs_questions: boolean
}
interface Data {
  status: { llm_available: boolean; calls_today: number; daily_limit: number }
  facts: Record<string, string[]>
  metrics: Metric[]
  lists: { title: string; empty: string; items: Item[] }[]
}

const percent = (n: number | null | undefined) => (n == null ? '-' : `${Math.round(n * 100)}%`)
const ROUTES = { dict: '사전', llm: 'LLM', candidate: '후보 선택', unresolved: '미해결' }

async function loadAll(password: string): Promise<Data> {
  const get = <T,>(name: string) => api<T>(`/admin/${name}`, undefined, password)
  const [status, { facts }, { metrics }, { unresolved }, { pending }, { disputes }] = await Promise.all([
    get<Data['status']>('status'),
    get<{ facts: Data['facts'] }>('facts'),
    get<{ metrics: Metric[] }>('metrics'),
    get<{ unresolved: { case_id: string; question: string; count: number }[] }>('unresolved'),
    get<{ pending: { case_id: string; q: string; answer: string; fact_ids: number[] }[] }>('pending'),
    get<{ disputes: { case_id: string; question: string; answer: string; fact_ids: string; reason: string }[] }>('disputes'),
  ])
  return {
    status, facts, metrics,
    lists: [
      { title: '이의 제기', empty: '들어온 이의 제기가 없습니다.', items: disputes.map((d) => ({ ...d, fact_ids: JSON.parse(d.fact_ids), note: `받은 답: ${d.answer}${d.reason && ` / 이유: ${d.reason}`}` })) },
      { title: '미해결 질문', empty: '미해결 질문이 없습니다.', items: unresolved.map((u) => ({ ...u, fact_ids: [], note: `${u.count}번 들어옴` })) },
      { title: '검수 전 답변', empty: '검수할 답변이 없습니다.', items: pending.map((p) => ({ ...p, question: p.q, note: `LLM 답: ${p.answer}` })) },
    ],
  }
}

function Review({ item, facts, onSave }: { item: Item; facts: string[]; onSave: (answer: string, ids: number[]) => Promise<string> }) {
  const [message, setMessage] = useState('')
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    setMessage(await onSave(String(form.get('answer')), form.getAll('fact').map(Number)))
  }
  return (
    <li>
      <details>
        <summary><b>{item.question}</b> <span className="muted">{item.case_id} · {item.note}</span></summary>
        <form onSubmit={(e) => void submit(e)}>
          <fieldset>
            <legend>답변</legend>
            {ANSWERS.map((a) => (
              <label key={a}><input type="radio" name="answer" value={a} required defaultChecked={item.answer === a} /> {a}</label>
            ))}
          </fieldset>
          <fieldset>
            <legend>근거 사실</legend>
            {facts.map((f, i) => (
              <label key={i}><input type="checkbox" name="fact" value={i + 1} defaultChecked={item.fact_ids.includes(i + 1)} /> {i + 1}. {f}</label>
            ))}
          </fieldset>
          <button className="primary">사전에 저장</button> <span role="status">{message}</span>
        </form>
      </details>
    </li>
  )
}

export default function Admin() {
  const [password, setPassword] = useState(() => sessionStorage.getItem('admin') ?? '')
  const [data, setData] = useState<Data>()
  const [error, setError] = useState('')

  const load = useCallback(async (given: string) => {
    try {
      setData(await loadAll(given))
      setPassword(given)
      sessionStorage.setItem('admin', given)
      setError('')
    } catch (e) {
      if ((e as ApiError).status === 401) {
        sessionStorage.removeItem('admin')
        setData(undefined)
        setError('비밀번호가 맞지 않습니다.')
      } else setError((e as Error).message)
    }
  }, [])
  useEffect(() => {
    const saved = sessionStorage.getItem('admin')
    if (saved) void load(saved)
  }, [load])

  if (!data)
    return (
      <main className="admin">
        <h1>관리자</h1>
        <form className="ask" onSubmit={(e) => { e.preventDefault(); void load(String(new FormData(e.currentTarget).get('password'))) }}>
          <input name="password" id="password" type="password" aria-label="관리자 비밀번호" placeholder="관리자 비밀번호" autoComplete="current-password" required />
          <button className="primary">들어가기</button>
        </form>
        {error && <p className="alert" role="alert">{error}</p>}
      </main>
    )

  async function save(item: Item, answer: string, fact_ids: number[]) {
    try {
      await api('/admin/questions', { case_id: item.case_id, q: item.question, answer, fact_ids }, password)
      await load(password)
      return '저장했습니다.'
    } catch (e) {
      return (e as Error).message
    }
  }

  async function download() {
    try {
      const link = document.createElement('a')
      link.href = URL.createObjectURL(new Blob([JSON.stringify(await api('/admin/export', undefined, password), null, 1)], { type: 'application/json' }))
      link.download = `play-record-${new Date().toLocaleDateString('sv')}.json`
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 60_000)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <main className="admin">
      <h1>관리자</h1>
      <p>
        LLM {data.status.llm_available ? '사용 가능' : '사용 불가'} · 오늘 호출 {data.status.calls_today}/{data.status.daily_limit}회{' '}
        <button onClick={() => void load(password)}>새로고침</button>{' '}
        <button className="primary" onClick={() => void download()}>플레이 기록 내려받기</button>
      </p>
      {error && <p className="alert" role="alert">{error}</p>}
      <h2>사건별 지표</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>{['사건', '끝난 판', '포기율', '평균 기록', '평균 질문', '힌트 사용률', '이의 제기율', '판정 경로', '발의 모드', '표시'].map((h) => <th key={h}>{h}</th>)}</tr>
          </thead>
          <tbody>
            {data.metrics.map((m) => (
              <tr key={m.case_id}>
                <th>{m.case_id}</th>
                <td>{m.finished}</td>
                <td>{percent(m.give_up_rate)}</td>
                <td>{m.average_record == null ? '-' : clock(m.average_record)}</td>
                <td>{m.average_questions == null ? '-' : m.average_questions.toFixed(1)}</td>
                <td>{percent(m.hint_rate)}</td>
                <td>{percent(m.dispute_rate)}</td>
                <td>{Object.entries(ROUTES).filter(([k]) => m.routes[k]).map(([k, name]) => `${name} ${percent(m.routes[k])}`).join(', ') || '-'}</td>
                <td>{Object.entries(m.modes).map(([k, v]) => `${k} ${percent(v)}`).join(', ') || '-'}</td>
                <td>{[m.needs_review && '검토 대상', m.needs_questions && '사전 보강'].filter(Boolean).join(', ') || '-'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data.lists.map((list) => (
        <section key={list.title}>
          <h2>{list.title} {list.items.length}건</h2>
          {!list.items.length && <p className="muted">{list.empty}</p>}
          <ul>
            {list.items.map((item, i) => (
              <Review key={`${item.case_id}${item.question}${i}`} item={item} facts={data.facts[item.case_id] ?? []} onSave={(a, ids) => save(item, a, ids)} />
            ))}
          </ul>
        </section>
      ))}
    </main>
  )
}
