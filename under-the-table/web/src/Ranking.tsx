import { type FormEvent, useCallback, useEffect, useState } from 'react'
import { api, type RankingRow } from './api.ts'
import { clock } from './text.ts'

export function NicknameForm({ current, onSaved }: { current: string | null; onSaved: (name: string) => void }) {
  const [message, setMessage] = useState('')
  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    try {
      const { nickname } = await api<{ nickname: string }>('/nickname', { name: String(new FormData(e.currentTarget).get('nickname')) })
      onSaved(nickname)
    } catch (e) {
      setMessage((e as Error).message)
    }
  }
  return (
    <form onSubmit={(e) => void save(e)}>
      <label>
        순위표에 보일 별명 (10자까지)
        <input name="nickname" required maxLength={10} autoComplete="off" defaultValue={current ?? ''} />
      </label>
      {message && <p className="alert" role="alert">{message}</p>}
      <div className="actions"><button className="primary">별명 저장</button></div>
    </form>
  )
}

/** 사건 하나의 순위표. 기록은 있는데 별명이 없으면 그 자리에서 정하게 한다. */
export default function Ranking({ caseId }: { caseId: string }) {
  const [data, setData] = useState<{ ranking: RankingRow[]; nickname: string | null }>()
  const [error, setError] = useState('')
  const load = useCallback(() => {
    api<{ ranking: RankingRow[]; nickname: string | null }>(`/cases/${caseId}/ranking`).then(setData, (e: Error) => setError(e.message))
  }, [caseId])
  useEffect(load, [load])

  if (error) return <p className="alert" role="alert">{error}</p>
  if (!data) return <p className="muted">순위표를 가져오는 중입니다.</p>
  return (
    <div className="ranking">
      {data.ranking.length ? (
        <ol>
          {data.ranking.map((r, i) => (
            <li key={i} className={r.me ? 'me' : undefined}>
              <b>{r.rank}위</b>
              <span>{r.name ?? '이름 없는 요원'}{r.me && ' (나)'}<small>질문 {r.questions}개 · 힌트 {r.hints}개</small></span>
              <b>{clock(r.seconds)}</b>
            </li>
          ))}
        </ol>
      ) : (
        <p>아직 해결한 요원이 없습니다. 첫 번째 주인공이 되어 보세요.</p>
      )}
      <p className="muted">첫 플레이에 해결한 기록만 올라갑니다.</p>
      {!data.nickname && data.ranking.some((r) => r.me) && <NicknameForm current={null} onSaved={load} />}
    </div>
  )
}
