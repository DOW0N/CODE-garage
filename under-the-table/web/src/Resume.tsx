import { type FormEvent, useState } from 'react'
import { api } from './api.ts'
import { Modal } from './ui.tsx'

/** 접속 주소가 바뀌거나 다른 기기로 옮겨도 코드로 기록을 이어 간다. */
export default function Resume({ onDone }: { onDone: () => void }) {
  const [code, setCode] = useState('')
  const [open, setOpen] = useState(false)
  const [error, setError] = useState('')

  async function show() {
    setOpen(true)
    setError('')
    try {
      const mine = (await api<{ code: string }>('/code', {})).code
      setCode(`${mine.slice(0, 4)}-${mine.slice(4)}`)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function resume(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    try {
      await api('/resume', { code: String(new FormData(e.currentTarget).get('code')) })
      setOpen(false)
      onDone()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <>
      <button onClick={() => void show()}>이어하기</button>
      {open && (
        <Modal title="이어하기" onClose={() => setOpen(false)}>
          <h2>이어하기</h2>
          <p>게임 주소가 바뀌면 이 코드로 기록과 풀던 사건을 이어서 할 수 있습니다. 적어 두세요.</p>
          <p className="code">{code || '불러오는 중'}</p>
          <form onSubmit={(e) => void resume(e)}>
            <label>
              전에 받은 코드
              <input name="code" required maxLength={20} autoComplete="off" autoCapitalize="characters" placeholder="ABCD-2345" />
            </label>
            <p className="muted">코드를 넣으면 지금 이 화면의 기록 대신 그 코드의 기록이 나옵니다.</p>
            {error && <p className="alert" role="alert">{error}</p>}
            <div className="actions">
              <button type="button" onClick={() => setOpen(false)}>닫기</button>
              <button className="primary">이어서 하기</button>
            </div>
          </form>
        </Modal>
      )}
    </>
  )
}
