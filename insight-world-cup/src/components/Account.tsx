import { useEffect, useState } from 'react'
import { continueWithGoogle, googleOn, ID_RULE, linkGoogle, loadAccount, loginMethods, toEmail, type MyAccount } from '../lib/account'
import { supabase } from '../lib/supabase'

// 내 계정: 아이디·비밀번호 가입 / 로그인 / 구글 / 랭킹 닉네임 / 로그아웃
export default function Account({ onClose, onChange }: { onClose: () => void; onChange: (a: MyAccount | null) => void }) {
  const [acc, setAcc] = useState<MyAccount | null>(null)
  const [mode, setMode] = useState<'join' | 'login'>('join')
  const [id, setId] = useState('')
  const [pw, setPw] = useState('')
  const [name, setName] = useState('')
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [google, setGoogle] = useState(false)
  const [methods, setMethods] = useState<{ id: string | null; google: boolean } | null>(null)
  const [newPw, setNewPw] = useState('')
  const [bye, setBye] = useState<string | null>(null) // 탈퇴 확인 입력 (null: 닫힘)
  useEffect(() => {
    void loadAccount().then((a) => {
      setAcc(a)
      setName(a?.display_name ?? '')
    })
    void googleOn().then(setGoogle)
    void loginMethods().then(setMethods)
  }, [])
  const refresh = async () => {
    void loginMethods().then(setMethods) // 가입·로그인 직후에도 아이디·구글 연결 상태를 다시 읽는다
    const a = await loadAccount()
    setAcc(a)
    setName(a?.display_name ?? '')
    onChange(a)
  }
  const run = async (f: () => Promise<string | null>) => {
    setBusy(true)
    setMsg(null)
    try {
      setMsg(await f())
    } catch (e) {
      setMsg((e as Error).message)
    }
    setBusy(false)
  }

  const join = () =>
    run(async () => {
      if (!ID_RULE.test(id)) return '아이디는 영문·숫자·_ 4~16자로 정해 주세요.'
      if (pw.length < 8) return '비밀번호는 8자 이상으로 정해 주세요.'
      if (!name.trim() || name.trim().length > 12) return '랭킹 닉네임을 1~12자로 정해 주세요.'
      const { data: free } = await supabase.rpc('display_name_free', { p_name: name })
      if (free === false) return '이미 쓰고 있는 닉네임입니다.'
      // 지금 쓰는 익명 계정을 그대로 회원 계정으로 바꾼다 (그동안의 기록이 이어진다)
      let { error } = await supabase.auth.updateUser({ email: toEmail(id) })
      if (error) return /already|registered|exists/i.test(error.message) ? '이미 있는 아이디입니다.' : error.message
      ;({ error } = await supabase.auth.updateUser({ password: pw }))
      if (error) return error.message
      const { error: nameErr } = await supabase.rpc('set_display_name', { p_name: name })
      if (nameErr) return nameErr.message
      setPw('')
      await refresh()
      return '가입 완료! 이제 4명 이상 함께한 게임이 랭킹에 올라갑니다.'
    })

  const login = () =>
    run(async () => {
      const { error } = await supabase.auth.signInWithPassword({ email: toEmail(id), password: pw })
      if (error) return '아이디 또는 비밀번호가 맞지 않습니다.'
      setPw('')
      await refresh()
      return null
    })

  const rename = () =>
    run(async () => {
      const { error } = await supabase.rpc('set_display_name', { p_name: name })
      if (error) return error.message
      await refresh()
      return '닉네임을 저장했습니다.'
    })

  // 비밀번호 바꾸기: 지금 비밀번호로 한 번 더 확인한 뒤 바꾼다
  const changePw = () =>
    run(async () => {
      if (!methods?.id) return null
      if (newPw.length < 8) return '새 비밀번호는 8자 이상으로 정해 주세요.'
      const { error: wrong } = await supabase.auth.signInWithPassword({ email: toEmail(methods.id), password: pw })
      if (wrong) return '지금 비밀번호가 맞지 않습니다.'
      const { error } = await supabase.auth.updateUser({ password: newPw })
      if (error) return error.message
      setPw('')
      setNewPw('')
      return '✅ 비밀번호를 바꿨어요.'
    })

  // 회원 탈퇴: 계정·랭킹 기록·전적을 바로 지운다 (서버 048). 지운 뒤 새 익명 계정으로 다시 시작
  const leave = () =>
    run(async () => {
      const { error } = await supabase.rpc('delete_my_account')
      if (error) return error.message
      await supabase.auth.signOut()
      location.reload()
      return null
    })

  const logout = async () => {
    await supabase.auth.signOut()
    location.reload() // 새 익명 계정으로 다시 시작
  }

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3 max-h-[90vh] overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="내 계정">
        <div className="flex justify-between items-center">
          <h2 className="font-title text-2xl">👤 내 계정</h2>
          <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
            ✕
          </button>
        </div>

        {acc?.is_member ? (
          <>
            <p className="text-sm">
              {acc.display_name ? (
                <>
                  <b className="gold">{acc.display_name}</b> 님 · 레이팅 {acc.rating} · {acc.games}게임 {acc.wins}승
                </>
              ) : (
                '랭킹에 보일 닉네임을 정해 주세요.'
              )}
            </p>
            <label className="block text-sm space-y-1">
              <span className="muted">랭킹 닉네임 (12자 이하)</span>
              <input className="input" maxLength={12} value={name} onChange={(e) => setName(e.target.value)} />
            </label>
            <button disabled={busy || !name.trim()} onClick={rename} className="btn btn-gold w-full">
              닉네임 저장
            </button>

            {/* 로그인 방법: 비밀번호를 잊어도 들어올 수 있게 구글을 연결해 두기 */}
            <div className="rounded-xl border border-[var(--line)] p-2 space-y-2">
              <p className="text-sm font-bold">🔑 로그인 방법</p>
              <p className="text-xs muted">
                {methods?.id && <>아이디 <b className="text-[var(--text)]">{methods.id}</b> · </>}
                구글 {methods?.google ? '✅ 연결됨' : '연결 안 됨'}
              </p>
              {google && methods && !methods.google && (
                <button disabled={busy} onClick={() => run(linkGoogle)} className="btn btn-ghost w-full text-sm">
                  <span className="font-bold">G</span> 구글 계정 연결하기 <span className="block text-xs font-normal muted">비밀번호를 잊어도 구글로 로그인할 수 있어요</span>
                </button>
              )}
              {methods?.id && (
                <details>
                  <summary className="text-sm cursor-pointer">비밀번호 바꾸기</summary>
                  <div className="space-y-1.5 mt-1.5">
                    <input className="input" type="password" autoComplete="current-password" placeholder="지금 비밀번호" value={pw} onChange={(e) => setPw(e.target.value)} />
                    <input className="input" type="password" autoComplete="new-password" placeholder="새 비밀번호 (8자 이상)" value={newPw} onChange={(e) => setNewPw(e.target.value)} />
                    <button disabled={busy || !pw || !newPw} onClick={changePw} className="btn btn-gold w-full text-sm">
                      비밀번호 바꾸기
                    </button>
                  </div>
                </details>
              )}
            </div>

            <button onClick={logout} className="btn btn-ghost w-full">
              로그아웃
            </button>
            {bye === null ? (
              <button onClick={() => setBye('')} className="text-xs muted underline w-full">
                회원 탈퇴
              </button>
            ) : (
              <div className="rounded-xl border border-[var(--danger)] p-2 space-y-1.5">
                <p className="text-sm font-bold text-[var(--danger)]">회원 탈퇴</p>
                <p className="text-xs">
                  랭킹 닉네임, 랭킹 기록, 내 전적, 로그인 정보(아이디·비밀번호·구글 연결)가 <b>바로 삭제되고 되돌릴 수 없어요.</b> 계속하려면 아래에 <b>탈퇴</b>라고 적어 주세요.
                </p>
                <input className="input" value={bye} onChange={(e) => setBye(e.target.value)} placeholder="탈퇴" aria-label="탈퇴 확인" />
                <div className="grid grid-cols-2 gap-2">
                  <button onClick={() => setBye(null)} className="btn btn-ghost text-sm">
                    취소
                  </button>
                  <button disabled={busy || bye.trim() !== '탈퇴'} onClick={leave} className="btn text-sm disabled:opacity-40" style={{ background: 'var(--danger)', color: '#fff' }}>
                    탈퇴하기
                  </button>
                </div>
              </div>
            )}
          </>
        ) : (
          <>
            <p className="text-sm muted">
              가입 없이도 게임할 수 있어요. 가입하면 기록이 쌓여 🏅 랭킹에 올라갑니다. 모으는 정보는 아이디와 닉네임뿐이에요.{' '}
              <a href="/privacy.html" target="_blank" className="underline">
                개인정보처리방침
              </a>
            </p>
            <div className="grid grid-cols-2 gap-2" role="tablist">
              {(['join', 'login'] as const).map((m) => (
                <button
                  key={m}
                  role="tab"
                  aria-selected={mode === m}
                  onClick={() => setMode(m)}
                  className={`btn ${mode === m ? 'btn-gold' : 'btn-ghost'} !py-1.5 text-sm`}
                >
                  {m === 'join' ? '회원가입' : '로그인'}
                </button>
              ))}
            </div>
            <label className="block text-sm space-y-1">
              <span className="muted">아이디 (영문·숫자 4~16자)</span>
              <input className="input" autoComplete="username" autoCapitalize="none" maxLength={16} value={id} onChange={(e) => setId(e.target.value.trim())} />
            </label>
            <label className="block text-sm space-y-1">
              <span className="muted">비밀번호 {mode === 'join' && '(8자 이상)'}</span>
              <input
                className="input"
                type="password"
                autoComplete={mode === 'join' ? 'new-password' : 'current-password'}
                value={pw}
                onChange={(e) => setPw(e.target.value)}
              />
            </label>
            {mode === 'join' && (
              <label className="block text-sm space-y-1">
                <span className="muted">랭킹 닉네임 (12자 이하)</span>
                <input className="input" maxLength={12} value={name} onChange={(e) => setName(e.target.value)} />
              </label>
            )}
            <button disabled={busy} onClick={mode === 'join' ? join : login} className="btn btn-gold w-full">
              {mode === 'join' ? '가입하기' : '로그인'}
            </button>
            {mode === 'join' ? (
              <p className="text-xs muted">⚠️ 비밀번호를 잊으면 찾을 수 없어요 (메일 인증이 없어요). 잘 기억해 두세요.</p>
            ) : (
              <p className="text-xs muted">로그인하면 이 기기에서 하던 익명 게임 대신 내 계정으로 바뀝니다.</p>
            )}
            {google && (
              <button disabled={busy} onClick={() => run(continueWithGoogle)} className="btn btn-ghost w-full">
                <span className="font-bold">G</span> 구글로 계속하기
              </button>
            )}
          </>
        )}
        {msg && <p className="text-sm gold">{msg}</p>}
      </div>
    </div>
  )
}
