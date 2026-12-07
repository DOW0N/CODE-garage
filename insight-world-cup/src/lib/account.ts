import { supabase } from './supabase'

// 아이디는 Supabase 로그인용 이메일 자리에 넣는다. 메일은 보내지 않는다 (대시보드에서 Confirm email 끔)
const ID_DOMAIN = 'players.insight-world-cup.app'
export const toEmail = (id: string) => `${id.toLowerCase()}@${ID_DOMAIN}`
export const ID_RULE = /^[a-z0-9_]{4,16}$/i

export interface MyAccount {
  is_member: boolean
  display_name: string | null
  rating: number
  games: number
  wins: number
}

export const loadAccount = async (): Promise<MyAccount | null> => {
  const { data } = await supabase.rpc('my_account')
  return (data?.[0] as MyAccount | undefined) ?? null
}

// 구글 로그인이 대시보드에서 켜져 있을 때만 버튼을 보여 준다
export const googleOn = async () => {
  try {
    const r = await fetch('https://jxwrxmmsnzhpxixqjbkv.supabase.co/auth/v1/settings', {
      headers: { apikey: 'sb_publishable_Zqa6NCaKqUCNrGFH0OTv7w_0osdM5F4' },
    })
    return !!(await r.json()).external?.google
  } catch {
    return false
  }
}

// 구글: 익명 계정에 구글을 연결한다(기록 이어짐). 이미 다른 계정에 연결된 구글이면 돌아온 뒤 그 계정으로 로그인
export const continueWithGoogle = async () => {
  const redirectTo = location.origin
  const { data } = await supabase.auth.getUser()
  if (data.user?.is_anonymous) {
    const { error } = await supabase.auth.linkIdentity({ provider: 'google', options: { redirectTo } })
    if (!error) return null
  }
  const { error } = await supabase.auth.signInWithOAuth({ provider: 'google', options: { redirectTo } })
  return error?.message ?? null
}

// 구글 연결에서 돌아왔는데 "이미 연결된 구글"이면 그 계정으로 로그인 (Home 에서 한 번 부른다)
export const finishGoogleRedirect = () => {
  const q = new URLSearchParams(location.search + '&' + location.hash.slice(1))
  if (q.get('error_code') === 'identity_already_exists') {
    history.replaceState(history.state, '', location.pathname)
    void supabase.auth.signInWithOAuth({ provider: 'google', options: { redirectTo: location.origin } })
  }
}
