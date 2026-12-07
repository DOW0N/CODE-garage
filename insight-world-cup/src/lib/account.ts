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

// 회원 계정에 구글을 연결해 둔다 (비밀번호를 잊어도 구글로 로그인). 돌아오면 finishGoogleRedirect 가 결과를 알려 준다
const LINKING = 'iwc-linking'
export const linkGoogle = async () => {
  sessionStorage.setItem(LINKING, '1')
  const { error } = await supabase.auth.linkIdentity({ provider: 'google', options: { redirectTo: location.origin } })
  if (error) sessionStorage.removeItem(LINKING)
  if (error && /manual linking/i.test(error.message)) return '지금은 구글 연결을 쓸 수 없어요. (운영자: Supabase 로그인 설정에서 "Allow manual linking"을 켜 주세요)'
  return error?.message ?? null
}

// 내 로그인 방법: 아이디(있으면)와 구글 연결 여부
export const loginMethods = async () => {
  const { data } = await supabase.auth.getUser()
  const ids = data.user?.identities ?? []
  const email = data.user?.email ?? ''
  return {
    id: email.endsWith('@' + ID_DOMAIN) ? email.slice(0, -ID_DOMAIN.length - 1) : null,
    google: ids.some((i) => i.provider === 'google'),
  }
}

// 구글에서 돌아왔을 때 (Home 에서 한 번 부른다). 안내할 말이 있으면 돌려준다
//   익명으로 "구글로 계속하기" → 이미 다른 계정에 연결된 구글이면 그 계정으로 로그인
//   회원이 "구글 연결하기" → 이미 다른 계정에 연결된 구글이면 바꾸지 않고 알려 준다
export const finishGoogleRedirect = (): string | null => {
  const linking = sessionStorage.getItem(LINKING)
  sessionStorage.removeItem(LINKING)
  const q = new URLSearchParams(location.search + '&' + location.hash.slice(1))
  if (q.get('error_code') !== 'identity_already_exists') return linking && !q.get('error') ? '✅ 구글 계정을 연결했어요. 이제 구글로도 로그인할 수 있어요.' : null
  history.replaceState(history.state, '', location.pathname)
  if (linking) return '이 구글 계정은 이미 다른 계정에 연결되어 있어서 연결하지 못했어요.'
  void supabase.auth.signInWithOAuth({ provider: 'google', options: { redirectTo: location.origin } })
  return null
}
