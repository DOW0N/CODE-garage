// Edge Function "push": 배팅 시간 알림 보내기 (서버 050 과 짝)
//   GET  → 앱이 알림을 켤 때 쓰는 공개 열쇠(VAPID public key). 처음 불릴 때 열쇠를 만들어 DB(push_config)에 저장한다
//   POST → DB 트리거(notify_betting)가 { room, secret } 으로 부른다. 비밀값이 맞으면 그 방 선수들의 기기에 알림
// Supabase 대시보드 → Edge Functions → 함수 이름 push → 이 파일 전체를 붙여 넣고 Deploy. "Verify JWT" 는 끈다.
import webpush from 'npm:web-push@3.6.7'
import { createClient } from 'npm:@supabase/supabase-js@2'

const secretKey = (() => {
  try {
    return JSON.parse(Deno.env.get('SUPABASE_SECRET_KEYS') ?? '{}').default as string | undefined
  } catch {
    return undefined
  }
})() ?? Deno.env.get('SUPABASE_SERVICE_ROLE_KEY')!
const db = createClient(Deno.env.get('SUPABASE_URL')!, secretKey, { auth: { persistSession: false } })
const cors = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'content-type' }

type Config = { hook_secret: string; public_key: string | null; private_key: string | null }
const loadConfig = async (): Promise<Config> => {
  const { data, error } = await db.from('push_config').select('hook_secret, public_key, private_key').eq('id', 1).single()
  if (error) throw error
  if (data.public_key) return data
  // 처음 한 번: 열쇠 만들기 (동시에 두 번 불려도 먼저 저장된 하나만 남는다)
  const k = webpush.generateVAPIDKeys()
  await db.from('push_config').update({ public_key: k.publicKey, private_key: k.privateKey }).eq('id', 1).is('public_key', null)
  const again = await db.from('push_config').select('hook_secret, public_key, private_key').eq('id', 1).single()
  if (again.error) throw again.error
  return again.data
}

Deno.serve(async (req) => {
  if (req.method === 'OPTIONS') return new Response('ok', { headers: cors })
  try {
    const cfg = await loadConfig()
    if (req.method === 'GET') return Response.json({ publicKey: cfg.public_key }, { headers: cors })

    const { room, secret } = await req.json()
    if (!secret || secret !== cfg.hook_secret) return new Response('forbidden', { status: 403 })
    webpush.setVapidDetails('https://insight-world-cup.vercel.app', cfg.public_key!, cfg.private_key!)
    const { data: targets, error } = await db.rpc('push_targets', { p_room: room })
    if (error) throw error

    const gone: string[] = []
    await Promise.all(
      (targets ?? []).map(async (t: { endpoint: string; p256dh: string; auth: string; shown_round: number; stage: string; deadline: string | null }) => {
        const left = t.deadline ? Math.max(60, Math.round((new Date(t.deadline).getTime() - Date.now()) / 1000)) : 300
        const payload = JSON.stringify({
          title: '⚽ 배팅 시간!',
          body: `${t.shown_round}R ${t.stage === 'pre' ? '전반 전' : '하프타임'} 배팅이 시작됐어요. 놓치면 감점이에요!`,
          tag: `bet-${room}`,
          url: '/',
        })
        try {
          await webpush.sendNotification({ endpoint: t.endpoint, keys: { p256dh: t.p256dh, auth: t.auth } }, payload, { TTL: left, urgency: 'high' })
        } catch (e) {
          const code = (e as { statusCode?: number }).statusCode
          if (code === 404 || code === 410) gone.push(t.endpoint) // 알림을 끈 기기
        }
      }),
    )
    if (gone.length) await db.from('push_subs').delete().in('endpoint', gone)
    return Response.json({ sent: (targets ?? []).length - gone.length, removed: gone.length })
  } catch (e) {
    return new Response(String((e as Error).message ?? e), { status: 500, headers: cors })
  }
})
