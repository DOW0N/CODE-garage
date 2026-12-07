import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'

const FN = 'https://jxwrxmmsnzhpxixqjbkv.supabase.co/functions/v1/push'
const ios = /iPhone|iPad|iPod/.test(navigator.userAgent)
const installed = matchMedia('(display-mode: standalone)').matches || (navigator as { standalone?: boolean }).standalone === true
const supported = 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window

// 공개 열쇠(base64url) → 브라우저가 원하는 바이트
const toBytes = (b64: string) => {
  const s = atob((b64 + '='.repeat((4 - (b64.length % 4)) % 4)).replace(/-/g, '+').replace(/_/g, '/'))
  return Uint8Array.from(s, (c) => c.charCodeAt(0))
}

// 🔔 배팅 시간 알림 켜기·끄기 (서버 050). 앱을 안 보고 있어도 배팅 시간이 시작되면 휴대폰 알림
export default function PushToggle() {
  const [on, setOn] = useState<boolean | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  useEffect(() => {
    if (!supported) return
    // ready 는 등록 전이면 끝없이 기다리므로, 지금 등록된 것만 본다 (없으면 꺼짐)
    void navigator.serviceWorker
      .getRegistration()
      .then((r) => r?.pushManager.getSubscription() ?? null)
      .then((s) => setOn(!!s && Notification.permission === 'granted'))
      .catch(() => setOn(false))
  }, [])

  if (!supported)
    return ios && !installed ? (
      <p className="text-xs muted rounded-xl border border-[var(--line)] p-2">
        🔔 아이폰에서 배팅 시간 알림을 받으려면 Safari <b>공유</b> 버튼 → <b>홈 화면에 추가</b> 후, 홈 화면의 아이콘으로 열어 주세요.
      </p>
    ) : null

  const turnOn = async () => {
    setBusy(true)
    setMsg(null)
    try {
      if ((await Notification.requestPermission()) !== 'granted') throw new Error('알림이 차단되어 있어요. 브라우저(또는 휴대폰) 설정에서 이 사이트 알림을 허용해 주세요.')
      const { publicKey } = await (await fetch(FN)).json()
      if (!publicKey) throw new Error('알림 서버가 아직 준비되지 않았어요.')
      const reg = (await navigator.serviceWorker.getRegistration()) ?? (await navigator.serviceWorker.register('/sw.js'))
      await navigator.serviceWorker.ready
      const sub = (await reg.pushManager.getSubscription()) ?? (await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: toBytes(publicKey) }))
      const j = sub.toJSON()
      const { error } = await supabase.rpc('save_push_sub', { p_endpoint: j.endpoint, p_p256dh: j.keys?.p256dh, p_auth: j.keys?.auth })
      if (error) throw error
      setOn(true)
      setMsg('✅ 배팅 시간이 시작되면 알려 드릴게요.')
    } catch (e) {
      const m = (e as Error).message
      setMsg(/permission|denied|NotAllowed/i.test(m) ? '이 브라우저에서는 알림을 켤 수 없어요. 휴대폰 설정에서 이 사이트(또는 앱) 알림을 허용했는지 확인해 주세요.' : m)
    }
    setBusy(false)
  }
  const turnOff = async () => {
    setBusy(true)
    const sub = await (await navigator.serviceWorker.getRegistration())?.pushManager.getSubscription()
    if (sub) {
      await supabase.rpc('delete_push_sub', { p_endpoint: sub.endpoint })
      await sub.unsubscribe()
    }
    setOn(false)
    setMsg(null)
    setBusy(false)
  }

  return (
    <div className="space-y-1">
      <button disabled={busy || on === null} onClick={on ? turnOff : turnOn} className={`btn ${on ? 'btn-ghost' : 'btn-gold'} w-full`} aria-pressed={!!on}>
        {on ? '🔔 배팅 시간 알림 켜짐 (누르면 끄기)' : '🔔 배팅 시간 알림 켜기'}
        {!on && <span className="block text-xs font-normal opacity-80">다른 앱을 보고 있어도 배팅 시간을 알려 줘요</span>}
      </button>
      {msg && <p className={`text-xs ${msg.startsWith('✅') ? 'gold' : 'text-[var(--danger)]'}`}>{msg}</p>}
    </div>
  )
}
