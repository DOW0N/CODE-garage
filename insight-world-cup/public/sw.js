// 배팅 시간 알림을 받아 휴대폰 알림으로 보여 준다 (서버 050 + Edge Function push). 캐시는 하지 않는다
self.addEventListener('push', (e) => {
  const d = e.data ? e.data.json() : {}
  e.waitUntil(
    self.registration.showNotification(d.title || '⚽ 배팅 시간!', {
      body: d.body || '배팅 시간이 시작됐어요.',
      tag: d.tag,
      renotify: true,
      icon: '/icon-192.png',
      badge: '/icon-192.png',
      vibrate: [200, 100, 200],
      data: { url: d.url || '/' },
    }),
  )
})

// 알림을 누르면 열려 있는 앱으로, 없으면 새로 연다
self.addEventListener('notificationclick', (e) => {
  e.notification.close()
  e.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((list) => {
      for (const c of list) if ('focus' in c) return c.focus()
      return self.clients.openWindow((e.notification.data && e.notification.data.url) || '/')
    }),
  )
})
