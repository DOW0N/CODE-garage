import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

// 배팅 시간 알림을 받는 서비스 워커 (public/sw.js). 캐시는 하지 않는다
if ('serviceWorker' in navigator) void navigator.serviceWorker.register('/sw.js').catch(() => {})

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
