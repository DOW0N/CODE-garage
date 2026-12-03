import { useState } from 'react'

// 밤 경기장 / 낮 경기장 선택. 이 휴대폰에만 기억한다.
export default function ThemeToggle() {
  const [theme, setTheme] = useState(document.documentElement.dataset.theme ?? 'night')
  const next = theme === 'night' ? 'day' : 'night'
  return (
    <button
      onClick={() => {
        document.documentElement.dataset.theme = next
        try {
          localStorage.setItem('iwc-theme', next)
        } catch {
          // 저장이 막힌 브라우저에서는 이번 화면에만 적용
        }
        setTheme(next)
      }}
      className="absolute top-3 right-3 z-20 btn btn-ghost !px-3 !py-1.5 text-sm backdrop-blur"
      aria-label={next === 'day' ? '낮 경기장으로 바꾸기' : '밤 경기장으로 바꾸기'}
    >
      {theme === 'night' ? '🌙 밤' : '☀️ 낮'}
    </button>
  )
}
