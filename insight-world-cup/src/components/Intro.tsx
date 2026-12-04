import { useEffect, useState } from 'react'

const LENGTH = 3000 // 인트로 길이 (ms). 화면을 누르면 바로 끝난다

// 시작 인트로: 조명 → 마스코트가 떨어지며 튐 → 공이 굴러옴·고개 갸웃 → 렌즈 반짝 → 제목 쾅 → 렌즈 속으로 확대되며 포스터로
export default function Intro({ onDone }: { onDone: () => void }) {
  const [leaving, setLeaving] = useState(false)
  useEffect(() => {
    const t1 = setTimeout(() => setLeaving(true), LENGTH - 500)
    const t2 = setTimeout(onDone, LENGTH)
    return () => {
      clearTimeout(t1)
      clearTimeout(t2)
    }
  }, [onDone])

  return (
    <button
      onClick={onDone}
      aria-label="인트로 건너뛰기"
      className={`intro fixed inset-0 z-50 flex flex-col items-center justify-center overflow-hidden bg-[#050a1c] ${leaving ? 'intro-leave' : ''}`}
    >
      <span className="intro-spot" aria-hidden="true" />
      <span className="relative">
        <span className="intro-mascot block">
          <img src="/mascot.png" alt="" className="w-44 h-44 rounded-full ring-4 ring-[var(--gold)] shadow-2xl" />
          {/* 마스코트 돋보기 렌즈 자리에서 반짝 */}
          <span className="intro-glint" aria-hidden="true" />
        </span>
        <span className="intro-ball" aria-hidden="true">
          ⚽
        </span>
      </span>
      <span className="intro-shadow" aria-hidden="true" />
      <span className="intro-title font-title text-5xl leading-none mt-6 text-center">
        <span className="gold">INSIGHT</span>
        <br />
        <span className="text-white">WORLD CUP</span>
      </span>
      <span className="intro-stars gold tracking-[0.4em] mt-3 text-sm" aria-hidden="true">
        ★ ★ ★ ★ ★
      </span>
      <span className="absolute bottom-6 text-xs text-white/50">화면을 누르면 건너뜁니다</span>
    </button>
  )
}
