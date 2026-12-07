import { useEffect, useRef, useState } from 'react'
import { sounds } from '../lib/sound'
import { chip } from '../types/bet'
import Chip from './Chip'

// 내 칩 표시: 칩이 바뀌면 "+3.6" / "−3" 이 떠오르고, 숫자가 굴러가듯 바뀐다.
// 늘어나면 칩 여러 개가 날아와 들어오고 칩 소리
export default function ChipCounter({ value, size = 18 }: { value: number; size?: number }) {
  const prev = useRef(value)
  const [shown, setShown] = useState(value)
  const [delta, setDelta] = useState<{ n: number; key: number } | null>(null)
  useEffect(() => {
    const from = prev.current
    const d = chip(value - from)
    prev.current = value
    if (d === 0) return
    if (d > 0) sounds.chip()
    setDelta({ n: d, key: Date.now() })
    // 0.8초 동안 숫자를 이전 값에서 새 값으로 굴린다
    const start = performance.now()
    let raf = requestAnimationFrame(function step(now) {
      const k = Math.min(1, (now - start) / 800)
      setShown(chip(from + (value - from) * (1 - (1 - k) ** 3)))
      if (k < 1) raf = requestAnimationFrame(step)
    })
    const t = setTimeout(() => setDelta(null), 1600)
    return () => {
      cancelAnimationFrame(raf)
      setShown(value)
      clearTimeout(t)
    }
  }, [value])
  return (
    <span className="relative inline-flex items-center gap-1 font-bold gold tabular-nums">
      <span className={delta && delta.n > 0 ? 'anim-chip-pop' : ''} key={`pop-${delta?.key}`}>
        <Chip size={size} />
      </span>{' '}
      {shown}
      {delta && delta.n > 0 && (
        // 칩 5개가 아래쪽 여러 방향에서 날아와 내 칩으로 들어온다
        <span key={`fly-${delta.key}`} aria-hidden="true">
          {[0, 1, 2, 3, 4].map((i) => (
            <span
              key={i}
              className="absolute left-0 top-0 anim-chip-fly"
              style={{ ['--fx' as string]: `${(i - 2) * 26}px`, ['--fy' as string]: `${50 + (i % 2) * 18}px`, animationDelay: `${i * 70}ms` }}
            >
              <Chip size={size} />
            </span>
          ))}
        </span>
      )}
      {delta && (
        <span
          key={`d-${delta.key}`}
          className={`absolute -top-5 right-0 text-sm anim-float-up ${delta.n > 0 ? 'text-[#5ee09a]' : 'text-[var(--danger)]'}`}
        >
          {delta.n > 0 ? '+' : '−'}
          {Math.abs(delta.n)}
        </span>
      )}
    </span>
  )
}
