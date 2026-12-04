import { useEffect, useRef, useState } from 'react'
import { sounds } from '../lib/sound'
import { chip } from '../types/bet'
import Chip from './Chip'

// 내 칩 표시: 칩이 바뀌면 "+3.6" / "−3" 이 떠오르고, 늘어나면 칩 소리
export default function ChipCounter({ value, size = 18 }: { value: number; size?: number }) {
  const prev = useRef(value)
  const [delta, setDelta] = useState<{ n: number; key: number } | null>(null)
  useEffect(() => {
    const d = chip(value - prev.current)
    prev.current = value
    if (d === 0) return
    if (d > 0) sounds.chip()
    setDelta({ n: d, key: Date.now() })
    const t = setTimeout(() => setDelta(null), 1600)
    return () => clearTimeout(t)
  }, [value])
  return (
    <span className="relative inline-flex items-center gap-1 font-bold gold tabular-nums">
      <Chip size={size} /> {value}
      {delta && (
        <span
          key={delta.key}
          className={`absolute -top-5 right-0 text-sm anim-float-up ${delta.n > 0 ? 'text-[#5ee09a]' : 'text-[var(--danger)]'}`}
        >
          {delta.n > 0 ? '+' : '−'}
          {Math.abs(delta.n)}
        </span>
      )}
    </span>
  )
}
