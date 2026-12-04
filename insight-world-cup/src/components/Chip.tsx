// 칩 아이콘: 금색 테두리 안의 입체 축구공 (가운데 검은 오각형 + 둘레의 오각형 조각)
const C = 16
const pentagon = (cx: number, cy: number, r: number, rot: number) =>
  Array.from({ length: 5 }, (_, i) => {
    const a = rot + (i * 2 * Math.PI) / 5
    return `${(cx + r * Math.sin(a)).toFixed(2)},${(cy - r * Math.cos(a)).toFixed(2)}`
  }).join(' ')
const CENTER = pentagon(C, C, 4.3, 0)
// 둘레 오각형: 가운데 오각형의 각 꼭짓점 방향, 공 밖으로 나간 부분은 잘린다
const OUTER = Array.from({ length: 5 }, (_, i) => {
  const a = (i * 2 * Math.PI) / 5
  return pentagon(C + 11 * Math.sin(a), C - 11 * Math.cos(a), 4.6, a + Math.PI)
})
const SEAMS = Array.from({ length: 5 }, (_, i) => {
  const a = (i * 2 * Math.PI) / 5
  return `M${(C + 4.3 * Math.sin(a)).toFixed(2)} ${(C - 4.3 * Math.cos(a)).toFixed(2)}L${(C + 6.7 * Math.sin(a)).toFixed(2)} ${(C - 6.7 * Math.cos(a)).toFixed(2)}`
}).join('')

// ring=false 이면 금색 테두리 없는 축구공 (골 연출용)
export default function Chip({ size = 16, ring = true }: { size?: number; ring?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-label="칩" role="img" className="inline-block shrink-0 align-[-0.18em]">
      <defs>
        <linearGradient id="chip-gold" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fbe39a" />
          <stop offset="1" stopColor="#c48a17" />
        </linearGradient>
        <radialGradient id="chip-ball" cx="0.38" cy="0.32" r="0.75">
          <stop offset="0" stopColor="#ffffff" />
          <stop offset="0.65" stopColor="#eef0f3" />
          <stop offset="1" stopColor="#aeb5c0" />
        </radialGradient>
        <clipPath id="chip-clip">
          <circle cx={C} cy={C} r="12" />
        </clipPath>
      </defs>
      {ring && <circle cx={C} cy={C} r="15.5" fill="url(#chip-gold)" />}
      {ring && <circle cx={C} cy={C} r="12.6" fill="#7a5410" />}
      <circle cx={C} cy={C} r="12" fill="url(#chip-ball)" />
      <g clipPath="url(#chip-clip)" fill="#1c1f26">
        <polygon points={CENTER} />
        {OUTER.map((p) => (
          <polygon key={p} points={p} />
        ))}
        <path d={SEAMS} stroke="#1c1f26" strokeWidth="1" />
      </g>
      <ellipse cx="11.5" cy="9.5" rx="3.6" ry="2.2" fill="#fff" opacity="0.7" />
    </svg>
  )
}
