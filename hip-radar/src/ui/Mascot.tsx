/** 레이더 안테나를 단 둥근 쿠션 같은 마스코트. */
export function Mascot({ size }: { size: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 120 120" aria-hidden="true" className="mascot">
      <g fill="none" stroke="var(--line)" strokeWidth="4" strokeLinecap="round">
        <path className="ping" d="M46 20a20 20 0 0 1 28 0" />
        <path className="ping late" d="M37 11a33 33 0 0 1 46 0" />
        <path d="M60 32v18" stroke="var(--ink)" />
      </g>
      <circle cx="60" cy="30" r="6" fill="var(--line)" />
      <path d="M60 56C46 42 14 48 14 78c0 22 20 30 46 30s46-8 46-30c0-30-32-36-46-22Z" fill="#ffd9a8" stroke="var(--ink)" strokeWidth="4" strokeLinejoin="round" />
      <path d="M60 57v14" stroke="var(--ink)" strokeWidth="4" strokeLinecap="round" />
      <circle cx="42" cy="82" r="4" fill="var(--ink)" />
      <circle cx="78" cy="82" r="4" fill="var(--ink)" />
      <path d="M53 90q7 6 14 0" fill="none" stroke="var(--ink)" strokeWidth="4" strokeLinecap="round" />
    </svg>
  )
}
