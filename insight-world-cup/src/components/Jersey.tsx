import type { Kit } from '../data/countries'

// 나라별 유니폼 아이콘 (주색 몸판 + 보조색 소매·깃, 아르헨티나 세로줄, 크로아티아 체크)
export default function Jersey({ kit, code, size = 18 }: { kit: Kit; code: string; size?: number }) {
  const fill = kit.pattern === 'solid' ? kit.main : `url(#kit-${code})`
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" aria-hidden="true" className="inline-block shrink-0 drop-shadow">
      <defs>
        {kit.pattern === 'stripes' && (
          <pattern id={`kit-${code}`} width="5" height="20" patternUnits="userSpaceOnUse">
            <rect width="5" height="20" fill={kit.trim} />
            <rect width="2.5" height="20" fill={kit.main} />
          </pattern>
        )}
        {kit.pattern === 'checker' && (
          <pattern id={`kit-${code}`} width="6" height="6" patternUnits="userSpaceOnUse">
            <rect width="6" height="6" fill={kit.trim} />
            <rect width="3" height="3" fill={kit.main} />
            <rect x="3" y="3" width="3" height="3" fill={kit.main} />
          </pattern>
        )}
      </defs>
      {/* 몸판 */}
      <path
        d="M6.5 2.2L3.2 3.6 1 7.6l3 1.6 1-1.4V18.5h10V7.8l1 1.4 3-1.6-2.2-4L13.5 2.2C12.8 3.6 11.5 4.3 10 4.3S7.2 3.6 6.5 2.2Z"
        fill={fill}
        stroke="rgba(0,0,0,0.35)"
        strokeWidth="0.6"
      />
      {/* 소매 끝과 깃 */}
      <path d="M1 7.6l3 1.6 0.7-1-3-1.7ZM19 7.6l-3 1.6-0.7-1 3-1.7Z" fill={kit.trim} />
      <path d="M6.5 2.2C7.2 3.6 8.5 4.3 10 4.3S12.8 3.6 13.5 2.2" fill="none" stroke={kit.trim} strokeWidth="1.3" />
    </svg>
  )
}
