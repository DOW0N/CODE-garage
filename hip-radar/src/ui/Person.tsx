import type { ReactNode } from 'react'
import type { Signal } from '../game/types.ts'

const CLOTHES = ['#6f8396', '#8a7a6d', '#5f8a80', '#9a7f8f', '#7b7fa3', '#8c8f6a']
const HAIR = ['#2e2a28', '#4a3a30', '#3a3a42', '#6b5444']

/** 입거나 걸친 것 (몸통 위에 그린다) */
const WORN: Record<string, ReactNode> = {
  '후드 집업': <><path d="M13 31q11 11 22 0" fill="none" stroke="#fff" strokeWidth="3" /><path d="M24 36v18" stroke="#fff" strokeWidth="1.5" strokeDasharray="2 2" /></>,
  '대학 점퍼': <><path d="M10 33v19M38 33v19" stroke="#fff" strokeWidth="5" /><path d="M17 39h5v5h-5z" fill="#ffd54a" /></>,
  '정장': <><path d="M18 29l6 8 6-8" fill="#fff" /><path d="M24 34l-2.5 4 2.5 10 2.5-10z" fill="#b3413e" /></>,
  '목에 건 사원증': <><path d="M18 29l6 12 6-12" fill="none" stroke="#1d5fa8" strokeWidth="2" /><rect x="19.5" y="40" width="9" height="11" rx="1.5" fill="#fff" stroke="#1d5fa8" strokeWidth="1.5" /><circle cx="24" cy="44" r="1.8" fill="#1d5fa8" /></>,
}
/** 무릎 위나 손에 든 것 (0,0 ~ 22,20 칸 안에 그린다) */
const HELD: Record<string, ReactNode> = {
  '노트북 백팩': <><path d="M7 4q4-5 8 0" fill="none" stroke="#24303a" strokeWidth="2" /><rect x="3" y="4" width="16" height="16" rx="4" fill="#34495a" /><rect x="6" y="11" width="10" height="6" rx="1" fill="#9fc3da" /></>,
  '전공 서적': <><rect x="2" y="8" width="18" height="5" rx="1" fill="#c65b3c" /><rect x="3" y="13" width="17" height="6" rx="1" fill="#3f6fa5" /><path d="M5 10.5h8M6 16h8" stroke="#fff" strokeWidth="1.2" /></>,
  '태블릿': <><rect x="2" y="5" width="18" height="14" rx="2" fill="#24303a" /><rect x="4" y="7" width="14" height="10" fill="#d9ecf7" /><path d="M6 14l4-4 2 2 4-3" fill="none" stroke="#3f6fa5" strokeWidth="1.4" /></>,
  '환승 안내 화면': <><rect x="5" y="1" width="12" height="19" rx="2" fill="#24303a" /><rect x="6.5" y="3" width="9" height="14" fill="#fff" /><path d="M8.5 7h5l-2-2M13.5 12h-5l2 2" fill="none" stroke="#c2410c" strokeWidth="1.6" /></>,
  '다른 노선 색 카드 지갑': <><rect x="2" y="7" width="18" height="12" rx="2" fill="#7a5a43" /><rect x="5" y="4" width="12" height="7" rx="1" fill="#009bce" /><path d="M2 12h18" stroke="#5d4331" strokeWidth="1.5" /></>,
  '환승 시간표 메모': <><rect x="4" y="3" width="14" height="17" fill="#fff6c9" stroke="#b9a347" /><path d="M7 7h8M7 10.5h8M7 14h5" stroke="#6b5e22" strokeWidth="1.4" /></>,
  '서류 가방': <><path d="M8 6V3h6v3" fill="none" stroke="#4a3222" strokeWidth="2" /><rect x="1" y="6" width="20" height="13" rx="2" fill="#7d5233" /><path d="M1 12h20" stroke="#4a3222" strokeWidth="1.5" /><rect x="9.5" y="10.5" width="3" height="3" fill="#e5c06a" /></>,
  '텀블러': <><path d="M6 5h10l-1.5 15h-7z" fill="#e8e3da" stroke="#5a564e" /><rect x="5" y="2" width="12" height="3.5" rx="1" fill="#5a564e" /><path d="M7 11h8" stroke="#00a23f" strokeWidth="3" /></>,
}

export function Person({ id, cues, signal = 0, me }: { id: number; cues: string[]; signal?: Signal; me?: boolean }) {
  const held = cues.filter(c => HELD[c])
  return (
    <svg className={me ? 'person me' : 'person'} data-signal={signal} viewBox="1 3 46 67" preserveAspectRatio="xMidYMax meet" aria-hidden="true">
      <path d="M12 68V54h24v14" fill="#4a5560" />
      <path d="M8 58V37q0-9 10-9h12q10 0 10 9v21z" fill={me ? 'var(--line)' : CLOTHES[id % CLOTHES.length]} />
      {cues.map(c => WORN[c] && <g key={c}>{WORN[c]}</g>)}
      <circle cx="24" cy="16" r="11" fill="#f3d3b8" />
      <path d="M12.5 16q0-13 11.5-13t11.5 13q-3-6-11.5-6t-11.5 6z" fill={HAIR[(id >>> 1) % HAIR.length]} />
      <circle cx="20" cy="18" r="1.3" fill="#333" /><circle cx="28" cy="18" r="1.3" fill="#333" />
      {held.map((c, i) => <g key={c} transform={`translate(${held.length === 2 ? 1 + i * 24 : 13} 49)`}>{HELD[c]}</g>)}
    </svg>
  )
}
