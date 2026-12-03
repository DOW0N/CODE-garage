// 배팅 버튼 아이콘: 스터드가 박힌 축구화 (옆모습)
export default function Boot({ size = 22, color = '#ff8a3d' }: { size?: number; color?: string }) {
  return (
    <svg width={size} height={(size * 22) / 34} viewBox="0 0 34 22" aria-hidden="true" className="inline-block shrink-0">
      {/* 갑피 */}
      <path d="M2 13.5C2 9.5 4.5 8 8.5 8H14C15.6 5.2 18 2.5 21.5 2.5H24C25 6 27.5 9 31.2 10.6C32.6 11.3 32.6 14.5 30.8 15H4C2.8 15 2 14.5 2 13.5Z" fill={color} />
      {/* 하이라이트와 줄무늬 */}
      <path d="M5 10.2C7 9.4 10 9.3 13 9.4" stroke="#fff" strokeOpacity="0.55" strokeWidth="1.2" strokeLinecap="round" fill="none" />
      <path d="M17 13.5L20.5 7M20.5 13.8L23.8 7.8M24 14L26.8 9.3" stroke="#fff" strokeWidth="1.6" strokeLinecap="round" />
      {/* 끈 */}
      <path d="M15.5 7.2L18.5 8.2M16.8 5.5L19.6 6.6M18.4 4L21 5.2" stroke="#1c1f26" strokeWidth="0.9" strokeLinecap="round" />
      {/* 밑창과 스터드 */}
      <path d="M3 15H31.5C31.5 16.4 30.6 17 29.4 17H4.6C3.6 17 3 16.2 3 15Z" fill="#1c1f26" />
      {[6, 11, 16.5, 22, 27].map((x) => (
        <rect key={x} x={x - 1.1} y="16.6" width="2.2" height="3.2" rx="0.9" fill="#d8dde6" />
      ))}
    </svg>
  )
}
