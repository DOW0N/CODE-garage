// 칩 아이콘: 금색 테두리 축구공
export default function Chip({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-label="칩" role="img" className="inline-block shrink-0 align-[-0.15em]">
      <circle cx="12" cy="12" r="11.5" fill="#e8b84a" />
      <circle cx="12" cy="12" r="9.2" fill="#fff" />
      <polygon points="12,8.2 15.4,10.6 14.1,14.6 9.9,14.6 8.6,10.6" fill="#1b1b1b" />
      <path
        d="M12 3v5.2M20.6 9.2l-5.2 1.4M17.4 19.2l-3.3-4.6M6.6 19.2l3.3-4.6M3.4 9.2l5.2 1.4"
        stroke="#1b1b1b"
        strokeWidth="1.3"
      />
    </svg>
  )
}
