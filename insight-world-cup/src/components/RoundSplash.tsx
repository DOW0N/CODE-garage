import { createPortal } from 'react-dom'

// 라운드 시작 화면 (2초): "3R · 32강" 큰 글씨가 지나간다. 16강·8강 시작(입고 때)에는 정보 카드 입고 알림도 함께
export default function RoundSplash({ round, stageName, restock }: { round: number; stageName: string; restock: boolean }) {
  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center pointer-events-none bg-black/55">
      <div className="anim-splash text-center">
        <p className="font-title text-2xl text-white/80">{round === 1 ? 'KICK OFF' : `ROUND ${round}`}</p>
        <p className="font-title text-7xl gold drop-shadow-[0_4px_16px_rgba(232,184,74,0.7)]">{stageName}</p>
        {restock && <p className="font-title text-2xl text-white mt-3">📦 정보 카드 입고!</p>}
      </div>
    </div>,
    document.body,
  )
}
