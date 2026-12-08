import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { CARD_PRICES } from '../types/card'
import { NO_PREDICTION_PENALTY, PREDICTION_RANGE } from '../types/prediction'

const STEP = 2000 // 한 장면 2초 × 5장면 = 10초

// 게임 시작 규칙 설명 (약 10초): 초록 후드 가이드 마스코트가 말풍선으로 핵심 규칙을 알려 준다. 누르면 건너뛴다.
// 방마다 한 번만 (다시 들어와도 안 나온다)
export default function RulesIntro({ roomId, short }: { roomId: string; short: boolean }) {
  const key = `iwc-rules-intro-${roomId}`
  const [step, setStep] = useState(() => {
    try {
      return localStorage.getItem(key) ? -1 : 0
    } catch {
      return 0
    }
  })
  const lines = [
    `${short ? '16강' : '32강'} 월드컵 개막! ⚽ ${short ? 6 : 10}라운드 동안 승부를 펼쳐. 규칙을 짧게 알려 줄게!`,
    `🏆 우승국과 🥉 3위를 예측해! ${short ? '8강 하프타임까지' : '16강 시작 전까지'} 무료로 바꿀 수 있어. 안 하면 −${NO_PREDICTION_PENALTY}칩!`,
    '👟 라운드마다 전반 전·하프타임에 이길 것 같은 팀에 칩을 걸어. 한 번에 최대 5칩!',
    `🔍 정보 카드(S ${CARD_PRICES.S}·A ${CARD_PRICES.A}·B ${CARD_PRICES.B}칩)로 숨은 실력을 읽어 봐. 카드에 쓴 칩은 점수에서 손해가 아니야!`,
    `💰 최종 점수 = 우승국(${PREDICTION_RANGE.champion}점) + 3위(${PREDICTION_RANGE.third}점) 예측 + 남은 칩 + 카드에 쓴 칩. 인기 없는 팀을 맞힐수록 점수가 커!`,
  ]
  const done = step < 0 || step >= lines.length

  useEffect(() => {
    if (done) {
      try {
        localStorage.setItem(key, '1')
      } catch {
        // 저장이 막힌 브라우저에서는 다시 들어오면 한 번 더 나온다
      }
      return
    }
    const t = setTimeout(() => setStep((s) => s + 1), STEP)
    return () => clearTimeout(t)
  }, [step, done, key])

  if (done) return null
  return createPortal(
    <button
      onClick={() => setStep(lines.length)}
      aria-label="규칙 설명 건너뛰기"
      className="fixed inset-0 z-[60] flex flex-col items-center justify-center gap-3 overflow-hidden px-4 text-left"
      style={{ background: 'radial-gradient(ellipse at 50% 25%, #1d5c36 0%, #0b2416 55%, #050b16 100%)' }}
    >
      <span className="stadium-lights" aria-hidden="true" />
      <span className="pitch3d" aria-hidden="true" />
      <p className="relative font-title text-3xl gold text3d anim-fade-in">HOW TO PLAY</p>
      {/* 말풍선: 장면마다 입체로 튀어나온다 */}
      <div key={step} className="relative w-full max-w-sm min-h-[5.5rem] rounded-2xl bg-white px-4 py-3 text-black text-lg font-bold leading-snug shadow-[0_10px_0_#c9c2b0,0_18px_30px_rgba(0,0,0,0.5)] anim-pop3d" aria-live="polite">
        {lines[step]}
        <span className="absolute -bottom-2 left-1/2 -ml-2 w-4 h-4 bg-white rotate-45" aria-hidden="true" />
      </div>
      {/* 가이드 캐릭터: 빙글 돌며 등장 → 통통 → 말할 때마다 들썩 */}
      <div className="relative anim-enter3d">
        <span className="ground-shadow bob-shadow !bottom-0 !h-5" aria-hidden="true" />
        <div className="anim-bob">
          <img key={step} src="/guide.webp" alt="" className="h-[min(42vh,320px)] w-auto char3d anim-talk" />
        </div>
      </div>
      <div className="relative flex gap-1.5" aria-hidden="true">
        {lines.map((_, i) => (
          <span key={i} className={`h-2 w-2 rounded-full ${i <= step ? 'bg-[var(--gold)]' : 'bg-white/30'}`} />
        ))}
      </div>
      <p className="relative text-xs text-white/70">화면을 누르면 건너뜁니다</p>
    </button>,
    document.body,
  )
}
