import confetti from 'canvas-confetti'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { sounds } from '../lib/sound'
import Chip from './Chip'

// 종료 연출 (10초). 끝나면 스코어가 보인다.
//   shot(전반 종료·결승): 마스코트가 슈팅 → 공이 골망을 흔듦 → GOAL! → 폭죽
//   save(경기 종료): 마스코트가 골키퍼로 몸을 날려 공을 막아 냄 → SAVE! → 폭죽
export default function GoalCelebration({
  title,
  secondsLeft,
  final,
  upset = false,
  mode = 'shot',
}: {
  title: string
  secondsLeft: number
  final: boolean
  upset?: boolean // 이번 라운드에 이변이 있으면 "UPSET!"
  mode?: 'shot' | 'save'
}) {
  const save = mode === 'save'
  useEffect(() => {
    sounds.whistle()
    const timers: number[] = [window.setTimeout(() => (final ? sounds.champion() : save ? sounds.save() : sounds.goal()), save ? 3500 : 4000)]
    // 공이 골망에 들어가는 순간(약 4초)부터 폭죽을 여러 번 터뜨린다
    for (let i = 0; i < (final ? 9 : 6); i++) {
      timers.push(
        window.setTimeout(() => {
          confetti({ particleCount: final ? 120 : 80, spread: 90, startVelocity: 45, origin: { x: 0.15 + Math.random() * 0.7, y: 0.55 } })
          if (final) confetti({ particleCount: 60, spread: 360, startVelocity: 30, colors: ['#f8dc86', '#e8b84a', '#ffffff'], origin: { x: 0.5, y: 0.3 } })
        }, 4200 + i * 750),
      )
    }
    return () => timers.forEach(clearTimeout)
  }, [final, save])

  // 화면 전체를 덮도록 body 에 바로 그린다 (흐림 효과가 있는 판 안에서는 fixed 가 판 크기로 갇히기 때문)
  return createPortal(
    <div
      className="fixed inset-0 z-50 flex flex-col items-center justify-center gap-6 overflow-hidden"
      style={{ background: 'radial-gradient(ellipse at 50% 35%, #123f26 0%, #081a12 60%, #050b16 100%)' }}
      role="status"
      aria-live="polite"
    >
      <p className="font-title text-4xl text-white anim-fade-in">{title}</p>

      <div className="relative w-[280px] h-[160px]">
        {/* 골대와 골망 */}
        <svg viewBox="0 0 280 160" className={`absolute inset-0 ${save ? '' : 'anim-net-shake'}`}>
          <defs>
            <pattern id="net" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <path d="M0 0H12M0 0V12" stroke="rgba(255,255,255,0.35)" strokeWidth="1.2" />
            </pattern>
          </defs>
          <rect x="16" y="14" width="248" height="140" fill="url(#net)" />
          <path d="M10 158V10H270V158" fill="none" stroke="#fff" strokeWidth="8" strokeLinejoin="round" />
        </svg>
        {save ? (
          // 골키퍼 마스코트: 골문 가운데 서 있다가 오른쪽으로 몸을 날린다
          <div className="absolute left-1/2 top-1/2 -ml-[36px] -mt-[30px] anim-keeper-dive" aria-hidden="true">
            <img src="/mascot.png" alt="" className="w-[72px] h-[72px] rounded-full ring-4 ring-[var(--gold)]" />
            <span className="absolute -left-5 top-6 text-2xl">🧤</span>
            <span className="absolute -right-5 top-6 text-2xl -scale-x-100">🧤</span>
          </div>
        ) : (
          // 슈터 마스코트: 공 뒤에서 몸을 젖혔다가 차고, 골이 들어가면 점프
          <div className="absolute left-1/2 top-1/2 -ml-[32px] -mt-[32px] anim-shooter" aria-hidden="true">
            <img src="/mascot.png" alt="" className="w-16 h-16 rounded-full ring-4 ring-[var(--gold)]" />
            <span className="absolute -right-3 -bottom-3 text-2xl anim-kick-foot">👟</span>
          </div>
        )}
        {/* 날아가는 공 */}
        <div className={`absolute left-1/2 top-1/2 -ml-[22px] -mt-[22px] ${save ? 'anim-ball-save' : 'anim-ball-shot'}`}>
          <Chip size={44} ring={false} />
        </div>
      </div>

      <div className="text-center anim-goal-pop drop-shadow-[0_4px_12px_rgba(232,184,74,0.6)]">
        {(final || upset) && <p className="text-6xl">{final ? '🏆' : '😱'}</p>}
        <p className={`font-title ${upset && !final ? 'upset' : 'gold'} ${final || upset ? 'text-6xl' : 'text-7xl'}`}>
          {final ? 'CHAMPION!' : upset ? 'UPSET!' : save ? 'SAVE!' : 'GOAL!'}
        </p>
        {upset && <p className="text-white/80 text-sm mt-1">언더독 팀이 이겼습니다!</p>}
      </div>
      <p className="text-sm text-white/70">결과 공개까지 {secondsLeft}초</p>
    </div>,
    document.body,
  )
}
