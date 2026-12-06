import confetti from 'canvas-confetti'
import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { sounds } from '../lib/sound'
import Chip from './Chip'

// 종료 연출 (10초). 끝나면 스코어가 보인다.
//   shot(전반 종료·결승): 공격수 마스코트가 슈팅 → 공이 골망을 흔듦 → GOAL! → 폭죽
//   save(경기 종료): 골키퍼 마스코트가 몸을 날려 공을 막아 냄 → SAVE! → 폭죽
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
  const hit = save ? '3.45s' : '3.95s' // 공이 골망·장갑에 닿는 순간: 화면 번쩍 + 카메라 흔들림
  return createPortal(
    <div
      className="fixed inset-0 z-50 flex flex-col items-center justify-center gap-6 overflow-hidden"
      style={{ background: 'radial-gradient(ellipse at 50% 25%, #1d5c36 0%, #0b2416 55%, #050b16 100%)' }}
      role="status"
      aria-live="polite"
    >
      {/* 경기장 조명과 원근감 있는 잔디 바닥 */}
      <span className="stadium-lights" aria-hidden="true" />
      <span className="pitch3d" aria-hidden="true" />
      <span className="impact-flash" style={{ animationDelay: hit }} aria-hidden="true" />

      <p className="relative font-title text-4xl text-white anim-fade-in drop-shadow-[0_4px_10px_rgba(0,0,0,0.6)]">{title}</p>

      <div className="relative w-[280px] h-[160px] cam-shake" style={{ animationDelay: hit }}>
        {/* 골대: 뒤쪽 틀과 옆 그물로 깊이를 낸다 */}
        <svg viewBox="0 0 280 160" className={`absolute inset-0 overflow-visible drop-shadow-[0_12px_14px_rgba(0,0,0,0.55)] ${save ? '' : 'anim-net-shake'}`}>
          <defs>
            <pattern id="net" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <path d="M0 0H12M0 0V12" stroke="rgba(255,255,255,0.4)" strokeWidth="1.2" />
            </pattern>
            <linearGradient id="post" x1="0" x2="1">
              <stop offset="0" stopColor="#cfd6dd" />
              <stop offset="0.45" stopColor="#ffffff" />
              <stop offset="1" stopColor="#9aa4ad" />
            </linearGradient>
          </defs>
          <path d="M10 10L34 30V150L10 158ZM270 10L246 30V150L270 158Z" fill="url(#net)" opacity="0.8" />
          <rect x="34" y="30" width="212" height="120" fill="url(#net)" />
          <path d="M34 150V30H246V150" fill="none" stroke="#c8d0d8" strokeWidth="3" />
          <path d="M10 10L34 30M270 10L246 30" stroke="#c8d0d8" strokeWidth="3" />
          <path d="M10 158V10H270V158" fill="none" stroke="url(#post)" strokeWidth="9" strokeLinejoin="round" />
        </svg>
        {save ? (
          // 골키퍼(1번) 마스코트: 골문 가운데서 좌우를 살피다 몸을 날린다
          <div className="absolute left-1/2 top-1/2 -ml-[36px] -mt-[66px] anim-keeper-dive">
            <span className="ground-shadow" aria-hidden="true" />
            <img src="/keeper.webp" alt="" aria-hidden="true" className="relative h-[132px] w-auto char3d" />
          </div>
        ) : (
          // 공격수(10번) 마스코트: 몸을 비틀어 젖혔다가 차고, 골이 들어가면 점프
          <div className="absolute left-1/2 top-1/2 anim-shooter">
            <span className="ground-shadow" aria-hidden="true" />
            <img src="/striker.webp" alt="" aria-hidden="true" className="relative h-[150px] w-auto char3d" />
          </div>
        )}
        {/* 날아가는 공 */}
        <div className={`absolute left-1/2 top-1/2 -ml-[22px] -mt-[22px] ball3d ${save ? 'anim-ball-save' : 'anim-ball-shot'}`}>
          <Chip size={44} ring={false} />
        </div>
      </div>

      <div className="relative text-center anim-goal-pop drop-shadow-[0_4px_12px_rgba(232,184,74,0.6)]">
        {(final || upset) && <p className="text-6xl">{final ? '🏆' : '😱'}</p>}
        <p className={`font-title text3d ${upset && !final ? 'upset' : 'gold'} ${final || upset ? 'text-6xl' : 'text-7xl'}`}>
          {final ? 'CHAMPION!' : upset ? 'UPSET!' : save ? 'SAVE!' : 'GOAL!'}
        </p>
        {upset && <p className="text-white/80 text-sm mt-1">언더독 팀이 이겼습니다!</p>}
      </div>
      <p className="relative text-sm text-white/70">결과 공개까지 {secondsLeft}초</p>
    </div>,
    document.body,
  )
}
