import confetti from 'canvas-confetti'
import { useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { pauseMusic, sounds } from '../lib/sound'

// 종료 연출 (10초, 3D 장면은 lib/scene3d). 끝나면 스코어가 보인다.
//   공이 휘어 날아가 골망을 출렁임 → GOAL! (이변이면 밑에 UPSET!, 결승이면 CHAMPION!) → 폭죽
export default function GoalCelebration({
  title,
  secondsLeft,
  final,
  upset = false,
}: {
  title: string
  secondsLeft: number
  final: boolean
  upset?: boolean // 이번 라운드에 이변이 있으면 GOAL 밑에 "UPSET!"
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  // 3D 장면은 연출 때만 따로 불러온다 (첫 화면을 무겁게 하지 않도록)
  useEffect(() => {
    let stop: (() => void) | undefined
    let cancelled = false
    import('../lib/scene3d')
      .then(({ playScene }) => {
        if (!cancelled && canvas.current) stop = playScene(canvas.current)
      })
      .catch(() => {}) // WebGL이 안 되는 기기: 글씨 연출만 보인다
    return () => {
      cancelled = true
      stop?.()
    }
  }, [])

  useEffect(() => {
    pauseMusic(true) // 연출 중에는 배경음악 없이 골·환호성·폭죽 소리만
    const timers: number[] = [window.setTimeout(() => (final ? sounds.champion() : sounds.goal()), 4000)]
    // 공이 골망에 들어가는 순간(약 4초)부터 폭죽을 여러 번 터뜨린다
    for (let i = 0; i < (final ? 9 : 6); i++) {
      timers.push(
        window.setTimeout(() => {
          sounds.firework()
          confetti({ particleCount: final ? 120 : 80, spread: 90, startVelocity: 45, origin: { x: 0.15 + Math.random() * 0.7, y: 0.55 } })
          if (final) confetti({ particleCount: 60, spread: 360, startVelocity: 30, colors: ['#f8dc86', '#e8b84a', '#ffffff'], origin: { x: 0.5, y: 0.3 } })
        }, 4200 + i * 750),
      )
    }
    return () => {
      timers.forEach(clearTimeout)
      pauseMusic(false)
    }
  }, [final])

  // 화면 전체를 덮도록 body 에 바로 그린다 (흐림 효과가 있는 판 안에서는 fixed 가 판 크기로 갇히기 때문)
  const hit = 3.95 // 공이 골망에 닿는 순간 (scene3d HIT_TIME 과 맞춘다)
  return createPortal(
    <div className="fixed inset-0 z-50 overflow-hidden bg-[#06121f]" role="status" aria-live="polite">
      <canvas ref={canvas} className="absolute inset-0 w-full h-full" aria-hidden="true" />
      <span className="impact-flash" style={{ animationDelay: `${hit}s` }} aria-hidden="true" />
      <div className="absolute inset-x-0 top-[9%] text-center">
        <p className="font-title text-4xl text-white anim-fade-in drop-shadow-[0_4px_10px_rgba(0,0,0,0.7)]">{title}</p>
      </div>
      <div className="absolute inset-x-0 top-[40%] text-center anim-goal-pop drop-shadow-[0_4px_12px_rgba(232,184,74,0.6)]" style={{ animationDelay: `${hit + 0.15}s` }}>
        <p className="font-title text3d gold text-7xl">GOAL!</p>
        {final && <p className="font-title text3d gold text-5xl mt-3">🏆 CHAMPION!</p>}
        {upset && !final && (
          <>
            <p className="font-title text3d upset text-5xl mt-3">😱 UPSET!</p>
            <p className="text-white/90 text-sm mt-1 drop-shadow">언더독 팀이 이겼습니다!</p>
          </>
        )}
      </div>
      <p className="absolute inset-x-0 bottom-[calc(1.5rem+env(safe-area-inset-bottom))] text-center text-sm text-white/80 drop-shadow">
        결과 공개까지 {secondsLeft}초
      </p>
    </div>,
    document.body,
  )
}
