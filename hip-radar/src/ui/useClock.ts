import { useCallback, useEffect, useRef, useState } from 'react'

/** 휴대폰을 옆으로 돌린 상태. app.css의 .turn과 같은 조건이다. */
const sideways = matchMedia('(orientation: landscape) and (max-height: 500px)')

/** 화면이 켜져 있고 세로일 때만 참 */
export function useVisible(): boolean {
  const now = () => document.visibilityState !== 'hidden' && !sideways.matches
  const [visible, setVisible] = useState(now)
  useEffect(() => {
    const update = () => setVisible(now())
    document.addEventListener('visibilitychange', update)
    sideways.addEventListener('change', update)
    return () => { document.removeEventListener('visibilitychange', update); sideways.removeEventListener('change', update) }
  }, [])
  return visible
}

/** 멈췄다 이어지는 시계. 돌려주는 함수는 지난 시간(초). key가 바뀌면 from부터 다시 센다. */
export function useClock(key: string, seconds: number, { running, from = 0, onEnd }:
  { running: boolean; from?: number; onEnd: () => void }): () => number {
  const clock = useRef({ key: '', passed: 0, since: null as number | null })
  const end = useRef(onEnd)
  useEffect(() => { end.current = onEnd })
  useEffect(() => {
    const c = clock.current
    if (c.key !== key) Object.assign(c, { key, passed: from })
    if (!running) return
    c.since = performance.now()
    // setTimeout은 Infinity를 0으로 다룬다
    const timer = seconds === Infinity ? undefined : setTimeout(() => end.current(), Math.max(0, seconds - c.passed) * 1000)
    return () => {
      clearTimeout(timer)
      c.passed += (performance.now() - c.since!) / 1000
      c.since = null
    }
    // from은 key가 바뀔 때만 읽는다
  }, [key, seconds, running])
  return useCallback(() => {
    const { passed, since } = clock.current
    return passed + (since === null ? 0 : (performance.now() - since) / 1000)
  }, [])
}
