import { roll } from './rng.ts'
import type { State } from './types.ts'

/** 이번 단계의 제한 시간(초). */
export function phaseSeconds(s: State): number {
  const { config, player } = s
  switch (s.phase) {
    case 'observe':
      return (player.seat === null ? config.observeSec : config.seatedObserveSec)
        + (s.events[s.station + 1].delay ? config.delaySec : 0)
    case 'move': return config.moveSec
    case 'contest': return config.sitSec
    case 'yield': case 'over': return Infinity
  }
}

/** 이번 관찰에서 급정거가 뜨는 시각(초). 대응할 급정거가 없으면 null. */
export function stopAtSecond(s: State): number | null {
  if (s.phase !== 'observe' || !stopPending(s)) return null
  return 2 + roll(s.seed, s.station, 'stopAt') * (phaseSeconds(s) - 3)
}

export const stopPending = (s: State) =>
  s.events[s.station + 1].stop !== null && s.player.seat === null && !s.player.stopHandled
