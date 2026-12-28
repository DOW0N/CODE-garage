import { nearSignals, playerView } from './radar.ts'
import { roll } from './rng.ts'
import type { State } from './types.ts'

/** 서 있는데 볼 신호가 없는 구간. 급정거가 있으면 도중에 칸이 밀려 시간이 바뀔 수 있어 뺀다. */
const quiet = (s: State) => s.player.seat === null && s.events[s.station + 1].stop === null && !nearSignals(playerView(s)).length

/** 이번 단계의 제한 시간(초). */
export function phaseSeconds(s: State): number {
  const { config, player } = s
  switch (s.phase) {
    case 'observe':
      return (player.seat !== null ? config.seatedObserveSec : quiet(s) ? config.quietObserveSec : config.observeSec)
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
