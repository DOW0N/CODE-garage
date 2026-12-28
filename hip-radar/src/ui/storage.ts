import { playerView } from '../game/radar.ts'
import type { Score } from '../game/score.ts'
import { phaseSeconds } from '../game/timing.ts'
import type { State } from '../game/types.ts'

export type Saved = { state: State; elapsed: number }
export type Mode = { kind: 'daily'; date: string } | { kind: 'practice' }
export type Data = {
  /** 무대(id)마다 연습을 포함한 최고 점수 */
  best: Record<string, number>
  /** 무대(id)마다 모은 도장 수. 다음 미션의 번호이기도 하다 */
  stamps: Record<string, number>
  /** score가 null이면 시작만 한 날. 노선이 정해져 있던 때의 기록에는 line이 없다 */
  daily: Record<string, { score: number | null; stars: number; line?: string }>
  settings: { haptic: boolean; music: boolean; voice: boolean; effects: boolean; textScale: number; tutorialDone: boolean }
  run: { mode: Mode; saved: Saved } | null
}
export type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void }

export const TEXT_SCALES = [1, 1.15, 1.3]
export const EMPTY: Data = { best: {}, stamps: {}, daily: {}, settings: { haptic: true, music: true, voice: true, effects: true, textScale: 1, tutorialDone: false }, run: null }

const DATE = /^\d{4}-\d{2}-\d{2}$/
const isObject = (x: unknown): x is Record<string, unknown> => typeof x === 'object' && x !== null && !Array.isArray(x)

const numbers = (x: unknown) => isObject(x) ? Object.fromEntries(Object.entries(x).filter(([, v]) => typeof v === 'number')) as Record<string, number> : {}

function readRun(x: unknown): Data['run'] {
  if (!isObject(x) || !isObject(x.mode) || !isObject(x.saved)) return null
  const run = x as NonNullable<Data['run']>, { state, elapsed } = run.saved
  if (run.mode.kind !== 'practice' && !(run.mode.kind === 'daily' && DATE.test(run.mode.date))) return null
  if (state.version !== 3 || !state.phase || typeof elapsed !== 'number' || elapsed < 0 || !state.stage.stations[state.station]) return null
  state.player.excuses ??= 0 // 잠시만요가 생기기 전에 하던 판
  state.config.quietObserveSec ??= state.config.observeSec
  // 화면이 쓰는 계산을 미리 해 본다. 깨진 판이면 여기서 오류가 나서 버려진다
  playerView(state)
  phaseSeconds(state)
  return run
}

/** 항목마다 따로 읽어서, 하나가 깨져도 나머지는 남는다. */
export function load(store: Store): Data {
  const read = <T>(key: string, parse: (x: unknown) => T, fallback: T): T => {
    try {
      const text = store.getItem(`hip-radar:${key}`)
      return text === null ? fallback : parse(JSON.parse(text))
    } catch { return fallback }
  }
  return {
    // 숫자 하나면 노선을 나누기 전의 기록이다
    best: read('best', x => typeof x === 'number' ? { line2_morning: x } : numbers(x), {}),
    stamps: read('stamps', numbers, {}),
    daily: read('daily', x => !isObject(x) ? {} : Object.fromEntries(Object.entries(x).filter(([date, v]) =>
      DATE.test(date) && isObject(v) && (v.score === null || typeof v.score === 'number') && [0, 1, 2, 3].includes(v.stars as number) && ['undefined', 'string'].includes(typeof v.line))) as Data['daily'], {}),
    settings: read('settings', x => {
      const s = isObject(x) ? x : {}
      return { haptic: s.haptic !== false, music: s.music !== false, voice: s.voice !== false, effects: s.effects !== false, textScale: TEXT_SCALES.find(n => n === s.textScale) ?? 1, tutorialDone: s.tutorialDone === true }
    }, EMPTY.settings),
    run: read('run', readRun, null),
  }
}

/** 저장하지 못하면 false. */
export function save(store: Store, data: Data): boolean {
  try {
    for (const key of ['best', 'stamps', 'daily', 'settings', 'run'] as const) store.setItem(`hip-radar:${key}`, JSON.stringify(data[key]))
    return true
  } catch { return false }
}

export const kstDate = (now: Date): string => new Date(now.getTime() + 9 * 3600_000).toISOString().slice(0, 10)

/** 시작하는 순간 그날의 도전을 쓴 것으로 친다. 이미 썼으면 연습이다. */
export function startDaily(data: Data, date: string, line: string): { data: Data; mode: Mode } {
  if (data.daily[date]) return { data, mode: { kind: 'practice' } }
  return { data: { ...data, daily: { ...data.daily, [date]: { score: null, stars: 0, line } } }, mode: { kind: 'daily', date } }
}

/** stamps: 이 판으로 도장이 몇 개가 되는지. 못 받았으면 0. 끝난 판이 두 번 저장될 수 있어 더하지 않고 개수로 받는다. */
export function finish(data: Data, mode: Mode, stageId: string, { total, stars }: Score, stamps: number): Data {
  return {
    ...data, run: null, best: { ...data.best, [stageId]: Math.max(data.best[stageId] ?? 0, total) },
    stamps: stamps ? { ...data.stamps, [stageId]: Math.max(data.stamps[stageId] ?? 0, stamps) } : data.stamps,
    daily: mode.kind === 'daily' ? { ...data.daily, [mode.date]: { ...data.daily[mode.date], score: total, stars } } : data.daily,
  }
}
