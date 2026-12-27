import { playerView } from '../game/radar.ts'
import type { Score } from '../game/score.ts'
import { phaseSeconds } from '../game/timing.ts'
import type { State } from '../game/types.ts'

export type Saved = { state: State; elapsed: number }
export type Mode = { kind: 'daily'; date: string } | { kind: 'practice' }
export type Data = {
  /** 무대(id)마다 연습을 포함한 최고 점수 */
  best: Record<string, number>
  /** score가 null이면 시작만 한 날 */
  daily: Record<string, { score: number | null; stars: number }>
  settings: { haptic: boolean; music: boolean; voice: boolean; effects: boolean; textScale: number; tutorialDone: boolean }
  run: { mode: Mode; saved: Saved } | null
}
export type Store = { getItem(k: string): string | null; setItem(k: string, v: string): void }

export const TEXT_SCALES = [1, 1.15, 1.3]
export const EMPTY: Data = { best: {}, daily: {}, settings: { haptic: true, music: true, voice: true, effects: true, textScale: 1, tutorialDone: false }, run: null }

const DATE = /^\d{4}-\d{2}-\d{2}$/
const isObject = (x: unknown): x is Record<string, unknown> => typeof x === 'object' && x !== null && !Array.isArray(x)

function readRun(x: unknown): Data['run'] {
  if (!isObject(x) || !isObject(x.mode) || !isObject(x.saved)) return null
  const run = x as NonNullable<Data['run']>, { state, elapsed } = run.saved
  if (run.mode.kind !== 'practice' && !(run.mode.kind === 'daily' && DATE.test(run.mode.date))) return null
  if (state.version !== 3 || !state.phase || typeof elapsed !== 'number' || elapsed < 0 || !state.stage.stations[state.station]) return null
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
    best: read('best', x => typeof x === 'number' ? { line2_morning: x }
      : isObject(x) ? Object.fromEntries(Object.entries(x).filter(([, v]) => typeof v === 'number')) as Data['best'] : {}, {}),
    daily: read('daily', x => !isObject(x) ? {} : Object.fromEntries(Object.entries(x).filter(([date, v]) =>
      DATE.test(date) && isObject(v) && (v.score === null || typeof v.score === 'number') && [0, 1, 2, 3].includes(v.stars as number))) as Data['daily'], {}),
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
    for (const key of ['best', 'daily', 'settings', 'run'] as const) store.setItem(`hip-radar:${key}`, JSON.stringify(data[key]))
    return true
  } catch { return false }
}

export const kstDate = (now: Date): string => new Date(now.getTime() + 9 * 3600_000).toISOString().slice(0, 10)

/** 시작하는 순간 그날의 도전을 쓴 것으로 친다. 이미 썼으면 연습이다. */
export function startDaily(data: Data, date: string): { data: Data; mode: Mode } {
  if (data.daily[date]) return { data, mode: { kind: 'practice' } }
  return { data: { ...data, daily: { ...data.daily, [date]: { score: null, stars: 0 } } }, mode: { kind: 'daily', date } }
}

export function finish(data: Data, mode: Mode, stageId: string, { total, stars }: Score): Data {
  return {
    ...data, run: null, best: { ...data.best, [stageId]: Math.max(data.best[stageId] ?? 0, total) },
    daily: mode.kind === 'daily' ? { ...data.daily, [mode.date]: { score: total, stars } } : data.daily,
  }
}
