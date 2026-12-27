import type { State } from './types.ts'

export function startContest(d: State): void { d.phase = 'observe' }
