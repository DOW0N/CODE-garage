import type { State } from './types.ts'

export function board(d: State): void { d.phase = 'observe' }
