import type { Signal as Level } from '../game/types.ts'

export const SIGNAL_NAMES = ['신호 없음', '약함', '중간', '강함'] as const

export function Signal({ level }: { level: Level }) {
  return (
    <span className="signal" data-level={level} aria-hidden="true">
      {level > 0 && <><i className="wave" />{[1, 2, 3].map(n => <b key={n} className={n <= level ? 'on' : ''} />)}</>}
    </span>
  )
}
