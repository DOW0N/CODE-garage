import type { Score } from './score.ts'
import type { State } from './types.ts'
import { subject } from './words.ts'

export type ReviewItem = { who: number; station: number | null; cues: string[]; text: string; missed: boolean }

/** 판이 끝난 뒤의 승객별 해설. 놓친 단서가 먼저, 나머지는 내린 순서다. */
export function reviewOf(s: State): ReviewItem[] {
  const noticed = (who: number) => s.player.noticed.includes(who)
  const left = s.history.filter(h => s.seats[h.seat].kind !== 'priority').map(({ who, station, taken }): ReviewItem => {
    const { cues, type, trap } = s.passengers[who], { name, mainType } = s.stage.stations[station]
    const hint = type === mainType ? `${subject(cues[0])} 단서였어요` : '겉모습만으로는 알기 어려웠어요'
    const call = trap === 'call' && noticed(who) ? '. 통화할 때는 아직 멀었어요' : ''
    return { who, station, cues, text: `${name}에서 내렸어요. ${hint}${call}`, missed: noticed(who) && !taken }
  })
  const fooled = s.player.noticed.flatMap((who): ReviewItem[] => {
    const { trap, cues, type } = s.passengers[who]
    if (trap !== 'wake' && trap !== 'luggage') return []
    return [{ who, station: null, cues, text: `내리지 않았어요. ${trap === 'wake' ? '졸다가 깼을' : '짐을 정리했을'} 뿐이었어요${type === 'far' ? `. ${subject(cues[0])} 단서였어요` : ''}`, missed: false }]
  })
  return [...left.filter(r => r.missed), ...left.filter(r => !r.missed), ...fooled]
}

export const starText = (stars: number) => '★'.repeat(stars) + '☆'.repeat(3 - stars)

/** 같은 판을 할 사람에게 답이 새지 않게 승객 정보는 넣지 않는다. */
export const shareText = (title: string, { stars, total }: Score, legs: number) =>
  `엉덩이 레이더 | ${title} | ${starText(stars)} ${total}점 | ${legs}구간 앉아 감`
