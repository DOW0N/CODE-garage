import line1 from '../../stages/line1_morning.json'
import line2 from '../../stages/line2_morning.json'
import line3 from '../../stages/line3_morning.json'
import line4 from '../../stages/line4_morning.json'
import line5 from '../../stages/line5_morning.json'
import line6 from '../../stages/line6_morning.json'
import line7 from '../../stages/line7_morning.json'
import line8 from '../../stages/line8_morning.json'
import line9 from '../../stages/line9_morning.json'
import type { Stage } from '../game/types.ts'

export const STAGES = [line1, line2, line3, line4, line5, line6, line7, line8, line9] as Stage[]
/** 배우기에 쓰는 무대 */
export const TUTORIAL = line2 as Stage

/** 오늘의 출근길에서 처음에 골라져 있는 노선. 날마다 차례로 바뀐다. */
export const dailyStage = (date: string) => STAGES[Date.parse(date) / 86400_000 % STAGES.length]
