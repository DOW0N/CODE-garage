import line2 from '../../stages/line2_morning.json'
import line3 from '../../stages/line3_morning.json'
import line4 from '../../stages/line4_morning.json'
import line5 from '../../stages/line5_morning.json'
import line7 from '../../stages/line7_morning.json'
import type { Stage } from '../game/types.ts'

/** 첫 번째가 배우기에 쓰는 무대다. */
export const STAGES = [line2, line3, line4, line5, line7] as Stage[]

/** 오늘의 출근길에서 처음에 골라져 있는 노선. 날마다 차례로 바뀐다. */
export const dailyStage = (date: string) => STAGES[Date.parse(date) / 86400_000 % STAGES.length]
