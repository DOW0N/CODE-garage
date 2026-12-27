import { scoreOf } from './score.ts'
import type { State } from './types.ts'

export type Mission = { text: string; done: (s: State) => boolean }

const hits = (n: number): Mission => ({ text: `알려 주기로 ${n}명 맞히기`, done: s => s.player.tellScore.hits >= n })
const legs = (n: number): Mission => ({ text: `${n}구간 이상 앉아서 가기`, done: s => s.player.seatedLegs >= n })
const points = (n: number): Mission => ({ text: `${n}점 이상 받기`, done: s => scoreOf(s).total >= n })
/** 노약자석은 앉은 것으로 치지 않는다 */
const seated = (s: State) => s.player.seat !== null && s.seats[s.player.seat].kind !== 'priority'
const seatedBy = (n: number) => ({ player: { firstSeat } }: State) => firstSeat !== null && !firstSeat.priority && firstSeat.station <= n

/** 무대(id)마다 차례로 하나씩 도전한다. 끝까지 가야 도장을 받는다. 운이 있어야 생기는 양보는 넣지 않는다. */
export const MISSIONS: Record<string, Mission[]> = {
  line2_morning: [{ text: '앉아서 도착하기', done: seated }, hits(2), points(170)],
  line3_morning: [
    { text: '체력 70 이상으로 도착하기', done: s => s.player.stamina >= 70 },
    { text: '스캔 6번 이하로 쓰고 앉아서 도착하기', done: s => s.player.scanned.length <= 6 && seated(s) },
    hits(3),
  ],
  line4_morning: [legs(5), { text: '백팩을 앞으로 메고 앉아서 도착하기', done: s => s.player.backpackFront && seated(s) }, points(150)],
  line5_morning: [
    { text: '매너 점수를 지키며 앉아서 도착하기', done: s => s.player.manner >= 0 && seated(s) },
    { text: '스캔 없이 앉아서 도착하기', done: s => s.player.scanned.length === 0 && seated(s) },
    { text: '5구간 안에 자리에 앉기', done: seatedBy(5) },
  ],
  line7_morning: [hits(1), legs(6), points(140)],
  line1_morning: [legs(4), { text: '체력 80 이상으로 도착하기', done: s => s.player.stamina >= 80 }, hits(4)],
  line6_morning: [{ text: '4구간 안에 자리에 앉기', done: seatedBy(4) }, { text: '스캔 3번 이하로 쓰고 앉아서 도착하기', done: s => s.player.scanned.length <= 3 && seated(s) }, points(190)],
  line8_morning: [hits(2), { text: '백팩을 앞으로 메고 5구간 이상 앉아서 가기', done: s => s.player.backpackFront && s.player.seatedLegs >= 5 }, points(180)],
  line9_morning: [{ text: '앉아서 도착하기', done: seated }, legs(5), points(140)],
}

/** 지금 도전할 미션. 도장을 다 모았으면 없다. */
export const missionAt = (stageId: string, stamps: number): Mission | undefined => MISSIONS[stageId]?.[stamps]
export const achieved = (s: State, mission: Mission | undefined): boolean => s.ending === 'arrived' && Boolean(mission?.done(s))
