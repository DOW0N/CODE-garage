import type { Config } from '../src/game/config.ts'
import { createRun, CUES, SLOTS } from '../src/game/create.ts'
import { playerView, type PlayerView, type SeatView } from '../src/game/radar.ts'
import { roll, rollInt } from '../src/game/rng.ts'
import { scoreOf } from '../src/game/score.ts'
import { step } from '../src/game/step.ts'
import type { Action, PassengerType, Press, Stage, State } from '../src/game/types.ts'

export type BotName = 'random' | 'clue' | 'perfect'
export type Plan = { claim: number | null; dir: -1 | 0 | 1 }
/** 남은 역 수 추정. null = 이 판에서 내리지 않는다. */
export type Remaining = (seat: SeatView) => number | null

const occupied = (view: PlayerView) => view.seats.filter(s => s.kind !== 'priority' && s.who !== null && s.who >= 0)

/** 단서 봇과 완벽 봇이 함께 쓴다. 둘의 차이는 remaining이 얼마나 정확한지뿐이다. */
export function planBy(view: PlayerView, remaining: Remaining): Plan {
  const here = view.player.slot
  const value = (s: SeatView) => {
    const left = remaining(s)
    return left === null || Math.abs(s.slot - here) > left ? 0 : 1 / left
  }
  const seats = occupied(view).map(s => ({ who: s.who!, slot: s.slot, value: value(s) }))
  const slots = Array.from({ length: SLOTS }, (_, i) => i + 1).map(slot => ({
    slot, value: seats.filter(s => s.slot === slot).reduce((sum, s) => sum + s.value, 0),
  }))
  slots.sort((a, b) => b.value - a.value || Math.abs(a.slot - here) - Math.abs(b.slot - here) || a.slot - b.slot)
  const target = slots[0].slot
  const best = seats.filter(s => s.slot === target && s.value > 0).sort((a, b) => b.value - a.value)[0]
  return { claim: best?.who ?? null, dir: Math.sign(target - here) as Plan['dir'] }
}

/** 앉은 뒤 알려 줄 승객. 점수가 가장 큰 때에 알려 준다. */
function tellBy(view: PlayerView, remaining: Remaining, points: number[]): number | null {
  const told = view.player.tells.map(t => t.who)
  const rated = occupied(view).filter(s => !told.includes(s.who!)).map(s => ({ who: s.who!, value: points[Math.ceil(remaining(s) ?? 99) - 1] ?? 0 }))
  return rated.filter(s => s.value > 0).sort((a, b) => b.value - a.value)[0]?.who ?? null
}

const typeOf = (cues: string[]) =>
  (Object.keys(CUES) as PassengerType[]).find(t => CUES[t].includes(cues[0]))

/** 화면에 보이는 정보(PlayerView)만으로 추정한다. */
export function clueRemaining(view: PlayerView): Remaining {
  return seat => {
    if (seat.scan) {
      const { stations } = seat.scan
      const mean = stations.reduce((a, b) => a + b, 0) / stations.length
      return mean > view.last ? null : mean - view.arriving + 1
    }
    // 멀리 가는 사람은 들썩여도 내리지 않는다
    const type = typeOf(seat.cues)
    if (type === 'far') return null
    if (seat.signal) return 4 - seat.signal
    // 신호가 없으면 4역 이상 남았다
    const station = view.stationTypes.findIndex((t, i) => t === type && i - view.arriving + 1 >= 4)
    return station < 0 ? null : station - view.arriving + 1
  }
}

/** 2칸 안에서 신호가 강한 순서로 스캔한다. */
const pickScans = (view: PlayerView) => occupied(view)
  .filter(s => !s.scan && (view.player.seat !== null || Math.abs(s.slot - view.player.slot) <= 2))
  .sort((a, b) => b.signal - a.signal || a.seat - b.seat)
  .slice(0, view.player.scansLeft).map(s => s.who!)

export function play(seed: string, stage: Stage, bot: BotName, config?: Config): State {
  let s = createRun(seed, stage, { config })
  const act = (a: Action) => { s = step(s, a) }
  while (s.phase !== 'over') {
    const r = (key: string) => roll(seed, 'bot', bot, s.station, key)
    switch (s.phase) {
      case 'observe': {
        const truth = (view: PlayerView): Remaining => seat => {
          const { alight } = s.passengers[seat.who!]
          return alight > view.last ? null : alight - view.arriving + 1
        }
        if (s.player.seat !== null) {
          if (bot === 'clue') for (const who of pickScans(playerView(s))) act({ type: 'scan', who })
          const view = playerView(s), seats = occupied(view)
          const who = bot === 'random' ? seats[Math.floor(r('tell') * seats.length)]?.who ?? null
            : tellBy(view, bot === 'clue' ? clueRemaining(view) : truth(view), s.config.tell.points)
          if (who !== null) act({ type: 'tell', who })
          act({ type: 'endObserve', station: s.station })
          break
        }
        if (s.events[s.station + 1].stop) act({ type: 'grab', reaction: r('grab') < (bot === 'random' ? 0.5 : 0.9) ? 0.4 : null })
        // 급정거로 체력이 다했을 수 있다
        if (playerView(s).phase === 'over') break
        let dir = rollInt(seed, -1, 1, 'bot', bot, s.station, 'dir') as Plan['dir']
        if (bot !== 'random') {
          if (bot === 'clue') for (const who of pickScans(playerView(s))) act({ type: 'scan', who })
          const view = playerView(s)
          const plan = planBy(view, bot === 'clue' ? clueRemaining(view) : truth(view))
          act({ type: 'claim', who: plan.claim })
          dir = plan.dir
        }
        act({ type: 'endObserve', station: s.station })
        act({ type: 'move', dir, at: 1 })
        break
      }
      case 'yield': act({ type: 'yield', accept: false }); break
      case 'contest': {
        const at = bot === 'random' ? r('sit') * s.config.sitSec : 0.6 + (2 * r('sit') - 1) * 0.15
        // 먼저 고른 자리를 놓치면 0.3초 뒤 다른 자리를 누른다
        const presses: Press[] = s.seats
          .filter(x => x.slot === s.player.slot && x.kind !== 'priority' && x.who === null)
          .map((x, i) => ({ row: x.row, at: at + i * 0.3 }))
        act({ type: 'sit', presses })
        break
      }
      default: throw new Error(`봇이 모르는 단계: ${s.phase}`)
    }
  }
  return s
}

export type Report = {
  bot: BotName; avgScore: number; finishRate: number
  /** 앉은 판만 평균낸 첫 착석 역 번호 */
  avgFirstSeat: number | null
  noSeatRate: number; stars: [number, number, number, number]
}

export function simulate(stage: Stage, seeds: number, config?: Config, prefix = 'a'): Report[] {
  return (['random', 'clue', 'perfect'] as const).map(bot => {
    const ends = Array.from({ length: seeds }, (_, i) => play(`${prefix}-${i}`, stage, bot, config))
    const seated = ends.flatMap(s => s.player.firstSeat?.station ?? [])
    const stars: Report['stars'] = [0, 0, 0, 0]
    let total = 0
    for (const s of ends) { const score = scoreOf(s); total += score.total; stars[score.stars]++ }
    return {
      bot, stars,
      avgScore: total / seeds,
      finishRate: ends.filter(s => s.ending === 'arrived').length / seeds,
      avgFirstSeat: seated.length ? seated.reduce((a, b) => a + b, 0) / seated.length : null,
      noSeatRate: 1 - seated.length / seeds,
    }
  })
}
