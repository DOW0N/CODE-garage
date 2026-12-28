import { CONFIG, type Config } from './config.ts'
import { pickWeighted, roll, rollInt } from './rng.ts'
import type { LegEvent, Passenger, PassengerType, Role, Seat, Stage, State, Trap } from './types.ts'

export const PLAYER = -1
export const SLOTS = 7

export const lastStation = (s: { stage: Stage }): number => s.stage.stations.length - 1

/** 겉모습 단서. 문구 하나는 한 유형에만 쓴다. */
export const CUES: Record<PassengerType, string[]> = {
  it: ['노트북 백팩', '목에 건 사원증', '후드 집업'],
  student: ['대학 점퍼', '전공 서적', '태블릿'],
  transfer: ['환승 안내 화면', '다른 노선 색 카드 지갑', '환승 시간표 메모'],
  office: ['정장', '서류 가방', '텀블러'],
  far: ['목베개', '뜨개질감', '두꺼운 소설책'],
}
const TYPES = Object.keys(CUES) as PassengerType[]
const TRAPS: Trap[] = ['wake', 'luggage', 'call']

export function createRun(seed: string, stage: Stage, opts: { backpackFront?: boolean; config?: Config } = {}): State {
  const config = opts.config ?? CONFIG
  const last = lastStation({ stage })
  const beyond = last + 1
  const adjusted = (key: 'board' | 'alight') => stage.stations.map(s => s[key] * (s.transfer ? config.transferFactor : 1))
  const alightShare = adjusted('alight')
  const passengers: Passenger[] = []

  function add(role: Role, origin: number): number {
    const id = passengers.length
    const r = (...keys: string[]) => roll(seed, 'p', id, ...keys)
    const pickAlight = (from: number) => pickWeighted(alightShare.map((w, i) => i >= from ? w : 0), r('alight'))
    const isNpc = role === 'fast' || role === 'phone'

    let trap = role === 'general' && r('trap') < config.trapRate ? TRAPS[Math.floor(r('trapKind') * 3)] : null
    if (trap === 'call' && origin + 3 > last) trap = 'wake'
    let alight = beyond
    if (trap === 'call') alight = pickAlight(origin + 3)
    else if (!trap && !isNpc && origin < last && r('through') >= config.throughRate) alight = pickAlight(origin + 1)

    const main = stage.stations[alight]?.mainType ?? 'far'
    const others = TYPES.filter(t => t !== main && t !== 'far')
    const type = r('typeMatch') < config.typeMatch ? main : others[Math.floor(r('type') * others.length)]
    const skip = Math.floor(r('cue') * CUES[type].length)

    let scanStations = [alight]
    if (!trap && alight !== beyond && r('scan') >= config.scanExactRate) {
      const near = [alight - 1, alight + 1].filter(x => x > origin && x <= last)
      if (near.length) scanStations = [alight, near[Math.floor(r('decoy') * near.length)]].sort((a, b) => a - b)
    }
    passengers.push({
      id, role, type, origin, alight, trap, scanStations, seatedAt: null,
      cues: CUES[type].filter((_, i) => i !== skip),
      trapOffset: rollInt(seed, 1, 4, 'p', id, 'offset'),
    })
    return id
  }
  const addSeated = (role: Role) => {
    const id = add(role, 0)
    passengers[id].seatedAt = 0
    return id
  }
  /** 0..n-1을 시드로 섞는다. */
  const shuffled = (n: number, key: string) =>
    Array.from({ length: n }, (_, i) => i).sort((a, b) => roll(seed, key, a) - roll(seed, key, b))

  const seats: Seat[] = []
  for (const row of [0, 1] as const) {
    for (let slot = 1; slot <= SLOTS; slot++) {
      const isPregnantSeat = row === config.pregnantSeat.row && slot === config.pregnantSeat.slot
      const kind = isPregnantSeat ? 'pregnant' : 'general'
      seats.push({ kind, row, slot, who: addSeated(kind) })
    }
  }
  const taken = shuffled(config.prioritySeats, 'priority').slice(0, config.startPriority)
  for (let i = 0; i < config.prioritySeats; i++) {
    seats.push({ kind: 'priority', row: i < config.prioritySeats / 2 ? 0 : 1, slot: 1, who: taken.includes(i) ? addSeated('elder') : null })
  }

  const slots: number[][] = Array.from({ length: SLOTS + 1 }, () => [])
  slots[config.startSlot].push(PLAYER)
  const npcSlots = shuffled(SLOTS, 'npc').map(i => i + 1).filter(n => n !== config.startSlot)
  slots[npcSlots[0]].push(add('fast', 0))
  slots[npcSlots[1]].push(add('phone', 0))
  const places = shuffled(SLOTS * config.slotCap, 'stand').map(i => i % SLOTS + 1)
  for (let left = config.startStanding - 3; left > 0;) {
    const slot = places.pop()
    if (slot === undefined) throw new Error('startStanding이 손잡이 칸 정원보다 많습니다')
    if (slots[slot].length < config.slotCap) { slots[slot].push(add('general', 0)); left-- }
  }

  const boardShare = adjusted('board').map((w, i) => i >= 1 && i < last ? w : 0)
  const boardSum = boardShare.reduce((a, b) => a + b, 0)
  const boarders = boardShare.map((w, station) =>
    Array.from({ length: Math.round(config.boardersTotal * w / boardSum) }, () => add('general', station)))

  let visitors = 0
  const events = stage.stations.map((st, i): LegEvent => {
    if (i === 0) return { stop: null, delay: false, notice: false, visitor: null }
    const r = (key: string) => roll(seed, 'event', i, key)
    const stop = r('stop') < config.stopRate ? (r('stopDir') < 0.5 ? -1 : 1) : null
    const hasVisitor = i < last && visitors < config.visitorMax && r('visitor') < config.visitorRate
    if (hasVisitor) visitors++
    return {
      stop,
      delay: !stop && r('delay') < config.delayRate,
      notice: st.transfer !== null || r('notice') < config.noticeRate,
      visitor: hasVisitor ? add(r('visitorKind') < 0.5 ? 'elder' : 'pregnant', i) : null,
    }
  })

  return {
    version: 3, seed, stage, config, phase: 'observe', station: 0,
    passengers, boarders, events, seats, slots, door: [],
    player: {
      slot: config.startSlot, seat: null, stamina: config.stamina.start, backpackFront: opts.backpackFront ?? false,
      scansLeft: config.scansPerLeg, scanned: [], claim: null, stopHandled: false,
      seatedLegs: 0, firstSeat: null, manner: 0, excuses: config.excuses, tells: [], tellScore: { hits: 0, streak: 0, points: 0 }, pushed: false, noticed: [],
    },
    visitor: null, rivals: [], history: [], ending: null,
  }
}
