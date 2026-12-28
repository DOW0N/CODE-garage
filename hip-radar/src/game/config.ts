/** 밸런스를 조정하는 값은 모두 여기에 둔다. */
export const CONFIG = {
  observeSec: 8, quietObserveSec: 5, seatedObserveSec: 8, delaySec: 5, moveSec: 3, backpackDelaySec: 0.5, sitSec: 1.5, grabSec: 0.8,
  claimBonusSec: 0.3, scansPerLeg: 1, slotCap: 2, excuses: 2, doorCap: 10, doorKeep: 10,
  startSlot: 4, startStanding: 9, startPriority: 6, prioritySeats: 6, pregnantSeat: { row: 1, slot: 1 },
  boardersTotal: 40, transferFactor: 1.5, throughRate: 0.25, typeMatch: 0.9, trapRate: 0.15, scanExactRate: 0.5,
  crowdMax: [6, 12, 18], pushFactor: [0, 0.1, 0.25, 0.4], backpackPush: 0.5,
  reaction: { fast: 0.6, phone: 1.3, general: 1.0 }, reactionJitter: 0.3,
  stamina: { start: 100, max: 100, stand: -8, stop: -12, sit: 3 },
  score: { leg: 10, firstSeat: 3, stamina: 0.2 }, stars: [90, 190],
  /** points[n]: n+1역 전에 알려 줬을 때의 점수. 이보다 오래 앉아 있으면 빗나간 것이다.
   * 말풍선은 3역 전부터 뜨므로, 그전에 소지품으로 알아내면 크게 준다. */
  tell: { points: [1, 2, 4, 12, 14, 16], streak: 1, streakMax: 3 },
  manner: { priority: -20, pregnant: -15, pregnantRefuse: -15, yield: 35 },
  stopRate: 0.25, delayRate: 0.1, noticeRate: 0.2, visitorRate: 0.2, visitorMax: 3,
}
export type Config = typeof CONFIG
