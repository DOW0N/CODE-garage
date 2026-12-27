import { CONFIG } from './config.ts'
import { createRun, PLAYER } from './create.ts'
import type { Action, Stage, State } from './types.ts'

export type Tip = 'tap' | 'scan' | 'claim' | 'move' | 'wait' | 'sit' | 'tell' | 'done'

/** 위쪽 5번. 여기 앉은 대학생이 세 번째 역에서 내린다. */
export const TARGET_SEAT = 4
/** 아래쪽 4번. 앉은 뒤 알려 주기를 연습할 승객으로, 마지막 역에서 내린다. */
export const TELL_SEAT = 10

/** 신림에서 낙성대까지. 우연한 일은 하나도 일어나지 않는다. */
export function createTutorial(stage: Stage): State {
  const s = createRun('tutorial', { ...stage, id: 'tutorial', stations: stage.stations.slice(4, 8) }, {
    config: { ...CONFIG, stopRate: 0, delayRate: 0, noticeRate: 0, visitorRate: 0, trapRate: 0, throughRate: 1 },
  })
  const npc = (role: 'fast' | 'phone') => s.passengers.find(p => p.role === role)!.id
  s.boarders = s.boarders.map(() => [])
  s.door = []
  s.slots = [[], [npc('fast')], [], [], [PLAYER], [], [], [npc('phone')]]
  Object.assign(s.passengers[s.seats[TARGET_SEAT].who!], { type: 'student', cues: ['전공 서적', '태블릿'], alight: 2, scanStations: [2] })
  Object.assign(s.passengers[s.seats[TELL_SEAT].who!], { alight: 3, scanStations: [3] })
  return s
}

export function tipFor(s: State, selected: number | null): Tip {
  if (s.phase === 'contest') return 'sit'
  if (s.player.seat !== null && s.phase === 'observe' && !s.player.tells.length) return 'tell'
  if (s.player.seat !== null || s.phase === 'over') return 'done'
  if (s.station > 0) return 'wait'
  const who = s.seats[TARGET_SEAT].who!
  if (s.player.claim === who) return 'move'
  if (selected !== TARGET_SEAT) return 'tap'
  return s.player.scanned.includes(who) ? 'claim' : 'scan'
}

/** 안내한 행동만 허용한다. */
export function tutorialAllows(s: State, selected: number | null, a: Action): boolean {
  const who = s.seats[TARGET_SEAT].who
  switch (tipFor(s, selected)) {
    case 'tap': return false
    case 'scan': return a.type === 'scan' && a.who === who
    case 'claim': return a.type === 'claim' && a.who === who
    case 'move': return a.type === 'endObserve' || a.type === 'move' && a.dir === 1
    case 'wait': return a.type === 'endObserve' || a.type === 'move' && a.dir === 0
    case 'sit': return a.type === 'sit' && a.presses.length > 0
    case 'tell': return a.type === 'tell' && a.who === s.seats[TELL_SEAT].who
    case 'done': return true
  }
}

export function tipText(tip: Tip, s: State): [string, string] {
  const observing = s.phase === 'observe', { name } = s.stage.stations[2]
  switch (tip) {
    case 'tap': return ['"슬슬" 말풍선이 보이죠?', '곧 일어날 것 같은 그 승객을 눌러 보세요']
    case 'scan': return ['전공 서적과 태블릿. 대학생일까요?', '스캔을 눌러 어디서 내리는지 확인해요']
    case 'claim': return [`${name}에서 내리네요!`, '찜하기를 눌러 두면 자리 싸움에서 유리해요']
    case 'move': return observing ? ['이제 그 승객 앞으로 가요', '바로 이동을 누르세요'] : ['열차가 서기 전에 한 칸!', '오른쪽 화살표를 누르세요']
    case 'wait': return observing ? ['"들썩!" 다음 역에서 일어나요', '바로 이동을 누르고 그대로 기다려요'] : ['잘 섰어요', '움직이지 말고 기다려요']
    case 'sit': return ['자리가 났어요!', '앉기!를 누르세요']
    case 'done': return ['고마워요! 곧 자리가 나겠네요', '"들썩!"보다 일찍 알려 줄수록 점수가 커요']
    case 'tell': return ['앉았어요! 이제 서 있는 분을 도와요', '들썩이는 승객을 누르고 알려 주기!']
  }
}
