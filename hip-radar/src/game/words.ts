import type { Signal, Stage, Station, Trap } from './types.ts'

const DOING: Record<Signal, string[]> = {
  0: ['휴대폰을 보고 있다', '눈을 감고 있다', '창밖을 보고 있다'],
  1: ['시계를 확인한다', '이어폰 한쪽을 뺀다'],
  2: ['노선도를 확인한다', '자세를 고쳐 앉는다'],
  3: ['가방을 닫고 들썩인다', '창밖 역 이름을 확인한다', '휴대폰을 주머니에 넣는다'],
}

/** calling: 전화 통화 함정의 거짓 강함이 뜬 구간. */
export function doingOf(signal: Signal, trap: Trap | null, id: number, calling = false): string {
  if (signal && trap === 'wake') return '졸다가 깨어 두리번거린다'
  if (signal && trap === 'luggage') return '큰 가방을 정리한다'
  if (calling) return '"응, 거의 다 왔어"라고 통화한다'
  return DOING[signal][id % DOING[signal].length]
}

/** "서울역"처럼 이름에 이미 "역"이 있으면 더 붙이지 않는다. */
export const stationName = (name: string) => name.endsWith('역') ? name : `${name}역`

export const GUESTS = { elder: '어르신', pregnant: '임산부 승객' }

/** 소리로 읽는 안내 방송. 화면에 보이는 정보만 담는다. */
export const announceText = ({ name, transfer }: Pick<Station, 'name' | 'transfer'>, delay: boolean) =>
  `${delay ? '열차가 잠시 멈췄습니다. ' : ''}다음 역은 ${name.endsWith('역') ? '' : `${name}, `}${stationName(name)}입니다.${transfer ? ` ${transfer}으로 갈아타실 분은 다음 역에서 내려 주세요.` : ''}`

export const subject = (word: string) => word + ((word.charCodeAt(word.length - 1) - 0xac00) % 28 ? '이' : '가')

export function scanText(scan: { stations: number[]; trap: Trap | null }, stage: Stage): string {
  const names = scan.stations.map(i => stage.stations[i]?.name)
  const end = stage.stations.at(-1)!.name
  if (scan.trap === 'wake') return `놀라서 깼을 뿐, 목적지는 ${end}보다 멀다`
  if (scan.trap === 'luggage') return `짐 이름표의 목적지가 ${end}보다 멀다`
  if (scan.trap === 'call') return `통화와 달리 휴대폰에는 "${names[0]} 하차" 알림이 보인다`
  if (names[0] === undefined) return `휴대폰 지도의 목적지가 ${end}보다 멀다`
  if (names.length === 1) return `휴대폰에 "${names[0]} 하차" 알림이 보인다`
  return `휴대폰 지도에 ${subject(names.join(', '))} 보인다`
}
