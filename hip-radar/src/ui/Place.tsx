import type { PassengerType } from '../game/types.ts'

type PlaceType = Exclude<PassengerType, 'far'>
const PLACES: Record<PlaceType, { name: string; path: string }> = {
  office: { name: '회사', path: 'M3 8h18v12H3zM8 8V4h8v4M3 13h18' },
  it: { name: 'IT', path: 'M5 5h14v10H5zM2 19h20' },
  student: { name: '학교', path: 'M2 9l10-5 10 5-10 5zM6 12v5c3 3 9 3 12 0v-5' },
  transfer: { name: '환승', path: 'M3 8h17M15 3l5 5-5 5M21 17H4M9 12l-5 5 5 5' },
}
export const placeOf = (type: PassengerType) => PLACES[type as PlaceType]

/** 역의 특징을 나타내는 그림. 이름은 곁의 글자나 role="img"로 알린다. */
export const Place = ({ type }: { type: PassengerType }) =>
  <svg className="place" viewBox="0 0 24 24" aria-hidden="true"><path d={placeOf(type).path} /></svg>
