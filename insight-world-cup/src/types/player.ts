// 서버(supabase/001_rooms.sql)에도 같은 규칙이 있다. 바꿀 때는 둘 다 바꾼다.
export const MIN_PLAYERS = 6
export const MAX_PLAYERS = 10

export interface Player {
  user_id: string
  nickname: string
}

export interface Room {
  id: string
  code: string // 참가용 6자리 숫자
  gm_id: string // 게임마스터
  phase: 'lobby' | 'playing'
  round: number // 1~10
  // pre: 전반 전 배팅 시간 / half: 하프타임 배팅 시간 / result: 결과 확인 시간 / done: 대회 종료
  stage: 'lobby' | 'pre' | 'half' | 'result' | 'done'
  deadline: string | null // 배팅 시간이 끝나는 시각 (서버 시계)
  notice: string | null // 게임마스터 전체 공지
  paused_left: string | null // 일시정지 중이면 남은 시간 (예: '00:03:12')
  next_room: string | null // 같은 멤버로 다시 할 때 새 방
  teams: string[] // 이번 대회 팀 (2팀씩 첫 경기). 32강 32팀 / 16강 16팀
  is_public?: boolean // 처음 화면 "모집 중인 방"에 보이기 (서버 047)
}
