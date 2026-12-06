import type { RealtimeChannel } from '@supabase/supabase-js'
import { create } from 'zustand'
import { supabase } from '../lib/supabase'
import { sounds } from '../lib/sound'
import type { Bet } from '../types/bet'
import type { Grade, MyCard } from '../types/card'
import type { Message } from '../types/chat'
import type { Match } from '../types/match'
import type { FinalTitle, MyScore, Penalty, Prediction, RankRow } from '../types/prediction'
import type { Player, Room } from '../types/player'

interface RoomState {
  userId: string | null // 이 휴대폰의 익명 사용자 ID
  room: Room | null
  players: Player[]
  messages: Message[] // 전체 채팅 + 내 귓속말 (서버가 걸러서 준다)
  chatToast: Message | null // 방금 온 남의 채팅 (화면 가운데 3초 팝업)
  countryInfo: Record<string, { continent: string; coach_local: boolean; fifa_rank: number | null }> // 나라별 대륙·감독 자국 출신 여부·FIFA 랭킹 (공개 정보, 서버 037)
  myChips: number // 내 칩 (서버가 내 것만 준다. 다른 사람 칩은 볼 수 없다)
  myCards: MyCard[] // 내가 가진 정보 카드 (서버가 내 것만 준다)
  stock: Record<Grade, number> // 등급별 남은 카드 수
  matches: Match[] // 지금까지 만들어진 모든 경기 (지난 라운드 결과 포함)
  myBets: Bet[] // 내 배팅 (서버가 내 것만 준다)
  myPrediction: Prediction | null // 내 최종 예측
  myPenalties: Penalty[] // 내 패널티 기록
  myScore: MyScore | null // 경기 중 내 점수와 순위
  isDev: boolean // 개발자 모드 (서버에 마스터 코드로 등록된 기기)
  viewAsPlayer: boolean // 개발자 모드: 게임마스터가 플레이어 화면으로 보기
  ranking: RankRow[] // 최종 순위 (대회가 끝난 뒤에만)
  titles: FinalTitle[] // 엔딩 칭호 (대회가 끝난 뒤에만)
  init: () => Promise<void> // 앱 시작 시 익명 로그인
  createRoom: () => Promise<string | null> // 실패하면 오류 메시지
  joinRoom: (code: string, nickname: string) => Promise<string | null>
  leaveRoom: () => Promise<void>
  startGame: (size: 16 | 32) => Promise<string | null>
  sendMessage: (body: string, toId: string | null) => Promise<string | null> // toId 가 있으면 귓속말
  shareCard: (cardId: string, toId: string) => Promise<string | null> // 내 카드를 귓속말로 인증 공유
  buyCard: (grade: Grade) => Promise<string | null>
  placeBet: (m: Match, pick: string, chips: number) => Promise<string | null>
  setPrediction: (champion: string, third: string) => Promise<string | null>
  gmNotice: (text: string) => Promise<string | null> // 게임마스터 전체 공지 (빈 글이면 내리기)
  gmPause: (pause: boolean) => Promise<string | null>
  gmKick: (userId: string) => Promise<string | null>
  gmRematch: () => Promise<string | null> // 같은 멤버로 새 게임
  goToRoom: (roomId: string) => Promise<string | null>
  advance: (force?: boolean) => Promise<string | null> // 배팅 시간이 끝났으면 다음으로. force 는 게임마스터의 바로 진행
  reload: () => Promise<void> // 실시간 알림을 기다리지 않고 지금 다시 읽기
}

let channel: RealtimeChannel | null = null
let signIn: Promise<string> | null = null // 로그인을 한 번만 하도록 기억해 둔다
let refreshSeq = 0
let currentRoom: string | null = null // 지금 들어가 있는 방 (나간 방의 늦은 응답·알림은 버린다)
// 마지막으로 들어간 방: 앱이 꺼지거나 새로고침돼도 다시 열면 그 방으로 돌아간다
// (개발 중에는 탭마다 다른 플레이어라 탭별 저장소, 배포판은 기기에 저장)
const roomMemory = import.meta.env.DEV ? sessionStorage : localStorage
const ROOM_KEY = 'iwc-room'
export const DEV_KEY = 'iwc-dev' // 이번 실행에서 마스터 코드를 넣었는지

export const useRoomStore = create<RoomState>((set, get) => {
  // 서버에서 방, 플레이어 목록, 내 카드, 남은 카드 수를 다시 읽는다
  // (누가 카드를 사면 방 정보 변경 알림이 오므로, 그때 남은 카드 수도 함께 갱신된다)
  const refresh = async (roomId: string) => {
    // 여러 번 겹쳐 읽을 때, 늦게 도착한 옛날 결과가 최신 결과를 덮어쓰지 않도록 마지막 요청만 반영한다
    const seq = ++refreshSeq
    const [{ data: room }, { data: players }, { data: chips }, { data: cards }, { data: stock }, { data: matches }, { data: bets }, { data: prediction }, { data: penalties }, { data: ranking }, { data: titles }, { data: score }] = await Promise.all([
      supabase.from('rooms').select('id, code, gm_id, phase, round, stage, deadline, notice, paused_left, next_room, teams').eq('id', roomId).single(),
      supabase.from('room_players').select('user_id, nickname').eq('room_id', roomId).order('joined_at'),
      supabase.from('player_chips').select('chips').eq('room_id', roomId).maybeSingle(),
      supabase.from('room_cards').select('card_id, body, cards(grade, title)').eq('room_id', roomId).order('acquired_at'),
      supabase.rpc('card_stock', { p_room: roomId }),
      supabase
        .from('matches')
        .select('stage, slot, game_round, home, away, h1_home, h1_away, ft_home, ft_away, late_goal, winner, half_home_odds, half_away_odds, final_home_odds, final_away_odds, upset, half_home_chips, half_away_chips, final_home_chips, final_away_chips, half_event, half_event_team')
        .eq('room_id', roomId)
        .order('game_round')
        .order('slot'),
      supabase
        .from('bets')
        .select('id, stage, slot, game_round, bet_window, pick, chips, payout')
        .eq('room_id', roomId)
        .order('id'),
      supabase.from('predictions').select('champion, third').eq('room_id', roomId).maybeSingle(),
      supabase.from('penalties').select('game_round, reason, amount').eq('room_id', roomId).order('id'),
      supabase.rpc('final_ranking', { p_room: roomId }),
      supabase.rpc('final_titles', { p_room: roomId }),
      supabase.rpc('my_score', { p_room: roomId }),
    ])
    if (seq !== refreshSeq || roomId !== currentRoom) return
    set({
      room: room as Room | null,
      players: (players ?? []) as Player[],
      matches: (matches ?? []) as Match[],
      myBets: ((bets ?? []) as Bet[]).map((b) => ({ ...b, payout: b.payout === null ? null : Number(b.payout) })),
      myPrediction: (prediction ?? null) as Prediction | null,
      myPenalties: ((penalties ?? []) as Penalty[]).map((p) => ({ ...p, amount: Number(p.amount) })),
      ranking: ((ranking ?? []) as RankRow[]).map((r) => ({
        ...r,
        champ_pts: Number(r.champ_pts),
        third_pts: Number(r.third_pts),
        chips: Number(r.chips),
        invested: Number(r.invested),
        score: Number(r.score),
      })),
      myScore: score?.[0]
        ? (Object.fromEntries(Object.entries(score[0]).map(([k, v]) => [k, Number(v)])) as unknown as MyScore)
        : null,
      titles: (titles ?? []) as FinalTitle[],
      myChips: Number(chips?.chips ?? 0),
      // 카드 내용(body)은 산 순간 서버가 이번 게임 값으로 만들어 내 카드에 저장한 것
      myCards: ((cards ?? []) as unknown as { card_id: string; body: string; cards: Pick<MyCard, 'grade' | 'title'> }[]).map((c) => ({
        card_id: c.card_id,
        body: c.body,
        ...c.cards,
      })),
      stock: Object.fromEntries(((stock ?? []) as { grade: Grade; remaining: number }[]).map((s) => [s.grade, s.remaining])) as Record<Grade, number>,
    })
  }

  // 알림이 몰려 오면(🤖 5명 채우기 = 알림 6개) 한 번만 다시 읽는다. 매번 읽으면 앞의 읽기가 버려져 화면이 몇 초 늦었다
  let soonTimer = 0
  const soon = (roomId: string) => {
    clearTimeout(soonTimer)
    soonTimer = window.setTimeout(() => refresh(roomId), 150)
  }

  // 방에 들어가면 실시간 구독: 누가 들어오거나 게임이 시작되면 모든 휴대폰이 다시 읽는다
  const enter = async (roomId: string) => {
    if (channel) void supabase.removeChannel(channel) // 기다리지 않는다: 연결이 끊긴 휴대폰에서는 10초쯤 걸린다
    currentRoom = roomId
    set({ messages: [] })
    channel = supabase
      .channel(`room-${roomId}`)
      .on('postgres_changes', { event: '*', schema: 'public', table: 'rooms', filter: `id=eq.${roomId}` }, () => soon(roomId))
      .on('postgres_changes', { event: '*', schema: 'public', table: 'room_players', filter: `room_id=eq.${roomId}` }, () => soon(roomId))
      .on('postgres_changes', { event: 'INSERT', schema: 'public', table: 'messages', filter: `room_id=eq.${roomId}` }, ({ new: m }) => {
        const msg = m as Message
        if (roomId !== currentRoom) return
        if (get().messages.some((x) => x.id === msg.id)) return
        set({ messages: [...get().messages, msg] })
        if (msg.sender_id === get().userId) return
        sounds.message() // 새 채팅 알림 (앱을 보고 있을 때)
        set({ chatToast: msg })
        setTimeout(() => get().chatToast?.id === msg.id && set({ chatToast: null }), 3000)
      })
      .subscribe()
    // shortcut: 최근 100개만 불러온다, 그 이전 대화가 필요해지면 "더 보기"를 추가한다
    const { data: recent } = await supabase
      .from('messages')
      .select('id, sender_id, sender_name, to_id, body, card_grade, card_title')
      .eq('room_id', roomId)
      .order('id', { ascending: false })
      .limit(100)
    // 불러오는 사이에 실시간으로 먼저 도착한 메시지도 잃지 않게 합친다
    const loaded = ((recent ?? []) as Message[]).reverse()
    set({ messages: [...loaded, ...get().messages.filter((m) => !loaded.some((l) => l.id === m.id))] })
    await refresh(roomId)
    if (!get().room) return '방 정보를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.'
    roomMemory.setItem(ROOM_KEY, roomId)
    return null
  }

  // 휴대폰 화면이 꺼진 동안에는 실시간 알림이 끊기므로, 다시 켜지거나 인터넷이 다시 연결되면 최신 상태를 읽는다
  const resync = () => {
    const room = get().room
    if (room && document.visibilityState === 'visible') refresh(room.id)
  }
  document.addEventListener('visibilitychange', resync)
  window.addEventListener('online', resync)
  window.addEventListener('focus', resync)

  return {
    userId: null,
    room: null,
    players: [],
    messages: [],
    chatToast: null,
    countryInfo: {},
    myChips: 0,
    myCards: [],
    stock: { S: 0, A: 0, B: 0 },
    matches: [],
    myBets: [],
    myPrediction: null,
    myPenalties: [],
    myScore: null,
    isDev: false,
    viewAsPlayer: false,
    ranking: [],
    titles: [],

    init: async () => {
      signIn ??= (async () => {
        const { data } = await supabase.auth.getSession()
        if (data.session) return data.session.user.id
        const { data: anon, error } = await supabase.auth.signInAnonymously()
        if (error) throw error
        return anon.user!.id
      })()
      set({ userId: await signIn })
      supabase
        .from('country_info')
        .select('code, continent, coach_local, fifa_rank')
        .then(({ data }) => set({ countryInfo: Object.fromEntries((data ?? []).map(({ code, ...c }) => [code, c])) }))
      // 개발자 모드는 코드를 넣은 그 실행 동안만 (새로고침은 유지, 앱을 완전히 닫으면 다시 코드 입력)
      supabase.rpc('is_dev').then(({ data }) => {
        if (data && sessionStorage.getItem(DEV_KEY)) set({ isDev: true })
        else if (data) supabase.rpc('dev_lock')
      })
      // 들어가 있던 방이 있으면 다시 연결 (방이 지워졌거나 더 이상 멤버가 아니면 잊는다)
      const last = roomMemory.getItem(ROOM_KEY)
      if (last && !get().room && (await enter(last))) roomMemory.removeItem(ROOM_KEY)
    },

    createRoom: async () => {
      const { data, error } = await supabase.rpc('create_room')
      if (error) return error.message
      return enter((data as Room).id)
    },

    joinRoom: async (code, nickname) => {
      const { data, error } = await supabase.rpc('join_room', { p_code: code, p_nickname: nickname })
      if (error) return error.message
      return enter(data as string)
    },

    leaveRoom: async () => {
      const room = get().room
      if (!room) return
      // 화면은 바로 처음으로: 서버 정리는 기다리지 않는다 (아이폰은 앱을 다시 열면 연결이 끊겨 있어 한참 걸렸다)
      currentRoom = null
      roomMemory.removeItem(ROOM_KEY)
      supabase.rpc('leave_room', { p_room: room.id }).then(() => {}) // then 을 불러야 요청이 실제로 나간다
      if (channel) void supabase.removeChannel(channel)
      channel = null
      set({ chatToast: null,  viewAsPlayer: false, room: null, players: [], messages: [], myCards: [], matches: [], myBets: [], myPrediction: null, myPenalties: [], ranking: [] })
    },

    startGame: async (size) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('start_game', { p_room: room.id, p_size: size })
      return error ? error.message : null
    },

    shareCard: async (cardId, toId) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('share_card', { p_room: room.id, p_card: cardId, p_to: toId })
      return error ? error.message : null
    },

    sendMessage: async (body, toId) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('send_message', { p_room: room.id, p_body: body, p_to: toId })
      return error ? error.message : null
    },

    buyCard: async (grade) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('buy_card', { p_room: room.id, p_grade: grade })
      if (error) return error.message
      await refresh(room.id)
      return null
    },

    placeBet: async (m, pick, chips) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('place_bet', {
        p_room: room.id,
        p_stage: m.stage,
        p_slot: m.slot,
        p_pick: pick,
        p_chips: chips,
      })
      if (error) return error.message
      await refresh(room.id)
      return null
    },

    setPrediction: async (champion, third) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('set_prediction', { p_room: room.id, p_champion: champion, p_third: third })
      if (error) return error.message
      await refresh(room.id)
      return null
    },

    gmNotice: async (text) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('gm_notice', { p_room: room.id, p_text: text })
      return error ? error.message : null
    },

    gmPause: async (pause) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('gm_pause', { p_room: room.id, p_pause: pause })
      return error ? error.message : null
    },

    gmKick: async (userId) => {
      const room = get().room
      if (!room) return null
      const { error } = await supabase.rpc('gm_kick', { p_room: room.id, p_user: userId })
      return error ? error.message : null
    },

    gmRematch: async () => {
      const room = get().room
      if (!room) return null
      const { data, error } = await supabase.rpc('gm_rematch', { p_room: room.id })
      if (error) return error.message
      return enter(data as string)
    },

    goToRoom: (roomId) => enter(roomId),

    reload: async () => {
      const room = get().room
      if (room) await refresh(room.id)
    },

    advance: async (force = false) => {
      const room = get().room
      if (!room) return null
      // 내가 보고 있는 라운드·단계를 함께 보내서, 두 번 눌러도 서버가 한 번만 진행한다
      const { error } = await supabase.rpc('advance_game', {
        p_room: room.id,
        p_round: room.round,
        p_stage: room.stage,
        p_force: force,
      })
      return error ? error.message : null
    },
  }
})
