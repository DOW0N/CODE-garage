// 봇 플레이어: 실제 서버에서 사람처럼 카드를 사고, 배팅하고, 예측한다.
// 사용법 (insight-world-cup 폴더에서):  node tools/bots.mjs <방코드> [봇 수, 기본 6]
// 게임마스터는 앱에서 방을 만들고, 봇이 다 들어오면 킥오프를 누른다. 진행은 타이머나 "바로 진행"으로.
import { createClient } from '@supabase/supabase-js'

const URL = 'https://jxwrxmmsnzhpxixqjbkv.supabase.co'
const KEY = 'sb_publishable_Zqa6NCaKqUCNrGFH0OTv7w_0osdM5F4' // 공개용 키 (앱에도 들어 있음)
const [code, countArg] = process.argv.slice(2)
if (!/^\d{6}$/.test(code ?? '')) {
  console.log('사용법: node tools/bots.mjs <방코드 6자리> [봇 수]')
  process.exit(1)
}
const COUNT = Math.min(10, Math.max(1, Number(countArg ?? 6)))

// 성향: 카드를 몇 장까지 사는지(cards), 칩을 얼마 남기는지(reserve), 한 번에 거는 칩(bet)
const TYPES = [
  { name: '정보파', cards: 3, reserve: 15, bet: 3 },
  { name: '균형파', cards: 1, reserve: 25, bet: 2 },
  { name: '배팅파', cards: 0, reserve: 0, bet: 3 },
  { name: '소극파', cards: 0, reserve: 0, bet: 1 },
]
const PRICE = { S: 12, A: 6, B: 3 }
// 사람들이 아는 대략의 명성 (카드가 없을 때 판단 기준)
const FAME = { BRA: 95, ARG: 94, FRA: 94, ENG: 94, ESP: 92, GER: 93, POR: 91, URU: 91, NED: 90, MAR: 90, BEL: 89, CRO: 89, ITA: 92, COL: 88, SEN: 87, JPN: 86, MEX: 86, USA: 85, SUI: 85, DEN: 85, SWE: 85, KOR: 84, POL: 83, SRB: 83, UKR: 82, AUS: 81, IRN: 81, CAN: 80, TUN: 79, KSA: 78, GHA: 78, QAT: 77 }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const rand = (a, b) => a + Math.random() * (b - a)

// 카드 문장에서 국가 코드를 찾아 강함(+)·약함(−) 점수로 바꾼다 (대충 읽는 사람처럼)
function readCard(body, know) {
  const bump = (c, d) => (know[c] = (know[c] ?? 0) + d)
  const codes = (s) => s.match(/\b[A-Z]{3}\b/g) ?? []
  const m1 = body.match(/더 높은 팀은 ([A-Z]{3})|가장 높은 팀: ([A-Z]{3})|더 좋은 팀: ([A-Z]{3})|1위: ([A-Z]{3})/)
  if (m1) bump(m1.slice(1).find(Boolean), 3)
  for (const [i, c] of codes(body.split('상위')[1] ?? '').entries()) if (/상위/.test(body)) bump(c, 4 - Math.min(i, 3))
  const good = body.match(/좋은 팀: ([A-Z]{3})/), bad = body.match(/나쁜 팀: ([A-Z]{3})/)
  if (good) bump(good[1], 3)
  if (bad) bump(bad[1], -3)
  for (const part of body.split('/')) {
    const c = codes(part)[0]
    if (!c) continue
    if (/이탈|불화|나쁨|들지 못합니다/.test(part)) bump(c, -3)
    if (/복귀|좋음|듭니다/.test(part) && !/들지 못/.test(part)) bump(c, 3)
    if (/확실히 우세/.test(part)) bump(codes(part).at(-1), 2)
  }
}

async function makeBot(i) {
  const type = TYPES[i % TYPES.length]
  const nick = `봇${i + 1}·${type.name}`
  const sb = createClient(URL, KEY, { auth: { persistSession: false } })
  const { error: e1 } = await sb.auth.signInAnonymously()
  if (e1) throw new Error(`${nick} 로그인 실패: ${e1.message}`)
  const { data: roomId, error: e2 } = await sb.rpc('join_room', { p_code: code, p_nickname: nick })
  if (e2) throw new Error(`${nick} 참가 실패: ${e2.message}`)
  console.log(`✅ ${nick} 참가`)
  return { sb, nick, type, roomId, done: new Set(), know: {} }
}

const est = (bot, c) => FAME[c] + (bot.know[c] ?? 0)
const say = (bot, msg) => console.log(`  ${bot.nick}: ${msg}`)

async function act(bot, room) {
  const { sb, type, roomId } = bot
  const key = `${room.round}-${room.stage}`
  if (bot.done.has(key)) return
  bot.done.add(key)
  await sleep(rand(2000, 15000)) // 사람처럼 잠깐 고민
  let chips = Number((await sb.from('player_chips').select('chips').eq('room_id', roomId).single()).data?.chips ?? 0)

  // 1) 카드 사기
  let bought = 0
  for (const g of ['S', 'A', 'B']) {
    while (bought < type.cards && chips - PRICE[g] >= type.reserve) {
      const { error } = await sb.rpc('buy_card', { p_room: roomId, p_grade: g })
      if (error) break
      chips -= PRICE[g]
      bought++
      say(bot, `${g}등급 카드 구매`)
    }
  }
  const cards = (await sb.from('room_cards').select('body').eq('room_id', roomId)).data ?? []
  bot.know = {}
  for (const c of cards) readCard(c.body ?? '', bot.know)

  // 2) 배팅: 가장 확신하는 경기부터 1칩씩
  const ms = (await sb.from('matches').select('*').eq('room_id', roomId).eq('game_round', room.round).order('slot')).data ?? []
  const scored = ms
    .map((m) => {
      let d = est(bot, m.home) - est(bot, m.away)
      if (room.stage === 'half' && m.h1_home !== null) d += 2.5 * (m.h1_home - m.h1_away)
      if (room.stage === 'half' && m.half_event) d += m.half_event_team === m.home ? -3 : 3
      return { m, d, pick: d >= 0 ? m.home : m.away }
    })
    .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
  const amount = Math.min(type.bet, Math.floor(chips))
  const per = {}
  for (let k = 0; k < amount && scored.length; k++) {
    const s = scored[k % scored.length]
    per[s.m.slot] = per[s.m.slot] ?? { s, n: 0 }
    per[s.m.slot].n++
  }
  for (const { s, n } of Object.values(per)) {
    const { error } = await sb.rpc('place_bet', { p_room: roomId, p_stage: s.m.stage, p_slot: s.m.slot, p_pick: s.pick, p_chips: n })
    if (error) say(bot, `배팅 실패: ${error.message}`)
    else say(bot, `${s.pick}에 ${n}칩`)
  }

  // 3) 예측: 16강 전에 한 번, 4강 전에 탈락했으면 바꾸기
  const all = (await sb.from('matches').select('home, away, winner').eq('room_id', roomId)).data ?? []
  const out = new Set(all.filter((m) => m.winner).map((m) => (m.winner === m.home ? m.away : m.home)))
  const alive = Object.keys(FAME).filter((c) => !out.has(c)).sort((a, b) => est(bot, b) - est(bot, a))
  const mine = (await sb.from('predictions').select('champion, third').eq('room_id', roomId).maybeSingle()).data
  if (room.round <= 4 && !mine && (type.name !== '소극파' || Math.random() < 0.7)) {
    const { error } = await sb.rpc('set_prediction', { p_room: roomId, p_champion: alive[0], p_third: alive[1] })
    if (!error) say(bot, `예측: 우승 ${alive[0]}, 3위 ${alive[1]}`)
  }
  if (room.round === 8 && room.stage === 'pre' && mine && (out.has(mine.champion) || out.has(mine.third))) {
    const champ = out.has(mine.champion) ? alive.find((c) => c !== mine.third) : mine.champion
    const third = out.has(mine.third) ? alive.find((c) => c !== champ) : mine.third
    const { error } = await sb.rpc('set_prediction', { p_room: roomId, p_champion: champ, p_third: third })
    if (!error) say(bot, `예측 변경: 우승 ${champ}, 3위 ${third}`)
  }
}

const bots = []
for (let i = 0; i < COUNT; i++) {
  try {
    bots.push(await makeBot(i))
  } catch (e) {
    console.log('❌', e.message)
  }
}
if (!bots.length) process.exit(1)
console.log(`\n봇 ${bots.length}명 준비 완료. 앱에서 게임마스터가 킥오프를 누르면 시작합니다. (끝내려면 Ctrl+C)\n`)

const { sb: first, roomId } = bots[0]
let last = ''
for (;;) {
  const room = (await first.from('rooms').select('round, stage, phase, deadline, paused_left').eq('id', roomId).single()).data
  if (!room) break
  const now = `${room.round}R ${room.stage}`
  if (room.phase === 'playing' && now !== last) console.log(`── ${now} ──`)
  last = now
  if (room.stage === 'done') break
  if (room.phase === 'playing' && (room.stage === 'pre' || room.stage === 'half')) for (const b of bots) void act(b, room)
  // 시간이 다 됐으면 다음 단계로 (앱의 자동 진행과 같음, 일시정지 중에는 안 함)
  if (room.phase === 'playing' && !room.paused_left && room.deadline && Date.parse(room.deadline) < Date.now())
    await first.rpc('advance_game', { p_room: roomId, p_round: room.round, p_stage: room.stage, p_force: false })
  await sleep(2000)
}
const rank = (await first.rpc('final_ranking', { p_room: roomId })).data ?? []
console.log('\n🏆 최종 순위')
for (const r of rank) console.log(`  ${r.rank}위 ${r.nickname}  예측 ${r.champion ?? '-'}·${r.third ?? '-'}  등급${r.tier}  점수 ${r.chips} (정보 투자 ${r.invested})`)
process.exit(0)
