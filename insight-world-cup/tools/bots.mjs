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

// 카드 문장을 읽어 팀별 보정 점수로 바꾼다 (카드 문구는 supabase/020_events.sql의 card_text)
function readCard(body, know) {
  const bump = (c, d) => c && (know[c] = (know[c] ?? 0) + d)
  let m
  if ((m = body.match(/전력 1위: ([A-Z]{3})/g))) for (const x of m) bump(x.slice(-3), 10) // S01·S03
  for (const x of body.matchAll(/(\d)위 ([A-Z]{3})/g)) bump(x[2], [0, 10, 7, 5, 3][x[1]] ?? 0) // S02·S04
  if ((m = body.match(/더 높은 팀은 ([A-Z]{3})/))) bump(m[1], 2)
  if ((m = body.match(/가장 높은 팀: ([A-Z]{3})/))) bump(m[1], 3)
  if ((m = body.match(/명성보다 실제 전력이 높은 팀: ([A-Z]{3})/))) bump(m[1], 4)
  if ((m = body.match(/([A-Z]{3})의 실제 전력 순위: (\d+)~/))) bump(m[1], [6, 2, -2, -6][(m[2] - 1) / 8])
  if ((m = body.match(/([A-Z]{3})는 실제 전력 상위 16개국 안에 (듭니다|들지)/))) bump(m[1], m[2] === '듭니다' ? 2 : -3)
  if ((m = body.match(/([A-Z]{3})의 이번 대회 컨디션: (좋음|나쁨)/))) bump(m[1], m[2] === '좋음' ? 3 : -3)
  if ((m = body.match(/(?:좋은 팀|더 좋은 팀): ([A-Z]{3})/))) bump(m[1], 3)
  if ((m = body.match(/나쁜 팀: ([A-Z]{3})/))) bump(m[1], -3)
  for (const x of body.matchAll(/([A-Z]{3})[^A-Z/]*?(부상 이탈|부상 복귀|불화)/g)) bump(x[1], x[2] === '부상 복귀' ? 3 : x[2] === '부상 이탈' ? -3 : -2)
  for (const x of body.matchAll(/→ ([A-Z]{3}) (조금|확실히) 우세/g)) bump(x[1], x[2] === '확실히' ? 6 : 3) // S05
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
  // 사람마다 팀을 보는 눈이 조금씩 다르다 (±3)
  const bias = Object.fromEntries(Object.keys(FAME).map((c) => [c, rand(-3, 3)]))
  return { sb, nick, type, roomId, bias, done: new Set(), know: {} }
}

const est = (bot, c) => FAME[c] + bot.bias[c] + (bot.know[c] ?? 0)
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

  // 2-1) 경기별 승패 예측 (무료, 전반 전에만)
  if (room.stage === 'pre') for (const x of scored) await sb.rpc('set_pick', { p_room: roomId, p_stage: x.m.stage, p_slot: x.m.slot, p_pick: x.pick })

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
    // 3위는 4강에서 지는 팀 중에서 나온다: 내 우승 후보와 4강에서 붙는 팀을 고른다
    const sf = ms.find((m) => m.home === champ || m.away === champ)
    const rival = sf ? (sf.home === champ ? sf.away : sf.home) : alive.find((c) => c !== champ)
    const third = out.has(mine.third) ? rival : mine.third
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
  if (now === '5R pre' && !bots.scoreShown) {
    bots.scoreShown = true
    for (const b of bots) {
      const { data, error } = await b.sb.rpc('my_score', { p_room: roomId })
      console.log(`  📊 ${b.nick}`, error?.message ?? `${data[0].score}점 (지금 ${data[0].my_rank}위/${data[0].players}명, 승패 적중 ${data[0].pick_hits})`)
    }
  }
  if (room.phase === 'playing' && (room.stage === 'pre' || room.stage === 'half')) for (const b of bots) void act(b, room)
  // 시간이 다 됐으면 다음 단계로 (앱의 자동 진행과 같음, 일시정지 중에는 안 함)
  if (room.phase === 'playing' && !room.paused_left && room.deadline && Date.parse(room.deadline) < Date.now())
    await first.rpc('advance_game', { p_room: roomId, p_round: room.round, p_stage: room.stage, p_force: false })
  await sleep(2000)
}
const rank = (await first.rpc('final_ranking', { p_room: roomId })).data ?? []
console.log('\n🏆 최종 순위')
for (const r of rank)
  console.log(`  ${r.rank}위 ${r.nickname}  ${r.score}점 = 승패 ${r.pick_hits}개×2 + 우승 ${r.champ_pts} + 3위 ${r.third_pts} + 칩 ${r.chips} + 정보 ${r.invested}  (예측 ${r.champion ?? '-'}·${r.third ?? '-'})`)
process.exit(0)
