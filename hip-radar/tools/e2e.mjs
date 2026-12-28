// 실제 브라우저로 한 판을 해 본다. 사용법: npm run build && npm run e2e
import { createRequire } from 'node:module'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { preview } from 'vite'
import { createRun } from '../src/game/create.ts'
import { playerView } from '../src/game/radar.ts'
import { step } from '../src/game/step.ts'
import { themeOf } from '../src/ui/themes.ts'

// Playwright는 저장소 의존성이 아니다. 전역으로 설치된 것을 쓴다
let chromium
try { ({ chromium } = createRequire('/')('playwright')) } catch { console.error('Playwright가 없어 확인하지 못했습니다'); process.exit(1) }

const stage = JSON.parse(readFileSync(new URL('../stages/line2_morning.json', import.meta.url), 'utf8'))
const server = await preview({ root: fileURLToPath(new URL('..', import.meta.url)), preview: { port: 0 }, logLevel: 'error' })
const base = server.resolvedUrls.local[0]
// 규칙 확인은 3D 없이(버튼과 말풍선만으로) 빠르게 하고, 3D는 따로 한 번 확인한다
const [browser, browser3d] = await Promise.all([
  chromium.launch({ args: ['--disable-gpu', '--disable-software-rasterizer'] }),
  chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }),
])

async function open(seed, setup = () => {}, start = true, touch = false) {
  const page = await browser.newPage({ viewport: { width: 360, height: 740 }, hasTouch: touch })
  // 여러 화면이 한꺼번에 음악을 만들면 느려진다. 소리는 spy를 쓰는 확인과 3D 확인에서만 켠다
  if (setup.name !== 'spy') await page.addInitScript(() => { window.AudioContext = undefined })
  await page.addInitScript(setup)
  page.setDefaultTimeout(5000)
  page.errors = []
  page.on('pageerror', e => page.errors.push(e.message))
  page.on('console', m => { if (m.type() === 'error' && !/WebGL/.test(m.text())) page.errors.push(m.text()) })
  await page.clock.install({ time: 0 })
  await page.goto(`${base}?seed=${seed}`)
  await page.locator('.home .menu').waitFor()
  await page.clock.pauseAt(60000) // 이제 runFor로만 시간이 간다
  if (!start) return page
  await page.getByRole('button', { name: '연습 모드' }).click()
  await page.getByRole('radio', { name: '2호선' }).check()
  await page.getByRole('button', { name: '출발!' }).click()
  return page
}
/** 저장된 판을 이어하기로 열고, 준비 안내가 끝날 때까지 기다린다. */
async function openRun(state, elapsed = 0, page) {
  page ??= await open('x', undefined, false)
  // 게임 화면은 닫힐 때 자기 판을 저장하므로 먼저 나간다
  if (await page.locator('.rest').count()) await page.locator('.rest').click()
  await page.evaluate(run => { localStorage['hip-radar:run'] = run }, JSON.stringify({ mode: { kind: 'practice' }, saved: { state, elapsed } }))
  await page.reload()
  await page.getByRole('button', { name: /이어하기/ }).click()
  await settle(page)
  return page
}
const phase = page => page.locator('.game').getAttribute('data-phase')
const station = async page => Number(await page.locator('.game').getAttribute('data-station'))
const over = page => page.locator('.result').isVisible()
/** 안내가 끝나고 다음 단계의 시계가 시작될 때까지 */
const settle = async page => { for (let i = 0; i < 30 && await page.locator('.arrival').count(); i++) await page.clock.runFor(100) }

/** 제자리에 서서 가다가 뺏길 수 있는 빈자리가 처음 나오는 판을 찾는다. */
function findRace(want) {
  for (let i = 0; i < 20000; i++) {
    let s = createRun(`e${i}`, stage)
    if (s.events.some(e => e.stop || e.delay)) continue
    while (s.phase !== 'over') {
      if (s.phase === 'contest') { if (want(playerView(s))) return { seed: `e${i}`, state: s }; break }
      s = step(s, s.phase === 'observe' ? { type: 'endObserve', station: s.station } : { type: 'move', dir: 0, at: 3 })
    }
  }
  throw new Error('알맞은 판이 없습니다')
}
async function toContest(page, target) {
  for (let i = 0; i < 600 && await phase(page) !== 'contest'; i++) await page.clock.runFor(500)
  assert.equal(await station(page), target)
  await settle(page)
}

const tests = {
  async '아무것도 누르지 않아도 끝까지 간다'() {
    const page = await open('idle')
    for (let i = 0; i < 400 && !await over(page); i++) await page.clock.runFor(1000)
    assert.ok(await over(page))
    assert.match(await page.locator('.total').innerText(), /^\d+\s*점$/)
    assert.ok(await page.locator('.review li').count() > 0)
    return page
  },
  async '새로고침해도 이어 할 수 있다'() {
    const page = await open('resume')
    await page.getByRole('button', { name: '바로 이동' }).click()
    for (let i = 0; i < 60 && await station(page) < 1; i++) await page.clock.runFor(500)
    const before = [await station(page), await page.locator('.meters').innerText()]
    await page.reload()
    await page.getByRole('button', { name: /이어하기/ }).click()
    assert.deepEqual([await station(page), await page.locator('.meters').innerText()], before)
    await page.getByRole('button', { name: '쉬기' }).click()
    assert.ok(await page.getByRole('button', { name: /이어하기/ }).isVisible())
    return page
  },
  async '오늘의 출근길은 하루 한 번만 기록된다'() {
    const page = await open('daily')
    await page.getByRole('button', { name: '쉬기' }).click()
    await page.getByRole('button', { name: /오늘의 출근길/ }).click()
    assert.ok(await page.getByText('진행 중인 판이 사라져요').isVisible())
    await page.getByRole('button', { name: '출발!' }).click()
    for (let i = 0; i < 400 && !await over(page); i++) await page.clock.runFor(1000)
    const score = await page.locator('.total').innerText()
    await page.getByRole('button', { name: '처음으로' }).click()
    assert.ok((await page.getByRole('button', { name: /오늘의 출근길/ }).innerText()).includes(score.replace(/\s/g, '')))
    await page.getByRole('button', { name: /오늘의 출근길/ }).click()
    assert.ok(await page.getByText('이미 했어요').isVisible())
    return page
  },
  async '튜토리얼을 안내대로 끝낼 수 있고, 다른 버튼은 듣지 않는다'() {
    const page = await open('x', undefined, false)
    await page.getByRole('button', { name: /^배우기/ }).click()
    const tip = async want => { await settle(page); assert.equal(await page.locator('.game').getAttribute('data-tip'), want) }
    const press = name => page.getByRole('button', { name }).click({ force: true })
    await tip('tap')
    await page.clock.runFor(20000) // 시간 제한이 없다
    await press('바로 이동'); await tip('tap')
    await press(/^왼쪽 5번/); await tip('scan')
    await press('찜하기'); await tip('scan')
    await press(/^스캔/); await tip('claim')
    await press('찜하기'); await tip('move')
    await press('바로 이동'); await press('바깥쪽으로 이동'); await tip('wait')
    await press('바로 이동'); await page.clock.runFor(3100); await tip('sit')
    await page.clock.runFor(20000); await tip('sit')
    await press('앉기!'); await tip('tell')
    await page.clock.runFor(20000); await tip('tell') // 앉은 뒤에도 배우는 동안은 멈춰 있다
    await press(/^오른쪽 4번/); await press('알려 주기!'); await tip('done')
    assert.ok(await page.getByRole('button', { name: '알려 줬어요' }).isDisabled())
    for (let i = 0; i < 20 && await phase(page) !== 'over'; i++) await page.clock.runFor(500)
    await page.getByText('맞혔어요! +1').waitFor()
    for (let i = 0; i < 8; i++) await page.clock.runFor(500)
    assert.ok(await page.getByText('참 잘했어요').isVisible())
    await page.getByRole('button', { name: '처음으로' }).click()
    assert.ok(!await page.getByText('이어하기').count())
    return page
  },
  async '가로로 돌리면 시간이 멈춘다'() {
    const page = await open('turn')
    await page.setViewportSize({ width: 740, height: 360 })
    await page.waitForFunction(() => getComputedStyle(document.querySelector('.turn')).display === 'grid')
    await page.clock.runFor(60000)
    await page.setViewportSize({ width: 360, height: 740 })
    assert.equal(await station(page), 0)
    assert.equal(await phase(page), 'observe')
    return page
  },
  async '안내 방송은 역마다 한 번 나오고, 끄거나 화면을 벗어나면 멈춘다'() {
    // 말하기와 소리 장치의 상태를 기록한다
    const spy = () => {
      window.spoken = []; window.cancels = 0
      Object.defineProperty(window, 'speechSynthesis', { value: { getVoices: () => [{ lang: 'ko-KR' }], speak: u => window.spoken.push(u.text), cancel: () => window.cancels++ } })
      window.SpeechSynthesisUtterance = class { constructor(text) { this.text = text } }
      const Real = AudioContext
      window.AudioContext = class extends Real { constructor() { super(); window.audio = this } }
      // 배경음악은 다른 장치에서 그리므로, 여기서 울리는 소리는 효과음과 알림음뿐이다
      window.beeps = 0
      const start = OscillatorNode.prototype.start
      OscillatorNode.prototype.start = function (...a) { if (this.context === window.audio) window.beeps++; return start.apply(this, a) }
    }
    const spoken = page => page.evaluate(() => window.spoken)
    const audio = (page, state) => page.waitForFunction(state => window.audio?.state === state, state)
    const page = await open('say', spy, false)
    // 브라우저는 누르기 전에는 소리를 막는다. 첫 화면에서 한 번 누르면 시작 화면부터 소리가 난다
    assert.equal(await page.evaluate(() => window.audio), undefined)
    assert.equal(await page.getByRole('button', { name: '연습 모드' }).count(), 0)
    await page.getByRole('button', { name: '눌러서 시작' }).click()
    await audio(page, 'running')
    assert.ok(await page.evaluate(() => window.beeps) > 0)
    await page.getByRole('button', { name: '연습 모드' }).click()
    await page.getByRole('radio', { name: '2호선' }).check()
    await page.getByRole('button', { name: '출발!' }).click()
    await page.clock.runFor(3000)
    assert.equal((await spoken(page)).length, 1)
    assert.match((await spoken(page))[0], /다음 역은 대림, 대림역입니다/)
    const cancels = await page.evaluate(() => window.cancels)
    await page.setViewportSize({ width: 740, height: 360 })
    await audio(page, 'suspended')
    assert.ok(await page.evaluate(() => window.cancels) > cancels)
    await page.close()

    const quiet = await open('say', spy, false)
    await quiet.getByRole('button', { name: '눌러서 시작' }).click()
    await quiet.getByRole('button', { name: '설정' }).click()
    await audio(quiet, 'running')
    await quiet.getByRole('switch', { name: /배경음악/ }).click()
    await quiet.getByRole('switch', { name: /안내방송/ }).click()
    await quiet.getByRole('switch', { name: /효과음/ }).click()
    await audio(quiet, 'suspended')
    const beeps = await quiet.evaluate(() => window.beeps)
    await quiet.getByRole('button', { name: '뒤로' }).click()
    await quiet.getByRole('button', { name: '연습 모드' }).click()
    await quiet.getByRole('button', { name: '출발!' }).click()
    await quiet.clock.runFor(3000)
    assert.deepEqual(await spoken(quiet), [])
    assert.equal(await quiet.evaluate(() => window.audio.state), 'suspended')
    assert.equal(await quiet.evaluate(() => window.beeps), beeps)
    // 다 꺼 두었으면 시작 화면에서 누르라고 하지 않는다
    await quiet.reload()
    await quiet.getByRole('button', { name: /이어하기/ }).waitFor()
    return quiet
  },
  async '오늘의 출근길도 연습도 노선을 고르고, 미션을 해내면 도장을 받는다'() {
    const page = await open('line', undefined, false)
    const click = name => page.getByRole('button', { name }).click()
    const finishRun = async () => { for (let i = 0; i < 400 && !await over(page); i++) await page.clock.runFor(1000) }
    await click('오늘의 출근길')
    assert.equal(await page.getByRole('radio').count(), 9)
    assert.ok(await page.getByRole('radio', { name: '1호선' }).isChecked())
    await page.getByRole('radio', { name: '5호선' }).check()
    assert.match(await page.locator('.mission').innerText(), /매너 점수를 지키며/)
    await click('출발!')
    assert.match(await page.locator('.hud').innerText(), /5호선 다음 역 · IT\s*양평/)
    await settle(page)
    assert.match(await page.locator('.talk').innerText(), /미션: 매너 점수를 지키며/)
    // 쉬었다 이어도 같은 노선이다
    await page.locator('.rest').click()
    await click(/이어하기/)
    await finishRun()
    assert.match(await page.locator('h1').innerText(), /오늘의 출근길 01\/01 5호선/)
    const total = (await page.locator('.total').innerText()).replace(/\s/g, '')
    await click('처음으로')
    assert.match(await page.getByRole('button', { name: '오늘의 출근길' }).innerText(), /1월 1일 5호선/)
    await click('내 기록')
    const scores = await page.locator('.best dd').allInnerTexts()
    assert.deepEqual(scores.map(x => x.replace(/\s/g, '')), ['-', '-', '-', '-', total, '-', '-', '-', '-'])
    await click('뒤로')
    // 이미 한 날에는 그날의 노선이 골라져 있고, 기록은 바뀌지 않는다
    await click('오늘의 출근길')
    assert.ok(await page.getByRole('radio', { name: '5호선' }).isChecked())
    assert.ok(await page.getByText('이제부터는 연습이에요').isVisible())
    await page.getByRole('radio', { name: '3호선' }).check()
    await click('출발!')
    assert.match(await page.locator('.hud').innerText(), /3호선 다음 역 · 환승\s*약수/)
    assert.equal((await page.evaluate(() => JSON.parse(localStorage['hip-radar:daily'])))['1970-01-01'].line, '5호선')
    // 앉아서 도착한 판을 이어 끝내면 도장이 찍히고 다음 미션으로 넘어간다
    let s = createRun('stamp', stage)
    const seat = s.seats.findIndex(x => x.kind === 'general')
    s = { ...s, station: 11, seats: s.seats.map((x, i) => i === seat ? { ...x, who: -1 } : x), slots: s.slots.map(x => x.filter(id => id !== -1)), player: { ...s.player, seat, firstSeat: { station: 3, priority: false } } }
    await openRun(s, 0, page)
    await finishRun()
    assert.match(await page.locator('.mission').innerText(), /앉아서 도착하기[^]*도장을 받았어요/)
    await click('처음으로')
    await click('연습 모드')
    await page.getByRole('radio', { name: '2호선' }).check()
    assert.match(await page.getByRole('radio', { name: '2호선' }).getAttribute('aria-label'), /도장 1개/)
    assert.match(await page.locator('.mission').innerText(), /2명 맞히기/)
    return page
  },
  async '휴대폰의 뒤로 버튼은 처음 화면으로 가고, 하던 판은 이어진다'() {
    const page = await open('back')
    await settle(page)
    await page.clock.runFor(3000)
    await page.goBack()
    assert.ok(await page.locator('.home').isVisible())
    assert.ok(JSON.parse(await page.evaluate(() => localStorage['hip-radar:run'])).saved.elapsed >= 3)
    // 화면이 바뀌면 화면 낭독기도 새 화면으로 간다
    assert.equal(await page.evaluate(() => document.activeElement.className), 'home')
    await page.getByRole('button', { name: /이어하기/ }).click()
    await page.goBack()
    await page.getByRole('button', { name: '설정' }).click()
    await page.getByRole('button', { name: '뒤로' }).click()
    assert.ok(await page.locator('.home').isVisible())
    return page
  },
  async '막힌 칸으로는 잠시만요를 쓰고 지나간다'() {
    let s
    for (let i = 0; !s; i++) {
      const run = step(createRun(`ex${i}`, stage), { type: 'endObserve', station: 0 })
      if (run.phase === 'move' && run.slots[5].length === 2) s = run
    }
    const page = await openRun(s)
    assert.match(await page.locator('.talk').innerText(), /잠시만요 2번 남음/)
    await page.getByRole('button', { name: '바깥쪽으로 이동, 잠시만요 쓰기' }).click()
    const saved = JSON.parse(await page.evaluate(() => localStorage['hip-radar:run'])).saved.state
    assert.deepEqual([saved.station, saved.player.excuses], [1, 1])
    // 다 쓰면 막힌 칸으로 갈 수 없다
    await openRun({ ...s, player: { ...s.player, excuses: 0 } }, 0, page)
    assert.ok(await page.getByRole('button', { name: '바깥쪽으로 이동' }).isDisabled())
    return page
  },
  async '휴대폰의 강제 다크 모드가 색을 바꾸지 않는다'() {
    const page = await open('dark', () => {}, false)
    const cdp = await page.context().newCDPSession(page), button = page.getByRole('button', { name: '설정' })
    const shot = async enabled => {
      await cdp.send('Emulation.setAutoDarkModeOverride', { enabled })
      return button.screenshot({ animations: 'disabled' })
    }
    assert.ok((await shot(false)).equals(await shot(true)))
    return page
  },
  async '저장소가 막혀도 게임을 할 수 있다'() {
    const page = await open('blocked', () => { Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('막힘', 'SecurityError') } }) })
    assert.equal(await phase(page), 'observe')
    await page.getByRole('button', { name: '쉬기' }).click()
    assert.ok(await page.getByText('기록이 저장되지 않아요').isVisible())
    return page
  },
  async '강한 신호로 이동하고 앉기를 누르면 앉는다'() {
    const page = await open('play')
    let sat = false
    for (let i = 0; i < 600 && !await over(page) && !sat; i++) {
      await settle(page)
      const now = await phase(page)
      const sit = page.locator('button.sit:enabled')
      const grab = page.getByRole('button', { name: '손잡이 잡기' })
      if (await grab.count()) await grab.click({ force: true })
      else if (now === 'contest' && await sit.count()) await sit.first().click({ force: true })
      else if (now === 'move') {
        const dir = await page.evaluate(() => {
          const here = [...document.querySelectorAll('.slot')].findIndex(x => x.classList.contains('here'))
          const strong = [...document.querySelectorAll('.seats')].flatMap(r => [...r.children].flatMap((x, n) => x.dataset.signal >= 2 ? [n] : []))
          strong.sort((a, b) => Math.abs(a - here) - Math.abs(b - here))
          return Math.sign((strong[0] ?? here) - here)
        })
        const button = page.getByRole('button', { name: dir < 0 ? '안쪽으로 이동' : '바깥쪽으로 이동' })
        if (dir && await button.isEnabled()) await button.click()
        else await page.clock.runFor(500)
      } else await page.clock.runFor(200)
      sat = await page.locator('.seat[data-mine=true]').count() > 0
    }
    assert.ok(sat)
    return page
  },
  async '화면을 벗어나면 시간이 멈추고 남은 시간부터 이어진다'() {
    const { seed, state } = findRace(v => v.contest.every(c => c.takenAt === null))
    const page = await open(seed)
    await toContest(page, state.station)
    await page.clock.runFor(700)
    const hide = hidden => page.evaluate(h => {
      Object.defineProperty(document, 'visibilityState', { value: h ? 'hidden' : 'visible', configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
    }, hidden)
    await hide(true)
    await page.clock.runFor(60000)
    assert.equal(await phase(page), 'contest')
    await hide(false)
    await page.clock.runFor(1000)
    assert.ok(await page.getByText('준비!').isVisible()) // 돌아오면 숨 돌릴 틈을 준다
    const run = async n => { for (let i = 0; i < n; i++) await page.clock.runFor(100) }
    await run(6)
    assert.equal(await phase(page), 'contest')
    await run(8)
    assert.equal(await phase(page), 'observe')
    return page
  },
  async '뺏긴 자리는 누를 수 없다'() {
    const { seed, state } = findRace(v => v.contest.length === 1 && v.contest[0].takenAt !== null && v.contest[0].takenAt < 1.2)
    const page = await open(seed)
    await toContest(page, state.station)
    await page.clock.runFor(1300)
    assert.ok(await page.getByText('한발 늦었어요').first().isVisible())
    await page.locator('button.sit').first().dispatchEvent('pointerdown')
    assert.equal(await phase(page), 'contest')
    await page.clock.runFor(400)
    assert.equal(await phase(page), 'observe')
    assert.equal(await page.locator('.seat[data-mine=true]').count(), 0)
    return page
  },
  async '한 자리를 뺏겨도 남은 자리에 앉을 수 있다'() {
    const { seed, state } = findRace(v => v.contest.length === 2 && v.contest.some(c => c.takenAt !== null && c.takenAt < 1.2))
    const page = await open(seed)
    await toContest(page, state.station)
    await page.clock.runFor(1300)
    assert.equal(await page.getByText('한발 늦었어요').count(), 1)
    await page.locator('button.sit:enabled').click({ force: true })
    assert.equal(await page.locator('.seat[data-mine=true]').count(), 1)
    return page
  },
  async '앉기를 연타해도 한 번만 처리된다'() {
    const { seed, state } = findRace(v => v.contest[0].takenAt === null)
    const page = await open(seed)
    await toContest(page, state.station)
    const box = await page.locator('button.sit:enabled').first().boundingBox()
    for (let i = 0; i < 3; i++) await page.mouse.click(box.x + 20, box.y + 20)
    assert.equal(await phase(page), 'observe')
    assert.equal(await station(page), state.station)
    assert.equal(await page.locator('.seat[data-mine=true]').count(), 1)
    return page
  },
}

/** 첫 구간에 급정거가 있는 판 */
const stopSeed = Array.from({ length: 200 }, (_, i) => `g${i}`).find(seed => {
  const s = createRun(seed, stage)
  return s.events[1].stop !== null && !s.events[1].delay && s.slots[3].length < 2 && s.slots[5].length < 2
})
tests['손잡이를 손가락으로 잡아도 아래 버튼이 눌리지 않는다'] = async () => {
  let page
  for (const [x, y] of [[.2, .5], [.8, .5], [.15, .06], [.5, .06], [.85, .06]]) {
    page = await open(stopSeed, undefined, true, true)
    await page.locator('.seat').nth(2).click()
    await page.clock.runFor(300)
    await page.getByRole('button', { name: '바로 이동' }).click()
    const box = await page.getByRole('button', { name: '손잡이 잡기' }).boundingBox()
    const cdp = await page.context().newCDPSession(page)
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: box.x + box.width * x, y: box.y + box.height * y }] })
    await new Promise(r => setTimeout(r, 90))
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    await new Promise(r => setTimeout(r, 150))
    assert.deepEqual([await phase(page), await station(page)], ['move', 0], `${x}, ${y}`)
  }
  return page
}
tests['"바로 이동"을 두 번 눌러도 노약자석에 앉지 않는다'] = async () => {
  let state = createRun('double', stage)
  state = { ...state, events: state.events.map(e => ({ ...e, stop: null })), seats: state.seats.map(x => x.kind === 'priority' ? { ...x, who: null } : x), slots: state.slots.map((ids, i) => i === 1 ? [-1] : ids.filter(id => id !== -1)), player: { ...state.player, slot: 1 } }
  const page = await openRun(state)
  const box = await page.getByRole('button', { name: '바로 이동' }).boundingBox()
  for (let i = 0; i < 2; i++) { await page.mouse.click(box.x + 20, box.y + 20); await new Promise(r => setTimeout(r, 100)) }
  assert.equal(await phase(page), 'move')
  assert.ok(await page.getByRole('button', { name: /노약자석에 앉기/ }).isVisible())
  return page
}
tests['이어하면 지난 시간부터 세고, 스캔해도 시간 막대가 되돌아가지 않는다'] = async () => {
  const page = await openRun(createRun('bar', stage), 5)
  await page.locator('.seat').nth(2).click()
  await page.getByRole('button', { name: /^스캔/ }).click()
  assert.equal(await page.locator('.timer').evaluate(x => x.style.animationDelay), '-5s')
  await page.clock.runFor(1000)
  await page.reload()
  const { elapsed } = await page.evaluate(() => JSON.parse(localStorage['hip-radar:run']).saved)
  assert.ok(elapsed > 5.8 && elapsed < 6.5, String(elapsed)) // 새로고침으로 시간을 벌 수 없다
  return page
}
tests['급정거 버튼이 떠 있으면 관찰 시간이 끝나도 0.8초를 다 준다'] = async () => {
  const page = await openRun(createRun(stopSeed, stage), 7.9)
  for (let i = 0; i < 4; i++) await page.clock.runFor(100)
  assert.equal(await phase(page), 'observe')
  await page.getByRole('button', { name: '손잡이 잡기' }).click({ force: true })
  assert.equal(await phase(page), 'move')
  assert.match(await page.locator('.meters').innerText(), /100/)
  return page
}
tests['자정이 지난 뒤 다시 하기를 눌러도 새 날의 도전을 쓰지 않는다'] = async () => {
  const page = await open('x', undefined, false)
  await page.getByRole('button', { name: /오늘의 출근길/ }).click()
  await page.getByRole('button', { name: '출발!' }).click()
  for (let i = 0; i < 400 && !await over(page); i++) await page.clock.runFor(1000)
  await page.clock.setSystemTime(new Date('1970-01-02T03:00:00Z'))
  await page.getByRole('button', { name: '다시 하기' }).click()
  const [daily, run] = await page.evaluate(() => [localStorage['hip-radar:daily'], localStorage['hip-radar:run']].map(x => JSON.parse(x)))
  assert.deepEqual(Object.keys(daily), ['1970-01-01'])
  assert.deepEqual([run.mode, run.saved.state.seed], [{ kind: 'practice' }, 'daily-1970-01-01'])
  return page
}
tests['끝난 순간 닫아도 오늘의 기록이 남는다'] = async () => {
  const page = await open('x', undefined, false)
  await page.getByRole('button', { name: /오늘의 출근길/ }).click()
  await page.getByRole('button', { name: '출발!' }).click()
  for (let i = 0; i < 3000 && await phase(page) !== 'over'; i++) await page.clock.runFor(500)
  await page.reload()
  const daily = await page.evaluate(() => JSON.parse(localStorage['hip-radar:daily']))
  assert.equal(typeof daily['1970-01-01'].score, 'number')
  return page
}

/** 잘렸거나 너무 작은 버튼 */
const badButtons = page => page.evaluate(() => [...document.querySelectorAll('button')].filter(b => b.offsetParent).flatMap(b => {
  const r = b.getBoundingClientRect()
  // 좌석은 한 줄에 7석이라 세로가 좁다. 대신 가로가 넓다
  return r.width < (b.matches('.seat') ? 88 : 43.9) || r.height < (b.matches('.seat') ? 24 : 43.9) || r.left < -.5 || r.right > innerWidth + .5 || r.bottom > innerHeight + .5 || (b.scrollWidth > b.clientWidth + 1 || b.scrollHeight > b.clientHeight + 1) && !b.matches('.seat')
    ? [b.textContent || b.ariaLabel] : []
}))
tests['폭 320px, 글자 130%에서도 모든 단계의 버튼이 보인다'] = async () => {
  const page = await open('small', () => { localStorage['hip-radar:settings'] = '{"textScale":1.3}' }, false)
  await page.setViewportSize({ width: 320, height: 568 })
  assert.deepEqual(await badButtons(page), [])
  // 단계마다 저장된 판을 만들어 이어하기로 연다
  const states = {}
  for (let i = 0; i < 300 && Object.keys(states).length < 6; i++) {
    let s = createRun(`p${i}`, stage)
    while (s.phase !== 'over') {
      const view = playerView(s)
      states[s.phase === 'contest' ? `contest${view.contest.length}` : s.phase] ??= s
      if (s.phase === 'observe' && s.player.seat !== null) states.observeSeated ??= step(s, { type: 'tell', who: s.seats.find(x => x.who >= 0 && x.who !== null).who })
      s = step(s, { observe: { type: 'endObserve', station: s.station }, move: { type: 'move', dir: 0, at: 3 }, yield: { type: 'yield', accept: false }, contest: { type: 'sit', presses: [{ row: view.contest[0]?.row, at: 0 }] } }[s.phase])
    }
  }
  assert.deepEqual(Object.keys(states).sort(), ['contest1', 'contest2', 'move', 'observe', 'observeSeated', 'yield'])
  for (const [name, state] of Object.entries(states)) {
    await openRun(state, 0, page)
    assert.equal(await phase(page), name.replace(/\d|Seated/, ''))
    assert.deepEqual(await badButtons(page), [], name)
    // 그 단계에서 쓸 수 없는 버튼은 두지 않는다. 옆 칸 상태와 알려 주기 안내만 납작한 표시로 남는다
    assert.equal(await page.locator('.pad button:disabled:not(.mv, .tell)').count(), 0, name)
    if (name === 'yield') assert.match(await page.locator('.slot.guest').innerText(), /어르신|임산부/)
  }
  // 역 이름과 환승 표시가 화면을 벗어나거나 겹치지 않는다
  const hudFits = async (state, name) => {
    await openRun(state, 0, page)
    assert.deepEqual(await page.evaluate(() => {
      const box = x => x.getBoundingClientRect(), marks = [...document.querySelectorAll('.hud b')]
      const out = [...document.querySelectorAll('.next, .meters p, .hud b')].filter(x => box(x).right > innerWidth || box(x).left < 0)
      const over = marks.filter((x, i) => marks.slice(0, i).some(y => box(x).left < box(y).right - 1 && box(y).left < box(x).right - 1 && box(x).top < box(y).bottom - 1 && box(y).top < box(x).bottom - 1))
      const next = document.querySelector('.next'), meters = document.querySelector('.meters')
      if (box(next).right > box(meters).left || next.scrollWidth > next.clientWidth + 1) out.push(next)
      return [...out, ...over].map(x => x.textContent)
    }), [], name)
  }
  for (let i = 0; i < 12; i++) await hudFits({ ...states.observe, station: i }, `역 ${i}`)
  // 표시는 역마다 같으므로, 다른 노선은 이름이 가장 긴 역만 본다
  for (const n of [1, 3, 4, 5, 6, 7, 8, 9]) {
    const other = JSON.parse(readFileSync(new URL(`../stages/line${n}_morning.json`, import.meta.url), 'utf8'))
    const long = other.stations.reduce((a, s, i) => i && s.name.length > other.stations[a].name.length ? i : a, 1)
    await hudFits({ ...states.observe, stage: other, station: long - 1 }, other.line)
  }
  return page
}
tests['노선마다 이름, 의자, 바닥, 하늘이 다른 객차가 있다'] = async () => {
  const themes = Object.values(JSON.parse(readFileSync(new URL('../lines.json', import.meta.url), 'utf8'))).filter(l => /^\d호선$/.test(l.name)).map(l => themeOf(l.name))
  assert.equal(themes.length, 9)
  for (const key of ['name', 'seat', 'floor', 'sky']) assert.equal(new Set(themes.map(t => String(t[key]))).size, 9, key)
  const page = await browser.newPage()
  page.errors = []
  page.on('pageerror', e => page.errors.push(e.message))
  await page.goto(base)
  await page.getByRole('button', { name: '눌러서 시작' }).click()
  await page.getByRole('button', { name: '연습 모드' }).click()
  for (const [i, { name }] of themes.entries()) {
    await page.getByRole('radio', { name: `${i + 1}호선` }).check()
    assert.equal(await page.locator('.view').innerText(), `${name} 객차`)
    assert.equal(await page.locator('.view canvas').count(), 1)
  }
  return page
}
tests['3D 객차가 그려진다'] = async () => {
  const page = await browser3d.newPage({ viewport: { width: 320, height: 568 } })
  page.errors = []
  page.on('pageerror', e => page.errors.push(e.message))
  await page.goto(`${base}?seed=small`)
  await page.getByRole('button', { name: '눌러서 시작' }).click()
  await page.getByRole('button', { name: '연습 모드' }).click()
  await page.getByRole('button', { name: '출발!' }).click()
  await page.locator('.car:not(.flat) canvas').waitFor()
  assert.deepEqual(await badButtons(page), [])
  return page
}
tests['인터넷이 끊겨도 새로고침하고 시작할 수 있다'] = async () => {
  const context = await browser.newContext()
  const page = await context.newPage()
  page.errors = []
  page.on('pageerror', e => page.errors.push(e.message))
  await page.goto(base)
  await page.evaluate(() => navigator.serviceWorker.ready)
  await context.setOffline(true)
  await page.reload()
  await page.getByRole('button', { name: '눌러서 시작' }).click()
  await page.getByRole('button', { name: '연습 모드' }).click()
  await page.getByRole('button', { name: '출발!' }).click()
  assert.equal(await phase(page), 'observe')
  assert.ok(await page.evaluate(() => document.fonts.check('16px Jua', '엉덩이')))
  return page
}

const results = await Promise.all(Object.entries(tests).map(async ([name, run]) => {
  try {
    const page = await run()
    assert.deepEqual(page.errors, [])
    return [name, null]
  } catch (e) { return [name, e] }
}))
for (const [name, error] of results) console.log(error ? '실패' : '통과', name, error?.stack ?? '')
await Promise.all([browser.close(), browser3d.close()])
await server.close()
process.exit(results.some(([, e]) => e) ? 1 : 0)
