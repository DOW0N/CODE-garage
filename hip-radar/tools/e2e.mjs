// 실제 브라우저로 한 판을 해 본다. 사용법: npm run build && npm run e2e
import { createRequire } from 'node:module'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { preview } from 'vite'
import { createRun } from '../src/game/create.ts'
import { playerView } from '../src/game/radar.ts'
import { step } from '../src/game/step.ts'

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

async function open(seed, setup = () => {}, start = true) {
  const page = await browser.newPage({ viewport: { width: 360, height: 740 } })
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
  await page.getByRole('button', { name: '출발!' }).click()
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
    await press(/위쪽 5번/); await tip('scan')
    await press('찜하기'); await tip('scan')
    await press(/^스캔/); await tip('claim')
    await press('찜하기'); await tip('move')
    await press('바로 이동'); await press('오른쪽으로 이동'); await tip('wait')
    await press('바로 이동'); await page.clock.runFor(3100); await tip('sit')
    await page.clock.runFor(20000); await tip('sit')
    await press('앉기!'); await tip('done')
    for (let i = 0; i < 12; i++) await page.clock.runFor(500)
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
        const button = page.getByRole('button', { name: dir < 0 ? '왼쪽으로 이동' : '오른쪽으로 이동' })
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
    await page.clock.runFor(400)
    assert.equal(await phase(page), 'contest')
    await page.clock.runFor(700)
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

/** 잘렸거나 44px보다 작은 버튼 */
const badButtons = page => page.evaluate(() => [...document.querySelectorAll('button')].filter(b => b.offsetParent).flatMap(b => {
  const r = b.getBoundingClientRect()
  return r.width < 43.9 || r.height < 43.9 || r.left < -.5 || r.right > innerWidth + .5 || r.bottom > innerHeight + .5 || b.scrollWidth > b.clientWidth + 1 && !b.matches('.seat')
    ? [b.textContent || b.ariaLabel] : []
}))
tests['폭 320px, 글자 130%에서도 모든 단계의 버튼이 보인다'] = async () => {
  const page = await open('small', () => { localStorage['hip-radar:settings'] = '{"textScale":1.3}' }, false)
  await page.setViewportSize({ width: 320, height: 568 })
  assert.deepEqual(await badButtons(page), [])
  // 단계마다 저장된 판을 만들어 이어하기로 연다
  const states = {}
  for (let i = 0; i < 300 && Object.keys(states).length < 5; i++) {
    let s = createRun(`p${i}`, stage)
    while (s.phase !== 'over') {
      const view = playerView(s)
      states[s.phase === 'contest' ? `contest${view.contest.length}` : s.phase] ??= s
      s = step(s, { observe: { type: 'endObserve', station: s.station }, move: { type: 'move', dir: 0, at: 3 }, yield: { type: 'yield', accept: false }, contest: { type: 'sit', presses: [{ row: view.contest[0]?.row, at: 0 }] } }[s.phase])
    }
  }
  assert.deepEqual(Object.keys(states).sort(), ['contest1', 'contest2', 'move', 'observe', 'yield'])
  for (const [name, state] of Object.entries(states)) {
    await page.evaluate(run => { localStorage['hip-radar:run'] = run }, JSON.stringify({ mode: { kind: 'practice' }, saved: { state, elapsed: 0 } }))
    await page.reload()
    await page.getByRole('button', { name: /이어하기/ }).click()
    assert.equal(await phase(page), name.replace(/\d/, ''))
    assert.deepEqual(await badButtons(page), [], name)
  }
  return page
}
tests['3D 객차가 그려진다'] = async () => {
  const page = await browser3d.newPage({ viewport: { width: 320, height: 568 } })
  page.errors = []
  page.on('pageerror', e => page.errors.push(e.message))
  await page.goto(`${base}?seed=small`)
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
