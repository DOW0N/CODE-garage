import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { playerView, type PlayerView } from '../game/radar.ts'
import { canTell, step } from '../game/step.ts'
import { phaseSeconds, stopAtSecond } from '../game/timing.ts'
import type { Config } from '../game/config.ts'
import type { Action, Row, State } from '../game/types.ts'
import { TARGET_SEAT, TELL_SEAT, tipFor, tipText, tutorialAllows } from '../game/tutorial.ts'
import { announceText, GUESTS, scanText, stationName } from '../game/words.ts'
import { Car, ROWS } from './Car.tsx'
import { Hud } from './Hud.tsx'
import { buzz } from './haptic.ts'
import { announce, hush, play } from './sound.ts'
import type { Saved } from './storage.ts'
import { useClock, useVisible } from './useClock.ts'

type Props = { initial: Saved; mission?: string; tutorial?: boolean; haptic: boolean; voice: boolean; onSave: (s: Saved) => void; onOver: (s: State) => void; onLeave: () => void }

const ARRIVAL_SEC = 1.2

export function Game({ initial, mission, tutorial = false, haptic, voice, onSave, onOver, onLeave }: Props) {
  const [state, setState] = useState(initial.state)
  const [selected, setSelected] = useState<number | null>(null)
  const [arriving, setArriving] = useState(initial.state.phase === 'over' || initial.state.station > 0 || initial.elapsed > 0)
  // 0보다 크면 쉬었다 돌아온 횟수. 도착 안내 대신 "준비!"를 보여 준다
  const [breaks, setBreaks] = useState(+(initial.state.phase !== 'over' && arriving))
  const [late, setLate] = useState(false)
  const [stopShown, setStopShown] = useState(false)
  const [leaving, setLeaving] = useState(false)
  const [taken, setTaken] = useState(false)
  const [message, setMessage] = useState('')
  /** 막 도착한 역에서 나온 알려 주기 결과 */
  const [told, setTold] = useState('')
  // 화면을 다시 그리기 전에 두 번 눌려도 최신 상태로 판정한다
  const latest = useRef(initial.state)

  const view = playerView(state)
  const { player } = view
  const phaseKey = `${state.station}:${state.phase}`
  const visible = useVisible()
  const ticking = visible && !arriving && state.phase !== 'over'
  const tip = tutorial ? tipFor(state, selected) : null
  // 튜토리얼은 앉을 때까지 시간이 멈춰 있다. 가만히 기다려야 하는 단계만 흐른다
  const timed = tip === null || tip === 'done' || tip === 'wait' && state.phase === 'move'
  const running = ticking && timed
  const from = phaseKey === `${initial.state.station}:${initial.state.phase}` ? initial.elapsed : 0
  const seconds = phaseSeconds(state)
  const stopAt = stopAtSecond(state)
  const takenAt = view.contest.find(c => c.takenAt !== null)?.takenAt ?? Infinity

  function act(a: Action): void {
    const before = latest.current
    if (tutorial && !tutorialAllows(before, selected, a)) return
    const next = step(before, a)
    if (next === before) return
    latest.current = next
    setState(next)
    const arrived = next.station !== before.station
    if (arrived || next.phase === 'over') setArriving(true)
    if (arrived || next.phase !== before.phase) {
      setStopShown(false); setLeaving(false); setTaken(false); setLate(false); setMessage('')
      if (arrived) { setSelected(null); setBreaks(0); setTold(tellNews(before, next)) }
    }
    if (next.phase === 'over') play(next.ending === 'arrived' ? 'finish' : 'tired')
    else if (arrived) play(next.player.pushed ? 'push' : 'arrive')
    if (arrived && next.player.tells.length < before.player.tells.length) play(next.player.tellScore.hits > before.player.tellScore.hits ? 'hit' : 'miss')
    if (a.type === 'tell' || next.player.excuses < before.player.excuses) play('tell')
    if (a.type === 'yield' && a.accept) play('yield')
    if (a.type === 'grab') {
      setStopShown(false)
      const lost = before.player.stamina - next.player.stamina
      if (lost > 0) setSelected(null) // 고른 승객의 단서가 안내를 가리지 않게
      play(lost > 0 ? 'miss' : 'grab')
      setMessage(lost > 0 ? `손잡이를 놓쳤어요. 체력 -${lost}` : '손잡이를 잘 잡았어요!')
    }
    if (a.type === 'sit' && next.player.seat !== null) buzz('sit', haptic)
    if (a.type === 'sit') play(next.player.seat === null ? 'miss' : 'sit')
    if (arrived && next.player.pushed) buzz('push', haptic)
    if (a.type === 'sit') setMessage(next.player.seat === null ? '이번 자리는 놓쳤어요' : '앉았어요! 야호!')
    if (a.type === 'yield' && a.accept) setMessage(`"고마워요!" 매너 +${next.config.manner.yield}`)
    onSave({ state: next, elapsed: !arrived && next.phase === before.phase ? elapsed() : 0 })
  }
  const endObserve = () => act({ type: 'endObserve', station: latest.current.station })

  const elapsed = useClock(phaseKey, seconds, {
    running, from,
    onEnd: () => {
      if (state.phase === 'observe') leave()
      else if (state.phase === 'move') act({ type: 'move', dir: 0, at: seconds })
      else if (state.phase === 'contest') act({ type: 'sit', presses: [] })
    },
  })
  useClock(`${phaseKey}:arrive:${breaks}`, ARRIVAL_SEC, {
    running: visible && arriving,
    onEnd: () => state.phase === 'over' ? onOver(state) : setArriving(false),
  })
  useClock(`${phaseKey}:stop`, stopAt ?? Infinity, { running, from, onEnd: () => setStopShown(true) })
  const grabTime = useClock(`${phaseKey}:grab`, state.config.grabSec, { running: ticking && stopShown, onEnd: () => grab(null) })
  useClock(`${phaseKey}:taken`, takenAt, { running, from, onEnd: () => setTaken(true) })

  useClock(`${phaseKey}:late`, state.phase === 'move' && player.backpackFront ? state.config.moveSec - state.config.backpackDelaySec : Infinity,
    { running, from, onEnd: () => setLate(true) })

  function grab(reaction: number | null) {
    act({ type: 'grab', reaction })
    if (leaving) endObserve()
  }
  /** 대응하지 않은 급정거가 있으면 먼저 겪고 넘어간다. */
  function leave() {
    if (stopAtSecond(latest.current) === null) return endObserve()
    setLeaving(true)
    setStopShown(true)
  }

  const strong = !arriving && state.phase === 'observe' && player.seat === null
    && view.seats.some(s => s.signal === 3 && s.kind !== 'priority' && Math.abs(s.slot - player.slot) <= 2)
  useEffect(() => { if (strong) { buzz('strong', haptic); play('strong') } }, [strong, state.station])
  useEffect(() => { if (stopShown) { buzz('stop', haptic); play('stop') } }, [stopShown])

  const announcing = voice && !arriving && state.phase === 'observe'
  useEffect(() => {
    if (announcing) announce(announceText(state.stage.stations[state.station + 1], view.event.delay))
  }, [announcing, state.station])
  useEffect(() => hush, [])

  useEffect(() => {
    if (!visible) { setArriving(true); setBreaks(n => n + 1) }
  }, [visible])
  // 뒤로 버튼으로 나갈 때도 저장한다. 화면이 닫힐 때는 다시 그릴 틈이 없으므로 바로 저장한다
  useEffect(() => {
    const keep = () => onSave({ state: latest.current, elapsed: elapsed() })
    document.addEventListener('visibilitychange', keep)
    window.addEventListener('pagehide', keep)
    return () => { keep(); document.removeEventListener('visibilitychange', keep); window.removeEventListener('pagehide', keep) }
  }, [elapsed, onSave])

  const seat = selected === null ? null : view.seats[selected]
  const passenger = seat && seat.who !== null && seat.who >= 0 ? seat : null
  const observing = state.phase === 'observe', tellable = passenger !== null && canTell(state, passenger.who!)
  return (
    <main className="game" data-phase={state.phase} data-station={state.station} data-ready={!arriving} data-tip={tip}>
      <Hud state={state} />
      <div className="ride">
        <Car line={state.stage.line} view={view} selected={selected} hint={tip === 'tap' ? TARGET_SEAT : tip === 'tell' && selected !== TELL_SEAT ? TELL_SEAT : null} onSelect={setSelected} moving={!arriving && (observing || state.phase === 'move')} jolt={stopShown} />
        <button className="rest" aria-label="쉬기" onClick={() => { onSave({ state: latest.current, elapsed: elapsed() }); onLeave() }}><i aria-hidden="true" /></button>
      </div>
      {arriving && <Arrival state={state} back={breaks > 0} told={told} />}
      <section className="talk" aria-live="polite">
        {seconds < Infinity && !arriving && timed &&
          <i key={phaseKey} className="timer" style={{ animationDuration: `${seconds}s`, animationDelay: `-${from}s`, animationPlayState: running ? 'running' : 'paused' }} />}
        {tip ? <TipTalk text={tipText(tip, state)} /> : <Talk mission={mission} state={state} view={view} seat={stopShown ? null : passenger} message={stopShown ? '끼이익! 급정거!' : message} />}
      </section>
      <section className="pad" inert={arriving} data-phase={state.phase}>
        {state.phase === 'yield' ? <YieldButtons view={view} manner={state.config.manner} act={act} /> : <>
          <div className="acts">
            {!observing ? <p className="note">{state.phase === 'contest' ? `${view.contest.map(c => `${ROWS[c.row]} ${player.slot}번`).join(', ')} 자리가 비었어요` : '그냥 있으면 이 자리에 서 있어요'}</p>
              : passenger ? <>
                <button className="scan" disabled={passenger.scan !== null || player.scansLeft === 0}
                  onClick={() => act({ type: 'scan', who: passenger.who! })}>스캔 {player.scansLeft}</button>
                {player.seat === null && <button className="claiming"
                  onClick={() => act({ type: 'claim', who: player.claim === passenger.who ? null : passenger.who })}>
                  {player.claim === passenger.who ? '찜 풀기' : '찜하기'}</button>}
              </> : <p className="note">승객을 누르면 {player.seat === null ? '스캔하고 찜할' : '스캔할'} 수 있어요</p>}
            {observing && <button className="leave" disabled={leaving} onClick={leave}>{player.seat === null ? '바로 이동' : '다음 역으로'}</button>}
          </div>
          {player.seat === null && state.phase !== 'contest' && <MoveButtons view={view} slotCap={state.config.slotCap} late={late} act={dir => act({ type: 'move', dir, at: elapsed() })} />}
          {view.canSitPriority
            ? <div className="sits"><button onClick={() => act({ type: 'sitPriority' })}>노약자석에 앉기<small>매너 {state.config.manner.priority}, 점수 없음</small></button></div>
            : player.seat !== null
            ? <div className="sits"><button className="sit tell" disabled={!tellable} onClick={() => act({ type: 'tell', who: passenger!.who! })}>
                {tellable ? '알려 주기!' : player.tells.some(t => t.since === state.station) ? '알려 줬어요' : view.seats[player.seat].kind === 'priority' ? '노약자석에서는 알려 줄 수 없어요' : `${passenger ? '다른' : '일어날'} 승객을 골라 주세요`}</button></div>
            : <SitButtons view={view} taken={taken} manner={state.config.manner} act={row => {
            const at = elapsed(), target = view.contest.find(c => c.row === row)!
            if (target.takenAt === null || at <= target.takenAt) act({ type: 'sit', presses: [{ row, at }] })
          }} />}
        </>}
        {stopShown && <Quick className="grab" onPress={() => grab(grabTime())}>손잡이 잡기!</Quick>}
      </section>
    </main>
  )
}

/** 누르자마자 사라지는 버튼이라, 손가락을 뗄 때 생기는 click이 아래에 있던 버튼으로 간다. 그 한 번을 버린다. */
function swallowClick() {
  const stop = (e: Event) => { if (e.type === 'click') { e.preventDefault(); e.stopPropagation() } done() }
  const events = ['click', 'pointerdown', 'keydown']
  const done = () => events.forEach(x => window.removeEventListener(x, stop, true))
  // 지금 처리 중인 pointerdown은 이미 window를 지났다
  events.forEach(x => window.addEventListener(x, stop, true))
}

/** 누르는 순간 반응하는 버튼. 키보드 입력은 click으로 들어온다. */
function Quick({ onPress, className, disabled, children }: { onPress: () => void; className: string; disabled?: boolean; children: ReactNode }) {
  const press = (e: PointerEvent) => {
    if (e.pointerType === 'touch') swallowClick()
    onPress()
  }
  return <button className={className} disabled={disabled} onPointerDown={press} onClick={e => { if (e.detail === 0) onPress() }}>{children}</button>
}

function tellNews(before: State, next: State): string {
  const was = before.player.tellScore, { hits, streak, points } = next.player.tellScore
  if (hits > was.hits) return `맞혔어요! +${points - was.points}${streak > 1 ? ` (${streak}번 연속)` : ''}`
  return next.player.tells.length < before.player.tells.length ? '이번엔 빗나갔어요' : ''
}

function Arrival({ state, back, told }: { state: State; back: boolean; told: string }) {
  const { name, transfer } = state.stage.stations[state.station]
  if (state.ending === 'exhausted') return <div className="arrival" role="status"><strong>털썩…</strong><p>체력이 다했어요</p></div>
  if (back && state.phase !== 'over') return <div className="arrival" role="status"><strong>준비!</strong><p>이어서 갈게요</p></div>
  const off = state.history.filter(h => h.station === state.station).length
  return (
    <div className="arrival" role="status">
      <strong>{name}</strong>
      {transfer && <p>{transfer} 환승역</p>}
      <p>{state.phase === 'over' ? '도착했어요!' : off ? `좌석에서 ${off}명이 내렸어요` : '좌석에서 내린 사람이 없어요'}</p>
      {told && <p className="told">{told}</p>}
      {state.player.pushed && <p className="pushed">으악, 밀렸다!</p>}
    </div>
  )
}

const TipTalk = ({ text }: { text: [string, string] }) => <><p><b>{text[0]}</b></p><p>{text[1]}</p></>

function Talk({ mission, state, view, seat, message }: { mission?: string; state: State; view: PlayerView; seat: PlayerView['seats'][number] | null; message: string }) {
  if (state.phase === 'yield') return <p><b>{GUESTS[view.visitor!.guest!]}</b>이 앞에 섰어요. 자리를 양보할까요?</p>
  if (state.phase === 'contest') return <><p><b>자리가 났어요!</b></p><p className="loud">앉기를 빨리 누르세요!</p></>
  if (state.phase === 'move') return <><p><b>곧 정차합니다</b></p><p>{view.crowd < 3 ? '안쪽이나 바깥쪽으로 한 칸 옮길 수 있어요' : view.player.excuses ? '매우 혼잡해요. "잠시만요" 하고 지나가요' : '매우 혼잡해서 움직일 수 없어요'}</p>
    <p className="goal">잠시만요 {view.player.excuses}번 남음</p></>
  const station = state.stage.stations[view.arriving]
  const news = view.event.delay ? `열차가 잠시 멈췄어요. 관찰 시간 +${state.config.delaySec}초`
    : view.event.notice && station ? `안내 방송: 다음 역은 ${stationName(station.name)}입니다` : ''
  if (seat) {
    return <>
      <p><b>{ROWS[seat.row]} {seat.slot}번</b> {seat.cues.join(', ')}</p>
      {seat.scan ? <p className="scan">{scanText(seat.scan, state.stage)}</p> : <p className={seat.signal === 3 ? 'loud' : ''}>{seat.doing}</p>}
    </>
  }
  const { seat: mine, tells } = view.player
  const [title, hint] = mine === null ? ['누가 곧 일어날까요?', '소지품과 역 그림을 맞혀 보세요']
    : view.seats[mine].kind === 'priority' ? ['앉아서 가는 중이에요', '여기는 필요한 분의 자리예요']
    : tells.some(t => t.since === state.station) ? ['서 있는 분에게 알려 줬어요', '여섯 역 안에 일어나면 맞힌 거예요']
    : ['누가 일어날지 알려 주세요', '말풍선보다 먼저 맞히면 점수가 커요']
  return <>
    <p><b>{message || title}</b></p>
    <p>{news || hint}</p>
    {mission && <p className="goal">미션: {mission}</p>}
  </>
}

function MoveButtons({ view, slotCap, late, act }: { view: PlayerView; slotCap: number; late: boolean; act: (dir: -1 | 1) => void }) {
  return <>{([-1, 1] as const).map(dir => {
    const count = view.slotCounts[view.player.slot + dir]
    const edge = view.player.slot + dir < 1 || count === undefined
    const full = !edge && count >= slotCap, stuck = !edge && (full || view.crowd === 3)
    // 움직일 때가 아니면 남은 횟수로 미리 알려 주지 않고 막힌 것만 보여 준다
    const excuse = stuck && !late && view.phase === 'move' && view.player.excuses > 0
    if (edge && view.canSitPriority) return null // 그 자리에 노약자석 버튼이 온다
    return (
      <button key={dir} className={dir < 0 ? 'mv left' : 'mv right'} disabled={view.phase !== 'move' || late || edge || stuck && !excuse}
        onClick={() => act(dir)} aria-label={`${dir < 0 ? '안쪽' : '바깥쪽'}으로 이동${excuse ? ', 잠시만요 쓰기' : ''}`}>
        <span aria-hidden="true">{dir < 0 ? '▲' : '▼'}</span>
        <small>{edge ? '끝 칸' : excuse ? '잠시만요' : full ? '꽉 참' : stuck ? '붐벼요' : late ? '늦었어요' : view.phase === 'move' ? `${dir < 0 ? '안쪽' : '바깥쪽'}으로` : '갈 수 있어요'}</small>
      </button>
    )
  })}</>
}

function SitButtons({ view, taken, manner, act }: { view: PlayerView; taken: boolean; manner: Config['manner']; act: (row: Row) => void }) {
  return (
    <div className="sits">
      {view.contest.map(c => {
        const lost = taken && c.takenAt !== null
        const care = view.seats.some(s => s.slot === view.player.slot && s.row === c.row && s.kind === 'pregnant')
        return (
          <Quick key={c.row} className="sit" disabled={lost} onPress={() => act(c.row)}>
            {lost ? '한발 늦었어요' : `${view.contest.length > 1 ? `${ROWS[c.row]} ` : ''}앉기!`}
            {care && !lost && <small>임산부 배려석 (매너 {manner.pregnant})</small>}
          </Quick>
        )
      })}
    </div>
  )
}

function YieldButtons({ view, manner, act }: { view: PlayerView; manner: Config['manner']; act: (a: Action) => void }) {
  const care = view.visitor?.guest === 'pregnant' && view.seats[view.player.seat!].kind === 'pregnant'
  return (
    <div className="yield">
      <button onClick={() => act({ type: 'yield', accept: true })}>양보하기<small>매너 +{manner.yield}</small></button>
      <button onClick={() => act({ type: 'yield', accept: false })}>계속 앉아 있기{care && <small>매너 {manner.pregnantRefuse}</small>}</button>
    </div>
  )
}
