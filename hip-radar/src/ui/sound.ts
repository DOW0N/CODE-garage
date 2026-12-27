// 소리는 모두 코드로 만든다. 파일이 없어 오프라인에서도 그대로 나온다.

const BEAT = 60 / 100, VOLUME = .7

/** 한 마디에 여덟 칸. 숫자는 MIDI 음 높이, 0은 쉼 */
const MELODY = [
  [76, 0, 79, 0, 76, 74, 72, 0], [71, 0, 74, 0, 79, 0, 0, 0], [69, 0, 72, 0, 77, 76, 74, 72], [74, 0, 0, 71, 67, 0, 0, 0],
  [76, 0, 79, 0, 84, 83, 79, 0], [81, 0, 76, 0, 72, 0, 0, 0], [74, 0, 77, 0, 81, 79, 77, 76], [74, 0, 79, 0, 0, 0, 0, 0],
  [81, 0, 81, 79, 77, 0, 72, 0], [79, 0, 79, 77, 74, 0, 71, 0], [76, 0, 79, 0, 83, 0, 79, 0], [81, 0, 0, 79, 76, 0, 0, 0],
  [77, 0, 76, 74, 77, 0, 81, 0], [79, 0, 77, 76, 74, 0, 71, 0], [72, 0, 76, 0, 79, 0, 76, 0], [72, 0, 0, 0, 0, 0, 0, 0],
]
/** 마디마다 으뜸음과 화음 */
const C = [48, 60, 64, 67], EM = [52, 59, 64, 67], F = [53, 60, 65, 69], G = [55, 59, 62, 67], AM = [57, 60, 64, 69], DM = [50, 62, 65, 69]
const CHORDS = [C, EM, F, G, C, AM, DM, G, F, G, EM, AM, DM, G, C, G]
const LENGTH = MELODY.length * 4 * BEAT, TAIL = 2

function pluck(c: BaseAudioContext, to: AudioNode, note: number, at: number, loud: number, long: number, type: OscillatorType = 'sine') {
  const hz = 440 * 2 ** ((note - 69) / 12)
  // 기본음에 짧은 배음을 얹으면 실로폰처럼 들린다
  for (const [times, share, fade] of [[1, 1, long], [4, .22, long / 5]]) {
    const o = c.createOscillator(), g = c.createGain()
    o.type = type
    o.frequency.value = hz * times
    g.gain.setValueAtTime(0, at)
    g.gain.linearRampToValueAtTime(loud * share, at + .006)
    g.gain.exponentialRampToValueAtTime(.0001, at + fade)
    o.connect(g).connect(to)
    o.start(at); o.stop(at + fade)
  }
}

/** 배경음악 한 바퀴(약 38초)를 미리 그려 두고 되풀이한다. 재생 중에는 계산이 거의 없다. */
async function compose(): Promise<AudioBuffer> {
  const rate = 22050, c = new OfflineAudioContext(1, Math.ceil((LENGTH + TAIL) * rate), rate)
  MELODY.forEach((bar, i) => {
    const start = i * 4 * BEAT, [bass, ...chord] = CHORDS[i]
    // 뒤 칸을 조금 늦춰 통통 튀게 한다
    bar.forEach((note, n) => { if (note) pluck(c, c.destination, note, start + (n + (n % 2 ? .16 : 0)) * BEAT / 2, .3, .9) })
    for (const beat of [0, 2]) pluck(c, c.destination, bass - (beat && bass > 50 ? 5 : 0), start + beat * BEAT, .28, .7, 'triangle')
    for (const beat of [1, 3]) for (const note of chord) pluck(c, c.destination, note, start + beat * BEAT, .08, .4)
    // 덜컹덜컹: 두 마디마다 바퀴 소리
    if (i % 2 === 0) for (const t of [0, .13]) pluck(c, c.destination, 36, start + 3.5 * BEAT + t, .16, .09, 'triangle')
  })
  const drawn = (await c.startRendering()).getChannelData(0), size = Math.round(LENGTH * rate)
  // 끝에 남은 울림을 처음에 겹쳐 이음매가 들리지 않게 한다
  for (let i = size; i < drawn.length; i++) drawn[i - size] += drawn[i]
  const loop = c.createBuffer(1, size, rate)
  loop.copyToChannel(drawn.subarray(0, size), 0)
  return loop
}

let audio: { ctx: AudioContext; volume: GainNode; duck: GainNode } | undefined
let looping = false, effectsOn = false
let speaking: ReturnType<typeof setTimeout>

type Sounds = { music: boolean; voice: boolean; effects: boolean }

/** 소리를 켜 두었는데 아직 화면을 누르지 않아 막혀 있는가 */
export const locked = ({ music, effects }: Sounds): boolean => !audio && (music || effects) && Boolean(window.AudioContext)

/** 설정과 화면 상태에 소리를 맞춘다. 브라우저는 화면을 누른 뒤에만(tapped) 소리를 허락한다. */
export function tune({ music, voice, effects }: Sounds, active: boolean, tapped = false): void {
  const on = active && (music || voice || effects)
  effectsOn = on && effects
  if (!on || !voice) hush()
  if (!audio) {
    if (!on || !tapped || !window.AudioContext) return
    const ctx = new AudioContext(), volume = ctx.createGain(), duck = ctx.createGain()
    volume.connect(duck).connect(ctx.destination)
    audio = { ctx, volume, duck }
    window.speechSynthesis?.getVoices() // 음성 목록은 처음 물어본 뒤에 채워진다
  }
  const { ctx, volume } = audio
  volume.gain.value = music ? VOLUME : 0
  // 소리를 못 내도 게임은 계속된다
  void (on ? ctx.resume() : ctx.suspend()).catch(() => {})
  if (music && !looping) {
    looping = true
    compose().then(buffer => {
      const source = ctx.createBufferSource()
      Object.assign(source, { buffer, loop: true })
      source.connect(volume)
      source.start()
    }).catch(() => { looping = false })
  }
}

/** 딩동댕 뒤에 휴대폰의 한국어 음성으로 읽는다. 한국어 음성이 없으면 알림음만 난다. */
export function announce(text: string): void {
  if (!audio) return
  hush()
  const { ctx, duck } = audio, now = ctx.currentTime
  ;[76, 81, 85].forEach((note, i) => pluck(ctx, ctx.destination, note, now + .05 + i * .22, .2, 1))
  // 방송하는 동안 음악을 줄인다. 말이 끝났다는 신호는 기기마다 믿기 어려워 시간으로 되돌린다
  duck.gain.setTargetAtTime(.3, now, .1)
  duck.gain.setTargetAtTime(1, now + 7, .5)
  speaking = setTimeout(() => {
    const speech = window.speechSynthesis
    if (!speech) return
    const voices = speech.getVoices(), voice = voices.find(v => /^ko/i.test(v.lang))
    if (voices.length && !voice) return
    speech.speak(Object.assign(new SpeechSynthesisUtterance(text), { lang: 'ko-KR', voice: voice ?? null, rate: 1.05, pitch: 1.1 }))
  }, 850)
}

export function hush(): void {
  clearTimeout(speaking)
  window.speechSynthesis?.cancel()
  audio?.duck.gain.cancelScheduledValues(0).setTargetAtTime(1, audio.ctx.currentTime, .2)
}

/** 높낮이가 미끄러지는 소리 */
function slide(from: number, to: number, long: number, loud: number, type: OscillatorType, wait = 0) {
  const { ctx } = audio!, at = ctx.currentTime + wait, o = ctx.createOscillator(), g = ctx.createGain()
  o.type = type
  o.frequency.setValueAtTime(from, at)
  o.frequency.exponentialRampToValueAtTime(to, at + long)
  g.gain.setValueAtTime(0, at)
  g.gain.linearRampToValueAtTime(loud, at + .012)
  g.gain.exponentialRampToValueAtTime(.0001, at + long)
  o.connect(g).connect(ctx.destination)
  o.start(at); o.stop(at + long)
}

/** 문이 열리는 바람 소리 */
function hiss(long: number, loud: number) {
  const { ctx } = audio!, at = ctx.currentTime, noise = ctx.createBuffer(1, ctx.sampleRate * long, ctx.sampleRate), data = noise.getChannelData(0)
  for (let i = 0; i < data.length; i++) data[i] = (Math.sin(i * 12.9898) * 43758.5453) % 1
  const source = ctx.createBufferSource(), filter = ctx.createBiquadFilter(), g = ctx.createGain()
  source.buffer = noise
  filter.type = 'bandpass'; filter.frequency.value = 2600; filter.Q.value = .7
  g.gain.setValueAtTime(loud, at)
  g.gain.exponentialRampToValueAtTime(.0001, at + long)
  source.connect(filter).connect(g).connect(ctx.destination)
  source.start(at)
}

function notes(list: number[], gap: number, loud = .2, long = .5) {
  list.forEach((note, i) => note && pluck(audio!.ctx, audio!.ctx.destination, note, audio!.ctx.currentTime + .01 + i * gap, loud, long))
}

const EFFECTS = {
  tap: () => slide(620, 880, .06, .1, 'sine'),
  start: () => notes([67, 72, 76, 79, 84], .08),
  arrive: () => { hiss(.45, .12); slide(150, 90, .16, .2, 'sine', .3) },
  /** 들썩! */
  strong: () => { slide(330, 620, .1, .2, 'triangle'); slide(420, 800, .12, .2, 'triangle', .14) },
  /** 뽀잉, 하고 앉는다 */
  sit: () => { slide(170, 520, .16, .3, 'triangle'); slide(520, 300, .2, .22, 'triangle', .16); notes([0, 0, 0, 79, 84], .09) },
  miss: () => { slide(420, 300, .16, .2, 'triangle'); slide(300, 170, .3, .2, 'triangle', .17) },
  tell: () => notes([79, 86], .09, .15),
  hit: () => notes([76, 79, 84, 88], .07),
  push: () => { slide(190, 60, .22, .35, 'triangle'); slide(300, 520, .1, .1, 'sine', .1) },
  stop: () => { slide(1500, 850, .5, .09, 'sawtooth'); slide(1130, 640, .5, .09, 'sawtooth') },
  grab: () => slide(260, 420, .09, .25, 'triangle'),
  yield: () => notes([72, 76, 79], .12, .18, .9),
  finish: () => notes([72, 72, 72, 77, 81, 84], .12, .22, .8),
  tired: () => notes([67, 65, 63, 60], .2, .2, .7),
}

export function play(kind: keyof typeof EFFECTS): void {
  if (audio && effectsOn) EFFECTS[kind]()
}
