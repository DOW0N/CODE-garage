// 효과음과 진동. 소리 파일 없이 브라우저 오디오로 직접 만든다. 🔇 끄기는 이 휴대폰에만 기억한다.
let ctx: AudioContext | null = null
let muted = (() => {
  try {
    return localStorage.getItem('iwc-muted') === '1'
  } catch {
    return false
  }
})()

export const isMuted = () => muted
export const setMuted = (m: boolean) => {
  muted = m
  try {
    localStorage.setItem('iwc-muted', m ? '1' : '0')
  } catch {
    // 저장이 막힌 브라우저에서는 이번 화면에만 적용
  }
}

const audio = () => {
  if (muted) return null
  try {
    ctx ??= new AudioContext()
    if (ctx.state === 'suspended') void ctx.resume()
    return ctx
  } catch {
    return null
  }
}

const tone = (freq: number, start: number, dur: number, type: OscillatorType = 'sine', vol = 0.2, slideTo?: number) => {
  const a = audio()
  if (!a) return
  const t = a.currentTime + start
  const o = a.createOscillator()
  const g = a.createGain()
  o.type = type
  o.frequency.setValueAtTime(freq, t)
  if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, t + dur)
  g.gain.setValueAtTime(vol, t)
  g.gain.exponentialRampToValueAtTime(0.001, t + dur)
  o.connect(g).connect(a.destination)
  o.start(t)
  o.stop(t + dur)
}

// 관중 함성: 거르는 잡음
const crowd = (start: number, dur: number, vol = 0.25, freq = 900) => {
  const a = audio()
  if (!a) return
  const t = a.currentTime + start
  const buf = a.createBuffer(1, a.sampleRate * dur, a.sampleRate)
  const d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1
  const src = a.createBufferSource()
  src.buffer = buf
  const f = a.createBiquadFilter()
  f.type = 'bandpass'
  f.frequency.value = freq
  f.Q.value = 0.6
  const g = a.createGain()
  g.gain.setValueAtTime(0.001, t)
  g.gain.exponentialRampToValueAtTime(vol, t + 0.4)
  g.gain.exponentialRampToValueAtTime(0.001, t + dur)
  src.connect(f).connect(g).connect(a.destination)
  src.start(t)
}

// 짧은 잡음 (박수·스네어)
const noise = (start: number, dur: number, vol: number) => {
  const a = audio()
  if (!a) return
  const t = a.currentTime + start
  const buf = a.createBuffer(1, Math.ceil(a.sampleRate * dur), a.sampleRate)
  const d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1
  const src = a.createBufferSource()
  src.buffer = buf
  const f = a.createBiquadFilter()
  f.type = 'highpass'
  f.frequency.value = 1500
  const g = a.createGain()
  g.gain.setValueAtTime(vol, t)
  g.gain.exponentialRampToValueAtTime(0.001, t + dur)
  src.connect(f).connect(g).connect(a.destination)
  src.start(t)
}

// 거른 잡음: 주파수가 from → to 로 움직인다 (폭죽 슈웅·펑)
const swish = (start: number, dur: number, vol: number, from: number, to: number) => {
  const a = audio()
  if (!a) return
  const t = a.currentTime + start
  const buf = a.createBuffer(1, Math.ceil(a.sampleRate * dur), a.sampleRate)
  const d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1
  const src = a.createBufferSource()
  src.buffer = buf
  const f = a.createBiquadFilter()
  f.type = 'bandpass'
  f.Q.value = 1.2
  f.frequency.setValueAtTime(from, t)
  f.frequency.exponentialRampToValueAtTime(to, t + dur)
  const g = a.createGain()
  g.gain.setValueAtTime(0.001, t)
  g.gain.exponentialRampToValueAtTime(vol, t + Math.min(0.03, dur / 3))
  g.gain.exponentialRampToValueAtTime(0.001, t + dur)
  src.connect(f).connect(g).connect(a.destination)
  src.start(t)
}

const vibrate = (pattern: number | number[]) => {
  if (!muted) navigator.vibrate?.(pattern)
}

// 관중 환호성: 낮은 함성 + 높은 "와아" 두 겹이 천천히 커졌다 잦아든다
const cheer = (dur = 5.5) => {
  crowd(0, dur, 0.35, 700)
  crowd(0.2, dur - 0.5, 0.18, 1900)
}

export const sounds = {
  // 폭죽: 슈웅 올라가서 → 부드럽게 펑 → 반짝반짝 흩어지는 소리 (거친 잡음 대신 거른 소리)
  firework: () => {
    swish(0, 0.45, 0.05, 400, 2500) // 슈웅
    swish(0.45, 0.6, 0.22, 900, 150) // 펑 (낮게 퍼지는 소리)
    tone(110, 0.45, 0.4, 'sine', 0.12, 55)
    for (let i = 0; i < 7; i++) tone(2600 + Math.random() * 2200, 0.6 + i * 0.07 + Math.random() * 0.05, 0.12, 'sine', 0.025)
  },
  whistle: () => {
    tone(2800, 0, 0.25, 'square', 0.06)
    tone(2800, 0.3, 0.6, 'square', 0.06)
    vibrate(80)
  },
  goal: () => {
    cheer()
    tone(523, 0.1, 0.25, 'triangle', 0.2)
    tone(659, 0.3, 0.25, 'triangle', 0.2)
    tone(784, 0.5, 0.5, 'triangle', 0.22)
    vibrate([120, 60, 200])
  },
  chip: () => {
    tone(1800, 0, 0.08, 'triangle', 0.15)
    tone(2400, 0.06, 0.1, 'triangle', 0.12)
  },
  // 카드 구매: B 도장 쾅 / A + 반짝 소리 / S 팡파르 + 쿵
  card: (grade: 'S' | 'A' | 'B' = 'B') => {
    tone(300, 0, 0.12, 'sawtooth', 0.05, 120)
    if (grade === 'B') {
      tone(180, 0.15, 0.12, 'square', 0.12) // 도장 쾅
      vibrate(40)
    } else if (grade === 'A') {
      ;[1568, 2093].forEach((f, i) => tone(f, 0.12 + i * 0.08, 0.25, 'triangle', 0.12))
      tone(180, 0.55, 0.12, 'square', 0.12)
      vibrate([40, 40, 40])
    } else {
      tone(90, 0, 0.6, 'sine', 0.3, 50) // 쿵
      ;[523, 659, 784, 1047, 1319].forEach((f, i) => tone(f, 0.2 + i * 0.12, 0.45, 'triangle', 0.18))
      tone(180, 1.1, 0.15, 'square', 0.15) // 도장 쾅
      vibrate([80, 60, 80, 60, 250])
    }
  },
  // 채팅 도착: 짧은 띠링
  message: () => {
    tone(1319, 0, 0.12, 'sine', 0.12)
    tone(1760, 0.1, 0.18, 'sine', 0.1)
    vibrate(30)
  },
  // 배팅 마감 30초 전: 삐-삐 + 진동
  alarm: () => {
    tone(1046, 0, 0.12, 'square', 0.08)
    tone(1046, 0.18, 0.12, 'square', 0.08)
    tone(1318, 0.36, 0.2, 'square', 0.08)
    vibrate([100, 60, 100, 60, 200])
  },
  champion: () => {
    cheer(7)
    ;[523, 659, 784, 1047].forEach((f, i) => tone(f, 0.15 + i * 0.18, 0.5, 'triangle', 0.2))
    vibrate([150, 80, 150, 80, 300])
  },
}

// 배경음악: 파일 없이 16분음표 단위로 직접 연주한다. 'tense' 배팅 시간(긴장), 'fun' 그 밖(신나는 응원), null 끄기
type Music = 'tense' | 'fun' | null
const hz = (n: number) => 440 * 2 ** ((n - 69) / 12)
let music: Music = null
let step = 0
let next = 0
let timer: number | undefined
let paused = false // 골 연출 동안 배경음악 멈춤
export const pauseMusic = (p: boolean) => {
  paused = p
}

const playStep = (kind: 'tense' | 'fun', i: number, at: number) => {
  if (kind === 'tense') {
    // 100bpm, 2마디: 낮은 베이스가 계속 두근대고, 심장 박동 킥, 시계 초침 같은 틱
    const s = i % 32
    if (s % 2 === 0) tone(hz(s >= 28 ? 46 : 45), at, 0.14, 'sawtooth', 0.05)
    if (s % 16 === 0 || s % 16 === 3) tone(70, at, 0.18, 'sine', 0.3, 40)
    if (s % 4 === 2) tone(5000, at, 0.03, 'square', 0.012)
    if (s === 0) tone(hz(64), at, 2.3, 'triangle', 0.035)
    if (s === 16) tone(hz(65), at, 2.3, 'triangle', 0.035)
  } else {
    // 125bpm, 2마디: 쿵·짝 응원 비트 + 통통 튀는 베이스 + 밝은 멜로디
    const s = i % 32
    if (s % 8 === 0) tone(120, at, 0.15, 'sine', 0.3, 50)
    if (s % 8 === 4) noise(at, 0.08, 0.08)
    const bass: Record<number, number> = { 0: 48, 3: 48, 6: 55, 8: 48, 11: 48, 14: 55, 16: 53, 19: 53, 22: 60, 24: 55, 27: 55, 30: 59 }
    if (bass[s]) tone(hz(bass[s]), at, 0.18, 'triangle', 0.12)
    const lead: Record<number, number> = { 0: 72, 2: 76, 4: 79, 7: 76, 8: 81, 10: 79, 12: 76, 14: 74, 16: 72, 18: 74, 20: 76, 22: 79, 24: 76, 26: 74, 28: 72 }
    if (lead[s]) tone(hz(lead[s]), at, s === 28 ? 0.45 : 0.16, 'square', 0.035)
  }
}

const tick = () => {
  if (!music || paused || document.hidden) return
  const a = audio() // 소리를 끈 동안은 null, 다시 켜면 이어서 연주
  if (!a || a.state !== 'running') return
  const len = music === 'tense' ? 0.15 : 0.12 // 16분음표 길이(초)
  if (next < a.currentTime) next = a.currentTime + 0.05 // 화면을 다녀오면 밀린 음은 건너뛴다
  while (next < a.currentTime + 0.25) {
    playStep(music, step++, next - a.currentTime)
    next += len
  }
}

export const setMusic = (kind: Music) => {
  if (kind === music) return
  music = kind
  step = 0
  next = 0
  if (kind) {
    timer ??= window.setInterval(tick, 100)
  } else if (timer !== undefined) {
    clearInterval(timer)
    timer = undefined
  }
}

// iOS·크롬은 화면을 한 번 눌러야 소리를 낼 수 있다: 첫 터치 때 오디오를 깨운다
if (typeof window !== 'undefined') window.addEventListener('pointerdown', () => void audio(), { passive: true })
