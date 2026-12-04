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
const crowd = (start: number, dur: number, vol = 0.25) => {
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
  f.frequency.value = 900
  f.Q.value = 0.6
  const g = a.createGain()
  g.gain.setValueAtTime(0.001, t)
  g.gain.exponentialRampToValueAtTime(vol, t + 0.4)
  g.gain.exponentialRampToValueAtTime(0.001, t + dur)
  src.connect(f).connect(g).connect(a.destination)
  src.start(t)
}

const vibrate = (pattern: number | number[]) => {
  if (!muted) navigator.vibrate?.(pattern)
}

export const sounds = {
  whistle: () => {
    tone(2800, 0, 0.25, 'square', 0.06)
    tone(2800, 0.3, 0.6, 'square', 0.06)
    vibrate(80)
  },
  goal: () => {
    crowd(0, 2.5, 0.3)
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
  champion: () => {
    crowd(0, 3.5, 0.35)
    ;[523, 659, 784, 1047].forEach((f, i) => tone(f, 0.15 + i * 0.18, 0.5, 'triangle', 0.2))
    vibrate([150, 80, 150, 80, 300])
  },
}
