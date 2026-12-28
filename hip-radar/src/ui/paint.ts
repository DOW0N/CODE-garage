import * as THREE from 'three'
import type { Theme } from './themes.ts'
export const INK = '#4a3428'
let n = 7
export const rnd = () => (n = (n * 16807) % 2147483647) / 2147483647
export function canvas(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void, repeat = false) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  draw(c.getContext('2d')!)
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping
  return t
}
/** 붓 자국이 남은 물감 느낌 */
export function daub(g: CanvasRenderingContext2D, w: number, h: number, colors: string[], count: number, size: number, a = .18) {
  for (let i = 0; i < count; i++) {
    g.globalAlpha = a * rnd(); g.fillStyle = colors[i % colors.length]
    g.beginPath(); g.ellipse(rnd() * w, rnd() * h, size * (.5 + rnd()), size * .35 * (.5 + rnd()), rnd() * 3, 0, 7); g.fill()
  }
  g.globalAlpha = 1
}
function cloud(g: CanvasRenderingContext2D, x: number, y: number, s: number) {
  const puffs = Array.from({ length: 26 }, () => { const a = rnd() * 2 - 1; return [x + a * s * 1.5, y - (1 - a * a) * s * (.3 + rnd() * .9), s * (.24 + rnd() * .26)] })
  for (const [dx, dy, color] of [[0, 9, '#9fc4de'], [0, 3, '#dcecf3'], [-3, -3, '#fffdf4']] as [number, number, string][]) {
    g.fillStyle = color
    for (const [px, py, r] of puffs) { g.beginPath(); g.arc(px + dx, py + dy, r * (dy < 0 ? .84 : 1), 0, 7); g.fill() }
  }
  g.fillStyle = '#ffffff'
  for (const [px, py, r] of puffs.slice(0, 12)) { g.beginPath(); g.arc(px - r * .2, py - r * .3, r * .5, 0, 7); g.fill() }
}
/** 창밖 풍경: 뭉게구름과 언덕, 그리고 노선마다 다른 주인공. 없으면 강과 작은 집들 */
export const scenery = ({ sky: tones, hills, view }: Pick<Theme, 'sky' | 'hills'> & Partial<Theme>) => canvas(2048, 512, g => {
  const sky = g.createLinearGradient(0, 0, 0, 400)
  tones.forEach((tone, i) => sky.addColorStop([0, .55, 1][i], tone))
  g.fillStyle = sky; g.fillRect(0, 0, 2048, 512); daub(g, 2048, 300, ['#fff', tones[0]], 260, 70, .12)
  for (const [x, y, s] of [[180, 250, 105], [620, 210, 75], [1050, 262, 125], [1480, 215, 85], [1850, 255, 100]]) cloud(g, x, y, s)
  const hill = (y: number, amp: number, color: string, light: string, f: number) => {
    const top = (x: number) => y + Math.sin(x / 2048 * Math.PI * 2 * f) * amp + Math.sin(x / 2048 * Math.PI * 2 * f * 3 + 1) * amp * .3
    g.fillStyle = color; g.beginPath(); g.moveTo(0, 512)
    for (let x = 0; x <= 2048; x += 8) g.lineTo(x, top(x)); g.lineTo(2048, 512); g.fill()
    for (let i = 0; i < 700; i++) { const x = rnd() * 2048, d = rnd(); g.globalAlpha = .5; g.fillStyle = d < .5 ? light : color; g.beginPath(); g.arc(x, top(x) + d * 90, 5 + rnd() * 9, 0, 7); g.fill() }
    g.globalAlpha = 1; return top
  }
  hill(318, 26, hills[0], hills[1], 2)
  const near = hill(362, 20, hills[2], hills[3], 3)
  if (view) return view(g)
  for (let i = 0; i < 46; i++) {
    const x = rnd() * 2048, y = near(x) + 18 + rnd() * 26, w = 20 + rnd() * 16
    g.fillStyle = '#fbf0d8'; g.fillRect(x, y, w, 20); g.fillStyle = ['#d9674a', '#e2904b', '#5b86a8'][i % 3]
    g.beginPath(); g.moveTo(x - 5, y + 1); g.lineTo(x + w / 2, y - 14); g.lineTo(x + w + 5, y + 1); g.fill()
    g.fillStyle = '#6b8fa3'; g.fillRect(x + 5, y + 7, 5, 6); g.fillRect(x + w - 10, y + 7, 5, 6)
  }
  g.fillStyle = '#5cb9cf'; g.fillRect(0, 446, 2048, 66)
  for (let i = 0; i < 160; i++) { g.globalAlpha = .6; g.fillStyle = i % 2 ? '#d8f5f2' : '#3f9fbd'; g.fillRect(rnd() * 2048, 450 + rnd() * 60, 20 + rnd() * 60, 2.5) }
  g.globalAlpha = 1
  for (let i = 0; i < 260; i++) { g.fillStyle = ['#3f7f3a', '#569a45', '#7dba50'][i % 3]; g.beginPath(); g.arc(rnd() * 2048, 446 + rnd() * 6, 6 + rnd() * 9, Math.PI, 0); g.fill() }
}, true)

export type Mood = 'sleep' | 'calm' | 'phone' | 'curious' | 'excited' | 'hero' | 'happy'
export const face = (mood: Mood, glasses = false) => canvas(256, 256, g => {
  g.lineCap = g.lineJoin = 'round'; g.strokeStyle = g.fillStyle = INK
  for (const x of [52, 204]) { const b = g.createRadialGradient(x, 164, 2, x, 164, 30); b.addColorStop(0, 'rgba(240,110,90,.75)'); b.addColorStop(1, 'rgba(240,110,90,0)'); g.fillStyle = b; g.fillRect(x - 30, 134, 60, 60) }
  g.fillStyle = INK
  const eye = (x: number, r: number, dy = 0) => {
    g.fillStyle = INK; g.beginPath(); g.ellipse(x, 122 + dy, r * .8, r, 0, 0, 7); g.fill()
    g.fillStyle = '#fff'; g.beginPath(); g.arc(x - r * .22, 122 + dy - r * .4, r * .34, 0, 7); g.arc(x + r * .3, 122 + dy + r * .4, r * .16, 0, 7); g.fill()
  }
  const arc = (x: number, y: number, r: number, a: number, b: number, w = 7) => { g.lineWidth = w; g.beginPath(); g.arc(x, y, r, a, b); g.stroke() }
  const brow = (x: number, y: number, t: number) => { g.lineWidth = 8; g.beginPath(); g.moveTo(x - 17, y + t); g.lineTo(x + 17, y - t); g.stroke() }
  if (mood === 'sleep') { arc(80, 116, 20, .3, 2.8); arc(176, 116, 20, .3, 2.8); g.fillStyle = '#8e3d33'; g.beginPath(); g.ellipse(128, 172, 12, 15, 0, 0, 7); g.fill() }
  if (mood === 'happy') { arc(80, 128, 20, 3.4, 6); arc(176, 128, 20, 3.4, 6); arc(128, 146, 24, .3, 2.84) }
  if (mood === 'calm') { eye(80, 17); eye(176, 17); arc(128, 154, 15, .4, 2.7, 6) }
  if (mood === 'phone') { arc(80, 118, 18, .15, 3, 8); arc(176, 118, 18, .15, 3, 8); arc(128, 158, 9, .4, 2.7, 6) }
  if (mood === 'curious') { eye(80, 23); eye(176, 23); brow(80, 82, 5); brow(176, 78, -5); g.fillStyle = '#8e3d33'; g.beginPath(); g.ellipse(128, 170, 8, 9, 0, 0, 7); g.fill() }
  if (mood === 'excited' || mood === 'hero') {
    eye(80, 30); eye(176, 30); brow(80, 70, mood === 'hero' ? -6 : 8); brow(176, 70, mood === 'hero' ? 6 : -8)
    g.fillStyle = '#8e3d33'; g.beginPath(); g.moveTo(98, 160); g.quadraticCurveTo(128, 152, 158, 160); g.quadraticCurveTo(154, 206, 128, 206); g.quadraticCurveTo(102, 206, 98, 160); g.fill(); g.lineWidth = 5; g.stroke()
    g.fillStyle = '#ee8a7a'; g.beginPath(); g.ellipse(128, 196, 17, 8, 0, 0, 7); g.fill()
  }
  if (glasses) { g.lineWidth = 7; for (const x of [80, 176]) { g.beginPath(); g.arc(x, 120, 36, 0, 7); g.stroke() } g.beginPath(); g.moveTo(116, 116); g.lineTo(140, 116); g.stroke() }
})
