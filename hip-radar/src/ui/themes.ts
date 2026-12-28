import { rnd } from './paint.ts'

type G = CanvasRenderingContext2D
export type Theme = {
  name: string
  /** 의자의 앉는 면과 등받이 */
  seat: [string, string]
  wall: string; trim: string
  sky: [string, string, string]
  /** 먼 언덕의 색과 밝은 색, 가까운 언덕의 색과 밝은 색 */
  hills: [string, string, string, string]
  /** 바닥 한 장(512×512). 통로는 가로 163~349다. */
  floor: (g: G) => void
  /** 창밖(2048×512)의 주인공. 창으로는 세로 70~400쯤이 보인다. */
  view: (g: G) => void
}

const dot = (g: G, x: number, y: number, r: number, color: string) => { g.fillStyle = color; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill() }
const poly = (g: G, color: string, ...p: number[]) => { g.fillStyle = color; g.beginPath(); for (let i = 0; i < p.length; i += 2) g.lineTo(p[i], p[i + 1]); g.fill() }
const line = (g: G, color: string, w: number, ...p: number[]) => { g.strokeStyle = color; g.lineWidth = w; g.lineCap = 'round'; g.beginPath(); for (let i = 0; i < p.length; i += 2) g.lineTo(p[i], p[i + 1]); g.stroke() }
/** 가로로 step마다 하나씩 그린다. 끝에 걸치지 않아 이어 붙여도 끊기지 않는다. */
const row = (step: number, draw: (x: number, i: number) => void) => { for (let i = 0; i < Math.floor(2048 / step); i++) draw((i + .5) * step, i) }
const fill = (g: G, color: string) => { g.fillStyle = color; g.fillRect(0, 0, 512, 512) }
const planks = (colors: string[], seam: string) => (g: G) => { for (let i = 0; i < 6; i++) { g.fillStyle = colors[i % colors.length]; g.fillRect(i * 86, 0, 86, 512); g.fillStyle = seam; g.fillRect(i * 86, 0, 4, 512) } }
const tiles = (g: G, a: string, b: string, n: number) => { const s = 512 / n; for (let i = 0; i < n * n; i++) { g.fillStyle = (i % n + Math.floor(i / n)) % 2 ? a : b; g.fillRect(i % n * s, Math.floor(i / n) * s, s, s) } }
const river = (g: G, top: number, water: string, glint: string) => {
  g.fillStyle = water; g.fillRect(0, top, 2048, 512 - top)
  for (let i = 0; i < 260; i++) { g.globalAlpha = .55; g.fillStyle = glint; g.fillRect(rnd() * 1960, top + 6 + rnd() * (500 - top), 20 + rnd() * 60, 3) }
  g.globalAlpha = 1
}
const flower = (g: G, x: number, y: number, r: number, petal: string, heart: string) => { for (let i = 0; i < 5; i++) dot(g, x + Math.cos(i * 1.257) * r, y + Math.sin(i * 1.257) * r, r * .72, petal); dot(g, x, y, r * .5, heart) }

/** 첫 화면의 언덕 마을 */
export const HILLS = {
  sky: ['#2f9bd8', '#86cdea', '#e2f3e2'], hills: ['#6fae9a', '#8cc4a8', '#5fa04a', '#8cc95a'],
} satisfies Partial<Theme>

const THEMES: Record<string, Theme> = {
  '1호선': {
    name: '기와 마을', seat: ['#456f9f', '#6a93bf'], wall: '#efe3cd', trim: '#8a5a3c',
    sky: ['#5f9fd0', '#a9d3e6', '#f4ead2'], hills: ['#7f9fb0', '#9ab8c4', '#6d9a5e', '#93bd74'],
    floor: g => { // 마당의 디딤돌
      fill(g, '#cfae7c')
      for (let i = 0; i < 8; i++) { const x = i % 2 ? 300 : 212, y = 32 + i * 64; g.fillStyle = '#8f8674'; g.beginPath(); g.ellipse(x, y + 4, 42, 27, 0, 0, 7); g.fill(); g.fillStyle = '#d9d3c6'; g.beginPath(); g.ellipse(x, y, 42, 26, 0, 0, 7); g.fill() }
    },
    view: g => row(256, (x, i) => { // 기와집
      const y = i % 2 ? 250 : 290
      g.fillStyle = '#fbf0d8'; g.fillRect(x - 78, y, 156, 130); for (const d of [-78, -26, 20, 70]) { g.fillStyle = '#a5533c'; g.fillRect(x + d, y, 9, 130) }
      g.fillStyle = '#4d5a6b'; g.beginPath(); g.moveTo(x - 122, y - 6); g.quadraticCurveTo(x - 70, y - 22, x - 54, y - 74); g.lineTo(x + 54, y - 74); g.quadraticCurveTo(x + 70, y - 22, x + 122, y - 6); g.quadraticCurveTo(x, y + 26, x - 122, y - 6); g.fill()
      for (let d = -3; d <= 3; d++) line(g, '#76859a', 5, x + d * 15, y - 66, x + d * 27, y - 2)
      line(g, '#36404e', 12, x - 58, y - 76, x + 58, y - 76)
    }),
  },
  '2호선': {
    name: '빌딩 숲', seat: ['#5fae7c', '#86c79c'], wall: '#eef0e2', trim: '#7f9a8a',
    sky: ['#4aa9dc', '#a5dcec', '#fdf3cf'], hills: ['#8fb7bd', '#abcdcf', '#5fa04a', '#8cc95a'],
    floor: g => { // 밝은 보도블록
      tiles(g, '#d8d6c4', '#cbcab8', 8)
      for (let i = 0; i < 8; i++) { g.fillStyle = '#8dbb8b'; g.fillRect(i % 2 ? 260 : 196, i * 64 + 4, 56, 56) }
    },
    view: g => row(102, (x, i) => { // 높은 건물
      const h = 150 + i * 71 % 150, w = 84, y = 420 - h
      g.fillStyle = ['#6fa3b8', '#e8c48c', '#8fb0a0', '#d99a80'][i % 4]; g.fillRect(x - w / 2, y, w, h); g.fillStyle = '#4c6f80'; g.fillRect(x - w / 2, y, w, 8)
      for (let k = 0; k < h / 26 - 1; k++) for (const d of [-28, -6, 16]) { g.fillStyle = (k + d + i) % 5 ? '#e6f6f8' : '#ffd96b'; g.fillRect(x + d, y + 18 + k * 26, 13, 15) }
    }),
  },
  '3호선': {
    name: '강 다리', seat: ['#e08a45', '#f2ae72'], wall: '#e6eee9', trim: '#5f8fa3',
    sky: ['#38a3dc', '#93d6ee', '#eaf7ee'], hills: ['#74ad9a', '#94c8ad', '#5c9f70', '#8bc78a'],
    floor: g => { fill(g, '#a9d3d8'); for (let y = 0; y < 8; y++) for (let x = 0; x < 9; x++) { g.strokeStyle = y % 2 ? '#d3ecec' : '#86bcc6'; g.lineWidth = 7; g.beginPath(); g.arc(x * 64 + y % 2 * 32, y * 64 + 32, 32, .15, 2.99); g.stroke() } }, // 물결
    view: g => { // 아치 다리
      river(g, 330, '#4fb0cc', '#d8f5f2')
      row(512, x => { g.strokeStyle = '#e2703f'; g.lineWidth = 20; g.beginPath(); g.ellipse(x, 280, 236, 160, 0, Math.PI, 0); g.stroke(); for (let d = -4; d <= 4; d++) line(g, '#f09a63', 7, x + d * 50, 280, x + d * 50, 282 - 160 * Math.sqrt(1 - (d * 50 / 236) ** 2)); g.fillStyle = '#d8cdb8'; for (const d of [-256, 216]) g.fillRect(x + d, 290, 40, 120) })
      g.fillStyle = '#b9552f'; g.fillRect(0, 270, 2048, 26)
    },
  },
  '4호선': {
    name: '성곽길', seat: ['#4a9cc4', '#7cc0de'], wall: '#f1ead6', trim: '#8c8270',
    sky: ['#3d9ad6', '#9bd4ec', '#f3f3dc'], hills: ['#5f9486', '#82b39b', '#4f8f4c', '#7dba5c'],
    floor: g => { // 성돌
      fill(g, '#a99d88')
      for (let y = 0; y < 8; y++) for (let x = -1; x < 6; x++) { g.fillStyle = ['#cfc4ae', '#c3b8a1', '#d8cfbb'][(x + y + 3) % 3]; g.beginPath(); g.roundRect(x * 102.4 + y % 2 * 51 + 4, y * 64 + 4, 94, 56, 14); g.fill() }
    },
    view: g => { // 산과 성벽
      row(512, x => { poly(g, '#6f9f94', x - 250, 400, x - 60, 110, x + 10, 170, x + 70, 130, x + 250, 400); poly(g, '#e4e8dc', x - 92, 158, x - 60, 110, x - 28, 140, x - 58, 172) })
      g.fillStyle = '#b8ab93'; g.fillRect(0, 290, 2048, 120)
      row(64, (x, i) => { g.fillStyle = '#cabfa8'; g.fillRect(x - 24, 262, 48, 34); g.fillStyle = '#7b705d'; g.fillRect(x - 5, 272, 10, 14); g.fillStyle = i % 2 ? '#cfc4ae' : '#a89b83'; g.fillRect(x - 30, 304 + i % 3 * 32, 58, 26) })
      row(512, x => { dot(g, x + 190, 256, 42, '#3f7f4a'); dot(g, x + 222, 270, 34, '#569a55'); dot(g, x + 160, 272, 32, '#4c8d50') })
    },
  },
  '5호선': {
    name: '벚꽃 강변', seat: ['#8d74bd', '#b19bd8'], wall: '#fbeaea', trim: '#a9756a',
    sky: ['#6db4e4', '#bfdff0', '#fde6ea'], hills: ['#a7b9c9', '#c3d0da', '#7fb06a', '#a9d183'],
    floor: g => { planks(['#e3bfa6', '#dab49a', '#e9c9b1'], '#b98d78')(g); for (let i = 0; i < 26; i++) i % 3 ? dot(g, 20 + rnd() * 470, 20 + rnd() * 470, 8, '#fbd3de') : flower(g, 170 + rnd() * 170, 24 + i * 18, 13, '#ffd9e4', '#e58ba5') }, // 떨어진 꽃잎
    view: g => { // 벚나무
      river(g, 350, '#7cc0dc', '#fdf0f4')
      row(256, (x, i) => { line(g, '#7a5140', 20, x, 420, x - 6, 270); line(g, '#7a5140', 11, x - 4, 310, x + 46, 240); for (let k = 0; k < 34; k++) { const a = k * 2.4, r = 9 * Math.sqrt(k) * 2; dot(g, x + Math.cos(a) * r, 205 + i % 2 * 24 + Math.sin(a) * r * .72, 30, ['#f6a9c0', '#ffcad8', '#ffe3ea'][k % 3]) } })
      for (let i = 0; i < 140; i++) dot(g, rnd() * 2048, 120 + rnd() * 300, 5, '#ffdbe5')
    },
  },
  '6호선': {
    name: '축구장', seat: ['#a9694a', '#cb9070'], wall: '#f6ecd2', trim: '#8a5a3c',
    sky: ['#2f9bd8', '#8dd3ee', '#eef8e0'], hills: ['#79b39b', '#9accae', '#57a24a', '#86cc5c'],
    floor: g => { // 잔디 구장의 줄무늬와 하얀 선
      for (let i = 0; i < 4; i++) { g.fillStyle = i % 2 ? '#8fc574' : '#a2d185'; g.fillRect(0, i * 128, 512, 128) }
      g.strokeStyle = '#f7fbe9'; g.lineWidth = 9; g.beginPath(); g.moveTo(0, 256); g.lineTo(512, 256); g.stroke(); g.beginPath(); g.arc(256, 256, 72, 0, 7); g.stroke(); dot(g, 256, 256, 11, '#f7fbe9')
    },
    view: g => row(1024, x => { // 주황 지붕의 경기장과 깃발
      g.fillStyle = '#d8dfe0'; g.beginPath(); g.ellipse(x, 400, 400, 190, 0, Math.PI, 0); g.fill()
      for (let r = 0; r < 5; r++) for (let d = -16; d <= 16; d++) if (Math.abs(d * 22) < 380 - r * 34) dot(g, x + d * 22, 372 - r * 26, 9, ['#e8643f', '#ffd04f', '#5a9bd0', '#fff6e0'][(d + 32 + r * 3) % 4])
      for (let k = -3; k < 3; k++) { g.fillStyle = k % 2 ? '#f3b45c' : '#e8875a'; g.beginPath(); g.moveTo(x + k * 135, 232); g.quadraticCurveTo(x + k * 135 + 67, 120, x + k * 135 + 135, 232); g.fill() }
      for (const d of [-470, 470]) { line(g, '#8a5a3c', 10, x + d, 410, x + d, 130); poly(g, '#e8643f', x + d, 130, x + d + 38, 152, x + d, 176) }
    }),
  },
  '7호선': {
    name: '놀이공원', seat: ['#87954a', '#b0bd72'], wall: '#fdf0d6', trim: '#c96f4c',
    sky: ['#46b0dd', '#a6e0ea', '#fff2cf'], hills: ['#86b88c', '#a6cf9e', '#6aa648', '#97cf62'],
    floor: g => { tiles(g, '#f4dfb4', '#eab796', 8); for (let i = 0; i < 4; i++) flower(g, i % 2 ? 288 : 224, 64 + i * 128, 15, '#fffaf0', '#f0b13e') }, // 알록달록한 바닥
    view: g => row(512, x => { // 대관람차와 천막
      const y = 230, r = 125
      line(g, '#fff6e0', 14, x - 90, 420, x, y, x + 90, 420); g.strokeStyle = '#e8643f'; g.lineWidth = 12; g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke()
      for (let i = 0; i < 10; i++) { const a = i * Math.PI / 5, px = x + Math.cos(a) * r, py = y + Math.sin(a) * r; line(g, '#f2b46b', 6, x, y, px, py); dot(g, px, py + 10, 23, ['#ffd04f', '#5fb7c9', '#ee8fa6', '#8cc95a', '#b79ad8'][i % 5]) }
      dot(g, x, y, 18, '#ffd04f')
      for (let k = 0; k < 6; k++) poly(g, k % 2 ? '#fff6e0' : '#e8643f', x + 210, 230, x + 150 + k * 20, 320, x + 170 + k * 20, 320); g.fillStyle = '#fbe6bd'; g.fillRect(x + 156, 320, 108, 90)
    }),
  },
  '8호선': {
    name: '움집 마을', seat: ['#b5507f', '#d482a6'], wall: '#f2e2c4', trim: '#8f6440',
    sky: ['#5aa7cf', '#b2dbe0', '#fbeccb'], hills: ['#93ab7c', '#afc594', '#7da650', '#a9cc6c'],
    floor: g => { fill(g, '#c98f63'); for (let y = 0; y < 8; y++) for (let x = 0; x < 16; x++) { const a = x * 32, b = y * 64 + 10; line(g, y % 2 ? '#e2b286' : '#a8704a', 6, a + (y % 2 ? 24 : 6), b, a + (y % 2 ? 6 : 24), b + 42) } }, // 빗살무늬
    view: g => row(256, (x, i) => { // 짚을 둥글게 덮은 낮은 움집
      const h = i % 2 ? 185 : 145, y = 405
      const dome = (w: number, color: string) => { g.fillStyle = color; g.beginPath(); g.moveTo(x - w, y); g.bezierCurveTo(x - w * .85, y - h * .7, x - w * .4, y - h, x, y - h); g.bezierCurveTo(x + w * .4, y - h, x + w * .85, y - h * .7, x + w, y); g.fill() }
      for (let k = 0; k < 6; k++) dome(118 - k * 21, k % 2 ? '#e6bd70' : '#d0a04e')
      g.fillStyle = '#8f6a34'; g.beginPath(); g.ellipse(x, y - h + 6, 30, 13, 0, 0, 7); g.fill()
      g.fillStyle = '#5e4030'; g.beginPath(); g.ellipse(x, y, 32, 72, 0, Math.PI, 0); g.fill()
      dot(g, x + 128, 392, 24, '#6a9a4a')
    }),
  },
  '9호선': {
    name: '노을 강', seat: ['#a48c5c', '#c9b48a'], wall: '#f8dfc4', trim: '#9a5f4d',
    sky: ['#e8785a', '#fba86c', '#ffe3a0'], hills: ['#a8718a', '#c48a98', '#8a6a80', '#a8839a'],
    floor: g => { planks(['#c7855c', '#bd7a52', '#d2926a'], '#93573c')(g); for (let i = 0; i < 40; i++) { g.globalAlpha = .7; g.fillStyle = i % 2 ? '#ffd48a' : '#f7ab72'; g.beginPath(); g.ellipse(256 + (rnd() - .5) * 150, i * 12.8, 16 + rnd() * 30, 4, 0, 0, 7); g.fill() } g.globalAlpha = 1 }, // 갑판에 비친 노을
    view: g => { // 지는 해와 돛단배
      row(1024, x => { g.globalAlpha = .35; dot(g, x, 250, 150, '#fff0b8'); g.globalAlpha = 1; dot(g, x, 250, 100, '#fff0b8') })
      river(g, 310, '#d9826e', '#ffe0a0')
      row(256, (x, i) => { const y = 350 + i % 2 * 24; poly(g, '#fff6e0', x, y - 160, x, y - 12, x + 78, y - 12); poly(g, ['#e8643f', '#5a86a8'][i % 2], x - 8, y - 140, x - 8, y - 12, x - 58, y - 12); poly(g, '#7a4a3c', x - 70, y, x + 86, y, x + 58, y + 30, x - 46, y + 30) })
    },
  },
}
export const themeOf = (line: string) => THEMES[line] ?? THEMES['2호선']
