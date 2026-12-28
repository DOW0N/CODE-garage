import * as THREE from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { face, INK, type Mood } from './paint.ts'

export const ramp = new THREE.DataTexture(new Uint8Array([120, 135, 190, 235, 255, 255]), 6, 1, THREE.RedFormat)
ramp.minFilter = ramp.magFilter = THREE.LinearFilter; ramp.needsUpdate = true
const mats = new Map<string, THREE.Material>()
const toon = (color: string) => { let m = mats.get(color); if (!m) mats.set(color, m = new THREE.MeshToonMaterial({ color, gradientMap: ramp })); return m }
const line = new THREE.MeshBasicMaterial({ color: INK, side: THREE.BackSide })
line.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = position + normal * .016;') }
type V = [number, number, number]
export function add(to: THREE.Object3D, geo: THREE.BufferGeometry, color: string | THREE.Material, at: V, scale: V | number = 1, rot: V = [0, 0, 0], outline = true) {
  const m = new THREE.Mesh(geo, typeof color === 'string' ? toon(color) : color)
  m.position.set(...at); typeof scale === 'number' ? m.scale.setScalar(scale) : m.scale.set(...scale); m.rotation.set(...rot)
  m.castShadow = m.receiveShadow = true
  if (outline) { const o = new THREE.Mesh(geo, line); m.add(o) }
  to.add(m); return m
}
export const sphere = new THREE.SphereGeometry(1, 20, 14)
/** 손, 발, 머리카락처럼 작은 부위용 */
const dot = new THREE.SphereGeometry(1, 12, 8)
const cap = new THREE.CapsuleGeometry(1, 1, 4, 10)
export const box = (w: number, h: number, d: number, r = .06) => new RoundedBoxGeometry(w, h, d, 2, r)
const faceGeo = new THREE.SphereGeometry(1.012, 20, 16, Math.PI / 2 - .95, 1.9, .85, 1.65)
const faces = new Map<string, THREE.Material>()
const faceMat = (m: Mood, g: boolean) => { const k = m + g; if (!faces.has(k)) faces.set(k, new THREE.MeshBasicMaterial({ map: face(m, g), transparent: true })); return faces.get(k)! }

const HAIR = ['#3b2a25', '#6b4027', '#2f3340', '#9a5a2c', '#5b3a4a']
const SKIN = ['#ffd9b8', '#f7c79f', '#ffe2c8', '#e8b288']
const TOP: Record<string, string> = { suit: '#4d5f86', tech: '#58a08c', student: '#ef9a45', transfer: '#c8705d', far: '#9a86bd' }

function hair(head: THREE.Group, id: number, gray = false) {
  const c = gray ? '#d8d3cc' : HAIR[id % HAIR.length], style = gray ? id % 2 * 3 : id % 6
  add(head, new THREE.SphereGeometry(1.09, 28, 16, 0, Math.PI * 2, 0, 1.25), c, [0, .06, -.1], 1, [-.42, 0, 0])
  add(head, sphere, c, [0, -.02, -.3], [1.02, .95, .86], undefined, false)
  if (style !== 4) for (const [x, s] of [[-.52, .4], [-.08, .46], [.42, .42]]) add(head, dot, c, [x, .7, .66], [s, .24, .28], [.5, 0, x * -.7], false)
  if (style === 0) add(head, dot, c, [0, 1.16, -.15], .42)
  if (style === 1) for (const x of [-1, 1]) add(head, dot, c, [x * 1.02, -.32, -.25], [.3, .55, .35])
  if (style === 2) for (const [x, r] of [[-.45, .5], [0, 0], [.45, -.5]]) add(head, new THREE.ConeGeometry(.3, .7, 8), c, [x, 1.13, 0], 1, [0, 0, r])
  if (style === 3) for (let i = 0; i < 9; i++) add(head, dot, c, [Math.cos(i * .7) * .85, .6 + Math.sin(i * 1.3) * .22, Math.sin(i * .7) * .6 - .1], .42)
  if (style === 5) { add(head, dot, c, [.95, .5, -.5], [.35, .7, .35], [0, 0, -.7]) }
}
/** 소지품: 단서를 크게 과장해서 그린다 */
function prop(cue: string): THREE.Group {
  const g = new THREE.Group()
  if (cue === '노트북 백팩') { add(g, box(.5, .56, .3, .14), '#38617f', [0, .28, 0]); add(g, box(.36, .2, .1), '#f2c14e', [0, .17, .15]); add(g, new THREE.TorusGeometry(.1, .03, 6, 12), INK, [0, .58, 0], 1, undefined, false) }
  if (cue === '전공 서적') { add(g, box(.52, .13, .38, .03), '#d9563f', [0, .07, 0]); add(g, box(.46, .13, .36, .03), '#f2c14e', [.02, .2, 0], 1, [0, .2, 0]); add(g, box(.48, .12, .36, .03), '#4f8fb5', [-.02, .33, 0], 1, [0, -.15, 0]) }
  if (cue === '태블릿') { add(g, box(.5, .36, .05, .04), '#3b3f4a', [0, .22, .05], 1, [-.4, 0, 0]); add(g, box(.42, .28, .02, .02), '#a9e3ee', [0, .225, .085], 1, [-.4, 0, 0], false) }
  if (cue === '환승 안내 화면') { add(g, box(.27, .44, .06, .05), '#3b3f4a', [0, .26, .05], 1, [-.35, 0, 0]); add(g, box(.21, .34, .02, .02), '#fff6d8', [0, .265, .085], 1, [-.35, 0, 0], false); add(g, new THREE.ConeGeometry(.07, .13, 3), '#e2603a', [0, .29, .11], 1, [-.35, 0, -1.57], false) }
  if (cue === '다른 노선 색 카드 지갑') { add(g, box(.4, .28, .09, .05), '#8a5a3c', [0, .16, 0], 1, [-.3, 0, 0]); add(g, box(.3, .16, .05, .02), '#009bce', [0, .33, 0], 1, [-.3, 0, 0]) }
  if (cue === '환승 시간표 메모') { add(g, box(.34, .42, .03, .01), '#fff3b8', [0, .24, .05], 1, [-.4, 0, .1]); for (const y of [.14, .23, .32]) add(g, box(.22, .025, .01, .004), '#b5763e', [0, y, .13 - y * .2], 1, [-.4, 0, .1], false) }
  if (cue === '서류 가방') { add(g, box(.6, .4, .2, .06), '#9c5b33', [0, .21, 0]); add(g, box(.12, .1, .05, .02), '#f2c14e', [0, .25, .11], 1, undefined, false); add(g, new THREE.TorusGeometry(.11, .03, 6, 12, Math.PI), '#6d3d22', [0, .4, 0]) }
  if (cue === '뜨개질감') { add(g, sphere, '#e2788f', [0, .22, 0], .22); add(g, new THREE.TorusGeometry(.2, .025, 6, 16), '#f6b3c0', [0, .22, 0], 1.08, [.5, .6, 0], false); for (const x of [-1, 1]) add(g, new THREE.CylinderGeometry(.022, .022, .62, 6), '#f2c14e', [x * .1, .42, .05], 1, [0, 0, x * -.6]) }
  if (cue === '두꺼운 소설책') { for (const x of [-1, 1]) { add(g, box(.3, .06, .4, .02), '#5a6fa8', [x * .15, .16, .02], 1, [.35, 0, x * .3]); add(g, box(.26, .09, .35, .02), '#fff6e0', [x * .14, .21, .02], 1, [.35, 0, x * .3], false) } }
  if (cue === '텀블러') { add(g, new THREE.CylinderGeometry(.13, .1, .4, 16), '#f6efe0', [0, .2, 0]); add(g, new THREE.CylinderGeometry(.145, .145, .08, 16), '#5e8c6a', [0, .43, 0]); add(g, new THREE.CylinderGeometry(.125, .118, .12, 16), '#e2603a', [0, .2, 0], 1.03, undefined, false) }
  return g
}
const painted = new THREE.MeshToonMaterial({ vertexColors: true, gradientMap: ramp })
/** 같은 재질끼리 하나로 묶어 그리기 횟수를 줄인다 */
export function bake(g: THREE.Object3D, skip: THREE.Object3D[] = []) {
  g.updateMatrixWorld(true)
  const inv = g.matrixWorld.clone().invert(), by = new Map<THREE.Material, THREE.BufferGeometry[]>(), gone: THREE.Mesh[] = []
  const walk = (o: THREE.Object3D) => { if (skip.includes(o)) return
    if (o instanceof THREE.Mesh) {
      let m = o.material as THREE.Material, geo = (o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone()) as THREE.BufferGeometry
      for (const k of Object.keys(geo.attributes)) if (!['position', 'normal', 'uv'].includes(k)) geo.deleteAttribute(k)
      geo.applyMatrix4(inv.clone().multiply(o.matrixWorld))
      if (m instanceof THREE.MeshToonMaterial && !m.map && m.side === THREE.FrontSide) { const n = geo.attributes.position.count, c = new Float32Array(n * 3); for (let i = 0; i < n; i++) m.color.toArray(c, i * 3); geo.setAttribute('color', new THREE.BufferAttribute(c, 3)); m = painted }
      by.set(m, [...by.get(m) ?? [], geo]); gone.push(o)
    }
    o.children.forEach(walk) }
  walk(g); gone.forEach(m => m.removeFromParent())
  for (const [m, list] of by) { const mesh = new THREE.Mesh(mergeGeometries(list), m); mesh.castShadow = m === painted; mesh.receiveShadow = !(m instanceof THREE.MeshBasicMaterial); g.add(mesh) }
}
export type Kid = { id: number; mood: Mood; cues: string[]; type?: string; guest?: 'elder' | 'pregnant' | null; hero?: boolean; standing?: boolean; hold?: boolean; big?: boolean; tilt?: number }
/** 승객 한 명. 다 쓰면 discard로 버린다. */
export function person({ id, mood, cues, type = 'suit', guest, hero, standing, hold, big, tilt = -.36 }: Kid) {
  const g = new THREE.Group(), skin = SKIN[id % SKIN.length], top = hero ? '#ffc93c' : guest === 'elder' ? '#7d9c74' : guest ? '#e9a7a0' : TOP[type]
  const body = new THREE.Group(); g.add(body)
  const seat = standing ? .42 : .62
  add(body, sphere, top, [0, seat + .32, 0], [.36, .42, .3])
  const pants = hero ? '#4b7fae' : ['#5d5a6b', '#7b6a55', '#4a6271'][id % 3]
  for (const x of [-1, 1]) {
    if (standing) { add(body, cap, pants, [x * .15, .28, 0], [.115, .18, .115]); add(body, dot, hero ? '#e2603a' : '#5a3b2c', [x * .16, .08, .06], [.14, .09, .2]) }
    else { add(body, cap, pants, [x * .17, seat + .06, .26], [.125, .2, .125], [1.5, 0, 0]); add(body, cap, pants, [x * .17, seat - .27, .48], [.11, .16, .11]); add(body, dot, '#5a3b2c', [x * .17, .1, .56], [.14, .09, .2]) }
    const up = hold && x > 0
    add(body, cap, top, up ? [.36, seat + .74, .06] : [x * .35, seat + .32, .12], [.1, up ? .24 : .16, .1], up ? [0, 0, -.1] : [-.7, 0, x * .25])
    add(body, dot, skin, up ? [.4, seat + 1.12, .06] : [x * .33, seat + .16, .31], .1)
  }
  const chest = seat + .36
  if (cues.includes('정장')) { add(body, sphere, '#fffaf0', [0, chest + .1, .12], [.17, .26, .2], undefined, false); add(body, new THREE.ConeGeometry(.08, .34, 4), '#d9443c', [0, chest + .06, .33], [1, 1, .4], [0.1, 0, 0]) }
  if (cues.includes('후드 집업')) { add(body, new THREE.TorusGeometry(.27, .1, 10, 20), '#ffb868', [0, seat + .66, -.02], 1, [1.4, 0, 0]); add(body, box(.03, .4, .03, .01), '#fff6e0', [0, chest - .02, .3], 1, undefined, false) }
  if (cues.includes('대학 점퍼')) { add(body, new THREE.TorusGeometry(.33, .05, 8, 24), '#fff6e0', [0, seat + .1, 0], 1, [1.57, 0, 0], false); add(body, box(.15, .17, .04, .03), '#fff6e0', [.15, chest + .08, .28], 1, [0, .4, 0]) }
  if (cues.includes('목에 건 사원증')) { for (const x of [-1, 1]) add(body, box(.035, .36, .03, .01), '#2d6fb0', [x * .09, chest + .08, .29], 1, [-.1, 0, x * .4], false); add(body, box(.2, .25, .04, .03), '#ffffff', [0, chest - .14, .33]); add(body, dot, '#4f9fd0', [0, chest - .11, .355], [.05, .05, .02], undefined, false) }
  if (cues.includes('목베개')) add(body, new THREE.TorusGeometry(.27, .13, 10, 20), '#7fc4c9', [0, seat + .7, .02], 1, [1.45, 0, 0])
  // 배려가 필요한 분: 어르신은 흰머리와 조끼, 임산부 승객은 가방에 단 분홍 리본으로 알린다
  if (guest === 'elder') { add(body, box(.05, .5, .04, .01), '#fff6e0', [0, chest - .06, .3], 1, undefined, false); for (const y of [-.14, .06]) add(body, dot, '#f2c14e', [0, chest + y, .33], .035, undefined, false) }
  if (guest === 'pregnant') { add(body, box(.34, .36, .16, .08), '#fff1dc', [-.3, seat + .16, .34]); for (const x of [-1, 1]) add(body, dot, '#f2799a', [-.3 + x * .1, seat + .26, .46], [.12, .09, .06]) }
  cues.map(prop).filter(p => p.children.length).forEach((p, i, all) => { p.position.set(all.length > 1 ? (i ? .27 : -.17) : 0, seat + .16, .52); p.rotation.y = i ? -.2 : .15; if (big) { p.scale.setScalar(1.35); p.position.z += .24; p.position.y += .04; p.rotation.x = .2 } body.add(p) })
  if (hero) { add(body, box(.5, .56, .3, .12), '#e2603a', [0, chest + .05, -.36]) }
  const head = new THREE.Group(); head.position.set(0, seat + 1.05, .04); head.scale.setScalar(big ? .39 : .45); body.add(head)
  add(head, sphere, skin, [0, 0, 0], [1.06, .98, 1])
  for (const x of [-1, 1]) add(head, dot, skin, [x * 1.04, -.12, 0], [.18, .24, .16])
  const f = new THREE.Mesh(faceGeo, faceMat(mood, guest === 'elder' || !hero && id % 4 === 1)); f.scale.set(1.06, .98, 1); head.add(f)
  hair(head, hero ? 13 : id, guest === 'elder')
  if (hero) {
    add(head, new THREE.TorusGeometry(1.1, .09, 8, 28), '#3f9a63', [0, .28, -.05], 1, [1.25, 0, 0])
    add(head, new THREE.CylinderGeometry(.05, .05, .7, 8), INK, [0, 1.42, 0], 1, undefined, false)
    add(head, new THREE.SphereGeometry(.5, 20, 10, 0, 7, 0, 1.2), new THREE.MeshToonMaterial({ color: '#7fd39a', gradientMap: ramp, side: THREE.DoubleSide }), [0, 2.05, .02], 1, [-1.9, 0, 0], false); add(head, new THREE.TorusGeometry(.466, .045, 8, 24), INK, [0, 1.995, .2], 1, [-.33, 0, 0], false); add(head, dot, '#ff5a3c', [0, 1.98, .26], .14)
  }
  head.rotation.x = tilt + (mood === 'phone' || mood === 'sleep' ? .16 : 0)
  if (mood === 'sleep') { head.rotation.z = id % 2 ? .24 : -.24; add(head, sphere, new THREE.MeshPhongMaterial({ color: '#bfeaff', transparent: true, opacity: .75, shininess: 120 }), [.3, -.3, 1.1], .26, undefined, false).castShadow = false }
  bake(body)
  g.userData = { body, phase: id * 1.7 }
  return g
}
export function cushion() {
  const g = new THREE.Group()
  const c = add(g, sphere, '#ffc07a', [0, .5, 0], [.72, .52, .5])
  const f = new THREE.Mesh(faceGeo, faceMat('hero', false)); c.add(f)
  add(g, new THREE.CylinderGeometry(.025, .025, .4, 8), INK, [0, 1.15, 0], 1, undefined, false); add(g, dot, '#ff5a3c', [0, 1.38, 0], .09)
  bake(g)
  return g
}
/** 도형을 버린다. 재질은 함께 쓰므로 남긴다. */
export const discard = (g: THREE.Object3D) => g.traverse(o => { if (o instanceof THREE.Mesh) o.geometry.dispose() })
