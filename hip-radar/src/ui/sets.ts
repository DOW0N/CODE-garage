import * as THREE from 'three'
import { add, bake, box, cushion, person, ramp, sphere, type Kid } from './figures.ts'
import { canvas, daub, scenery } from './paint.ts'

/** 손잡이 칸의 가로 위치 */
export const X = (slot: number) => (slot - 4) * 1.06
export const FRONT = 6.1, BACK = .1

/** 빈 객차 */
export function carSet() {
  const s = new THREE.Scene(); s.background = new THREE.Color('#f8e3b8')
  const straps: THREE.Group[] = []
  const wood = canvas(512, 512, g => { for (let i = 0; i < 6; i++) { g.fillStyle = ['#d79f62', '#cd9356', '#dca96e'][i % 3]; g.fillRect(0, i * 86, 512, 86); g.fillStyle = '#a86f3f'; g.fillRect(0, i * 86, 512, 4) } daub(g, 512, 512, ['#f0c488', '#b67b45'], 420, 60, .3) }, true)
  wood.repeat.set(2, 2)
  const view3 = scenery(), W = 11
  const outside = new THREE.Mesh(new THREE.PlaneGeometry(20, 5), new THREE.MeshBasicMaterial({ map: view3 })); outside.position.set(0, 2.5, -1.3); s.add(outside)
  const solid = (map: THREE.Texture) => new THREE.MeshToonMaterial({ map, gradientMap: ramp })
  add(s, new THREE.PlaneGeometry(W, 10.5), solid(wood), [0, 0, 4.4], 1, [-Math.PI / 2, 0, 0], false)
  // 벽: 창 세 개를 뚫은 판
  const shape = new THREE.Shape([[-W / 2, 0], [W / 2, 0], [W / 2, 4.6], [-W / 2, 4.6]].map(p => new THREE.Vector2(...p as [number, number])))
  for (const x of [-2.62, 0, 2.62]) {
    const w = 1.12, a = 1.62, b = 3.35, r = .28, p = new THREE.Path()
    p.moveTo(x - w + r, a); p.lineTo(x + w - r, a); p.quadraticCurveTo(x + w, a, x + w, a + r); p.lineTo(x + w, b - r); p.quadraticCurveTo(x + w, b, x + w - r, b); p.lineTo(x - w + r, b); p.quadraticCurveTo(x - w, b, x - w, b - r); p.lineTo(x - w, a + r); p.quadraticCurveTo(x - w, a, x - w + r, a)
    shape.holes.push(p)
    const frame = new THREE.CatmullRomCurve3(p.getPoints(12).map(q => new THREE.Vector3(q.x, q.y, 0)), true, 'catmullrom', 0)
    add(s, new THREE.TubeGeometry(frame, 90, .075, 8, true), '#c98a4b', [0, 0, -.5])
  }
  const wg = new THREE.ExtrudeGeometry(shape, { depth: .14, bevelEnabled: false }); add(s, wg, '#fbe6bd', [0, 0, -.7], 1, undefined, false)
  add(s, box(W, .14, .16), '#c98a4b', [0, 3.72, -.45]); add(s, box(W, .1, .12), '#c98a4b', [0, 1.36, -.5])
  const bench = (z: number) => {
    for (let slot = 1; slot <= 7; slot++) {
      const care = z > 0 && slot === 1, c = care ? '#f59bb0' : '#6fb58a'
      add(s, box(1, .3, .86, .13), c, [X(slot), .45, z + .1]); add(s, box(1, .86, .24, .12), care ? '#ffb3c3' : '#86c79c', [X(slot), .98, z - .38])
    }
    add(s, box(7.5, .3, .6), '#b0733f', [0, .17, z])
    for (const x of [-3.82, 3.82]) { add(s, box(.12, 1.35, .95, .06), '#c98a4b', [x, .72, z]) }
  }
  bench(0); bench(6)
  for (const z of [-.1]) { const rail = add(s, new THREE.CylinderGeometry(.05, .05, 9, 10), '#d9b25a', [0, 3.62, z], 1, [0, 0, Math.PI / 2]); rail.castShadow = false }
  for (let i = 1; i <= 7; i++) { const h = new THREE.Group(); h.position.set(X(i) + .53, 3.62, -.1); add(h, box(.05, .4, .03, .01), '#8a5a3c', [0, -.2, 0], 1, undefined, false); add(h, new THREE.TorusGeometry(.14, .035, 8, 18), '#fff3d8', [0, -.52, 0]); s.add(h); h.userData = { strap: i }; straps.push(h) }
  bake(s, [outside, ...straps])
  straps.forEach(a => bake(a))
  s.add(new THREE.HemisphereLight('#fff4d8', '#d79a78', 1.5))
  const sun = new THREE.DirectionalLight('#fff0cc', 2.3); sun.position.set(-4, 9, 9); sun.target.position.set(0, 0, 2.5); sun.castShadow = true
  sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 7, bottom: -7 }); sun.shadow.normalBias = .04; sun.shadow.radius = 5; s.add(sun, sun.target)
  return { scene: s, straps, view3 }
}

/** 첫 화면의 언덕 */
export function titleSet() {
  const s = new THREE.Scene(), actors: THREE.Group[] = [], sky = scenery(); sky.repeat.set(.18, 1); sky.offset.set(.4, 0)
  const bg = new THREE.Mesh(new THREE.PlaneGeometry(11, 13.5), new THREE.MeshBasicMaterial({ map: sky })); bg.position.set(0, 3, -4); s.add(bg)
  const grass = add(s, sphere, '#86c45a', [0, -4.08, 0], [9, 4, 5], undefined, false); grass.castShadow = false
  for (let i = 0; i < 90; i++) { const x = Math.sin(i * 12.9) * 3.3, z = -.4 + Math.cos(i * 7.3) * 1.2 + (i % 3 ? 0 : 2.4); add(s, new THREE.ConeGeometry(.035, .28, 4), i % 2 ? '#a5dc6b' : '#64a845', [x, -.02 - x * x * .025, z], 1, [0, 0, Math.sin(i) * .3], false); if (i % 6 === 0) add(s, sphere, ['#fff', '#ffd54a', '#ff9d8a'][i % 3], [x + .1, .14 - x * x * .025, z], .06, undefined, false) }
  add(s, box(3.5, .22, .8, .08), '#c98a4b', [0, .52, -.1]); add(s, box(3.5, .5, .14, .08), '#d99c5c', [0, 1.12, -.5]); for (const x of [-1.4, 1.4]) add(s, box(.2, .5, .6), '#8a5a3c', [x, .22, -.1])
  bake(s, [bg])
  const kids: [Kid, number][] = [[{ id: 7, mood: 'sleep', cues: ['정장', '서류 가방'], type: 'suit', tilt: 0 }, -1.2], [{ id: 9, mood: 'excited', cues: ['후드 집업', '노트북 백팩'], type: 'tech', tilt: 0 }, 1.2]]
  for (const [k, x] of kids) { const p = person(k); p.position.set(x, .02, 0); p.userData.signal = k.mood === 'excited' ? 3 : 0; s.add(p); actors.push(p) }
  const m = cushion(); m.position.set(0, .62, .05); m.scale.setScalar(.72); s.add(m)
  const h = person({ id: 0, mood: 'hero', cues: [], hero: true, standing: true, hold: true, tilt: -.05 }); h.position.set(.12, -.06, 1.3); h.scale.setScalar(1.02); h.rotation.y = -.12; s.add(h); actors.push(h)
  m.position.set(-1.12, -.05, 1.9); m.rotation.y = .3
  s.add(new THREE.HemisphereLight('#fff4d8', '#a9c98a', 1.7)); const sun = new THREE.DirectionalLight('#fff0cc', 2.4); sun.position.set(-4, 7, 7); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); sun.shadow.normalBias = .04; Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4 }); s.add(sun)
  return { scene: s, actors }
}
