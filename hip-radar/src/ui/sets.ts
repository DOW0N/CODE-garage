import * as THREE from 'three'
import { add, bake, box, cushion, person, ramp, sphere, type Kid } from './figures.ts'
import { canvas, daub, scenery } from './paint.ts'

/** 손잡이 칸의 앞뒤 위치. 1번이 가장 안쪽이다. */
export const Z = (slot: number) => (slot - 4) * 1.3
/** 두 줄이 통로를 사이에 두고 마주 본다. 얼굴이 보이게 화면 쪽으로 조금 돌려 앉힌다. */
export const SIDE = 2.05, TURN = .62

/** 빈 객차 */
export function carSet() {
  const s = new THREE.Scene(); s.background = new THREE.Color('#e9cf9c')
  const wood = canvas(512, 512, g => { for (let i = 0; i < 6; i++) { g.fillStyle = ['#d79f62', '#cd9356', '#dca96e'][i % 3]; g.fillRect(i * 86, 0, 86, 512); g.fillStyle = '#a86f3f'; g.fillRect(i * 86, 0, 4, 512) } daub(g, 512, 512, ['#f0c488', '#b67b45'], 420, 60, .3) }, true)
  wood.repeat.set(1, 2)
  const view3 = scenery(), L = 13, solid = (map: THREE.Texture) => new THREE.MeshToonMaterial({ map, gradientMap: ramp })
  add(s, new THREE.PlaneGeometry(6.2, L), solid(wood), [0, 0, 0], 1, [-Math.PI / 2, 0, 0], false)
  // 통로 안내선
  for (const x of [-1.12, 1.12]) add(s, box(.07, .02, L, .01), '#f2c14e', [x, .01, 0], 1, undefined, false)
  const outs: THREE.Mesh[] = []
  for (const side of [-1, 1]) {
    // 옆벽: 창 세 개
    const shape = new THREE.Shape([[-L / 2, 0], [L / 2, 0], [L / 2, 3.5], [-L / 2, 3.5]].map(p => new THREE.Vector2(...p as [number, number])))
    const wall = new THREE.Group(); wall.position.x = side * 2.95; wall.rotation.y = -side * Math.PI / 2; s.add(wall)
    for (const x of [-3.1, 0, 3.1]) {
      const w = 1.25, a = 1.6, b = 3.05, r = .28, p = new THREE.Path()
      p.moveTo(x - w + r, a); p.lineTo(x + w - r, a); p.quadraticCurveTo(x + w, a, x + w, a + r); p.lineTo(x + w, b - r); p.quadraticCurveTo(x + w, b, x + w - r, b); p.lineTo(x - w + r, b); p.quadraticCurveTo(x - w, b, x - w, b - r); p.lineTo(x - w, a + r); p.quadraticCurveTo(x - w, a, x - w + r, a)
      shape.holes.push(p)
      add(wall, new THREE.TubeGeometry(new THREE.CatmullRomCurve3(p.getPoints(12).map(q => new THREE.Vector3(q.x, q.y, 0)), true, 'catmullrom', 0), 90, .075, 8, true), '#c98a4b', [0, 0, .02])
    }
    add(wall, new THREE.ExtrudeGeometry(shape, { depth: .14, bevelEnabled: false }), '#fbe6bd', [0, 0, -.16], 1, undefined, false)
    add(wall, box(L, .12, .14), '#c98a4b', [0, 1.4, .04])
    const out = new THREE.Mesh(new THREE.PlaneGeometry(L, 2.6), new THREE.MeshBasicMaterial({ map: view3, side: THREE.DoubleSide })); out.position.set(0, 2.1, -.5); out.scale.x = -side; // 양쪽 풍경이 같은 쪽으로 흐른다
    wall.add(out); outs.push(out)
    // 긴 의자 7석
    for (let slot = 1; slot <= 7; slot++) {
      const care = side > 0 && slot === 1
      add(s, box(.86, .3, 1.22, .13), care ? '#f59bb0' : '#6fb58a', [side * (SIDE + .1), .45, Z(slot)]); add(s, box(.24, .86, 1.22, .12), care ? '#ffb3c3' : '#86c79c', [side * (SIDE + .56), .98, Z(slot)])
    }
    add(s, box(.6, .3, 9.1), '#b0733f', [side * (SIDE + .12), .17, 0])
    for (const z of [-4.65, 4.65]) { add(s, box(.95, 1.3, .1, .05), '#c98a4b', [side * (SIDE + .15), .72, z]); if (z < 0) add(s, new THREE.CylinderGeometry(.05, .05, 3.9, 10), '#d9b25a', [side * 1.66, 1.95, z]) }
  }
  // 안쪽 끝: 다음 칸으로 가는 문
  add(s, box(6.2, 4.3, .2), '#f3d9a6', [0, 2.15, -5.6]); add(s, box(1.7, 3.1, .12, .1), '#c98a4b', [0, 1.55, -5.45]); add(s, box(1.4, 2.8, .1, .08), '#86c79c', [0, 1.45, -5.38]); add(s, box(.8, 1.1, .06, .08), '#d8f1f7', [0, 2, -5.32])
  // 노약자석
  for (const x of [-1.95, 1.95]) { add(s, box(1.7, .3, .7, .12), '#f2c14e', [x, .5, -5.1]); add(s, box(1.7, .8, .2, .1), '#ffd978', [x, 1, -5.42]) }
  bake(s, outs)
  s.add(new THREE.HemisphereLight('#fff4d8', '#d79a78', 1.6))
  const sun = new THREE.DirectionalLight('#fff0cc', 2.2); sun.position.set(-3, 11, 7); sun.castShadow = true
  sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 7, bottom: -7 }); sun.shadow.normalBias = .04; sun.shadow.radius = 5; s.add(sun, sun.target)
  return { scene: s, view3 }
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
