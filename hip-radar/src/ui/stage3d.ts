import * as THREE from 'three'
import type { PlayerView, SeatView } from '../game/radar.ts'
import { discard, person, type Kid } from './figures.ts'
import type { Mood } from './paint.ts'
import { themeOf } from './themes.ts'
import { carSet, SIDE, titleSet, TURN, Z } from './sets.ts'

const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches

const GUEST_X = .8
/** 객차 끝에서 통로를 내려다보는 카메라 */
export function carCamera(w: number, h: number): THREE.PerspectiveCamera {
  const fov = 15, c = new THREE.PerspectiveCamera(fov, w / h, 1, 200), half = Math.tan(fov / 2 * Math.PI / 180), tilt = .83
  const d = Math.max(5.7 / 2 / half / c.aspect, 8.3 / 2 / half)
  c.position.set(0, .9 + Math.sin(tilt) * d, -.1 + Math.cos(tilt) * d)
  c.lookAt(0, .9, -.1)
  c.updateMatrixWorld()
  return c
}
/** 좌석과 칸이 화면의 어디에 있는지(px) */
export function spots(w: number, h: number) {
  const camera = carCamera(w, h)
  const at = (x: number, y: number, z: number) => { const v = new THREE.Vector3(x, y, z).project(camera); return { x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h } }
  const seat = (row: 0 | 1, slot: number) => {
    const side = row ? 1 : -1, inner = at(side * 1.3, .6, Z(slot)).x, head = at(side * SIDE, 1.72, Z(slot))
    // 사람들은 얼굴을 누르므로 머리 높이에 맞춘다
    const top = at(side * SIDE, 1.55, Z(slot) - .65).y, bottom = at(side * SIDE, 1.55, Z(slot) + .65).y
    const left = row ? inner : 0
    return { left, top, width: row ? w - inner : inner, height: bottom - top, headX: head.x - left }
  }
  return { seat, guest: (row: 0 | 1, slot: number) => at(GUEST_X * (row ? 1 : -1), .5, Z(slot) + .6), slot: (slot: number) => at(.0, .5, Z(slot) + .3) }
}

// 판마다 새로 만들면 예전 것이 메모리에 남으므로 하나를 계속 쓴다. 한 번에 한 화면만 그린다
let shared: THREE.WebGLRenderer | undefined

/** 장면 하나에만 쓰인 그림과 도형을 버린다. */
function clear(scene: THREE.Scene) {
  discard(scene)
  scene.traverse(o => {
    if (o instanceof THREE.DirectionalLight) o.dispose()
    if (o instanceof THREE.Mesh && 'map' in o.material) o.material.map?.dispose()
  })
}

/** 그리기 담당. WebGL이 없으면 null이고, 게임은 버튼과 말풍선만으로 계속할 수 있다. */
function runner(el: HTMLElement, scene: THREE.Scene, camera: (w: number, h: number) => THREE.PerspectiveCamera, tick: (t: number, dt: number) => boolean, onLost: (lost: boolean) => void = () => {}) {
  let r: THREE.WebGLRenderer
  try { r = shared ??= new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' }) } catch { return null }
  let cam = camera(1, 1), last = 0, frame = 0, slow = 0
  let ratio = Math.min(2, devicePixelRatio)
  r.shadowMap.enabled = true
  r.shadowMap.type = THREE.PCFShadowMap
  r.shadowMap.autoUpdate = false
  r.shadowMap.needsUpdate = true
  r.domElement.setAttribute('aria-hidden', 'true')
  el.prepend(r.domElement)
  const lost = () => onLost(true), back = () => { onLost(false); r.shadowMap.needsUpdate = true }
  r.domElement.addEventListener('webglcontextlost', lost)
  r.domElement.addEventListener('webglcontextrestored', back)
  const resize = () => {
    if (!el.clientWidth || !el.clientHeight) return
    r.setPixelRatio(ratio)
    r.setSize(el.clientWidth, el.clientHeight)
    cam = camera(el.clientWidth, el.clientHeight)
  }
  const watch = new ResizeObserver(resize)
  watch.observe(el)
  resize()
  const loop = (ms: number) => {
    frame = requestAnimationFrame(loop)
    const gap = ms - last
    if (gap < 30) return // 초당 30장이면 충분하고 배터리를 아낀다
    last = ms
    // 느린 기기에서는 해상도를 낮춘다
    slow = gap > 50 && gap < 1000 ? slow + 1 : 0
    if (slow > 15 && ratio > 1) { ratio = 1; resize() }
    if (tick(ms / 1000, Math.min(.1, gap / 1000))) r.shadowMap.needsUpdate = true
    r.render(scene, cam)
  }
  frame = requestAnimationFrame(loop)
  return {
    redraw: () => { r.shadowMap.needsUpdate = true },
    dispose: () => {
      cancelAnimationFrame(frame)
      watch.disconnect()
      r.domElement.removeEventListener('webglcontextlost', lost)
      r.domElement.removeEventListener('webglcontextrestored', back)
      r.domElement.remove()
      clear(scene)
    },
  }
}

const wiggle = (g: THREE.Group, t: number, excited: boolean) => {
  const { body, phase } = g.userData
  if (excited) { body.position.y = Math.abs(Math.sin(t * 7 + phase)) * .2; body.rotation.z = Math.sin(t * 7 + phase) * .06 }
  else { const b = Math.sin(t * 2 + phase) * .015; body.scale.set(1 - b, 1 + b, 1 - b) }
}

export function titleStage(el: HTMLElement): () => void {
  const { scene, actors } = titleSet(), still = calm()
  const run = runner(el, scene, (w, h) => {
    const c = new THREE.PerspectiveCamera(28, w / h, .1, 100)
    // 화면이 납작하면 뒤로 물러나 세 명이 모두 보이게 한다
    c.position.set(0, 1.9, Math.max(14.2, 6.9 / c.aspect)); c.lookAt(0, 1.3, 0)
    return c
  }, t => { if (!still) actors.forEach(a => wiggle(a, t, a.userData.signal === 3)); return false })
  return () => run?.dispose()
}

const IDLE: Mood[] = ['phone', 'sleep', 'calm'] // doingOf의 순서와 같다
const moodOf = (s: SeatView): Mood => s.signal === 3 ? 'excited' : s.signal === 2 ? 'curious' : s.signal === 1 ? 'calm' : IDLE[s.who! % 3]
const typeOf = (cues: string[]) => cues.some(c => /후드|노트북|사원증/.test(c)) ? 'tech' : cues.some(c => /대학|전공|태블릿/.test(c)) ? 'student' : cues.some(c => /환승|노선/.test(c)) ? 'transfer' : cues.some(c => /목베개|뜨개|소설/.test(c)) ? 'far' : 'suit'
type Actor = { group: THREE.Group; look: string; goal: THREE.Vector3; excited: boolean }

export function carStage(el: HTMLElement, line: string, onFlat: (flat: boolean) => void) {
  const { scene, view3 } = carSet(themeOf(line)), still = calm()
  const actors = new Map<string, Actor>()
  let leaving: { group: THREE.Group; age: number }[] = []
  let speed = 0, target = 0, jolt = 0
  const run = runner(el, scene, carCamera, (t, dt) => {
    if (still) { for (const a of actors.values()) a.group.position.copy(a.goal); return false }
    let moved = false
    speed += (target - speed) * Math.min(1, dt * 3)
    view3.offset.x += speed * dt * .06
    jolt = Math.max(0, jolt - dt * 1.4)
    scene.position.x = Math.sin(t * 38) * jolt * .22
    scene.rotation.z = Math.sin(t * 1.4) * .004 * speed + jolt * .03
    for (const { group, goal, excited } of actors.values()) {
      if (group.position.distanceToSquared(goal) > .0004) { group.position.lerp(goal, Math.min(1, dt * 9)); moved = true }
      const size = group.userData.size
      if (group.scale.x < size) { group.scale.setScalar(Math.min(size, group.scale.x + dt * 5)); moved = true }
      wiggle(group, t, excited)
    }
    // 내리는 승객: 폴짝 일어나 문 쪽으로 총총 나간다
    leaving = leaving.filter(x => {
      x.age += dt; moved = true
      const { group } = x
      group.position.y = Math.abs(Math.sin(x.age * 9)) * .45
      group.position.x -= Math.sign(group.position.x) * dt * (x.age < .3 ? 4 : 0)
      group.position.z += dt * (x.age < .3 ? 0 : 9)
      if (x.age < 1.4) return true
      scene.remove(group); discard(group)
      return false
    })
    return moved
  }, onFlat)
  if (!run) onFlat(true)

  function put(key: string, kid: Kid, at: [number, number, number], size = 1, turn = 0, excited = false, seen = new Set<string>()) {
    seen.add(key)
    const look = JSON.stringify(kid), old = actors.get(key), goal = new THREE.Vector3(...at)
    if (old?.look === look) { old.goal = goal; old.excited = excited; return }
    const group = person(kid)
    group.position.copy(old?.group.position ?? goal)
    group.rotation.y = turn
    group.scale.setScalar(old || still || !actors.size ? size : .3)
    group.userData.size = size
    if (old) { scene.remove(old.group); discard(old.group) }
    scene.add(group)
    actors.set(key, { group, look, goal, excited })
  }

  return {
    sync(view: PlayerView, moving: boolean) {
      target = moving ? 1 : 0
      if (!run) return
      const seen = new Set<string>(), { player } = view
      for (const s of view.seats) {
        if (s.kind === 'priority' || s.who === null || s.who < 0) continue
        put(`p${s.who}`, { id: s.who, mood: s.guest && !s.signal ? 'happy' : moodOf(s), cues: s.cues, guest: s.guest, type: typeOf(s.cues), tilt: -.78, big: true }, [s.row ? SIDE : -SIDE, 0, Z(s.slot)], 1, s.row ? -TURN : TURN, s.signal === 3, seen)
      }
      view.slotCounts.forEach((count, slot) => {
        const here = player.seat === null && player.slot === slot, others = count - +here
        if (slot) for (let i = 0; i < others; i++) {
          put(`s${slot}:${i}`, { id: slot * 5 + i * 3, mood: i ? 'phone' : 'calm', cues: [], type: ['suit', 'transfer', 'tech', 'student'][(slot + i) % 4], standing: true, hold: i === 0, tilt: -.7 },
            [(i ? .55 : -.55) * (here ? 1.15 : 1), 0, Z(slot)], .74, i ? .3 : -.3, false, seen)
        }
        if (here) put('me', { id: 0, mood: 'hero', cues: [], hero: true, standing: true, hold: true, tilt: -.7 }, [others ? .35 : 0, 0, Z(slot) + .12], 1.05, 0, false, seen)
      })
      const mine = view.seats.find(s => s.seat === player.seat)
      if (mine) put('me', { id: 0, mood: 'hero', cues: [], hero: true, tilt: -.78, big: true }, mine.kind === 'priority' ? [-1.7, 0, -5.1] : [mine.row ? SIDE : -SIDE, 0, Z(mine.slot)], 1, mine.kind === 'priority' ? 0 : mine.row ? -TURN : TURN, false, seen)
      // 양보를 기다리는 분은 내 자리 앞에 선다. 자리를 받으면 같은 key로 이어져 좌석으로 옮겨 앉는다
      if (mine && view.visitor) put(`p${view.visitor.who}`, { id: view.visitor.who, mood: 'calm', cues: [], guest: view.visitor.guest, standing: true, hold: true, tilt: -.7 }, [GUEST_X * (mine.row ? 1 : -1), 0, Z(mine.slot) + .3], 1.05, mine.row ? .5 : -.5, false, seen)
      for (const [key, a] of actors) {
        if (seen.has(key)) continue
        actors.delete(key)
        if (key[0] === 'p' && !still) leaving.push({ group: a.group, age: 0 })
        else { scene.remove(a.group); discard(a.group) }
      }
      run.redraw()
    },
    shake() { jolt = 1 },
    dispose() { run?.dispose() },
  }
}
