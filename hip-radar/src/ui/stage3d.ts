import * as THREE from 'three'
import type { PlayerView, SeatView } from '../game/radar.ts'
import { discard, person, type Kid } from './figures.ts'
import type { Mood } from './paint.ts'
import { BACK, carSet, FRONT, titleSet, X } from './sets.ts'

const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches

/** 객차가 화면에 꽉 차게 보이는 카메라 */
export function carCamera(w: number, h: number): THREE.PerspectiveCamera {
  const c = new THREE.PerspectiveCamera(13, w / h, 1, 200), half = Math.tan(6.5 * Math.PI / 180), tilt = .66
  const d = Math.max(8.35 / 2 / half / c.aspect, 7.5 / 2 / half)
  c.position.set(0, 1.25 + Math.sin(tilt) * d, 2.95 + Math.cos(tilt) * d)
  c.lookAt(0, 1.25, 2.95)
  c.updateMatrixWorld()
  return c
}
/** 좌석과 칸이 화면의 어디에 있는지(px). 버튼은 44px보다 좁아지지 않는다. */
export function spots(w: number, h: number) {
  const camera = carCamera(w, h)
  const at = (x: number, y: number, z: number) => { const v = new THREE.Vector3(x, y, z).project(camera); return { x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h } }
  const seat = (row: 0 | 1, slot: number) => {
    const z = row ? FRONT : BACK, head = at(X(slot), 2.3, z), feet = at(X(slot), 0, z + .7)
    const pitch = Math.max(44, at(X(slot) + 1.06, 1, z).x - at(X(slot), 1, z).x)
    const left = Math.min(Math.max(0, w / 2 + (slot - 4.5) * pitch), w - pitch)
    return { left, top: head.y, width: pitch, height: feet.y - head.y, headX: head.x - left }
  }
  return { seat, slot: (slot: number) => at(X(slot) + .15, .75, 3.9) }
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
const typeOf = (cues: string[]) => cues.some(c => /후드|노트북|사원증/.test(c)) ? 'tech' : cues.some(c => /대학|전공|태블릿/.test(c)) ? 'student' : cues.some(c => /환승|노선/.test(c)) ? 'transfer' : 'suit'
type Actor = { group: THREE.Group; look: string; goal: THREE.Vector3; excited: boolean }

export function carStage(el: HTMLElement, onFlat: (flat: boolean) => void) {
  const { scene, straps, view3 } = carSet(), still = calm()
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
    straps.forEach((s, i) => { s.rotation.z = Math.sin(t * 1.8 + i * .4) * .1 * speed + jolt * .8 })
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
      group.position.x += dt * (x.age < .25 ? 0 : 8)
      group.position.z += dt * (x.age < .3 ? 3 : 0)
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
        put(`p${s.who}`, { id: s.who, mood: moodOf(s), cues: s.cues, type: typeOf(s.cues) }, [X(s.slot), 0, s.row ? FRONT : BACK], 1, 0, s.signal === 3, seen)
      }
      view.slotCounts.forEach((count, slot) => {
        const here = player.seat === null && player.slot === slot, others = count - +here
        if (slot) for (let i = 0; i < others; i++) {
          put(`s${slot}:${i}`, { id: slot * 5 + i * 3, mood: i ? 'phone' : 'calm', cues: [], type: ['suit', 'transfer', 'tech', 'student'][(slot + i) % 4], standing: true, hold: i === 0 },
            [X(slot) + (count > 1 ? (i ? .27 : -.23) : 0), 0, 2.75 + i * .35], .88, i ? .35 : -.35, false, seen)
        }
        if (here) put('me', { id: 0, mood: 'hero', cues: [], hero: true, standing: true, hold: true }, [X(slot) + (others ? .2 : 0), 0, 3.55], 1.14, 0, false, seen)
      })
      const mine = view.seats.find(s => s.seat === player.seat)
      if (mine) put('me', { id: 0, mood: 'hero', cues: [], hero: true }, mine.kind === 'priority' ? [X(1), 0, 3.4] : [X(mine.slot), 0, mine.row ? FRONT : BACK], 1.08, 0, false, seen)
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
