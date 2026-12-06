import * as THREE from 'three'

// 종료 연출 3D 장면 (Three.js). 단위는 미터, 골문 가운데 아래가 원점, 골문은 -z 쪽, 페널티 스폿은 +z 쪽.
// 페널티 스폿의 공이 휘어 날아가 골망을 출렁이게 하고 그물 안에 떨어진다 (골 순간 HIT_TIME 초)

const GOAL_W = 5.2
const GOAL_H = 2.3
const GOAL_D = 1.7
const BALL_R = 0.24
export const HIT_TIME = 3.9

const ease = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x))
const seg = (t: number, a: number, b: number) => ease((t - a) / (b - a))

// 축구공 무늬: 정이십면체 꼭짓점 12곳에 검은 오각형 (진짜 축구공 배치)
function ballTexture() {
  const W = 512
  const H = 256
  const c = document.createElement('canvas')
  c.width = W
  c.height = H
  const g = c.getContext('2d')!
  const img = g.createImageData(W, H)
  const p = (1 + Math.sqrt(5)) / 2
  const verts = [
    [-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
    [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1],
  ].map((v) => new THREE.Vector3(...v).normalize())
  // 꼭짓점마다 이웃 5개 쪽으로 오각형 변을 만든다
  const edges = verts.map((v) =>
    verts
      .filter((n) => n !== v && n.dot(v) > 0.4)
      .map((n) => n.clone().sub(v.clone().multiplyScalar(n.dot(v))).normalize()),
  )
  const d = new THREE.Vector3()
  for (let y = 0; y < H; y++) {
    const th = (y / H) * Math.PI
    for (let x = 0; x < W; x++) {
      const ph = (x / W) * Math.PI * 2
      d.set(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph))
      let best = 0
      let bi = 0
      verts.forEach((v, i) => {
        const k = d.dot(v)
        if (k > best) {
          best = k
          bi = i
        }
      })
      // 오각형 안쪽까지의 여유 (음수면 바깥)
      const m = Math.min(...edges[bi].map((e) => 0.36 * best - d.dot(e)))
      // 육각형 사이 이음선: 두 번째로 가까운 꼭짓점과 거리가 비슷한 곳
      let second = 0
      verts.forEach((v, i) => {
        if (i !== bi) second = Math.max(second, d.dot(v))
      })
      const seam = Math.abs(best - second) < 0.012
      const v = m > 0 ? 25 : seam ? 150 : 245
      const o = (y * W + x) * 4
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v
      img.data[o + 3] = 255
    }
  }
  g.putImageData(img, 0, 0)
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = THREE.SRGBColorSpace
  return t
}

// 잔디: 깎은 줄무늬 + 미세한 잡음
function grassTexture() {
  const c = document.createElement('canvas')
  c.width = 256
  c.height = 256
  const g = c.getContext('2d')!
  for (let i = 0; i < 8; i++) {
    g.fillStyle = i % 2 ? '#2c8a46' : '#257a3d'
    g.fillRect(0, i * 32, 256, 32)
  }
  for (let i = 0; i < 4000; i++) {
    g.fillStyle = `rgba(${Math.random() < 0.5 ? '0,0,0' : '255,255,255'},0.05)`
    g.fillRect(Math.random() * 256, Math.random() * 256, 1, 2)
  }
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.repeat.set(6, 6)
  t.colorSpace = THREE.SRGBColorSpace
  t.anisotropy = 8
  return t
}

// 부드러운 동그란 그림자
function shadowTexture() {
  const c = document.createElement('canvas')
  c.width = c.height = 64
  const g = c.getContext('2d')!
  const r = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  r.addColorStop(0, 'rgba(0,0,0,0.55)')
  r.addColorStop(1, 'rgba(0,0,0,0)')
  g.fillStyle = r
  g.fillRect(0, 0, 64, 64)
  return new THREE.CanvasTexture(c)
}

export function playScene(canvas: HTMLCanvasElement): () => void {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.outputColorSpace = THREE.SRGBColorSpace

  const scene = new THREE.Scene()
  // 밤하늘: 위는 짙은 남색, 지평선 쪽은 조명에 밝아진다
  const sky = document.createElement('canvas')
  sky.width = 2
  sky.height = 256
  const sg = sky.getContext('2d')!
  const grad = sg.createLinearGradient(0, 0, 0, 256)
  grad.addColorStop(0, '#040a18')
  grad.addColorStop(0.7, '#10264a')
  grad.addColorStop(1, '#2a4a6e')
  sg.fillStyle = grad
  sg.fillRect(0, 0, 2, 256)
  const skyTex = new THREE.CanvasTexture(sky)
  skyTex.colorSpace = THREE.SRGBColorSpace
  scene.background = skyTex
  scene.fog = new THREE.Fog('#06121f', 18, 45)
  const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 100)

  scene.add(new THREE.HemisphereLight('#dfefff', '#1c4a2a', 1.6))
  const sun = new THREE.DirectionalLight('#fff6e0', 2.2)
  sun.position.set(-6, 12, 8)
  scene.add(sun)

  // 잔디와 하얀 선 (골라인·골 에어리어·페널티 박스·페널티 스폿)
  const grass = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({ map: grassTexture(), roughness: 1 }))
  grass.rotation.x = -Math.PI / 2
  scene.add(grass)
  const lineMat = new THREE.MeshBasicMaterial({ color: '#f4f4f0' })
  const line = (w: number, d: number, x: number, z: number) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), lineMat)
    m.rotation.x = -Math.PI / 2
    m.position.set(x, 0.005, z)
    scene.add(m)
  }
  line(40, 0.08, 0, 0)
  line(0.08, 3, -4.6, 1.5); line(0.08, 3, 4.6, 1.5); line(9.28, 0.08, 0, 3) // 골 에어리어
  line(0.08, 9, -10, 4.5); line(0.08, 9, 10, 4.5); line(20.08, 0.08, 0, 9) // 페널티 박스
  const spot = new THREE.Mesh(new THREE.CircleGeometry(0.12, 20), lineMat)
  spot.rotation.x = -Math.PI / 2
  spot.position.set(0, 0.006, 7.5)
  scene.add(spot)

  // 관중석 불빛: 멀리 반짝이는 점들 + 조명탑
  const crowdPts = new Float32Array(1500 * 3)
  for (let i = 0; i < 1500; i++) {
    crowdPts[i * 3] = (Math.random() - 0.5) * 50
    crowdPts[i * 3 + 1] = 1 + Math.random() * 9
    crowdPts[i * 3 + 2] = -14 - Math.random() * 6
  }
  const crowdGeo = new THREE.BufferGeometry()
  crowdGeo.setAttribute('position', new THREE.BufferAttribute(crowdPts, 3))
  const crowd = new THREE.Points(crowdGeo, new THREE.PointsMaterial({ color: '#ffe9b0', size: 0.09, transparent: true, opacity: 0.7 }))
  scene.add(crowd)
  const stand = new THREE.Mesh(new THREE.PlaneGeometry(60, 12), new THREE.MeshBasicMaterial({ color: '#0d1c2e' }))
  stand.position.set(0, 5, -20.5)
  scene.add(stand)
  // 조명탑: 퍼지는 빛 번짐
  const glowC = document.createElement('canvas')
  glowC.width = glowC.height = 128
  const gg = glowC.getContext('2d')!
  const rg = gg.createRadialGradient(64, 64, 0, 64, 64, 64)
  rg.addColorStop(0, 'rgba(255,255,240,1)')
  rg.addColorStop(0.15, 'rgba(255,250,220,0.8)')
  rg.addColorStop(1, 'rgba(255,240,200,0)')
  gg.fillStyle = rg
  gg.fillRect(0, 0, 128, 128)
  const glowTex = new THREE.CanvasTexture(glowC)
  for (const x of [-14, -5, 5, 14]) {
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, blending: THREE.AdditiveBlending, depthWrite: false }))
    glow.position.set(x, 13, -19)
    glow.scale.setScalar(5)
    scene.add(glow)
  }

  // 골대: 원통 기둥 + 그물 (뒤·옆·위). 뒤 그물은 공이 맞으면 출렁인다
  const postMat = new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 0.3, roughness: 0.25 })
  const post = (len: number, pos: [number, number, number], rot: [number, number, number]) => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, len, 16), postMat)
    m.position.set(...pos)
    m.rotation.set(...rot)
    scene.add(m)
  }
  post(GOAL_H, [-GOAL_W / 2, GOAL_H / 2, 0], [0, 0, 0])
  post(GOAL_H, [GOAL_W / 2, GOAL_H / 2, 0], [0, 0, 0])
  post(GOAL_W + 0.14, [0, GOAL_H, 0], [0, 0, Math.PI / 2])
  const netMat = new THREE.MeshBasicMaterial({ color: '#ffffff', wireframe: true, transparent: true, opacity: 0.45 })
  const backNet = new THREE.Mesh(new THREE.PlaneGeometry(GOAL_W, GOAL_H, 36, 16), netMat)
  backNet.position.set(0, GOAL_H / 2, -GOAL_D)
  scene.add(backNet)
  const netBase = (backNet.geometry.attributes.position.array as Float32Array).slice()
  for (const s of [-1, 1]) {
    const side = new THREE.Mesh(new THREE.PlaneGeometry(GOAL_D, GOAL_H, 12, 16), netMat)
    side.rotation.y = Math.PI / 2
    side.position.set((s * GOAL_W) / 2, GOAL_H / 2, -GOAL_D / 2)
    scene.add(side)
  }
  const top = new THREE.Mesh(new THREE.PlaneGeometry(GOAL_W, GOAL_D, 36, 12), netMat)
  top.rotation.x = Math.PI / 2
  top.position.set(0, GOAL_H, -GOAL_D / 2)
  scene.add(top)

  const shadowTex = shadowTexture()
  const blob = (size: number) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false }))
    m.rotation.x = -Math.PI / 2
    m.position.y = 0.01
    scene.add(m)
    return m
  }

  // 공
  const ball = new THREE.Mesh(
    new THREE.SphereGeometry(BALL_R, 48, 32),
    new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: 0.45, metalness: 0.05 }),
  )
  scene.add(ball)
  const ballShadow = blob(BALL_R * 3)

  // ===== 움직임 =====
  const start = performance.now()
  const vel = new THREE.Vector3()
  const pos = new THREE.Vector3()
  let phase: 'flight' | 'free' = 'flight'
  let last = 0
  let netHit = -1
  const netHitAt = new THREE.Vector2()
  const spinAxis = new THREE.Vector3(1, 0.3, 0).normalize()
  let spin = 0

  // 날아가는 길: 출발 → 도착을 잇는 휘는 곡선 (옆으로 휘고 위로 뜬다)
  const flight = { t0: 2.5, t1: HIT_TIME, from: new THREE.Vector3(0, BALL_R, 7.5), to: new THREE.Vector3(1.45, 1.55, -GOAL_D + BALL_R), bend: -1.1, lift: 0.9 }
  const flightAt = (s: number, out: THREE.Vector3) => {
    out.lerpVectors(flight.from, flight.to, s)
    out.x += flight.bend * Math.sin(Math.PI * s) * (1 - s)
    out.y += flight.lift * Math.sin(Math.PI * s)
    return out
  }

  const camFrom = new THREE.Vector3(3.2, 1.5, 11.5)
  const camTo = new THREE.Vector3(1.6, 1.6, 5.2)
  const look = new THREE.Vector3()
  const lookFrom = new THREE.Vector3(0, 0.9, 6.5)
  const lookTo = new THREE.Vector3(0.6, 1.2, -0.5)

  ball.position.copy(flight.from)

  let raf = 0
  const frame = () => {
    raf = requestAnimationFrame(frame)
    const t = (performance.now() - start) / 1000
    const dt = Math.min(0.05, t - last)
    last = t

    // 공
    if (t >= flight.t0 && phase === 'flight') {
      const s = Math.min(1, (t - flight.t0) / (flight.t1 - flight.t0))
      flightAt(s, pos)
      ball.position.copy(pos)
      spin += dt * 22
      if (s >= 1) {
        phase = 'free'
        // 도착 순간의 속도로 이어서 물리 계산
        flightAt(0.98, vel)
        vel.subVectors(pos, vel).divideScalar(0.02 * (flight.t1 - flight.t0))
        vel.multiplyScalar(0.18) // 그물이 받아 준다
        vel.z = -0.6
        netHit = t
        netHitAt.set(pos.x, pos.y)
      }
    } else if (phase === 'free') {
      vel.y -= 9.8 * dt
      ball.position.addScaledVector(vel, dt)
      if (ball.position.y < BALL_R) {
        ball.position.y = BALL_R
        vel.y = Math.abs(vel.y) * 0.55
        vel.x *= 0.85
        vel.z *= 0.85
      }
      if (ball.position.z < -GOAL_D + BALL_R) {
        ball.position.z = -GOAL_D + BALL_R
        vel.z = Math.abs(vel.z) * 0.2
      }
      spin += dt * vel.length() * 4
    }
    ball.quaternion.setFromAxisAngle(spinAxis, spin)
    ballShadow.position.set(ball.position.x, 0.012, ball.position.z)
    ballShadow.scale.setScalar(1 / (1 + (ball.position.y - BALL_R) * 0.8))
    ;(ballShadow.material as THREE.MeshBasicMaterial).opacity = 1 / (1 + (ball.position.y - BALL_R) * 0.6)

    // 그물 출렁임: 맞은 자리를 중심으로 뒤로 밀렸다가 흔들리며 돌아온다
    if (netHit > 0) {
      const k = t - netHit
      const amp = 0.55 * Math.exp(-k * 2.2) * Math.cos(k * 14)
      const arr = backNet.geometry.attributes.position.array as Float32Array
      for (let i = 0; i < arr.length; i += 3) {
        const dx = netBase[i] - netHitAt.x
        const dy = netBase[i + 1] + GOAL_H / 2 - netHitAt.y
        arr[i + 2] = netBase[i + 2] - amp * Math.exp(-(dx * dx + dy * dy) / 0.9)
      }
      backNet.geometry.attributes.position.needsUpdate = true
    }

    // 카메라: 페널티 스폿 뒤에서 골문 쪽으로 다가가며 공을 따라간다. 맞는 순간 흔들림
    const c = seg(t, 2.3, 4.2)
    camera.position.lerpVectors(camFrom, camTo, c)
    look.lerpVectors(lookFrom, lookTo, c)
    if (t > flight.t0 && t < HIT_TIME + 0.4) look.lerp(ball.position, 0.25)
    const hit = t - HIT_TIME
    if (hit > 0 && hit < 0.6) {
      const a = 0.08 * (1 - hit / 0.6)
      camera.position.x += (Math.random() - 0.5) * a
      camera.position.y += (Math.random() - 0.5) * a
    }
    if (t > HIT_TIME + 0.6) camera.position.x += Math.sin((t - HIT_TIME - 0.6) * 0.5) * 0.35 // 천천히 둘러보기
    camera.lookAt(look)

    renderer.render(scene, camera)
  }

  const resize = () => {
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    // 세로 화면에서도 골문 너비가 다 보이게 시야를 넓힌다
    camera.fov = w / h < 0.7 ? 62 : 48
    camera.updateProjectionMatrix()
  }
  resize()
  window.addEventListener('resize', resize)
  frame()

  return () => {
    cancelAnimationFrame(raf)
    window.removeEventListener('resize', resize)
    renderer.dispose()
    scene.traverse((o) => {
      const m = o as THREE.Mesh
      m.geometry?.dispose()
      const mat = m.material as THREE.Material | undefined
      mat?.dispose()
    })
  }
}
