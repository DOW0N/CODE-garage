"""붕어빵 아케이드 캐릭터 7종을 모델링해 assets/characters/<id>.glb 로 내보낸다.

실행:  blender -b -P tools/build_characters.py     (또는 pip install bpy 후 python tools/build_characters.py)

좌표는 게임과 같은 Y-up, +Z 정면으로 적고 Blender 에 넣을 때만 Z-up 으로 바꾼다.
머리 꼭대기를 1.0 으로 잡고 만든 뒤, 귀·깃털까지 합친 전체 키가 1.0 이 되게 줄여서 내보낸다.
재질 이름(skin, shirt, shorts, face)과 얼굴 판의 범위(FACE)는 index.html 과 맞춰져 있다.
"""
import math
import os
import bpy
import numpy as np
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'characters')
MAX_TRIS = 8000
FPS = 30
MATS = ['skin', 'shirt', 'shorts', 'face']
FACE = (-0.30, 0.30, 0.52, 0.94)  # 얼굴 텍스처가 덮는 x, y 범위
HEAD_C, HEAD_R = np.array([0, 0.725, 0]), np.array([0.365, 0.275, 0.3])


def rgb(h):
    """sRGB 0xRRGGBB → 선형 색 (glTF 정점 색은 선형이다)"""
    c = np.array([h >> 16 & 255, h >> 8 & 255, h & 255]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------- 기본 도형: 모두 (정점 배열, 면 목록, uv 배열) 을 돌려준다 ----------
def grid_faces(rows, cols):
    return [(r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c)
            for r in range(rows - 1) for c in range(cols - 1)]


def head_point(d, f=1.0):
    """방향 d 쪽 머리 표면. 살짝 네모난 타원에 볼살을 붙인 모양"""
    d = np.asarray(d, float)
    d = d / (np.abs(d) ** 2.12).sum(-1, keepdims=True) ** (1 / 2.12)
    p = d * HEAD_R * f
    p[..., 0] *= 1 + 0.07 * smooth(0.1, -0.7, d[..., 1])
    return p + HEAD_C


def sphere_dirs(seg, rings, top=0.0, bottom=math.pi):
    th = np.linspace(top, bottom, rings + 1)[:, None]
    ph = np.linspace(0, 2 * math.pi, seg + 1)[None, :]
    return np.stack([np.sin(th) * np.sin(ph), np.cos(th) * np.ones_like(ph), np.sin(th) * np.cos(ph)], -1)


def ball(c, r, seg=16, rings=10, rot=(0, 0, 0)):
    d = sphere_dirs(seg, rings).reshape(-1, 3) * r
    d = d @ np.array(Euler(rot).to_matrix()).T
    return d + np.array(c), grid_faces(rings + 1, seg + 1), None


def catmull(pts, n):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for u in np.linspace(0, len(pts) - 1, n):
        i = min(int(u), len(pts) - 2)
        t = u - i
        a, b, c, d = P[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def tube(pts, radii, seg=12, n=12, flat=1.0, closed=False, caps=3, side=(1, 0, 0)):
    """점을 따라 휘어지는 관. 양 끝은 반구로 닫는다. flat 은 side 와 수직인 쪽 두께 비율"""
    if closed:
        path = np.array(pts, float)
        rad = np.full(len(path), float(radii))
        tan = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    else:
        path = catmull(pts, n)
        rad = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii)
        tan = np.gradient(path, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    u = np.array(side, float)
    rows = []
    for p, t, r in zip(path, tan, rad):
        u = u - t * (u @ t)
        u /= np.linalg.norm(u)
        rows.append((p, t, u, np.cross(t, u), r))
    if not closed:
        a = [k / caps * math.pi / 2 for k in range(caps)]
        p, t, uu, w, r = rows[0]
        head = [(p - t * r * math.cos(x), t, uu, w, max(r * math.sin(x), 1e-6)) for x in a]
        p, t, uu, w, r = rows[-1]
        tail = [(p + t * r * math.cos(x), t, uu, w, max(r * math.sin(x), 1e-6)) for x in a[::-1]]
        rows = head + rows + tail
    else:
        rows.append(rows[0])
    ph = np.linspace(0, 2 * math.pi, seg + 1)
    v = np.array([[p + (uu * math.cos(x) + w * math.sin(x) * flat) * r for x in ph] for p, t, uu, w, r in rows])
    f = grid_faces(len(rows), seg + 1)
    return v.reshape(-1, 3), f, None


def lathe(profile, seg=24, n=14, sz=0.92, arc=math.pi, tile=0.1):
    """세로 단면 (반지름, y) 를 돌려 만든 몸통. arc 는 정면에서 좌우로 감싸는 각도"""
    prof = catmull(profile, n)
    ph = np.linspace(-arc, arc, seg + 1)
    v = np.array([[(r * math.sin(a), y, r * math.cos(a) * sz) for a in ph] for r, y in prof])
    uv = np.array([[((a + math.pi) / (2 * math.pi) * 12, y / tile) for a in ph] for _, y in prof])
    return v.reshape(-1, 3), grid_faces(n, seg + 1), uv.reshape(-1, 2)


# ---------- 조립 ----------
class Character:
    def __init__(self):
        self.v, self.f, self.uv, self.col, self.mat, self.w = [], [], [], [], [], []
        self.n = 0

    def add(self, shape, color, bone='head', mat='skin'):
        """color: 0xRRGGBB 또는 정점→색 함수, bone: 뼈 이름 또는 정점→{뼈: 무게} 함수"""
        v, f, uv = shape
        v = np.asarray(v, float)
        # 바깥을 보게 면 방향을 맞춘다 (부호 있는 부피가 음수면 뒤집혀 있다)
        vol = sum(np.dot(v[q[0]], np.cross(v[q[i]], v[q[i + 1]])) for q in f for i in range(1, len(q) - 1)) if mat != 'face' and uv is None else 1
        if vol < 0:
            f = [q[::-1] for q in f]
        # 극점과 이음매의 겹친 정점을 합쳐 이음새 없이 매끈한 법선을 얻는다. uv 는 면 모서리마다 따로 둔다
        uv = np.zeros((len(v), 2)) if uv is None else uv
        _, first, to = np.unique(np.round(v, 4), axis=0, return_index=True, return_inverse=True)
        v, to = v[first], to.ravel()
        for q in f:
            keep = [i for k, i in enumerate(q) if to[i] != to[q[k - 1]]]
            if len(keep) > 2:
                self.f.append(tuple(int(to[i]) + self.n for i in keep))
                self.uv += [uv[i] for i in keep]
                self.mat.append(MATS.index(mat))
        self.v.append(v)
        self.col.append(color(v) if callable(color) else np.tile(rgb(color), (len(v), 1)))
        self.w += [bone(p) if callable(bone) else {bone: 1.0} for p in v]
        self.n += len(v)

    def pair(self, make, color, bone='head', mat='skin'):
        """make(+1), make(-1) 로 왼쪽(+X)·오른쪽 도형을 만든다"""
        for s, side in ((1, '.L'), (-1, '.R')):
            self.add(make(s), color, bone(s, side) if callable(bone) else bone, mat)


def mesh_of(shapes):
    v, f, n = [], [], 0
    for sv, sf, _ in shapes:
        vol = sum(np.dot(sv[q[0]], np.cross(sv[q[i]], sv[q[i + 1]])) for q in sf for i in range(1, len(q) - 1))
        f += [tuple(i + n for i in (q if vol > 0 else q[::-1])) for q in sf]
        v.append(sv)
        n += len(sv)
    me = bpy.data.meshes.new('tmp')
    me.from_pydata(np.vstack(v).tolist(), [], f)
    return me


def fuse(shapes, tris, voxel=0.011, iters=10):
    """겹친 도형을 점토처럼 한 덩어리로 녹여 붙이고 매끈하게 다듬는다"""
    me = mesh_of(shapes)
    ob = bpy.data.objects.new('tmp', me)
    bpy.context.collection.objects.link(ob)
    m = ob.modifiers.new('r', 'REMESH')
    m.mode, m.voxel_size = 'VOXEL', voxel
    m = ob.modifiers.new('s', 'SMOOTH')
    m.factor, m.iterations = 0.6, iters
    count = lambda: sum(len(p.vertices) - 2 for p in ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)
    bpy.context.view_layer.update()
    ratio = tris / count()
    m = ob.modifiers.new('d', 'DECIMATE')
    m.ratio = min(1, ratio)
    bpy.context.view_layer.update()
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.array([v.co for v in e.vertices]), [tuple(p.vertices) for p in e.polygons], None
    bpy.data.objects.remove(ob)
    return out


def face_plate(targets):
    """머리와 주둥이 앞면에 딱 붙는 얇은 판. 눈·입·볼 홍조 텍스처가 여기에 그려진다"""
    vs, fs, n = [], [], 0
    for v, f, _ in targets:
        vs += [Vector(p) for p in v]
        fs += [tuple(i + n for i in q) for q in f]
        n += len(v)
    tree = BVHTree.FromPolygons(vs, fs)
    x0, x1, y0, y1 = FACE
    cols, rows = 21, 16
    idx, v, uv, f = {}, [], [], []
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + (x1 - x0) * c / (cols - 1), y0 + (y1 - y0) * r / (rows - 1)
            hit, nor, _, _ = tree.ray_cast(Vector((x, y, 2)), Vector((0, 0, -1)))
            if hit is None or abs(nor.z) < 0.12:
                continue
            idx[r, c] = len(v)
            v.append((x, y, hit.z + 0.004 / max(abs(nor.z), 0.4)))
            uv.append(((x - x0) / (x1 - x0), (y - y0) / (y1 - y0)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            q = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
            if all(k in idx for k in q):
                f.append(tuple(idx[k] for k in q))
    return np.array(v), f, np.array(uv)


# ---------- 공통 몸 ----------
SHOULDER, WRIST = np.array([0.125, 0.415, 0.0]), np.array([0.245, 0.255, 0.02])


def torso_w(p):
    s = float(smooth(0.2, 0.33, p[1]))
    return {'hips': 1 - s, 'spine': s}


def arm_w(s, side):
    def w(p):
        t = np.dot(p - SHOULDER * [s, 1, 1], (WRIST - SHOULDER) * [s, 1, 1]) / np.dot(WRIST - SHOULDER, WRIST - SHOULDER)
        a, h = float(smooth(-0.35, 0.1, t)), float(smooth(0.8, 1.1, t))
        return {'spine': 1 - a, 'upper_arm' + side: a * (1 - h), 'hand' + side: a * h}
    return w


def body(ch, fur, shoes, belly=None, hem=0.225):
    skin = lambda v: np.where((v[:, 2:3] > 0.02), rgb(belly or fur), rgb(fur))
    ch.add(lathe([(0.001, 0.135), (0.13, 0.15), (0.176, 0.215), (0.165, 0.3), (0.12, 0.4), (0.08, 0.47)], 16, 8), skin, torso_w)
    # 티셔츠: 밑단은 안으로 말아 두께가 보이게 한다
    ch.add(lathe([(0.168, hem + 0.012), (0.196, hem), (0.197, hem + 0.02), (0.186, 0.31), (0.152, 0.39), (0.1, 0.452), (0.075, 0.475)], 22, 11),
           0xFFFFFF, torso_w, 'shirt')
    ch.add(lathe([(0.001, 0.115), (0.1, 0.12), (0.165, 0.15), (0.186, 0.2), (0.182, 0.245), (0.165, 0.25)], 18, 8), 0xFFFFFF, 'hips', 'shorts')
    ch.pair(lambda s: lathe_leg(s, [(0.05, 0.1), (0.083, 0.085), (0.085, 0.1), (0.088, 0.19)]), 0xFFFFFF, lambda s, side: 'leg' + side, 'shorts')
    ch.pair(lambda s: tube([(s * 0.088, 0.06, 0), (s * 0.088, 0.13, 0)], [0.054, 0.056], 10, 2, caps=1), fur, lambda s, side: 'leg' + side)

    def shoe(s):
        v, f, _ = ball((s * 0.093, 0.045, 0.03), (0.07, 0.055, 0.1), 12, 8, (0, s * 0.15, 0))
        v[:, 1] = np.maximum(v[:, 1], 0)
        return v, f, None
    ch.pair(shoe, lambda v: np.where(v[:, 1:2] < 0.012, rgb(0xFFF8EC), rgb(shoes)), lambda s, side: 'leg' + side)

    # 팔: 짧은 원통에 손가락 없는 둥근 손
    ch.pair(lambda s: tube([SHOULDER * [s, 1, 1], (SHOULDER + WRIST) / 2 * [s, 1, 1], WRIST * [s, 1, 1]], [0.05, 0.047, 0.045], 10, 5, caps=1), fur, arm_w)
    hand = WRIST + (WRIST - SHOULDER) * 0.12
    ch.pair(lambda s: ball(hand * [s, 1, 1], (0.056, 0.06, 0.058), 13, 8), fur, arm_w)
    end = SHOULDER + (WRIST - SHOULDER) * 0.5

    def sleeve(s):
        a, b = SHOULDER * [s, 1, 1], end * [s, 1, 1]
        v, f, _ = tube([a, (a + b) / 2, b, b - (b - a) * 0.12], [0.062, 0.07, 0.073, 0.05], 14, 8, caps=2)
        t = (v - a) @ (b - a) / np.dot(b - a, b - a)
        uv = np.stack([np.tile(np.linspace(0, 4, 15), len(v) // 15), 4 - t], -1)
        return v, f, uv
    ch.pair(sleeve, 0xFFFFFF, arm_w, 'shirt')


def lathe_leg(s, prof):
    v, f, uv = lathe(prof, 14, 5, 1.0)
    return v + [s * 0.088, 0, 0], f, uv


def make_head(ch, fur, extra=(), paint=None, muzzle=None, tris=2300, beak=None):
    base = head_point(sphere_dirs(48, 32).reshape(-1, 3)), grid_faces(33, 49), None
    head = fuse([base, *extra], tris)
    ch.add(head, paint or fur)
    plate = [head]
    if muzzle:
        c, r, color = muzzle
        m = ball(c, r, 24, 14)
        ch.add(m, color)
        plate.append(m)
    if beak:
        plate.append(beak)
    ch.add(face_plate(plate), 0xFFFFFF, 'head', 'face')


def patch(fur, pale, amount):
    """털색 위에 amount(정점)→0..1 만큼 밝은 색을 부드럽게 섞는다"""
    return lambda v: rgb(fur) + (rgb(pale) - rgb(fur)) * np.clip(amount(v), 0, 1)[:, None]


def cheeks(v):
    """앞쪽 아래 볼 두 덩이와 턱"""
    front = smooth(0.02, 0.12, v[:, 2])
    d = np.hypot((np.abs(v[:, 0]) - 0.14) / 0.2, (v[:, 1] - 0.585) / 0.115)
    return smooth(1.25, 0.75, d) * front


# ---------- 캐릭터 7종 ----------
def rabbit(ch):
    fur = 0xFFF1DF
    body(ch, fur, 0xF28FA5)
    # 귀를 옆으로 벌려 높이를 줄인다. 위로 곧게 세우면 키 1.0 에 맞추느라 머리와 몸이 작아진다
    ear = lambda s, r, z: tube([(s * 0.12, 0.92, z - 0.03), (s * 0.21, 1.03, z - 0.05), (s * 0.345, 1.085, z - 0.09)], r, 14, 10, 0.55)
    make_head(ch, fur, [ear(s, [0.06, 0.075, 0.055], 0) for s in (1, -1)], muzzle=((0, 0.625, 0.255), (0.085, 0.055, 0.06), 0xFFFBF4), tris=2800)
    ch.pair(lambda s: ear(s, [0.02, 0.046, 0.03], 0.026), 0xFFB3C4)
    ch.add(ball((0, 0.66, 0.31), (0.022, 0.016, 0.014), 12, 8), 0xF27F9B)
    ch.add(ball((0, 0.2, -0.19), (0.07, 0.07, 0.06), 14, 9), 0xFFFFFF, 'hips')


def bear(ch):
    fur = 0xEDB266
    body(ch, fur, 0x7A4E2E)
    make_head(ch, fur, [ball((s * 0.235, 0.955, -0.02), (0.088, 0.088, 0.055)) for s in (1, -1)],
              muzzle=((0, 0.625, 0.24), (0.115, 0.08, 0.095), 0xFFF0D8), tris=2700)
    ch.pair(lambda s: ball((s * 0.237, 0.957, 0.022), (0.052, 0.052, 0.026), 14, 8), 0xC98545)
    ch.add(ball((0, 0.667, 0.32), (0.034, 0.024, 0.022), 14, 8), 0x2E2422)
    ch.add(ball((0, 0.2, -0.18), (0.05, 0.05, 0.045), 12, 8), fur, 'hips')


def squirrel(ch):
    fur, pale = 0xFF9A55, 0xFFF0DA
    body(ch, fur, 0x8A5232, belly=pale, hem=0.292)  # 짧은 티셔츠 밑으로 크림색 배가 보인다
    ear = lambda s, r, z, top=1.09: tube([(s * 0.2, 0.9, z), (s * 0.235, 1.0, z), (s * 0.265, top, z)], r, 12, 9, 0.6)
    make_head(ch, fur, [ear(s, [0.085, 0.055, 0.016], -0.02) for s in (1, -1)], patch(fur, pale, cheeks),
              ((0, 0.625, 0.25), (0.09, 0.06, 0.07), pale), 2500)
    ch.pair(lambda s: ear(s, [0.04, 0.03, 0.01], 0.016, 1.05), pale)
    ch.pair(lambda s: tube([(s * 0.262, 1.06, -0.02), (s * 0.285, 1.12, -0.03), (s * 0.315, 1.15, -0.04)], [0.02, 0.014, 0.004], 8, 5), 0xC9682E)  # 귀 끝 털
    ch.add(ball((0, 0.657, 0.312), (0.024, 0.017, 0.015), 12, 8), 0x5A2E22)
    # 등 뒤에서 올라와 바깥으로 말리는 큰 꼬리
    path = [(0.0, 0.17, -0.16), (0.1, 0.16, -0.32), (0.24, 0.34, -0.38), (0.33, 0.6, -0.36), (0.35, 0.82, -0.36), (0.44, 0.95, -0.33), (0.55, 0.9, -0.3), (0.565, 0.77, -0.28)]
    tail = tube(path, [0.05, 0.11, 0.155, 0.175, 0.17, 0.15, 0.13, 0.095], 18, 24)
    ch.add(tail, patch(fur, 0xFFC78F, lambda v: smooth(0.2, 0.1, np.hypot(v[:, 0] - 0.58, v[:, 1] - 0.76))), 'hips')


def cat(ch):
    fur = 0xBFD4FA
    body(ch, fur, 0x6B7FC4)
    ear = lambda s, r, z, top=1.1: tube([(s * 0.21, 0.88, z), (s * 0.235, 0.98, z), (s * 0.255, top, z)], r, 14, 9, 0.5)
    make_head(ch, fur, [ear(s, [0.115, 0.075, 0.018], -0.01) for s in (1, -1)], muzzle=((0, 0.625, 0.25), (0.092, 0.058, 0.065), 0xFFFFFF), tris=2700)
    ch.pair(lambda s: ear(s, [0.06, 0.042, 0.01], 0.032, 1.055), 0xFFBBCB)
    ch.add(ball((0, 0.659, 0.311), (0.021, 0.015, 0.013), 12, 8), 0xF27F9B)
    ch.add(tube([(0, 0.18, -0.15), (-0.07, 0.17, -0.3), (-0.22, 0.24, -0.36), (-0.3, 0.38, -0.33), (-0.36, 0.47, -0.31)], [0.04, 0.042, 0.042, 0.042, 0.04], 12, 18),
           patch(fur, 0x7E95DB, lambda v: smooth(0.39, 0.41, v[:, 1])), 'hips')


def sheep(ch):
    fur = 0xFFE6CB
    body(ch, fur, 0x8C6A8E)
    make_head(ch, fur, muzzle=((0, 0.625, 0.25), (0.088, 0.056, 0.062), 0xFFF3E4), tris=1700)
    puffs = [(0, 0.94, 0.16, .11), (0.15, 0.925, 0.13, .1), (-0.15, 0.925, 0.13, .1), (0.27, 0.87, 0.05, .09), (-0.27, 0.87, 0.05, .09),
             (0.08, 1.0, 0.03, .12), (-0.1, 0.995, 0.02, .12), (0.21, 0.96, -0.05, .11), (-0.21, 0.96, -0.05, .11), (0, 0.97, -0.13, .13),
             (0.3, 0.79, -0.11, .1), (-0.3, 0.79, -0.11, .1), (0.17, 0.87, -0.21, .12), (-0.17, 0.87, -0.21, .12), (0, 0.79, -0.26, .12),
             (0.22, 0.7, -0.21, .11), (-0.22, 0.7, -0.21, .11), (0.09, 0.62, -0.24, .1), (-0.09, 0.62, -0.24, .1)]
    ch.add(fuse([ball(p[:3], (p[3],) * 3) for p in puffs], 1900, iters=4), 0xFFFFFF)
    ch.pair(lambda s: tube([(s * 0.31, 0.76, 0.02), (s * 0.395, 0.735, 0.03), (s * 0.445, 0.67, 0.04)], [0.032, 0.046, 0.032], 12, 8, 0.6, side=(0, 1, 0)), fur)
    ch.add(ball((0, 0.657, 0.306), (0.022, 0.014, 0.013), 12, 8), 0xE58F9E)
    ring = np.linspace(0, 2 * math.pi, 18, endpoint=False)
    gold = 0xB9803F
    ch.pair(lambda s: tube([(s * 0.135 + 0.082 * math.cos(a), 0.715 + 0.078 * math.sin(a), 0.312 - s * 0.03 * math.cos(a) - 0.012 * math.sin(a)) for a in ring], 0.0085, 5, closed=True, side=(0, 0, 1)), gold)
    ch.add(tube([(-0.054, 0.725, 0.34), (0, 0.737, 0.345), (0.054, 0.725, 0.34)], [0.0085] * 3, 6, 5, caps=2), gold)
    ch.pair(lambda s: tube([(s * 0.216, 0.72, 0.28), (s * 0.3, 0.725, 0.2), (s * 0.35, 0.735, 0.05)], [0.008] * 3, 6, 6, caps=2), gold)
    ch.add(ball((0, 0.21, -0.18), (0.055, 0.055, 0.05), 12, 8), 0xFFFFFF, 'hips')


def duck(ch):
    fur = 0xFFE98F
    body(ch, fur, 0x5FA8D8)
    up = ball((0, 0.632, 0.3), (0.125, 0.032, 0.095), 24, 12)
    ch.add(ball((0, 0.607, 0.285), (0.1, 0.024, 0.08), 20, 10), 0xF08A2E)
    ch.add(up, 0xFFA23F)
    make_head(ch, fur, tris=2700)
    ch.pair(lambda s: tube([(s * 0.012, 0.98, -0.01), (s * 0.02, 1.05, -0.02), (s * 0.075, 1.085, -0.03 + s * 0.01)], [0.02, 0.018, 0.008], 10, 9), fur)
    ch.add(tube([(0, 0.2, -0.14), (0, 0.23, -0.24), (0, 0.29, -0.29)], [0.075, 0.05, 0.015], 12, 8), fur, 'hips')


def otter(ch):
    fur, pale, red, white = 0xC98B57, 0xFFF0DA, 0xE5483F, 0xFFFFFF
    body(ch, fur, 0x8A4A32)
    # 뒤통수에서 묶은 두건: 이마를 덮고 뒤로 내려오는, 뒤로 기운 모자 모양 껍질
    rot = np.array(Euler((-0.62, 0, 0)).to_matrix()).T
    make_head(ch, fur, [ball((s * 0.318, 0.8, 0.0), (0.06, 0.062, 0.042)) for s in (1, -1)], patch(fur, pale, cheeks),
              ((0, 0.622, 0.25), (0.105, 0.066, 0.075), pale), 1400)
    ch.pair(lambda s: ball((s * 0.328, 0.8, 0.032), (0.034, 0.036, 0.018), 12, 7), 0x8E5A36)
    ch.add(ball((0, 0.66, 0.318), (0.032, 0.021, 0.018), 14, 8), 0x3A2622)
    for y, dy in ((0.625, 0.016), (0.605, -0.012)):
        ch.pair(lambda s: tube([(s * 0.085, y, 0.29), (s * 0.15, y + dy * 0.6, 0.295), (s * 0.215, y + dy, 0.275)], [0.0045, 0.004, 0.002], 5, 5, caps=1), 0x6B4630)
    cut, rows, seg = 1.36, 9, 28
    ang = [cut * k / rows for k in range(rows + 1)] + [cut + 0.03, cut + 0.02]
    f = [1.045] * rows + [1.055, 1.045, 0.97]
    d = np.concatenate([sphere_dirs(seg, 1, a, a)[:1] * 1.0 for a in ang])
    v = np.concatenate([head_point(d[k] @ rot, f[k]) for k in range(len(ang))])
    ch.add((v, grid_faces(len(ang), seg + 1), None), red)
    for ring, (a, n) in enumerate(((0.02, 1), (0.36, 6), (0.7, 11), (1.03, 15), (1.27, 0))):  # 흰 물방울 무늬
        for k in range(n):
            p = 2 * math.pi * (k + 0.5 * (ring % 2)) / n
            nd = np.array([math.sin(a) * math.sin(p), math.cos(a), math.sin(a) * math.cos(p)]) @ rot
            q = Vector(nd / (HEAD_R * 1.0)).normalized().to_track_quat('Y', 'Z').to_euler()
            ch.add(ball(head_point(nd, 1.045), (0.021, 0.005, 0.021), 8, 2, q), white)
    kn = np.array([0, 0.775, -0.325])
    ch.add(ball(kn, (0.034, 0.034, 0.03), 12, 8), red)
    ch.pair(lambda s: ball(kn + [s * 0.075, 0.018, -0.01], (0.066, 0.038, 0.026), 14, 8, (0, 0, s * 0.45)), red)
    ch.pair(lambda s: tube([kn, kn + [s * 0.045, -0.075, -0.035], kn + [s * 0.075, -0.16, -0.02]], [0.018, 0.034, 0.03], 10, 8, 0.4), red)
    # 앞치마: 치마는 옆구리까지 감싸고, 뒤에서 큰 리본으로 묶는다
    ch.add(lathe([(0.185, 0.105), (0.203, 0.11), (0.212, 0.17), (0.207, 0.24), (0.202, 0.275), (0.185, 0.28)], 22, 9, arc=2.15), white, torso_w)
    ch.add(lathe([(0.195, 0.27), (0.197, 0.3), (0.172, 0.37), (0.15, 0.405), (0.13, 0.405)], 8, 6, arc=0.75), white, torso_w)
    ring = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ch.add(tube([(0.2 * math.sin(a), 0.275, 0.186 * math.cos(a)) for a in ring], 0.013, 5, closed=True, side=(0, 1, 0)), white, torso_w)
    ch.pair(lambda s: tube([(s * 0.1, 0.4, 0.12), (s * 0.085, 0.462, 0.04), (s * 0.075, 0.45, -0.075), (s * 0.01, 0.36, -0.158), (-s * 0.07, 0.275, -0.18)], [0.013] * 5, 6, 10, caps=1), white, lambda s, side: torso_w)
    bow = np.array([0, 0.28, -0.205])
    ch.add(ball(bow, (0.027, 0.027, 0.022), 12, 8), white, 'hips')
    ch.pair(lambda s: ball(bow + [s * 0.075, 0.012, -0.004], (0.066, 0.036, 0.022), 14, 8, (0, 0, s * 0.3)), white, 'hips')
    ch.pair(lambda s: tube([bow, bow + [s * 0.04, -0.06, -0.012], bow + [s * 0.065, -0.125, 0.0]], [0.012, 0.024, 0.022], 8, 7, 0.4, caps=2), white, 'hips')
    ch.add(tube([(0.03, 0.22, -0.1), (0.14, 0.25, -0.18), (0.27, 0.2, -0.2), (0.38, 0.13, -0.17)], [0.085, 0.078, 0.06, 0.036], 16, 14), fur, 'hips')


# ---------- 동작: t(0..1 한 바퀴) → {뼈: (회전 x, y, z), '@뼈': 이동} ----------
S, C, TAU = math.sin, math.cos, 2 * math.pi


def idle(t):
    a = S(TAU * t)
    return {'@spine': (0, 0.006 * a, 0), 'head': (0.02 * a, 0, 0.035 * S(TAU * t + 1)),
            'upper_arm.L': (0, 0, 0.07 + 0.06 * a), 'upper_arm.R': (0, 0, -0.07 - 0.06 * a)}


def happy(t):
    hop, w = abs(S(TAU * t)), S(2 * TAU * t)
    return {'@root': (0, 0.13 * hop, 0), 'head': (-0.08, 0, 0.1 * S(TAU * t)), 'spine': (-0.05, 0, 0),
            'upper_arm.L': (-0.5, 0, 1.25 + 0.25 * w), 'upper_arm.R': (-0.5, 0, -1.25 - 0.25 * w),
            'leg.L': (0.3 * hop, 0, 0.12 * hop), 'leg.R': (0.3 * hop, 0, -0.12 * hop)}


def impatient(t):
    tap = max(0, S(2 * TAU * t))
    return {'hips': (0, 0.06 * S(TAU * t), 0.03), 'spine': (0.05, 0, 0), 'head': (0.06, 0.16 * S(TAU * t), -0.06),
            'leg.R': (-0.4 * tap, 0, 0), 'upper_arm.L': (-0.75, 0, -0.45), 'upper_arm.R': (-0.75, 0, 0.45),
            'hand.L': (-0.2, 0, -0.3 - 0.15 * tap), 'hand.R': (-0.2, 0, 0.3 + 0.15 * tap)}


def angry(t):
    a = S(2 * TAU * t)
    return {'root': (0, 0.07 * a, 0), '@root': (0, 0.025 * abs(S(TAU * t)), 0), 'spine': (0.12, 0, 0), 'head': (0.04, 0.08 * a, 0.05 * a),
            'upper_arm.L': (0.45, 0, 0.35 + 0.08 * a), 'upper_arm.R': (0.45, 0, -0.35 + 0.08 * a),
            'leg.L': (-0.5 * max(0, S(TAU * t)), 0, 0), 'leg.R': (-0.5 * max(0, -S(TAU * t)), 0, 0)}


def cooking(t):
    a = S(TAU * t)
    reach = lambda k: -0.95 - 0.6 * k
    return {'@root': (0, 0.015 * abs(a), 0), 'spine': (0.12, 0.14 * a, 0), 'head': (0.05, -0.08 * a, 0.03 * a),
            'upper_arm.L': (reach(-a), 0, -0.2), 'upper_arm.R': (reach(a), 0, 0.2), 'hand.L': (0.25 * a, 0, 0), 'hand.R': (-0.25 * a, 0, 0)}


def cheer(t):
    p = happy(t)
    w = S(2 * TAU * t)
    p.update({'@root': (0, 0.17 * abs(S(TAU * t)), 0), 'upper_arm.L': (0, 0, 1.45 + 0.2 * w), 'upper_arm.R': (0, 0, -1.45 - 0.2 * w)})
    return p


CUSTOMER = {'idle': (idle, 2.4), 'happy': (happy, 0.8), 'impatient': (impatient, 1.4), 'angry': (angry, 0.6)}
OWNER = {'idle': (idle, 2.4), 'happy': (happy, 0.8), 'cooking': (cooking, 0.6), 'cheer': (cheer, 0.7)}
BONES = {  # 이름: (부모, 관절 위치)
    'root': (None, (0, 0, 0)), 'hips': ('root', (0, 0.2, 0)), 'spine': ('hips', (0, 0.28, 0)), 'head': ('spine', (0, 0.46, 0)),
    **{f'upper_arm{s}': ('spine', SHOULDER * [k, 1, 1]) for s, k in (('.L', 1), ('.R', -1))},
    **{f'hand{s}': (f'upper_arm{s}', WRIST * [k, 1, 1]) for s, k in (('.L', 1), ('.R', -1))},
    **{f'leg{s}': ('hips', np.array([0.088 * k, 0.16, 0])) for s, k in (('.L', 1), ('.R', -1))}}

to_blender = lambda p: (p[0], -p[2], p[1])


def bake_ao(v, faces, mats):
    """정점마다 반구로 광선을 쏴서 구석을 은은하게 어둡게 한다. 바깥이 전혀 안 보이는 정점과 면(정점 뒤에 이어짐)도 찾는다"""
    solid = [f for f, m in zip(faces, mats) if MATS[m] != 'face']
    vs = [Vector(p) for p in v]
    tree = BVHTree.FromPolygons(vs, solid)
    nor = np.zeros_like(v)
    for f in faces:
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]]) + (np.cross(v[f[2]] - v[f[0]], v[f[3]] - v[f[0]]) if len(f) > 3 else 0)
        for i in f:
            nor[i] += n
    rnd = np.random.default_rng(7).normal(size=(56, 3))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    cen = np.array([v[list(f)].mean(0) for f in faces])
    v = np.vstack([v, cen])
    nor = np.vstack([nor, [np.sum([nor[i] for i in f], 0) for f in faces]])
    out, hidden = np.ones(len(v)), np.zeros(len(v), bool)
    for i, (p, n) in enumerate(zip(v, nor)):
        L = np.linalg.norm(n)
        if L < 1e-12:
            continue
        n = n / L
        o = Vector(p + n * 0.006)
        occ, free = 0, 0
        for r in rnd:
            d = r * 0.98 + n
            hit = tree.ray_cast(o, Vector(d / np.linalg.norm(d)))
            if hit[0] is None:
                free += 1
            else:
                occ += max(0, 1 - hit[3] / 0.3)
        out[i] = 1 - 0.55 * min(1, occ / len(rnd) * 1.25)
        hidden[i] = free == 0
    return out, hidden


def export(name, build, clips):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ch = Character()
    build(ch)
    v, col = np.vstack(ch.v), np.vstack(ch.col)
    face = MATS.index('face')
    skip = {i for f, m in zip(ch.f, ch.mat) if m == face for i in f}
    ao, hidden = bake_ao(v, ch.f, ch.mat)
    ao[list(skip)] = 1
    keep = [m == face or not (hidden[len(v) + n] and all(hidden[i] for i in f)) for n, (f, m) in enumerate(zip(ch.f, ch.mat))]  # 옷이나 두건 속에 완전히 가려진 면은 버린다
    ch.uv = np.array(ch.uv)[np.repeat(keep, [len(f) for f in ch.f])]
    ch.f, ch.mat = [f for f, k in zip(ch.f, keep) if k], [m for m, k in zip(ch.mat, keep) if k]
    col = col * ao[:len(v), None]
    k = 1 / v[:, 1].max()
    v = v * k

    me = bpy.data.meshes.new(name)
    me.from_pydata([to_blender(p) for p in v], [], ch.f)
    for m in MATS:
        mat = bpy.data.materials.new(m)
        b = mat.node_tree.nodes['Principled BSDF']
        b.inputs['Roughness'].default_value, b.inputs['Metallic'].default_value = 0.65, 0
        me.materials.append(mat)
    me.polygons.foreach_set('material_index', ch.mat)
    me.polygons.foreach_set('use_smooth', [True] * len(ch.f))
    layer = me.uv_layers.new(name='UVMap')
    layer.data.foreach_set('uv', ch.uv.ravel())
    ca = me.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT')
    ca.data.foreach_set('color', np.hstack([col, np.ones((len(col), 1))]).ravel())
    me.color_attributes.active_color = ca
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)

    arm = bpy.data.armatures.new('rig')
    rig = bpy.data.objects.new('rig', arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for b, (parent, at) in BONES.items():  # 모든 뼈를 위로 세워 회전축이 게임의 x, y, z 와 같게 한다
        e = arm.edit_bones.new(b)
        e.head = to_blender(np.array(at) * k)
        e.tail = e.head + Vector((0, 0, 0.08))
        e.parent = arm.edit_bones[parent] if parent else None
    bpy.ops.object.mode_set(mode='OBJECT')
    groups = {b: ob.vertex_groups.new(name=b) for b in BONES}
    for i, w in enumerate(ch.w):
        for b, x in w.items():
            if x > 0.001:
                groups[b].add([i], x, 'REPLACE')
    ob.parent = rig
    ob.modifiers.new('rig', 'ARMATURE').object = rig

    bpy.context.scene.render.fps = FPS
    rig.animation_data_create()
    for clip, (pose, sec) in clips.items():
        act = rig.animation_data.action = bpy.data.actions.new(clip)
        n = round(sec * FPS)
        for fr in range(n + 1):
            p = pose(fr / n)
            for b in rig.pose.bones:
                b.rotation_mode = 'QUATERNION'
                b.rotation_quaternion = Euler(p.get(b.name, (0, 0, 0))).to_quaternion()
                b.location = Vector(p.get('@' + b.name, (0, 0, 0))) * k
                b.keyframe_insert('rotation_quaternion', frame=fr)
                b.keyframe_insert('location', frame=fr)
        slot = rig.animation_data.action_slot
        tr = rig.animation_data.nla_tracks.new()
        tr.name = clip
        st = tr.strips.new(clip, 0, act)
        st.action_slot = slot
        tr.mute = True
        rig.animation_data.action = None

    tris = sum(len(f) - 2 for f in ch.f)
    assert tris <= MAX_TRIS, f'{name}: 삼각형 {tris}개'
    assert abs(v[:, 1].max() - 1) < 1e-6 and abs(v[:, 1].min()) < 1e-3, f'{name}: 키 {v[:, 1].min()}..{v[:, 1].max()}'
    path = os.path.join(OUT, name + '.glb')
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_vertex_color='ACTIVE', export_animation_mode='ACTIONS',
                              export_optimize_animation_size=True, export_skins=True, export_def_bones=False)
    print(f'>> {name}: 삼각형 {tris}, 머리 꼭대기 {k:.3f}, {os.path.getsize(path) // 1024}KB')


os.makedirs(OUT, exist_ok=True)
for fn in (rabbit, bear, squirrel, cat, sheep, duck):
    export(fn.__name__, fn, CUSTOMER)
export('otter', otter, OWNER)
