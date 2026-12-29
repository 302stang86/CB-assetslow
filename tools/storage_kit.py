"""Outer Corefall storage props. Builds 48 concepts (+1 closed foam case) as GLB files.
Run: python3 storage_kit.py <out_dir> <texture_dir> [name_filter]
Sizes are in inches (handoff CSV); files are exported in metres, origin bottom centre, front facing +Z."""
import bpy, bmesh, math, os, sys, csv, json
import numpy as np
from mathutils import Vector, Matrix
from PIL import Image

OUT, TEX = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3] if len(sys.argv) > 3 else ''
IN = 0.0254
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, '_tex'); os.makedirs(CACHE, exist_ok=True)

# ---------------------------------------------------------------- painted textures
def noise(n, cells, rng):
    a = (rng.random((cells, cells)) * 255).astype(np.uint8)
    a = np.tile(a, (3, 3))
    im = np.asarray(Image.fromarray(a).resize((n * 3, n * 3), Image.BICUBIC), dtype=np.float32)
    return im[n:2 * n, n:2 * n] / 255 - 0.5

def paint_texture(name, rgb, kind):  
    path = os.path.join(CACHE, name + '.jpg')
    if os.path.exists(path): return path
    n = 512; rng = np.random.default_rng(sum(map(ord, name)))
    base = np.array(rgb, np.float32)
    if kind == 'wood':
        # hand-painted grain running along u
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        warp = noise(n, 5, rng) * 26 + noise(n, 17, rng) * 7
        t = (yy + warp) / n * 2 * math.pi
        grain = np.sin(t * 23) * 0.45 + np.sin(t * 57 + 1.7) * 0.3 + np.sin(t * 11 + 4) * 0.35
        streak = np.asarray(Image.fromarray((rng.random((n // 3, 24)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC), np.float32) / 255 - 0.5
        v = grain * 0.085 + streak * 0.2 + noise(n, 4, rng) * 0.12
        v -= np.clip(-grain - 0.62, 0, 1) * 0.35
        a = base[None, None] * (1 + v[..., None])
    else:
        v = noise(n, 6, rng) * 0.16 + noise(n, 24, rng) * 0.08 + noise(n, 128, rng) * 0.04
        a = base[None, None] * (1 + v[..., None])
        if kind in ('paint', 'steel', 'polymer'):
            chips = (noise(n, 64, rng) + noise(n, 17, rng) * 0.9)
            thr = {'paint': 0.62, 'steel': 0.66, 'polymer': 0.78}[kind]
            m = np.clip((chips - thr) * 9, 0, 1)[..., None]
            chip = np.array({'paint': (150, 104, 76), 'steel': (168, 160, 150), 'polymer': base * 1.35}[kind], np.float32)
            a = a * (1 - m * 0.8) + chip * m * 0.8
            for _ in range({'paint': 70, 'steel': 90, 'polymer': 30}[kind]):
                x, y = rng.integers(0, n, 2); L = int(rng.integers(6, 34)); s = rng.uniform(-.25, .25)
                xs = (x + np.arange(L)) % n; ys = (y + (np.arange(L) * s).astype(int)) % n
                a[ys, xs] = a[ys, xs] * 0.55 + np.clip(base * 1.55 + 25, 0, 255) * 0.45
        if kind == 'canvas':
            yy, xx = np.mgrid[0:n, 0:n]
            a = a * (1 + (np.sin(xx * 2.1) * np.sin(yy * 2.1))[..., None] * 0.05)
        if kind == 'foam':
            yy, xx = np.mgrid[0:n, 0:n]
            a = a * (1 + (np.cos(xx * math.pi / 16) * np.cos(yy * math.pi / 16))[..., None] * 0.28)
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path, quality=88)
    return path

# name: (sRGB, kind, metallic, roughness)
MATS = {
    'w_honey': ((236, 172, 82), 'wood', 0, .72), 'w_ply': ((236, 196, 142), 'wood', 0, .75), 'w_brown': ((164, 104, 62), 'wood', 0, .68),
    'w_warm': ((190, 122, 70), 'wood', 0, .66), 'w_dark': ((120, 78, 50), 'wood', 0, .7),
    'charcoal': ((92, 88, 92), 'polymer', .05, .6), 'cream': ((232, 214, 178), 'polymer', 0, .58), 'slate': ((92, 110, 140), 'polymer', .05, .55),
    'ochre': ((226, 164, 66), 'polymer', 0, .55), 'rust': ((176, 76, 52), 'polymer', .05, .55), 'black': ((70, 68, 74), 'polymer', .05, .62),
    'blue': ((102, 120, 148), 'paint', .25, .55), 'navy': ((84, 98, 128), 'paint', .25, .52), 'red': ((170, 72, 50), 'paint', .25, .5),
    'orange': ((198, 96, 40), 'paint', .2, .55), 'ivory': ((216, 204, 178), 'paint', .15, .52), 'trimorange': ((192, 100, 52), 'polymer', 0, .55),
    'grey': ((148, 142, 136), 'paint', .3, .55), 'tan': ((150, 138, 122), 'paint', .3, .55), 'graphite': ((100, 96, 100), 'paint', .45, .5),
    'steel': ((176, 166, 154), 'steel', .75, .38), 'darksteel': ((108, 102, 98), 'steel', .7, .42), 'brushed': ((188, 182, 172), 'steel', .8, .3),
    'gunmetal': ((96, 92, 94), 'steel', .6, .45), 'rubber': ((36, 34, 36), 'polymer', 0, .92), 'canvas': ((214, 198, 164), 'canvas', 0, .95),
    'foam': ((50, 48, 52), 'foam', 0, .98), 'hole': ((16, 14, 14), 'polymer', 0, .9), 'lamp': ((255, 226, 160), 'polymer', 0, .4),
    'glass': ((190, 214, 228), 'polymer', 0, .08), 'smoke': ((128, 142, 176), 'polymer', 0, .15),
}
_mats = {}
def material(name):
    if name in _mats: return _mats[name]
    rgb, kind, met, rough = MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Metallic'].default_value = met; b.inputs['Roughness'].default_value = rough
    t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(paint_texture(name, rgb, kind))
    m.node_tree.links.new(t.outputs['Color'], b.inputs['Base Color'])
    if name in ('glass', 'smoke'):
        b.inputs['Alpha'].default_value = 0.22 if name == 'glass' else 0.42
        m.surface_render_method = 'BLENDED'; m.use_backface_culling = True
    if name == 'lamp':
        b.inputs['Emission Color'].default_value = (1, .72, .38, 1); b.inputs['Emission Strength'].default_value = 1.6
    _mats[name] = m
    return m

# ---------------------------------------------------------------- geometry
PARTS = {}          # (part, material) -> [ (verts, faces, shade, uvs) ]
PIVOTS = {}         # part -> pivot in inches
MARKS = []          # (name, position inches)

def add_bm(part, mat, bm, bevel_faces=(), grain=None):
    bm.normal_update()
    bm.verts.ensure_lookup_table(); bm.verts.index_update()
    verts = [v.co.copy() for v in bm.verts]
    hi = set(bevel_faces)
    ext = [max(v[i] for v in verts) - min(v[i] for v in verts) for i in range(3)]
    vertical = MATS[mat][1] == 'wood' and ext[2] > ext[0] * 1.6 and ext[2] > ext[1] * 1.6
    deep = MATS[mat][1] == 'wood' and ext[1] > ext[0] * 1.6 and ext[1] > ext[2] * 1.6
    faces, shade, uvs = [], [], []
    off = (len(PARTS) * 0.137) % 1
    for f in bm.faces:
        idx = [v.index for v in f.verts]
        faces.append(idx)
        shade.append(1.0 if f in hi else 0.74)
        n = f.normal; a = max(range(3), key=lambda i: abs(n[i]))
        uv = []
        for i in idx:
            p = verts[i]
            u, v = (p[1], p[2]) if a == 0 else (p[0], p[2]) if a == 1 else (p[0], p[1])
            if (vertical and a != 2) or (deep and a != 1): u, v = v, u
            uv.append((u / 0.6 + off, v / 0.6 + off))
        uvs.append(uv)
    PARTS.setdefault((part, mat), []).append((verts, faces, shade, uvs))
    bm.free()

def bevel(bm, amount, seg=2, angle=0.5):
    if amount <= 0: return []
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > angle]
    if not edges: return []
    r = bmesh.ops.bevel(bm, geom=edges, offset=amount, offset_type='OFFSET', segments=seg, profile=0.5, affect='EDGES', clamp_overlap=True)
    return r['faces']

def V(x, y, z): return Vector((x * IN, y * IN, z * IN))

def box(part, mat, x, y, z, w, d, h, bev=None, seg=2, rot=None, taper=None):
    """Box centred at x,y,z (inches). taper=(sx,sy) scales the top face."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts:
        top = v.co.z > 0
        v.co = Vector((v.co.x * w, v.co.y * d, v.co.z * h))
        if taper and top: v.co.x *= taper[0]; v.co.y *= taper[1]
        v.co *= IN
    if bev is None: bev = min(0.22, min(w, d, h) * 0.22)
    hi = bevel(bm, bev * IN, seg)
    if rot:
        R = Matrix.Rotation(math.radians(rot[1]), 4, rot[0])
        bm.transform(R)
    bm.transform(Matrix.Translation(V(x, y, z)))
    add_bm(part, mat, bm, hi)

def prism(part, mat, pts, a0, a1, axis='y', bev=0.2, seg=2):
    """Extrude a 2D outline. axis y: pts are (x,z). axis x: (y,z). axis z: (x,y)."""
    bm = bmesh.new()
    def co(p, a): return V(p[0], a, p[1]) if axis == 'y' else V(a, p[0], p[1]) if axis == 'x' else V(p[0], p[1], a)
    lo = [bm.verts.new(co(p, a0)) for p in pts]; up = [bm.verts.new(co(p, a1)) for p in pts]
    n = len(pts)
    bm.faces.new(lo); bm.faces.new(list(reversed(up)))
    for i in range(n): bm.faces.new([lo[i], up[i], up[(i + 1) % n], lo[(i + 1) % n]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add_bm(part, mat, bm, bevel(bm, bev * IN, seg))

def chamf(w, h, c, cx=0, z0=0):
    """Outline with cut corners."""
    a = w / 2
    return [(cx - a + c, z0), (cx + a - c, z0), (cx + a, z0 + c), (cx + a, z0 + h - c), (cx + a - c, z0 + h), (cx - a + c, z0 + h), (cx - a, z0 + h - c), (cx - a, z0 + c)]

def chamfz(w, d, c): return chamf(w, d, c, 0, -d / 2)

def cyl(part, mat, x, y, z, r, length, axis='z', seg=32, bev=0.12, r2=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r * IN, radius2=(r if r2 is None else r2) * IN, depth=length * IN)
    hi = bevel(bm, min(bev, length * .3, r * .3) * IN, 2, 0.9)
    if axis == 'x': bm.transform(Matrix.Rotation(math.pi / 2, 4, 'Y'))
    if axis == 'y': bm.transform(Matrix.Rotation(math.pi / 2, 4, 'X'))
    bm.transform(Matrix.Translation(V(x, y, z)))
    add_bm(part, mat, bm, hi)

def tube(part, mat, pts, r, fillet=None, seg=12, closed=False):
    """Round bar following a path, with rounded corners."""
    P = [Vector(p) for p in pts]
    fillet = r * 2.2 if fillet is None else fillet
    path = []
    n = len(P)
    for i, p in enumerate(P):
        if (i in (0, n - 1)) and not closed: path.append(p); continue
        a, b = P[i - 1], P[(i + 1) % n]
        d1, d2 = (a - p), (b - p)
        f = min(fillet, d1.length * .45, d2.length * .45)
        s, e = p + d1.normalized() * f, p + d2.normalized() * f
        for k in range(7):
            t = k / 6
            path.append(s * (1 - t) ** 2 + p * 2 * t * (1 - t) + e * t * t)
    bm = bmesh.new(); rings = []
    m = len(path)
    prev_t = None; up = None
    for i, p in enumerate(path):
        nxt = path[(i + 1) % m] if closed else path[min(i + 1, m - 1)]
        prv = path[i - 1] if (closed or i) else p
        t = (nxt - prv).normalized()
        if up is None:
            up = t.orthogonal().normalized()
        else:
            up = prev_t.rotation_difference(t) @ up
        prev_t = t
        side = t.cross(up).normalized()
        rings.append([bm.verts.new(V(*(p + up * math.cos(2 * math.pi * k / seg) * r + side * math.sin(2 * math.pi * k / seg) * r))) for k in range(seg)])
    for i in range(m if closed else m - 1):
        A, B = rings[i], rings[(i + 1) % m]
        for k in range(seg): bm.faces.new([A[k], A[(k + 1) % seg], B[(k + 1) % seg], B[k]])
    if not closed:
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add_bm(part, mat, bm, [])
    # tubes are smooth round stock: lift their shade
    PARTS[(part, mat)][-1][2][:] = [0.92] * len(PARTS[(part, mat)][-1][2])

def ball(part, mat, x, y, z, r, sub=2):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r * IN)
    bm.transform(Matrix.Translation(V(x, y, z)))
    add_bm(part, mat, bm, [])

# ---------------------------------------------------------------- hardware
def rivet(part, x, y, z, r=0.32, axis='y', mat='steel'):
    cyl(part, mat, x, y, z, r, 0.3, axis, 12, 0.12)

def latch(x, y, z, s=1.0, mat='steel', part='latches'):
    """Hasp latch on a front face at depth y, centred on the lid seam z."""
    box(part, mat, x, y - .18, z + 1.25 * s, 2.3 * s, .4, 1.9 * s)
    box(part, mat, x, y - .22, z - 1.1 * s, 2.3 * s, .45, 2.1 * s)
    box(part, 'darksteel', x, y - .5, z - .1 * s, 1.5 * s, .45, 2.5 * s)
    cyl(part, mat, x, y - .55, z + 1.0 * s, .3 * s, 2.1 * s, 'x', 12)
    box(part, mat, x, y - .72, z - .9 * s, 1.0 * s, .3, .8 * s)
    for dz in (1.6, -1.7):
        for dx in (-.75, .75): rivet(part, x + dx * s, y - .42, z + dz * s, .2 * s)

def keyplate(x, y, z, s=1.0):
    box('lock', 'steel', x, y - .2, z, 2.0 * s, .45, 2.6 * s)
    cyl('lock', 'hole', x, y - .44, z + .25 * s, .34 * s, .1, 'y', 14, 0)
    box('lock', 'hole', x, y - .44, z - .3 * s, .24 * s, .1, .8 * s, 0)

def pull(x, y, z, w=6.0, part='handles', mat='brushed', vertical=False):
    for s in (-1, 1):
        dx, dz = (0, s * w * .4) if vertical else (s * w * .4, 0)
        box(part, 'steel', x + dx, y - .45, z + dz, .6, .9, .6)
    if vertical: box(part, mat, x, y - 1.05, z, .75, .6, w, .28, 3)
    else: box(part, mat, x, y - 1.05, z, w, .6, .75, .28, 3)

def grip_plate(x, y, z, w=5.0, h=3.4, face='y', part='handles', mat='steel'):
    """Recessed carry handle: plate frame, dark pocket and bar. face: 'y' front, 'x' right, '-x' left."""
    def put(m, du, out, dz, wu, th, hh, bev=None):
        if face == 'y': box(part, m, x + du, y - out, z + dz, wu, th, hh, bev)
        else:
            s = 1 if face == 'x' else -1
            box(part, m, x + s * out, y + du, z + dz, th, wu, hh, bev)
    put('hole', 0, .05, 0, w - .8, .14, h - .8, 0)
    for dz in (h / 2 - .3, -h / 2 + .3): put(mat, 0, .22, dz, w, .46, .6)
    for du in (-w / 2 + .3, w / 2 - .3): put(mat, du, .22, 0, .6, .46, h)
    put('darksteel', 0, .5, h * .12, w - 1.4, .55, .65)

def side_handles(W, y, z, w=6, h=3.4):
    grip_plate(W / 2, y, z, w, h, 'x'); grip_plate(-W / 2, y, z, w, h, '-x')

def hinge(x, y, z, L=3.0, part='hinges', mat='steel'):
    cyl(part, mat, x, y - .35, z, .42, L, 'z', 14)
    box(part, mat, x, y - .12, z, 1.4, .26, L * .82)

def louvres(x, y, z, w, n=4, gap=1.5, part='vents', mat='grey'):
    for i in range(n):
        zz = z + i * gap
        box(part, 'hole', x, y - .03, zz, w, .12, .62, 0)
        box(part, mat, x, y - .28, zz + .34, w + .2, .55, .34, .12, rot=None)

def corner_caps(w, d, z0, z1, L=3.2, t=.45, mat='darksteel', part='corners', rivets=True):
    """Metal L-corners on the four vertical edges, top and bottom."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z, s in ((z0, 1), (z1, -1)):
                cx, cy = sx * w / 2, sy * d / 2
                box(part, mat, cx - sx * L / 2, cy + sy * (t * .5 - .1), z + s * L * .3, L, t, L * .6)
                box(part, mat, cx + sx * (t * .5 - .1), cy - sy * L / 2, z + s * L * .3, t, L, L * .6)
                box(part, mat, cx - sx * L * .25, cy - sy * L * .25, z - s * .05, L * .62, L * .62, t)
                if rivets and sy < 0:
                    rivet(part, cx - sx * L * .68, cy - t + .02, z + s * L * .3)

def foot(x, y, h=2.0, w=2.6, mat='darksteel'):
    box('feet', mat, x, y, h / 2, w, w, h, .3, taper=(1.12, 1.12))

def feet(W, D, h, w=2.8, inset=.3, mat='darksteel'):
    for sx in (-1, 1):
        for sy in (-1, 1): foot(sx * (W / 2 - w / 2 - inset), sy * (D / 2 - w / 2 - inset), h, w, mat)

def wheel(x, y, z, r, width, part='wheels'):
    """Tyre (torus profile) with hub, axle along x."""
    cyl(part, 'rubber', x, y, z, r, width, 'x', 32, min(width * .3, r * .3))
    for s in (-1, 1):
        cyl(part, 'darksteel', x + s * width * .48, y, z, r * .58, .3, 'x', 28, .1)
        cyl(part, 'brushed', x + s * width * .56, y, z, r * .2, .4, 'x', 16, .1)

def caster(x, y, r=2.4):
    wheel(x, y, r, r, r * .75, 'casters')
    for s in (-1, 1): box('casters', 'darksteel', x + s * r * .52, y - .2, r + r * .45, .3, r * .7, r * 1.25, .1)
    box('casters', 'darksteel', x, y, r * 2 + .45, r * 1.35, r * 1.15, .5, .12)
    cyl('casters', 'steel', x, y, r * 2 + .9, r * .42, .6, 'z', 16)

def keypad(x, y, z, s=1.0):
    box('keypad', 'darksteel', x, y - .35, z, 4.0 * s, .75, 4.6 * s, .3)
    box('keypad', 'hole', x, y - .74, z, 3.3 * s, .08, 3.9 * s, 0)
    for i in range(3):
        for j in range(4):
            box('keypad', 'brushed', x + (i - 1) * 1.02 * s, y - .9, z + (1.5 - j) * .92 * s, .78 * s, .3, .68 * s, .14)

def spoke_wheel(x, y, z, r, part='wheel_handle'):
    pts = [(x + r * math.cos(a), y - 1.6, z + r * math.sin(a)) for a in [2 * math.pi * i / 24 for i in range(24)]]
    tube(part, 'steel', pts, r * .13, fillet=.01, closed=True)
    for a in (0, 2 * math.pi / 3, 4 * math.pi / 3):
        a += math.pi / 2
        tube(part, 'steel', [(x, y - 1.6, z), (x + r * math.cos(a), y - 1.6, z + r * math.sin(a))], r * .09)
    cyl(part, 'darksteel', x, y - 1.0, z, r * .3, 1.6, 'y', 20)
    cyl(part, 'brushed', x, y - 2.0, z, r * .18, .5, 'y', 16)

def mark(name, x, y, z): MARKS.append((name, (x, y, z)))

# ---------------------------------------------------------------- shared forms
def case_body(W, D, H, body, lid, lid_frac=.34, strap=True, handle=True, latches=False, ribs=True, part_lid='lid'):
    """Moulded polymer case: chamfered tub, raised corner posts, banded lid with straps."""
    D1 = D - 1.2
    lh = H * lid_frac; bh = H - lh - .35
    prism('body', body, chamfz(W - 1.4, D1 - 1.4, 1.4), .5, bh, 'z', .45)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('body', body, sx * (W / 2 - 1.75), sy * (D1 / 2 - 1.75), bh / 2 + .15, 2.9, 2.9, bh - .3, .75, 3)
            box('feet', body, sx * (W / 2 - 1.75), sy * (D1 / 2 - 1.75), 1.0, 3.3, 3.3, 2.0, .6, 3)
    box('body', body, 0, 0, bh - .3, W - 1.0, D1 - 1.0, .8, .25)
    if ribs:
        for sx in (-1, 1):
            box('body', body, sx * W * .29, -D1 / 2 + .55, bh * .46, .9, .7, bh * .8, .28)
            box('body', body, sx * W * .29, D1 / 2 - .55, bh * .46, .9, .7, bh * .8, .28)
    PIVOTS[part_lid] = (0, D1 / 2, bh + .2)
    prism(part_lid, lid, chamfz(W - .1, D1 - .1, 1.6), bh + .2, bh + lh * .52, 'z', .32)
    prism(part_lid, lid, chamfz(W - 1.2, D1 - 1.2, 1.8), bh + lh * .52, H - .45, 'z', lh * .16, 3)
    if strap:
        for sx in (-1, 1):
            box(part_lid, lid, sx * W * .29, 0, H - .3, 1.5, D1 - 1.6, .55, .2)
            box(part_lid, lid, sx * W * .29, -D1 / 2 - .05, bh + lh * .34, 2.4, .65, lh * .62, .22)
    if handle: grip_plate(0, -D1 / 2 + .65, bh * .55, min(W * .36, 9), min(bh * .42, 4), part='front_handle', mat='gunmetal')
    if latches:
        for sx in (-1, 1): latch(sx * W * .29, -D1 / 2 - .2, bh + .2, min(1.0, H / 17), 'gunmetal')
    return bh

def plank_box(W, D, z0, H, mat, n=3, part='body'):
    """Box built of horizontal boards with visible seams."""
    h = H / n
    box(part, 'w_dark', 0, 0, z0 + H / 2, W - 1.2, D - 1.2, H - .2, 0)
    for i in range(n):
        zz = z0 + h * (i + .5)
        for sy in (-1, 1): box(part, mat, 0, sy * (D / 2 - .45), zz, W, .9, h - .16, .18)
        for sx in (-1, 1): box(part, mat, sx * (W / 2 - .45), 0, zz, .9, D - 1.8, h - .16, .18)

def strap_over(x, D, z0, z1, mat='darksteel', part='straps', w=2.0):
    """Metal band up the front, over the top and down the back."""
    for sy in (-1, 1):
        box(part, mat, x, sy * (D / 2 + .1), (z0 + z1) / 2, w, .35, z1 - z0, .12)
    box(part, mat, x, 0, z1 + .08, w, D + .5, .35, .12)
    for z in (z0 + 1.2, (z0 + z1) / 2, z1 - 1.2): rivet(part, x, -D / 2 - .34, z, .3)
    for y in (-D * .3, 0, D * .3): rivet(part, x, y, z1 + .3, .3, 'z')

def carcass(W, D, z0, H, mat, t=.9, top_over=0.0, top_mat=None, part='body', bev=.35):
    """Solid cabinet body with optional overhanging top."""
    box(part, mat, 0, 0, z0 + H / 2, W, D, H, bev, 3)
    if top_over:
        box('top', top_mat or mat, 0, 0, z0 + H + top_over / 2, W + 1.4, D + 1.2, top_over, .4, 3)

def door(name, x, z, w, h, y, mat, hinge_side=-1, handle=True, vents=0, t=.8):
    PIVOTS[name] = (x + hinge_side * w / 2, y, z)
    box(name, mat, x, y - t / 2, z, w, t, h, .22)
    for dz in (h * .33, -h * .33): hinge(x + hinge_side * w / 2, y - t + .25, z + dz, min(3.4, h * .12), name)
    if handle: pull(x - hinge_side * (w / 2 - 1.5), y - t, z, min(6, h * .22), name, vertical=True)

def drawer(name, x, z, w, h, y, mat, handle=None, label=False):
    PIVOTS[name] = (x, y, z)
    box(name, mat, x, y - .4, z, w, .8, h, .2)
    pull(x, y - .8, z - (h * .12 if label else 0), handle or w * .55, name)
    if label:
        box(name, 'steel', x, y - 1.0, z + h * .2, w * .34, .3, h * .24, .1)
        box(name, 'ivory', x, y - 1.18, z + h * .2, w * .34 - .8, .1, h * .24 - .7, 0)

# ================================================================ modular rack and cases
def rack():
    W, D, H, p = 96, 30, 54, 1.5
    xs = [-W / 2 + p / 2 + i * (30 + p) for i in range(4)]
    ys = [-D / 2 + p / 2 + .5, D / 2 - p / 2 - .5]
    for x in xs:
        for y in ys:
            box('posts', 'w_honey', x, y, 2 + (H - 3.5) / 2, p, p, H - 3.5, .14)
            box('feet', 'gunmetal', x, y, 1.0, 1.5, 2.6, 2.0, .3)
    # decks: bottom 2..3.25, middle 27.25..28.5 (openings are 30 w x 24 h)
    for z in (2, 27.25):
        for i in range(3):
            cx = (xs[i] + xs[i + 1]) / 2
            box('decks', 'w_ply', cx, 0, z + .72, 30, D - 4, .9, .1)
        for y in ys: box('rails', 'w_honey', 0, y, z + .62, W - .8, p, 1.25, .14)
        for x in xs: box('rails', 'w_honey', x, 0, z + .5, p, D - 4, 1.0, .12)
    for y in ys: box('rails', 'w_honey', 0, y, H - 2.1, W - .8, p, 1.2, .14)
    for z in (3.9, 29.15): box('back_stops', 'w_honey', 0, D / 2 - 2.4, z, W - 3, .8, 1.4, .14)
    for x in xs: box('rails', 'w_honey', x, 0, H - 2.1, p, D - 4, 1.2, .12)
    for i in range(6): box('worktop', 'w_ply', 0, -D / 2 + 2.5 + i * 5, H - .75, W, 4.94, 1.5, .18)
    for x in xs:
        for y in (-D / 2 + 3, D / 2 - 3):
            rivet('worktop', x * .985, y, H + .02, .4, 'z', 'darksteel')
    # steel joinery brackets on the front and back faces
    for y, s in ((ys[0] - p / 2, -1), (ys[1] + p / 2, 1)):
        for i, x in enumerate(xs):
            for z, up in ((2.62, 1), (27.87, 0), (H - 2.1, -1)):
                yy = y + s * .16
                wide = 3.8 if i in (0, 3) else 6.0
                ox = 1.15 if i == 0 else -1.15 if i == 3 else 0
                box('brackets', 'gunmetal', x + ox, yy, z, wide, .34, 2.1, .2)
                box('brackets', 'gunmetal', x, yy, z + (up if up else -1) * 2.0, 2.1, .34, 2.6, .2)
                for dx, dz in ((ox - wide * .33, 0), (ox + wide * .33, 0), (0, (up if up else -1) * 2.4)):
                    rivet('brackets', x + dx, yy + s * .2, z + dz, .28)
    for r, z in enumerate((3.17 + .0, 28.42)):
        for c in range(3):
            mark(f'bay_r{2 - r}c{c + 1}', (xs[c] + xs[c + 1]) / 2, 0, z)

def case_small(): case_body(17, 14, 8, 'charcoal', 'cream', .38)
def case_medium(): case_body(20, 17, 12, 'slate', 'ochre', .32)
def case_large(): case_body(23, 20, 15, 'rust', 'ochre', .30)

# ================================================================ original twelve
def lockbox():
    W, D, H = 14, 9, 8
    D1 = D - 1; top = H - 1.5
    box('body', 'blue', 0, 0, top * .34, W - .4, D1 - .4, top * .68, .7, 3)
    PIVOTS['lid'] = (0, D1 / 2, top * .68)
    box('lid', 'blue', 0, 0, top * .68 + top * .17, W, D1, top * .32, .75, 3)
    box('body', 'steel', 0, 0, top * .68 - .1, W - .15, D1 - .15, .28, .08)
    keyplate(0, -D1 / 2 + .05, top * .66, .95)
    box('handle', 'steel', -3, 0, top + .15, 1.4, 1.4, .3); box('handle', 'steel', 3, 0, top + .15, 1.4, 1.4, .3)
    tube('handle', 'brushed', [(-3, 0, top), (-3, 0, H - .35), (3, 0, H - .35), (3, 0, top)], .35, .9)
    for sx in (-1, 1):
        for sy in (-1, 1): rivet('body', sx * 6, sy * (D1 / 2 - .1), 1.0, .22)

def footlocker():
    W, D, H = 36, 20, 20
    W1, D1 = W - 1, D - 1.6
    plank_box(W1, D1, .8, 12.2, 'w_brown', 4)
    PIVOTS['lid'] = (0, D1 / 2, 13.2)
    plank_box(W1 + .2, D1 + .2, 13.3, 5.2, 'w_brown', 2, 'lid')
    for i in range(4): box('lid', 'w_brown', 0, -D1 / 2 + D1 / 8 + i * D1 / 4, H - 1.15, W1 - .2, D1 / 4 - .14, .9, .18)
    corner_caps(W1, D1, .5, H - .8, 3.4, mat='darksteel')
    for x in (-W * .24, W * .24):
        strap_over(x, D1, .6, H - .8)
        latch(x, -D1 / 2 - .35, 13.2, 1.15, 'steel')
    side_handles(W1 + .2, 0, 9, 6.5, 3.6)

def expedition_chest():
    W, D, H = 28, 18, 16
    bh = case_body(W, D, H, 'charcoal', 'cream', .36, True, False, True, True)
    for sx in (-1, 1): box('body', 'charcoal', sx * W * .13, -(D - 1.2) / 2 + .6, bh * .38, 1.6, .8, bh * .62, .35)
    box('body', 'charcoal', 0, -(D - 1.2) / 2 + .55, bh * .72, W * .42, .8, 1.6, .3)
    side_handles(W - 1.0, 0, bh * .62, 6.5, 3.6)

def shipping_trunk():
    W, D, H = 48, 24, 24
    W1, D1 = W - 1.2, D - 1.6
    box('body', 'graphite', 0, 0, 9.2, W1 - .6, D1 - .6, 16.6, .9, 2)
    PIVOTS['lid'] = (0, D1 / 2, 17.8)
    box('lid', 'graphite', 0, 0, 20.7, W1 - .4, D1 - .4, 5.6, .9, 2)
    for z in (1.6, 16.6, 19.0, 23.0):
        part = 'body' if z < 17 else 'lid'
        for sy in (-1, 1): box(part, 'darksteel', 0, sy * (D1 / 2 - .2), z, W1 - .4, .6, 1.3, .2)
        for sx in (-1, 1): box(part, 'darksteel', sx * (W1 / 2 - .2), 0, z, .6, D1 - .4, 1.3, .2)
    for x in (-W * .36, -W * .13, W * .13, W * .36): box('body', 'darksteel', x, -D1 / 2 + .15, 9.1, 1.1, .5, 13.6, .18)
    box('lid', 'graphite', 0, 0, H - .55, W1 - 8, D1 - 6, .5, .2)
    for x in (-W * .34, 0, W * .34):
        if x: strap_over(x, D1, 17.9, H - .6, 'darksteel', 'lid', 2.2)
        latch(x, -D1 / 2 - .2, 17.8, 1.25)
    corner_caps(W1, D1, .3, H - .7, 4.0, mat='steel')
    side_handles(W1, 0, 11, 8, 4.4)

def hand_toolbox():
    W, D, H = 18, 9, 10
    D1 = D - .9
    box('body', 'red', 0, 0, 2.5, W - .6, D1 - .3, 5.0, .5, 3)
    PIVOTS['lid'] = (0, D1 / 2, 5.0)
    prism('lid', 'red', [(-D1 / 2, 5.05), (D1 / 2, 5.05), (D1 / 2, 6.2), (D1 / 2 - 1.3, 7.4), (-D1 / 2 + 1.3, 7.4), (-D1 / 2, 6.2)], -W / 2 + .3, W / 2 - .3, 'x', .28)
    box('body', 'darksteel', 0, 0, 5.0, W - .45, D1 - .15, .24, .07)
    for sx in (-1, 1):
        x = sx * 6.6
        box('handle', 'steel', x, 0, 7.55, 1.6, 2.2, .4)
        rivet('handle', x, 0, 7.85, .35, 'z')
    tube('handle', 'steel', [(-6.6, 0, 7.5), (-4.4, 0, H - .55), (4.4, 0, H - .55), (6.6, 0, 7.5)], .42, .9)
    cyl('grip', 'rubber', 0, 0, H - .55, .78, 6.6, 'x', 20, .3)
    for x in (-2.6, -1.3, 0, 1.3, 2.6): cyl('grip', 'black', x, 0, H - .55, .82, .18, 'x', 20, .05)
    latch(0, -D1 / 2 + .05, 5.0, .85)

def parts_organizer():
    W, D, H = 24, 17, 18
    D1 = D - 1.4
    bm_top = 13.2
    prism('body', 'slate', chamfz(W - 3.2, D1 - 2.4, 1.2), .2, 3, 'z', .4)
    box('body', 'slate', 0, 0, 8.1, W - 1.8, D1 - 1.1, 10.2, 1.0, 3, taper=(1.05, 1.06))
    box('body', 'slate', 0, 0, bm_top - .2, W - .5, D1, 1.3, .35)
    for x in (-8.5, -4.2, 4.2, 8.5):
        for sy in (-1, 1): box('ribs', 'slate', x, sy * (D1 / 2 - .55), 6.4, 1.3, .9, 10.6, .4)
    for sx in (-1, 1): box('ribs', 'slate', sx * (W / 2 - .9), 0, 6.4, .9, 2.0, 10.6, .35)
    # compartment tray under the smoked lid
    box('tray', 'slate', 0, 0, bm_top + .65, W - 2.0, D1 - 1.6, .4, .1)
    for i in range(5): box('tray', 'slate', -W / 2 + 1.2 + i * (W - 2.4) / 4, 0, bm_top + 1.8, .35, D1 - 1.6, 2.4, .08)
    for j in range(3): box('tray', 'slate', 0, -D1 / 2 + 1 + j * (D1 - 2) / 2, bm_top + 1.8, W - 2.2, .35, 2.4, .08)
    PIVOTS['lid'] = (0, D1 / 2, bm_top + .5)
    for sy in (-1, 1): box('lid', 'slate', 0, sy * (D1 / 2 - .4), bm_top + .9, W - .3, .8, 1.0, .22)
    for sx in (-1, 1): box('lid', 'slate', sx * (W / 2 - .55), 0, bm_top + .9, .8, D1 - 1.4, 1.0, .22)
    prism('lid_window', 'smoke', chamfz(W - 1.6, D1 - 1.2, 1.2), bm_top + 1.3, H - .5, 'z', .5)
    for x in (-7, 7):
        cyl('lid', 'darksteel', x, D1 / 2 - .2, bm_top + 1.4, .5, 3, 'x', 14)
        box('latches', 'cream', x * 1.02, -D1 / 2 - .2, bm_top - .2, 3.2, .8, 4.2, .35)
        box('latches', 'cream', x * 1.02, -D1 / 2 - .65, bm_top - .9, 2.0, .35, 1.6, .15)
    for sx in (-1, 1): box('handle', 'cream', sx * 4.4, -D1 / 2 - .3, 8.0, 1.5, .9, 3.0, .35)
    tube('handle', 'cream', [(-4.4, -D1 / 2 - .5, 8.6), (-4.4, -D1 / 2 - .9, 7.0), (4.4, -D1 / 2 - .9, 7.0), (4.4, -D1 / 2 - .5, 8.6)], .48)
    cyl('handle', 'rubber', 0, -D1 / 2 - .9, 7.0, .68, 5.2, 'x', 18, .2)

def rolling_tool_cabinet():
    W, D, H = 30, 21, 38
    W1, D1 = W - 3.6, D - 2
    z0 = 6.2; h = H - z0 - 1.6
    x0 = -1.4
    box('body', 'red', x0, 0, z0 + h / 2, W1, D1, h, .5, 3)
    box('top', 'red', x0, 0, H - 1.35, W1 + .5, D1 + .5, .7, .25)
    box('top', 'rubber', x0, 0, H - .98, W1 - 1.4, D1 - 1.4, .14, 0)
    for sy in (-1, 1): box('top', 'red', x0, sy * (D1 / 2 - .1), H - .55, W1 + .5, .7, 1.1, .22)
    for sx in (-1, 1): box('top', 'red', x0 + sx * (W1 / 2 - .1), 0, H - .55, .7, D1 - .8, 1.1, .22)
    dh = (h - 2.6) / 5
    for i in range(5): drawer(f'drawer_{5 - i}', x0, z0 + 1.3 + dh * (i + .5), W1 - 2.4, dh - .45, -D1 / 2, 'red', 11)
    for sx in (-1, 1):
        for sy in (-1, 1): caster(x0 + sx * (W1 / 2 - 2.6), sy * (D1 / 2 - 2.6), 2.5)
    hx = x0 + W1 / 2
    tube('push_handle', 'brushed', [(hx, -6, H - 5), (hx + 2.9, -6, H - 5), (hx + 2.9, 6, H - 5), (hx, 6, H - 5)], .6, 1.6)
    for sy in (-1, 1): box('push_handle', 'darksteel', hx + .2, sy * 6, H - 5, .5, 2.2, 2.2)

def tall_tool_chest():
    W, D, H = 30, 20, 49
    W1, D1 = W - 3.2, D - 1.8
    x0 = -1.2
    box('body', 'navy', x0, 0, 4.5 + (H - 6) / 2, W1, D1, H - 6, .45, 3)
    for sy in (-1, 1): box('top', 'navy', x0, sy * (D1 / 2 - .1), H - 1.0, W1 + .5, .7, 1.1, .22)
    for sx in (-1, 1): box('top', 'navy', x0 + sx * (W1 / 2 - .1), 0, H - 1.0, .7, D1 - .8, 1.1, .22)
    box('top', 'rubber', x0, 0, H - 1.4, W1 - 1.4, D1 - 1.4, .14, 0)
    keyplate(x0, -D1 / 2, H - 3.0, .6)
    for i in range(4): drawer(f'drawer_{i + 1}', x0, H - 6.0 - i * 3.6, W1 - 2.2, 3.2, -D1 / 2, 'navy', 17)
    for i, sx in enumerate((-1, 1)):
        w = (W1 - 2.6) / 2
        door(f'door_{"left" if sx < 0 else "right"}', x0 + sx * (w / 2 + .08), 18.2, w, 24, -D1 / 2, 'navy', sx)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('feet', 'navy', x0 + sx * (W1 / 2 - 1.7), sy * (D1 / 2 - 1.7), 2.4, 3.0, 3.0, 4.8, .35, taper=(1.25, 1.25))
    hx = x0 + W1 / 2
    tube('side_handle', 'steel', [(hx, -5, H - 14), (hx + 2.2, -5, H - 14), (hx + 2.2, 4, H - 14), (hx, 4, H - 14)], .5, 1.2)

def wall_safe():
    W, D, H = 17, 8, 17
    # flange sits in front of the wall plane; the body goes back into the wall cut-out
    box('body', 'graphite', 0, 1.0, H / 2, W - 3, D - 2.6, H - 3, .5)
    fy = -D / 2 + 2.2
    for z in (.85, H - .85): box('flange', 'graphite', 0, fy, z, W, 1.2, 1.7, .35)
    for x in (-W / 2 + .85, W / 2 - .85): box('flange', 'graphite', x, fy, H / 2, 1.7, 1.2, H - 3.2, .35)
    for x in (-W / 2 + .85, W / 2 - .85):
        for z in (.85, H - .85): rivet('flange', x, fy - .7, z, .4)
    door('door', 0, H / 2, W - 4, H - 4, fy - .2, 'graphite', 1, False, t=1.1)
    cyl('knob', 'brushed', -3.3, fy - 2.0, H / 2, 1.7, 1.4, 'y', 28, .3)
    cyl('knob', 'steel', -3.3, fy - 1.4, H / 2, 2.0, .35, 'y', 28)
    keypad(1.4, fy - 1.3, H / 2, .95)

def floor_safe():
    W, D, H = 22, 22, 32
    D1 = D - 2.4
    carcass(W - .4, D1, 2.4, H - 2.4, 'graphite', bev=.9)
    feet(W - .4, D1, 2.6, 4.0, .6, 'graphite')
    y = -D1 / 2
    box('frame', 'hole', 0, y - .02, 2.4 + (H - 2.4) / 2, W - 3.4, .1, H - 5.4, 0)
    door('door', 0, 2.4 + (H - 2.4) / 2, W - 3.9, H - 5.9, y - .1, 'graphite', 1, False, t=1.3)
    for z in (9, H - 6): box('door', 'steel', W / 2 - 1.9, y - 1.3, z, 1.8, 1.0, 3.6, .3)
    cyl('knob', 'brushed', -4.6, y - 2.4, H * .53, 1.6, 1.4, 'y', 28, .3)
    cyl('knob', 'steel', -4.6, y - 1.7, H * .53, 2.0, .4, 'y', 28)
    keypad(1.4, y - 1.4, H * .55, .95)

def locker():
    W, D, H = 16, 18, 72
    D1 = D - 1.4
    carcass(W, D1, 3, H - 3, 'tan', bev=.3)
    feet(W, D1, 3.2, 2.4, 0, 'tan')
    y = -D1 / 2
    door('door', 0, 3 + (H - 3) / 2, W - 2.4, H - 6.4, y, 'tan', 1, False)
    for z in (13, H - 13): louvres(0, y - .8, z - 2.2, 7.5, 4, 1.45, 'door', 'tan')
    grip_plate(-3.4, y - .8, H * .46, 2.4, 6.0, part='door', mat='steel')

def medical_case():
    W, D, H = 25, 17, 16
    bh = case_body(W, D, H, 'ivory', 'ivory', .36, True, False, True, False)
    y = -(D - 1.2) / 2
    box('trim', 'trimorange', 0, 0, bh + .1, W - .5, D - 1.6, .55, .1)
    prism('trim', 'trimorange', [(-8, .7), (8, .7), (6.8, 2.6), (-6.8, 2.6)], y - .05, y + .9, 'y', .15)
    box('body', 'ivory', 0, y + .55, bh * .55, W * .5, .75, bh * .5, .35)
    # neutral medical badge: a two-tone capsule
    cyl('badge', 'trimorange', -1.5, y + .08, bh * .55, 1.25, .3, 'y', 20)
    box('badge', 'trimorange', -.75, y + .08, bh * .55, 1.5, .3, 2.5, 0)
    box('badge', 'slate', .75, y + .08, bh * .55, 1.5, .3, 2.5, 0)
    cyl('badge', 'slate', 1.5, y + .08, bh * .55, 1.25, .3, 'y', 20)
    for sx in (-1, 1): box('lid', 'black', sx * (W / 2 - 2.4), -2, H - .5, 2.0, 5.0, .9, .35)
    side_handles(W - 1.2, 0, bh * .66, 6, 3.2)

# ================================================================ twenty additions
def military_supply_crate():
    W, D, H = 48, 24, 23
    W1, D1 = W - 1, D - 1.8
    plank_box(W1, D1, .8, 15.4, 'w_brown', 4)
    PIVOTS['lid'] = (0, D1 / 2, 16.3)
    plank_box(W1 + .2, D1 + .2, 16.4, 5.4, 'w_brown', 2, 'lid')
    for i in range(5): box('lid', 'w_brown', 0, -D1 / 2 + D1 / 10 + i * D1 / 5, H - .7, W1 - .2, D1 / 5 - .16, 1.0, .2)
    corner_caps(W1, D1, .5, H - 1.0, 4.0, mat='steel')
    for x in (-W * .27, W * .27):
        strap_over(x, D1, .6, H - 1.0, 'darksteel', 'straps', 2.4)
        latch(x, -D1 / 2 - .35, 16.3, 1.25)
    for x in (-W * .27, 0, W * .27): box('corners', 'steel', x, -D1 / 2 - .2, 2.0, 3.2, .45, 2.6)
    box('lock', 'steel', 0, -D1 / 2 - .25, 15.8, 2.2, .5, 2.6)
    side_handles(W1 + .1, 0, 10, 8, 4.4)

def rolling_cargo_case():
    W, D, H = 30, 20, 32
    W1, D1 = W - 2.4, D - 2
    prism('body', 'slate', chamfz(W1 - 1.4, D1 - 1.4, 1.8), 3.2, 24.5, 'z', .6)
    for x in (-W1 / 2 + 2, -W1 * .2, W1 * .2, W1 / 2 - 2):
        for sy in (-1, 1): box('ribs', 'slate', x, sy * (D1 / 2 - .55), 13.5, 2.0, .9, 18.5, .42)
    box('body', 'slate', 0, 0, 24.0, W1, D1, 1.6, .45)
    PIVOTS['lid'] = (0, D1 / 2, 25)
    prism('lid', 'slate', chamfz(W1 + .2, D1 + .2, 2.0), 25, 28.2, 'z', .5)
    prism('lid', 'slate', chamfz(W1 - 1.6, D1 - 1.6, 2.2), 28.2, H - .9, 'z', .9, 3)
    for x in (-7.5, 0, 7.5): box('lid', 'slate', x, 0, H - .65, 2.2, D1 - 2.4, 1.0, .4)
    for x in (-W1 * .3, W1 * .3): latch(x, -D1 / 2 - .25, 25, 1.35, 'gunmetal')
    for sx in (-1, 1):
        wheel(sx * (W1 / 2 - .2), D1 / 2 - 3.2, 3.6, 3.6, 2.6)
        foot(sx * (W1 / 2 - 3), -D1 / 2 + 3, 3.4, 3.4, 'slate')
    cyl('axle', 'darksteel', 0, D1 / 2 - 3.2, 3.6, .6, W1 - 1, 'x', 14)
    tube('tow_handle', 'gunmetal', [(-7, D1 / 2 + .2, 17), (-7, D1 / 2 + .2, 26.5), (7, D1 / 2 + .2, 26.5), (7, D1 / 2 + .2, 17)], .55, 1.2)
    grip_plate(-W1 / 2 + .7, 0, 18.5, 6, 4.6, '-x', 'handles', 'gunmetal')
    grip_plate(W1 / 2 - .7, 0, 18.5, 6, 4.6, 'x', 'handles', 'gunmetal')

def jobsite_lockbox():
    W, D, H = 42, 24, 30
    W1, D1 = W - 1.4, D - 1.4
    box('body', 'grey', 0, 0, 3.6 + 9.2, W1 - .5, D1 - .5, 18.4, .6)
    PIVOTS['lid'] = (0, D1 / 2, 22)
    prism('lid', 'grey', [(-D1 / 2, 22.1), (D1 / 2, 22.1), (D1 / 2, H), (-D1 / 2 + 8.5, H), (-D1 / 2, 24.2)], -W1 / 2, W1 / 2, 'x', .5)
    box('body', 'darksteel', 0, 0, 22.0, W1 - .2, D1 - .2, .5, .14)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('feet', 'grey', sx * (W1 / 2 - 2.4), sy * (D1 / 2 - 2.4), 2.0, 4.0, 4.0, 4.0, .4, taper=(1.15, 1.15))
    latch(0, -D1 / 2 - .1, 22, 1.5)
    side_handles(W1 - .4, 0, 15.5, 7.5, 5)
    for x in (-W1 / 2 + 3, W1 / 2 - 3): cyl('hinges', 'darksteel', x, D1 / 2 + .1, 22, .6, 4, 'x', 14)

def hard_equipment_trunk():
    W, D, H = 48, 22, 24
    W1, D1 = W - 1.4, D - 1.6
    box('body', 'black', 0, 0, 9.4, W1 - .8, D1 - .8, 16.6, .5)
    PIVOTS['lid'] = (0, D1 / 2, 18)
    box('lid', 'black', 0, 0, 20.8, W1 - .6, D1 - .6, 5.2, .5)
    for z, part in ((1.4, 'body'), (17.2, 'body'), (18.8, 'lid'), (H - .9, 'lid')):
        for sy in (-1, 1): box('edge_trim', 'steel', 0, sy * (D1 / 2 - .15), z, W1, .6, 1.0, .22)
        for sx in (-1, 1): box('edge_trim', 'steel', sx * (W1 / 2 - .15), 0, z, .6, D1 - .6, 1.0, .22)
    for sx in (-1, 1):
        for sy in (-1, 1): box('edge_trim', 'steel', sx * (W1 / 2 - .15), sy * (D1 / 2 - .15), H / 2, 1.0, 1.0, H - 1.2, .28)
    box('lid', 'hole', -8.5, 0, H - .45, 15, D1 - 6, .2, 0); box('lid', 'black', -8.5, 0, H - .25, 14, D1 - 7, .4, .15)
    box('lid', 'black', 9.5, 0, H - .25, 14, D1 - 7, .4, .15)
    for x in (-13, 0, 13): latch(x, -D1 / 2 - .15, 18, 1.15)
    for x in (-10.5, 10.5): grip_plate(x, -D1 / 2 + .35, 8.5, 7.5, 3.8)
    for x in (-18, -4, 4, 18):
        for z in (3.5, 15): rivet('body', x, -D1 / 2 + .35, z, .35)
    side_handles(W1 - .5, 0, 10, 6.5, 4.4)
    feet(W1, D1, 1.2, 3.4, .2, 'steel')

def expedition_cooler():
    W, D, H = 32, 20, 22
    bh = case_body(W, D, H, 'ivory', 'ivory', .34, False, False, True, False)
    y = -(D - 1.2) / 2
    box('seal', 'trimorange', 0, 0, bh + .1, W - .3, D - 1.4, .7, .15)
    prism('trim', 'trimorange', [(-11, .8), (11, .8), (9.6, 3.0), (-9.6, 3.0)], y - .1, y + .9, 'y', .18)
    prism('body', 'ivory', chamf(W * .5, bh * .46, 1.6, 0, bh * .32), y + .15, y + 1.0, 'y', .28)
    for x in (-7, 0, 7): box('lid', 'ivory', x, 0, H - .45, 2.0, D - 5, .7, .28)
    for sx in (-1, 1): box('lid', 'black', sx * (W / 2 - 3), -3.5, H - .45, 2.2, 4.5, 1.0, .4)
    side_handles(W - 1.2, 0, bh * .6, 7.5, 4.4)

def double_workshop_cabinet():
    W, D, H = 36, 20, 72
    D1 = D - 1.4
    carcass(W - .6, D1, 4, H - 4, 'red', bev=.45)
    for sx in (-1, 1):
        for sy in (-1, 1): box('feet', 'red', sx * (W / 2 - 2.4), sy * (D1 / 2 - 1.9), 2.1, 3.0, 3.0, 4.2, .35, taper=(1.3, 1.3))
    y = -D1 / 2
    w = (W - 4.2) / 2
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        door(n, sx * (w / 2 + .1), 4 + (H - 4) / 2, w, H - 8, y, 'red', sx)
        louvres(sx * (w / 2 + .1), y - .8, 9.5, 8.5, 5, 1.6, n, 'red')

def workbench_drawer_cabinet():
    W, D, H = 60, 24, 36
    W1, D1 = W - 3, D - 2
    carcass(W1, D1, 4, H - 6.2, 'navy')
    box('countertop', 'gunmetal', 0, -.1, H - 1.1, W, D - .3, 2.2, .45, 3)
    y = -D1 / 2
    dh = (H - 8.6) / 4
    for c, sx in enumerate((-1, 1)):
        for i in range(4):
            drawer(f'drawer_{"left" if sx < 0 else "right"}_{4 - i}', sx * (W1 / 4 - .35), 5.2 + dh * (i + .5), W1 / 2 - 2.0, dh - .5, y, 'navy', 12)
    for sx in (-1, 1):
        for sy in (-1, 1): box('feet', 'navy', sx * (W1 / 2 - 1.9), sy * (D1 / 2 - 1.9), 2.1, 3.4, 3.4, 4.2, .4, taper=(1.2, 1.2))

def file_cabinet():
    W, D, H = 18, 25, 52
    D1 = D - 1.8
    carcass(W, D1, 0, H, 'grey', bev=.3)
    y = -D1 / 2
    dh = (H - 3) / 4
    for i in range(4): drawer(f'drawer_{4 - i}', 0, 1.5 + dh * (i + .5), W - 2.2, dh - .7, y, 'grey', 8, label=True)

def six_drawer_dresser():
    W, D, H = 52, 20, 34
    W1, D1 = W - 2.4, D - 2
    carcass(W1, D1, 4, H - 6, 'w_brown', bev=.3)
    box('top', 'w_brown', 0, -.2, H - 1.0, W, D - .5, 2.0, .45, 3)
    y = -D1 / 2
    dh = (H - 8) / 3
    for sx in (-1, 1):
        for i in range(3):
            drawer(f'drawer_{"left" if sx < 0 else "right"}_{3 - i}', sx * (W1 / 4 - .4), 5 + dh * (i + .5), W1 / 2 - 2.2, dh - .6, y, 'w_warm', 9)
    for sx in (-1, 1):
        for sy in (-1, 1): box('feet', 'w_brown', sx * (W1 / 2 - 2.0), sy * (D1 / 2 - 2.0), 2.1, 3.6, 3.6, 4.2, .4, taper=(1.2, 1.2))
    box('body', 'w_brown', 0, y + .5, 4.6, W1 - 6, .8, 1.6, .2)

def blanket_chest():
    W, D, H = 44, 21, 23
    W1, D1 = W - 2.4, D - 2
    plank_box(W1, D1, 3.4, 15, 'w_brown', 3)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('frame', 'w_dark', sx * (W1 / 2 - .7), sy * (D1 / 2 - .7), 10.9, 1.8, 1.8, 15.1, .3)
    for sy in (-1, 1): box('frame', 'w_brown', 0, sy * (D1 / 2 - .2), 3.8, W1 + .6, 1.0, 2.2, .35)
    for sx in (-1, 1): box('frame', 'w_brown', sx * (W1 / 2 - .2), 0, 3.8, 1.0, D1 - 1.0, 2.2, .35)
    for sx in (-1, 1):
        for sy in (-1, 1): prism('feet', 'w_brown', [(sx * (W1 / 2 + .3), 0), (sx * (W1 / 2 - 3.2), 0), (sx * (W1 / 2 - 5.2), 2.8), (sx * (W1 / 2 + .3), 2.8)], sy * (D1 / 2 + .3), sy * (D1 / 2 - 1.3), 'y', .25)
    PIVOTS['lid'] = (0, D1 / 2, 18.6)
    box('lid', 'w_brown', 0, -.2, H - 3.0, W - .4, D - .6, 2.0, .5, 3)
    for i in range(3): box('lid', 'w_brown', 0, -D1 / 3 + i * D1 / 3, H - 1.4, W - 2.6, D1 / 3 - .15, 1.2, .3)
    keyplate(0, -D1 / 2 - .1, 16.8, 1.25)
    box('lock', 'steel', 0, -D / 2 + .2, 19.6, 1.6, .5, 2.6)
    side_handles(W1 + .2, 0, 12.5, 6.5, 4.0)

def supply_cupboard():
    W, D, H = 36, 20, 72
    D1 = D - 1.4
    carcass(W - 1, D1, 3.4, H - 3.4, 'ivory', bev=.5)
    for sx in (-1, 1):
        for sy in (-1, 1): box('feet', 'ivory', sx * (W / 2 - 2.6), sy * (D1 / 2 - 1.9), 1.8, 2.8, 2.8, 3.6, .3, taper=(1.3, 1.3))
    w = (W - 6) / 2
    for sx in (-1, 1):
        door(f'door_{"left" if sx < 0 else "right"}', sx * (w / 2 + .1), 3.4 + (H - 3.4) / 2, w, H - 8.4, -D1 / 2, 'ivory', sx)

def double_locker():
    W, D, H = 44, 20, 47
    D1 = D - 1.4
    carcass(W - .6, D1, 3, H - 3, 'grey', bev=.45)
    for sx in (-1, 1): box('feet', 'grey', sx * (W / 2 - 3.6), 0, 1.6, 5.6, D1 - 1, 3.2, .45, taper=(1.15, 1.05))
    w = (W - 4.4) / 2
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        door(n, sx * (w / 2 + .1), 3 + (H - 3) / 2, w, H - 7.4, -D1 / 2, 'grey', sx)
        for z in (9.5, H - 14): louvres(sx * (w / 2 + .1), -D1 / 2 - .8, z, 9, 4, 1.5, n, 'grey')

def double_vault():
    W, D, H = 48, 30, 45
    D1 = D - 3
    carcass(W - .4, D1, 1.4, H - 1.4, 'graphite', bev=1.1)
    feet(W - 1, D1, 1.8, 5.0, .4, 'graphite')
    y = -D1 / 2
    box('frame', 'hole', 0, y - .02, 1.4 + (H - 1.4) / 2, W - 6.4, .1, H - 7.4, 0)
    w = (W - 7) / 2
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        door(n, sx * (w / 2 + .08), 1.4 + (H - 1.4) / 2, w, H - 8, y - .1, 'graphite', sx, False, t=1.4)
        for z in (10.5, H - 10):
            box(n, 'steel', sx * (w + .4), y - 1.75, z, 4.2, .7, 4.8, .25)
            cyl(n, 'darksteel', sx * (w + 2.4), y - 1.5, z, .9, 5.0, 'z', 16)
            for dz in (-1.4, 1.4): rivet(n, sx * (w - .4), y - 2.15, z + dz, .42)
    spoke_wheel(0, y - 1.3, H * .5, 5.6)

def mesh_parts_cage():
    W, D, H = 40, 32, 46
    W1, D1 = W - 1.6, D - 1.6
    z0, z1 = 3.0, H - .6
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('frame', 'gunmetal', sx * (W1 / 2 - .8), sy * (D1 / 2 - .8), (z0 + z1) / 2, 1.8, 1.8, z1 - z0, .25)
            box('feet', 'darksteel', sx * (W1 / 2 - .8), sy * (D1 / 2 - .8), 1.5, 3.2, 3.2, 3.0, .35)
            box('frame', 'steel', sx * (W1 / 2 - .8), sy * (D1 / 2 - .8), z1, 2.6, 2.6, 1.2, .3)
    for z in (z0, z1 - .2):
        for sy in (-1, 1): box('frame', 'gunmetal', 0, sy * (D1 / 2 - .8), z, W1 - 2, 1.6, 1.6, .25)
        for sx in (-1, 1): box('frame', 'gunmetal', sx * (W1 / 2 - .8), 0, z, 1.6, D1 - 2, 1.6, .25)
    for z in (z0 + .2, 24): box('shelf', 'darksteel', 0, 0, z, W1 - 3, D1 - 3, .6, .15)
    def mesh_face(part, axis, at, u0, u1, v0, v1, step=2.7):
        r = .16
        for i in range(int((u1 - u0) / step) + 1):
            u = u0 + i * (u1 - u0) / int((u1 - u0) / step)
            if axis == 'y': box(part, 'steel', u, at, (v0 + v1) / 2, r * 2, r * 2, v1 - v0, 0)
            elif axis == 'x': box(part, 'steel', at, u, (v0 + v1) / 2, r * 2, r * 2, v1 - v0, 0)
            else: box(part, 'steel', u, (v0 + v1) / 2, at, r * 2, v1 - v0, r * 2, 0)
        for i in range(int((v1 - v0) / step) + 1):
            v = v0 + i * (v1 - v0) / int((v1 - v0) / step)
            if axis == 'y': box(part, 'steel', (u0 + u1) / 2, at, v, u1 - u0, r * 2, r * 2, 0)
            elif axis == 'x': box(part, 'steel', at, (u0 + u1) / 2, v, r * 2, u1 - u0, r * 2, 0)
            else: box(part, 'steel', (u0 + u1) / 2, v, at, u1 - u0, r * 2, r * 2, 0)
    for sx in (-1, 1): mesh_face('mesh', 'x', sx * (W1 / 2 - .8), -D1 / 2 + 1.6, D1 / 2 - 1.6, z0 + .8, z1 - 1)
    mesh_face('mesh', 'y', D1 / 2 - .8, -W1 / 2 + 1.6, W1 / 2 - 1.6, z0 + .8, z1 - 1)
    mesh_face('mesh', 'z', z1 - .2, -W1 / 2 + 1.6, W1 / 2 - 1.6, -D1 / 2 + 1.6, D1 / 2 - 1.6)
    fy = -D1 / 2 - .2
    dw = W1 - 9
    PIVOTS['door'] = (-dw / 2 + 2.6, fy, H / 2)
    for x in (-dw / 2 + 2.6, dw / 2 + 2.6): box('door', 'gunmetal', x, fy, (z0 + z1) / 2, 1.3, .9, z1 - z0 - 3, .2)
    for z in (z0 + 2, z1 - 2): box('door', 'gunmetal', 2.6, fy, z, dw, .9, 1.3, .2)
    mesh_face('door', 'y', fy, -dw / 2 + 3.2, dw / 2 + 2.0, z0 + 2.6, z1 - 2.6)
    for x in (-W1 / 2 + 3.2,): box('frame', 'gunmetal', x, -D1 / 2 + .8, (z0 + z1) / 2, 1.2, 1.2, z1 - z0, .2)
    mesh_face('mesh', 'y', -D1 / 2 + .8, -W1 / 2 + 1.6, -dw / 2 + 2.0, z0 + .8, z1 - 1, 2.0)
    for z in (10, z1 - 7): hinge(dw / 2 + 2.6, fy - .2, z, 4, 'door')
    box('lock', 'steel', -dw / 2 + 4.2, fy - .8, H * .48, 3.6, .9, 3.2, .3)
    cyl('lock', 'hole', -dw / 2 + 4.2, fy - 1.3, H * .48, .5, .2, 'y', 14, 0)

def wall_medicine_cabinet():
    W, D, H = 36, 11, 28
    D1 = D - 1.6
    back = D / 2
    yc = back - D1 / 2
    y = back - D1
    box('body', 'ivory', 0, back - .4, H / 2, W, .8, H, .3)
    for z in (.9, H - .9): box('body', 'ivory', 0, yc, z, W, D1, 1.8, .6, 3)
    for sx in (-1, 1): box('body', 'ivory', sx * (W / 2 - .9), yc, H / 2, 1.8, D1, H - 2.4, .6, 3)
    for z in (10, 18.2): box('shelves', 'ivory', 0, yc + .3, z, W - 3.4, D1 - 1.6, .5, .1)
    # decorative bottles and boxes (not loot)
    for x, z in ((-12, 2.4), (-9, 2.4), (-6.2, 2.4), (6, 10.3), (9.4, 10.3), (12.4, 10.3), (-11, 18.5), (-8, 18.5)):
        cyl('decor_bottles', 'ivory', x, yc, z + 2.1, 1.15, 4.0, 'z', 18, .35)
        cyl('decor_bottles', 'slate', x, yc, z + 4.5, .62, .9, 'z', 14)
        cyl('decor_bottles', 'trimorange', x, yc, z + 1.9, 1.19, 1.5, 'z', 18, 0)
    for x, z, w, h in ((8, 2.3, 7, 2.6), (8.5, 4.95, 5.5, 2.2), (-9, 10.3, 7, 3.0), (10, 18.5, 6, 3.2)):
        box('decor_boxes', 'canvas', x, yc, z + h / 2, w, 4.6, h, .25)
        box('decor_boxes', 'trimorange', x, yc - 2.32, z + h / 2, w - .4, .08, h * .34, 0)
    w = (W - 3) / 2
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        cx = sx * (w / 2 + .05); hh = H - 3
        PIVOTS[n] = (cx + sx * w / 2, y, H / 2)
        for x in (cx - w / 2 + 1.2, cx + w / 2 - 1.2): box(n, 'ivory', x, y - .5, H / 2, 2.4, 1.0, hh, .3)
        for z in (H / 2 - hh / 2 + 1.2, H / 2 + hh / 2 - 1.2): box(n, 'ivory', cx, y - .5, z, w - 4.6, 1.0, 2.4, .3)
        box(n + '_glass', 'glass', cx, y - .4, H / 2, w - 4.4, .25, hh - 4.4, 0)
        for dz in (7, -7): hinge(cx + sx * w / 2, y - .7, H / 2 + dz, 3, n)
        pull(cx - sx * (w / 2 - 1.2), y - 1.0, H / 2, 5.5, n, vertical=True)

def salvage_drum():
    W, H = 24, 36
    R = 10.6
    cyl('body', 'orange', 0, 0, 17.6, R, 30, 'z', 48, .4)
    for z in (10, 23): cyl('body', 'orange', 0, 0, z, R + .35, 1.1, 'z', 48, .4)
    cyl('base_rim', 'darksteel', 0, 0, 3.0, R + .75, 2.2, 'z', 48, .5)
    cyl('rim_clamp', 'darksteel', 0, 0, 32.6, R + .7, 1.6, 'z', 48, .45)
    PIVOTS['lid'] = (0, R, 33.6)
    cyl('lid', 'orange', 0, 0, 34.0, R + .35, 1.6, 'z', 48, .5)
    cyl('lid', 'orange', 0, 0, 34.9, R - 1.8, .5, 'z', 48, .2)
    tube('lid', 'orange', [((R - 3.4) * math.cos(a), (R - 3.4) * math.sin(a), 35.15) for a in [i * math.pi / 16 for i in range(32)]], .28, .01, 8, True)
    for sx in (-1, 1): box('handle', 'darksteel', sx * 3, 0, 35.2, 1.4, 1.6, .5)
    tube('handle', 'steel', [(-3, 0, 35.1), (-3, 0, H - .4), (3, 0, H - .4), (3, 0, 35.1)], .4, .8)
    for i in range(6):
        a = i * math.pi / 3
        foot_x, foot_y = (R - .6) * math.cos(a), (R - .6) * math.sin(a)
        box('feet', 'darksteel', foot_x, foot_y, 1.2, 3.6, 3.0, 2.4, .5, rot=None)
    for x in (-5.2, 5.2):
        y = -math.sqrt((R + .7) ** 2 - x * x)
        latch(x, y, 32.6, 1.25, part='clamps')
    y = -R - .1
    grip_plate(-5, -math.sqrt(R * R - 25) - .15, 21, 5.0, 4.6, part='handles')
    for sx in (-1, 1): grip_plate(sx * (R + .05), 0, 26.5, 5.0, 4.0, 'x' if sx > 0 else '-x')

def bulk_pallet_bin():
    W, D, H = 40, 32, 35
    W1, D1 = W - 1.4, D - 1.4
    box('body', 'grey', 0, 0, 17.4, W1 - 3.4, D1 - 3.4, 24.8, .6, taper=(1.035, 1.04))
    for sx in (-1, 1):
        for sy in (-1, 1): box('corner_supports', 'grey', sx * (W1 / 2 - 2.1), sy * (D1 / 2 - 2.1), 17.4, 3.4, 3.4, 25.4, .7)
    for z in (6.2, 17.5, 29):
        for sy in (-1, 1): box('ribs', 'grey', 0, sy * (D1 / 2 - 1.3), z, W1 - 4, 1.1, 1.8, .35)
        for sx in (-1, 1): box('ribs', 'grey', sx * (W1 / 2 - 1.3), 0, z, 1.1, D1 - 4, 1.8, .35)
    for x in (-8, 0, 8):
        for sy in (-1, 1): box('ribs', 'grey', x, sy * (D1 / 2 - 1.4), 17.5, 1.6, .9, 22, .3)
    for x in (-W1 / 2 + 3.2, 0, W1 / 2 - 3.2):
        for y in (-D1 / 2 + 3.2, D1 / 2 - 3.2): box('feet', 'grey', x, y, 2.6, 5.4, 5.4, 5.2, .7, taper=(1.12, 1.12))
    PIVOTS['lid'] = (0, D1 / 2, 30.2)
    prism('lid', 'grey', chamfz(W - .2, D - .4, 2.0), 30.2, 33.0, 'z', .5)
    prism('lid', 'grey', chamfz(W - 5, D - 5, 2.0), 33.0, H - .7, 'z', .45)
    for x in (-10, 0, 10): box('lid', 'grey', x, 0, H - .45, 2.6, D - 8, .8, .3)
    for x in (-10, 10): latch(x, -(D - .4) / 2 + .05, 30.4, 1.5, 'gunmetal')

def rolling_laundry_hamper():
    W, D, H = 36, 24, 34
    W1, D1 = W - 2, D - 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            tube('frame', 'navy', [(sx * (W1 / 2 - .8), sy * (D1 / 2 - .8), 5.6), (sx * (W1 / 2 - .8), sy * (D1 / 2 - .8), 30)], .8)
            caster(sx * (W1 / 2 - 1.4), sy * (D1 / 2 - 1.4), 2.5)
    for z in (8, 29.4):
        for sy in (-1, 1): tube('frame', 'navy', [(-W1 / 2 + .8, sy * (D1 / 2 - .8), z), (W1 / 2 - .8, sy * (D1 / 2 - .8), z)], .65)
        for sx in (-1, 1): tube('frame', 'navy', [(sx * (W1 / 2 - .8), -D1 / 2 + .8, z), (sx * (W1 / 2 - .8), D1 / 2 - .8, z)], .65)
    for sx in (-1, 1):
        x = sx * (W1 / 2 - .7)
        tube('frame', 'navy', [(x, -D1 / 2 + .8, 8), (x, D1 / 2 - .8, 29)], .45)
        tube('frame', 'navy', [(x, D1 / 2 - .8, 8), (x, -D1 / 2 + .8, 29)], .45)
    # canvas bag with a soft sag, built from stacked outlines
    def ring(w, d, z, wob):
        pts = []
        n = 48
        for i in range(n):
            a = 2 * math.pi * i / n
            cx, cy = math.cos(a), math.sin(a)
            k = 1 / max(abs(cx) ** 6 + abs(cy) ** 6, 1e-6) ** (1 / 6)
            f = 1 + wob * math.sin(a * 9 + z)
            pts.append(V(cx * k * w / 2 * f, cy * k * d / 2 * f, z))
        return pts
    bm = bmesh.new()
    rows = [(.78, 9.2, 0), (.9, 9.8, .006), (.985, 13, .012), (1.0, 18, .009), (.975, 23, .007), (.955, 27, .004), (.97, 29.2, 0)]
    R = [[bm.verts.new(p) for p in ring((W1 - 3.0) * s, (D1 - 2.0) * s, z, wob)] for s, z, wob in rows]
    for a, b in zip(R, R[1:]):
        for k in range(48): bm.faces.new([a[k], a[(k + 1) % 48], b[(k + 1) % 48], b[k]])
    bm.faces.new(list(reversed(R[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add_bm('bag', 'canvas', bm, [])
    PARTS[('bag', 'canvas')][-1][2][:] = [0.95] * len(PARTS[('bag', 'canvas')][-1][2])
    for x in (-12, -6, 0, 6, 12):
        cyl('bag_eyelets', 'darksteel', x, -(D1 - 2.0) * .485 - .1, 27.8, .5, .3, 'y', 12)
    tube('bag_seam', 'canvas', [(0, -(D1 - 2) * .5 - .1, 10), (0, -(D1 - 2) * .5 - .1, 27)], .16)
    PIVOTS['lid'] = (0, D1 / 2, 30)
    box('lid', 'navy', 0, 0, 31.3, W - .6, D - .6, 2.6, .9, 3)
    for sx in (-1, 1): box('handle', 'darksteel', sx * 3.4, 0, 32.8, 1.6, 1.8, .5)
    tube('handle', 'steel', [(-3.4, 0, 32.7), (-3.4, 0, H - .4), (3.4, 0, H - .4), (3.4, 0, 32.7)], .4, .8)

def medical_supply_cart():
    W, D, H = 25, 19, 40
    W1, D1 = W - 7.4, D - 2.4
    x0 = 2.8; z0 = 6.2
    box('body', 'ivory', x0, 0, z0 + 14.2, W1, D1, 28.4, .6, 3)
    box('top', 'ivory', x0, 0, z0 + 29.0, W1 + .8, D1 + .8, 1.4, .5, 3)
    dh = 26 / 5
    for i in range(5): drawer(f'drawer_{5 - i}', x0, z0 + 1.2 + dh * (i + .5), W1 - 2.2, dh - .5, -D1 / 2, 'ivory', 8)
    for sx in (-1, 1):
        x = x0 + sx * (W1 / 2 - 1.0)
        tube('push_rail', 'ivory', [(x, -D1 / 2 + 1.2, z0 + 29.5), (x, -D1 / 2 + 1.2, H - .6), (x, D1 / 2 - 1.2, H - .6), (x, D1 / 2 - 1.2, z0 + 29.5)], .6, 2.0)
        for sy in (-1, 1): caster(x0 + sx * (W1 / 2 - 1.8), sy * (D1 / 2 - 1.8), 2.4)
    bx = x0 - W1 / 2 - 2.6
    for z, n in ((25.0, 'side_bin_top'), (15.0, 'side_bin_bottom')):
        box(n, 'ivory', bx, 0, z - 2.6, 5.0, D1 * .62, .6, .2)
        for sy in (-1, 1): box(n, 'ivory', bx, sy * D1 * .31, z, 5.0, .6, 5.6, .22)
        for dx in (-2.3, 2.3): box(n, 'ivory', bx + dx, 0, z - .3, .6, D1 * .62, 5.0, .22)
    # neutral badge (two-tone capsule) on the top bin
    fx = bx - 2.7
    cyl('badge', 'trimorange', fx, -1.0, 25.2, .9, .3, 'x', 18); box('badge', 'trimorange', fx, -.5, 25.2, .3, 1.0, 1.8, 0)
    box('badge', 'slate', fx, .5, 25.2, .3, 1.0, 1.8, 0); cyl('badge', 'slate', fx, 1.0, 25.2, .9, .3, 'x', 18)

def server_transport_case():
    W, D, H = 44, 24, 27
    W1, D1 = W - 1.6, D - 1.6
    box('body', 'black', 0, 0, H / 2 + .2, W1 - .6, D1 - .6, H - 2.4, .6)
    for z in (1.6, H - 1.6):
        for sy in (-1, 1): box('edge_trim', 'gunmetal', 0, sy * (D1 / 2 - .3), z, W1 - 3, 1.0, 1.6, .3)
        for sx in (-1, 1): box('edge_trim', 'gunmetal', sx * (W1 / 2 - .3), 0, z, 1.0, D1 - 3, 1.6, .3)
    for sx in (-1, 1):
        for sy in (-1, 1): box('edge_trim', 'gunmetal', sx * (W1 / 2 - .5), sy * (D1 / 2 - .5), H / 2, 1.5, 1.5, H - 1.6, .4)
    corner_caps(W1, D1, .2, H - .5, 4.2, mat='steel')
    y = -D1 / 2 + .25
    for i, x in enumerate((-8.4, 8.4)):
        n = f'access_panel_{i + 1}'
        PIVOTS[n] = (x + (-1 if x < 0 else 1) * 7.8, y, H / 2)
        box(n, 'gunmetal', x, y - .3, H / 2, 15.6, .7, H - 7, .25)
        louvres(x, y - .65, H / 2 - 5, 7.5, 7, 1.7, n, 'gunmetal')
        for dz in (-7.5, 7.5): hinge(x + (-1 if x < 0 else 1) * 7.8, y - .5, H / 2 + dz, 3, n)
        box(n, 'steel', x - (-1 if x < 0 else 1) * 6.2, y - .85, H / 2, 1.2, .5, 3.4, .2)
    for x in (-12, 12): grip_plate(x, 0, H - .7, 7, 3, 'y', 'top_grips') if False else None
    for x in (-13, 13):
        box('top_grips', 'steel', x, 0, H - .75, 8, 6, .7, .25)
        box('top_grips', 'hole', x, 0, H - .42, 5.6, 3.6, .14, 0)
        box('top_grips', 'darksteel', x, 0, H - .22, 6, .9, .45, .15)
    side_handles(W1 - .2, 0, H * .55, 7, 4.6)

# ================================================================ armory twelve
def framed_panel(W, H, z0, y, mat, frame, part='panel', t=2.0, fw=2.2):
    for x in (-W / 2 + fw / 2, W / 2 - fw / 2): box('frame', frame, x, y, z0 + H / 2, fw, t, H - 1.0, .4)
    for z in (z0 + fw / 2, z0 + H - fw / 2): box('frame', frame, 0, y, z, W - 1.0, t, fw, .4)
    for sx in (-1, 1):
        for z, s in ((z0, 1), (z0 + H, -1)):
            x = sx * W / 2
            prism('corners', 'steel', [(x, z), (x - sx * 4.2, z), (x, z + s * 4.2)], y - t / 2 - .35, y + t / 2, 'y', .2)
            rivet('corners', x - sx * 1.3, y - t / 2 - .4, z + s * 1.3, .5)

def l_hook(part, x, y, z, reach=3.4, up=2.8, mat='steel', r=.5):
    box(part, mat, x, y - .15, z + .6, 1.8, .35, 3.6, .14)
    tube(part, mat, [(x, y, z), (x, y - reach, z), (x, y - reach, z + up)], r, .9)
    ball(part, mat, x, y - reach, z + up, r * 1.15)

def wall_gun_rack():
    W, D, H = 48, 7, 32
    back = D / 2
    H1 = H - 2.6
    for i in range(6): box('panel', 'w_brown', 0, back - .7, .6 + (H1 - 1.2) / 12 * (2 * i + 1), W - 3, 1.2, (H1 - 1.2) / 6 - .14, .2)
    framed_panel(W, H1, 0, back - 1.0, 'w_brown', 'graphite', t=2.0, fw=2.2)
    for x in (-W * .32, W * .32):
        box('wall_tabs', 'darksteel', x, back - .4, H1 + .9, 3.2, .8, 3.4, .4)
        cyl('wall_tabs', 'hole', x, back - .85, H1 + 1.4, .6, .2, 'y', 14, 0)
    for k, z in enumerate((5.4, 13.4, 21.4)):
        box('supports', 'w_warm', 0, back - 2.2, z, W - 9, 2.2, 1.6, .35)
        for sx in (-1, 1): l_hook('supports', sx * (W / 2 - 7), back - 1.6 - 1.6, z + 1.3, 2.9, 2.8)
        mark(f'slot_{3 - k}', 0, back - 5.0, z + 2.2)

def wood_gun_rack():
    W, D, H = 39, 18, 49
    for sx in (-1, 1):
        x = sx * (W / 2 - 1.6)
        prism('side_panels', 'w_warm', [(-D / 2 + .4, 2.5), (D / 2 - .4, 2.5), (D / 2 - .4, H - .6), (D / 2 - 5.5, H - .6)], x - 1.4, x + 1.4, 'x', .4)
        box('caps', 'steel', x, D / 2 - 3.0, H - .7, 3.3, 5.6, 1.4, .3)
        box('feet', 'steel', x, -D / 2 + 2.0, 1.6, 3.6, 4.0, 3.2, .4)
        box('feet', 'steel', x, D / 2 - 2.0, 1.6, 3.6, 4.0, 3.2, .4)
        rivet('caps', sx * (W / 2 - .15), D / 2 - 6, 27, .6, 'x')
    box('base', 'w_warm', 0, 0, 4.6, W - 4.6, D - 1.2, 3.2, .4)
    box('base', 'w_warm', 0, -D / 2 + 1.0, 7.0, W - 4.6, 1.2, 2.2, .3)
    for i in range(8): box('back_slats', 'w_brown', 0, D / 2 - 1.2, 8 + i * 4.8, W - 4.6, 1.0, 4.66, .18)
    box('rails', 'w_warm', 0, D / 2 - 5.6, 40.5, W - 4.6, 1.6, 2.6, .35)
    box('rails', 'w_warm', 0, D / 2 - 2.0, H - 2.4, W - 4.6, 2.4, 3.6, .4)
    for i in range(7):
        x = -(W - 9) / 2 + i * (W - 9) / 6
        prism('dividers', 'w_warm', [(-D / 2 + 1.0, 6.0), (D / 2 - 1.6, 6.0), (D / 2 - 1.6, 41.6), (D / 2 - 6.6, 41.6), (D / 2 - 6.6, 16), (D / 2 - 9, 10.5), (-D / 2 + 1.0, 8.6)], x - .55, x + .55, 'x', .22)
    for i in range(6): mark(f'slot_{i + 1}', -(W - 9) / 2 + (i + .5) * (W - 9) / 6, -.5, 6.4)

def pegboard(W, H, z0, y, mat, step=2.6):
    box('board', mat, 0, y, z0 + H / 2, W, .9, H, .15)
    nx, nz = int((W - 4) / step), int((H - 4) / step)
    for i in range(nx + 1):
        for j in range(nz + 1):
            cyl('peg_holes', 'hole', -nx * step / 2 + i * step, y - .47, z0 + H / 2 - nz * step / 2 + j * step, .36, .08, 'y', 10, 0)

def tactical_pegboard():
    W, D, H = 48, 5, 30
    back = D / 2
    H1 = H - 2.4
    y = back - 1.0
    pegboard(W - 3, H1 - 3, 1.5, y, 'graphite')
    framed_panel(W, H1, 0, y, 'graphite', 'gunmetal', t=2.0, fw=2.0)
    for x in (-W * .32, W * .32):
        box('wall_tabs', 'darksteel', x, back - .4, H1 + .8, 3.0, .8, 3.2, .4)
        cyl('wall_tabs', 'hole', x, back - .85, H1 + 1.3, .6, .2, 'y', 14, 0)
    spots = [(-13, 17.5), (2, 19), (15, 20.5), (-14, 6.5), (-4, 7.5), (6, 8.5), (15.5, 9.5)]
    for k, (x, z) in enumerate(spots):
        l_hook('hooks', x, y - .45, z, 2.9, 1.7, 'steel', .48)
        if k < 6: mark(f'slot_{k + 1}', x, y - 3.0, z + 1.5)

def industrial_gun_rack():
    W, D, H = 42, 18, 54
    for sx in (-1, 1):
        x = sx * (W / 2 - 1.8)
        box('frame', 'graphite', x, 0, 3 + (H - 6) / 2, 3.2, D - 1, H - 6, .45)
        for z in (16, 40):
            for i in range(4):
                box('vents', 'hole', sx * (W / 2 - .17), 0, z + i * 1.6, .1, 6, .7, 0)
                box('vents', 'gunmetal', sx * (W / 2 - .08), 0, z + i * 1.6 + .45, .16, 6.4, .34, .06)
        box('feet', 'steel', sx * (W / 2 - 2.0), 0, 1.8, 4.0, D - .4, 3.6, .5)
    box('base', 'graphite', 0, 0, 3.6, W - 6, D - 2, 2.8, .4)
    box('back', 'gunmetal', 0, D / 2 - 1.0, H / 2, W - 6, 1.0, H - 8, .2)
    box('top_cap', 'graphite', 0, 0, H - 3.0, W - .6, D - .6, 5.0, .7, 3)
    for sx in (-1, 1): box('corners', 'steel', sx * (W / 2 - 1.6), -D / 2 + 1.8, H - 1.4, 3.4, 3.4, 2.8, .5)
    box('label', 'steel', 0, -D / 2 + .2, H - 3.0, 9, .45, 2.6, .2); box('label', 'ivory', 0, -D / 2 - .06, H - 3.0, 7.6, .12, 1.6, 0)
    for i in range(7):
        x = -(W - 10) / 2 + i * (W - 10) / 6
        prism('dividers', 'graphite', [(-D / 2 + 1.0, 5.0), (D / 2 - 1.5, 5.0), (D / 2 - 1.5, H - 5.4), (1.5, H - 5.4), (1.5, 20), (-2.5, 14), (-D / 2 + 1.0, 10)], x - .45, x + .45, 'x', .2)
    for i in range(6): mark(f'slot_{i + 1}', -(W - 10) / 2 + (i + .5) * (W - 10) / 6, -1.5, 5.2)

def glass_display_cabinet():
    W, D, H = 42, 20, 68
    D1 = D - 1.6
    y = -D1 / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            box('frame', 'red', sx * (W / 2 - 1.6), sy * (D1 / 2 - 1.3), H / 2, 2.8, 2.4, H - 3, .45)
            for z in (2.0, H - 1.7): box('corners', 'steel', sx * (W / 2 - 1.6), sy * (D1 / 2 - 1.3), z, 3.4, 3.0, 3.4, .55)
    box('base', 'red', 0, 0, 5.0, W - 4, D1 - .4, 5.0, .5)
    box('top_cap', 'red', 0, 0, H - 2.4, W - 4, D1 - .4, 3.6, .5)
    box('back', 'tan', 0, D1 / 2 - .5, H / 2 + 1, W - 5, .6, H - 11, .1)
    for sx in (-1, 1):
        box('side_glass', 'glass', sx * (W / 2 - 1.2), 0, H / 2 + 1.2, .3, D1 - 4.8, H - 11, 0)
    for k, z in enumerate((22, 36.5, 51)):
        box('shelves', 'brushed', 0, .4, z, W - 6, D1 - 3, .7, .18)
        mark(f'slot_shelf_{3 - k}', 0, .4, z + .4)
    for x in (-(W / 2 - 3.6), W / 2 - 3.6):
        for z in range(12, 62, 3): box('shelf_supports', 'darksteel', x, D1 / 2 - 1.0, z, .7, .3, 1.0, 0)
        box('shelf_supports', 'steel', x, D1 / 2 - .9, H / 2 + 1, 1.3, .3, H - 12, .08)
    for x in (-9, 9): box('lamp', 'lamp', x, -2, H - 4.5, 9, 2, .6, .2)
    w = (W - 6) / 2
    hh = H - 12
    zc = 7.7 + hh / 2
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        cx = sx * (w / 2 + .05)
        PIVOTS[n] = (cx + sx * w / 2, y, zc)
        for x in (cx - w / 2 + .8, cx + w / 2 - .8): box(n, 'gunmetal', x, y - .2, zc, 1.6, 1.0, hh, .25)
        for z in (zc - hh / 2 + .8, zc + hh / 2 - .8): box(n, 'gunmetal', cx, y - .2, z, w - 3.0, 1.0, 1.6, .25)
        box(n + '_glass', 'glass', cx, y - .1, zc, w - 3.0, .25, hh - 3.0, 0)
        pull(cx - sx * (w / 2 - .9), y - .7, H * .48, 7, n, 'steel', True)
    keyplate(1.6, y - .7, H * .39, .9)

def armory_cabinet():
    W, D, H = 40, 22, 66
    D1 = D - 2
    carcass(W - 1.4, D1, 3.4, H - 4, 'graphite', bev=.6)
    corner_caps(W - 1.2, D1 + .2, 3.0, H - .5, 5.0, .6, 'steel')
    feet(W - 1.4, D1, 3.6, 4.4, .2, 'graphite')
    y = -D1 / 2
    w = (W - 6.4) / 2
    hh = H - 12
    for sx in (-1, 1):
        n = f'door_{"left" if sx < 0 else "right"}'
        cx = sx * (w / 2 + .1); zc = 3.4 + (H - 4) / 2
        door(n, cx, zc, w, hh, y, 'graphite', sx, False, t=1.0)
        for x in (cx - w / 2 + 1.4, cx + w / 2 - 1.4): box(n, 'graphite', x, y - 1.15, zc, 1.0, .4, hh - 3, .16)
        for z in (zc - hh / 2 + 1.9, zc + hh / 2 - 1.9, zc): box(n, 'graphite', cx, y - 1.15, z, w - 3.6, .4, 1.0, .16)
        for dz in (-1, 1):
            a = math.degrees(math.atan2(hh * .3, w - 5))
            box(n, 'graphite', cx, y - 1.1, zc + dz * hh * .24, math.hypot(w - 5, hh * .2), .35, .7, .12, rot=None)
        pull(cx - sx * (w / 2 - 2.4), y - 1.2, zc - 2, 8, n, 'brushed', True)
    keypad(w * .55, y - 1.3, H * .55, 1.0)

def locking_drawer_cabinet():
    W, D, H = 42, 22, 30
    D1 = D - 2
    W1 = W - 1.6
    carcass(W1 - .4, D1, 3.0, H - 3.8, 'navy', bev=.5)
    box('top', 'navy', 0, 0, H - 1.0, W1, D1 + .2, 1.8, .45)
    corner_caps(W1, D1 + .1, 2.6, H - .2, 4.2, .6, 'darksteel')
    feet(W1, D1, 3.2, 4.2, .2, 'darksteel')
    y = -D1 / 2
    keyplate(0, y, H - 3.6, .8)
    dh = 6.4
    for i in range(3): drawer(f'drawer_{i + 1}', 0, H - 9.2 - i * (dh + .35), W1 - 9, dh, y, 'navy', 13)
    side_handles(W1 - .4, 0, H * .55, 7, 5)

def foam_case(closed=False):
    W, D, H = 32, 20, 13
    D1 = D - 1.4
    y = -D1 / 2
    bh = 9.2
    box('body', 'ivory', 0, 0, .5, W - 3, D1 - 3, 1.0, .2)
    for sy in (-1, 1): box('body', 'ivory', 0, sy * (D1 / 2 - 1.2), bh / 2 + .2, W - 2, 1.6, bh - .4, .45)
    for sx in (-1, 1): box('body', 'ivory', sx * (W / 2 - 1.4), 0, bh / 2 + .2, 1.6, D1 - 3.6, bh - .4, .45)
    for sx in (-1, 1):
        for sy in (-1, 1): box('corners', 'gunmetal', sx * (W / 2 - 1.8), sy * (D1 / 2 - 1.8), 1.8, 3.6, 3.6, 3.6, .7)
    for x in (-9, -3.5, 3.5, 9): box('ribs', 'ivory', x, y + .35, bh / 2, 1.5, .8, bh - 1.4, .35)
    box('trim', 'trimorange', 0, y + .25, 2.9, W - 6, .7, 1.8, .2)
    for sy in (-1, 1): box('body', 'ivory', 0, sy * (D1 / 2 - 1.0), bh - .3, W - .6, 2.0, 1.0, .3)
    for sx in (-1, 1): box('body', 'ivory', sx * (W / 2 - 1.1), 0, bh - .3, 2.0, D1 - 3, 1.0, .3)
    # foam insert with cut wells
    box('foam', 'foam', 0, 0, (1.0 + 6.6) / 2, W - 4, D1 - 4, 5.6, .15)
    xs = [-(W - 4) / 2, -8.5, -4, 3.5, 9.5, (W - 4) / 2]
    ys = [-(D1 - 4) / 2, -1.5, 1.0, (D1 - 4) / 2]
    wells = [(-13.4, -7.6, -6.6, -2.2), (-13.4, -7.6, .8, 6.4), (-5.8, 4.8, -.4, 6.4), (-5.8, 1.0, -6.6, -2.2), (2.8, 8.0, -6.6, -2.2), (6.8, 13.4, .8, 6.4), (9.8, 13.4, -6.6, -2.2)]
    gx = sorted({-(W - 4) / 2, (W - 4) / 2, *[v for w_ in wells for v in w_[:2]]})
    gy = sorted({-(D1 - 4) / 2, (D1 - 4) / 2, *[v for w_ in wells for v in w_[2:]]})
    for a, b in zip(gx, gx[1:]):
        for c, d in zip(gy, gy[1:]):
            mx, my = (a + b) / 2, (c + d) / 2
            if not any(w0 < mx < w1 and d0 < my < d1 for w0, w1, d0, d1 in wells):
                box('foam', 'foam', mx, my, 7.5, b - a, d - c, 1.9, 0)
    for sx in (-1, 1):
        latch(sx * W * .3, y + .2, bh - .6, 1.2, 'gunmetal')
    side_handles(W - 1.2, 0, bh * .55, 6.5, 3.8)
    # lid, hinged along the back edge
    hy, hz = D1 / 2 - .6, bh + .3
    PIVOTS['lid'] = (0, hy, hz)
    before = {k: len(v) for k, v in PARTS.items()}
    top = H
    box('lid', 'ivory', 0, 0, top - .7, W - 2, D1 - 1.6, 1.4, .5)
    for sy in (-1, 1): box('lid', 'ivory', 0, sy * (D1 / 2 - 1.0), top - 1.9, W - .6, 2.0, 3.6, .7)
    for sx in (-1, 1): box('lid', 'ivory', sx * (W / 2 - 1.1), 0, top - 1.9, 2.0, D1 - 3.8, 3.6, .7)
    box('lid_foam', 'foam', 0, 0, top - 1.9, W - 4.2, D1 - 4.2, 1.2, .2)
    for i in range(12):
        for j in range(7):
            cyl('lid_foam', 'foam', -12.6 + i * 2.3, -6.3 + j * 2.1, top - 2.65, 1.0, .9, 'z', 10, 0, r2=.35) if False else \
            cyl('lid_foam', 'foam', -12.6 + i * 2.3, -6.3 + j * 2.1, top - 2.65, .35, .9, 'z', 10, 0, r2=1.0)
    for x in (-W * .3, W * .3): box('lid', 'gunmetal', x, y + 1.0, top - .3, 3.4, 2.4, .7, .25)
    if not closed:
        T = Matrix.Translation(V(0, hy, hz)) @ Matrix.Rotation(math.radians(-105), 4, 'X') @ Matrix.Translation(-V(0, hy, hz))
        for key, chunks in PARTS.items():
            for ch in chunks[before.get(key, 0):]:
                ch[0][:] = [T @ v for v in ch[0]]

def foam_case_closed(): foam_case(True)

def armor_display_stand():
    W, D, H = 24, 22, 65
    prism('base', 'gunmetal', chamf(W, D, 4.5, 0, -D / 2), 0, 2.2, 'z', .55)
    prism('base', 'gunmetal', chamf(W - 5, D - 5, 4, 0, -(D - 5) / 2), 2.2, 4.0, 'z', .55)
    box('base', 'steel', 0, 0, 5.2, 7, 7, 2.6, .5, taper=(.7, .7))
    for x in (-8.5, 8.5):
        for y in (-7.5, 7.5): rivet('base', x, y, 2.3, .7, 'z')
    box('post', 'gunmetal', 0, 0, 34, 3.0, 3.0, 57, .45)
    for z in (21, 37, 54): box('collars', 'steel', 0, 0, z, 4.8, 4.8, 3.6, .5)
    box('head', 'steel', 0, 0, H - 1.5, 6.4, 4.2, 3.0, .6)
    for sx in (-1, 1):
        tube('shoulders', 'gunmetal', [(sx * 1.5, 0, 54), (sx * 7.5, 0, 54.4), (sx * 10.8, 0, 49.5)], 1.25, 2.4)
        box('shoulders', 'steel', sx * 10.8, 0, 49.2, 3.0, 3.0, 1.8, .4)
        tube('chest_pegs', 'gunmetal', [(sx * 1.5, 0, 37), (sx * 7, 0, 37)], .85)
        box('chest_pegs', 'steel', sx * 7.4, 0, 37, 1.4, 2.6, 2.6, .35)
    tube('waist', 'gunmetal', [(-7.2, -4.2, 22.5), (-7.2, 0, 21), (7.2, 0, 21), (7.2, -4.2, 22.5)], .95, 2.6)
    for sx in (-1, 1): box('waist', 'steel', sx * 7.2, -4.4, 22.8, 2.6, 1.8, 2.2, .4)
    mark('slot_outfit', 0, 0, 4.0)

def tactical_clothing_locker():
    W, D, H = 25, 20, 68
    D1 = D - 1.6
    W1 = W - .6
    y = -D1 / 2
    z0 = 3.0
    box('body', 'slate', 0, D1 / 2 - .5, z0 + (H - z0) / 2, W1, 1.0, H - z0, .3)
    for sx in (-1, 1): box('body', 'slate', sx * (W1 / 2 - .7), 0, z0 + (H - z0) / 2, 1.4, D1, H - z0, .4)
    box('body', 'slate', 0, 0, H - 1.1, W1, D1, 2.2, .5)
    box('body', 'slate', 0, 0, z0 + 1.0, W1, D1, 2.0, .45)
    for z in (13, H - 11): box('shelves', 'gunmetal', 0, 0, z, W1 - 2.6, D1 - 1.6, .8, .2)
    tube('hanging_rail', 'steel', [(-W1 / 2 + 1.4, -1, H - 16), (W1 / 2 - 1.4, -1, H - 16)], .45)
    for x in (-6, 0, 6):
        tube('hanging_rail', 'steel', [(x, -1, H - 15.4), (x + .7, -1, H - 17.4), (x - .6, -1, H - 18.4), (x - 1.0, -1, H - 17.4)], .22, .6)
    feet(W1, D1, 3.2, 2.8, 0, 'slate')
    # door shown open on its right-hand hinge
    before = {k: len(v) for k, v in PARTS.items()}
    hh = H - z0 - 1.6
    door('door', 0, z0 + (H - z0) / 2, W1 - .4, hh, y, 'slate', 1, False)
    for z in (9, H - 13):
        louvres(0, y - .8, z, 12, 4, 1.6, 'door', 'slate')
        for i in range(4):
            box('door', 'hole', 0, y + .03, z + i * 1.6, 12, .1, .62, 0)
            box('door', 'slate', 0, y + .26, z + i * 1.6 + .34, 12.2, .5, .34, .12)
    box('door', 'darksteel', -W1 / 2 + 3, y + .2, H * .46, 2.2, .45, 6, .2); box('door', 'steel', -W1 / 2 + 3, y + .5, H * .46, .8, .5, 4.4, .2)
    grip_plate(-W1 / 2 + 3, y - .8, H * .46, 2.6, 6.5, part='door', mat='steel')
    hinge_pt = V(W1 / 2 - .2, y - .4, 0)
    T = Matrix.Translation(hinge_pt) @ Matrix.Rotation(math.radians(108), 4, 'Z') @ Matrix.Translation(-hinge_pt)
    for key, chunks in PARTS.items():
        for ch in chunks[before.get(key, 0):]:
            ch[0][:] = [T @ v for v in ch[0]]
    PIVOTS['door'] = (W1 / 2 - .2, y - .4, H / 2)

def helmet_cubby_rack():
    W, D, H = 48, 18, 44
    D1 = D - 1
    W1 = W - 1.2
    box('back', 'gunmetal', 0, D1 / 2 - .5, H / 2 + .6, W1 - 2, .8, H - 4, .15)
    for sx in (-1, 1): box('frame', 'graphite', sx * (W1 / 2 - 1.0), 0, H / 2 + .4, 2.0, D1, H - 2, .45)
    box('frame', 'tan', 0, 0, H - 1.4, W1 - .4, D1, 2.8, .7, 3)
    for z in (3.6, 22.4): box('shelves', 'graphite', 0, 0, z, W1 - 2, D1 - .4, 2.6 if z < 5 else 2.0, .35)
    cw = (W1 - 4) / 3
    for i in (1, 2): box('dividers', 'graphite', -(W1 - 4) / 2 + i * cw, 0, H / 2 + .6, 1.2, D1 - .8, H - 5, .25)
    corner_caps(W1 + .2, D1 + .2, 1.6, H - .2, 4.4, .6, 'steel')
    feet(W1, D1, 2.4, 3.6, .2, 'darksteel')
    k = 0
    for r, z in enumerate((22.4, 3.6)):
        for i in range(3):
            x = -(W1 - 4) / 2 + (i + .5) * cw
            zz = z + (0 if r == 0 else .2)
            box('labels', 'steel', x, -D1 / 2 - .05, zz, 6.4, .45, 1.9, .18)
            box('labels', 'ivory', x, -D1 / 2 - .32, zz, 5.2, .1, 1.1, 0)
            k += 1
            mark(f'slot_{k}', x, 0, z + (1.0 if r == 0 else 1.3))

def utility_pegboard_workbench():
    W, D, H = 60, 25, 69
    D1 = D - 1
    bench = 36
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (W / 2 - 3.2), sy * (D1 / 2 - 2.6)
            box('legs', 'w_warm', x, y, (bench - 4) / 2 + 1.0, 4.0, 4.0, bench - 6, .5)
            box('brackets', 'steel', x, y, 2.0, 4.8, 4.8, 4.0, .5)
            box('brackets', 'steel', x, y, bench - 6.0, 4.8, 4.8, 3.0, .45)
    for i in range(5): box('benchtop', 'w_honey', 0, -D1 / 2 + D1 / 10 + i * D1 / 5, bench - 1.6, W - .6, D1 / 5 - .1, 3.2, .3)
    for sx in (-1, 1):
        box('brackets', 'steel', sx * (W / 2 - 1.8), -D1 / 2 + 1.8, bench - 1.6, 3.8, 3.8, 3.6, .45)
        rivet('brackets', sx * (W / 2 - 1.8), -D1 / 2 - .15, bench - 1.6, .6)
    box('apron', 'w_warm', 0, 0, bench - 5.5, W - 6, D1 - 4, 4.4, .4)
    for z in (6.5, 18): box('lower_shelves', 'w_warm', 0, .4, z, W - 7, D1 - 3.4, 1.8, .35)
    box('lower_shelves', 'w_warm', 3, .4, 17, 2.0, D1 - 4, 21, .35)
    y = D1 / 2 - 1.4
    top = H
    pegboard(W - 5, top - bench - 3.0, bench + .2, y, 'w_warm')
    for sx in (-1, 1):
        box('back_frame', 'w_warm', sx * (W / 2 - 1.8), y, (bench + top) / 2 - .4, 2.6, 2.2, top - bench - .8, .4)
        box('brackets', 'steel', sx * (W / 2 - 1.8), y - .2, top - 1.6, 3.4, 2.8, 3.2, .5)
    box('back_frame', 'w_warm', 0, y, top - 1.8, W - 5, 2.0, 2.4, .4)
    k = 0
    for z in (60, 47):
        for i in range(4):
            x = -22 + i * 6.4
            l_hook('hooks', x, y - .45, z, 2.0, 1.4, 'brushed', .38)
            if k < 6: k += 1; mark(f'slot_hook_{k}', x, y - 2.8, z + 1.4)
    for j, z in enumerate((57, 45)):
        box('upper_shelves', 'w_honey', 15, y - 4.4, z, 20, 8, 1.6, .35)
        for x in (7, 23):
            prism('upper_brackets', 'gunmetal', [(y - .4, z - .8), (y - 6.5, z - .8), (y - .4, z - 6.0)], x - .45, x + .45, 'x', .2)
        mark(f'slot_shelf_{j + 1}', 15, y - 4.4, z + .9)

# ================================================================ export
def srgb_white(): return (1, 1, 1, 1)

OPEN = {'oc_storage_foam_transport_case', 'oc_storage_tactical_clothing_locker'}

def fit(key):
    pts = [v for chunks in PARTS.values() for ch in chunks for v in ch[0]]
    lo = [min(p[i] for p in pts) for i in range(3)]; hi = [max(p[i] for p in pts) for i in range(3)]
    k = [1, 1, 1]
    want = SIZES.get(key.replace('_closed', ''))
    if want and key not in OPEN:
        for i in range(3):
            f = want[i] * IN / (hi[i] - lo[i])
            if 0.9 < f < 1.12: k[i] = f
    mid = [(lo[i] + hi[i]) / 2 if k[i] != 1 else 0 for i in range(3)]
    def T(v): return Vector(((v[0] - mid[0]) * k[0], (v[1] - mid[1]) * k[1], (v[2] - lo[2]) * k[2]))
    for chunks in PARTS.values():
        for ch in chunks: ch[0][:] = [T(v) for v in ch[0]]
    for name, p in list(PIVOTS.items()): PIVOTS[name] = tuple(c / IN for c in T(V(*p)))
    MARKS[:] = [(n, tuple(c / IN for c in T(V(*p)))) for n, p in MARKS]

def build(key, fn):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _mats.clear(); PARTS.clear(); PIVOTS.clear(); MARKS.clear()
    fn()
    fit(key)
    root = bpy.data.objects.new(key, None); bpy.context.collection.objects.link(root)
    tris = 0
    lo = Vector((9, 9, 9)); hi = -lo
    names = {}
    for (part, mat) in PARTS: names.setdefault(part, []).append(mat)
    for (part, mat), chunks in PARTS.items():
        verts, faces, shade, uvs = [], [], [], []
        piv = V(*PIVOTS[part]) if part in PIVOTS else Vector((0, 0, 0))
        for vs, fs, sh, uv in chunks:
            base = len(verts)
            verts += [v - piv for v in vs]
            faces += [[i + base for i in f] for f in fs]
            shade += sh; uvs += uv
            for v in vs:
                for i in range(3): lo[i] = min(lo[i], v[i]); hi[i] = max(hi[i], v[i])
        name = part if len(names[part]) == 1 else f'{part}__{mat}'
        me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
        col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER')
        uvl = me.uv_layers.new(name='UVMap')
        li = 0
        for fi, poly in enumerate(me.polygons):
            poly.use_smooth = True
            s = shade[fi]
            for k, l in enumerate(poly.loop_indices):
                col.data[l].color = (s, s, s, 1)
                uvl.data[l].uv = uvs[fi][k]
            tris += len(poly.loop_indices) - 2
        me.materials.append(material(mat))
        me.set_sharp_from_angle(angle=math.radians(38))
        ob = bpy.data.objects.new(name, me); ob.location = piv; ob.parent = root
        bpy.context.collection.objects.link(ob)
    for n, p in MARKS:
        e = bpy.data.objects.new(n, None); e.location = V(*p); e.parent = root; e.empty_display_size = .05
        bpy.context.collection.objects.link(e)
    bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, key + '.glb'), export_format='GLB', export_yup=True,
        export_image_format='JPEG', export_image_quality=85, export_vertex_color='ACTIVE',
        export_active_vertex_color_when_no_material=True, export_apply=False)
    size = [round((hi[i] - lo[i]) / IN, 1) for i in range(3)]
    return {'tris': tris, 'size_in': size, 'min_z': round(lo.z / IN, 2), 'markers': [n for n, _ in MARKS], 'parts': sorted(names)}

SIZES = {r['asset_key']: (float(r['width_in']), float(r['depth_in']), float(r['height_in'])) for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'storage_sizes.csv')))}
KEYS = ['rack_6', 'case_small', 'case_medium', 'case_large', 'lockbox', 'footlocker', 'expedition_chest', 'shipping_trunk', 'hand_toolbox', 'parts_organizer', 'rolling_tool_cabinet', 'tall_tool_chest', 'wall_safe', 'floor_safe', 'locker', 'medical_case', 'military_supply_crate', 'rolling_cargo_case', 'jobsite_lockbox', 'hard_equipment_trunk', 'expedition_cooler', 'double_workshop_cabinet', 'workbench_drawer_cabinet', 'file_cabinet', 'six_drawer_dresser', 'blanket_chest', 'supply_cupboard', 'double_locker', 'double_vault', 'mesh_parts_cage', 'wall_medicine_cabinet', 'salvage_drum', 'bulk_pallet_bin', 'rolling_laundry_hamper', 'medical_supply_cart', 'server_transport_case', 'wall_gun_rack', 'wood_gun_rack', 'tactical_pegboard', 'industrial_gun_rack', 'glass_display_cabinet', 'armory_cabinet', 'locking_drawer_cabinet', 'foam_case', 'armor_display_stand', 'tactical_clothing_locker', 'helmet_cubby_rack', 'utility_pegboard_workbench', 'foam_case_closed']
IDS = {'foam_case': 'foam_transport_case', 'foam_case_closed': 'foam_transport_case_closed'}
info_path = os.path.join(OUT, '_info.json')
info = json.load(open(info_path)) if os.path.exists(info_path) else {}
for k in KEYS:
    if ONLY and k not in ONLY.split(','): continue
    fn = rack if k == 'rack_6' else globals()[k]
    full = 'oc_storage_' + IDS.get(k, k)
    info[full] = build(full, fn)
    print(full, info[full]['size_in'], info[full]['tris'], info[full]['min_z'])
json.dump(info, open(info_path, 'w'), indent=1)
