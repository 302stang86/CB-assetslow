"""Outer Corefall electric bike. Original design: black base with one accent colour.
Run: python3 ebike_kit.py <out_dir>   writes tw_ebike.glb (accent material left white for the game to tint),
library variants ebike_<colour>.glb and _info.json. Metres, ground at y=0, front faces +Z."""
import sys, os, math, json, struct
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = sys.argv[1]
kit = open(os.path.join(HERE, 'storage_kit.py')).read()
kit = kit[:kit.index('# ---------------------------------------------------------------- hardware')]
sys.argv = ['kit', OUTDIR, os.path.join(HERE, '..', 'library', 'textures')]
exec(compile(kit, 'storage_kit', 'exec'))
import bpy, bmesh
from mathutils import Vector, Matrix

MATS.update({
    'Accent': ((236, 236, 236), 'paint', .35, .42), 'Frame_Black': ((44, 43, 47), 'paint', .35, .46),
    'Gloss_Black': ((30, 30, 34), 'polymer', .2, .3), 'Rubber': ((34, 33, 35), 'polymer', 0, .92),
    'Seat_Leather': ((42, 39, 40), 'canvas', 0, .8), 'Steel': ((150, 146, 142), 'steel', .8, .35),
    'Brushed': ((196, 192, 186), 'steel', .85, .28), 'Lens_Head': ((250, 240, 205), 'polymer', 0, .15),
    'Lens_Tail': ((170, 30, 28), 'polymer', 0, .2)})

MATS['Fork_Gold'] = ((196, 146, 62), 'steel', .75, .34)
# painted textures from the image AI (library/textures/ebike); anything not listed keeps the built-in painted look
ART = {'Accent': 'accent', 'Frame_Black': 'frame_black', 'Gloss_Black': 'gloss_black', 'Rubber': 'rubber', 'Seat_Leather': 'seat_leather', 'Steel': 'steel', 'Brushed': 'brushed_metal'}
_builtin_paint = paint_texture
def paint_texture(name, rgb, kind):
    if name in ART: return os.path.join(HERE, '..', 'library', 'textures', 'ebike', f'ebike_{ART[name]}.jpg')
    return _builtin_paint(name, rgb, kind)

ACCENTS = {'orange': (240, 108, 24), 'red': (204, 34, 38), 'blue': (30, 112, 226), 'yellow': (244, 190, 20), 'white': (232, 232, 236), 'purple': (126, 62, 204)}

U = 909.0                                  # reference side-view units per metre (used only to lay out proportions)
def P(px, py):                             # side profile point -> (y, z) inches; y is negative toward the front
    return (-(px - 947) / U / IN, (1610 - py) / U / IN)
def Q(px, py, x=0.0):                      # same as a 3D point, x in metres (+ is the rider's left)
    y, z = P(px, py)
    return (x / IN, y, z)
def side(part, mat, pts, x0, x1, bev=.01):
    prism(part, mat, [P(*p) for p in pts], x0 / IN, x1 / IN, 'x', bev / IN)
def rod(part, mat, pts, r, seg=12, fillet=None):
    tube(part, mat, pts, r / IN, None if fillet is None else fillet / IN, seg)
def drum(part, mat, px, py, x, r, width, seg=32, bev=.008):
    c = Q(px, py, x); cyl(part, mat, c[0], c[1], c[2], r / IN, width / IN, 'x', seg, bev / IN)

def ring(part, mat, px, py, R, half_w, half_h, n=56, m=14, x=0.0):
    """Torus around the x axis (tyre, rim, stripe)."""
    cy, cz = P(px, py)
    bm = bmesh.new(); rows = []
    for i in range(n):
        a = 2 * math.pi * i / n
        row = []
        for k in range(m):
            b = 2 * math.pi * k / m
            rr = (R + half_h * math.cos(b)) / IN
            row.append(bm.verts.new(V(x / IN + half_w / IN * math.sin(b), cy + rr * math.cos(a), cz + rr * math.sin(a))))
        rows.append(row)
    for i in range(n):
        A, B = rows[i], rows[(i + 1) % n]
        for k in range(m): bm.faces.new([A[k], A[(k + 1) % m], B[(k + 1) % m], B[k]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add_bm(part, mat, bm, [])
    PARTS[(part, mat)][-1][2][:] = [0.95] * len(PARTS[(part, mat)][-1][2])

def wheel_set(part, px):
    py = 1310; R = .33
    ring(part, 'Rubber', px, py, R - .052, .057, .048)
    cy, cz = P(px, py)
    for i in range(30):                                   # knobby tread
        a = 360 * i / 30
        for x, off in ((-.028, 0), (.028, 6), (0, 3)):
            t = math.radians(a + off); rr = (R - .006 - (.006 if x else 0)) / IN
            box(part, 'Rubber', x / IN, cy + rr * math.cos(t), cz + rr * math.sin(t), .022 / IN, .026 / IN, .014 / IN, .003 / IN, 1, rot=None) if False else \
            _knob(part, x, cy, cz, rr, t)
    ring(part, 'Gloss_Black', px, py, .232, .03, .018, m=10)
    for s in (-1, 1): ring(part, 'Accent', px, py, .226, .004, .007, m=6, x=s * .031)
    drum(part, 'Gloss_Black', px, py, 0, .095, .11)
    for s in (-1, 1):
        drum(part, 'Accent', px, py, s * .058, .052, .008, 28, .002)
        drum(part, 'Brushed', px, py, s * .068, .018, .02, 16, .003)
    drum(part, 'Steel', px, py, .075, .085, .004, 32, .001)
    for i in range(24):                                   # crossed spokes
        a = 2 * math.pi * i / 24; b = a + (0.55 if i % 2 else -0.55)
        x = .04 if i % 4 < 2 else -.04
        rod(part, 'Steel', [(x / IN, cy + .085 / IN * math.cos(a), cz + .085 / IN * math.sin(a)), (0, cy + .222 / IN * math.cos(b), cz + .222 / IN * math.sin(b))], .0028, 5)

def _knob(part, x, cy, cz, rr, t):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts: v.co = Vector((v.co.x * .022, v.co.y * .024, v.co.z * .016))
    bm.transform(Matrix.Rotation(t - math.pi / 2, 4, 'X'))
    bm.transform(Matrix.Translation(V(x / IN, cy + rr * math.cos(t), cz + rr * math.sin(t))))
    add_bm(part, 'Rubber', bm, [])

def fender(part, px, a0, a1, R=.368):
    pts = []
    n = 16
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        pts.append((px + math.cos(a) * R * U, 1310 - math.sin(a) * R * U))
    for i in range(n, -1, -1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        pts.append((px + math.cos(a) * (R - .016) * U, 1310 - math.sin(a) * (R - .016) * U))
    side(part, 'Frame_Black', pts, -.07, .07, .006)
    for i in range(3, n - 2):                             # accent centre stripe
        a, b = math.radians(a0 + (a1 - a0) * i / n), math.radians(a0 + (a1 - a0) * (i + 1) / n)
        q = lambda t, r: (px + math.cos(t) * r * U, 1310 - math.sin(t) * r * U)
        side(part, 'Accent', [q(a, R + .004), q(b, R + .004), q(b, R - .004), q(a, R - .004)], -.018, .018, 0)

def helix(part, mat, a, b, radius, turns, r):
    a, b = Vector(a), Vector(b); d = (b - a)
    u = d.orthogonal().normalized(); w = d.normalized().cross(u)
    pts = []
    for i in range(int(turns * 14) + 1):
        t = i / (turns * 14); ang = 2 * math.pi * turns * t
        pts.append(tuple(a + d * t + (u * math.cos(ang) + w * math.sin(ang)) * (radius / IN)))
    rod(part, mat, pts, r, 7, .001)

def body():
    # battery case and its rails
    side('body', 'Gloss_Black', [(838, 1205), (1112, 800), (1215, 862), (935, 1272)], -.068, .068, .016)
    for s in (-1, 1):
        rod('body', 'Frame_Black', [Q(820, 1215, s * .075), Q(1105, 785, s * .075), Q(1290, 700, s * .05)], .021)
        rod('body', 'Frame_Black', [Q(905, 1300, s * .075), Q(1235, 860, s * .075), Q(1350, 840, s * .045)], .021)
        rod('body', 'Frame_Black', [Q(820, 1215, s * .075), Q(905, 1300, s * .075)], .021)
        x0, x1 = sorted((s * .068, s * .074))
        for k in range(4):                                # accent chevrons on the battery
            bx, by = 925 + k * 52, 1150 - k * 79
            side('body', 'Accent', [(bx, by), (bx + 18, by - 28), (bx + 82, by + 15), (bx + 64, by + 43)], x0, x1, 0)
        side('body', 'Accent', [(935, 1238), (1190, 868), (1208, 880), (953, 1250)], x0, x1, 0)
    # neck and head tube
    side('body', 'Frame_Black', [(1105, 800), (1262, 690), (1322, 680), (1385, 862), (1318, 882), (1215, 862)], -.05, .05, .014)
    for s in (-1, 1):
        x0, x1 = sorted((s * .048, s * .054))
        side('body', 'Accent', [(1215, 775), (1262, 735), (1300, 800), (1262, 832)], x0, x1, 0)
    side('body', 'Gloss_Black', [(1070, 795), (1108, 775), (1140, 800), (1090, 850)], -.045, .045, .008)   # power button housing
    # seat rail down to the frame
    for s in (-1, 1):
        side('body', 'Frame_Black', [(330, 815), (380, 805), (720, 945), (905, 990), (1040, 940), (1075, 975), (935, 1055), (720, 1000), (340, 862)], *sorted((s * .042, s * .062)), bev=.008)
        rod('body', 'Frame_Black', [Q(830, 1020, s * .052), Q(800, 1225, s * .06)], .024)
        x0, x1 = sorted((s * .0625, s * .0665))
        side('body', 'Accent', [(470, 872), (740, 975), (732, 990), (462, 888)], x0, x1, 0)
        rod('body', 'Frame_Black', [Q(590, 905, s * .05), Q(690, 870, s * .05), Q(760, 850, s * .05)], .016)
    rod('body', 'Frame_Black', [Q(335, 840, -.06), Q(335, 840, .06)], .018)
    # saddle
    side('body', 'Seat_Leather', [(318, 778), (345, 752), (420, 752), (520, 778), (640, 772), (725, 760), (795, 778), (815, 815), (800, 828), (640, 840), (560, 878), (330, 806)], -.105, .105, .032)
    side('body', 'Gloss_Black', [(318, 796), (560, 892), (645, 850), (812, 826), (812, 846), (655, 870), (560, 915), (318, 820)], -.09, .09, .008)
    for s in (-1, 1):
        x0, x1 = sorted((s * .103, s * .108))
        side('body', 'Accent', [(350, 790), (560, 862), (640, 826), (795, 816), (795, 824), (642, 836), (560, 874), (350, 800)], x0, x1, 0)
    # tail lamp and plate holder
    side('body', 'Gloss_Black', [(322, 845), (372, 848), (372, 890), (325, 885)], -.045, .045, .008)
    c = Q(318, 866); box('tail_lens', 'Lens_Tail', c[0], c[1], c[2], .07 / IN, .02 / IN, .036 / IN, .006 / IN)
    # swingarm
    for s in (-1, 1):
        x0, x1 = sorted((s * .07, s * .092))
        side('body', 'Frame_Black', [(300, 1290), (575, 1032), (628, 1045), (372, 1322)], x0, x1, .008)
        side('body', 'Frame_Black', [(305, 1282), (360, 1270), (560, 1110), (810, 1180), (815, 1238), (540, 1185), (345, 1335), (300, 1325)], x0, x1, .008)
        o0, o1 = sorted((s * .0925, s * .0955))
        side('body', 'Accent', [(545, 1128), (760, 1190), (752, 1215), (537, 1153)], o0, o1, 0)
        side('body', 'Accent', [(385, 1245), (545, 1095), (558, 1108), (398, 1258)], o0, o1, 0)
        drum('body', 'Brushed', 320, 1310, s * .097, .022, .012, 16, .003)
        drum('body', 'Brushed', 800, 1205, s * .095, .026, .016, 16, .003)
    rod('body', 'Frame_Black', [Q(600, 1040, -.08), Q(600, 1040, .08)], .02)
    # rear shock
    a, b = Q(607, 1030), Q(755, 866)
    rod('body', 'Steel', [a, b], .016)
    d = Vector(b) - Vector(a)
    helix('body', 'Accent', tuple(Vector(a) + d * .12), tuple(Vector(a) + d * .82), .034, 6, .0085)
    rod('body', 'Gloss_Black', [tuple(Vector(a) + d * .82), b], .027)
    rod('body', 'Gloss_Black', [a, tuple(Vector(a) + d * .12)], .027)
    fender('body', 320, 38, 150)
    for s in (-1, 1): rod('body', 'Steel', [Q(320, 1310, s * .1), Q(130, 1080, s * .072)], .006, 6)
    # motor controller under the battery, crank, chainring, chain
    side('body', 'Gloss_Black', [(780, 1240), (860, 1215), (945, 1280), (880, 1345), (790, 1345)], -.06, .06, .016)
    drum('body', 'Frame_Black', 790, 1312, 0, .07, .15)
    cy, cz = P(790, 1312)
    ring('body', 'Gloss_Black', 790, 1312, .108, .006, .011, 44, 6, x=-.088)
    ring('body', 'Accent', 790, 1312, .084, .004, .007, 44, 6, x=-.088)
    for i in range(5):
        t = 2 * math.pi * i / 5 + .3
        rod('body', 'Gloss_Black', [(-.088 / IN, cy, cz), (-.088 / IN, cy + .108 / IN * math.cos(t), cz + .108 / IN * math.sin(t))], .009, 6)
    for i in range(36):
        t = 2 * math.pi * i / 36
        c = (-.088 / IN, cy + .121 / IN * math.cos(t), cz + .121 / IN * math.sin(t))
        box('body', 'Steel', c[0], c[1], c[2], .005 / IN, .008 / IN, .008 / IN, 0)
    drum('body', 'Steel', 320, 1310, -.082, .048, .03, 24, .002)
    rod('body', 'Steel', [Q(790, 1202, -.082), Q(320, 1262, -.082)], .006, 6)
    rod('body', 'Steel', [Q(790, 1422, -.082), Q(345, 1440, -.082), Q(315, 1358, -.082)], .006, 6)
    rod('body', 'Gloss_Black', [Q(320, 1340, -.1), Q(350, 1400, -.098), Q(335, 1455, -.088)], .014)
    for s, px in ((1, 915), (-1, 665)):                    # cranks level: left foot forward, right foot back
        rod('body', 'Frame_Black', [Q(790, 1312, s * .1), Q(px, 1312, s * .112)], .017)
        c = Q(px, 1312, s * .165)
        box('body', 'Gloss_Black', c[0], c[1], c[2], .095 / IN, .085 / IN, .024 / IN, .006 / IN)
        for dy in (-.043, .043): box('body', 'Accent', c[0], c[1] + dy / IN, c[2], .075 / IN, .007 / IN, .016 / IN, .002 / IN)
        rod('body', 'Steel', [Q(px, 1312, s * .112), Q(px, 1312, s * .13)], .01, 8)

def front():
    for s in (-1, 1):
        x = s * .088
        top, mid, axle = Q(1345, 648, x), Q(1478, 1030, x), Q(1575, 1310, x)
        rod('steer', 'Fork_Gold', [top, mid], .026, 16)                    # gold upper tubes on every design
        rod('steer', 'Frame_Black', [Q(1466, 995, x), axle], .036, 16)
        rod('steer', 'Gloss_Black', [Q(1462, 985, x), Q(1484, 1048, x)], .041, 16)
        drum('steer', 'Brushed', 1575, 1310, s * .116, .02, .014, 16, .003)
        o0, o1 = sorted((s * .122, s * .127))
        side('steer', 'Accent', [(1488, 1078), (1500, 1072), (1548, 1205), (1536, 1210)], o0, o1, 0)
        rod('steer', 'Brushed', [top, Q(1338, 632, x)], .03, 16)
    for px, py in ((1345, 672), (1403, 842)):
        side('steer', 'Gloss_Black', [(px - 62, py - 2), (px + 26, py - 28), (px + 40, py + 14), (px - 48, py + 40)], -.118, .118, .009)
    fender('steer', 1575, 62, 168, .372)
    # stem, bars, grips, levers, display, cable loom
    rod('steer', 'Frame_Black', [Q(1322, 668), Q(1292, 582), Q(1268, 532)], .024, 14)
    drum('steer', 'Accent', 1317, 655, 0, .034, .07, 24, .004)
    rod('steer', 'Gloss_Black', [Q(1232, 508, .27), Q(1255, 514, .14), Q(1270, 540, .06), Q(1270, 540, -.06), Q(1255, 514, -.14), Q(1232, 508, -.27)], .016, 14)
    for s in (-1, 1):
        rod('steer', 'Rubber', [Q(1231, 507, s * .25), Q(1219, 503, s * .37)], .023, 16)
        rod('steer', 'Accent', [Q(1233, 508, s * .245), Q(1231, 507, s * .258)], .027, 16)
        rod('steer', 'Steel', [Q(1258, 522, s * .22), Q(1300, 535, s * .245), Q(1262, 532, s * .33)], .007, 8)
        box('steer', 'Gloss_Black', *Q(1250, 512, s * .225), .045 / IN, .05 / IN, .045 / IN, .008 / IN)
        rod('steer', 'Gloss_Black', [Q(1262, 514, s * .2), Q(1330, 520, s * .09), Q(1405, 580, s * .045), Q(1415, 690, s * .03)], .006, 6)
    box('steer', 'Gloss_Black', *Q(1272, 492), .11 / IN, .075 / IN, .028 / IN, .008 / IN)
    box('steer', 'Accent', *Q(1272, 479), .07 / IN, .045 / IN, .006 / IN, .002 / IN)
    # headlamp
    side('steer', 'Gloss_Black', [(1398, 728), (1455, 712), (1478, 800), (1425, 822)], -.062, .062, .018)
    c = Q(1474, 752); box('headlight_lens', 'Lens_Head', c[0], c[1], c[2], .088 / IN, .016 / IN, .07 / IN, .006 / IN)
    for dz in (.043, -.043): box('steer', 'Accent', c[0], c[1] + .004 / IN, c[2] + dz / IN, .1 / IN, .016 / IN, .01 / IN, .002 / IN)

def stand():
    rod('kickstand', 'Frame_Black', [Q(690, 1225, .09), Q(640, 1592, .24)], .017)
    c = Q(640, 1601, .245); box('kickstand', 'Gloss_Black', c[0], c[1], c[2], .07 / IN, .06 / IN, .018 / IN, .005 / IN)

def m3(px, py, x=0.0):                                     # node / marker position in Blender metres
    return V(*Q(px, py, x))

def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _mats.clear(); PARTS.clear()
    body(); front(); stand(); wheel_set('wheel_rear', 320); wheel_set('wheel_front', 1575)
    sc = bpy.context.collection
    def empty(name, pos, parent, base=Vector((0, 0, 0))):
        e = bpy.data.objects.new(name, None); sc.objects.link(e); e.empty_display_size = .05
        e.parent = parent; e.location = pos - base
        return e
    root = empty('tw_ebike', Vector((0, 0, 0)), None)
    pos = {'steer_pivot': m3(1365, 765), 'wheel_front': m3(1575, 1310), 'wheel_rear': m3(320, 1310), 'kickstand': m3(690, 1225, .09)}
    steer = empty('steer_pivot', pos['steer_pivot'], root)
    nodes = {'body': (root, Vector((0, 0, 0))), 'steer': (steer, pos['steer_pivot']),
             'wheel_rear': (empty('wheel_rear', pos['wheel_rear'], root), pos['wheel_rear']),
             'wheel_front': (empty('wheel_front', pos['wheel_front'], steer, pos['steer_pivot']), pos['wheel_front']),
             'kickstand': (empty('kickstand', pos['kickstand'], root), pos['kickstand']),
             'tail_lens': (root, Vector((0, 0, 0))), 'headlight_lens': (steer, pos['steer_pivot'])}
    empty('Seat_Driver', m3(540, 782), root)
    for s, n in ((1, 'l'), (-1, 'r')):
        empty('grip_' + n, m3(1225, 505, s * .30), steer, pos['steer_pivot'])
        empty('peg_' + n, m3(915 if s > 0 else 665, 1298, s * .16), root)
    empty('Headlight', m3(1490, 752), steer, pos['steer_pivot'])
    tris = 0; lo = Vector((9, 9, 9)); hi = -lo
    for (part, mat), chunks in PARTS.items():
        parent, piv = nodes[part]
        verts, faces, shade, uvs = [], [], [], []
        for vs, fs, sh, uv in chunks:
            n0 = len(verts)
            verts += [v - piv for v in vs]; faces += [[i + n0 for i in f] for f in fs]; shade += sh; uvs += uv
            for v in vs:
                for i in range(3): lo[i] = min(lo[i], v[i]); hi[i] = max(hi[i], v[i])
        name = part if part.endswith('_lens') else f'{part}_{mat.lower()}'
        if part == 'headlight_lens': name = 'headlight_lens'
        if part == 'tail_lens': name = 'tail_lens'
        me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
        col = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER'); uvl = me.uv_layers.new(name='UVMap')
        for fi, poly in enumerate(me.polygons):
            poly.use_smooth = True
            for k, l in enumerate(poly.loop_indices):
                s = shade[fi]; col.data[l].color = (s, s, s, 1); uvl.data[l].uv = uvs[fi][k]
            tris += len(poly.loop_indices) - 2
        me.materials.append(material(mat)); me.set_sharp_from_angle(angle=math.radians(40))
        ob = bpy.data.objects.new(name, me); sc.objects.link(ob); ob.parent = parent
    path = os.path.join(OUTDIR, 'tw_ebike.glb')
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_image_format='JPEG', export_image_quality=85,
        export_vertex_color='ACTIVE', export_active_vertex_color_when_no_material=True)
    return path, tris, [round(hi[i] - lo[i], 2) for i in range(3)], round(lo.z, 3)

def tint(src, dst, rgb):
    """Copy of the GLB with the Accent material multiplied by a colour (glTF baseColorFactor is linear)."""
    b = open(src, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]
    g = json.loads(b[20:20 + jl]); rest = b[20 + jl:]
    lin = [((c / 255) / 12.92 if c / 255 <= .04045 else (((c / 255) + .055) / 1.055) ** 2.4) for c in rgb]
    for m in g['materials']:
        if m['name'] == 'Accent': m.setdefault('pbrMetallicRoughness', {})['baseColorFactor'] = lin + [1]
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    open(dst, 'wb').write(struct.pack('<4sII', b'glTF', 2, 20 + len(j) + len(rest)) + struct.pack('<I4s', len(j), b'JSON') + j + rest)

path, tris, size, low = build()
for name, rgb in ACCENTS.items(): tint(path, os.path.join(OUTDIR, f'ebike_{name}.glb'), rgb)
json.dump({'tris': tris, 'size': size, 'low': low}, open(os.path.join(OUTDIR, '_info.json'), 'w'))
print('tris', tris, 'size x,len,h', size, 'low', low)
