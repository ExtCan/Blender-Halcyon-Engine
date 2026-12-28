"""Halcyon 1.93.0, Real-Time Navigation: drive the rendered viewport of a
windowed Blender on a real driver and write down what happens.

This is the tool behind `first-driver-run.md`. It has two halves in one
file.

OUTSIDE Blender (plain Python) it is the runner: one Blender process a
case, the cases of `first_driver_run_cases.json`, then a summary:

    python3 first_driver_run.py --blender /path/to/blender \
        --backend vulkan --out /some/dir            # every case
    python3 first_driver_run.py --blender ... --cases s_720_ps1,v_ortho
    python3 first_driver_run.py --list
    python3 first_driver_run.py --summary /some/dir  # read old runs again

INSIDE Blender (the runner starts it so; never with -b, a background
Blender has no viewport and no GPU context) it runs one case:

    blender --factory-startup --gpu-backend opengl \
        --window-geometry 0 0 1280 720 \
        --python first_driver_run.py -- --case s_720_ps1 --out /some/dir

The add-on must be installed (Preferences > Add-ons > Install, or as an
extension); the script enables it by either name.

What one case does: builds a small scene (six meshes on a floor, one
Sun; Halcyon Shader materials unless the case says otherwise), sets
Engine: Halcyon and the case's settings, gives the 3D viewport the whole
window, switches it to Rendered and waits for the frame to rest. Then it
moves the view -- step by step (each step waits for its picture), as a
stream (a new view on every pass of Blender's main loop, as a mouse
sends them) or with simulated mouse drags through Blender's own modal
operators -- and at the end of each motion compares the last MOVING
frame with the frame AT REST of the same view: the two pictures, and the
hardware's G-buffer against the CPU's. Every line it prints starts with
"[run"; the add-on's own lines ("[Halcyon viewport] ...", "[Halcyon GPU]
...") appear between them as the add-on prints them.

Nothing here changes the add-on. With "spy" on (the default), five of
its functions are wrapped so that what they RETURN is written down --
each wrapper calls the original with the same arguments and hands its
result back unchanged. With "spy" off nothing of the add-on is touched:
the run only reads its state between frames.

The script reads names inside the add-on that are not an interface
(Viewport._rt_kit, device._STATE, realtime.LAST): it is written for
1.93.0 (7c8c313 and e9c8458, which both call themselves 1.93.0: every
result holds the digest of gpu/realtime.py) and will need its names
checked against a later tree.

Environment, inside Blender:
    RT_FB   the screen file of an `Xvfb -fbdir` display: screen grabs are
            then read from the X server's own memory and compared in
            numbers. Without it they are Blender's own screenshots.
"""
import json
import os
import struct
import subprocess
import sys
import time

try:
    import bpy
except ImportError:                    # the runner half: plain Python
    bpy = None

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_FILE = os.path.join(HERE, 'first_driver_run_cases.json')


def load_cases():
    with open(CASES_FILE, encoding='utf-8') as fh:
        return json.load(fh)


def case_of(table, name):
    """A case of the table over the table's defaults (the two "settings"
    dictionaries merged, the case's on top)."""
    case = dict(table['defaults'])
    spec = dict(table['cases'][name])
    merged = dict(case.get('settings') or {})
    merged.update(spec.get('settings') or {})
    case.update(spec)
    case['settings'] = merged
    case['name'] = name
    return case


# ===================================================================
# The runner (outside Blender)
# ===================================================================

def summarise(run):
    """What one finished run found, as text."""
    name = os.path.basename(run.rstrip('/\\'))
    rp, lp = os.path.join(run, 'result.json'), os.path.join(run,
                                                             'console.log')
    out = [f'=== {name}']
    log = []
    if os.path.exists(lp):
        with open(lp, errors='replace') as fh:
            log = fh.read().splitlines()
    if not os.path.exists(rp):
        out.append('  NO result.json; the last console lines:')
        out += ['    ' + line[:300] for line in log[-15:]]
        return '\n'.join(out)
    with open(rp) as fh:
        r = json.load(fh)
    g = r.get('gpu', {})
    out.append(f"  Blender {r.get('blender', {}).get('version')}, "
               f"{g.get('backend_type_get')} on {g.get('renderer_get')} / "
               f"{g.get('version_get')} ({g.get('device_type_get')}); "
               f"region {r.get('region')}; finished={r.get('ok')}"
               f"{' ERROR' if r.get('error') else ''}")
    for rest in r.get('rests', []):
        f = rest['facts']
        kit = f.get('kit') or {}
        shape = f.get('frame') or [0, 0]
        out.append(f"  [{rest['tag']}] at rest after {rest['seconds']} s, "
                   f"frame {shape[1]}x{shape[0]} on {f.get('last_engaged')}, "
                   f"guard {f.get('guard')}")
        out.append(f"      PANEL: {f.get('panel')}")
        if kit:
            ra = kit.get('raster', {})
            out.append(f"      kit: {kit.get('steps')} draws, programs "
                       f"{kit.get('programs')}, skipped {kit.get('skipped')},"
                       f" cull={ra.get('cull')} snap={ra.get('snap')} "
                       f"z bits={ra.get('depth_bits')}; orientation "
                       f"{f['session'].get('flip')}")
    spy = r.get('spy', {})
    for rec in spy.get('ids_share', []):
        t, share, gap, flip = rec[:4]
        # the fifth field (a later tree than 7c8c313): the trial was
        # handed the mesh, so its share is of surface points
        what = 'another surface point' if len(rec) > 4 and rec[4] \
            else 'another triangle'
        out.append(f"  trial G-buffer @{t} s: {what} on "
                   f"{share * 100:.4f}% of pixels, barycentric gap "
                   f"{gap:.6f}, orientation {flip}")
    for a in spy.get('arm', [])[:1]:
        out.append(f"  first arming: {a['ms']} ms, armed={a['armed']}, "
                   f"why={a['why']}, standing={a['standing']}, "
                   f"{a['draws']} draws recorded")
    if 'window_redraw_ms' in r:
        out.append(f"  a redraw and swap of the window at rest: "
                   f"{r['window_redraw_ms']} ms")
    keys = ('tag', 'steps', 'roads', 'hardware', 'drafts', 'ms_min',
            'ms_median', 'ms_max', 'prep_median', 'gpu_median',
            'steps_per_s', 'moves', 'hardware_frames', 'hardware_fps',
            'redraws_per_s', 'parked', 'parked_fps', 'parked_sizes',
            'blit_showed_it', 'slice_to_blit_median', 'ask_to_slice_median',
            'slices_failed')
    for m in r.get('moves', []):
        s = m['summary']
        out.append('  move ' + ', '.join(f'{k}={s[k]}' for k in keys
                                          if s.get(k) is not None))
        out.append(f"       PANEL: {s.get('panel_end')}")
    for c in r.get('compare', []):
        p, i, s = c.get('picture'), c.get('ids'), c.get('screen')
        line = (f"  compare {c['tag']}: hardware frame on screen="
                f"{c.get('hardware_frame_on_screen')}")
        if p:
            line += (f"; picture {p['size'][0]}x{p['size'][1]}: over 0.03 "
                     f"on {p['pixels_over_0.03']} px "
                     f"({p['share_over_0.03'] * 100:.4f}%), over 1/255 on "
                     f"{p['pixels_over_1_255']}, not equal on "
                     f"{p['pixels_nonzero']}, largest {p['max']:.4f}")
        if i:
            line += (f"; G-buffer: another triangle on "
                     f"{i['pixels_other_triangle']} px "
                     f"({i['share_other_triangle'] * 100:.4f}%), "
                     f"barycentric gap {i['bary_gap_max']:.6f}; picture "
                     f"over 0.03 where the triangle is the same: "
                     f"{i['picture_differs_same_triangle']}, where it is "
                     f"another: {i['picture_differs_where_triangle_differs']}")
        if s:
            line += (f"; screen: over 2/255 on {s['pixels_over_2']} px, "
                     f"largest {s['max']}")
        out.append(line)
        for a in c.get('arm', []):
            if not a.get('armed') or a.get('why'):
                out.append(f"      arming at that rest: armed={a['armed']} "
                           f"why={a['why']}")
        if c.get('audit_shares'):
            pairs = [(round(x[1] * 100, 5),
                      None if x[2] is None else round(x[2], 4))
                     for x in c['audit_shares']]
            out.append(f"      audited (% of pixels over 0.03, largest): "
                       f"{pairs}")
    f = r.get('final') or {}
    out.append(f"  FINAL PANEL: {f.get('panel')}")
    out.append(f"  session verdicts: {f.get('session')}")
    hal = [line for line in log if line.startswith('[Halcyon')]
    out.append(f'  console ({len(hal)} lines of the add-on):')
    seen = {}
    for line in hal:
        # a line that repeats with other numbers is shown once, counted
        key = ''.join('#' if ch.isdigit() else ch for ch in line)
        seen.setdefault(key, [line, 0])[1] += 1
    out += [f"    {line}" + (f'   [x{n} with other numbers]' if n > 1 else '')
            for line, n in seen.values()]
    bad = [line for line in log
           if ('Traceback' in line or 'WATCHDOG' in line
               or 'the run raised' in line)]
    if bad:
        out.append('  !! ' + ' | '.join(b[:200] for b in bad[:6]))
    tail = [line for line in log if line.startswith('exit ')]
    quit_seen = any(line.strip() == 'Blender quit' for line in log)
    out.append(f"  {tail[-1] if tail else 'no exit line'}; 'Blender quit' "
               f"{'printed' if quit_seen else 'NOT printed'}")
    return '\n'.join(out)


def runner(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--blender', help='the Blender executable')
    ap.add_argument('--backend', help="opengl, vulkan or metal (Blender's "
                    "--gpu-backend); default: Blender's own choice")
    ap.add_argument('--out', default='first-driver-run-out')
    ap.add_argument('--cases', help='comma separated; default: all')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--summary', metavar='DIR',
                    help='only summarise the runs under DIR')
    ap.add_argument('--keep-arrays', action='store_true',
                    help='keep the compared frames as .npy files')
    ap.add_argument('--blender-arg', action='append', default=[],
                    help='one more argument for Blender (repeatable)')
    args = ap.parse_args(argv)
    table = load_cases()
    if args.list:
        for name, spec in table['cases'].items():
            print(f"{name:22s} {spec.get('about', '')}")
        return 0
    if args.summary:
        for name in sorted(os.listdir(args.summary)):
            run = os.path.join(args.summary, name)
            if os.path.isdir(run):
                print(summarise(run))
        return 0
    if not args.blender:
        ap.error('--blender is needed to run cases')
    names = args.cases.split(',') if args.cases else list(table['cases'])
    unknown = [n for n in names if n not in table['cases']]
    if unknown:
        ap.error(f'no such case: {", ".join(unknown)} (see --list)')
    os.makedirs(args.out, exist_ok=True)
    texts = []
    for name in names:
        case = case_of(table, name)
        run = os.path.join(os.path.abspath(args.out), name)
        os.makedirs(run, exist_ok=True)
        w, h = case.get('window', [1280, 720])
        cmd = [args.blender, '--factory-startup', '-noaudio']
        if args.backend:
            cmd += ['--gpu-backend', args.backend]
        if case.get('simulate_events'):
            # switches off the main loop's idle sleep, so only the cases
            # that send simulated mouse events ask for it
            cmd += ['--enable-event-simulate']
        cmd += list(args.blender_arg)
        cmd += ['--window-geometry', '0', '0', str(w), str(h),
                '--python', os.path.abspath(__file__), '--',
                '--case', name, '--out', run]
        if args.keep_arrays:
            cmd += ['--keep-arrays']
        t = time.time()
        with open(os.path.join(run, 'console.log'), 'w') as fh:
            try:
                code = subprocess.run(
                    cmd, stdout=fh, stderr=subprocess.STDOUT,
                    timeout=float(case.get('timeout', 900)) + 120.0
                ).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
            fh.write(f'\nexit {code}\n')
        print(f'{name}: {time.time() - t:.0f} s, exit {code}', flush=True)
        texts.append(summarise(run))
    text = '\n'.join(texts)
    with open(os.path.join(args.out, 'summary.txt'), 'a') as fh:
        fh.write(text + '\n')
    print(text)
    return 0


# ===================================================================
# One case (inside Blender)
# ===================================================================

T0 = time.perf_counter()
OUT = os.getcwd()
CASE = {}
KEEP_ARRAYS = [False]
RESULT = {'log': [], 'moves': [], 'compare': [], 'rests': [], 'ok': False}
SPY = {'ids_share': [], 'differ_share': [], 'arm': [], 'rt_step': [],
       'view_draw': [], 'cpu_ids': None}
A = {}                                 # the add-on's modules, by short name


def now():
    return time.perf_counter()


def log(msg):
    line = f'[run {now() - T0:8.3f}] {msg}'
    print(line, flush=True)
    RESULT['log'].append(line)


def save_result():
    RESULT['spy'] = {k: v for k, v in SPY.items()
                     if k in ('ids_share', 'differ_share', 'arm', 'rt_step',
                              'view_draw')}
    with open(os.path.join(OUT, 'result.json'), 'w') as fh:
        json.dump(RESULT, fh, indent=1, default=str)


def find_addon():
    """Enable the add-on under whichever name it is installed, and bind
    its modules. Returns the package name."""
    import importlib
    if not hasattr(bpy.types.Scene, 'halcyon'):
        for name in ('halcyon', 'bl_ext.user_default.halcyon_render'):
            try:
                bpy.ops.preferences.addon_enable(module=name)
            except Exception:                                   # noqa: BLE001
                pass
            if hasattr(bpy.types.Scene, 'halcyon'):
                break
    if not hasattr(bpy.types.Scene, 'halcyon'):
        raise RuntimeError('the Halcyon add-on is not installed in this '
                           'Blender')
    pkg = type(bpy.context.scene.halcyon).__module__.rsplit('.', 1)[0]
    for short, path in (('engine', '.engine'), ('preview', '.preview'),
                        ('ui', '.ui'), ('version', '.version'),
                        ('device', '.gpu.device'),
                        ('marshal', '.gpu.marshal'),
                        ('realtime', '.gpu.realtime')):
        A[short] = importlib.import_module(pkg + path)
    return pkg


# ------------------------------------------------------------------- scene
def aim(ob, target):
    from mathutils import Vector
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat(
        '-Z', 'Y').to_euler()


def master(mat, idname='HALCYON_ShaderNode'):
    found = [n for n in mat.node_tree.nodes if n.bl_idname == idname]
    live = [n for n in found
            if any(link.to_node.bl_idname == 'ShaderNodeOutputMaterial'
                   for o in n.outputs for link in o.links)]
    return (live or found)[0]


def halcyon_material(ob, colour, model):
    bpy.context.view_layer.objects.active = ob
    bpy.ops.halcyon.material_new()
    node = master(ob.active_material)
    node.model = model
    node.inputs['Diffuse Color'].default_value = (*colour, 1.0)
    return ob.active_material


def principled_material(ob, colour):
    mat = bpy.data.materials.new(ob.name + '_principled')
    mat.use_nodes = True
    node = next(n for n in mat.node_tree.nodes
                if n.bl_idname == 'ShaderNodeBsdfPrincipled')
    node.inputs['Base Color'].default_value = (*colour, 1.0)
    node.inputs['Metallic'].default_value = 0.0
    node.inputs['Roughness'].default_value = 0.5
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return mat


def apply_settings(hs, values):
    for key, val in (values or {}).items():
        setattr(hs, key, val)


def build_scene(table):
    import math
    scene = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    scene.render.engine = 'HALCYON_RENDER'
    scene.view_settings.view_transform = 'Raw'
    hs = scene.halcyon
    if CASE['preset']:
        # a preset resets every render setting: preset first
        setattr(hs, 'preset', CASE['preset'])
        bpy.ops.halcyon.apply_preset()
        log(f"preset {CASE['preset']} applied")

    bpy.ops.mesh.primitive_plane_add(size=20)
    floor = bpy.context.object
    floor.name = 'Floor'
    if CASE['preset']:
        # geometry a console could draw: no polygon bigger than the screen
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(floor.data)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=23,
                                  use_grid_fill=True)
        bm.to_mesh(floor.data)
        bm.free()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1))
    ball = bpy.context.object
    ball.name = 'Ball'
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(2.2, 0.5, 0.6))
    box = bpy.context.object
    box.name = 'Box'
    bpy.ops.mesh.primitive_torus_add(location=(-2.1, 0.9, 0.55),
                                     major_radius=0.8, minor_radius=0.28)
    torus = bpy.context.object
    torus.name = 'Torus'
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cone_add(radius1=0.7, depth=1.6,
                                    location=(0.6, -2.2, 0.8))
    cone = bpy.context.object
    cone.name = 'Cone'
    bpy.ops.mesh.primitive_monkey_add(size=1.3, location=(-0.4, 2.6, 1.0),
                                      rotation=(0.0, 0.0, math.radians(200)))
    monkey = bpy.context.object
    monkey.name = 'Monkey'
    looks = [(floor, (0.55, 0.6, 0.5), 'LAMBERT'),
             (ball, (0.9, 0.3, 0.15), 'PHONG'),
             (box, (0.2, 0.4, 0.9), 'BLINN_PHONG'),
             (torus, (0.85, 0.75, 0.2), 'PHONG'),
             (cone, (0.3, 0.75, 0.35), 'LAMBERT'),
             (monkey, (0.7, 0.45, 0.75), 'BLINN_PHONG')]
    if CASE['light_scene']:
        for ob in (torus, cone, monkey):
            bpy.data.objects.remove(ob, do_unlink=True)
        looks = looks[:3]
    if CASE['decal']:
        # two coincident surfaces in plain sight: a plane at the floor's
        # own height, made after it (so its triangles have higher ids)
        bpy.ops.mesh.primitive_plane_add(size=float(CASE['decal_size']),
                                         location=(1.4, -2.4, 0.0),
                                         rotation=(0.0, 0.0, 0.4))
        decal = bpy.context.object
        decal.name = 'Decal'
        looks.append((decal, (0.95, 0.9, 0.1), 'LAMBERT'))
    for ob, colour, model in looks:
        if CASE['principled']:
            principled_material(ob, colour)
        else:
            halcyon_material(ob, colour, model)
    if CASE['checker']:
        mat = floor.active_material
        tree = mat.node_tree
        tex = tree.nodes.new('ShaderNodeTexChecker')
        tex.inputs['Scale'].default_value = 12.0
        if CASE['principled']:
            node = next(n for n in tree.nodes
                        if n.bl_idname == 'ShaderNodeBsdfPrincipled')
            tree.links.new(tex.outputs['Color'], node.inputs['Base Color'])
        else:
            tree.links.new(tex.outputs['Color'],
                           master(mat).inputs['Diffuse Color'])

    bpy.ops.object.camera_add(location=(6, -7, 4))
    cam = bpy.context.object
    aim(cam, (0, 0, 0.8))
    scene.camera = cam
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0,
                                                   math.radians(30)))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.select_all(action='DESELECT')

    if CASE['preset'] and CASE['convert_game']:
        bpy.ops.halcyon.convert_to_node(target='CONSOLE', scope='SCENE',
                                        from_preset=True)
        log('Convert to Game > From Preset, whole scene')
    apply_settings(hs, CASE['settings'])
    tris = 0
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            ob.data.calc_loop_triangles()
            tris += len(ob.data.loop_triangles)
    shown = {k: getattr(hs, k) for k in table.get('report', ())
             if hasattr(hs, k)}
    log(f'scene: {sum(1 for o in bpy.data.objects if o.type == "MESH")} '
        f'meshes, {tris} triangles, {len(bpy.data.materials)} materials, '
        f'1 lamp (Sun); settings {shown}')
    RESULT['scene'] = {'triangles': tris,
                       'materials': len(bpy.data.materials),
                       'settings': {k: str(v) for k, v in shown.items()}}
    return scene


# --------------------------------------------------------------- the window
def find_view3d():
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type == 'VIEW_3D':
            region = next(r for r in area.regions if r.type == 'WINDOW')
            space = area.spaces.active
            return win, area, region, space, space.region_3d
    raise RuntimeError('no 3D viewport in the window')


def set_pose(rv3d, yaw_deg, pitch_deg, dist, target, ortho=False):
    import math

    from mathutils import Quaternion, Vector
    want = 'ORTHO' if ortho else 'PERSP'
    if rv3d.view_perspective != want:
        rv3d.view_perspective = want
    rv3d.view_location = Vector(target)
    rv3d.view_distance = dist
    rv3d.view_rotation = (Quaternion((0.0, 0.0, 1.0), math.radians(yaw_deg))
                          @ Quaternion((1.0, 0.0, 0.0),
                                       math.radians(pitch_deg)))


def grab_screen():
    """The X server's own screen memory (Xvfb -fbdir), as (H, W, 3) uint8
    RGB, or None. This is what a monitor would be showing."""
    import numpy as np
    path = os.environ.get('RT_FB')
    if not path or not os.path.exists(path):
        return None
    with open(path, 'rb') as fh:
        head = fh.read(100)
        (hsize, _ver, _fmt, _depth, width, height, _xoff, _border, _unit,
         _bitorder, _pad, bpp, bpl, _vclass, _rm, _gm, _bm, _bprgb, _cme,
         ncolors) = struct.unpack('>20I', head[:80])
        fh.seek(hsize + ncolors * 12)
        raw = np.frombuffer(fh.read(bpl * height), np.uint8)
    img = raw.reshape(height, bpl)[:, :width * (bpp // 8)].reshape(
        height, width, bpp // 8)
    return np.ascontiguousarray(img[:, :, 2::-1])    # BGRX -> RGB


def write_png(path, rgb):
    """A plain 8-bit RGB PNG (Blender's Python has no imaging library)."""
    import zlib

    import numpy as np
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8),
                          rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    with open(path, 'wb') as fh:
        fh.write(b'\x89PNG\r\n\x1a\n'
                 + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                 + chunk(b'IDAT', zlib.compress(raw, 3))
                 + chunk(b'IEND', b''))


def write_pair(path, mov, rest, other):
    """moving | at rest | where they differ, one picture. Red: the
    hardware named another triangle there; yellow: the same triangle and
    more than 0.03 apart; blue: the same triangle, not equal, within
    0.03. The arrays' row 0 is the BOTTOM of the picture."""
    import numpy as np

    def to8(a):
        return (np.clip(np.nan_to_num(a[:, :, :3]), 0.0, 1.0) * 255.0
                + 0.5).astype(np.uint8)

    d = np.abs(mov[:, :, :3] - rest[:, :, :3]).max(axis=2)
    mark = np.zeros(d.shape + (3,), np.uint8) + 24
    mark[(d > 0.0) & ~other] = (60, 110, 255)
    mark[(d > 0.03) & ~other] = (255, 230, 0)
    mark[other] = (255, 40, 40)
    gap = np.zeros((d.shape[0], 6, 3), np.uint8) + 255
    write_png(path, np.concatenate([to8(mov)[::-1], gap, to8(rest)[::-1],
                                    gap, mark[::-1]], axis=1))


# ------------------------------------------------------------ what happened
def the_viewport():
    import gc
    cls = A['preview'].Viewport
    vps = [o for o in gc.get_objects() if isinstance(o, cls)]
    live = [v for v in vps if v.scene is not None]
    return (live or vps or [None])[-1]


def panel_line(hs):
    """The line Render > Performance draws under Real-Time Navigation,
    by the panel's own function."""
    return A['ui']._realtime_note(hs)


def ticks():
    """Redraws of the rendered viewport that blitted a picture so far."""
    return int(A['device']._STATE.get('draw_tick', 0))


def session_facts():
    s = A['device']._STATE.get('realtime') or {}
    return {'dead': s.get('dead'), 'flip': s.get('flip'),
            'trusted': len(s.get('trusted') or ()),
            'refused': [str(v) for v in (s.get('refused') or {}).values()],
            'slow': [list(v) for v in (s.get('slow') or {}).values()],
            'heavy': [list(v) for v in (s.get('heavy') or {}).values()],
            'voting': [list(v) for v in (s.get('voting') or {}).values()],
            'misses': s.get('misses')}


def at_rest(vp):
    with vp.lock:
        done, wanted = vp.done_key, vp.wanted
        return bool(not vp.busy and done is not None and wanted is not None
                    and done[0] == wanted[0] and done[1] == vp.version
                    and not done[2] and not vp._rt_pending)


def facts(vp, hs):
    RT, DEV = A['realtime'], A['device']
    kit = vp._rt_kit
    out = vp._rt_out
    plain = (int, float, str, bool, type(None))
    return {
        't': round(now() - T0, 4),
        'panel': panel_line(hs),
        'LAST': {k: (list(v) if isinstance(v, tuple) else v)
                 for k, v in RT.LAST.items()},
        'busy': bool(vp.busy), 'version': int(vp.version),
        'rt_frames': int(vp.rt_frames), 'rt_show': bool(vp._rt_show),
        'last_engaged': vp.last_engaged, 'guard': int(vp.guard_count),
        'frame': None if vp.frame is None else list(vp.frame.shape),
        'done_draft': None if vp.done_key is None else bool(vp.done_key[2]),
        'stand': None if vp._rt_stand is None else str(vp._rt_stand[1]),
        'kit': None if kit is None else {
            'size': [kit.width, kit.height], 'steps': len(kit.steps),
            'names': [s.name for s in kit.steps],
            'targets': len(kit.targets), 'sizes': [list(s) for s in kit.sizes],
            'ntris': kit.ntris, 'skipped': list(kit.skipped),
            'audits_left': kit.audits_left, 'frames': kit.frames,
            'prep_ms': round(kit.prep_ms, 3), 'gpu_ms': round(kit.gpu_ms, 3),
            'slow': kit.slow, 'lin': kit.lin is not None,
            'programs': sorted(
                RT.mesh_program(tag == 'lin',
                                (kit.raster or {}).get('painters')
                                is not None)[0] for tag in kit.progs),
            'raster': {k: (v if isinstance(v, plain) else repr(v)[:60])
                       for k, v in (kit.raster or {}).items()},
            'unplanned': len(kit.unplanned)},
        'out': None if out is None else [out.width, out.height],
        'session': session_facts(),
        'draw_tick': ticks(),
        'mesh_draws': int(DEV.LAST_MESH.get('draws', 0)),
        'compiles': dict(DEV.COMPILE_STATS),
    }


# ------------------------------------------------------------------ the spy
def install_spy():
    """Wrap five functions of the add-on so that what they RETURN is
    written down. Each wrapper calls the original with the same arguments
    and returns its result unchanged."""
    import numpy as np
    RT, DEV = A['realtime'], A['device']
    view_cls, engine_cls = A['preview'].Viewport, \
        A['engine'].HalcyonRenderEngine
    o_ids, o_diff, o_arm = RT._ids_share, RT._differ_share, RT.arm
    o_step, o_draw = view_cls._rt_step, engine_cls.view_draw

    def ids_share(*args, **kw):
        # (hw, cpu) in 7c8c313; (hw, cpu, mesh, vp) after it, where the
        # share is of surface points when a mesh is handed over
        r = o_ids(*args, **kw)
        mesh = args[2] if len(args) > 2 else kw.get('mesh')
        SPY['ids_share'].append((round(now() - T0, 4), float(r[0]),
                                 float(r[1]),
                                 (DEV._STATE.get('realtime') or {}).get(
                                     'flip'), mesh is not None))
        return r

    def differ_share(*args, **kw):
        r = o_diff(*args, **kw)
        a, b = args[0], args[1]
        aa, bb = np.asarray(a, np.float32), np.asarray(b, np.float32)
        mx = None
        if aa.shape[:2] == bb.shape[:2]:
            c = min(aa.shape[2], bb.shape[2])
            with np.errstate(invalid='ignore'):
                d = np.abs(aa[:, :, :c] - bb[:, :, :c]).max(axis=2)
            mx = float(np.nanmax(d))
        SPY['differ_share'].append((round(now() - T0, 4), float(r), mx,
                                    list(aa.shape)))
        return r

    def arm(*args, **kw):
        rec = args[0]
        chain_last = args[2] if len(args) > 2 else kw.get('chain_last')
        prior = args[4] if len(args) > 4 else kw.get('prior')
        t = now()
        try:
            for _tex, kind, payload in rec.notes.values():
                if kind == 'ids' and payload is not None:
                    SPY['cpu_ids'] = np.array(payload, np.float32)
            n_draw = sum(1 for ev in rec.events if ev[0] == 'draw')
            n_read = sum(1 for ev in rec.events if ev[0] == 'read')
        except Exception:                                       # noqa: BLE001
            n_draw = n_read = -1
        kit, why = o_arm(*args, **kw)
        SPY['arm'].append({
            't': round(t - T0, 4),
            'ms': round((now() - t) * 1000.0, 2),
            'prior': prior is not None, 'armed': kit is not None,
            'why': None if why is None else str(why),
            'standing': RT.standing(why), 'draws': n_draw, 'reads': n_read,
            'cpu_stages': [[str(x) for x in s] for s in
                           RT._cpu_stages(dict(chain_last or {}))]})
        return kit, why

    def rt_step(self, *args, **kw):
        t = now()
        r = o_step(self, *args, **kw)
        SPY['rt_step'].append((round(t - T0, 5),
                               round((now() - t) * 1000.0, 3),
                               bool(r), ticks()))
        return r

    def view_draw(self, context, depsgraph):
        # Blender calls this one itself and reads its signature: it must
        # stay (self, context, depsgraph)
        t = now()
        r = o_draw(self, context, depsgraph)
        vp = getattr(self, '_vp', None)
        SPY['view_draw'].append((
            round(t - T0, 5), round((now() - t) * 1000.0, 3),
            None if vp is None else bool(vp._rt_show),
            None if vp is None else int(vp.rt_frames),
            None if vp is None else bool(vp._rt_pending),
            None if vp is None else bool(vp.busy)))
        return r

    SPY['o_ids'] = o_ids
    RT._ids_share = ids_share
    RT._differ_share = differ_share
    RT.arm = arm
    view_cls._rt_step = rt_step
    engine_cls.view_draw = view_draw
    log('spy installed: realtime._ids_share, _differ_share, arm; '
        'Viewport._rt_step; HalcyonRenderEngine.view_draw (results '
        'written down, nothing changed)')


# ----------------------------------------------------------------- motions
def wait(seconds):
    t = now() + seconds
    while now() < t:
        yield 0.005


def wait_until(test, timeout, what):
    t = now()
    while not test():
        if now() - t > timeout:
            log(f'TIMEOUT after {timeout:.0f} s waiting for {what}')
            return False
        yield 0.002
    return True


class Run:
    """The state one run carries between its phases."""

    def __init__(self, scene, win, area, region, space, rv3d, vp):
        self.scene, self.hs = scene, scene.halcyon
        self.win, self.area, self.region = win, area, region
        self.space, self.rv3d, self.vp = space, rv3d, vp
        self.yaw, self.pitch = 40.0, 64.0
        self.dist = float(CASE['dist'])
        self.target = [0.0, 0.0, 0.8]
        self.pending_png = []

    def pose(self):
        set_pose(self.rv3d, self.yaw, self.pitch, self.dist, self.target,
                 ortho=bool(CASE['ortho']))
        self.region.tag_redraw()

    def grab(self, tag):
        """The 3D viewport as the screen holds it right now: (H, W, 3)
        uint8 when the X server's memory can be read (written to disk
        later, by flush_png), else None and a screenshot by Blender."""
        import numpy as np
        img = grab_screen()
        if img is None:
            path = os.path.join(OUT, f'screen_{tag}.png')
            try:
                with bpy.context.temp_override(window=self.win,
                                               area=self.area,
                                               region=self.region):
                    bpy.ops.screen.screenshot(filepath=path)
            except Exception as exc:                            # noqa: BLE001
                log(f'screenshot {tag} failed: {exc}')
            return None
        x0 = self.win.x + self.region.x
        y0 = img.shape[0] - (self.win.y + self.region.y + self.region.height)
        crop = np.ascontiguousarray(
            img[y0:y0 + self.region.height, x0:x0 + self.region.width])
        self.pending_png.append((tag, crop))
        return crop

    def flush_png(self):
        for tag, crop in self.pending_png:
            write_png(os.path.join(OUT, f'screen_{tag}.png'), crop)
        self.pending_png = []


def step_to(run, change):
    """One step of a moving view, waited for: `change(run)` alters the
    pose; returns when the picture of that pose has been drawn AND a
    redraw has blitted it (the hardware road), or a draft of it has
    parked and been blitted, or 20 s have passed."""
    RT = A['realtime']
    vp = run.vp
    f0, done0, tick0 = int(vp.rt_frames), vp.done_key, ticks()
    n_step0 = len(SPY['rt_step'])
    change(run)
    t_set = now()
    run.pose()
    road, t_drawn, tick_p = 'none', None, None
    while now() - t_set < 20.0:
        yield 0.0
        tk = ticks()
        if road == 'none' and int(vp.rt_frames) > f0:
            road, t_drawn = 'hardware', now()
        if road == 'hardware':
            # the redraw that asked for this view, then the one that
            # blitted its picture
            if tk >= tick0 + 2:
                break
            continue
        dk = vp.done_key
        if road == 'none' and dk is not done0 and dk is not None \
                and vp.wanted is not None and dk[0] == vp.wanted[0]:
            road = 'draft' if dk[2] else 'refine'
            t_drawn, tick_p = now(), tk
        if road in ('draft', 'refine') and tk > tick_p:
            break
    t_shown = now()
    fr = vp.frame
    # the last moving frame's own numbers (the panel reads the same two):
    # they outlive a kit the valve withdrew on this very frame
    hw_row = road == 'hardware'
    row = {'road': road,
           'drawn_ms': None if t_drawn is None else round(
               (t_drawn - t_set) * 1000.0, 2),
           'shown_ms': round((t_shown - t_set) * 1000.0, 2),
           'redraws': ticks() - tick0,
           'prep_ms': round(float(RT.LAST.get('prep_ms', 0.0)), 3)
           if hw_row else None,
           'gpu_ms': round(float(RT.LAST.get('gpu_ms', 0.0)), 3)
           if hw_row else None,
           'kit': vp._rt_kit is not None,
           'panel': panel_line(run.hs),
           'rt_show': bool(vp._rt_show),
           'parked': None if fr is None else [int(fr.shape[1]),
                                              int(fr.shape[0])],
           'engaged': vp.last_engaged}
    if CASE['spy'] and hw_row and len(SPY['rt_step']) > n_step0:
        # the exact times: when the slice began and ended, and when the
        # first redraw after it returned
        ts, ms, _ok, _tk = SPY['rt_step'][n_step0]
        t_end = ts + ms / 1000.0
        asked = [d for d in SPY['view_draw'] if t_set - T0 <= d[0] < ts]
        after = [d for d in SPY['view_draw'] if d[0] >= t_end]
        row['slice_ms'] = ms
        row['set_to_ask_ms'] = None if not asked else round(
            (asked[0][0] - (t_set - T0)) * 1000.0, 2)
        row['ask_to_slice_ms'] = None if not asked else round(
            (ts - asked[-1][0]) * 1000.0, 2)
        row['slice_to_blit_ms'] = None if not after else round(
            (after[0][0] - t_end) * 1000.0, 2)
        row['blit_showed_it'] = None if not after else bool(after[0][2])
        row['redraws_before_slice'] = len(asked)
    return row


def table_of(tag, rows, secs):
    import numpy as np
    hw = [r for r in rows if r['road'] == 'hardware']
    summ = {'tag': tag, 'steps': len(rows), 'seconds': round(secs, 3),
            'steps_per_s': round(len(rows) / secs, 2) if secs > 0 else None,
            'hardware': len(hw),
            'drafts': sum(1 for r in rows if r['road'] == 'draft'),
            'refines': sum(1 for r in rows if r['road'] == 'refine'),
            'none': sum(1 for r in rows if r['road'] == 'none')}

    def med(key, src=rows):
        vals = [r[key] for r in src if r.get(key) is not None]
        return round(float(np.median(vals)), 2) if vals else None

    if hw:
        tot = np.array([r['prep_ms'] + r['gpu_ms'] for r in hw])
        summ.update(ms_min=round(float(tot.min()), 2),
                    ms_median=round(float(np.median(tot)), 2),
                    ms_max=round(float(tot.max()), 2),
                    prep_median=med('prep_ms', hw),
                    gpu_median=med('gpu_ms', hw),
                    slice_median=med('slice_ms', hw),
                    set_to_ask_median=med('set_to_ask_ms', hw),
                    ask_to_slice_median=med('ask_to_slice_ms', hw),
                    slice_to_blit_median=med('slice_to_blit_ms', hw),
                    blit_showed_it=sum(1 for r in hw
                                       if r.get('blit_showed_it')),
                    redraws_before_slice=sorted(
                        {r.get('redraws_before_slice') for r in hw
                         if r.get('redraws_before_slice') is not None}))
    summ.update(drawn_median=med('drawn_ms'), shown_median=med('shown_ms'))
    summ['roads'] = ''.join({'hardware': 'H', 'draft': 'd', 'refine': 'R',
                             'none': '-'}[r['road']] for r in rows)
    sizes = sorted({tuple(r['parked']) for r in rows if r['parked']})
    summ['parked_sizes'] = [list(s) for s in sizes]
    summ['panel_end'] = rows[-1]['panel'] if rows else None
    return summ


def move(run, tag, n, change):
    """`n` waited-for steps (step_to); returns the summary."""
    rows = []
    t = now()
    for i in range(n):
        row = yield from step_to(run, change)
        row['i'] = i
        rows.append(row)
    summ = table_of(tag, rows, now() - t)
    log(f'{tag}: {summ}')
    RESULT['moves'].append({'summary': summ, 'rows': rows})
    return summ


def cost_of(samples):
    import numpy as np
    tot = np.array([a + b for a, b in samples])
    return {'ms_min': round(float(tot.min()), 2),
            'ms_median': round(float(np.median(tot)), 2),
            'ms_p90': round(float(np.quantile(tot, 0.9)), 2),
            'ms_max': round(float(tot.max()), 2),
            'prep_median': round(float(np.median([a for a, _b in samples])),
                                 3),
            'gpu_median': round(float(np.median([b for _a, b in samples])),
                                3)}


def stream(run, tag, seconds, deg_s):
    """A view that moves on EVERY pass of Blender's main loop, as a
    mouse sends it: the yaw follows the clock at `deg_s` degrees a
    second. Counts what was drawn meanwhile."""
    import numpy as np
    RT = A['realtime']
    vp = run.vp
    t0 = now()
    yaw0 = run.yaw
    f0, tick0 = int(vp.rt_frames), ticks()
    n_step0, n_draw0 = len(SPY['rt_step']), len(SPY['view_draw'])
    last_f, last_done = f0, vp.done_key
    cost, parked = [], []
    passes = shown = 0
    grabbed = None
    while now() - t0 < seconds:
        run.yaw = yaw0 + deg_s * (now() - t0)
        run.pose()
        yield 0.0
        passes += 1
        f = int(vp.rt_frames)
        if f != last_f:
            cost.append((float(RT.LAST.get('prep_ms', 0.0)),
                         float(RT.LAST.get('gpu_ms', 0.0))))
            last_f = f
        dk = vp.done_key
        if dk is not last_done and dk is not None:
            fr = vp.frame
            parked.append(('draft' if dk[2] else 'refine',
                           None if fr is None else (int(fr.shape[1]),
                                                    int(fr.shape[0])),
                           vp.last_engaged))
            last_done = dk
        shown += 1 if vp._rt_show else 0
        if grabbed is None and now() - t0 > seconds * 0.5:
            grabbed = run.grab(f'{tag}_mid')
    secs = now() - t0
    summ = {'tag': tag, 'seconds': round(secs, 3), 'deg_s': deg_s,
            'passes': passes, 'passes_per_s': round(passes / secs, 1),
            'hardware_frames': int(vp.rt_frames) - f0,
            'hardware_fps': round((int(vp.rt_frames) - f0) / secs, 2),
            'redraws': ticks() - tick0,
            'redraws_per_s': round((ticks() - tick0) / secs, 2),
            'parked': len(parked),
            'parked_drafts': sum(1 for p in parked if p[0] == 'draft'),
            'parked_fps': round(len(parked) / secs, 2),
            'parked_sizes': sorted({p[1] for p in parked if p[1]}),
            'parked_on': sorted({str(p[2]) for p in parked}),
            'rt_show_share': round(shown / max(passes, 1), 3)}
    if cost:
        summ.update(cost_of(cost))
    if CASE['spy']:
        steps = SPY['rt_step'][n_step0:]
        draws = SPY['view_draw'][n_draw0:]
        if steps:
            summ['slice_median'] = round(float(np.median(
                [s[1] for s in steps])), 2)
            summ['slices_failed'] = sum(1 for s in steps if not s[2])
        if len(draws) > 2:
            gaps = np.diff([d[0] for d in draws]) * 1000.0
            summ['redraw_gap_median'] = round(float(np.median(gaps)), 2)
            summ['view_draw_median'] = round(float(np.median(
                [d[1] for d in draws])), 2)
    summ['panel_end'] = panel_line(run.hs)
    log(f'{tag}: {summ}')
    RESULT['moves'].append({'summary': summ, 'rows': []})
    return summ


def mouse_drag(run, tag, n=48, dx=7, dy=2, **mods):
    """A drag of the middle mouse button across the viewport by
    simulated events (needs --enable-event-simulate): Blender's own modal
    operators move the view -- view3d.rotate, with shift=True view3d.move,
    with ctrl=True view3d.zoom. One mouse move a redraw."""
    RT = A['realtime']
    vp, win, region = run.vp, run.win, run.region
    cx = region.x + region.width // 2 - (n * dx) // 2
    cy = region.y + region.height // 2
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=cx, y=cy)
    yield 0.02
    f0, tick0 = int(vp.rt_frames), ticks()
    n_step0 = len(SPY['rt_step'])
    last_f, last_done = f0, vp.done_key
    cost, parked = [], []
    win.event_simulate(type='MIDDLEMOUSE', value='PRESS', x=cx, y=cy, **mods)
    yield 0.0
    t0 = now()
    x, y = cx, cy
    for i in range(1, n + 1):
        x, y = cx + i * dx, cy + i * dy
        win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y,
                           **mods)
        # the next move when this one's redraw has happened (a hand does
        # not outrun the display), or after 0.25 s
        tk, t = ticks(), now()
        while ticks() == tk and now() - t < 0.25:
            yield 0.0
        f = int(vp.rt_frames)
        if f != last_f:
            cost.append((float(RT.LAST.get('prep_ms', 0.0)),
                         float(RT.LAST.get('gpu_ms', 0.0))))
            last_f = f
        dk = vp.done_key
        if dk is not last_done and dk is not None:
            fr = vp.frame
            parked.append(('draft' if dk[2] else 'refine',
                           None if fr is None else (int(fr.shape[1]),
                                                    int(fr.shape[0]))))
            last_done = dk
    # the picture of the view the drag ended at, then the release
    t = now()
    f1 = int(vp.rt_frames)
    while int(vp.rt_frames) == f1 and now() - t < 0.2:
        yield 0.0
    secs = now() - t0
    win.event_simulate(type='MIDDLEMOUSE', value='RELEASE', x=x, y=y, **mods)
    yield 0.0
    summ = {'tag': tag, 'moves': n, 'seconds': round(secs, 3),
            'mods': sorted(mods),
            'hardware_frames': int(vp.rt_frames) - f0,
            'hardware_fps': round((int(vp.rt_frames) - f0) / secs, 2),
            'redraws': ticks() - tick0,
            'redraws_per_s': round((ticks() - tick0) / secs, 2),
            'parked': len(parked),
            'parked_sizes': sorted({p[1] for p in parked if p[1]}),
            'view_perspective': run.rv3d.view_perspective}
    if cost:
        summ.update(cost_of(cost))
    if CASE['spy']:
        steps = SPY['rt_step'][n_step0:]
        summ['slices'] = len(steps)
        summ['slices_failed'] = sum(1 for s in steps if not s[2])
    summ['panel_end'] = panel_line(run.hs)
    log(f'{tag}: {summ}')
    RESULT['moves'].append({'summary': summ, 'rows': []})
    return summ


def compare(run, tag):
    """The moving frame of the view the motion stopped at, against the
    frame at rest of the same view. Call it right after the last step."""
    import numpy as np
    RT, DEV, MAR = A['realtime'], A['device'], A['marshal']
    vp, hs = run.vp, run.hs
    res = {'tag': tag}
    mov = hw_ids = None
    t = now()
    while now() - t < 0.12 and not (vp._rt_show and vp._rt_key is not None
                                    and vp.wanted is not None
                                    and vp._rt_key[0] == vp.wanted[0]):
        yield 0.0
    kit = vp._rt_kit
    with vp.lock:
        showing = bool(vp._rt_show and vp._rt_tex is not None
                       and vp._rt_key is not None and vp.wanted is not None
                       and vp._rt_key[0] == vp.wanted[0])
        out = vp._rt_out
        busy = bool(vp.busy)
    res['hardware_frame_on_screen'] = showing
    res['busy_at_read'] = busy
    if showing and out is not None and not busy:
        if MAR.PIPELINE.acquire(blocking=False):
            try:
                mov = DEV.read_target(out)
                if kit is not None and kit.ids is not None:
                    hw_ids = DEV.read_target(kit.ids)
            finally:
                MAR.PIPELINE.release()
        else:
            res['note'] = 'the pipeline was held; the target was not read'
    # the screen has the swap by now; one short breath for its queue
    time.sleep(0.03)
    shot_m = run.grab(f'{tag}_moving')
    SPY['cpu_ids'] = None
    n_arm, n_diff = len(SPY['arm']), len(SPY['differ_share'])
    t = now()
    yield from wait_until(lambda: at_rest(vp), 300.0, f'the rest after {tag}')
    res['rest_after_s'] = round(now() - t, 3)
    tick = ticks()
    t = now()
    while ticks() < tick + 2 and now() - t < 3.0:
        run.region.tag_redraw()
        yield 0.01
    yield from wait(0.2)
    rest = None if vp.frame is None else np.array(vp.frame, np.float32)
    shot_r = run.grab(f'{tag}_rest')
    f = facts(vp, hs)
    res['facts'] = f
    res['arm'] = SPY['arm'][n_arm:]
    res['audit_shares'] = SPY['differ_share'][n_diff:]
    cpu_ids = SPY.get('cpu_ids')
    if KEEP_ARRAYS[0]:
        for name, arr in (('moving', mov), ('rest', rest),
                          ('hw_ids', hw_ids), ('cpu_ids', cpu_ids)):
            if arr is not None:
                np.save(os.path.join(OUT, f'{tag}_{name}.npy'), arr)
    if mov is not None and rest is not None and mov.shape == rest.shape:
        best = None
        for flip in (False, True):
            m = mov[::-1] if flip else mov
            with np.errstate(invalid='ignore'):
                d = np.abs(m[:, :, :3] - rest[:, :, :3]).max(axis=2)
            share = float(np.mean(~(d <= RT.TRIAL_TOL)))
            if best is None or share < best[0]:
                best = (share, flip, d)
        share, flip, d = best
        res['picture'] = {
            'size': [int(mov.shape[1]), int(mov.shape[0])],
            'rows_reversed': bool(flip),
            'share_over_0.03': share,
            'pixels_over_0.03': int(np.sum(~(d <= RT.TRIAL_TOL))),
            'share_over_1_255': float(np.mean(d > 1.0 / 255.0)),
            'pixels_over_1_255': int(np.sum(d > 1.0 / 255.0)),
            'pixels_one_step': int(np.sum((d > 0.0) & (d <= 1.5 / 255.0))),
            'pixels_nonzero': int(np.sum(d > 0.0)),
            'max': float(np.nanmax(d)), 'mean': float(np.nanmean(d))}
        other = np.zeros(d.shape, bool)
        if hw_ids is not None and cpu_ids is not None \
                and hw_ids.shape == cpu_ids.shape == mov.shape:
            h = hw_ids[::-1] if flip else hw_ids
            c = cpu_ids[::-1] if flip else cpu_ids
            ht, ct = np.round(h[:, :, 3]), np.round(c[:, :, 3])
            other = ht != ct
            both = (~other) & (ct >= 0.0)
            gap = np.abs(h[:, :, :3] - c[:, :, :3]).max(axis=2)
            bad = ~(d <= RT.TRIAL_TOL)
            res['ids'] = {
                'share_other_triangle': float(np.mean(other)),
                'pixels_other_triangle': int(other.sum()),
                'empty_vs_covered': int((other
                                         & ((ht < 0) != (ct < 0))).sum()),
                'both_covered': int((other & (ht >= 0) & (ct >= 0)).sum()),
                'bary_gap_max': float(gap[both].max()) if both.any() else 0.0,
                'bary_gap_median': float(np.median(gap[both]))
                if both.any() else 0.0,
                'bary_gap_p999': float(np.quantile(gap[both], 0.999))
                if both.any() else 0.0,
                'covered_share': float(np.mean(ct >= 0.0)),
                'picture_differs_where_triangle_differs':
                    int((bad & other).sum()),
                'picture_differs_same_triangle': int((bad & ~other).sum()),
                'not_equal_same_triangle': int(((d > 0.0) & ~other).sum())}
        write_pair(os.path.join(OUT, f'{tag}_pair.png'),
                   mov[::-1] if flip else mov, rest, other)
    if shot_m is not None and shot_r is not None \
            and shot_m.shape == shot_r.shape:
        ds = np.abs(shot_m.astype(np.int16) - shot_r.astype(np.int16)).max(
            axis=2)
        res['screen'] = {
            'size': [int(shot_m.shape[1]), int(shot_m.shape[0])],
            'pixels_over_2': int((ds > 2).sum()),
            'share_over_2': float(np.mean(ds > 2)),
            'pixels_over_8': int((ds > 8).sum()),
            'share_over_8': float(np.mean(ds > 8)),
            'max': int(ds.max())}
    run.flush_png()
    log(f"{tag}: hardware frame on screen when the motion stopped: "
        f"{showing}; at rest {res['rest_after_s']} s later; "
        f"panel {f['panel']!r}")
    for key in ('picture', 'ids', 'screen'):
        if key in res:
            log(f'{tag} {key}: {res[key]}')
    log(f"{tag} arm: {res['arm']}  shares compared (t, share over 0.03, "
        f"largest, shape): {res['audit_shares']}")
    RESULT['compare'].append(res)
    return res


def rest_report(run, tag, t_start):
    vp, hs = run.vp, run.hs
    yield from wait_until(lambda: at_rest(vp), 300.0, f'the rest ({tag})')
    yield from wait(0.6)
    yield from wait_until(lambda: at_rest(vp), 300.0, f'the rest ({tag})')
    f = facts(vp, hs)
    secs = round(now() - t_start, 3)
    RESULT['rests'].append({'tag': tag, 'seconds': secs, 'facts': f})
    log(f"{tag}: at rest after {secs} s: frame {f['frame']} "
        f"engaged={f['last_engaged']} guard={f['guard']}")
    log(f"{tag}: panel at rest: {f['panel']!r}")
    log(f"{tag}: realtime.LAST: {f['LAST']}")
    log(f"{tag}: session: {f['session']}")
    log(f"{tag}: kit: {f['kit']}")
    return f


def orbit_step(run):
    run.yaw += float(CASE['step_deg'])


def pan_step(run):
    run.target[0] += 0.10
    run.target[1] += 0.04


def zoom_step(run):
    run.dist *= 0.97


def motions(run, prefix=''):
    phases = list(CASE['phases'])
    if 'orbit1' in phases:
        yield from move(run, prefix + 'orbit1', int(CASE['steps']),
                        orbit_step)
        yield from compare(run, prefix + 'orbit1')
    if 'orbit2' in phases:
        yield from move(run, prefix + 'orbit2',
                        max(int(CASE['steps']) // 2, 4), orbit_step)
        yield from compare(run, prefix + 'orbit2')
    if 'panzoom' in phases:
        yield from move(run, prefix + 'pan', 8, pan_step)
        yield from move(run, prefix + 'zoom', 8, zoom_step)
        yield from compare(run, prefix + 'panzoom')
    if 'stream' in phases:
        yield from stream(run, prefix + 'stream', float(CASE['stream_s']),
                          float(CASE['stream_deg_s']))
        row = yield from step_to(run, orbit_step)
        log(f'{prefix}stream: last step {row}')
        yield from compare(run, prefix + 'stream')
    if 'mouse' in phases:
        yield from mouse_drag(run, prefix + 'mouse_orbit', dy=-1)
        yield from compare(run, prefix + 'mouse_orbit')
        yield from mouse_drag(run, prefix + 'mouse_pan', n=30, dx=5, dy=3,
                              shift=True)
        yield from compare(run, prefix + 'mouse_pan')
        yield from mouse_drag(run, prefix + 'mouse_zoom', n=30, dx=0, dy=4,
                              ctrl=True)
        yield from compare(run, prefix + 'mouse_zoom')


def main(table):
    import platform

    import gpu
    scene = build_scene(table)
    hs = scene.halcyon
    yield from wait(0.5)
    win, area, region, space, rv3d = find_view3d()
    RESULT['gpu'] = {}
    for name in ('backend_type_get', 'vendor_get', 'renderer_get',
                 'version_get', 'device_type_get'):
        fn = getattr(gpu.platform, name, None)
        try:
            RESULT['gpu'][name] = str(fn()) if fn else None
        except Exception as exc:                                # noqa: BLE001
            RESULT['gpu'][name] = f'raised {exc}'
    RESULT['blender'] = {'version': bpy.app.version_string,
                         'hash': bpy.app.build_hash.decode(),
                         'date': bpy.app.build_date.decode()}
    RESULT['machine'] = {'platform': platform.platform(),
                         'processor': platform.processor(),
                         'cores': os.cpu_count(),
                         'python': platform.python_version()}
    log(f"Blender {bpy.app.version_string} ({bpy.app.build_hash.decode()}, "
        f"{bpy.app.build_date.decode()}) on {RESULT['machine']}")
    log(f"gpu: {RESULT['gpu']}")
    if CASE['fullscreen']:
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.screen.screen_full_area(use_hide_panels=True)
        yield from wait(0.5)
        win, area, region, space, rv3d = find_view3d()
    space.overlay.show_overlays = False
    space.show_gizmo = False
    space.lens = 50.0
    set_pose(rv3d, 40.0, 64.0, float(CASE['dist']), (0.0, 0.0, 0.8),
             ortho=bool(CASE['ortho']))
    yield from wait(0.3)
    log(f'window {win.width}x{win.height} at ({win.x},{win.y}); 3D viewport '
        f'region {region.width}x{region.height} at ({region.x},{region.y}); '
        f'view {rv3d.view_perspective} lens {space.lens} clip '
        f'{space.clip_start:g}..{space.clip_end:g}')
    RESULT['region'] = [region.width, region.height]
    log(f'panel before Rendered: {panel_line(hs)!r}')
    if CASE['spy']:
        install_spy()

    # ---- Rendered, and come to rest
    t_r = now()
    space.shading.type = 'RENDERED'
    log('viewport shading -> RENDERED')
    vp = None
    t = now()
    while vp is None and now() - t < 60.0:
        yield 0.05
        vp = the_viewport()
        if vp is not None and vp.scene is None:
            vp = None
    if vp is None:
        log('no Viewport object appeared: the engine never drew')
        return
    run = Run(scene, win, area, region, space, rv3d, vp)
    yield from rest_report(run, 'rest0', t_r)
    log(f"trial, hardware G-buffer against the CPU's (t, share of pixels "
        f"naming another triangle, largest barycentric gap, orientation): "
        f"{SPY['ids_share']}")
    log(f"trial, replayed picture against the refine's (t, share over "
        f"0.03, largest, shape): {SPY['differ_share']}")
    log(f"arm: {SPY['arm']}")
    run.grab('rest0')
    run.flush_png()

    if 'baseline' in CASE['phases']:
        # what a redraw of this Blender window costs by itself, at rest
        t = now()
        n = 10
        with bpy.context.temp_override(window=win, area=area, region=region):
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=n)
        ms = (now() - t) * 1000.0 / n
        RESULT['window_redraw_ms'] = round(ms, 2)
        log(f'a redraw and swap of the whole window at rest: {ms:.1f} ms '
            f'(wm.redraw_timer DRAW_WIN_SWAP x{n})')
        yield from wait(0.3)

    yield from motions(run)

    for k, nxt in enumerate(CASE['then'] or ()):
        tag = str(nxt.get('tag', f'then{k}'))
        log(f'---- {tag}: {nxt}')
        t_c = now()
        if 'ortho' in nxt:
            CASE['ortho'] = bool(nxt['ortho'])
            run.pose()
        if nxt.get('preset'):
            setattr(hs, 'preset', nxt['preset'])
            bpy.ops.halcyon.apply_preset()
            apply_settings(hs, CASE['settings'])
        apply_settings(hs, nxt.get('settings'))
        for name in nxt.get('hide') or ():
            bpy.data.objects[name].hide_set(True)
        for name in nxt.get('show') or ():
            bpy.data.objects[name].hide_set(False)
        yield from wait(0.5)
        yield from rest_report(run, tag, t_c)
        if 'phases' in nxt:
            CASE['phases'] = list(nxt['phases'])
        yield from motions(run, prefix=tag + '_')

    RESULT['final'] = facts(vp, hs)
    log(f"final panel: {RESULT['final']['panel']!r}")
    log(f"final session: {RESULT['final']['session']}")
    RESULT['ok'] = True


def in_blender(argv):
    """Set one case up and hand it to a timer: the case runs between
    Blender's own redraws, a step a pass of its main loop."""
    global OUT
    import argparse
    import threading
    import traceback
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', default='s_720_ps1')
    ap.add_argument('--case-json', help='keys over the case, as JSON')
    ap.add_argument('--out', default=os.getcwd())
    ap.add_argument('--keep-arrays', action='store_true')
    args = ap.parse_args(argv)
    OUT = os.path.abspath(args.out)
    os.makedirs(OUT, exist_ok=True)
    KEEP_ARRAYS[0] = bool(args.keep_arrays)
    table = load_cases()
    CASE.update(case_of(table, args.case))
    if args.case_json:
        CASE.update(json.loads(args.case_json))
    RESULT['case'] = dict(CASE)
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:                                           # noqa: BLE001
        pass

    def watchdog():
        time.sleep(float(CASE['timeout']))
        print(f"[run] WATCHDOG: {CASE['timeout']} s passed, giving up",
              flush=True)
        try:
            RESULT['watchdog'] = True
            save_result()
        finally:
            os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    bpy.context.preferences.view.show_splash = False
    pkg = find_addon()
    log(f"Halcyon {A['version'].version_string()} as '{pkg}' from "
        f"{os.path.dirname(A['version'].__file__)}")
    try:
        # the version alone does not say which tree this is: the digest
        # of gpu/realtime.py does
        import hashlib
        with open(A['realtime'].__file__, 'rb') as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        RESULT['addon'] = {
            'version': A['version'].version_string(),
            'realtime_sha256': digest,
            'trial_by_surface_point': hasattr(A['realtime'], 'POINT_PX')}
        log(f"gpu/realtime.py sha256 {digest[:16]}; the trial compares "
            + ('surface points' if hasattr(A['realtime'], 'POINT_PX')
               else 'triangles and barycentrics'))
    except Exception:                                           # noqa: BLE001
        traceback.print_exc()
    gen = [None]

    def finish():
        save_result()
        log('finished; quitting Blender')
        try:
            bpy.ops.wm.quit_blender()
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()
            os._exit(0)
        return None

    def tick():
        try:
            if gen[0] is None:
                gen[0] = main(table)
            delay = next(gen[0])
            return 0.005 if delay is None else float(delay)
        except StopIteration:
            pass
        except Exception:                                       # noqa: BLE001
            log('the run raised:\n' + traceback.format_exc())
            RESULT['error'] = traceback.format_exc()
        return finish()

    bpy.app.timers.register(tick, first_interval=1.0)


if __name__ == '__main__':
    if bpy is not None:
        in_blender(sys.argv[sys.argv.index('--') + 1:]
                   if '--' in sys.argv else [])
    else:
        sys.exit(runner(sys.argv[1:]))
