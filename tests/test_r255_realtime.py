"""R255: the rendered viewport navigates in real time.

Until this round every viewport frame -- a draft under a moving camera
included -- was built the way an F12 is: the CPU's fill rules decide the
G-buffer, the arrays cross to the driver, the passes draw, the picture is
read back, the CPU looks at it. That is a fixed price per frame that no
resolution dial lowers, and a scene of any size paid it on every step of
an orbit. Each test below fails on the tree before this round:

    (A) the frame record          a refine records what it did at the device
                                  boundary, changes not one bit of its own
                                  picture, and puts every door back
    (B) the geometry door         the hardware G-buffer of a recorded frame
                                  is the CPU's, triangle for triangle
    (C) the replay                the recorded draw list under ANOTHER camera
                                  is the standard road's frame at that
                                  camera, over a matrix of looks
    (D) refusals, by name         a frame the hardware cannot redraw says
                                  which feature, and the switch, the device
                                  and the debug toggle each say their own
    (E) the trial                 an upside-down driver is calibrated, a
                                  wrong one ends the road for the session, a
                                  structure that replays wrong is remembered
    (F) the audit                 the kit is checked against the refines
                                  that follow its motion
    (G) the viewport              a moving view is a main-thread slice, not
                                  a draft; the refine at rest is unchanged;
                                  an edit, a border, a busy driver, a slow
                                  machine each fall back to the standard road
    (H) lifetime                  nothing the screen may show is destroyed
                                  by a readback's clock
    (I) the loop                  the redraw poll's pace, the black guard's
                                  eyes and the parked frame's scrub
    (J) per-object bounds         one sort instead of a scan per object,
                                  the same bits, keyed on content
    (K) the switch                Real-Time Navigation is a setting like
                                  every other
    (M) a moving camera           is no export: Lock Camera to View stops
                                  re-reading every mesh on every step
    (L) the shaders               the vertex stage is core/raster's
                                  projection, statement for statement
    (N) verdicts                  a cel field, a frame that cannot be
                                  prepared, a frame the hardware draws
                                  differently, an empty view, a heavy
                                  scene: each is a verdict on what it is
                                  about, and only the driver's own failure
                                  ends the road for the session
    (O) the CPU road              every economy of the fixed per-frame
                                  cost is the statement it replaces, bit
                                  for bit, switch by switch
    (S) the review                what independent reviewers of the round
                                  showed with a script, each turned into
                                  the check that would have caught it

    python -m halcyon.tests.test_r255_realtime
"""
import copy
import dataclasses
import hashlib
import itertools
import os
import re
import sys
import threading
import time
import traceback
import types

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import scenebuild as SB
from .scenebuild import demo_scene, look_at_matrix
from .. import preview as PV
from ..core import post
from ..core import raster
from ..core import render as R
from ..core.scene import Camera, Material, ObjectInfo
from ..core.settings import RenderSettings
from ..gpu import device
from ..gpu import frame as FR
from ..gpu import marshal
from ..gpu import realtime as RTM
from ..shaders.compiler import try_compile

FAILS = []
NS = types.SimpleNamespace
#: the slow-frame valve measures WALL time, and the suite's "hardware" is
#: a GLSL interpreter in NumPy: a motion frame on it takes whatever the
#: machine running the suite gives it. The valve's own test sets the
#: limit it needs; everything else runs with the valve out of reach
SLOW_FRAME_MS_REAL = RTM.SLOW_FRAME_MS
#: R255 (review): so do the two CPU budgets of arming (25 ms of
#: preparation a frame, 600 ms for the corner light's measure). They are
#: wall time too, and on a runner that gives the suite a quarter of a
#: core the vertex-rate look stopped arming for a reason that is not the
#: code's. main() lifts them; the tests that are ABOUT a budget set it
STEP_BUDGET_MS_REAL = RTM.STEP_BUDGET_MS
SETTLE_BUDGET_MS_REAL = RTM.SETTLE_BUDGET_MS
#: a camera on the other side of the scene from CAM_A, and one a quarter
#: turn round: what follows the camera must be made again for these
CAM_FAR = (-5.2, 6.4, 3.6)
CAM_SIDE = (6.4, 5.2, 3.6)
W, H = 80, 60
CAM_A = (5.2, -6.4, 3.6)
CAM_B = (4.1, -7.0, 3.0)
CAM_C = (3.0, -7.4, 2.6)
AIM = (0.0, -0.2, 0.9)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ helpers


def _settings(**kw):
    st = RenderSettings()
    for k, v in kw.items():
        if not hasattr(st, k):
            raise AttributeError(f'no setting called {k}')
        setattr(st, k, v)
    st.threads = 1
    st.render_device = 'GPU'
    st.preview_scale = 1
    return st


def _scene(st):
    sc = demo_scene(st)
    PV.shape_settings(st, W, H)
    st.resolution_x, st.resolution_y = W, H
    return sc


def _frame(sc, st, pos, record=False, border=None, aim=None,
           meanwhile=None):
    """One viewport refine by the standard road, the way the worker runs
    it: (picture, record or None, (frame facts, chain facts)).
    `meanwhile` runs between the render and its post chain (something
    another thread does while this frame is on its way)."""
    sc.camera.matrix_world = look_at_matrix(pos, AIM if aim is None else aim)
    s2 = st.copy()
    s2._viewport = True
    s2._keep_gpu_frame = True
    if border is not None:
        s2.use_border = True
        (s2.border_min_x, s2.border_min_y,
         s2.border_max_x, s2.border_max_y) = border
    post.LAST_CHAIN.clear()
    rec = device.record_begin() if record else None
    facts = None
    try:
        img = R.render(sc, s2)
        if meanwhile is not None:
            meanwhile()
        out = post.process(img, s2, frame=0, target_size=(W, H))
        facts = (dict(FR.LAST), dict(post.LAST_CHAIN))
    finally:
        if record:
            device.record_end()
        FR.release(s2)
    return out, rec, facts


def _lighter(sc, keep):
    """A copy of the scene with only the triangles `keep`: fewer
    triangles, every material still in it (the frame's structure does
    not change)."""
    out = copy.copy(sc)
    m = copy.copy(sc.mesh)
    for name in ('tris', 'mat_index', 'obj_index', 'face_normals', 'smooth',
                 'ink_tri_mask'):
        v = getattr(m, name, None)
        if v is not None:
            setattr(m, name, np.ascontiguousarray(np.asarray(v)[keep]))
    out.mesh = m
    return out


def _cam_copy(sc, pos):
    cam = copy.copy(sc.camera)
    cam.matrix_world = look_at_matrix(pos, AIM)
    return cam


def _armed(sc, st, pos=CAM_A):
    """(kit, why, out target, refine picture) for a recorded refine."""
    ref, rec, facts = _frame(sc, st, pos, record=True)
    out = device.Target(W, H)
    kit, why = RTM.arm(rec, facts[0], facts[1], out)
    return kit, why, out, ref


def _pump():
    """The test IS the main loop: run the fake bpy's timers once (the
    marshal's pump among them), when there is a bpy to have timers."""
    try:
        import bpy
        bpy.app.timers.pump()
    except Exception:                                           # noqa: BLE001
        pass


def _wait(vp, limit=600.0):
    t0 = time.monotonic()
    while True:
        with vp.lock:
            if not vp.busy:
                return True
        _pump()
        time.sleep(0.001)
        if time.monotonic() - t0 > limit:
            return False


class _Eng:
    def __init__(self):
        self.n = 0

    def tag_redraw(self):
        self.n += 1


class _VP(PV.Viewport):
    """The viewport with its two bpy halves captured: the suite runs the
    slice itself, exactly where Blender's timer would."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.slices = []
        self.rechecks = 0

    def _schedule_rt(self, engine):
        self.slices.append(engine)
        return True

    def _schedule_recheck(self, engine, delay):
        self.rechecks += 1
        return True


def _vcam(sc, pos, aim=None):
    """A camera as the viewport hands it over: the view's own matrices."""
    c = copy.copy(sc.camera)
    c.matrix_world = look_at_matrix(pos, AIM if aim is None else aim)
    view, proj, _v, _e = R.camera_matrices(c, W, H)
    return Camera(matrix_world=np.linalg.inv(view).astype(np.float32),
                  projection=proj.astype(np.float32), type='PERSP')


def _session(cls=_VP, **kw):
    """A viewport that drew a draft and came to rest on CAM_A:
    (vp, engine, scene, settings, clock)."""
    st = _settings(**kw)
    sc = _scene(st)
    now = [100.0]
    vp = cls(clock=lambda: now[0])
    eng = _Eng()
    vp.set_scene(sc, st)
    vp.want(_vcam(sc, CAM_A), W, H)
    vp.kick(eng)
    _wait(vp)
    now[0] += 1.0
    vp.kick(eng)
    _wait(vp)
    return vp, eng, sc, st, now


def _move(vp, eng, sc, pos):
    """The view changes while moving: (kick's answer)."""
    vp.want(_vcam(sc, pos), W, H)
    return vp.kick(eng)


# ------------------------------------------------------- (A) the frame record


def test_a1_a_recorded_refine_is_the_same_refine():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        doors = {n: getattr(device, n) for n in device.RECORD_NAMES}
        plain, _r, _f = _frame(sc, st, CAM_A)
        d0 = dev.calls['draws']
        got, rec, facts = _frame(sc, st, CAM_A, record=True)
        check('a recorded refine is the unrecorded one, bit for bit',
              np.array_equal(plain, got))
        check('the record is closed and every door is the one it was',
              not device.recording()
              and all(getattr(device, n) == doors[n]
                      for n in device.RECORD_NAMES))
        check('the record holds the draws and the readbacks, in order',
              rec is not None
              and sum(1 for e in rec.events if e[0] == 'draw') > 0
              and sum(1 for e in rec.events if e[0] == 'read') > 0,
              f'{len(rec.events)} events')
        check('... the shading plan, the camera raster and the G-buffer',
              'shade' in rec.meta and 'raster' in rec.meta
              and any(k == 'ids' for _t, k, _p in rec.notes.values()),
              str(sorted(rec.meta)))
        check('the facts of the frame say it stayed on the driver',
              facts[1].get('resident') and not facts[0].get('left_gpu'),
              str(facts[0])[:80])
        check('the unrecorded frame drew too', d0 > 0)
        # one record at a time
        first = device.record_begin()
        try:
            check('a second record does not open over the first',
                  first is not None and device.record_begin() is None)
        finally:
            device.record_end()
        check('record_end with nothing open is nothing',
              device.record_end() is None and not device.recording())


def test_a2_a_recorded_refine_draws_every_planned_pass():
    """The next camera may look at any material: a recorded frame draws
    the pass of every one, on screen or not -- and the picture does not
    change by it."""
    st = _settings()
    sc = _scene(st)
    away = (-3.0, 0.2, 2.4)
    with fakedevice.installed() as dev:
        sc.camera.matrix_world = look_at_matrix(away, (-9.0, 0.2, -1.0))
        s2 = st.copy()
        s2._viewport = True
        s2._keep_gpu_frame = True
        d0 = dev.calls['draws']
        plain = R.render(sc, s2)
        FR.release(s2)
        plain_draws = dev.calls['draws'] - d0
        s3 = st.copy()
        s3._viewport = True
        s3._keep_gpu_frame = True
        rec = device.record_begin()
        try:
            got = R.render(sc, s3)
        finally:
            device.record_end()
            FR.release(s3)
        passes = rec.meta['shade']['passes']
        names = [rec.name_of(e[1]) for e in rec.events if e[0] == 'draw']
        mats = [n for n in names if n.startswith('HAL_MAT_')]
        check('the view looks away from at least one material',
              0 < plain_draws < len(names),
              f'{plain_draws} draws unrecorded, {len(names)} recorded')
        check('every planned pass is in the record, once',
              len(mats) == len(passes) == len(sc.materials)
              and len(set(mats)) == len(mats), f'{mats}')
        check('... and only those were added',
              len(names) - plain_draws == len(passes) - (plain_draws - 1),
              f'{names}')
        check('and the picture is the unrecorded one',
              np.array_equal(plain, got))


# ------------------------------------------------------ (B) the geometry door


def test_b1_the_hardware_gbuffer_is_the_cpus():
    st = _settings(backface_cull=True)
    sc = _scene(st)
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        if not check('the default frame builds a kit', kit is not None,
                     str(why)):
            return
        out = device.Target(W, H)
        cpu = kit.cpu_ids
        check('the refine kept its G-buffer for the trial',
              cpu is not None and cpu.shape == (H, W, 4))
        check('calibration agrees at the first candidate',
              RTM._calibrate(kit, out) is None
              and RTM._session()['flip'] == (False, 1.0),
              str(RTM._session()['flip']))
        ok, info = kit.draw(None, out, read_ids=True)
        share, gap = RTM._ids_share(info['ids'], cpu) if ok else (1.0, 1.0)
        check('triangle for triangle, barycentric for barycentric',
              ok and share == 0.0 and gap <= 1e-6,
              f'share {share}, gap {gap}')
        check('one batch, three vertices a triangle, culled as the frame is',
              dev.mesh['batches'] == 1
              and dev.mesh['draws'][-1] == (
                  'HAL_RT_IDS', int(sc.mesh.tris.shape[0]), 'BACK'),
              str(dev.mesh['draws'][-1]))
        check('the batch is held, not rebuilt per frame',
              kit.draw(None, out)[0] and dev.mesh['batches'] == 1)
        kit.release()


# ------------------------------------------------------------- (C) the replay

MATRIX = [
    ('the default look', {}),
    ('vertex-rate shading', {'shading_rate': 'VERTEX'}),
    ('face-rate shading', {'shading_rate': 'FACE'}),
    ("painter's algorithm", {'depth_sort': 'PAINTERS'}),
    ('affine texturing', {'tex_perspective': False}),
    ('backface culling', {'backface_cull': True}),
    ('fog', {'fog': True}),
    ('vertex snap', {'vertex_snap': True, 'vertex_snap_grid': 2.0}),
    ('the Direct3D pixel centre', {'pixel_center': 'INTEGER_D3D'}),
    ('whole-pixel vertices', {'subpixel_precision': 'INTEGER'}),
    ('a 16-bit z-buffer', {'depth_precision': 16}),
    ('ordered dither at 15 bits', {'dither': 'BAYER4', 'color_depth': '15'}),
    ('a CRT', {'crt': True, 'crt_scanlines': 0.5}),
    ('composite video', {'composite': True}),
]


def _wire_in_pixels(sc):
    """The Box in a material with a Wireframe node in Pixel Size: the
    one thing in the suite that binds the vertex screen table."""
    from . import featurematrix as FM
    g = FM._sc_wireframe_node(_settings()).materials[1].graph
    g['nodes']['wire']['props']['use_pixel_size'] = True
    g['nodes']['wire']['inputs'][0]['default'] = 2.0
    sc.materials[2].graph = g


MATRIX.append(('a Wireframe node in pixels', {}, _wire_in_pixels))


def test_c1_the_replay_is_the_standard_road_at_another_camera():
    for row in MATRIX:
        label, kw = row[:2]
        try:
            st = _settings(**kw)
            sc = _scene(st)
            if len(row) > 2:
                row[2](sc)
            with fakedevice.installed():
                kit, why, out, ref_a = _armed(sc, st)
                if not check(f'{label}: the refine arms a kit',
                             kit is not None, str(why)):
                    continue
                ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
                got = device.read_target(out) if ok else None
                ref_b, _r, _f = _frame(sc, st, CAM_B)
                same = ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3])
                diff = '' if same or not ok else '%d px differ' % int(
                    (np.abs(got[:, :, :3] - ref_b[:, :, :3]).max(axis=2)
                     > 0).sum())
                check(f'{label}: the moving frame is the frame at rest there',
                      same, diff if ok else str(info)[:200])
                check(f'{label}: ... a different picture from the refine',
                      float(np.abs(ref_a[:, :, :3] - ref_b[:, :, :3]).max())
                      > 0.03)
                check(f'{label}: ... opaque', ok and bool(
                    (got[:, :, 3] == 1.0).all()))
                # R255 (review): ... and from the OTHER SIDE of the
                # scene. CAM_B is 1.3 units from CAM_A, on the same side:
                # with the Painter's order, the vertex screen table or a
                # corner light frozen at the refine's camera, every
                # check above still passed
                ok, info = kit.draw(_cam_copy(sc, CAM_FAR), out)
                got = device.read_target(out) if ok else None
                ref_f, _r, _f = _frame(sc, st, CAM_FAR)
                same = ok and np.array_equal(got[:, :, :3], ref_f[:, :, :3])
                diff = '' if same or not ok else '%d px differ' % int(
                    (np.abs(got[:, :, :3] - ref_f[:, :, :3]).max(axis=2)
                     > 0).sum())
                check(f'{label}: from the far side of the scene too', same,
                      diff if ok else str(info)[:200])
                kit.release()
        except Exception:                                       # noqa: BLE001
            check(f'{label}: runs', False, traceback.format_exc())


def test_c2_a_motion_frame_reads_one_pixel():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        kit, why, out, _ref = _armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        seen = []
        real = device.draw_many

        def spy(draws, read=None, read_region=None):
            seen.append((len(draws), read, read_region))
            return real(draws, read=read, read_region=read_region)

        device.draw_many = spy
        try:
            r0, u0 = dev.calls['reads'], dev.calls['upload']
            ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
        finally:
            device.draw_many = real
        check('a motion frame is ONE submission', ok and len(seen) == 1,
              str([(n, rr) for n, _t, rr in seen]))
        check('... ending in the one-pixel read that proves it executed',
              ok and seen[0][1] is out and seen[0][2] == RTM.SYNC_RECT
              and dev.calls['reads'] - r0 == 1)
        check('... of every recorded pass and the present pass',
              ok and seen[0][0] == len(kit.steps) + 1,
              f'{seen[0][0] if seen else 0} draws, {len(kit.steps)} steps')
        check('the frame says what it cost',
              ok and info['prep_ms'] >= 0.0 and info['gpu_ms'] > 0.0
              and RTM.LAST['frames'] >= 1)
        note(f'a default motion frame uploads {dev.calls["upload"] - u0} '
             'per-frame textures')
        kit.release()


def test_c3_glow_is_left_out_of_motion_and_said():
    st = _settings(glow=True)
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check('a frame with glow arms', kit is not None, str(why)):
            return
        check('glow is named as left out of moving frames',
              kit.skipped == ('glow',) and RTM.LAST['skipped'] == ('glow',),
              str(kit.skipped))
        check('the panel line says so',
              'leave out glow' in RTM.status(st), RTM.status(st))
        ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
        got = device.read_target(out) if ok else None
        st2 = _settings()
        sc2 = _scene(st2)
        ref, _r, _f = _frame(sc2, st2, CAM_B)
        check('the moving frame is the frame without glow',
              ok and np.array_equal(got[:, :, :3], ref[:, :, :3]))
        kit.release()
    # R255 (review): a glare stage BEHIND another one. Only the first
    # forces the picture down, and only that one used to be named
    st = _settings(glow=True, star_filter=True, lens_flare=True)
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if check('glow, the star filter and a lens flare together arm',
                 kit is not None, str(why)):
            check('... and every one of the three is named as left out',
                  kit.skipped == ('glow', 'star filter', 'lens flare')
                  and 'leave out glow, star filter, lens flare'
                  in RTM.status(st), str(kit.skipped))
            kit.release()


# ---------------------------------------------------- (D) refusals, by name


def _refusal(label, expect, prep=None, border=None, textured=False, **kw):
    try:
        st = _settings(**kw)
        if textured:
            sc = demo_scene(st, with_texture=True)
            PV.shape_settings(st, W, H)
            st.resolution_x, st.resolution_y = W, H
        else:
            sc = _scene(st)
        if prep is not None:
            prep(sc, st)
        with fakedevice.installed() as dev:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True,
                                      border=border)
            out = device.Target(W, H)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            check(f'{label}: refused, by name',
                  kit is None and expect in str(why), str(why)[:140])
            check(f'{label}: the panel says it',
                  RTM.LAST['status'] == 'refused'
                  and RTM.status(st).startswith(
                      'this frame navigates on drafts (')
                  and expect in RTM.status(st), RTM.status(st)[:140])
            check(f'{label}: no geometry was sent to the driver',
                  dev.mesh['draws'] == [] and dev.mesh['batches'] == 0)
            check(f'{label}: the road itself stays open',
                  RTM._session()['dead'] is None and RTM.enabled(st))
            if kit is not None:
                kit.release()
    except Exception:                                           # noqa: BLE001
        check(f'{label}: runs', False, traceback.format_exc())


def _bi_wax(sss):
    """A BI material node on the ball, with or without its Subsurface
    Scattering panel."""
    def skp(name, kind, default, ident, link=None):
        return {'name': name, 'identifier': ident, 'type': kind,
                'default': default, 'link': link}

    props = {'diff_shader': 'LAMBERT', 'spec_shader': 'COOKTORR',
             'shadeless': False}
    if sss:
        props.update(sss_enable=True, sss_scale=0.5,
                     sss_radius=[0.4, 0.2, 0.1], sss_color=[0.9, 0.5, 0.3],
                     sss_ior=1.3, sss_error=0.05, sss_colfac=1.0,
                     sss_texfac=0.0, sss_front=1.0, sss_back=1.0)
    graph = {'output': 'out', 'nodes': {
        'bi': {'id': 'bi', 'bl_idname': 'HALCYON_BIMaterialNode',
               'props': props,
               'inputs': [
                   skp('Color', 'RGBA', [0.8, 0.3, 0.2, 1], 'Diffuse Color'),
                   skp('Intensity', 'VALUE', 0.8, 'Diffuse Level'),
                   skp('Spec', 'VALUE', 0.4, 'Specular Level'),
                   skp('Hardness', 'VALUE', 50.0, 'Glossiness'),
                   skp('Alpha', 'VALUE', 1.0, 'Opacity')],
               'outputs': [{'name': 'Surface', 'type': 'SHADER'}]},
        'out': {'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial',
                'props': {},
                'inputs': [skp('Surface', 'SHADER', None, 'Surface',
                               ['bi', 0])],
                'outputs': []}}}
    return Material(name='Wax', index=1, graph=graph)


def test_d1_frames_the_hardware_cannot_redraw_say_why():
    def glass(sc, _st):
        sc.materials[1].opacity = 0.5

    def wax(sc, _st):
        sc.materials[1] = _bi_wax(sss=True)

    _refusal('a see-through material', 'see-through surfaces', prep=glass)
    # R255 (review): the scatter tree is the resting camera's, and the
    # CPU clips at an epsilon the hardware's near plane does not have
    _refusal('BI subsurface scattering', "subsurface scattering on 'Wax'",
             prep=wax)
    _refusal('a raised near-clip margin', 'near-clip margin',
             clip_near_epsilon=0.25)
    # ... and only a raised one: Blender hands the default back in single
    # precision (9.99999975e-06), which an equality test would refuse
    st = _settings(clip_near_epsilon=float(np.float32(1e-5)))
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, _out, _ref = _armed(sc, st)
        check('the default margin, as Blender stores it, arms',
              kit is not None, str(why))
        if kit is not None:
            kit.release()
    _refusal('a transparent film', 'a transparent film',
             film_transparent=True)
    _refusal('Near Clip: Reject', 'Near Clip: Reject',
             near_clip_mode='REJECT')
    _refusal('a console depth encoding', 'depth encoding',
             depth_encoding='N64_FLOAT18')
    _refusal('a render region', 'a render region',
             border=(0.25, 0.25, 0.75, 0.75))
    # a stage that runs on the CPU and shapes the look: an error
    # diffusion dither sends the display transform there, and the
    # chain's own name for that stage is the reason
    _refusal('an error diffusion dither', 'FLOYD error-diffusion dither',
             color_depth='8', dither='FLOYD')
    # R255 (review): ... and the same dither BEHIND a glow. The glow
    # brings the picture down, so the dither forced no readback and was
    # on no list: the kit armed and its moving frames had no display
    # transform at all
    _refusal('an error diffusion dither behind a glow',
             'FLOYD error-diffusion dither', color_depth='8',
             dither='FLOYD', glow=True)
    # ... and an outline is refused in the feature's name, not a
    # sampler's ("INK_SEEDS's hal_ink_depth is uploaded ...")
    _refusal('an ink outline', 'an ink outline', outline=True)
    # (second review) ... and a GPU stage the DRIVER refuses, directly
    # behind a glare stage with no GPU stage between them to bring the
    # picture back up: the chain's third way of meeting a CPU stage
    # (core/post._gpu). Unlisted, Glow in front of a refused film grain
    # armed a kit whose moving frames had no film stage at all
    st = _settings(glow=True, film_grain=0.6)
    sc = _scene(st)
    with fakedevice.installed():
        real_stage = device.compile_stage

        def no_grain(name, fragment, vertex=None):
            if str(name) == 'GRAIN':
                return None, 'GRAIN: 0(12) : error C1008: undefined variable'
            return real_stage(name, fragment, vertex)

        device.compile_stage = no_grain
        try:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            out = device.Target(W, H)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            device.compile_stage = real_stage
        listed = [str(n) for n, _w in (facts[1].get('cpu') or ())]
        check('a film stage the driver refuses behind a glow: both are on '
              'the chain\'s list of CPU stages, in order',
              listed == ['glow', 'film'], str(listed))
        check('... and the frame is refused in the film stage\'s name',
              kit is None and "'film'" in str(why), str(why)[:140])
        if kit is not None:
            kit.release()
    # R255 (review): the rest of what the documents name, each by the
    # words the panel shows. (The reading that found two names on the
    # list that keep no viewport frame on drafts -- supersampling, which
    # the viewport never does, and a plain NTSC composite, which the
    # driver runs -- found them because this table held eight rows)

    def far_backdrop(sc, _st):
        # an eye-space distance in scene units, behind the whole scene
        sc.world.backdrop_depth = np.full((H, W), 50.0, np.float32)

    for label, expect, kw in (
            ('Screen Door transparency', 'Screen Door transparency',
             dict(transparency='STIPPLE')),
            ('fog coloured from the backdrop',
             'fog coloured from the backdrop',
             dict(fog=True, fog_color_source='BACKDROP')),
            ('the Overdraw pass', 'the Overdraw pass',
             dict(debug_pass='OVERDRAW')),
            ("the ordering table's size limit",
             "the ordering table's polygon size limit",
             dict(depth_sort='PAINTERS', painters_key='ORDERING_TABLE')),
            ('jittered samples', 'jittered sample positions',
             dict(aa_sample_pattern='JITTER')),
            ('N64 coverage', 'N64 coverage anti-aliasing',
             dict(n64_coverage_aa=True)),
            ('affine subdivision', 'affine subdivision',
             dict(tex_perspective=False, tex_affine_subdiv=8)),
            ('a wireframe', 'wireframe', dict(render_wire=True)),
            ('REYES', 'the REYES sample field',
             dict(shading_rate_area=1.0)),
            ('interlace', "'interlace' runs on the CPU",
             dict(interlace='ODD')),
            ('JPEG', "'jpeg' runs on the CPU", dict(jpeg_artifacts=True)),
            ('lens distortion', "'lens distortion' runs on the CPU",
             dict(lens_distortion=0.2)),
            # (second review: one stage, two dials -- Chromatic
            # Aberration alone was refused as 'lens distortion')
            ('chromatic aberration', "'chromatic aberration' runs on the "
             "CPU", dict(chromatic_aberration=0.5)),
            ('both lens dials', "'lens distortion and chromatic "
             "aberration' runs on the CPU",
             dict(lens_distortion=0.2, chromatic_aberration=0.5)),
            ('a composite signal with dot crawl', "'ntsc'",
             dict(composite=True, composite_dot_crawl=0.5))):
        _refusal(label, expect, **kw)
    _refusal('the backdrop depth clear', 'the backdrop depth clear',
             prep=far_backdrop)
    # the stage toggle: nobody refused, and it is not an empty view
    _refusal('GPU Shading switched off', 'GPU Shading is switched off',
             gpu_shading=False)
    _refusal('texture filtering by the CPU footprint',
             'texture filtering by the CPU footprint field', textured=True,
             tex_filter='TRILINEAR', tex_mipmap=True)
    # ... and the two that were named and are no refusal
    for label, kw in (('a plain composite signal', dict(composite=True)),
                      ('an ordered dither at 15 bit',
                       dict(dither='BAYER4', color_depth='15'))):
        st = _settings(**kw)
        sc = _scene(st)
        with fakedevice.installed():
            kit, why, _out, _ref = _armed(sc, st)
            check(f'{label}: arms', kit is not None, str(why)[:140])
            if kit is not None:
                kit.release()
    st = _settings(aa_mode='SUPERSAMPLE', aa_samples=4)
    sc = _scene(st)
    check('the viewport never supersamples: the setting is shaped away '
          'before a frame is asked',
          str(st.aa_mode) == 'NONE' and int(st.aa_samples) == 1,
          f'{st.aa_mode} x {st.aa_samples}')


def test_d3_a_locked_adaptive_palette_is_built_once_then_arms():
    """An 8-bit adaptive palette under Lock Palette (the default) is
    built from the first frame that asks, on the CPU, once -- that frame
    left the GPU and says so in the chain's own words. Every frame after
    it snaps on the device, and arms. (Asked in suite order this used to
    depend on whether an earlier test had built the palette already.)"""
    from ..core import palette as PA
    PA.clear_caches()
    st = _settings(color_depth='8')
    sc = _scene(st)
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('the frame that builds the palette takes the standard road, '
              'and says it is once',
              kit is None and "'palette'" in str(why)
              and 'built from this frame once' in str(why), str(why)[:140])
        check('... nothing was sent to the geometry door for it',
              dev.mesh['draws'] == [] and dev.mesh['batches'] == 0)
        check('... and nothing is remembered against the frame',
              RTM._session()['dead'] is None
              and not RTM._session()['refused'], str(RTM._session()))
        ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('the next refine finds the palette locked, and arms',
              kit is not None and why is None, str(why)[:140])
        if kit is not None:
            ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
            got = device.read_target(out)
            std, _r, _f = _frame(sc, st, CAM_B)
            # (review: to the bit, as test_c1 has it. The driver trial's
            # 2 % allowance let a replay drawn from the refine's own eye
            # through: 18 pixels up to 0.52 apart)
            same = ok and np.array_equal(got[:, :, :3], std[:, :, :3])
            check('its moving frame is the standard road\'s at that camera, '
                  'on the locked palette', same, '' if same else
                  f'{RTM._differ_share(got, std) * 100.0:.2f}% of pixels '
                  'differ')
            kit.release()


def test_d2_the_switches_each_say_their_own():
    st = _settings()
    check('the switch is on by default', RenderSettings().viewport_realtime
          is True)
    RTM.LAST.update(status='off', why='', frames=0, skipped=())
    with fakedevice.installed():
        check('Device GPU, everything on: enabled', RTM.enabled(st))
        check('... and the panel says it is waiting for a frame at rest',
              RTM.status(st).startswith('ready'), RTM.status(st))
        off = st.copy()
        off.viewport_realtime = False
        check('Real-Time Navigation off: not enabled, "off"',
              not RTM.enabled(off) and RTM.status(off) == 'off')
        cpu = st.copy()
        cpu.render_device = 'CPU'
        check('Device CPU: not enabled, and the panel names the device',
              not RTM.enabled(cpu)
              and RTM.status(cpu) == 'needs Device set to GPU')
        dbg = st.copy()
        dbg.viewport_gpu = False
        check('Viewport GPU off: not enabled, and the panel names it',
              not RTM.enabled(dbg) and 'Viewport GPU' in RTM.status(dbg))
        RTM._session()['dead'] = 'the driver refused the geometry pass (x)'
        check('a dead road is off for the session, with its reason',
              not RTM.enabled(st)
              and RTM.status(st).startswith('off for this session (the '
                                            'driver refused'))


# -------------------------------------------------------------- (E) the trial


def test_e1_an_upside_down_driver_is_calibrated():
    st = _settings(backface_cull=True)
    sc = _scene(st)
    with fakedevice.installed() as dev:
        dev.mesh_quirk = lambda pix: pix[::-1]
        kit, why, out, _ref = _armed(sc, st)
        if not check('a driver whose raster is upside down still arms',
                     kit is not None, str(why)):
            return
        check('... under the flipped winding the session remembers',
              RTM._session()['flip'] == (True, -1.0),
              str(RTM._session()['flip']))
        ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
        got = device.read_target(out) if ok else None
        ref, _r, _f = _frame(sc, st, CAM_B)
        check('and its moving frames are the right way up, culled right',
              ok and np.array_equal(got[:, :, :3], ref[:, :, :3]))
        n = len(dev.mesh['draws'])
        kit2, why2, _o2, _r2 = _armed(sc, st, CAM_B)
        check('the next kit of the session does not calibrate again',
              kit2 is not None and len(dev.mesh['draws']) == n, str(why2))
        kit.release()
        if kit2 is not None:
            kit2.release()


def test_e2_a_driver_that_draws_wrong_ends_the_road_for_the_session():
    """One frame the hardware draws differently is that FRAME's verdict
    (a dense mesh at a small size is the fill rule's worst case, and the
    scene after it deserves its own try); the same answer from every
    frame, while nothing has ever agreed, is the driver's."""
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        dev.mesh_quirk = lambda pix: np.roll(pix, 9, axis=1)
        kit, why, _out, _ref = _armed(sc, st)
        check('a G-buffer that is not the CPU\'s arms nothing',
              kit is None and 'hardware G-buffer differs' in str(why),
              str(why))
        check('all four orientations were tried first',
              len(dev.mesh['draws']) == 4, str(len(dev.mesh['draws'])))
        sess = RTM._session()
        check('the first such frame is its own verdict: the road stays open',
              RTM.enabled(st) and sess['dead'] is None
              and sess['misses'] == 1 and sess['flip'] is None
              and len(sess['refused']) == 1
              and RTM.status(st).startswith('this frame navigates on drafts'),
              RTM.status(st)[:120])
        n = len(dev.mesh['draws'])
        kit2, why2, _o2, _r2 = _armed(sc, st)
        check('the same structure is refused from memory, with no draw',
              kit2 is None and len(dev.mesh['draws']) == n and why2 == why
              and sess['misses'] == 1)
        st_b = _settings(backface_cull=True)
        kit3, why3, _o3, _r3 = _armed(_scene(st_b), st_b)
        check('a second structure is tried, and differs too',
              kit3 is None and len(dev.mesh['draws']) == n + 4
              and sess['misses'] == 2 and RTM.enabled(st), str(why3))
        check('the session has %d such tries in it' % RTM.CALIBRATION_MISSES,
              RTM.CALIBRATION_MISSES == 3)
        st_c = _settings(tex_perspective=False)
        kit4, why4, _o4, _r4 = _armed(_scene(st_c), st_c)
        check('the third is the driver\'s verdict: off for the session',
              kit4 is None and not RTM.enabled(st)
              and 'on none of 3 different frames' in str(sess['dead'])
              and 'hardware G-buffer differs' in str(sess['dead'])
              and RTM.status(st).startswith('off for this session ('),
              RTM.status(st)[:160])
        n = len(dev.mesh['draws'])
        kit5, why5, _o5, _r5 = _armed(sc, st)
        check('and nothing is tried again', kit5 is None
              and len(dev.mesh['draws']) == n and why5 == sess['dead'])
    # ---- an orientation that agreed once is not un-learned by one frame
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        kit, why, _out, _ref = _armed(sc, st)
        if check('a right driver arms', kit is not None, str(why)):
            flip = RTM._session()['flip']
            kit.release()
            dev.mesh_quirk = lambda pix: np.roll(pix, 9, axis=1)
            st_b = _settings(backface_cull=True)
            kit2, why2, _o2, _r2 = _armed(_scene(st_b), st_b)
            sess = RTM._session()
            check('a later frame that differs is refused for itself',
                  kit2 is None and 'hardware G-buffer differs' in str(why2)
                  and len(sess['refused']) == 1, str(why2))
            check('... the session keeps the orientation it proved',
                  sess['flip'] == flip and sess['misses'] == 0
                  and sess['dead'] is None and RTM.enabled(st))
            dev.mesh_quirk = None
            kit3, why3, _o3, _r3 = _armed(sc, st, CAM_B)
            check('... and what it trusted still arms', kit3 is not None,
                  str(why3))
            if kit3 is not None:
                kit3.release()
    # ---- the geometry pass itself failing IS the session's verdict
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        dev.mesh_refuse = 'no vertex stage today'
        kit, why, _out, _ref = _armed(sc, st)
        check('a driver that refuses the vertex stage: off, by its words',
              kit is None and 'no vertex stage today' in str(why)
              and not RTM.enabled(st), str(why))
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        def lost(_pix):
            raise RuntimeError('the context was lost')

        dev.mesh_quirk = lost
        kit, why, _out, _ref = _armed(sc, st)
        check('a geometry pass that raises on the driver: off for the '
              'session, by its words',
              kit is None and 'the geometry pass failed' in str(why)
              and 'the context was lost' in str(why)
              and not RTM.enabled(st)
              and RTM._session()['dead'] == why, str(why))
    with fakedevice.installed():
        check('a new driver world starts with a clean slate',
              RTM.enabled(_settings()) and RTM._session()['misses'] == 0)


def test_e3_a_structure_that_replays_wrong_is_remembered():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        if not check('builds', kit is not None, str(why)):
            return
        out = device.Target(W, H)
        at, mid, final = kit.check
        check('the trial has the shading readback AND the final picture',
              mid is not None and final is not None)
        kit.check = (at, np.asarray(mid) + 0.5, final)
        sig = kit.sig
        why = RTM.trial(kit, out)
        check('shading that differs from the refine fails the trial',
              why is not None and 'replayed shading differs' in why, str(why))
        check('... for this frame structure only',
              RTM._session()['refused'].get(sig) == why
              and RTM._session()['dead'] is None and RTM.enabled(st))
        kit.release()
        n = len(dev.mesh['draws'])
        kit2, why2, _o, _r = _armed(sc, st)
        check('the same structure is refused from memory, with no draw',
              kit2 is None and why2 == why and len(dev.mesh['draws']) == n)
        st3 = _settings(backface_cull=True)
        sc3 = _scene(st3)
        kit3, why3, _o3, _r3 = _armed(sc3, st3)
        check('another structure still arms', kit3 is not None, str(why3))
        if kit3 is not None:
            kit3.release()
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        out = device.Target(W, H)
        at, mid, final = kit.check
        kit.check = (at, mid, np.asarray(final) + 0.5)
        why = RTM.trial(kit, out)
        check('a post chain that differs fails it too',
              why is not None and 'replayed post chain differs' in why,
              str(why))
        kit.release()
    st = _settings()
    sc = _scene(st)
    budget = RTM.STEP_BUDGET_MS
    with fakedevice.installed():
        try:
            RTM.STEP_BUDGET_MS = -1.0
            kit, why, _out, _ref = _armed(sc, st)
        finally:
            RTM.STEP_BUDGET_MS = budget
        check('a frame whose CPU preparation is past the budget is refused',
              kit is None and 'CPU work on the main thread' in str(why),
              str(why))
        sess = RTM._session()
        tris = int(sc.mesh.tris.shape[0])
        check('... as a verdict on the scene\'s size, not on the structure',
              not sess['refused'] and len(sess['heavy']) == 1
              and next(iter(sess['heavy'].values()))[0] == tris
              and f'{tris} triangles' in str(why), str(sess['heavy'])[:160])
        kit2, why2, _o2, _r2 = _armed(sc, st)
        check('the same scene is refused from memory (the budget is back)',
              kit2 is None and why2 == why)
        # the scene shrinks: one object's triangles go, the structure
        # stays -- and the frame asks again
        mi = np.asarray(sc.mesh.mat_index)
        keep = np.setdiff1d(np.arange(mi.shape[0]),
                            np.nonzero(mi == 1)[0][::2])
        light = _lighter(sc, keep)
        kit3, why3, _o3, _r3 = _armed(light, st)
        check('a lighter scene of the same structure is tried again, and '
              'arms', kit3 is not None
              and int(light.mesh.tris.shape[0]) < tris, str(why3))
        if kit3 is not None:
            kit3.release()


def test_e4_a_trusted_structure_is_not_tried_twice():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        kit, why, _out, _ref = _armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        check('the trial left the kit clean',
              kit.check is None and kit.cpu_ids is None and kit.frames == 0
              and kit.sig in RTM._session()['trusted'])
        n = len(dev.mesh['draws'])
        r = dev.calls['reads']
        kit2, why2, _o2, _r2 = _armed(sc, st, CAM_B)
        check('the next kit of the same structure arms without a trial',
              kit2 is not None and len(dev.mesh['draws']) == n, str(why2))
        note(f'arming a trusted structure read back '
             f'{dev.calls["reads"] - r} times (the refine\'s own)')
        kit.release()
        kit2.release()


# -------------------------------------------------------------- (F) the audit


def test_f1_the_kit_is_audited_against_the_refines_that_follow():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        kit, why, out, _ref = _armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        check('a new kit owes its audits', kit.audits_left == RTM.AUDITS)
        # no motion yet: a refine has nothing to audit
        _r1, rec, facts = _frame(sc, st, CAM_A, record=True)
        n = len(dev.mesh['draws'])
        got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
        check('a rest with no motion before it audits nothing',
              got is kit and kit.audits_left == RTM.AUDITS
              and len(dev.mesh['draws']) == n)
        for i, pos in enumerate((CAM_B, CAM_C)):
            ok, _info = kit.draw(_cam_copy(sc, pos), out)
            _r2, rec, facts = _frame(sc, st, pos, record=True)
            n = len(dev.mesh['draws'])
            got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
            check(f'audit {i + 1}: the replay at rest is the refine',
                  ok and got is kit and why is None
                  and kit.audits_left == RTM.AUDITS - 1 - i
                  and len(dev.mesh['draws']) == n + 1 and kit.frames == 0,
                  f'{why} left {kit.audits_left}')
        ok, _info = kit.draw(_cam_copy(sc, CAM_A), out)
        _r3, rec, facts = _frame(sc, st, CAM_A, record=True)
        n = len(dev.mesh['draws'])
        got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
        check('a kit that passed its audits is not drawn at rest again',
              got is kit and len(dev.mesh['draws']) == n)
        check('the panel says on, and what a moving frame costs',
              RTM.LAST['status'] == 'armed'
              and RTM.status(st).startswith('on'), RTM.status(st))
        kit.release()


def test_f2_an_audit_that_disagrees_withdraws_the_kit():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        sig = kit.sig
        kit.draw(_cam_copy(sc, CAM_B), out)
        _r2, rec, facts = _frame(sc, st, CAM_B, record=True)
        for i, ev in enumerate(rec.events):
            if ev[0] == 'read' and ev[3] is None:
                rec.events[i] = ('read', ev[1], np.asarray(ev[2]) + 0.5, None)
                break
        got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
        check('a refine the replay does not match withdraws the kit',
              got is None and why is not None
              and 'after a move the replayed frame differs' in why, str(why))
        check('... released, refused for the structure, no longer trusted',
              kit.dead is not None and not kit.usable(W, H)
              and RTM._session()['refused'].get(sig) == why
              and sig not in RTM._session()['trusted']
              and RTM.LAST['status'] == 'refused')
        check('a released kit draws nothing',
              kit.draw(None, out) == (False, 'released'))


# ----------------------------------------------------------- (G) the viewport


def test_g1_a_moving_view_is_a_slice_and_the_rest_is_the_refine():
    with fakedevice.installed() as dev:
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if not check('a refine at rest arms the viewport',
                     kit is not None and vp.last_engaged == 'GPU'
                     and RTM.LAST['status'] == 'armed', str(RTM.LAST)):
            return
        check('the motion frames have a target of their own, frame-sized',
              vp._rt_out is not None and vp._rt_out not in kit.targets
              and (vp._rt_out.width, vp._rt_out.height) == (W, H))
        check('a view at rest on a parked refine starts nothing',
              vp.kick(eng) is False and not vp.slices and not vp.busy)
        check('the screen shows the refine', not vp._rt_show)
        # ---- motion
        r = _move(vp, eng, sc, CAM_B)
        check('a moved view schedules a slice, not a draft',
              r is False and len(vp.slices) == 1 and vp._rt_pending
              and not vp.busy)
        check('a second redraw before the slice adds nothing',
              vp.kick(eng) is False and len(vp.slices) == 1)
        n0 = eng.n
        ok = vp._rt_step(vp.slices.pop())
        check('the slice draws the frame on the hardware',
              ok is True and vp._rt_show and vp.rt_frames == 1
              and not vp._rt_pending
              and vp.last_engaged == 'GPU (real-time)' and eng.n == n0 + 1)
        tex = vp.texture(None)
        check('the blit reads the target the hardware drew into',
              tex is vp._rt_tex and tex.target is vp._rt_out
              and vp.blit_rect() is None)
        check('the black guard has no neighbour across a real-time move '
              '(and still knows it has seen a frame)',
              vp._black_moved and vp._black_key is None
              and vp._black_tiles_prev is None
              and vp._black_prev is not None)
        r = vp.kick(eng)
        check('the same view, still moving: nothing new, one recheck armed',
              r is False and not vp.slices and vp.rechecks == 1)
        _move(vp, eng, sc, CAM_C)
        ok = vp._rt_step(vp.slices.pop())
        got_c = np.array(vp.texture(None).pixels)
        check('the next view is the next slice', ok and vp.rt_frames == 2)
        m = len(dev.mesh['draws'])
        # ---- rest
        now[0] += 1.0
        r = vp.kick(eng)
        check('at rest the standard refine starts',
              r is True and not vp._inflight_draft)
        _wait(vp)
        check('the refine replaces the picture',
              not vp._rt_show and vp.done_key[2] is False
              and vp.last_engaged == 'GPU')
        check('the moving frame WAS that refine',
              np.array_equal(got_c[:, :, :3], vp.frame[:, :, :3])
              and bool((got_c[:, :, 3] == 1.0).all()))
        check('the kit survives the rest, one audit down',
              vp._rt_kit is kit and kit.audits_left == RTM.AUDITS - 1
              and len(dev.mesh['draws']) == m + 1)
        check('no worker is left counted', PV._REDRAW['busy'] == 0)
        # ---- nothing changed: the kit stays; an edit: it goes
        vp.set_settings(st)
        check('a depsgraph poke with identical settings keeps the kit',
              vp._rt_ready(W, H, None) is kit)
        st2 = st.copy()
        st2._viewport = True
        st2.fog = not st.fog
        vp.set_settings(st2)
        r = _move(vp, eng, sc, CAM_B)
        check('after an edit a moving view is a draft again',
              r is True and vp._inflight_draft and not vp.slices)
        check('... the kit of the old scene is released',
              vp._rt_kit is None and kit.dead == 'released'
              and RTM.LAST['status'] == 'waiting')
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('and the next refine arms a kit for the edited scene',
              vp._rt_kit is not None and vp._rt_kit is not kit
              and vp._rt_version == vp.version)
        _wait(vp)


def test_g2_what_keeps_a_view_on_the_standard_road():
    # ---- the switch off: no record, no kit, drafts
    with fakedevice.installed() as dev:
        vp, eng, sc, st, now = _session(viewport_realtime=False)
        check('the switch off: a refine arms nothing and draws no geometry',
              vp._rt_kit is None and dev.mesh['draws'] == []
              and vp.last_engaged == 'GPU')
        r = _move(vp, eng, sc, CAM_B)
        check('... and a moving view is a draft',
              r is True and vp._inflight_draft and not vp.slices)
        _wait(vp)
    # ---- Device CPU
    st = _settings()
    st.render_device = 'CPU'
    sc = _scene(st)
    with fakedevice.installed() as dev:
        now = [100.0]
        vp = _VP(clock=lambda: now[0])
        eng = _Eng()
        vp.set_scene(sc, st)
        vp.want(_vcam(sc, CAM_A), W, H)
        vp.kick(eng)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('Device CPU: no kit, nothing on the driver',
              vp._rt_kit is None and dev.calls['draws'] == 0
              and vp.last_engaged == 'CPU')
    # ---- a border: the kit stays, the border frames take the standard
    # road. (Second review: and Camera Frame Only, the other half of the
    # same rect, which no test drove -- unsaid, the panel read 'on' over
    # a viewport that drafted and every check passed)
    for what, words, frame_only in (
            ('a render border', 'a render region', False),
            ('Camera Frame Only', 'Camera Frame Only', True)):
        with fakedevice.installed():
            vp, eng, sc, st, now = _session()
            kit = vp._rt_kit
            if not check(f'{what}: armed', kit is not None):
                continue
            rect = (0.25, 0.25, 0.75, 0.75, frame_only)
            vp.want(_vcam(sc, CAM_B), W, H, rect=rect)
            r = vp.kick(eng)
            check(f'{what} in motion is a draft',
                  r is True and vp._inflight_draft and not vp.slices)
            _wait(vp)
            now[0] += 1.0
            vp.kick(eng)
            _wait(vp)
            check(f'{what}: its refine neither arms nor drops the kit',
                  vp._rt_kit is kit and kit.dead is None)
            # R255 (review): ... and it is SAID. The panel read 'on' over
            # a viewport whose every move was a draft
            check(f'{what}: the panel says what keeps this frame on drafts',
                  RTM.LAST['status'] == 'refused'
                  and words in RTM.status(st), RTM.status(st))
            _wait(vp)
            vp.want(_vcam(sc, CAM_C), W, H)
            vp.kick(eng)
            ok = bool(vp.slices) and vp._rt_step(vp.slices.pop())
            check(f'{what} gone, the kept kit draws the next move and the '
                  'panel says on', ok and RTM.LAST['status'] == 'armed'
                  and RTM.status(st).startswith('on'), RTM.status(st))
            _wait(vp)


def test_g3_what_stops_a_slice():
    # ---- the driver is busy with another render
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if check('armed', kit is not None):
            _move(vp, eng, sc, CAM_B)
            held, go = threading.Event(), threading.Event()

            def other():
                with marshal.PIPELINE:
                    held.set()
                    go.wait(120)

            th = threading.Thread(target=other, daemon=True)
            th.start()
            held.wait(10)
            try:
                ok = vp._rt_step(vp.slices.pop())
                check('a slice under a busy driver draws nothing',
                      ok is False and vp.rt_frames == 0)
                check('... keeps the kit and hands the view to a draft',
                      vp._rt_kit is kit and kit.dead is None
                      and (vp.busy or vp.done_key[2]))
                _wait(vp)
            finally:
                go.set()
                th.join(10)
            check('the draft under a busy driver shaded on the CPU',
                  vp.last_engaged == 'CPU' and vp.done_key[2] is True)
    # ---- the kit's own draw fails
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if check('armed', kit is not None):
            _move(vp, eng, sc, CAM_B)
            kit.draw = lambda *a, **k: (False, 'the driver said no\ntrace')
            ok = vp._rt_step(vp.slices.pop())
            check('a kit whose draw fails is dropped, by its first line',
                  ok is False and vp._rt_kit is None and kit.dead == 'released'
                  and RTM.LAST['status'] == 'refused'
                  and RTM.LAST['why'] == 'the driver said no',
                  str(RTM.LAST))
            check('... and the standard road draws the view',
                  vp.busy or vp.done_key[2] is True)
            _wait(vp)
            check('with a draft', vp.done_key[2] is True)
    # ---- a slice that finds a worker already rendering does nothing
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        if check('armed', vp._rt_kit is not None):
            _move(vp, eng, sc, CAM_B)
            with vp.lock:
                vp.busy = True
            ok = vp._rt_step(vp.slices.pop())
            with vp.lock:
                vp.busy = False
            check('a slice never draws under a worker',
                  ok is False and vp.rt_frames == 0 and not vp._rt_pending)


def test_g4_a_machine_that_cannot_keep_up_stands_down():
    slow = RTM.SLOW_FRAME_MS
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if not check('armed', kit is not None):
            return
        sig = kit.sig
        try:
            RTM.SLOW_FRAME_MS = -1.0          # every frame is "slow"
            oks = []
            for i, pos in enumerate((CAM_B, CAM_C, CAM_B)):
                _move(vp, eng, sc, pos)
                oks.append(vp._rt_step(vp.slices.pop()))
                if i < RTM.SLOW_FRAMES - 1:
                    check(f'slow frame {i + 1}: still armed',
                          vp._rt_kit is kit and kit.slow == i + 1)
        finally:
            RTM.SLOW_FRAME_MS = slow
        check('the valve is three frames of a fifth of a second',
              RTM.SLOW_FRAMES == 3 and 100.0 <= SLOW_FRAME_MS_REAL <= 400.0,
              f'{RTM.SLOW_FRAMES} x {SLOW_FRAME_MS_REAL} ms')
        check(f'{RTM.SLOW_FRAMES} slow frames running: every one was shown',
              oks == [True] * 3 and vp.rt_frames == 3 and vp._rt_show)
        slow_note = RTM._session()['slow'].get(sig)
        check('... and the kit stood down, by name, at this size',
              vp._rt_kit is None and kit.dead == 'released'
              and slow_note is not None and slow_note[0] == W * H
              and 'holds the interface' in slow_note[1]
              and f'{W}x{H}' in slow_note[1]
              and RTM.LAST['status'] == 'refused', str(RTM.LAST))
        check('... which is no verdict on the frame structure',
              sig not in RTM._session()['refused']
              and sig in RTM._session()['trusted'])
        r = _move(vp, eng, sc, CAM_C)
        check('the next moving view is a draft', r is True
              and vp._inflight_draft)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('and the refine at rest does not arm that size again',
              vp._rt_kit is None and 'holds the interface' in RTM.LAST['why'])
        # a smaller region of the same scene may keep up: it arms
        vp.want(_vcam(sc, CAM_C), W // 2, H // 2)
        vp.kick(eng)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('a smaller frame of the same scene arms again',
              vp._rt_kit is not None
              and (vp._rt_kit.width, vp._rt_kit.height) == (W // 2, H // 2),
              str(RTM.LAST))
        _wait(vp)
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if check('armed again in a new driver world', kit is not None):
            _move(vp, eng, sc, CAM_B)
            vp._rt_step(vp.slices.pop())
            check('a frame inside the budget counts nothing', kit.slow == 0)
            try:
                RTM.SLOW_FRAME_MS = -1.0
                _move(vp, eng, sc, CAM_C)
                vp._rt_step(vp.slices.pop())
                RTM.SLOW_FRAME_MS = 1e12
                _move(vp, eng, sc, CAM_B)
                vp._rt_step(vp.slices.pop())
            finally:
                RTM.SLOW_FRAME_MS = 1e12
            check('... and one frame inside it forgives the slow ones before',
                  kit.slow == 0 and vp._rt_kit is kit)
            _wait(vp)


def test_g5_the_slice_is_a_real_one_shot_timer():
    """The viewport's own _schedule_rt against the fake bpy's timers: the
    slice runs when the main loop pumps, once, and draws the frame."""
    import bpy
    with fakedevice.installed():
        vp, eng, sc, st, now = _session(cls=PV.Viewport)
        if not check('armed', vp._rt_kit is not None):
            return
        r = _move(vp, eng, sc, CAM_B)
        check('a moved view registers the slice and starts no worker',
              r is False and vp._rt_pending and not vp.busy
              and vp.rt_frames == 0)
        bpy.app.timers.pump()
        check('the main loop runs it: the frame is on the target',
              vp.rt_frames == 1 and vp._rt_show and not vp._rt_pending)
        bpy.app.timers.pump()
        bpy.app.timers.pump()
        check('once', vp.rt_frames == 1)
        _wait(vp)
    # ---- no main loop at all (headless): the standard road draws
    with fakedevice.installed():
        vp, eng, sc, st, now = _session(cls=PV.Viewport)
        if not check('armed', vp._rt_kit is not None):
            return
        saved = sys.modules.get('bpy')
        sys.modules['bpy'] = None             # `import bpy` fails
        try:
            r = _move(vp, eng, sc, CAM_B)
            check('with no timers to run a slice in, a draft renders',
                  r is True and vp._inflight_draft and not vp._rt_pending)
            _wait(vp)
        finally:
            sys.modules['bpy'] = saved
        check('and the kit is still there for a session that has them',
              vp._rt_kit is not None and vp._rt_kit.dead is None)


def test_g6_the_picture_and_its_rect_are_read_together():
    fake_gpu = NS(types=NS(Buffer=lambda kind, n, data: ('buf', n),
                           GPUTexture=lambda size, format, data: NS(
                               size=size, free=lambda: None)))
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        if not check('armed', vp._rt_kit is not None):
            return
        tex = vp.texture(fake_gpu)
        check('a parked frame is uploaded, whole region',
              tex is vp._tex and tuple(tex.size) == (W, H)
              and vp.blit_rect() is None)
        with vp.lock:
            vp.frame_rect = (0.1, 0.2, 0.9, 0.8)
        vp.texture(fake_gpu)
        check('a camera-frame picture goes where its rect says',
              vp.blit_rect() == (0.1, 0.2, 0.9, 0.8))
        _move(vp, eng, sc, CAM_B)
        vp._rt_step(vp.slices.pop())
        tex = vp.texture(fake_gpu)
        check('a real-time picture is the whole region, whatever is parked',
              tex is vp._rt_tex and vp.blit_rect() is None
              and vp.frame_rect == (0.1, 0.2, 0.9, 0.8))
        _wait(vp)


# ------------------------------------------------------------- (H) lifetime


def test_h1_a_kit_gives_everything_back_and_a_new_world_ends_it():
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        held = list(kit.targets) + [kit.ids]
        check('an armed kit holds live targets', held and all(
            not t.freed for t in held) and kit.usable(W, H))
        check('... and is of one size', not kit.usable(W + 1, H))
        world = device._STATE.get('world', 0)
        try:
            device._STATE['world'] = world + 1
            check('a driver reset ends the kit',
                  not kit.usable(W, H)
                  and kit.draw(None, out) == (False, 'the driver was reset'))
        finally:
            device._STATE['world'] = world
        kit.release()
        check('release hands every target back',
              all(t.freed for t in held) and kit.targets == []
              and kit.ids is None and kit.steps == []
              and not kit.usable(W, H))
        kit.release()
        check('twice is harmless', kit.dead == 'released')


def test_h2_a_shown_target_returns_to_the_pool_never_to_the_driver():
    """device.retire_target on a target shaped like the driver's (its
    offscreen is another object): the pool takes it; past the pool's
    bound it waits out the screen clock."""
    pool0 = device._STATE.get('target_pool')
    grave0 = list(device._SCREEN_GRAVE)
    try:
        device._STATE['target_pool'] = {}
        del device._SCREEN_GRAVE[:]
        made = []
        for _i in range(device._POOL_BOUND + 2):
            off = NS(freed=False)
            off.free = lambda o=off: setattr(o, 'freed', True)
            t = NS(width=64, height=48, fmt='RGBA32F', offscreen=off)
            made.append((t, off))
            device.retire_target(t)
        pool = device._STATE['target_pool'].get((64, 48, 'RGBA32F'), [])
        check('the pool takes retired targets up to its bound',
              len(pool) == device._POOL_BOUND
              and all(t.offscreen is None for t, _o in made))
        check('past the bound they wait out the SCREEN clock',
              len(device._SCREEN_GRAVE) == 2
              and not any(o.freed for _t, o in made))
        device.retire_target(made[0][0])
        device.retire_target(None)
        check('a target already retired, or none at all, is nothing',
              len(pool) == device._POOL_BOUND
              and len(device._SCREEN_GRAVE) == 2)
    finally:
        del device._SCREEN_GRAVE[:]
        device._SCREEN_GRAVE.extend(grave0)
        if pool0 is None:
            device._STATE.pop('target_pool', None)
        else:
            device._STATE['target_pool'] = pool0
    src = open(os.path.join(HERE, 'gpu', 'realtime.py'),
               encoding='utf-8').read()
    check('nothing in the real-time road frees a GPU object directly',
          '.free()' not in src and 'bury(' not in src)


def test_h3_leaving_rendered_view_retires_the_kit_and_the_target():
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit, out = vp._rt_kit, vp._rt_out
        if not check('armed', kit is not None and out is not None):
            return
        vp.__del__()
        check('the kit is released and the motion target handed back',
              kit.dead == 'released' and out.freed and vp._rt_kit is None
              and vp._rt_out is None and not vp._rt_show)


def test_h4_a_driver_reset_ends_what_the_road_built():
    """device.reset() was given three duties by this round -- forget the
    real-time verdicts, start a new driver world, bury the mesh batches
    -- and the suite ran none of them: one test moved the world counter
    by hand, another read a slate the fake device had wiped itself."""
    keep = {k: (dict(v) if isinstance(v, dict) else v)
            for k, v in device._STATE.items()}
    keep_screen = list(device._SCREEN_GRAVE)
    keep_grave = list(device._GRAVEYARD)
    keep_stripped = dict(device._STRIPPED)
    st = _settings()
    sc = _scene(st)
    try:
        with fakedevice.installed():
            kit, why, out, _ref = _armed(sc, st)
            if not check('armed', kit is not None, str(why)):
                return
            RTM._session()['refused']['a structure'] = 'a reason'
            RTM._session()['dead'] = 'off for the session'
            held = ('a shader', 'a batch')
            device._STATE.setdefault('mesh_batches', {})[('h4', 0)] = held
            grave = len(device._GRAVEYARD)
            device.reset()
            ok, info = kit.draw(None, out)
            check('a reset ends every kit of the old driver world',
                  not kit.usable(W, H) and not ok
                  and info == 'the driver was reset', str(info)[:80])
            sess = RTM._session()
            check('... forgets the verdicts that world gave',
                  sess['dead'] is None and not sess['refused']
                  and not sess['trusted'] and RTM.enabled(st))
            check('... and buries the mesh batches it held (never drops '
                  'them: a queued draw may still read one)',
                  not device._STATE.get('mesh_batches')
                  and any(o is held for _e, _d, o in
                          device._GRAVEYARD[grave:]))
            kit.release()
    finally:
        device._STATE.clear()
        device._STATE.update(keep)
        device._SCREEN_GRAVE[:] = keep_screen
        device._GRAVEYARD[:] = keep_grave
        device._STRIPPED.clear()
        device._STRIPPED.update(keep_stripped)


# ---------------------------------------------------------------- (I) the loop


def _black_measure_before(img, tile=24):
    a = np.asarray(img, np.float32)
    bk = a[..., :3].max(axis=-1) <= (1.0 / 255.0)
    frac = float(bk.mean())
    h, w = bk.shape
    th, tw = h // tile, w // tile
    if th < 1 or tw < 1:
        return frac, None
    tiles = bk[:th * tile, :tw * tile].reshape(
        th, tile, tw, tile).mean(axis=(1, 3))
    return frac, tiles.astype(np.float32)


def _bayer(n):
    """The n x n ordered-dither thresholds, in (0, 1)."""
    m = np.array([[0, 2], [3, 1]], np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / float(n * n)


def test_i1_the_black_guard_sees_what_it_saw_sooner():
    rng = np.random.default_rng(7)
    for (h, w) in ((60, 80), (144, 352), (360, 640), (17, 23)):
        img = rng.random((h, w, 4)).astype(np.float32)
        img[: h // 2, : w // 3, :3] = 0.0
        img[1, 1, :3] = (0.0, 0.0, 1.0 / 255.0)       # the threshold itself
        a = _black_measure_before(img)
        b = PV._black_measure(img)
        same = a[0] == b[0] and ((a[1] is None and b[1] is None) or (
            a[1] is not None and b[1] is not None
            and np.array_equal(a[1], b[1])))
        check(f'{w}x{h}: the measure is the old one, bit for bit', same)
    for (h, w) in ((720, 1280), (1080, 1920)):
        img = rng.random((h, w, 4)).astype(np.float32)
        img[: h // 2, : w // 3, :3] = 0.0
        a = _black_measure_before(img)
        b = PV._black_measure(img)
        check(f'{w}x{h}: every pixel still, bit for bit',
              a[0] == b[0] and b[1] is not None
              and np.array_equal(a[1], b[1]), f'{a[0]:.4f} vs {b[0]:.4f}')
    # R255 (review): pictures whose black has a PERIOD. The round's first
    # form sampled a large frame on an even stride from row and column 0
    # and read one phase of these: 100% black where half the frame is,
    # against a draft measured whole -- a "blackout" at every rest
    yy, xx = np.mgrid[0:720, 0:1280]
    lines = np.ones((720, 1280, 4), np.float32)
    lines[0::2, :, :3] = 0.0
    dither = np.ones((720, 1280, 4), np.float32)
    dither[(yy + xx) % 2 == 0, :3] = 0.0
    sparse = np.ones((720, 1280, 4), np.float32)
    sparse[(yy % 4 == 0) & (xx % 4 == 0), :3] = 0.0
    for name, img, want in (('CRT scanlines at full strength', lines, 0.5),
                            ('a 2x2 ordered dither', dither, 0.5),
                            ('a 4x4 ordered dither', sparse, 1.0 / 16.0)):
        frac, tiles = PV._black_measure(img)
        check(f'{name}, 1280x720: the guard measures the black that is '
              'there', abs(frac - want) < 1e-6 and tiles is not None
              and float(np.abs(tiles - want).max()) < 1e-6,
              f'{frac:.4f}, the frame holds {want:.4f}')
    # ... and at the sizes the stride used to change at, the pictures the
    # engine makes on purpose, bit for bit against the measure before:
    # scanlines, and a one-bit ordered dither of each matrix size
    for (h, w) in ((800, 1000), (1080, 1920), (1440, 2560)):
        base = rng.random((h, w, 4)).astype(np.float32)
        looks = {}
        scan = base.copy()
        scan[0::2, :, :3] = 0.0
        looks['scanlines'] = scan
        grey = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        for n in (2, 4, 8):
            thr = np.tile(_bayer(n), (h // n + 1, w // n + 1))[:h, :w]
            dit = base.copy()
            dit[..., :3] = (grey > thr).astype(np.float32)[..., None]
            looks[f'a one-bit {n}x{n} dither'] = dit
        for name, img in looks.items():
            a = _black_measure_before(img)
            b = PV._black_measure(img)
            check(f'{w}x{h} {name}: the fraction and the tile map are '
                  "every pixel's", a[0] == b[0] and b[1] is not None
                  and b[1].shape == a[1].shape
                  and np.array_equal(a[1], b[1]),
                  f'{a[0]:.4f} vs {b[0]:.4f}')
    big = np.ones((1080, 1920, 4), np.float32)
    t0 = time.perf_counter()
    for _i in range(3):
        PV._black_measure(big)
    t_new = (time.perf_counter() - t0) / 3
    t0 = time.perf_counter()
    _black_measure_before(big)
    t_old = time.perf_counter() - t0
    check('a 1920x1080 frame is measured several times sooner',
          t_new < t_old * 0.5, f'{t_old * 1e3:.1f} ms -> {t_new * 1e3:.1f} ms')


def test_i4_a_scanline_refine_is_not_a_blackout_against_its_draft():
    """The guard itself, draft then refine, on a picture with every other
    row black (CRT Scanlines at full strength) at a size the round's
    first form sampled: the worker's own _render with the renderer stood
    in for, the way the black guard's test in test_render.py does. There
    the refine read 100% black against a draft at 50%, was shaded again
    on the CPU at every rest, announced as a blackout -- and the frame
    record went with it, so nothing armed."""
    w, h = 1000, 800
    st = _settings()
    sc = _scene(st)
    PV.shape_settings(st, w, h)
    vp = PV.Viewport()
    vp.set_scene(sc, st)
    vp.abort = False
    cam = _vcam(sc, CAM_A)
    key = vp._key(cam, w, h)
    real = PV.core_render
    sizes = []

    def scanlines(scene, settings, progress=None):
        hh, ww = settings.resolution_y, settings.resolution_x
        sizes.append((ww, hh))
        img = np.ones((hh, ww, 4), np.float32)
        img[0::2, :, :3] = 0.0
        return img

    PV.core_render = NS(render=scanlines, region_pixels=real.region_pixels)
    try:
        vp._render(None, sc, st, cam, w, h, key, vp.version, True)
        d = vp._black_prev
        vp._render(None, sc, st, cam, w, h, key, vp.version, False)
    finally:
        PV.core_render = real
    check('the draft is small and the refine is the region',
          len(sizes) >= 2 and sizes[0] == (250, 200) and sizes[1] == (w, h),
          str(sizes))
    check('half of each is black, and is measured as half',
          d is not None and abs(d - 0.5) < 0.02
          and abs(vp._black_prev - 0.5) < 0.02,
          f'draft {d}, refine {vp._black_prev}')
    check('the refine was not shaded again and nothing was announced',
          vp.guard_count == 0 and vp.last_engaged == 'GPU'
          and len(sizes) == 2, f'guard={vp.guard_count} on '
          f'{vp.last_engaged}, {len(sizes)} renders')


def test_i2_the_parked_frame_is_scrubbed_only_when_it_needs_it():
    rng = np.random.default_rng(11)
    img = rng.random((48, 64, 4)).astype(np.float32)
    out = PV._scrubbed(img)
    check('a clean frame parks as it is, in memory of its own',
          np.array_equal(out, img) and not np.shares_memory(out, img)
          and out.dtype == np.float32 and out.flags['C_CONTIGUOUS'])
    bad = img.copy()
    bad[3, 4, 0] = np.nan
    bad[5, 6, 1] = np.inf
    bad[7, 8, 2] = -np.inf
    out = PV._scrubbed(bad)
    check('NaN and infinities are repaired as they always were',
          np.array_equal(out, np.nan_to_num(bad, nan=0.0, posinf=1.0,
                                            neginf=0.0))
          and bool(np.isfinite(out).all()))
    huge = img.copy()
    huge[0, 0, 0] = 3e30                      # finite, but its square is not
    out = PV._scrubbed(huge)
    check('a large honest value is not mistaken for an infinity',
          np.array_equal(out, huge))
    sl = np.asarray(rng.random((48, 64, 8)), np.float64)[:, :, ::2]
    out = PV._scrubbed(sl)
    check('any array in, a float32 C picture out',
          out.dtype == np.float32 and out.flags['C_CONTIGUOUS']
          and np.array_equal(out, sl.astype(np.float32)))


def test_i3_the_redraw_poll_runs_fast_while_a_frame_is_coming():
    keep = dict(PV._REDRAW)
    try:
        PV._REDRAW.update(want=False, busy=0)
        check('an idle viewport polls at the slow pace',
              PV.poll_interval() == PV.POLL_IDLE)
        PV._REDRAW['busy'] = 1
        check('a worker rendering: the fast pace',
              PV.poll_interval() == PV.POLL_BUSY
              and PV.POLL_BUSY <= 0.005 < PV.POLL_IDLE)
        PV._REDRAW.update(want=True, busy=0)
        check('a flag up: the fast pace', PV.poll_interval() == PV.POLL_BUSY)
        PV._REDRAW.update(want=False, busy=1)
        vp = PV.Viewport()

        def boom(*_a, **_k):
            raise RuntimeError('a render that raised')

        vp._render = boom
        try:
            vp._work()
        except RuntimeError:
            pass
        check('a worker that dies still gives the pace back',
              PV._REDRAW['busy'] == 0)
        vp._render = lambda *_a, **_k: None
        vp._work()
        check('the count never goes below zero', PV._REDRAW['busy'] == 0)
    finally:
        PV._REDRAW.update(keep)
    src = open(os.path.join(HERE, 'preview.py'), encoding='utf-8').read()
    check('the poll asks for its interval every time',
          'return poll_interval()' in src)


# --------------------------------------------------- (J) per-object bounds


def _bounds_before(mesh, n_obj):
    lo = np.zeros((n_obj, 3), np.float32)
    hi = np.ones((n_obj, 3), np.float32)
    if mesh is not None and mesh.verts is not None and mesh.verts.size:
        if mesh.obj_index is not None and mesh.tris is not None:
            vert_obj = np.zeros(mesh.verts.shape[0], np.int32)
            vert_obj[mesh.tris.reshape(-1)] = np.repeat(mesh.obj_index, 3)
            for i in range(n_obj):
                sel = vert_obj == i
                if sel.any():
                    lo[i] = mesh.verts[sel].min(0)
                    hi[i] = mesh.verts[sel].max(0)
        else:
            lo[:] = mesh.verts.min(0)
            hi[:] = mesh.verts.max(0)
    return lo, np.maximum(hi - lo, 1e-6)


def test_j1_per_object_bounds_are_one_sort_and_the_same_bits():
    rng = np.random.default_rng(3)
    keep = dict(R._OBJ_BOUNDS)
    try:
        for label, n_obj, nt, nan in (('one object', 1, 12, False),
                                      ('seven, one vertex NaN', 7, 500, True),
                                      ('forty', 40, 30000, False),
                                      ('no triangles', 5, 0, False)):
            nv = max(nt * 3, 9)
            m = NS()
            m.verts = (rng.standard_normal((nv, 3)) * 5).astype(np.float32)
            if nan:
                m.verts[5] = np.nan
            m.tris = rng.integers(0, nv, (nt, 3)).astype(np.int32) if nt \
                else np.zeros((0, 3), np.int32)
            # some objects own nothing; some ids are outside the scene
            m.obj_index = rng.integers(-1, n_obj + 2, nt).astype(np.int32)
            R._OBJ_BOUNDS.clear()
            a = _bounds_before(m, n_obj)
            b = R._object_bounds(m, n_obj)
            check(f'{label}: the bounds are the old scan\'s, bit for bit',
                  all(np.array_equal(x, y, equal_nan=True)
                      for x, y in zip(a, b)))
            c = R._object_bounds(m, n_obj)
            check(f'{label}: the same mesh is answered from memory',
                  c[0] is b[0] and c[1] is b[1])
            check(f'{label}: ... and nobody can write into the answer',
                  not b[0].flags.writeable and not b[1].flags.writeable)
            if nt:
                m.verts[int(m.tris[0, 0]), 0] += 1.0
                d = R._object_bounds(m, n_obj)
                check(f'{label}: an in-place edit is a different mesh',
                      d[0] is not b[0] and all(
                          np.array_equal(x, y, equal_nan=True)
                          for x, y in zip(_bounds_before(m, n_obj), d)))
        m = NS(verts=rng.standard_normal((30, 3)).astype(np.float32),
               tris=None, obj_index=None)
        check('a mesh with no ownership: one box for all, as before',
              all(np.array_equal(x, y) for x, y in zip(
                  _bounds_before(m, 3), R._object_bounds(m, 3))))
        R._OBJ_BOUNDS.clear()
        for i in range(R._OBJ_BOUNDS_KEEP + 5):
            mm = NS(verts=rng.standard_normal((9, 3)).astype(np.float32),
                    tris=np.arange(9, dtype=np.int32).reshape(3, 3),
                    obj_index=np.zeros(3, np.int32))
            R._object_bounds(mm, 1)
        check('the memory is bounded',
              len(R._OBJ_BOUNDS) <= R._OBJ_BOUNDS_KEEP,
              str(len(R._OBJ_BOUNDS)))
        # the scale that made a 40-pixel-wide viewport crawl
        n_obj, nt = 150, 200_000
        m = NS(verts=(rng.standard_normal((nt * 3, 3)) * 5).astype(
            np.float32),
            tris=np.arange(nt * 3, dtype=np.int32).reshape(nt, 3),
            obj_index=np.sort(rng.integers(0, n_obj, nt)).astype(np.int32))
        t0 = time.perf_counter()
        a = _bounds_before(m, n_obj)
        t_old = time.perf_counter() - t0
        R._OBJ_BOUNDS.clear()
        t0 = time.perf_counter()
        b = R._object_bounds(m, n_obj)
        t_new = time.perf_counter() - t0
        t0 = time.perf_counter()
        R._object_bounds(m, n_obj)
        t_hit = time.perf_counter() - t0
        check('150 objects, 200,000 triangles: the same bits',
              all(np.array_equal(x, y) for x, y in zip(a, b)))
        check('... several times sooner cold, and nearly free after',
              t_new < t_old * 0.6 and t_hit < t_new * 0.5,
              f'{t_old * 1e3:.0f} ms -> {t_new * 1e3:.0f} ms cold, '
              f'{t_hit * 1e3:.1f} ms held')
    finally:
        R._OBJ_BOUNDS.clear()
        R._OBJ_BOUNDS.update(keep)


def test_j2_the_shading_job_asks_the_shared_function():
    st = _settings()
    st.render_device = 'CPU'
    sc = _scene(st)
    calls = []
    real = R._object_bounds

    def spy(mesh, n_obj):
        calls.append(n_obj)
        return real(mesh, n_obj)

    R._object_bounds = spy
    try:
        view, _p, vp, eye = R.view_setup(sc, st, W, H)
        job = R.ShadeJob(sc, st, {}, None, view, eye, W, H)
        lo, size = job.object_bounds()
    finally:
        R._object_bounds = real
    check('ShadeJob.object_bounds is the shared function\'s answer',
          calls == [len(sc.objects)] and lo.shape == (len(sc.objects), 3)
          and all(np.array_equal(x, y) for x, y in zip(
              (lo, size), _bounds_before(sc.mesh, len(sc.objects)))))


# -------------------------------------------------------------- (K) the switch


def test_k1_real_time_navigation_is_a_setting_like_every_other():
    def read(*parts):
        return open(os.path.join(HERE, *parts), encoding='utf-8').read()

    props = read('properties.py')
    check('it has a label and a tooltip',
          "'viewport_realtime': \"Real-Time Navigation\"" in props
          and props.count("'viewport_realtime'") >= 2)
    check('it is drawn in the Performance panel, with its status line',
          "col.prop(hs, 'viewport_realtime')" in read('ui.py')
          and '_realtime_note(' in read('ui.py'))
    check('presets leave it alone',
          "'viewport_realtime'" in read('presets', 'library.py'))
    check('the signal-era table knows it is not a CRTC dial',
          "'viewport_realtime'" in read('core', 'signal_era.py'))
    st = RenderSettings()
    cp = st.copy()
    cp.viewport_realtime = False
    check('it copies with the settings and defaults on',
          st.viewport_realtime is True and cp.viewport_realtime is False
          and cp.copy().viewport_realtime is False)
    a = RenderSettings()
    b = RenderSettings()
    b.viewport_realtime = False
    check('flipping it is a settings change the viewport sees',
          PV.Viewport._settings_sig(a) != PV.Viewport._settings_sig(b))


# ------------------------------------------------------ (M) a moving camera


def test_m1_a_camera_move_is_no_export_in_the_viewport():
    """With Lock Camera to View every step of an orbit is an Object
    update of the CAMERA. The viewport draws from the view's own
    matrices, so that is no reason to read every mesh again -- unless a
    material holds the camera's frame."""
    from . import test_r254_viewport as V
    props, EN, EX, _compat, PVm = V._mods()
    cam_ob = V._id('Object', type='CAMERA')
    cam = V._id('Camera')
    mesh_ob = V._id('Object', type='MESH')
    lamp_ob = V._id('Object', type='LIGHT')
    free = NS(camera_bound=False)
    bound = NS(camera_bound=True)
    old = NS()                       # an export from before the flag
    move = V._updates(V._Up(cam_ob, xform=True), V._Up(V._id('Scene')))
    check('the viewport, no material holding a camera: a camera move is '
          "'none'", EN._classify_updates(move, free) == 'none')
    check('... and so is a lens or clip edit of its data',
          EN._classify_updates(V._updates(V._Up(cam, geo=True)), free)
          == 'none')
    check("a material that projects from a camera: 'full', as before",
          EN._classify_updates(move, bound) == 'full')
    check("an export that does not say: 'full'",
          EN._classify_updates(move, old) == 'full')
    check("the frame hold's handler (no parked export): 'full' -- a camera "
          'move retires a held cel', EN._classify_updates(move) == 'full')
    check('what rides on the camera is classified as it always was',
          EN._classify_updates(V._updates(
              V._Up(cam_ob, xform=True), V._Up(mesh_ob, xform=True)), free)
          == 'full'
          and EN._classify_updates(V._updates(
              V._Up(cam_ob, xform=True), V._Up(lamp_ob, xform=True)), free)
          == 'lights')
    check('a mesh edit alone is untouched by the flag',
          EN._classify_updates(V._updates(V._Up(mesh_ob, geo=True)), free)
          == 'full')

    # ---- what the export says about its materials
    def graph(**props_):
        return {'nodes': {'n': {'props': dict(props_)}}}

    plain = NS(graph=graph(object_inv=[0.0] * 12), ground_graph=None)
    held = NS(graph=graph(object_is_camera=True), ground_graph=None)
    nested = NS(graph={'nodes': {'g': {'props': {}, 'group': graph(
        object_is_camera=True)}}}, ground_graph=None)
    world = NS(graph=None, ground_graph=graph(object_is_camera=True))
    check('no Object Projection from a camera: the export is camera-free',
          EX._camera_bound([plain, NS(graph=None, ground_graph=None)])
          is False and EX._camera_bound([]) is False)
    check('one in a material, in a node group or in the world ground: '
          'bound', EX._camera_bound([plain, held]) is True
          and EX._camera_bound([nested]) is True
          and EX._camera_bound([plain, world]) is True)
    node = NS(object=NS(type='CAMERA', matrix_world=np.eye(4, dtype=np.float32),
                        data=NS(type='PERSP', lens=50.0, sensor_width=36.0,
                                sensor_fit='AUTO'), name='Cam'),
              name='Object Projection', mode='AUTO')
    # R255 (review): the export itself is asked. This check used to
    # search export.py's text for two lines, and passed with the branch
    # that writes the flag made unreachable
    got = EX.object_map_props(node, [])
    check('the Object Projection export marks a camera it picked',
          got.get('object_is_camera') is True, str(sorted(got)))
    spot = NS(object=NS(type='LIGHT', name='Spot',
                        matrix_world=np.eye(4, dtype=np.float32),
                        data=NS(type='SPOT', spot_size=1.0)),
              name='Object Projection', mode='AUTO')
    empty = NS(object=NS(type='EMPTY', name='Empty', data=None,
                         matrix_world=np.eye(4, dtype=np.float32)),
               name='Object Projection', mode='AUTO')
    bare = NS(object=None, name='Object Projection', mode='AUTO')
    check('... and nothing else (a lamp, an Empty, no object at all)',
          not any(EX.object_map_props(n_, []).get('object_is_camera')
                  for n_ in (spot, empty, bare)))

    # ---- end to end: view_update with a parked export
    a = V._mesh_object('A', 21)
    lamp = V._lamp_object()
    objs = [a, lamp]
    space = NS(hidden=set())
    vp = PVm.Viewport()
    V._view_update(EN, vp, V._depsgraph(props, objs, space=space), space)
    if not check('the first view_update exports, and says camera-free',
                 vp.scene is not None
                 and getattr(vp.scene, 'camera_bound', None) is False):
        return
    v0, sc0 = vp.version, vp.scene
    calls = []
    real = EX.export_scene

    def counting(*a_, **k_):
        calls.append(1)
        return real(*a_, **k_)

    EX.export_scene = counting
    try:
        for _i in range(5):
            V._view_update(EN, vp, V._depsgraph(props, objs, [
                V._Up(cam_ob, xform=True), V._Up(V._id('Scene'))],
                space=space), space)
        check('five steps of a locked-camera orbit: no export, no new '
              'scene version (the real-time kit stays armed)',
              calls == [] and vp.version == v0 and vp.scene is sc0,
              f'{len(calls)} exports, version {v0}->{vp.version}')
        V._view_update(EN, vp, V._depsgraph(props, objs, [
            V._Up(lamp_ob, xform=True)], space=space), space)
        check('a lamp move is still the lights-only export, and the flag '
              'rides along', calls == [] and vp.version == v0 + 1
              and vp.scene is not sc0
              and getattr(vp.scene, 'camera_bound', None) is False)
        # R255 (review): the whole chain, where the flag used to be set
        # by hand -- a node that picked a camera, in a material a mesh
        # wears, through export_scene and the classifier
        FBm = V.FB
        picked = _camera_object((0.0, -3.2, 0.8))
        pnode = FBm.FakeNode('Object Projection', 'HALCYON_ObjectMapNode',
                             mode='AUTO', object=picked)
        pnode.mute = False
        pnode.inputs = [FBm.FakeSocket('Angle', 'VALUE', 45.0),
                        FBm.FakeSocket('Ortho Size', 'VALUE', 2.0)]
        pnode.outputs = [FBm.FakeSocket('Vector', 'VECTOR', (0.0, 0.0, 0.0))]
        mat = FBm.halcyon_material('Projected')
        mat.node_tree.nodes += [pnode]
        box = FBm.geometry_object(
            'Box', lambda: FBm.cube_mesh(materials=[mat]), kind='MESH')
        box.session_uid = 31
        box.data = NS(session_uid=310)

        def dgp(updates=()):
            d = V._depsgraph(props, [box, lamp], list(updates), space=space)
            d.scene.camera = picked
            return d

        vp3 = PVm.Viewport()
        V._view_update(EN, vp3, dgp(), space)
        check('a material that projects from a camera: the export says it '
              'holds one', vp3.scene is not None
              and getattr(vp3.scene, 'camera_bound', None) is True)
        calls.clear()
        v3 = vp3.version
        V._view_update(EN, vp3, dgp([V._Up(cam_ob, xform=True)]), space)
        check('with a camera-bound material the camera move exports',
              calls == [1] and vp3.version == v3 + 1)
    finally:
        EX.export_scene = real


# ------------------------------------------------------------ (L) the shaders


def _vertex_as_a_program(painters=False):
    """The vertex stage's own text as a program the GLSL front-end runs:
    its inputs become per-element uniforms, its outputs a colour."""
    _n, vert, _f, _s = RTM.mesh_program(False, painters)
    body = vert.replace('void main()\n{', '''void main()
{
    vec3 hal_b;
    float hal_tid;
    vec2 hal_zw;
    vec4 gl_Position;''', 1)
    head = '''uniform vec3 pos;
uniform vec2 hal_tc;
uniform vec4 hal_m0;
uniform vec4 hal_m1;
uniform vec4 hal_m2;
uniform vec4 hal_m3;
uniform vec4 hal_view;
uniform float hal_yflip;
out vec4 Color;
'''
    clip = head + body.rstrip().rstrip('}') + '    Color = gl_Position;\n}\n'
    bary = head + body.rstrip().rstrip('}') + \
        '    Color = vec4(hal_b, hal_tid);\n}\n'
    zw = head + body.rstrip().rstrip('}') + \
        '    Color = vec4(hal_zw, c.z, c.w);\n}\n'
    return clip, bary, zw


def _run(src, uniforms, n):
    prog, err = try_compile(src, 'GLSL')
    if prog is None:
        raise AssertionError(err)
    u = {}
    for k, v in uniforms.items():
        if hasattr(v, 'pixels') or hasattr(v, 'sample'):
            u[k] = v                  # a texture, for a sampler
            continue
        v = np.asarray(v, np.float32)
        if v.ndim == 0:
            u[k] = np.full(n, float(v), np.float32)
        elif v.ndim == 1 and v.shape[0] != n:
            u[k] = np.tile(v[None, :], (n, 1))
        elif v.ndim == 1:
            u[k] = v
        else:
            u[k] = v
    outs, _disc = prog.run(u, {}, n)
    return np.asarray(outs['Color'], np.float32).reshape(n, 4)


def test_l1_the_vertex_stage_is_the_cpu_projection():
    st = _settings()
    sc = _scene(st)
    view, _proj, vp, _eye = R.view_setup(sc, st, W, H)
    rng = np.random.default_rng(5)
    n = 400
    pos = (rng.standard_normal((n, 3)) * 2.5 + np.array([0.0, 0.0, 1.0])
           ).astype(np.float32)
    # ... a quarter of them far behind the scene, past the far plane
    # (the camera looks down its own -Z: the view matrix's third row)
    away = -np.asarray(view, np.float32)[2, :3]
    away /= np.linalg.norm(away)
    pos[::4] += away * np.float32(4.0 * float(sc.camera.clip_end))
    vp = np.asarray(vp, np.float32)
    clip_src, bary_src, zw_src = _vertex_as_a_program()
    for label, snap, shift in (('plain', 0.0, 0.0), ('snapped', 2.0, 0.0),
                               ('the Direct3D centre', 0.0, 0.5),
                               ('snapped and shifted', 1.0, 0.5)):
        uni = {'pos': pos,
               'hal_tc': np.stack([np.arange(n) // 3, np.arange(n) % 3],
                                  1).astype(np.float32),
               'hal_m0': vp[0], 'hal_m1': vp[1], 'hal_m2': vp[2],
               'hal_m3': vp[3],
               'hal_view': np.array([W, H, snap, shift], np.float32),
               'hal_yflip': 1.0}
        try:
            got = _run(clip_src, uni, n)
        except Exception:                                       # noqa: BLE001
            check(f'{label}: the vertex stage compiles and runs', False,
                  traceback.format_exc())
            continue
        clip, screen, _invw, zndc = raster.project(pos, vp, W, H, snap=snap,
                                                   pixel_shift=shift)
        front = clip[:, 3] > 1e-3
        sx = (got[:, 0] / got[:, 3] * 0.5 + 0.5) * W
        sy = (got[:, 1] / got[:, 3] * 0.5 + 0.5) * H
        err = max(float(np.abs(sx - screen[:, 0])[front].max()),
                  float(np.abs(sy - screen[:, 1])[front].max()))
        check(f'{label}: a vertex lands where core/raster.project puts it',
              int(front.sum()) > n // 2 and err < 2e-3, f'{err:.2e} px')
        zw = _run(zw_src, uni, n)
        zerr = float(np.abs(zw[:, 0] / zw[:, 1] - zndc)[front].max())
        check(f'{label}: ... at the same depth', zerr < 1e-4, f'{zerr:.2e}')
        # R255 (review): the sample must HOLD vertices past the far
        # plane for this to say anything -- it held none, and the stage
        # passed with its clamp taken out
        past = front & (clip[:, 2] > clip[:, 3])
        check(f'{label}: ... never past the far plane (the CPU has none)',
              int(past.sum()) >= 20
              and bool((got[:, 2] <= got[:, 3] + 1e-6)[front].all())
              and np.array_equal(got[past, 2], got[past, 3])
              and bool((zw[past, 0] > zw[past, 1]).all()),
              f'{int(past.sum())} vertices past it')
    uni['hal_yflip'] = -1.0
    flipped = _run(clip_src, uni, n)
    uni['hal_yflip'] = 1.0
    plain = _run(clip_src, uni, n)
    check('the calibrated flip mirrors y and nothing else',
          np.array_equal(flipped[:, 1], -plain[:, 1])
          and np.array_equal(flipped[:, (0, 2, 3)], plain[:, (0, 2, 3)]))
    bary = _run(bary_src, uni, n)
    want = np.eye(3, dtype=np.float32)[np.arange(n) % 3]
    check('each corner carries its one-hot barycentric and its triangle',
          np.array_equal(bary[:, :3], want)
          and np.array_equal(bary[:, 3], (np.arange(n) // 3).astype(
              np.float32)))


def _fragment_as_a_program():
    """The ids pass's fragment stage as a program the GLSL front-end
    runs: its inputs become per-element uniforms, the depth it writes a
    colour channel."""
    frag_head = """uniform vec2 hal_zw;
uniform vec3 hal_b;
uniform float hal_tid;
uniform float hal_zq;
uniform float hal_zs;
out vec4 Color;
"""
    _n, _v, frag, _s = RTM.mesh_program(False, False)
    return frag_head + frag.replace('void main()\n{', """void main()
{
    float gl_FragDepth;""", 1).rstrip().rstrip('}') + \
        '    Color = vec4(gl_FragDepth, Color.w, Color.x, Color.z);\n}\n'


def _depth_written(zn, bits, zs, clamp=True):
    """What the fragment stage must write for ndc depths `zn`: the
    statement of core/raster.quantize_depth (round half to even on the
    buffer's steps), scaled. float32, one operation per statement.
    `clamp=False` leaves out the stage's last clamp (the CPU's own,
    unbounded depth, for its order)."""
    d = np.asarray(zn, np.float32) * np.float32(0.5) + np.float32(0.5)
    steps = np.float32(RTM.zq_steps(bits))
    if steps > 0.0:
        d = np.round(d * steps) / steps
    d = d * np.float32(zs)
    return np.clip(d, np.float32(0.0), np.float32(1.0)) if clamp else d


def test_l2_the_fragment_depth_is_the_z_buffers_own_rounding():
    src = _fragment_as_a_program()
    rng = np.random.default_rng(9)
    n = 4000
    z = (rng.random(n) * 2.4 - 1.2).astype(np.float32)   # past both planes
    w = (rng.random(n) * 9.0 + 0.5).astype(np.float32)
    bx = rng.random(n).astype(np.float32) * 0.5
    by = rng.random(n).astype(np.float32) * 0.5
    wide = (np.random.default_rng(10).random(400000) * 2.0 - 1.0).astype(
        np.float32)
    for bits in (8, 16, 24, 32):
        if bits < 32:
            # ... and depths that land EXACTLY half way between two
            # steps, where the rounding rules part (w = 1 for these)
            t = (wide * np.float32(0.5) + np.float32(0.5)) \
                * np.float32(RTM.zq_steps(bits))
            half = wide[(t - np.floor(t)) == np.float32(0.5)][:n // 4]
            z[:half.size] = half
            w[:half.size] = 1.0
        uni = {'hal_zw': np.stack([z * w, w], 1),
               'hal_b': np.stack([bx, by, 1.0 - bx - by], 1),
               'hal_tid': np.arange(n, dtype=np.float32) + 0.2,
               'hal_zq': RTM.zq_steps(bits), 'hal_zs': 0.5}
        try:
            got = _run(src, uni, n)
        except Exception:                                       # noqa: BLE001
            check(f'{bits} bits: the fragment stage compiles and runs',
                  False, traceback.format_exc())
            continue
        zn = (z * w) / w
        # R255 (review): to the BIT. This check allowed 1.2 steps at 8
        # and 16 bits and 33 at 24, and passed a stage that truncated,
        # one that rounded up, and the shipped one, whose floor(x + 0.5)
        # is a step off the CPU's round-half-to-even wherever x + 0.5 is
        # not exact (four depths in ten at 24 bits)
        want = _depth_written(zn, bits, 0.5)
        off = int((got[:, 0] != want).sum())
        check(f'{bits} bits: the depth written is quantize_depth\'s, halved, '
              'to the bit', off == 0, f'{off} of {n} differ')
        if bits < 32:
            # (a fragment in front of the near plane does not exist: the
            # hardware clips it, and the stage's clamp is all it is owed)
            near = zn >= -1.0
            steps = np.float64(RTM.zq_steps(bits))
            cpu = np.round((np.asarray(raster.quantize_depth(zn, bits),
                                       np.float64) * 0.5 + 0.5) * steps)
            mine = np.round(np.asarray(got[:, 0], np.float64) * 2.0 * steps)
            check(f'{bits} bits: ... the very step core/raster rounds to',
                  int(near.sum()) > n // 2
                  and np.array_equal(cpu[near], mine[near]),
                  f'{int((cpu != mine)[near].sum())} of {int(near.sum())} '
                  'on another step')
        check(f'{bits} bits: ... ordered as the surfaces are',
              bool((np.diff(got[np.argsort(zn), 0]) >= 0.0).all()))
        check(f'{bits} bits: the triangle id rounds to itself',
              np.array_equal(got[:, 1], np.arange(n, dtype=np.float32)))
    check('32 bits rounds nothing', RTM.zq_steps(32) == 0.0
          and RTM.zq_steps(16) == 65535.0 and RTM.zq_steps(1) == 3.0)


def test_l3_the_four_programs_pass_the_drivers_interface_rules():
    with fakedevice.installed() as dev:
        for lin in (False, True):
            for painters in (False, True):
                name, vert, frag, spec = RTM.mesh_program(lin, painters)
                sh, err = device.compile_mesh(name, vert, frag, spec)
                check(f'{name}: every name used is declared, and read',
                      sh is not None, str(err))
                check(f'{name}: no declarations in the text (CreateInfo '
                      'writes them)',
                      not re.search(r'^\s*(uniform|in|out|layout)\b',
                                    vert + frag, re.M))
                # in the order the door declares them, each aligned as
                # Blender's own size estimate aligns it (a float to 4
                # bytes, a vec2 to 8, a vec3 or vec4 to 16)
                pcs = 0
                for k, size, align in (('floats', 4, 4), ('vec2', 8, 8),
                                       ('vec3', 12, 16), ('vec4', 16, 16)):
                    for _c in spec.get(k, ()):
                        pcs = -(-pcs // align) * align + size
                pcs = -(-pcs // 16) * 16
                check(f'{name}: its push constants fit the 128 bytes every '
                      'backend guarantees', pcs <= 128, f'{pcs} bytes')
        check('the fake knows the four by name',
              sorted(RTM.MESH_PROGRAMS) == ['HAL_RT_IDS', 'HAL_RT_IDS_P',
                                            'HAL_RT_LIN', 'HAL_RT_LIN_P']
              and len(dev.mesh['compiles']) == 4)
        name, vert, frag, spec = RTM.mesh_program(False, False)
        bad = dict(spec, vec4=[v for v in spec['vec4'] if v != 'hal_view'])
        sh, err = device.compile_mesh(name + '_X', vert, frag, bad)
        check('the fake refuses a source that uses an undeclared name',
              sh is None and 'hal_view' in str(err), str(err))


def test_l4_the_present_pass_seals_what_the_screen_is_given():
    prog_src = RTM.PRESENT.replace('in vec2 vUV;', 'uniform vec2 vUV;')
    prog, err = try_compile(prog_src, 'GLSL')
    if not check('the present pass compiles', prog is not None, str(err)):
        return
    with fakedevice.installed():
        sh, err = device.compile_dynamic('HAL_RT_PRESENT', RTM.PRESENT,
                                         RTM._PRESENT_SPEC)
        src = device.Target(4, 2)
        src.pixels = np.array(
            [[[0.25, 0.5, 0.75, 0.0], [np.nan, 1.0, 2.0, 0.3],
              [np.inf, -np.inf, 0.0, 7.0], [1e9, -1e9, 70000.0, 1.0]],
             [[0.0, 0.0, 0.0, 0.0], [65504.0, -65504.0, 3.0, 0.5],
              [-0.5, 0.125, 1.5, 2.0], [1.0, 1.0, 1.0, 1.0]]], np.float32)
        out = device.Target(4, 2)
        got = device.draw_many(
            [(sh, {}, {'source': device.target_texture(src)}, out, 'NONE',
              False, None)], read=out)
    want = np.array(
        [[[0.25, 0.5, 0.75, 1.0], [0.0, 1.0, 2.0, 1.0],
          [1.0, 0.0, 0.0, 1.0], [65504.0, -65504.0, 65504.0, 1.0]],
         [[0.0, 0.0, 0.0, 1.0], [65504.0, -65504.0, 3.0, 1.0],
          [-0.5, 0.125, 1.5, 1.0], [1.0, 1.0, 1.0, 1.0]]], np.float32)
    check('texel for texel, NaN and infinities scrubbed as the worker '
          'scrubs them, alpha one, inside the half-float range',
          np.array_equal(got, want), str(got.reshape(-1, 4)[:4].tolist()))
    check('the range is the largest half float',
          float(np.float16(65504.0)) == 65504.0
          and not np.isfinite(np.float16(65520.0)))


# The geometry door has three bodies only a real Blender runs --
# device._compile_mesh_miss, mesh_batch's build and _draw_mesh_impl: the
# fake device swaps the three doors whole. Until a driver draws them, what
# CAN be held is that they ask Blender only for what Blender takes.

_L5_ATTR_TYPES = ('FLOAT', 'VEC2', 'VEC3', 'VEC4', 'MAT3', 'MAT4', 'UINT',
                  'UVEC2', 'UVEC3', 'UVEC4', 'INT', 'IVEC2', 'IVEC3',
                  'IVEC4', 'BOOL')
_L5_WIDTH = {'FLOAT': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
_L5_PRIMS = ('POINTS', 'LINES', 'TRIS', 'LINE_STRIP', 'LINE_LOOP',
             'TRI_STRIP', 'TRI_FAN', 'LINES_ADJ', 'TRIS_ADJ',
             'LINE_STRIP_ADJ')


#: R255 (second review): the texts of the four geometry programs (vertex,
#: NUL, fragment) and of the present pass that the Khronos reference
#: compiler compiled and linked (test_l6), by SHA-1
GLSL_COMPILED = {
    'HAL_RT_IDS': 'a5d3ffdf55a619ce83f24b926010b201cc33ef3a',
    'HAL_RT_IDS_P': '4c1055940b887a97b2f7c8d7a61cf0547efa55d9',
    'HAL_RT_LIN': 'c23e614f90d6c9793bb9ae583b8357be7f70a735',
    'HAL_RT_LIN_P': '4fe874025ac3848932860e52d718527e692c55d3',
    'HAL_RT_PRESENT': 'ef6fb46f721e16ee0704e8efb06d04a005c8e684',
}


def test_l6_every_stage_of_the_four_programs_runs_in_the_front_end():
    """A geometry pass is drawn on the fake device by a NumPy stand-in
    chosen by the program's NAME, so its text is only ever read where a
    test hands it to the GLSL front-end -- and tests l1 and l2 hand over
    one program's stages. The Painter's tail, the Painter's fragment and
    the screen-linear output were parsed by nothing: eight defects at
    once, two of them syntax errors, passed every check of the suite."""
    from ..gpu.shade import RedTexture
    # ---- the fake device refuses what the front-end refuses
    with fakedevice.installed():
        name, vert, frag, spec = RTM.mesh_program(False, True)
        bad = vert.replace('int side = int(hal_oside + 0.5);',
                           'int side = int(hal_oside + 0.5;')
        sh, err = device.compile_mesh(name + '_T', bad, frag, spec)
        check("a typo in the Painter's vertex tail is refused at the door",
              bad != vert and sh is None
              and 'vertex stage does not compile' in str(err), str(err))
        name, vert, frag, spec = RTM.mesh_program(True, False)
        bad = frag.replace('floor(hal_tid + 0.5))', 'floor(hal_tid + 0.5)')
        sh, err = device.compile_mesh(name + '_T', vert, bad, spec)
        check('... and so is one in the screen-linear fragment',
              bad != frag and sh is None
              and 'fragment stage does not compile' in str(err), str(err))
    rng = np.random.default_rng(21)
    # ---- the Painter's vertex stage: each triangle's key, fetched
    # row-major as Kit._order packs it; a polygon the table does not draw
    # leaves the clip volume whole
    n, side = 12, 4
    order = (np.arange(side * side, dtype=np.float32).reshape(side, side)
             + 1.0) / 32.0
    order[1, 2] = -1.0                              # triangle 6
    pos = (rng.random((n, 3)) * 1.6 - 0.8).astype(np.float32)
    eye = np.eye(4, dtype=np.float32)
    for lin in (False, True):
        name, vert, frag, spec = RTM.mesh_program(lin, True)
        vsrc, _f = fakedevice.mesh_stage_programs(
            vert, frag, spec, vertex_out='vec4(gl_Position.xyz, hal_key)')
        uni = {'pos': pos,
               'hal_tc': np.stack([np.arange(n), np.arange(n) % 3],
                                  1).astype(np.float32),
               'hal_m0': eye[0], 'hal_m1': eye[1], 'hal_m2': eye[2],
               'hal_m3': eye[3],
               'hal_view': np.array([W, H, 0.0, 0.0], np.float32),
               'hal_yflip': 1.0, 'hal_oside': float(side),
               'hal_order': RedTexture(order)}
        try:
            got = _run(vsrc, uni, n)
        except Exception:                                       # noqa: BLE001
            check(f'{name}: the vertex stage compiles and runs', False,
                  traceback.format_exc())
            continue
        keys = order.reshape(-1)[:n]
        drawn = keys >= 0.0
        check(f"{name}: every triangle is handed its own polygon's key",
              np.array_equal(got[:, 3], keys), str(got[:, 3]))
        check(f'{name}: a polygon the ordering table drops leaves the clip '
              'volume, the others stand where the projection puts them',
              np.array_equal(got[~drawn, :3],
                             np.full((int((~drawn).sum()), 3), 2.0,
                                     np.float32))
              and int((~drawn).sum()) == 1
              and np.array_equal(got[drawn, :3], pos[drawn]))
    # ---- (second review) ... and under the scene's OWN projection, with
    # test_l1's sample: the identity rows above never look at the
    # position's w, and no vertex of theirs is past the far plane, so the
    # Painter's tail could lose its far clamp (the hardware then clips
    # what the CPU, which has no far clip, draws) or its w (no
    # perspective divide in any Painter's frame) and nothing noticed
    st = _settings()
    sc = _scene(st)
    view, _proj, vp, _eye = R.view_setup(sc, st, W, H)
    vp = np.asarray(vp, np.float32)
    rng5 = np.random.default_rng(5)
    n = 400
    pos = (rng5.standard_normal((n, 3)) * 2.5 + np.array([0.0, 0.0, 1.0])
           ).astype(np.float32)
    away = -np.asarray(view, np.float32)[2, :3]
    away /= np.linalg.norm(away)
    pos[::4] += away * np.float32(4.0 * float(sc.camera.clip_end))
    side = 12
    order = (np.arange(side * side, dtype=np.float32).reshape(side, side)
             + 1.0) / 256.0
    clip, screen, _invw, _zndc = raster.project(pos, vp, W, H, snap=0.0,
                                                pixel_shift=0.0)
    front = clip[:, 3] > 1e-3
    past = front & (clip[:, 2] > clip[:, 3])
    for lin in (False, True):
        name, vert, frag, spec = RTM.mesh_program(lin, True)
        vsrc, _f = fakedevice.mesh_stage_programs(vert, frag, spec)
        uni = {'pos': pos,
               'hal_tc': np.stack([np.arange(n) // 3, np.arange(n) % 3],
                                  1).astype(np.float32),
               'hal_m0': vp[0], 'hal_m1': vp[1], 'hal_m2': vp[2],
               'hal_m3': vp[3],
               'hal_view': np.array([W, H, 0.0, 0.0], np.float32),
               'hal_yflip': 1.0, 'hal_oside': float(side),
               'hal_order': RedTexture(order)}
        try:
            got = _run(vsrc, uni, n)
        except Exception:                                       # noqa: BLE001
            check(f"{name}: the vertex stage runs under the scene's "
                  'projection', False, traceback.format_exc())
            continue
        sx = (got[:, 0] / got[:, 3] * 0.5 + 0.5) * W
        sy = (got[:, 1] / got[:, 3] * 0.5 + 0.5) * H
        err = max(float(np.abs(sx - screen[:, 0])[front].max()),
                  float(np.abs(sy - screen[:, 1])[front].max()))
        werr = float(np.abs(got[:, 3] - clip[:, 3])[front].max())
        check(f"{name}: under the scene's projection a vertex lands where "
              'core/raster.project puts it, at the clip w',
              int(front.sum()) > n // 2 and err < 2e-3 and werr < 1e-4,
              f'{err:.2e} px, w {werr:.2e}')
        check(f'{name}: ... never past the far plane (the CPU has none)',
              int(past.sum()) >= 20
              and bool((got[:, 2] <= got[:, 3] + 1e-6)[front].all())
              and np.array_equal(got[past, 2], got[past, 3]),
              f'{int(past.sum())} vertices past it')
    # ---- the four fragment stages: what they write, to the bit
    m = 300
    b = rng.random((m, 3)).astype(np.float32)
    tid = np.arange(m, dtype=np.float32)
    z = (rng.random(m) * 2.2 - 1.0).astype(np.float32)
    w = (rng.random(m) * 9.0 + 0.5).astype(np.float32)
    key = rng.random(m).astype(np.float32)
    for lin in (False, True):
        for painters in (False, True):
            name, vert, frag, spec = RTM.mesh_program(lin, painters)
            _v, plain = fakedevice.mesh_stage_programs(vert, frag, spec)
            _v, deep = fakedevice.mesh_stage_programs(
                vert, frag, spec,
                fragment_tail='    Color = vec4(gl_FragDepth);\n')
            uni = {'hal_b': b, 'hal_tid': tid + 0.2}
            if painters:
                uni['hal_key'] = key
                want_d = key
            else:
                uni.update(hal_zw=np.stack([z * w, w], 1),
                           hal_zq=RTM.zq_steps(24), hal_zs=0.5)
                want_d = _depth_written((z * w) / w, 24, 0.5)
            try:
                got = _run(plain, uni, m)
                depth = _run(deep, uni, m)[:, 0]
            except Exception:                                   # noqa: BLE001
                check(f'{name}: the fragment stage compiles and runs',
                      False, traceback.format_exc())
                continue
            want = b if lin else np.stack(
                [b[:, 0], b[:, 1], np.float32(1.0) - b[:, 0] - b[:, 1]], 1)
            check(f'{name}: the fragment writes '
                  + ('the screen-linear corner weights'
                     if lin else 'the barycentrics, the third from the '
                     'other two') + ' and the triangle id',
                  np.array_equal(got[:, :3], want)
                  and np.array_equal(got[:, 3], tid))
            check(f'{name}: ... at '
                  + ("its polygon's key" if painters
                     else "the z-buffer's own depth"),
                  np.array_equal(depth, want_d))
    # ---- R255 (second review): what a REAL compiler says. The front-end
    # above checks names and grammar and no types -- a float initialising
    # an int, texelFetch without its lod pass it and compute the same
    # numbers in NumPy -- and it used to repair an unclosed main itself.
    # The stand-in's door takes the text as it stands now:
    name, vert, frag, spec = RTM.mesh_program(False, True)
    for label, v2, f2 in (
            ('a main that is never closed', vert.rstrip()[:-1], frag),
            ('one closing brace too many', vert, frag.rstrip() + '\n}\n'),
            ("a vertex stage that writes the fragment's output",
             vert.replace('hal_tid = hal_tc.x;',
                          'hal_tid = hal_tc.x; Color = vec4(1.0);'), frag)):
        err = fakedevice.mesh_frontend_error(name + '_T', v2, f2, spec)
        check(f'{label} is refused at the door',
              (v2, f2) != (vert, frag) and err is not None, str(err)[:120])
    # ... and the five texts are the ones the Khronos reference compiler
    # (glslangValidator 15.1) compiled and linked, under OpenGL 4.30 and
    # under Vulkan 4.50 rules, with the declarations a CreateInfo writes
    # (fakedevice.mesh_glsl). No driver has compiled them; this is the
    # nearest thing a machine without one can say. An edit changes a
    # digest: compile the new text (any system's `glslang-tools`), then
    # write the new digest here
    # (second review: the digest is of the texts AS A COMPILER IS HANDED
    # THEM -- the stage interface with its interpolation qualifiers, the
    # attributes, the push constants and the depth-write qualifier
    # included. Over the two stage texts alone, hal_b declared flat or
    # hal_zw screen-linear changed nothing anything checked.)
    digests = {}
    iface = {}
    for lin in (False, True):
        for painters in (False, True):
            name, vert, frag, spec = RTM.mesh_program(lin, painters)
            v2, f2 = fakedevice.mesh_glsl(vert, frag, spec)
            digests[name] = hashlib.sha1(
                (v2 + '\0' + f2).encode('utf-8')).hexdigest()
            iface[name] = tuple(tuple(m) for m in spec['interface'])
    depth = (('smooth', 'VEC2', 'hal_zw'),)
    key = (('flat', 'FLOAT', 'hal_key'),)
    tid = (('flat', 'FLOAT', 'hal_tid'),)
    check('the interface, each member by its own interpolation: the '
          'barycentrics perspective-correct (screen-linear in the LIN '
          'programs), the triangle id and the polygon key flat, the depth '
          'pair perspective-correct',
          iface == {
              'HAL_RT_IDS': (('smooth', 'VEC3', 'hal_b'),) + tid + depth,
              'HAL_RT_IDS_P': (('smooth', 'VEC3', 'hal_b'),) + tid + key,
              'HAL_RT_LIN': (('no_perspective', 'VEC3', 'hal_b'),) + tid
              + depth,
              'HAL_RT_LIN_P': (('no_perspective', 'VEC3', 'hal_b'),) + tid
              + key}, str(iface))
    digests['HAL_RT_PRESENT'] = hashlib.sha1(
        RTM.PRESENT.encode('utf-8')).hexdigest()
    check('the geometry programs and the present pass are the texts the '
          'reference compiler took', digests == GLSL_COMPILED,
          str({k: v for k, v in digests.items()
               if GLSL_COMPILED.get(k) != v}))
    if fakedevice.glsl_reference_compiler() is None:
        note('no GLSL reference compiler (glslangValidator) on this '
             'machine: the five texts are held by digest alone')
        return
    for lin in (False, True):
        for painters in (False, True):
            name, vert, frag, spec = RTM.mesh_program(lin, painters)
            for rules, vulkan in (('OpenGL 4.30', False),
                                  ('Vulkan 4.50', True)):
                v2, f2 = fakedevice.mesh_glsl(vert, frag, spec, vulkan)
                err = fakedevice.reference_compile(
                    {'vert': v2, 'frag': f2}, vulkan)
                check(f'{name}: the reference compiler takes both stages '
                      f'under {rules} rules', err is None, str(err)[:200])
    err = fakedevice.reference_compile(
        {'frag': '#version 430\n' + RTM.PRESENT})
    check('the present pass: the reference compiler takes it', err is None,
          str(err)[:200])
    name, vert, frag, spec = RTM.mesh_program(False, True)
    for label, v2, f2 in (
            ('a float initialising an int',
             vert.replace('int ti = int(hal_tc.x + 0.5);',
                          'int ti = hal_tc.x + 0.5;'), frag),
            ('texelFetch without its lod',
             vert.replace('ivec2(ti % side, ti / side), 0)',
                          'ivec2(ti % side, ti / side))'), frag),
            ('a vec4 initialising a float', vert,
             frag.replace('gl_FragDepth = hal_key;',
                          'float d = vec4(hal_key); gl_FragDepth = d;'))):
        v3, f3 = fakedevice.mesh_glsl(v2, f2, spec)
        err = fakedevice.reference_compile({'vert': v3, 'frag': f3})
        vsrc, fsrc = fakedevice.mesh_stage_programs(v2, f2, spec)
        lets = all(try_compile(src, 'GLSL')[0] is not None
                   for src in (vsrc, fsrc))
        door = fakedevice.mesh_frontend_error(name + '_T', v2, f2, spec)
        check(f'{label}: the reference compiler refuses what the '
              "front-end lets through, and so does the stand-in's door",
              (v2, f2) != (vert, frag) and err is not None and lets
              and door is not None and 'reference compiler' in door,
              f'{str(err)[:90]} / {str(door)[:60]}')


def _strict_gpu(log):
    """Blender's `gpu` module as far as the geometry door reaches it,
    taking ONLY what Blender's own source takes: the method names, the
    argument order, the keyword-only arguments and the enum strings of
    source/blender/python/gpu/gpu_py_shader_create_info.cc,
    gpu_py_state.cc, gpu_py_framebuffer.cc and gpu_py_offscreen.cc (read
    for this round, on Blender's main branch). Anything else raises, as
    it does there. `batch_for_shader` stands in by the shape the
    full-screen door has always called it with -- a primitive word,
    per-vertex rows by attribute name, one length -- its file was not
    among those read. Returns (modules, state, Offscreen); `log`
    collects what the door asked for."""

    def enum(value, allowed, what):
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f'{what}: {value!r} is not one of {allowed}')
        return value

    def flag(value, what):
        if not isinstance(value, (bool, int)):
            raise TypeError(f'{what}: expected a bool, not {value!r}')
        return bool(value)

    class Iface:
        def __init__(self, name):
            if not isinstance(name, str):
                raise TypeError('GPUStageInterfaceInfo.__new__: a str')
            self.name, self.members = name, []

        def _add(self, interp, kind, name):
            enum(kind, _L5_ATTR_TYPES, f'{interp}: type')
            if not isinstance(name, str):
                raise TypeError(f'{interp}: the name is a str')
            self.members.append((interp, kind, name))

        def smooth(self, type, name):                 # noqa: A002
            self._add('smooth', type, name)

        def flat(self, type, name):                   # noqa: A002
            self._add('flat', type, name)

        def no_perspective(self, type, name):         # noqa: A002
            self._add('no_perspective', type, name)

    class Info:
        def __init__(self):
            self.vin, self.vout, self.fout = [], [], []
            self.samplers, self.constants = [], []
            self.depth, self.vsrc, self.fsrc = 'UNCHANGED', None, None

        def vertex_in(self, slot, type, name):        # noqa: A002
            self.vin.append((int(slot), enum(type, _L5_ATTR_TYPES,
                                             'vertex_in'), str(name)))

        def vertex_out(self, interface):
            if not isinstance(interface, Iface):
                raise TypeError('vertex_out: a GPUStageInterfaceInfo')
            self.vout.append(interface)

        def fragment_out(self, slot, type, name, *, blend='NONE'):  # noqa
            enum(blend, ('NONE',), 'fragment_out blend (the door asks none)')
            self.fout.append((int(slot), enum(type, _L5_ATTR_TYPES,
                                              'fragment_out'), str(name)))

        def sampler(self, slot, type, name):          # noqa: A002
            enum(type, ('FLOAT_BUFFER', 'FLOAT_1D', 'FLOAT_1D_ARRAY',
                        'FLOAT_2D', 'FLOAT_2D_ARRAY', 'FLOAT_3D',
                        'FLOAT_CUBE', 'FLOAT_CUBE_ARRAY'), 'sampler')
            self.samplers.append((int(slot), str(name)))

        def push_constant(self, type, name, size=0):  # noqa: A002
            self.constants.append((enum(type, _L5_ATTR_TYPES,
                                        'push_constant'), str(name)))

        def depth_write(self, value):
            self.depth = enum(value, ('UNCHANGED', 'ANY', 'GREATER',
                                      'LESS'), 'depth_write')

        def vertex_source(self, source):
            self.vsrc = str(source)

        def fragment_source(self, source):
            self.fsrc = str(source)

    class Shader:
        def __init__(self, info):
            if not isinstance(info, Info) or None in (info.vsrc, info.fsrc):
                raise ValueError('create_from_info: both stages, please')
            self.info = info

        def bind(self):
            st['shader'] = self

        def attrs_info_get(self):
            return tuple((name, kind) for _slot, kind, name in self.info.vin)

        def uniform_float(self, name, value):
            kinds = {n: k for k, n in self.info.constants}
            if name not in kinds:
                raise ValueError('GPUShader.uniform_float: uniform '
                                 f'{name} not found')
            got = len(value) if isinstance(value, (tuple, list)) else 1
            if got != _L5_WIDTH[kinds[name]]:
                raise ValueError(f'uniform {name}: {kinds[name]} given '
                                 f'{got} value(s)')
            log.append(('uniform', name, got))

        def uniform_sampler(self, name, texture):
            if name not in [n for _s, n in self.info.samplers]:
                raise ValueError('GPUShader.uniform_sampler: uniform '
                                 f'{name} not found')
            log.append(('sampler', name))

    st = {'depth_test': 'NONE', 'depth_mask': False, 'cull': 'NONE',
          'front_cw': False, 'blend': 'ALPHA', 'scissor': True,
          'bound': None, 'shader': None, 'lists_only': False,
          'draw_raises': False}

    class Framebuffer:
        def clear(self, *, color=None, depth=None, stencil=None):
            if st['bound'] is None:
                # Blender returns NULL here with no error set
                raise SystemError('clear on a framebuffer that is not bound')
            if color is not None and len(tuple(color)) not in (3, 4):
                raise ValueError('clear: a colour of 3 or 4 floats')
            log.append(('clear', None if color is None else tuple(color),
                        depth, dict(st)))

    class Offscreen:
        def bind(self):
            import contextlib

            @contextlib.contextmanager
            def _bound(off=self):
                st['bound'] = off
                try:
                    yield off
                finally:
                    st['bound'] = None
            return _bound()

    class Batch:
        def __init__(self, shader, content):
            self.shader, self.content = shader, content

        def draw(self, shader=None):
            if st['draw_raises']:
                raise RuntimeError('the driver lost the device')
            log.append(('draw', dict(st), shader, self))

    def batch_for_shader(shader, type, content, *, indices=None):  # noqa
        enum(type, _L5_PRIMS, 'batch_for_shader type')
        want = dict(shader.attrs_info_get())
        if sorted(content) != sorted(want):
            raise ValueError(f'attributes {sorted(content)} for a shader '
                             f'that reads {sorted(want)}')
        counts = set()
        for name, data in content.items():
            if st['lists_only'] and not isinstance(data, list):
                raise TypeError('attr_fill: a sequence, please')
            counts.add(len(data))
            if len(data[0]) != _L5_WIDTH[want[name]]:
                raise ValueError(f'{name}: {want[name]} given rows of '
                                 f'{len(data[0])}')
            if not isinstance(data, list):
                view = memoryview(data)           # the buffer protocol
                if view.format != 'f' or not view.c_contiguous:
                    raise ValueError(f'{name}: not a float32 block')
        if len(counts) != 1:
            raise ValueError("Length mismatch for 'content' values")
        return Batch(shader, content)

    gpu = types.ModuleType('gpu')
    gpu.types = types.SimpleNamespace(GPUShaderCreateInfo=Info,
                                      GPUStageInterfaceInfo=Iface)
    gpu.shader = types.SimpleNamespace(create_from_info=Shader)
    gpu.state = types.SimpleNamespace(
        depth_test_set=lambda mode: st.__setitem__('depth_test', enum(
            mode, ('NONE', 'ALWAYS', 'LESS', 'LESS_EQUAL', 'EQUAL',
                   'GREATER', 'GREATER_EQUAL'), 'depth_test_set')),
        depth_mask_set=lambda value: st.__setitem__(
            'depth_mask', flag(value, 'depth_mask_set')),
        depth_mask_get=lambda: st['depth_mask'],
        face_culling_set=lambda culling: st.__setitem__('cull', enum(
            culling, ('NONE', 'FRONT', 'BACK'), 'face_culling_set')),
        front_facing_set=lambda invert: st.__setitem__(
            'front_cw', flag(invert, 'front_facing_set')),
        scissor_test_set=lambda enable: st.__setitem__(
            'scissor', flag(enable, 'scissor_test_set')),
        blend_set=lambda mode: st.__setitem__('blend', enum(
            mode, ('NONE', 'ALPHA', 'ALPHA_PREMULT', 'ADDITIVE',
                   'ADDITIVE_PREMULT', 'MULTIPLY', 'SUBTRACT', 'INVERT'),
            'blend_set')),
        active_framebuffer_get=Framebuffer)
    batch = types.ModuleType('gpu_extras.batch')
    batch.batch_for_shader = batch_for_shader
    extras = types.ModuleType('gpu_extras')
    extras.batch = batch
    return ({'gpu': gpu, 'gpu_extras': extras, 'gpu_extras.batch': batch},
            st, Offscreen)


def test_l7_the_passes_of_a_frame_compile_where_a_real_compiler_is():
    """Halcyon's own GLSL front-end is the grammar every twin is proven
    in, and it checks no types and no redeclared local; a driver's
    compiler refuses both, and a refused pass is a frame on the CPU (or
    worse: the 1.91.0 field log). Where the Khronos reference compiler
    is installed, every full-screen pass the fifteen looks of the replay
    matrix generate -- materials at every rate, the sky, the post chain,
    the present pass -- is handed to it. (At the time of writing it took
    all 185 texts the 121 presets generate, too.)"""
    texts = {}
    real_cd = fakedevice.Device.compile_dynamic
    real_cs = fakedevice.Device.compile_stage

    def dynamic(self, name, fragment, spec):
        texts.setdefault(str(fragment), str(name))
        return real_cd(self, name, fragment, spec)

    def stage(self, name, fragment, vertex=None):
        texts.setdefault(str(fragment), str(name))
        return real_cs(self, name, fragment, vertex)

    fakedevice.Device.compile_dynamic = dynamic
    fakedevice.Device.compile_stage = stage
    try:
        for row in MATRIX:
            st = _settings(**row[1])
            sc = _scene(st)
            if len(row) > 2:
                row[2](sc)
            with fakedevice.installed():
                kit, _why, _out, _ref = _armed(sc, st)
                if kit is not None:
                    kit.release()
    finally:
        fakedevice.Device.compile_dynamic = real_cd
        fakedevice.Device.compile_stage = real_cs
    check('the looks of the matrix generate passes to compile',
          len(texts) >= 20, f'{len(texts)} distinct texts')
    twice = sorted({name for text, name in texts.items()
                    for local in re.findall(
                        r'^    float (hal_alpha|hal_spx|hal_spy|hal_sthr)\b',
                        text, re.M)
                    if len(re.findall(r'^    float ' + local + r'\b', text,
                                      re.M)) > 1})
    check('no pass declares a Screen Door local twice at the top of main',
          not twice, str(twice))
    if fakedevice.glsl_reference_compiler() is None:
        note('no GLSL reference compiler (glslangValidator) on this '
             f'machine: {len(texts)} generated passes were not compiled')
        return
    refused = []
    for text, name in texts.items():
        src = text if re.search(r'^\s*#version', text, re.M) \
            else '#version 430\n' + text
        err = fakedevice.reference_compile({'frag': src})
        if err is not None:
            refused.append(f'{name}: {err[:140]}')
    check(f'the reference compiler takes every one of the {len(texts)} '
          'passes', not refused, '; '.join(refused[:3]))


def test_l5_the_doors_real_bodies_ask_blender_only_for_what_it_takes():
    log = []
    mods, st, Offscreen = _strict_gpu(log)
    absent = object()
    saved_mods = {k: sys.modules.get(k, absent) for k in mods}
    saved_probe = {k: device._STATE.get(k, absent)
                   for k in ('checked', 'available', 'reason')}
    saved_batches = device._STATE.get('mesh_batches', absent)
    saved_mesh = dict(device.LAST_MESH)
    grave = len(device._SCREEN_GRAVE)
    read_grave = len(device._GRAVEYARD)
    keys, shaders = [], []
    try:
        sys.modules.update(mods)
        device._STATE.update(checked=True, available=True,
                             reason='a stand-in driver')
        device._STATE['mesh_batches'] = {}
        for lin in (False, True):
            for painters in (False, True):
                name, vert, frag, spec = RTM.mesh_program(lin, painters)
                key = ('mesh', name + '_L5', hash(vert), hash(frag))
                keys.append(key)
                shader, err = device._compile_mesh_miss(key, name, vert,
                                                        frag, spec)
                if not check(f'{name}: Blender takes every CreateInfo call '
                             'the door makes', shader is not None, str(err)):
                    continue
                shaders.append(shader)
                info = shader.info
                check(f'{name}: the position and the corner tag at slots '
                      '0 and 1',
                      info.vin == [(0, 'VEC3', 'pos'), (1, 'VEC2', 'hal_tc')],
                      str(info.vin))
                members = [m for i in info.vout for m in i.members]
                check(f'{name}: the interface, each member by its own '
                      'interpolation',
                      members == [tuple(m) for m in spec['interface']]
                      and ('no_perspective' in [m[0] for m in members])
                      == lin and ('flat', 'FLOAT', 'hal_tid') in members,
                      str(members))
                check(f'{name}: one colour out, and the depth declared '
                      'written',
                      info.fout == [(0, 'VEC4', 'Color')]
                      and info.depth == 'ANY' and 'gl_FragDepth' in frag)
                want_pc = ([('FLOAT', n) for n in spec['floats']]
                           + [('VEC4', n) for n in spec['vec4']])
                check(f'{name}: every push constant and sampler declared '
                      'once',
                      sorted(info.constants) == sorted(want_pc)
                      and [n for _s, n in info.samplers]
                      == list(spec['samplers']), str(info.constants))
                check(f'{name}: the compiled shader is kept under its key',
                      device._STATE['shaders'].get(key) is shader)

                # --- the batch: two triangles, six vertices
                pos = np.arange(18, dtype=np.float64).reshape(6, 3)
                tc = np.array([[0, 0], [0, 1], [0, 2],
                               [1, 0], [1, 1], [1, 2]], np.float32)
                built = []

                def build(pos=pos, tc=tc, built=built):
                    built.append(1)
                    return {'pos': pos, 'hal_tc': tc[::1]}

                batch = device.mesh_batch(shader, ('l5', name), build)
                again = device.mesh_batch(shader, ('l5', name), build)
                check(f'{name}: the batch is float32 blocks through the '
                      'buffer protocol, built once and held under its key',
                      again is batch and len(built) == 1
                      and all(isinstance(v, np.ndarray)
                              and v.dtype == np.float32
                              for v in batch.content.values())
                      and np.array_equal(batch.content['pos'], pos))

                # --- the draw
                uni = {n: (1.0, 2.0, 3.0, 4.0) for n in spec['vec4']}
                uni.update({n: 1 for n in spec['floats']})
                samplers = {n: object() for n in spec['samplers']}
                target = types.SimpleNamespace(offscreen=Offscreen())
                st.update(depth_test='NONE', depth_mask=False, cull='NONE',
                          front_cw=False, blend='ALPHA', scissor=True)
                del log[:]
                parked0 = len(device._GRAVEYARD)
                device._draw_mesh_impl(
                    shader, batch, uni, samplers, target,
                    {'cull': 'BACK', 'front_cw': True,
                     'clear': (0.0, 0.0, 0.0, -1.0)})
                # R255 (review): the pass is only queued when the door
                # returns, so what it samples is parked for the readback
                # that proves it ran (the polygon-order texture used to
                # die with the caller's locals, before any read)
                parked = [o for _e, _d, group in
                          device._GRAVEYARD[parked0:] for o in group]
                check(f'{name}: the door parks every texture the pass '
                      'samples for the next readback, and nothing else',
                      len(parked) == len(samplers)
                      and all(any(v is o for o in parked)
                              for v in samplers.values()),
                      f'{len(parked)} parked, {len(samplers)} sampled')
                clears = [e for e in log if e[0] == 'clear']
                draws = [e for e in log if e[0] == 'draw']
                ok = len(clears) == 1 and len(draws) == 1
                check(f'{name}: one clear, then one draw', ok
                      and log.index(clears[0]) < log.index(draws[0]),
                      str([e[0] for e in log]))
                if not ok:
                    continue
                _c, colour, depth, at_clear = clears[0]
                check(f'{name}: the clear is "no triangle" and the far '
                      'depth, with the depth mask OPEN (a clear honours '
                      'it) and the scissor off, on the bound target',
                      colour == (0.0, 0.0, 0.0, -1.0) and depth == 1.0
                      and at_clear['depth_mask'] is True
                      and at_clear['scissor'] is False
                      and at_clear['bound'] is target.offscreen)
                at = draws[0][1]
                check(f'{name}: drawn under LESS with the mask open, the '
                      'culling and the winding asked for, no blending',
                      at['depth_test'] == 'LESS' and at['depth_mask'] is True
                      and at['cull'] == 'BACK' and at['front_cw'] is True
                      and at['blend'] == 'NONE'
                      and at['bound'] is target.offscreen
                      and at['shader'] is shader and draws[0][2] is shader)
                given = sorted(e[1] for e in log if e[0] == 'uniform')
                check(f'{name}: every push constant is given a value of '
                      'its own width and every sampler is bound; the '
                      'driver refuses none',
                      given == sorted(spec['vec4'] + spec['floats'])
                      and sorted(e[1] for e in log if e[0] == 'sampler')
                      == sorted(spec['samplers'])
                      and id(shader) not in device._STRIPPED,
                      str(given))
                check(f'{name}: and every piece of state is put back for '
                      'the full-screen passes that follow',
                      st['depth_test'] == 'NONE' and st['cull'] == 'NONE'
                      and st['front_cw'] is False
                      and st['depth_mask'] is False and st['bound'] is None)

        # --- a draw the driver refuses still closes the depth state
        if shaders:
            shader = shaders[0]
            name, vert, frag, spec = RTM.mesh_program(False, False)
            batch = device.mesh_batch(shader, ('l5', name), lambda: 1 / 0)
            uni = {n: (1.0, 2.0, 3.0, 4.0) for n in spec['vec4']}
            uni.update({n: 1.0 for n in spec['floats']})
            st.update(draw_raises=True, depth_mask=True)
            raised = ''
            try:
                device._draw_mesh_impl(
                    shader, batch, uni, {},
                    types.SimpleNamespace(offscreen=Offscreen()),
                    {'cull': 'FRONT'})
            except RuntimeError as exc:
                raised = str(exc)
            finally:
                st['draw_raises'] = False
            check('a draw that fails says so, and leaves no depth test, '
                  'no culling and the mask as it found it',
                  'lost the device' in raised and st['depth_test'] == 'NONE'
                  and st['cull'] == 'NONE' and st['front_cw'] is False
                  and st['depth_mask'] is True and st['bound'] is None,
                  raised)
            # --- a build whose attr_fill wants sequences gets lists
            st['lists_only'] = True
            try:
                listed = device.mesh_batch(
                    shader, ('l5', 'lists'),
                    lambda: {'pos': np.zeros((3, 3), np.float32),
                             'hal_tc': np.zeros((3, 2), np.float32)})
            finally:
                st['lists_only'] = False
            check('a build whose attr_fill wants sequences gets lists',
                  all(isinstance(v, list)
                      for v in listed.content.values()))
            held = device._STATE['mesh_batches']
            # R255 (review): WHERE an evicted batch goes is what this
            # check is about. It used to ask only whether the screen
            # grave had grown since the test began -- which every batch
            # BUILD does (the source arrays park there) -- and passed
            # with an evicted batch dropped on the spot, freed by hand,
            # or buried on the readback clock
            before = list(held.values())            # (shader, batch), eldest first
            freed = []
            for _sh, b in before:
                b.free = (lambda _b=b: freed.append(_b))
            screen0 = len(device._SCREEN_GRAVE)
            read0 = len(device._GRAVEYARD)
            for i in range(device.MESH_BATCH_MAX + 2):
                device.mesh_batch(
                    shader, ('l5', 'evict', i),
                    lambda: {'pos': np.zeros((3, 3), np.float32),
                             'hal_tc': np.zeros((3, 2), np.float32)})
            screen = [o for _t, o in device._SCREEN_GRAVE[screen0:]]
            readback = [o for _e, _d, o in device._GRAVEYARD[read0:]]
            gone = [e for e in before
                    if not any(e is v for v in held.values())]
            check('at most %d batches are held; an evicted one waits out '
                  'the SCREEN clock, never a readback'
                  % device.MESH_BATCH_MAX,
                  len(held) == device.MESH_BATCH_MAX
                  and len(gone) == len(before) and len(gone) >= 1
                  and all(any(e is o for o in screen) for e in gone)
                  and not any(e is o for e in gone for o in readback)
                  and not freed,
                  f'{len(gone)} evicted, {len(screen)} in the screen grave, '
                  f'{len(readback)} on the readback clock, {len(freed)} '
                  'freed')

        # --- what Blender would refuse is refused by name, not raised
        name, vert, frag, spec = RTM.mesh_program(False, False)
        bad = dict(spec, interface=[('centroid', 'VEC3', 'hal_b')]
                   + list(spec['interface'][1:]))
        sh, err = device._compile_mesh_miss(('mesh', 'L5_BAD', 0, 0),
                                            'L5_BAD', vert, frag, bad)
        check('an interpolation Blender has no word for is refused by '
              'name', sh is None and 'no interpolation called centroid'
              in str(err), str(err))
        bad = dict(spec, depth_write='ALWAYS')
        sh, err = device._compile_mesh_miss(('mesh', 'L5_BAD2', 0, 0),
                                            'L5_BAD2', vert, frag, bad)
        check('a CreateInfo call Blender refuses comes back as a reason',
              sh is None and 'CreateInfo failed' in str(err)
              and 'depth_write' in str(err), str(err))
        del mods['gpu'].types.GPUShaderCreateInfo
        sh, err = device._compile_mesh_miss(('mesh', 'L5_OLD', 0, 0),
                                            'L5_OLD', vert, frag, spec)
        check('a build without CreateInfo refuses by name (no legacy '
              'road draws geometry)',
              sh is None and 'no GPUShaderCreateInfo' in str(err), str(err))
    finally:
        for k, v in saved_mods.items():
            if v is absent:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in saved_probe.items():
            if v is absent:
                device._STATE.pop(k, None)
            else:
                device._STATE[k] = v
        if saved_batches is absent:
            device._STATE.pop('mesh_batches', None)
        else:
            device._STATE['mesh_batches'] = saved_batches
        for key in keys:
            device._STATE['shaders'].pop(key, None)
        for sh in shaders:
            device._STRIPPED.pop(id(sh), None)
        del device._SCREEN_GRAVE[grave:]
        del device._GRAVEYARD[read_grave:]
        device.LAST_MESH.clear()
        device.LAST_MESH.update(saved_mesh)


# ------------------------------------- (N) every verdict lands where it belongs


def _anime_scene(st):
    """The demo scene with the ball in the suite's Anime graph and its
    Screen Shadow on -- a material that reads the cel FIELD, which the
    CPU computes from each frame's G-buffer. (scene, field is on)."""
    from ..core import celfield as CF
    from ..core.scene import Material
    from . import test_render as TR
    sc = _scene(st)
    g = TR._anime_graph()
    g['nodes']['a']['inputs'].append(
        {'name': 'Screen Shadow', 'type': 'VALUE', 'default': 0.6,
         'link': None})
    sc.materials[1] = Material(name='Anime', index=1, graph=g)
    return sc, bool(CF.field_on(sc, st))


def test_n1_a_cel_field_is_refused_by_name_and_ends_nothing():
    """The first cel-shaded scene used to end real-time navigation for
    the whole session: the motion frame's plan asked the cel field of a
    G-buffer that was not there, and the exception was read as the
    driver's."""
    st = _settings()
    sc, on = _anime_scene(st)
    check('the scene reads a cel field (or this tests nothing)', on)
    with fakedevice.installed() as dev:
        kit, why, _out, _ref = _armed(sc, st)
        check('the frame shaded on the driver (or this tests nothing)',
              'did not shade' not in str(why), str(why)[:140])
        check('a frame with a cel field is refused, by name',
              kit is None and 'a cel field' in str(why), str(why)[:140])
        check('... before any geometry reached the driver',
              dev.mesh['draws'] == [] and dev.mesh['batches'] == 0)
        check('... the panel says it',
              'a cel field' in RTM.status(st), RTM.status(st)[:140])
        check('... and the road stays open for the session',
              RTM._session()['dead'] is None and RTM.enabled(st))
        st2 = _settings()
        sc2 = _scene(st2)
        kit2, why2, _o2, _r2 = _armed(sc2, st2)
        check('the next scene of the session arms', kit2 is not None,
              str(why2))
        if kit2 is not None:
            kit2.release()


def test_n2_a_frame_that_cannot_be_prepared_is_its_own_verdict():
    """An exception between the camera and the driver's first call is a
    verdict on THAT frame structure. Only the geometry pass failing on
    the driver is the session's (test e2)."""
    from ..gpu import shade as GS
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        real = GS.plan_frame

        def broken(*_a, **_k):
            raise AttributeError("'_Stub' object has no attribute 'mask'")

        GS.plan_frame = broken
        try:
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            GS.plan_frame = real
        sess = RTM._session()
        check('refused: the frame could not be prepared, in its own words',
              kit is None and 'could not be prepared' in str(why)
              and "no attribute 'mask'" in str(why), str(why)[:160])
        check('... no geometry was drawn for it', dev.mesh['draws'] == [])
        check('... the structure remembers it',
              len(sess['refused']) == 1
              and next(iter(sess['refused'].values())) == why)
        check('... the session does not end, and counts no miss',
              sess['dead'] is None and sess['misses'] == 0
              and RTM.enabled(st))
        n = len(dev.mesh['draws'])
        kit1, why1, _o1, _r1 = _armed(sc, st)
        check('the same structure is refused from memory',
              kit1 is None and why1 == why and len(dev.mesh['draws']) == n)
        st2 = _settings(backface_cull=True)
        sc2 = _scene(st2)
        kit2, why2, _o2, _r2 = _armed(sc2, st2)
        check('another structure arms', kit2 is not None, str(why2))
        if kit2 is not None:
            kit2.release()


def test_n3_an_empty_view_proves_no_orientation():
    """A frame of sky agrees with every orientation. Taking the first
    would draw the scene upside down on a driver that needs another, the
    moment geometry came into view."""
    st = _settings()
    sc = _scene(st)
    away = (40.0, 60.0, 30.0)
    with fakedevice.installed() as dev:
        dev.mesh_quirk = lambda pix: pix[::-1]
        # the camera far off, the scene a speck
        ref, rec, facts = _frame(sc, st, away, record=True)
        ids = [p for _t, k, p in rec.notes.values() if k == 'ids'][0]
        cover = float(np.mean(np.asarray(ids)[:, :, 3] >= 0.0))
        check('the scene covers less than the proof needs',
              cover < RTM.COVER_MIN, f'{cover * 100.0:.1f}%')
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        sess = RTM._session()
        check('a frame that shows too little arms nothing, and says so',
              kit is None and 'too little to try the hardware' in str(why),
              str(why))
        check('... without a draw, and without a verdict on anything',
              dev.mesh['draws'] == [] and sess['flip'] is None
              and not sess['refused'] and sess['misses'] == 0
              and sess['dead'] is None and RTM.enabled(st))
        kit2, why2, out2, _r2 = _armed(sc, st)
        check('the same structure with the scene in view arms',
              kit2 is not None, str(why2))
        check('... under the orientation THIS driver needs',
              sess['flip'] == (True, -1.0), str(sess['flip']))
        if kit2 is not None:
            kit2.release()
        # and once an orientation is known, the empty view is no question
        ref, rec, facts = _frame(sc, st, away, record=True)
        kit3, why3 = RTM.arm(rec, facts[0], facts[1], device.Target(W, H))
        check('a known orientation arms the empty view too',
              kit3 is not None, str(why3))
        if kit3 is not None:
            kit3.release()


def test_n4_a_frame_that_can_tell_corrects_a_guess():
    """Without culling the winding is invisible: such a frame agrees
    under either, and the session may keep the wrong one. The first
    culled frame can tell -- it corrects the session, it is not refused,
    and it does not end the road."""
    flips = RTM.FLIPS
    st = _settings()
    sc = _scene(st)
    try:
        # the guess a frame without culling cannot refuse comes first
        RTM.FLIPS = ((True, 1.0), (False, 1.0), (True, -1.0), (False, -1.0))
        with fakedevice.installed() as dev:
            kit, why, _out, _ref = _armed(sc, st)
            sess = RTM._session()
            if not check('an unculled frame arms under the first candidate',
                         kit is not None and sess['flip'] == (True, 1.0),
                         f'{why} {sess["flip"]}'):
                return
            sig = kit.sig
            kit.release()
            n = len(dev.mesh['draws'])
            st_b = _settings(backface_cull=True)
            sc_b = _scene(st_b)
            kit2, why2, out2, _r2 = _armed(sc_b, st_b)
            check('the culled frame arms: the guess, one more candidate, '
                  'the replay',
                  kit2 is not None and len(dev.mesh['draws']) == n + 3,
                  f'{why2} draws {len(dev.mesh["draws"]) - n}')
            check('... and the session has the winding it proved',
                  sess['flip'] == (False, 1.0) and sess['dead'] is None
                  and not sess['refused'], str(sess['flip']))
            check('... what was trusted under the guess asks again',
                  sig not in sess['trusted'])
            if kit2 is not None:
                ok, _i = kit2.draw(_cam_copy(sc_b, CAM_B), out2)
                got = device.read_target(out2) if ok else None
                ref, _r, _f = _frame(sc_b, st_b, CAM_B)
                check('its moving frames are culled as the CPU culls',
                      ok and np.array_equal(got[:, :, :3], ref[:, :, :3]))
                kit2.release()
    finally:
        RTM.FLIPS = flips


class _corner_spies:
    """The planner's corner-light doors, counted: `sides` holds the
    material of every verdict asked (gpu/shade._vlight_sides), `relit`
    of every whole relight (_vlight_image), `chosen` of every choice per
    corner (VlightSides.put), `shared` the number of images a kit made
    of the materials it chose (_vlight_shared: one a frame). `images`
    keeps each material's texture as the standard road would upload it:
    its own texels, zero elsewhere."""

    def __enter__(self):
        from ..gpu import shade as GS
        self.GS = GS
        self.real = (GS._vlight_sides, GS._vlight_image,
                     GS.VlightSides.put, GS._vlight_shared)
        self.sides, self.relit, self.chosen = [], [], []
        self.shared = 0
        self.images = {}
        spy = self

        def sides(job, spec, *deadline):
            spy.sides.append(int(spec['mat']))
            return spy.real[0](job, spec, *deadline)

        def relit(job, spec):
            spy.relit.append(int(spec['mat']))
            img = spy.real[1](job, spec)
            spy.images[int(spec['mat'])] = img
            return img

        def chosen(self_, img, eye):
            out = spy.real[2](self_, img, eye)
            spy.chosen.append(self_.mat)
            own = np.zeros_like(img)
            own[self_.sides.rows] = img[self_.sides.rows]
            spy.images[self_.mat] = own.reshape(self_.side, self_.side, 4)
            return out

        def shared(sided, eye):
            spy.shared += 1
            return spy.real[3](sided, eye)
        GS._vlight_sides, GS._vlight_image = sides, relit
        GS.VlightSides.put, GS._vlight_shared = chosen, shared
        return self

    def __exit__(self, *exc):
        GS = self.GS
        (GS._vlight_sides, GS._vlight_image, GS.VlightSides.put,
         GS._vlight_shared) = self.real

    def clear(self):
        del self.sides[:], self.relit[:], self.chosen[:]
        self.shared = 0
        self.images.clear()


def test_n5_the_corner_light_is_settled_at_arming_and_its_cost_bounded():
    # ---- arming asks the planner once a material: a light it gives its
    #      verdict is baked and CHOSEN from then on, a light it refuses is
    #      measured by one relight and lit again for every frame. The demo
    #      materials are one of the first kind (the Lambert Floor) and two
    #      of the second (the Ball's and the Box's highlights)
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    with fakedevice.installed(), _corner_spies() as spy:
        ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        n_ref = len(spy.relit)
        check('the frame at rest lights every corner for its own camera '
              'and asks no verdict (the standard road never bakes)',
              n_ref == 3 and not spy.sides and not spy.chosen,
              f'{spy.relit} {spy.sides}')
        spy.clear()
        kit, why = RTM.build(rec, facts[0], facts[1])
        check('arming asks the planner ONCE a material',
              kit is not None and sorted(spy.sides) == [0, 1, 2],
              f'{why} {spy.sides}')
        check('... bakes the one whose light reads no eye but for the '
              'flip, and measures what a moving frame will pay to choose '
              'it', kit is not None and sorted(kit.vsides) == [0]
              and spy.chosen == [0], f'{spy.chosen}')
        check('... and relights ONCE the two it refused, to know what a '
              'moving frame will pay for them',
              kit is not None and sorted(spy.relit) == [1, 2]
              and sorted(kit.vrelit) == [1, 2], f'{spy.relit}')
        if kit is not None:
            check('... each refused by the name of what follows the eye',
                  "the PHONG model's highlight" in kit.vrelit[1]
                  and "the BLINN_PHONG model's highlight" in kit.vrelit[2],
                  str(kit.vrelit))
            out = device.Target(W, H)
            spy.clear()
            ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
            check('a moving frame relights the materials the planner '
                  'refused, once each, and chooses the other per corner',
                  ok and sorted(spy.relit) == [1, 2] and spy.chosen == [0]
                  and spy.shared == 1 and not spy.sides,
                  f'{spy.relit} {spy.chosen} ' + str(info)[:120])
            kit.release()
            check('a released kit keeps no light', kit.vsides == {})
    # ---- the console says which, once
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        said = [m for m in RTM._session()['said']
                if 'is relit for each camera' in m]
        check('an armed kit says, once, whose corner light is lit again '
              'for each camera and why',
              kit is not None and len(said) == 1
              and "the corner light of 2 vertex-rate materials" in said[0]
              and "'Ball': the PHONG model's highlight" in said[0]
              and "'Box': the BLINN_PHONG model's highlight" in said[0],
              str(said)[:300])
        if kit is not None:
            kit.release()
    # ---- a scene of matte materials relights nothing at all
    st = _settings(shading_rate='FACE')
    sc = _scene(st)
    _matte(sc)
    with fakedevice.installed(), _corner_spies() as spy:
        kit, why, out, _ref = _armed(sc, st)
        spy.clear()
        ok = kit is not None and kit.draw(_cam_copy(sc, CAM_FAR), out)[0]
        check('under the verdict no moving frame relights anything: three '
              'choices, no light',
              ok and not spy.relit and sorted(spy.chosen) == [0, 1, 2]
              and not kit.vrelit, f'{why} {spy.relit} {spy.chosen}')
        # (a pass fetches its own triangle's three texels and no others,
        # so the three lights stand in one image; one image a material,
        # each the size of the whole mesh, was most of what choosing
        # cost a scene of many materials)
        check('... and the three chosen lights go up in ONE image, each '
              'in its own triangles\' texels',
              ok and spy.shared == 1, str(spy.shared))
        said = [m for m in RTM._session()['said']
                if 'is relit for each camera' in m]
        check('... and nothing is said of a relight', not said, str(said))
        if kit is not None:
            kit.release()
    # ---- a corner light past the step budget stops the settling at the
    #      first material that proves it
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    budget = RTM.STEP_BUDGET_MS
    with fakedevice.installed() as dev, _corner_spies() as spy:
        try:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            spy.clear()
            RTM.STEP_BUDGET_MS = -1.0
            live0 = sum(1 for t in dev.targets if not t.freed)
            kit, why = RTM.build(rec, facts[0], facts[1])
        finally:
            RTM.STEP_BUDGET_MS = budget
        sess = RTM._session()
        tris = int(sc.mesh.tris.shape[0])
        check('a corner light past the budget is refused by name: here '
              'the choice alone was too much',
              kit is None and 'is chosen per corner for each camera' in
              str(why) and f'{tris} triangles' in str(why), str(why))
        check('... at the first material that proved it',
              spy.sides == [0] and not spy.relit, f'{spy.sides}')
        check('... as a verdict on the scene\'s size',
              len(sess['heavy']) == 1 and not sess['refused']
              and next(iter(sess['heavy'].values()))[0] == tris
              and sess['dead'] is None)
        # (second review: this asked whether anything was DRAWN, which a
        # build never does -- with the refusal's release taken out, three
        # targets stayed live on the driver and the check said ok)
        live = sum(1 for t in dev.targets if not t.freed)
        check('... with nothing left on the driver: every target the '
              'build took is handed back',
              dev.mesh['draws'] == [] and live == live0,
              f'{live} targets live where {live0} were')
    # ---- ... and where a relight is what proved it, the refusal carries
    #      the material's name and the planner's reason
    sc = _scene(st)
    sc.materials[0].graph = None
    sc.materials[0].model = 'PHONG'
    sc.materials[0].specular_level = 0.7
    with fakedevice.installed():
        try:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            RTM.STEP_BUDGET_MS = -1.0
            kit, why = RTM.build(rec, facts[0], facts[1])
        finally:
            RTM.STEP_BUDGET_MS = budget
        check('a relight past the budget names the material and what '
              'follows the eye in it',
              kit is None and 'the corner light of 1 vertex-rate material '
              "is relit for each camera ('Floor': the PHONG model's "
              'highlight' in str(why) and 'triangles' in str(why), str(why))
    # ---- the whole settling has a time limit of its own
    limit = RTM.SETTLE_BUDGET_MS
    st = _settings(shading_rate='FACE')
    sc = _scene(st)
    with fakedevice.installed():
        try:
            RTM.SETTLE_BUDGET_MS = -1.0
            kit, why, _out, _ref = _armed(sc, st)
        finally:
            RTM.SETTLE_BUDGET_MS = limit
        check('a settling past its time limit stops and names itself',
              kit is None and 'measuring what the corner light costs'
              in str(why) and len(RTM._session()['heavy']) == 1, str(why))
        kit2, why2, _o2, _r2 = _armed(sc, st)
        check('... and with the limit back, the same scene is still '
              'refused from memory (same size)', kit2 is None and why2 == why)
    check('the settling\'s limit is a fraction of a second',
          100.0 <= SETTLE_BUDGET_MS_REAL <= 1000.0,
          f'{SETTLE_BUDGET_MS_REAL} ms')


class _fake_clock:
    """time.perf_counter as a counter: every reading is `tick` seconds
    after the one before, so what the settling measures and where its
    limits fall are the same on any machine."""

    def __init__(self, tick=0.001):
        self.tick, self.now = tick, 1000.0

    def __enter__(self):
        self.real = time.perf_counter
        time.perf_counter = self.read
        return self

    def read(self):
        self.now += self.tick
        return self.now

    def __exit__(self, *exc):
        time.perf_counter = self.real


def _floor_highlight(sc):
    """The demo scene with a Phong highlight on the Floor: the first
    material the settling meets is one it lights again."""
    sc.materials[0].graph = None
    sc.materials[0].model = 'PHONG'
    sc.materials[0].specular_level = 0.7


def test_n10_a_size_verdict_stands_for_as_long_as_it_can_be_true():
    """What a moving frame pays for its corner light is the materials' as
    much as the size's now: a highlight is lit again, a matte light is
    chosen. A refusal past the budget that NAMES a material lit again is
    one the user can do something about; remembered by frame structure
    and triangle count it kept refusing the scene after they took the
    highlight off, until Blender restarted. So it stands for one scene
    state -- and every other size verdict stands as it did, for the
    session (the first form of this bound them all to the state, and a
    heavy scene paid its whole settling again after every edit)."""
    check('a scene state is (whose, which); anything else names nobody',
          RTM._whose(('v', 5)) == 'v' and RTM._whose(None) is None
          and RTM._whose('v') is None)
    budget = RTM.STEP_BUDGET_MS
    # (a heavy scene is played by a budget that anything measured is
    # past and that choosing NOTHING is not: a nanosecond)
    tiny = 1e-6
    # ---- which verdicts a material lit again could lift
    kit_ = lambda chosen, relit, again=True: NS(
        vcost=(chosen, relit), vrelit={0: 'x'} if again else {})
    try:
        RTM.STEP_BUDGET_MS = 25.0
        check('a corner light past the budget by what is lit again is '
              'liftable; one that choosing alone takes past it is the '
              "size's; so is one with nothing lit again",
              RTM._over_kind(kit_(10.0, 20.0)) == 'liftable'
              and RTM._over_kind(kit_(25.0, 20.0)) == 'liftable'
              and RTM._over_kind(kit_(26.0, 20.0)) == 'size'
              and RTM._over_kind(kit_(30.0, 0.0, False)) == 'size')
        check('a trial past the budget is liftable where the frame would '
              'fit with nothing lit again',
              RTM._trial_kind(kit_(3.0, 20.0), 40.0) == 'liftable'
              and RTM._trial_kind(kit_(3.0, 20.0), 45.0) == 'liftable'
              and RTM._trial_kind(kit_(3.0, 20.0), 45.1) == 'size'
              and RTM._trial_kind(kit_(3.0, 0.0, False), 40.0) == 'size')
    finally:
        RTM.STEP_BUDGET_MS = budget
    sess = RTM._session()
    for liftable, state, again, where in (
            (True, ('v', 1), True, 'relit'), (False, ('v', 1), True, 'heavy'),
            (True, None, True, 'heavy'), (True, ('v', 1), False, 'heavy')):
        sess['heavy'].clear()
        sess['relit'].clear()
        RTM._remember_size(NS(sig='s', state=state, ntris=7,
                              vrelit={0: 'x'} if again else {}),
                           'why', liftable)
        how = 'for that state' if where == 'relit' else "as the size's"
        check(f"a verdict that is {'' if liftable else 'not '}liftable, "
              f"of {'a' if state else 'no'} scene state, with "
              f"{'a' if again else 'no'} material lit again, is "
              f'remembered {how}',
              bool(sess[where]) and not sess[
                  'heavy' if where == 'relit' else 'relit'],
              f"{sess['heavy']} {sess['relit']}")
    sess['heavy'].clear()
    sess['relit'].clear()
    # ---- a refusal that names a material lit again: one scene state
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _floor_highlight(sc)
    with fakedevice.installed(), _corner_spies() as spy:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        try:
            RTM.STEP_BUDGET_MS = tiny
            kit, why = RTM.build(rec, facts[0], facts[1], state=('v', 1))
        finally:
            RTM.STEP_BUDGET_MS = budget
        sess = RTM._session()
        check('past the budget over a material that is lit again: '
              'refused, by its name',
              kit is None and "'Floor': the PHONG model's highlight"
              in str(why), str(why))
        check('... remembered for that viewport\'s scene state, not as a '
              'verdict on size',
              not sess['heavy'] and len(sess['relit']) == 1
              and next(iter(sess['relit'].values()))[2] == ('v', 1),
              f"{sess['heavy']} {sess['relit']}")
        spy.clear()
        kit, why2 = RTM.build(rec, facts[0], facts[1], state=('v', 1))
        check('... the same state again: refused from memory, nothing '
              'settled a second time',
              kit is None and why2 == why and not spy.sides
              and not spy.relit, str(why2))
        kit, why3 = RTM.build(rec, facts[0], facts[1], state=('w', 1))
        check('... another viewport at its own state 1: asked',
              kit is not None and sorted(spy.sides) == [0, 1, 2], str(why3))
        if kit is not None:
            kit.release()
        spy.clear()
        kit, why3 = RTM.build(rec, facts[0], facts[1], state=('v', 2))
        check('... another state of the same structure and size: asked '
              'again, and with the budget back it arms',
              kit is not None and sorted(spy.sides) == [0, 1, 2], str(why3))
        if kit is not None:
            kit.release()
        # (how many are kept: one a structure and viewport, the oldest
        # goes first)
        for k in range(RTM.RELIT_KEPT + 5):
            sess['relit'][('sig', k)] = (1, 'x', (k, 1))
            fake = NS(sig='sig', state=(k, 1), vrelit={0: 'x'}, ntris=1)
            RTM._remember_size(fake, 'x', True)
        check('... and no more than a few dozen such verdicts are kept',
              len(sess['relit']) == RTM.RELIT_KEPT, str(len(sess['relit'])))
    # ---- a refusal where choosing alone was too much: the size's, as
    #      before -- under the Two-Sided Lighting it was measured with
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _matte(sc)
    with fakedevice.installed(), _corner_spies() as spy:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        try:
            RTM.STEP_BUDGET_MS = tiny
            kit, why = RTM.build(rec, facts[0], facts[1], state=('v', 1))
        finally:
            RTM.STEP_BUDGET_MS = budget
        sess = RTM._session()
        tris = int(sc.mesh.tris.shape[0])
        check('past the budget by the choice alone: refused, and '
              'remembered as a verdict on size',
              kit is None and 'is chosen per corner for each camera'
              in str(why) and not sess['relit']
              and list(sess['heavy'].values()) == [(tris, why)],
              f"{why} {sess['heavy']}")
        spy.clear()
        kit, why2 = RTM.build(rec, facts[0], facts[1], state=('v', 2))
        check('... which no edit of a material can lift: the next scene '
              'state is refused from memory, with nothing settled (a '
              'scene of half a million triangles was held 1.2 to 2.2 s '
              'after every edit to hear it again)',
              kit is None and why2 == why and not spy.sides, str(why2))
        st1 = _settings(shading_rate='VERTEX', two_sided_lighting=False)
        sc1 = _scene(st1)
        _matte(sc1)
        _r1, rec1, facts1 = _frame(sc1, st1, CAM_A, record=True)
        kit, why3 = RTM.build(rec1, facts1[0], facts1[1], state=('v', 3))
        check('... but Two-Sided Lighting off is another price (one '
              'light, copied) and another frame structure, whose pass '
              'texts carry the setting: asked for itself, and it arms',
              kit is not None and sorted(spy.sides) == [0, 1, 2]
              and all(v.sides.back is None for v in kit.vsides.values())
              and len(sess['heavy']) == 1
              and kit.sig not in sess['heavy'], str(why3))
        if kit is not None:
            kit.release()
    # ---- a trial past the budget behind a material that is lit again,
    #      whose price is NOT what takes it there: the size's
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _floor_highlight(sc)
    with fakedevice.installed():
        ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        kit, why = RTM.build(rec, facts[0], facts[1], state=('v', 1))
        sess = RTM._session()
        try:
            RTM.STEP_BUDGET_MS = tiny
            said = RTM.trial(kit, out) if kit is not None else None
        finally:
            RTM.STEP_BUDGET_MS = budget
        check('a kit with a material that is lit again arms within the '
              'budgets', kit is not None and 0 in kit.vrelit, str(why))
        check('its trial past the budget, by far more than the relight '
              'costs, is a verdict on size',
              said is not None and 'of CPU work on the main thread'
              in str(said) and not sess['relit']
              and len(sess['heavy']) == 1,
              f"{said} {len(sess['heavy'])} {sess['relit']}")
        if kit is not None:
            kit.release()
    # ---- the trial's own verdict on a frame with no corner light is on
    #      size alone: it stands for every scene state, as 1.93.0's did
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        trials = []
        real_trial = RTM.trial

        def counted(kit, out_):
            trials.append(kit.state)
            return real_trial(kit, out_)
        try:
            RTM.trial = counted
            RTM.STEP_BUDGET_MS = -1.0
            kit, why = RTM.arm(rec, facts[0], facts[1], out, state=('v', 1))
            RTM.STEP_BUDGET_MS = budget
            sess = RTM._session()
            check('a pixel-rate frame whose CPU share is past the budget '
                  'is refused at its trial, as a verdict on size alone',
                  kit is None and 'of CPU work on the main thread'
                  in str(why) and trials == [('v', 1)]
                  and len(sess['heavy']) == 1
                  and not sess['relit'], f"{why} {sess['heavy']}")
            kit, why2 = RTM.arm(rec, facts[0], facts[1], out,
                                state=('v', 2))
            check('... and the next scene state is refused from memory: '
                  'no second trial on the main thread',
                  kit is None and why2 == why and trials == [('v', 1)],
                  f'{why2} {trials}')
        finally:
            RTM.trial = real_trial
            RTM.STEP_BUDGET_MS = budget
    # ---- at the viewport, which names its own states: (itself, version)
    try:
        with fakedevice.installed(), _corner_spies() as spy:
            st = _settings(shading_rate='VERTEX')
            sc = _scene(st)
            _floor_highlight(sc)
            now = [100.0]
            eng = _Eng()
            vps = [_VP(clock=lambda: now[0]) for _ in range(2)]
            check('two viewports never share a name for a scene state',
                  vps[0]._rt_serial != vps[1]._rt_serial)

            def rest(vp, pos):
                vp.want(_vcam(sc, pos), W, H)
                vp.kick(eng)
                _wait(vp)
                now[0] += 1.0
                vp.kick(eng)
                _wait(vp)
            RTM.STEP_BUDGET_MS = tiny
            vps[1].set_scene(sc, st)       # (their counts differ, as two
            #                                views' counts do)
            for vp in vps:
                vp.set_scene(sc, st)
                rest(vp, CAM_A)
            check('... nor a count: each numbers its own scene states',
                  vps[0].version != vps[1].version,
                  f'{vps[0].version} {vps[1].version}')
            first = str(RTM.LAST.get('why', ''))
            check('two viewports of a scene whose corner light is past '
                  'the budget navigate on drafts, by the name of the '
                  'material that is lit again',
                  all(vp._rt_kit is None for vp in vps)
                  and RTM.LAST['status'] == 'refused'
                  and "'Floor': the PHONG model's highlight" in first, first)
            RTM.STEP_BUDGET_MS = budget
            spy.clear()
            for pos in (CAM_B, CAM_SIDE, CAM_C):
                for vp in vps:
                    rest(vp, pos)
            check('the next six rests, three of each: refused from '
                  'memory, each viewport by its own (they used to forget '
                  'what the other had just been told)',
                  all(vp._rt_kit is None for vp in vps) and not spy.sides
                  and str(RTM.LAST.get('why', '')) == first,
                  f"{spy.sides} {RTM.LAST.get('why')}")
            vps[0].set_scene(sc, st)                   # an edit: a new export
            rest(vps[0], CAM_A)
            check('after an edit the scene is asked again, and arms',
                  vps[0]._rt_kit is not None
                  and sorted(spy.sides) == [0, 1, 2]
                  and RTM.LAST['status'] == 'armed', str(RTM.LAST))
            spy.clear()
            rest(vps[1], CAM_FAR)
            check('... in the viewport that was edited; the other is '
                  'still at the state it was told about',
                  vps[1]._rt_kit is None and not spy.sides)
            for vp in vps:
                _wait(vp)
    finally:
        RTM.STEP_BUDGET_MS = budget


def test_n11_the_settling_is_bounded_between_two_batches():
    """The viewport starts no frame while a kit is armed, so what arming
    costs is bounded: by the step budget for what a moving frame would
    pay, and by a limit of its own for the whole. Both were read only
    BETWEEN two materials: one material of 512,782 faces held the worker
    1.8 s under a limit of 600 ms, and a material that is lit again was
    lit whole (581 ms) to learn that it costs more than 25."""
    budget, limit = RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS
    chunk = R.MIN_CHUNK
    kept = []
    real_keep = R._CornerWatch._keep

    def keep(self, ctx, mat):
        real_keep(self, ctx, mat)
        kept.append(int(ctx.n))
    try:
        R.MIN_CHUNK = 64                  # the Ball's 768 faces: 12 batches
        R._CornerWatch._keep = keep
        # ---- the whole settling: stopped INSIDE a bake
        st = _settings(shading_rate='FACE')
        sc = _scene(st)
        _matte(sc)
        with fakedevice.installed() as dev:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            live0 = sum(1 for t in dev.targets if not t.freed)
            del kept[:]
            kit, why = RTM.build(rec, facts[0], facts[1], state=('v', 1))
            whole = sum(kept)
            if kit is not None:
                job_ = kit.job
                kit.release()
            del kept[:]
            RTM._session()['heavy'].clear()
            with _fake_clock():
                RTM.SETTLE_BUDGET_MS = 9.0
                kit2, why2 = RTM.build(rec, facts[0], facts[1],
                                       state=('v', 2))
            RTM.SETTLE_BUDGET_MS = limit
            check('with all the time it wants, the settling lights every '
                  'sample of three materials twice',
                  kit is not None and whole == 2 * (2 + 768 + 12),
                  f'{why} {whole}')
            check('under a limit that falls inside the second material\'s '
                  'bake, it stops there -- between two batches, not at '
                  'the end of the material',
                  kit2 is None and 0 < sum(kept) < whole
                  and 'measuring what the corner light costs' in str(why2)
                  and 'for 1 of 3 vertex-rate materials' in str(why2),
                  f'{sum(kept)} of {whole} samples; {why2}')
            sess = RTM._session()
            tris = int(sc.mesh.tris.shape[0])
            check('... as a verdict on the scene\'s size',
                  [v[0] for v in sess['heavy'].values()] == [tris]
                  and not sess['refused'])
            if kit is not None:
                check('... leaving the job as it found it (no side held, '
                      'no watch, no proof) and nothing on the driver',
                      getattr(job_, 'light_side', None) is None
                      and getattr(job_, 'corner_watch', None) is None
                      and getattr(job_, 'light_proof', None) is None
                      and sum(1 for t in dev.targets if not t.freed)
                      == live0)
        # ---- how soon: under Two-Sided Lighting between two LAMPS of a
        #      batch (the proof of the lamps keeps the time), with it
        #      off between two batches. The limit passes the moment the
        #      Ball's batch has been shown to the watch
        from ..core import shading as SH
        real_eval = SH.evaluate
        for two, lamps_lit in ((True, 0), (False, 2)):
            st = _settings(shading_rate='FACE', two_sided_lighting=two)
            sc = _scene(st)
            _matte(sc)
            jumped, evals = [], []
            with fakedevice.installed():
                _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
                with _fake_clock() as clock:

                    def keep_then_late(self, ctx, mat, clock=clock,
                                       jumped=jumped):
                        real_keep(self, ctx, mat)
                        if int(ctx.n) == 192 and not jumped:
                            jumped.append(1)
                            clock.now += 1e6

                    def evaluate(*a, jumped=jumped, evals=evals, **k):
                        if jumped:
                            evals.append(1)
                        return real_eval(*a, **k)
                    try:
                        R._CornerWatch._keep = keep_then_late
                        SH.evaluate = evaluate
                        RTM.SETTLE_BUDGET_MS = 1e5
                        kit, why = RTM.build(rec, facts[0], facts[1],
                                             state=('v', 1))
                    finally:
                        SH.evaluate = real_eval
                        R._CornerWatch._keep = keep
                        RTM.SETTLE_BUDGET_MS = limit
            check(f"Two-Sided Lighting {'on' if two else 'off'}: a limit "
                  'that passes as the first of the Ball\'s four batches '
                  f'begins stops the settling after {lamps_lit} of that '
                  'batch\'s two lamps, and before the second batch',
                  kit is None and jumped and len(evals) == lamps_lit
                  and 'measuring what the corner light costs' in str(why),
                  f'{len(evals)} lamps lit; {why}')
        # ---- a settling that runs out of time is the size's, whatever
        #      was lit again before it did: taking a highlight off would
        #      only add a bake
        st = _settings(shading_rate='FACE')
        sc = _scene(st)
        _matte(sc)
        _floor_highlight(sc)
        with fakedevice.installed():
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            with _fake_clock():
                RTM.SETTLE_BUDGET_MS = 14.0
                kit, why = RTM.build(rec, facts[0], facts[1],
                                     state=('v', 1))
            RTM.SETTLE_BUDGET_MS = limit
            sess = RTM._session()
            check('a settling that runs out of time behind a material '
                  'that is lit again is still a verdict on size: nothing '
                  'the user can take off would shorten it',
                  kit is None and 'measuring what the corner light costs'
                  in str(why) and 'for 1 of 3' in str(why)
                  and len(sess['heavy']) == 1 and not sess['relit'],
                  f"{why} {len(sess['heavy'])} {len(sess['relit'])}")
        # ---- a relight that the SETTLING's limit stops, inside the step
        #      budget, is the settling out of time -- not a corner light
        #      past the budget
        st = _settings(shading_rate='FACE')
        sc = _scene(st)
        _matte(sc)
        _floor_highlight(sc)
        with fakedevice.installed():
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            with _fake_clock():
                RTM.SETTLE_BUDGET_MS = 2.5
                kit, why = RTM.build(rec, facts[0], facts[1],
                                     state=('v', 1))
            RTM.SETTLE_BUDGET_MS = limit
            check('a relight stopped by the settling\'s own limit names '
                  'the settling, not the step budget',
                  kit is None and 'measuring what the corner light costs'
                  in str(why) and 'for 0 of 3' in str(why), str(why))
        # ---- a material that is lit again: timed for no longer than it
        #      takes to know
        st = _settings(shading_rate='FACE')
        sc = _scene(st)
        _matte(sc)
        sc.materials[1].model = 'PHONG'
        sc.materials[1].specular_level = 0.6
        lit = []
        real_batch = R.ShadeJob.shade_batch

        def batch(self, ctx, mat, *a, **k):
            out = real_batch(self, ctx, mat, *a, **k)
            if getattr(self, 'rate_mode', None) == 'LIGHT':
                lit.append(int(ctx.n))           # a batch that was LIT
            return out
        with fakedevice.installed(), _corner_spies() as spy:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            try:
                R.ShadeJob.shade_batch = batch
                spy.clear()
                del lit[:]
                with _fake_clock():
                    RTM.STEP_BUDGET_MS = 3.5
                    kit, why = RTM.build(rec, facts[0], facts[1],
                                         state=('v', 1))
            finally:
                R.ShadeJob.shade_batch = real_batch
                RTM.STEP_BUDGET_MS = budget
            # (the Floor's two bakes of two faces each; the Ball's bake
            # is refused at its first batch, before it is lit; then the
            # Ball's relight, by the frame's own function)
            check('a relight that takes the frame past the step budget is '
                  'stopped as soon as it has: some batches of the Ball\'s '
                  '768 faces, not the material',
                  kit is None and spy.relit == [1] and lit[:2] == [2, 2]
                  and 0 < sum(lit[2:]) < 768, f'{lit} {why}')
            check('... and the refusal says both prices by their own '
                  'numbers: what choosing costs, and that lighting the '
                  'Ball again costs MORE than the time it was given',
                  kit is None and 'the corner light costs more than'
                  in str(why) and 'ms to choose it per corner for 1 '
                  'vertex-rate material, more than' in str(why)
                  and "ms to light 1 again for each camera ('Ball': the "
                  "PHONG model's highlight" in str(why)
                  and 'the first 2 of 3 materials measured' in str(why),
                  str(why))
            sess = RTM._session()
            check('... remembered for this scene state: it names a '
                  'material the user can change',
                  not sess['heavy'] and [v[2] for v in
                                         sess['relit'].values()]
                  == [('v', 1)], f"{sess['heavy']} {sess['relit']}")
    finally:
        R.MIN_CHUNK = chunk
        R._CornerWatch._keep = real_keep
        RTM.STEP_BUDGET_MS, RTM.SETTLE_BUDGET_MS = budget, limit

    # ---- the wording, by the numbers alone (what a refusal past the
    #      budget tells the user to look at)
    def over(chosen, relit, n_seen=2, n_all=2, more=False, sides=(0,),
             again=None):
        kit = NS(vcost=(chosen, relit), ntris=1000,
                 vsides={k: None for k in sides},
                 vrelit=dict(again or {}),
                 job=NS(scene=NS(materials=[NS(name='Floor'),
                                            NS(name='Ball')])))
        return RTM._vlight_over(kit, n_seen, n_all, more)
    real_budget = RTM.STEP_BUDGET_MS
    try:
        RTM.STEP_BUDGET_MS = 25.0
        a = over(31.0, 0.0, sides=(0, 1))
        b = over(0.0, 40.0, sides=(), again={0: 'why0', 1: 'why1'})
        c = over(30.0, 13.0, again={0: 'a highlight'}, sides=(1,))
        d = over(4.0, 22.0, n_seen=2, n_all=5, more=True,
                 again={1: 'a highlight'})
    finally:
        RTM.STEP_BUDGET_MS = real_budget
    check('choosing alone past the budget names no material',
          a == 'the corner light of 2 vertex-rate materials is chosen per '
          'corner for each camera and costs 31 ms of CPU work a frame at '
          '1000 triangles (the budget is 25)', a)
    check('lighting again alone names the materials and the reason',
          b == "the corner light of 2 vertex-rate materials is relit for "
          "each camera ('Floor': why0; and 1 more) and costs 40 ms of CPU "
          'work a frame at 1000 triangles (the budget is 25)', b)
    check('both: each price by its own number (a two-triangle floor with '
          'a highlight in front of a dense matte ball was refused in '
          'words that sent the user to the floor)',
          c == 'the corner light costs 43 ms of CPU work a frame at 1000 '
          'triangles (the budget is 25): 30 ms to choose it per corner '
          'for 1 vertex-rate material, 13 ms to light 1 again for each '
          "camera ('Floor': a highlight)", c)
    check('a relight that was stopped gives a floor, and says how many '
          'materials were measured',
          d == 'the corner light costs more than 26 ms of CPU work a frame '
          'at 1000 triangles (the budget is 25), the first 2 of 5 '
          'materials measured: 4 ms to choose it per corner for 1 '
          'vertex-rate material, more than 22 ms to light 1 again for '
          "each camera ('Ball': a highlight)", d)


def test_n12_a_verdict_that_cannot_be_reached_and_a_settling_carried():
    # ---- an error in the reading is not a reason to take the road from
    #      the scene: that material is lit again, as every material was
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _matte(sc)
    real_eye = R.corner_light_eye

    def eye(job, mi, st_):
        if int(mi) == 1:
            raise KeyError('outputs')
        return real_eye(job, mi, st_)
    with fakedevice.installed(), _corner_spies() as spy:
        ref_b = _frame(sc, st, CAM_FAR)[0]
        try:
            R.corner_light_eye = eye
            kit, why, out, _ref = _armed(sc, st)
        finally:
            R.corner_light_eye = real_eye
        check('a verdict that raises leaves the kit armed, with that one '
              'material lit again and the reason kept',
              kit is not None and sorted(kit.vsides) == [0, 2]
              and list(kit.vrelit) == [1]
              and 'its verdict could not be reached (KeyError' in
              kit.vrelit[1], f'{why} {getattr(kit, "vrelit", None)}')
        if kit is not None:
            spy.clear()
            ok, _info = kit.draw(_cam_copy(sc, CAM_FAR), out)
            got = np.array(device.read_target(out)) if ok else None
            check('... and the moving frame is still the frame at rest',
                  ok and spy.relit == [1] and sorted(spy.chosen) == [0, 2]
                  and np.array_equal(got[:, :, :3], ref_b[:, :, :3]),
                  f'{spy.relit} {spy.chosen}')
            kit.release()

    # ---- what was settled for a scene state is carried to the next
    #      arming of it: a kit that is declined at every move was baking
    #      its corner lights again at every rest of an untouched scene
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    with fakedevice.installed(), _corner_spies() as spy:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        carry = {}
        spy.clear()
        kit, why = RTM.build(rec, facts[0], facts[1], state=('v', 1),
                             carry=carry)
        asked = sorted(spy.sides)
        first = None if kit is None else (dict(kit.vsides),
                                          dict(kit.vrelit), kit.vcost)
        if kit is not None:
            kit.release()
        spy.clear()
        kit2, why2 = RTM.build(rec, facts[0], facts[1], state=('v', 1),
                               carry=carry)
        check('the first arming of a scene state settles its corner '
              'lights; the second takes them as they were settled',
              kit is not None and asked == [0, 1, 2] and kit2 is not None
              and not spy.sides and not spy.relit and not spy.chosen
              and kit2.vsides == first[0] and kit2.vrelit == first[1]
              and kit2.vcost == first[2]
              and all(kit2.vsides[m] is first[0][m] for m in first[0]),
              f'{why} {why2} {spy.sides}')
        if kit2 is not None:
            out = device.Target(W, H)
            spy.clear()
            ok, _info = kit2.draw(_cam_copy(sc, CAM_B), out)
            check('... and draws with them: the materials it chose are '
                  'chosen, the ones it lit again are lit again',
                  ok and spy.chosen == [0] and sorted(spy.relit) == [1, 2],
                  f'{spy.chosen} {spy.relit}')
            kit2.release()
        spy.clear()
        kit3, why3 = RTM.build(rec, facts[0], facts[1], state=('v', 2),
                               carry=carry)
        check('another scene state is settled afresh',
              kit3 is not None and sorted(spy.sides) == [0, 1, 2], str(why3))
        if kit3 is not None:
            kit3.release()
        spy.clear()
        kit4, why4 = RTM.build(rec, facts[0], facts[1], carry=carry)
        check('... and so is a caller that names no state at all',
              kit4 is not None and sorted(spy.sides) == [0, 1, 2], str(why4))
        if kit4 is not None:
            kit4.release()
        key = carry['corner'][0]
        check('what is carried is named by the state, the frame '
              'structure, the frame size, the triangle count and the '
              'materials', key[0] == ('v', 2) and key[2:4] == (W, H)
              and key[4] == int(sc.mesh.tris.shape[0])
              and key[5] == (0, 1, 2), str(key[2:]))
    # ---- at the viewport: kept beside the scene state, and gone with it
    with fakedevice.installed(), _corner_spies() as spy:
        vp, eng, sc, st, now = _session(shading_rate='VERTEX')
        had = vp._rt_carry.get('corner')
        check('a viewport keeps what its arming settled, by its own '
              'scene state',
              vp._rt_kit is not None and had is not None
              and had[0][0] == (vp._rt_serial, vp._rt_version),
              str(vp._rt_carry.keys()))
        # the kit goes (as when a move is declined); the next rest of
        # the same scene arms without settling anything again
        with vp.lock:
            gone, vp._rt_kit = vp._rt_kit, None
        vp._rt_drop(gone)
        spy.clear()
        _move(vp, eng, sc, CAM_B)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('a kit lost between two rests of one scene state is armed '
              'again without a bake',
              vp._rt_kit is not None and not spy.sides,
              f'{spy.sides} {RTM.LAST}')
        vp.set_scene(sc, st)                           # an edit
        _move(vp, eng, sc, CAM_C)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('... and an edit settles afresh, under the new state',
              vp._rt_kit is not None and sorted(spy.sides) == [0, 1, 2]
              and vp._rt_carry['corner'][0][0]
              == (vp._rt_serial, vp._rt_version), str(spy.sides))
        # a scene state with no corner light in it keeps nothing of the
        # one before
        st2 = _settings()
        sc2 = _scene(st2)
        vp.set_scene(sc2, st2)
        _move(vp, eng, sc2, CAM_A)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('what was carried goes with its scene state: a pixel-rate '
              'scene after it holds no corner light',
              vp._rt_kit is not None and 'corner' not in vp._rt_carry
              and vp._rt_carry.get('version') == vp._rt_version,
              str(vp._rt_carry.keys()))
        _wait(vp)


def test_n6_a_frame_shaded_on_the_cpu_says_what_sent_it_there():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        rec.meta.pop('shade', None)
        saved = dict(R.LAST_GPU_VERDICT)
        try:
            R.LAST_GPU_VERDICT.update(
                wanted=True, engaged=False,
                why='no GLSL emitter for ShaderNodeBsdfGlass')
            kit, why = RTM.build(rec, facts[0], facts[1])
            check('a frame the planner sent to the CPU names the planner\'s '
                  'reason', kit is None and str(why) == (
                      'the frame did not shade on the GPU: no GLSL emitter '
                      'for ShaderNodeBsdfGlass'), str(why))
            check('... on the panel too',
                  'ShaderNodeBsdfGlass' in RTM.status(st),
                  RTM.status(st))
            R.LAST_GPU_VERDICT.update(wanted=True, engaged=False,
                                      why='x' * 400 + '\nsecond line')
            _k, why = RTM.build(rec, facts[0], facts[1])
            check('... one line, bounded', '\n' not in str(why)
                  and len(str(why)) <= 200 and str(why).endswith('...'),
                  str(len(str(why))))
            R.LAST_GPU_VERDICT.update(wanted=True, engaged=True, why='')
            _k, why = RTM.build(rec, facts[0], facts[1])
            check('with no reason on file the line is the plain one',
                  str(why) == 'the frame did not shade on the GPU', str(why))
        finally:
            R.LAST_GPU_VERDICT.clear()
            R.LAST_GPU_VERDICT.update(saved)


def test_n7_a_worker_waits_out_another_viewports_slice():
    """Two rendered viewports: one's real-time frame holds the pipeline
    for a slice on the main thread. The other's worker used to find it
    held and shade its frame on the CPU; a slice is milliseconds, so it
    waits. A render that is NOT a slice is still never waited for."""
    def run(slice_flag):
        with fakedevice.installed():
            vp, eng, sc, st, now = _session()
            if not check('armed', vp._rt_kit is not None):
                return None, None
            held, go = threading.Event(), threading.Event()

            def other():
                with marshal.PIPELINE:
                    if slice_flag:
                        PV._RT_SLICE[0] += 1
                    held.set()
                    go.wait(120)
                    if slice_flag:
                        PV._RT_SLICE[0] -= 1

            th = threading.Thread(target=other, daemon=True)
            th.start()
            held.wait(10)
            said = []
            real = vp.complain
            vp.complain = lambda what, detail='': said.append(what)
            # (second review) the holder lets go when the WORKER HAS ASKED
            # for the pipeline, not 50 ms after the kick: a worker that
            # arrived later found it free, and the half that expects the
            # CPU failed with nothing wrong (and the other half passed
            # without a wait)
            lock = marshal.PIPELINE
            asked = threading.Event()
            me = threading.get_ident()

            class _Asked:
                def acquire(self, *a, **k):
                    if threading.get_ident() != me:
                        asked.set()
                    return lock.acquire(*a, **k)

                def release(self):
                    return lock.release()

                def __enter__(self):
                    self.acquire()
                    return self

                def __exit__(self, *exc):
                    self.release()

            marshal.PIPELINE = _Asked()
            try:
                vp.want(_vcam(sc, CAM_B), W, H)
                vp.kick(eng, standard=True)
                at_door = asked.wait(60)
                if slice_flag:
                    # (the wait itself: give the worker's timed acquire a
                    # moment to be inside it before the slice ends)
                    time.sleep(0.02)
            finally:
                go.set()
                th.join(10)
                _wait(vp)
                marshal.PIPELINE = lock
            vp.complain = real
            check('the worker reached the pipeline while it was held',
                  at_door)
            return vp.last_engaged, said

    wait = PV.RT_SLICE_WAIT
    try:
        PV.RT_SLICE_WAIT = 60.0           # the suite's machine may be slow
        engaged, said = run(True)
        check('behind another viewport\'s slice the frame waits and is '
              'drawn by the driver', engaged == 'GPU' and not said,
              f'{engaged} {said}')
    finally:
        PV.RT_SLICE_WAIT = wait
    engaged, said = run(False)
    check('behind a render that is no slice it shades on the CPU, as before',
          engaged == 'CPU' and any('driver is busy' in s for s in said),
          f'{engaged} {said}')
    check('no slice is left counted', PV._RT_SLICE[0] == 0)
    check('the wait is bounded well under a second\'s worth of frames',
          0.05 <= wait <= 1.0, str(wait))


def test_n8_a_frame_with_nothing_in_view_says_so():
    """A first frame at rest that shows no geometry reaches no shading
    stage. It was answered 'the frame did not shade on the GPU' with
    nothing after it, as if something had refused."""
    st = _settings()
    sc = _scene(st)
    sc.camera.matrix_world = look_at_matrix(CAM_A, (30.0, -40.0, 60.0))
    with fakedevice.installed():
        s2 = st.copy()
        s2._viewport = True
        s2._keep_gpu_frame = True
        post.LAST_CHAIN.clear()
        rec = device.record_begin()
        try:
            img = R.render(sc, s2)
            post.process(img, s2, frame=0, target_size=(W, H))
            facts = (dict(FR.LAST), dict(post.LAST_CHAIN))
        finally:
            device.record_end()
            FR.release(s2)
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('an empty view arms nothing, and the line says why',
              kit is None and 'nothing in view' in str(why)
              and 'did not shade' not in str(why), str(why))
        check('... a verdict on nothing', RTM._session()['dead'] is None
              and not RTM._session()['refused'])


def test_n9_a_batch_that_cannot_be_built_is_a_verdict_on_this_scene():
    """The triangle batch failing to build -- the host or the driver out
    of memory for a few hundred thousand triangles -- switched real-time
    navigation off for the whole session, lighter scenes included."""
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        real = device.mesh_batch

        def no_memory(*a, **k):
            raise MemoryError('the vertex buffer')

        device.mesh_batch = no_memory
        try:
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            device.mesh_batch = real
        sess = RTM._session()
        tris = int(sc.mesh.tris.shape[0])
        check('no kit, and the reason names the size',
              kit is None and f'{tris} triangles' in str(why)
              and 'MemoryError' in str(why), str(why)[:140])
        check('... remembered for this structure at this triangle count, '
              'not for the session',
              sess['dead'] is None and RTM.enabled(st)
              and [v[0] for v in sess['heavy'].values()] == [tris])
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why2 = RTM.arm(rec, facts[0], facts[1], out)
        check('the same scene refuses from memory', kit is None
              and why2 == why)
        keep = np.arange(0, tris, 2)
        lite = _lighter(sc, keep)
        _ref, rec, facts = _frame(lite, st, CAM_A, record=True)
        kit, why3 = RTM.arm(rec, facts[0], facts[1], out)
        check('a lighter scene of the same structure is tried, and arms',
              kit is not None, str(why3))
        if kit is not None:
            kit.release()


# -------------------------------------- (O) the CPU road: the same bits, sooner


def _dense_scene(st, w=W, h=H):
    """The demo scene with a ball of 48,000 triangles: at 80 x 60 that
    is ten triangles to the pixel -- the frame the empty-box proof and
    the bucketed sweep exist for."""
    from .scenebuild import _mesh_concat, cube, plane, sphere
    sc = demo_scene(st)
    mesh = _mesh_concat([
        plane(z=0.0, size=11.0, mat=0, obj=0),
        sphere(centre=(-1.3, 0.2, 1.0), radius=1.0, mat=1, obj=1),
        cube(centre=(1.4, -0.4, 0.9), size=1.8, mat=2, obj=2),
        sphere(centre=(0.2, -1.6, 0.8), radius=0.8, segs=200, rings=120,
               mat=1, obj=1),
    ])
    mesh.smooth = np.asarray(mesh.mat_index) == 1
    sc.mesh = mesh
    PV.shape_settings(st, w, h)
    st.resolution_x, st.resolution_y = w, h
    return sc


def _cpu_frame(sc, st):
    """One CPU frame from cold caches (nothing a switch could hide
    behind)."""
    from ..core import lights as LI
    from ..core import mathx as MX
    R.clear_caches()
    R._GBUF_CACHE.clear()
    del MX._EXTENT_MEMO[:]
    s2 = st.copy()
    s2.render_device = 'CPU'
    return np.array(R.render(sc, s2))


CPU_SWITCHES = [
    ('the empty-box reject', 'raster', 'EMPTY_BOX_REJECT', False),
    ('the factored sweep', 'raster', 'SWEEP_FACTORED', False),
    ('the corner columns', 'raster', 'CORNER_COLUMNS', False),
    ('the three-term fetch', 'raster', 'FETCH_CORNERS', False),
    ('the column sums', 'mathx', 'SUM3', False),
    ('the shadow taps at once', 'lights', 'LOOKUP_TAPS_AT_ONCE', 0),
]

CPU_LOOKS = [
    ('the default look', {}),
    ('culled, snapped, 16-bit depth',
     {'backface_cull': True, 'vertex_snap': True, 'vertex_snap_grid': 1.0,
      'depth_precision': 16}),
    ("painter's algorithm, affine", {'depth_sort': 'PAINTERS',
                                     'tex_perspective': False}),
    ('vertex-rate shading with fog', {'shading_rate': 'VERTEX', 'fog': True}),
    ('N64 coverage', {'n64_coverage_aa': True, 'aa_mode': 'NONE',
                      'aa_samples': 1}),
]


def test_o1_every_cpu_economy_is_the_statement_it_replaces():
    from ..core import lights as LI
    from ..core import mathx as MX
    mods = {'raster': raster, 'mathx': MX, 'lights': LI}
    check('this NumPy passed both import-time probes (the shortcuts are on)',
          MX.SUM3 is True and raster.FETCH_CORNERS is True)
    for label, kw in CPU_LOOKS:
        try:
            st = RenderSettings()
            for k, v in kw.items():
                if not hasattr(st, k):
                    raise AttributeError(f'no setting called {k}')
                setattr(st, k, v)
            st.threads = 1
            st.preview_scale = 1
            sc = _dense_scene(st)
            ref = _cpu_frame(sc, st)
            check(f'{label}: a picture, finite',
                  ref.ndim == 3 and bool(np.isfinite(ref).all())
                  and float(ref[:, :, :3].std()) > 0.01)
            for what, mod, name, off in CPU_SWITCHES:
                m = mods[mod]
                on = getattr(m, name)
                try:
                    setattr(m, name, off)
                    got = _cpu_frame(sc, st)
                finally:
                    setattr(m, name, on)
                check(f'{label}: without {what} the frame is the same bits',
                      got.shape == ref.shape and np.array_equal(got, ref),
                      '' if got.shape != ref.shape else '%d px differ' % int(
                          (got != ref).any(axis=2).sum()))
        except Exception:                                       # noqa: BLE001
            check(f'{label}: runs', False, traceback.format_exc())


def test_o2_the_empty_box_reject_drops_only_what_draws_nothing():
    """The raster alone, where the proof lives: a dense mesh at five
    sizes, the G-buffer plane for plane, and the number of triangles the
    sweep never saw."""
    st = RenderSettings()
    sc = _dense_scene(st)
    view, proj, vp, _eye = R.camera_matrices(sc.camera, W, H)
    mesh = sc.mesh
    seen = []
    real = raster._covers_no_centre

    def spy(*a):
        out = real(*a)
        seen.append((int(out.size), int(out.sum())))
        return out

    for w, h in ((40, 22), (80, 60), (160, 90), (320, 180), (640, 360)):
        _v, _p, vp, _e = R.camera_matrices(sc.camera, w, h)
        planes = []
        for on in (True, False):
            keep = raster.EMPTY_BOX_REJECT
            raster._covers_no_centre = spy
            del seen[:]
            try:
                raster.EMPTY_BOX_REJECT = on
                gb = raster.rasterize(mesh.verts, mesh.tris, vp, w, h)
            finally:
                raster.EMPTY_BOX_REJECT = keep
                raster._covers_no_centre = real
            planes.append((gb, list(seen)))
        (a, sa), (b, sb) = planes
        same = all(np.array_equal(getattr(a, n), getattr(b, n),
                                  equal_nan=True)
                   for n in ('tri', 'bary', 'depth', 'zndc')
                   if getattr(a, n, None) is not None)
        dropped = sum(d for _n, d in sa)
        total = sum(n for n, _d in sa)
        check(f'{w}x{h}: the G-buffer is the same with and without it',
              same and not sb and total > 0,
              f'{dropped} of {total} triangles never reached the sweep')
        if (w, h) == (40, 22):
            check('... and at the smallest size it drops most of the mesh',
                  dropped > total * 0.5, f'{dropped} of {total}')


def test_o3_a_scene_of_many_images_prepares_each_once():
    """The texture cache emptied itself whenever a frame found more than
    32 entries in it: from 34 images up, every frame prepared every
    texture again."""
    from ..core import texture as TX
    from ..core.scene import ImageBuffer
    st = RenderSettings()
    st.tex_mipmap = True
    sc = demo_scene(st)
    rng = np.random.default_rng(3)
    for i in range(40):
        sc.images[f'img{i:02d}'] = ImageBuffer(
            name=f'img{i:02d}',
            pixels=rng.random((16, 16, 4)).astype(np.float32))
    R.clear_caches()
    made = []
    real = R.Texture

    class Counting(real):
        def __init__(self, *a, **k):
            made.append(k.get('name', ''))
            super().__init__(*a, **k)

    R.Texture = Counting
    try:
        first = R.prepare_textures(sc, st)
        n_first = len(made)
        second = R.prepare_textures(sc, st)
        n_second = len(made) - n_first
        check('the first frame prepares every image once',
              n_first >= 41, str(n_first))
        check('the second frame prepares NONE of them again',
              n_second == 0, f'{n_second} prepared again')
        check('... and hands back the very same textures',
              all(second[k] is first[k] for k in first))
        # another scene's images push the stale ones out, oldest first,
        # and never the frame in hand's
        sc2 = demo_scene(st)
        for i in range(40):
            sc2.images[f'other{i:02d}'] = ImageBuffer(
                name=f'other{i:02d}',
                pixels=rng.random((16, 16, 4)).astype(np.float32))
        third = R.prepare_textures(sc2, st)
        keys = [k for k in R._TEX_CACHE if not isinstance(k, str)]
        mine = [k for k in keys if str(k[0]).startswith('other')]
        check('the frame in hand keeps all of its own',
              len(mine) == 40 and all(f'other{i:02d}' in third
                                      for i in range(40)))
        check('... beside no more than %d stale ones' % R.TEX_CACHE_STALE,
              len(keys) - len([k for k in keys
                               if k[0] in sc2.images]) <= R.TEX_CACHE_STALE,
              f'{len(keys)} entries')
        n0 = len(made)
        R.prepare_textures(sc2, st)
        check('and its next frame prepares nothing', len(made) == n0)
    finally:
        R.Texture = real
        R.clear_caches()


def test_o4_the_mesh_box_is_measured_once_per_array():
    from ..core import mathx as MX
    del MX._EXTENT_MEMO[:]
    rng = np.random.default_rng(9)
    v = rng.standard_normal((5000, 3)).astype(np.float32)
    lo, hi = MX.extent(v)
    check('the box is min and max, the same bits',
          np.array_equal(lo, v.min(axis=0)) and np.array_equal(hi,
                                                               v.max(axis=0)))
    check('the array is remembered, weakly',
          len(MX._EXTENT_MEMO) == 1 and MX._EXTENT_MEMO[0][0]() is v)
    lo[0] = 99.0
    lo2, hi2 = MX.extent(v)
    check('a caller may edit what it was handed',
          np.array_equal(lo2, v.min(axis=0)) and len(MX._EXTENT_MEMO) == 1)
    v[17] = (50.0, -50.0, 50.0)
    lo3, hi3 = MX.extent(v)
    check('an edit in place is measured again',
          np.array_equal(lo3, v.min(axis=0))
          and np.array_equal(hi3, v.max(axis=0)) and float(hi3[0]) == 50.0)
    twin = v.copy()
    twin[3] = (-70.0, 0.0, 0.0)
    lo4, _hi4 = MX.extent(twin)
    check('another array is never answered from this one\'s box',
          float(lo4[0]) == -70.0)
    for _ in range(8):
        MX.extent(rng.standard_normal((10, 3)).astype(np.float32))
    check('the memo is bounded', len(MX._EXTENT_MEMO) <= 4)
    lights_mod = __import__('halcyon.core.lights', fromlist=['x'])
    c, r = lights_mod.scene_bounds(v)
    lo5, hi5 = v.min(axis=0), v.max(axis=0)
    check('scene_bounds stands on it and is the centre and radius it was',
          np.array_equal(c, ((lo5 + hi5) * 0.5).astype(np.float32))
          and r == float(np.linalg.norm(hi5 - lo5)) * 0.5 + 1e-4)
    del MX._EXTENT_MEMO[:]


def test_o5_the_probes_ask_this_numpy_and_can_say_no():
    from ..core import mathx as MX
    for dt in (np.float32, np.float64):
        rows = MX.probe_rows(dt)
        with np.errstate(all='ignore'):
            ref = np.sum(rows, axis=-1)
            check(f'{np.dtype(dt).name}: sum3 is np.sum on rows chosen to '
                  'tell',
                  MX.same_floats(MX.sum3(rows), ref)
                  and MX.same_floats(MX.sum3(rows, keepdims=True)[:, 0], ref),
                  f'{rows.shape[0]} rows')
            other = rows[:, 0] + (rows[:, 1] + rows[:, 2])
            check(f'{np.dtype(dt).name}: ... another order of the three is '
                  'caught', not MX.same_floats(other, ref))
            bare = rows[:, 0] + rows[:, 1]
            bare += rows[:, 2]
            check(f'{np.dtype(dt).name}: ... and so is a sum without its '
                  'zero', not MX.same_floats(bare, ref))
    check('the probes pass here', MX._sum3_probe() and raster._fetch_probe())
    real = MX._sum3_columns
    try:
        MX._sum3_columns = lambda p: p[..., 0] + (p[..., 1] + p[..., 2])
        check('a column sum in another order fails the probe',
              MX._sum3_probe() is False)
    finally:
        MX._sum3_columns = real
    real_f = raster._fetch_corners
    try:
        def wrong(a, b):
            if a.ndim == 2:
                return a[:, 0] * b[:, 0] + (a[:, 1] * b[:, 1]
                                            + a[:, 2] * b[:, 2])
            return a[:, 0] * b[:, 0, None] + (a[:, 1] * b[:, 1, None]
                                              + a[:, 2] * b[:, 2, None])

        raster._fetch_corners = wrong
        check('a fetch in another order fails its probe',
              raster._fetch_probe() is False)
    finally:
        raster._fetch_corners = real_f
    a = np.arange(12, dtype=np.int64).reshape(4, 3)
    check('anything but a float (..., 3) array takes np.sum itself',
          np.array_equal(MX.sum3(a), a.sum(axis=-1))
          and MX.sum3(np.ones((4, 2), np.float32)).tolist() == [2.0] * 4)


def test_o6_the_shadow_lookup_is_the_tap_loop():
    from ..core import lights as LI
    st = RenderSettings()
    sc = demo_scene(st)
    PV.shape_settings(st, W, H)
    R.clear_caches()
    R.render(sc, st)                       # bakes the lamps' maps
    maps = [sm for sm in (getattr(l, 'shadow_map', None)
                          for l in sc.lights) if sm is not None]
    flat = []
    for sm in maps:
        flat.extend(sm if isinstance(sm, (list, tuple)) else [sm])
    flat = [m for m in flat if hasattr(m, 'lookup')]
    if not check('the frame baked shadow maps to look up', len(flat) >= 1,
                 str(len(flat))):
        return
    rng = np.random.default_rng(4)
    P = (rng.random((3000, 3)).astype(np.float32) - 0.5) * 12.0
    keep = LI.LOOKUP_TAPS_AT_ONCE
    for sm in flat[:3]:
        for taps, soft in ((1, 0.0), (4, 1.5), (9, 2.5), (16, 4.0)):
            bias = np.float32(0.02)
            a = sm.lookup(P, bias, soft, taps)
            try:
                LI.LOOKUP_TAPS_AT_ONCE = 0
                b = sm.lookup(P, bias, soft, taps)
            finally:
                LI.LOOKUP_TAPS_AT_ONCE = keep
            check(f'{taps} taps, softness {soft}: the sweep is the loop',
                  np.array_equal(a, b) and a.dtype == b.dtype
                  and float(a.min()) >= 0.0 and float(a.max()) <= 1.0)
    big = (rng.random((keep + 1, 3)).astype(np.float32) - 0.5) * 12.0
    check('past %d points the loop keeps its cache-sized temporaries'
          % keep, flat[0].lookup(big, np.float32(0.02), 2.0, 9).shape
          == (keep + 1,))


def test_o7_the_reject_never_chooses_the_road_a_batch_takes():
    """The empty-box reject drops triangles that own no fragment, which
    is true on either road of fill_batched -- but it ran BEFORE the count
    that chooses the road, and a dense mesh seen small was left with
    fewer than BATCH_MIN_TRIS triangles: the loop, where 1.92.0 ran the
    sweep. The loop is not handed the Painter's key and settles a depth
    tie by another rule, so the frame changed with the switch."""
    from .scenebuild import _mesh_concat, cube, plane, sphere

    def painters(st, w, h):
        sc = demo_scene(st)
        mesh = _mesh_concat([
            plane(z=0.0, size=11.0, mat=0, obj=0),
            cube(centre=(0.6, -0.4, 0.1), size=3.2, mat=2, obj=2),
            sphere(centre=(-6.0, 9.0, 1.2), radius=0.15, segs=220,
                   rings=108, mat=1, obj=1)])
        mesh.smooth = np.asarray(mesh.mat_index) == 1
        sc.mesh = mesh
        PV.shape_settings(st, w, h)
        st.resolution_x, st.resolution_y = w, h
        return sc

    def decal(st, w, h):
        def patch(size, at, mat, obj):
            v, n_, uv, t, _m, _o = plane(z=0.0, size=size, mat=mat, obj=obj)
            v = v.copy()
            v[:, 0] += at[0]
            v[:, 1] += at[1]
            return (v, n_, uv, t, mat, obj)

        sc = demo_scene(st)
        mesh = _mesh_concat([
            patch(2.4, (0.3, -1.2), 2, 2),      # the decal, ON the floor
            plane(z=0.0, size=11.0, mat=0, obj=0),
            sphere(centre=(-7.0, 12.0, 1.2), radius=0.02, segs=220,
                   rings=108, mat=1, obj=1)])
        mesh.smooth = np.asarray(mesh.mat_index) == 1
        sc.mesh = mesh
        PV.shape_settings(st, w, h)
        st.resolution_x, st.resolution_y = w, h
        return sc

    real_cov = raster._covers_no_centre
    real_cls = raster._size_classes
    for label, build, kw, (w, h) in (
            ("Painter's, a dense ball two pixels wide", painters,
             {'depth_sort': 'PAINTERS'}, (80, 60)),
            ('a decal lying on the floor, a dense ball a pixel wide',
             decal, {}, (320, 180))):
        st = RenderSettings()
        for k, v in kw.items():
            setattr(st, k, v)
        st.threads = 1
        st.preview_scale = 1
        sc = build(st, w, h)
        frames, sweeps, dropped = {}, {}, []

        def cov(*a):
            out = real_cov(*a)
            dropped.append((int(out.size), int(out.sum())))
            return out

        for on in (True, False):
            seen = []

            def cls(span, _seen=seen):
                _seen.append(int(np.asarray(span).size))
                return real_cls(span)

            keep = raster.EMPTY_BOX_REJECT
            raster._covers_no_centre = cov
            raster._size_classes = cls
            try:
                raster.EMPTY_BOX_REJECT = on
                frames[on] = _cpu_frame(sc, st)
            finally:
                raster.EMPTY_BOX_REJECT = keep
                raster._covers_no_centre = real_cov
                raster._size_classes = real_cls
            sweeps[on] = seen
        # (the camera's own raster is the last sweep of the frame)
        check(f'{label}: the reject leaves the camera raster fewer '
              'triangles than the loop is chosen below, and it is swept '
              'all the same',
              len(sweeps[True]) == len(sweeps[False]) >= 1
              and sweeps[True][-1] < raster.BATCH_MIN_TRIS
              <= sweeps[False][-1]
              and dropped and sum(d for _n, d in dropped) > 40000,
              f'swept {sweeps[True][-1]} with it, {sweeps[False][-1]} '
              'without')
        same = np.array_equal(frames[True], frames[False])
        check(f'{label}: the frame is the same bits with the reject on '
              'and off', same, '' if same else '%d px differ' % int(
                  (frames[True] != frames[False]).any(axis=2).sum()))


class _OwnedLock:
    """A lock that knows which thread holds it. The checks of the two
    caches ask whether the thread CALLING holds the lock, which
    `locked()` cannot say with two threads about."""

    def __init__(self):
        self._lock = threading.Lock()
        self.owner = None

    def __enter__(self):
        self._lock.acquire()
        self.owner = threading.get_ident()
        return self

    def __exit__(self, *_exc):
        self.owner = None
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def mine(self):
        return self.owner == threading.get_ident()


def test_o8_a_cached_texture_is_of_the_very_array_it_was_made_from():
    """The texture cache keys an image on id(pixels): an address. Where
    the prepared texture is a converted copy, nothing keeps the array
    alive, and since the cache stopped emptying itself an array at a dead
    one's address was handed the dead one's texture -- the previous frame
    of a movie texture, a stroke painted over."""
    from ..core.scene import ImageBuffer
    st = RenderSettings()
    st.tex_max_size = 8                 # a converted copy of the pixels
    sc = demo_scene(st)
    R.clear_caches()
    try:
        a = np.full((16, 16, 4), 0.25, np.float32)
        sc.images['movie'] = ImageBuffer(name='movie', pixels=a)
        t1 = R.prepare_textures(sc, st)['movie']
        check('the same array: the same texture, prepared once',
              R.prepare_textures(sc, st)['movie'] is t1)
        key = next(k for k in R._TEX_CACHE
                   if not isinstance(k, str) and k[0] == 'movie')
        # the next frame of the movie: another array. Its address is
        # the allocator's to choose, so the collision is made here: the
        # dead array's entry is filed under the new one's address
        b = np.full((16, 16, 4), 0.75, np.float32)
        sc.images['movie'] = ImageBuffer(name='movie', pixels=b)
        del a
        R._TEX_CACHE[(key[0], id(b), key[2], key[3])] = R._TEX_CACHE.pop(key)
        if key in R._TEX_SRC:
            R._TEX_SRC[(key[0], id(b), key[2], key[3])] = R._TEX_SRC.pop(key)
        t2 = R.prepare_textures(sc, st)['movie']
        check("an array at a dead one's address is not handed its texture",
              t2 is not t1 and abs(float(np.asarray(t2.pixels).mean())
                                   - 0.75) < 0.2
              and abs(float(np.asarray(t1.pixels).mean()) - 0.25) < 0.2,
              f'{float(np.asarray(t2.pixels).mean()):.2f}')
        # an entry whose array died is no entry: it goes, uncounted
        c = np.full((16, 16, 4), 0.5, np.float32)
        sc.images['once'] = ImageBuffer(name='once', pixels=c)
        R.prepare_textures(sc, st)
        del sc.images['once']
        del c
        R.prepare_textures(sc, st)
        check('a texture whose pixels are gone leaves the cache at once',
              not any(k[0] == 'once' for k in R._TEX_CACHE
                      if not isinstance(k, str)))
        # R255 (second review): ... which only ever happened to a
        # CONVERTED copy. At the default texture settings the prepared
        # texture is the exported array itself, the entry keeps that
        # array alive, and 32 earlier frames of a movie texture stayed
        # (2 GB at 2048 pixels; 1.92.0 kept none)
        std = RenderSettings()
        other = RenderSettings()
        other.tex_wrap_default = 'EXTEND' \
            if std.tex_wrap_default != 'EXTEND' else 'REPEAT'
        scd = demo_scene(std, with_texture=False)
        R.clear_caches()
        first = np.full((16, 16, 4), 0.5, np.float32)
        scd.images['movie'] = ImageBuffer(name='movie', pixels=first)
        scd.images['still'] = ImageBuffer(
            name='still', pixels=np.full((16, 16, 4), 0.5, np.float32))
        R.prepare_textures(scd, other)          # the image, other settings
        same = []
        for f in range(40):
            arr = np.full((16, 16, 4), f / 40.0, np.float32)
            scd.images['movie'] = ImageBuffer(name='movie', pixels=arr)
            same.append(R.prepare_textures(scd, std)['movie'].pixels is arr)

        def of(name, st_):
            return [k for k in R._TEX_CACHE if not isinstance(k, str)
                    and k[0] == name and k[3][1] == st_.tex_wrap_default]

        check('at the default settings the prepared texture IS the exported '
              'array', all(same))
        check('forty frames of a movie texture leave one texture of it in '
              'the cache: a newer array supersedes the older ones',
              len(of('movie', std)) == 1 and of('movie', std)[0][1] == id(arr),
              f"{len(of('movie', std))} entries")
        check('... of that image under those settings, and of nothing else',
              len(of('still', std)) == 1 and len(of('movie', other)) == 1
              and of('movie', other)[0][1] == id(first),
              f"still {len(of('still', std))}, the other settings "
              f"{len(of('movie', other))}")
        R.clear_caches()
        # one render at a time is inside the cache. R255 (second
        # review): the lock is round the dictionary work alone now (the
        # conversions run outside it), so the question is put to each
        # function that reads or edits the two dictionaries -- is the
        # lock held, and by the thread that is calling
        seen = []
        names = ('_tex_claim', '_tex_file', '_tex_release', '_tex_settle')
        reals = {n: getattr(R, n) for n in names}
        keep_lock = R._TEX_LOCK
        lock = R._TEX_LOCK = _OwnedLock()

        def spied(name):
            def spy(*a, **k):
                seen.append((name, lock.mine()))
                return reals[name](*a, **k)
            return spy

        for n in names:
            setattr(R, n, spied(n))
        try:
            errors = []

            def hammer(scene):
                try:
                    for _i in range(150):
                        R.prepare_textures(scene, st)
                except Exception as exc:                        # noqa: BLE001
                    errors.append(repr(exc))

            rng = np.random.default_rng(5)
            scenes = []
            for tag in ('p', 'q'):
                sx = demo_scene(st)
                for i in range(40):
                    sx.images[f'{tag}{i:02d}'] = ImageBuffer(
                        name=f'{tag}{i:02d}',
                        pixels=rng.random((16, 16, 4)).astype(np.float32))
                scenes.append(sx)
            threads = [threading.Thread(target=hammer, args=(sx,))
                       for sx in scenes]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        finally:
            for n in names:
                setattr(R, n, reals[n])
            R._TEX_LOCK = keep_lock
        loose = sorted({n for n, held in seen if not held})
        check('two renders at once: each waits its turn at the cache, and '
              'neither loses a frame',
              set(names) - {'_tex_release'} <= {n for n, _h in seen}
              and not loose and not errors,
              str(errors[:2]) if errors else
              'without the lock: ' + ', '.join(loose) if loose else '')
    finally:
        R.clear_caches()


class _PixelImage:
    """What compat.image_pixels reads of a bpy Image: an unchanged file
    on disk unless told otherwise. `reads` (shared) names every read out
    of "Blender"; `fill` is what the buffer holds."""
    has_data = True
    is_dirty = False

    def __init__(self, name, reads, size=8, source='FILE', fill=0.5,
                 seen=None):
        self.name_full = name
        self.source = source
        self.size = (size, size)
        self.filepath_raw = '' if source == 'GENERATED' else '//' + name
        self.fill = fill
        owner = self

        class _Pixels:
            def foreach_get(self, buf):
                reads.append(name)
                if seen is not None:
                    seen(name)
                buf[:] = owner.fill
        self.pixels = _Pixels()


def test_o9_a_second_export_reads_no_image_out_of_blender_again():
    """compat.image_pixels kept 24 images in a queue that a read did not
    touch: a scene of 25 or more had every one evicted before its next
    read, so every export read every image again and handed the texture
    cache a new array -- every texture prepared again on every edit and
    every animation frame.

    R255 (second review): the byte bound that replaced the queue was
    applied at every insert to the least recently read image, which is
    the image an export asks for next -- one image past the budget and
    every export read all of them again. The bound is applied between
    exports now, and the checks of it are in bytes (the old ones set
    the budget to zero, where bytes and a count cannot be told apart)."""
    from .. import compat
    reads = []
    images = [_PixelImage(f'img{i:02d}', reads) for i in range(40)]
    one = 8 * 8 * 4 * 4                 # bytes of one 8 x 8 image

    def export(ims):
        """What export_scene does with the cache: say that an export
        begins, then read each image once. Returns the names read out
        of Blender."""
        compat.image_export_begins()
        del reads[:]
        got = [compat.image_pixels(im) for im in ims]
        return list(reads), got

    def names():
        return sorted(k[0] for k in compat._PIXEL_CACHE)

    def held():
        return sum(v.nbytes for v in compat._PIXEL_CACHE.values())

    keep = compat._PIXEL_BYTES
    compat.clear_image_cache()
    try:
        r1, first = export(images)
        r2, second = export(images)
        check('forty images, exported twice: read out of Blender once each',
              len(r1) == 40 and not r2
              and all(a_ is b_ for a_, b_ in zip(first, second)),
              f'{len(r1)} then {len(r2)} reads')
        # ---- a scene past the budget: what the export in hand reads
        # never leaves, and neither does what the one before it read
        compat._PIXEL_BYTES = 10 * one
        compat.clear_image_cache()
        r1, first = export(images[:30])
        r2, second = export(images[:30])
        r3, _third = export(images[:30])
        check('thirty images in a budget of ten: every export after the '
              'first reads none of them again',
              len(r1) == 30 and not r2 and not r3
              and all(a_ is b_ for a_, b_ in zip(first, second))
              and len(compat._PIXEL_CACHE) == 30,
              f'{len(r1)}, {len(r2)}, {len(r3)} reads; '
              f'{len(compat._PIXEL_CACHE)} cached')
        # one of them repainted: that one is read, and nothing after it
        images[5].is_dirty = True
        images[5].fill = 0.75
        r4, fourth = export(images[:30])
        check('... one of them repainted: that image is read, and the '
              'export reads no other again',
              r4 == ['img05'] and float(fourth[5][0, 0, 0]) == 0.75
              and all(a_ is b_ for i, (a_, b_) in
                      enumerate(zip(first, fourth)) if i != 5), str(r4))
        r5, fifth = export(images[:30])
        r6, sixth = export(images[:30])
        check('... and while it stays as painted it is read (a dirty image '
              'always is) and handed the SAME array, export after export',
              r5 == ['img05'] and r6 == ['img05']
              and fifth[5] is fourth[5] and sixth[5] is fourth[5],
              f'{r5} {r6}')
        images[5].is_dirty = False
        images[5].fill = 0.5
        # ---- the bound is BYTES: of the images the last export did not
        # read, the least recently read leave until the rest fits
        compat._PIXEL_BYTES = 30 * one
        compat.clear_image_cache()
        export(images)                  # forty, in a budget of thirty
        check('the scene in hand is kept whole, past the budget',
              len(compat._PIXEL_CACHE) == 40 and held() == 40 * one)
        export([])                      # another scene, no image
        check('... and still while the export after it runs (it may be '
              'the same scene)', len(compat._PIXEL_CACHE) == 40)
        export([])
        check('once another export has not read them, exactly the budget '
              'is kept: thirty images, the ten read longest ago gone',
              names() == [f'img{i:02d}' for i in range(10, 40)]
              and held() == 30 * one
              and len(compat._PIXEL_ORDER) == 30
              and len(compat._PIXEL_READ) == 30,
              f'{len(compat._PIXEL_CACHE)} cached, {held()} bytes of '
              f'{30 * one}')
        # ---- sizes mixed, so that bytes and a count disagree
        big = [_PixelImage(f'big{i}', reads, size=64) for i in range(3)]
        small = images[:28]
        compat._PIXEL_BYTES = 100 * one         # 102,400 bytes
        compat.clear_image_cache()
        # (2 x 65,536 bytes, 28 x 1,024, 65,536)
        export(big[:2] + small + big[2:])
        export([])
        export([])
        check('three large images among twenty-eight small ones: the two '
              'large ones read first leave, and no small one',
              names() == sorted(['big2'] + [im.name_full for im in small])
              and held() == 65536 + 28 * one and held() <= 100 * one,
              f'{len(compat._PIXEL_CACHE)} cached, {held()} bytes of '
              f'{100 * one}: {[n for n in names() if n.startswith("big")]}')
        # ---- the old count is the floor: 24 images stay whatever
        # their size
        compat._PIXEL_BYTES = 0
        compat.clear_image_cache()
        export(images)
        export([])
        export([])
        check('past a budget of nothing the cache holds %d images, as it did'
              % compat._PIXEL_LIMIT,
              names() == [f'img{i:02d}' for i in range(16, 40)]
              and len(compat._PIXEL_ORDER) == compat._PIXEL_LIMIT)
        # ... and a read keeps an image from being the next one out
        compat.clear_image_cache()
        compat.image_export_begins()
        for im in images[:compat._PIXEL_LIMIT]:
            compat.image_pixels(im)
        compat.image_pixels(images[0])          # touched
        export([images[30]])                    # one more
        export([])                              # ... and the eldest goes
        del reads[:]
        compat.image_pixels(images[0])
        compat.image_pixels(images[1])
        check('the image read last is not the next one out',
              reads == ['img01'], str(reads))
        # ---- and it is the exporter that says where an export begins
        from . import test_r254_viewport as V
        props, EN, _EX, _compat, PVm = V._mods()
        space = NS(hidden=set())
        vp = PVm.Viewport()
        n0 = compat._PIXEL_EXPORT[0]
        V._view_update(EN, vp, V._depsgraph(
            props, [V._mesh_object('A', 21), V._lamp_object()],
            space=space), space)
        check('an export of a scene tells the cache that it begins, once',
              vp.scene is not None and compat._PIXEL_EXPORT[0] == n0 + 1,
              f'{compat._PIXEL_EXPORT[0] - n0} times')
    finally:
        compat._PIXEL_BYTES = keep
        compat.clear_image_cache()


def test_o11_two_exports_at_once_never_cost_an_image():
    """R255 (second review). Two exports overlap by design (the
    viewport's on the main thread, an F12's and a thumbnail's on their
    job threads), and the pixel cache walked its dictionary on every
    miss with no lock: the other thread's insert raised "dictionary
    changed size during iteration" inside image_pixels, whose one
    `except` answered None -- and the exporter leaves an image without
    pixels out of the scene (34 of 1,136 overlapping cold exports in the
    reviewer's stress)."""
    import contextlib
    import io
    from .. import compat
    reads = []
    lock = _OwnedLock()
    keep_lock = compat._PIXEL_LOCK
    held_at_read = []
    edits = []
    names = ('_pixel_trim', '_pixel_forget', '_pixel_read')
    reals = {n: getattr(compat, n) for n in names}

    def spied(name):
        def spy(*a, **k):
            edits.append((name, lock.mine()))
            return reals[name](*a, **k)
        return spy

    sets = [[_PixelImage(f't{t}_{i:02d}', reads,
                         seen=lambda _n: held_at_read.append(lock.mine()))
             for i in range(40)] for t in range(2)]
    lost, errors = [], []

    def exports(mine):
        try:
            for rnd in range(60):
                if rnd % 3 == 0:
                    compat.clear_image_cache()  # (a file opened, a reload)
                compat.image_export_begins()
                for im in mine:
                    if compat.image_pixels(im) is None:
                        lost.append(im.name_full)
        except Exception as exc:                                # noqa: BLE001
            errors.append(repr(exc))

    compat.clear_image_cache()
    compat._PIXEL_LOCK = lock
    for n in names:
        setattr(compat, n, spied(n))
    try:
        threads = [threading.Thread(target=exports, args=(mine,))
                   for mine in sets]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        for n in names:
            setattr(compat, n, reals[n])
        compat._PIXEL_LOCK = keep_lock
        compat.clear_image_cache()
    loose = sorted({n for n, held in edits if not held})
    check("two exports at once: the cache's tables are edited by one at a "
          'time', set(names) <= {n for n, _h in edits} and not loose,
          'without the lock: ' + ', '.join(loose) if loose else '')
    check('... an image is read out of Blender with the lock NOT held',
          bool(held_at_read) and not any(held_at_read),
          f'{sum(held_at_read)} of {len(held_at_read)} reads under it')
    check('... and neither export loses an image or a frame',
          not lost and not errors, f'{lost[:3]} {errors[:2]}')

    # ---- a failure of the bookkeeping is not a failure of the read
    class Broken(dict):
        def __setitem__(self, key, value):
            raise RuntimeError('dictionary changed size during iteration')

    real_cache = compat._PIXEL_CACHE
    said = set(compat._PIXEL_SAID)
    img = _PixelImage('lonely', reads, fill=0.625)
    compat._PIXEL_CACHE = Broken()
    compat._PIXEL_SAID.clear()
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            px = compat.image_pixels(img)
            px2 = compat.image_pixels(img)
    finally:
        compat._PIXEL_CACHE = real_cache
        compat._PIXEL_SAID.clear()
        compat._PIXEL_SAID.update(said)
        compat.clear_image_cache()
    check('a cache that cannot file the image still hands over the pixels '
          'that were read', px is not None and px2 is not None
          and px.shape == (8, 8, 4) and float(px[3, 3, 1]) == 0.625,
          'None' if px is None else '')
    check('... and says so by name, once',
          out.getvalue().count('image cache') == 1
          and 'uncached' in out.getvalue(), out.getvalue().strip()[:120])


def test_o12_the_pixel_cache_sees_a_generated_image_made_again():
    """R255 (second review). The pixel cache's key could see neither a
    Generated image whose type or colour was changed (Blender frees the
    buffer and builds it again; nothing is painted, so the image is not
    dirty, and it has no file) nor an image's alpha mode. While the
    cache was a queue of 24 a scene of 25 images or more read the truth
    on every export regardless; the cache that keeps them served the
    first read until Blender was restarted."""
    from .. import compat
    reads = []

    def scene_of(gen):
        return [_PixelImage(f'img{i:02d}', reads) for i in range(39)] + [gen]

    def export(ims):
        compat.image_export_begins()
        del reads[:]
        got = [compat.image_pixels(im) for im in ims]
        return list(reads), got

    try:
        compat.clear_image_cache()
        gen = _PixelImage('Grid', reads, source='GENERATED', fill=0.25)
        gen.generated_type = 'BLANK'
        gen.generated_color = [0.25, 0.25, 0.25, 1.0]
        gen.use_generated_float = True
        gen.alpha_mode = 'STRAIGHT'
        ims = scene_of(gen)
        export(ims)
        r, _g = export(ims)
        check('a Generated image among forty: read once while nothing '
              'about it changes', not r, str(r))
        gen.generated_color = [0.75, 0.75, 0.75, 1.0]
        gen.fill = 0.75                 # (Blender makes the buffer again)
        r, got = export(ims)
        check('its colour changed: the next export holds the new pixels',
              r == ['Grid'] and float(got[-1][0, 0, 0]) == 0.75,
              f'{r} {float(got[-1][0, 0, 0]):.2f}')
        gen.generated_type = 'UV_GRID'
        gen.fill = 0.5
        r, got = export(ims)
        check('... its type changed: read again',
              r == ['Grid'] and float(got[-1][0, 0, 0]) == 0.5, str(r))
        gen.use_generated_float = False
        r, _g = export(ims)
        check('... its float buffer switched off: read again',
              r == ['Grid'], str(r))
        check('... and one generation of it is kept',
              sum(1 for k in compat._PIXEL_CACHE if k[0] == 'Grid') == 1)
        ims[0].alpha_mode = 'STRAIGHT'
        export(ims)
        ims[0].alpha_mode = 'PREMUL'
        r, _g = export(ims)
        check("a file image's alpha mode changed: that image is read again",
              r == ['img00'], str(r))
        bare = _PixelImage('Bare', reads, source='GENERATED')
        export([bare])
        r, _g = export([bare])
        check('an image with none of those attributes is cached as it was',
              not r, str(r))
    finally:
        compat.clear_image_cache()


def test_o10_a_render_waits_only_for_the_texture_it_needs():
    """R255 (second review). The texture lock was held through every
    conversion, so a render that needed none of the textures in
    preparation -- a material thumbnail of a scene with no image --
    stood at its own prepare_textures call until another render's cold
    preparation was over: 5.2 s of a 5.4 s thumbnail, a minute under a
    VQ preset. The lock is round the dictionary work now; one image is
    still converted once for two renders, through a mark the second one
    waits on, and the waiting has rules of its own."""
    from ..core.scene import ImageBuffer
    st = RenderSettings()
    st.tex_max_size = 8                 # a converted copy of the pixels
    shared = np.full((16, 16, 4), 0.25, np.float32)

    def scene(*names):
        sc = demo_scene(st, with_texture=False)
        for n in names:
            sc.images[n] = ImageBuffer(
                name=n, pixels=shared if n == 'slow'
                else np.full((16, 16, 4), 0.5, np.float32))
        return sc

    sc_a, sc_none = scene('slow'), scene()
    sc_other, sc_both = scene('other'), scene('slow', 'quick')
    started, gate, waiting = (threading.Event(), threading.Event(),
                              threading.Event())
    made, waits, fail, nest = [], [], [], []
    real_tex, real_mark, keep_lock = R.Texture, R._TexFlight, R._TEX_LOCK
    lock = _OwnedLock()

    class Slow(real_tex):               # 'slow' converts when the gate opens
        def __init__(self, *a, **k):
            name = k.get('name', '')
            made.append(name)
            if name == 'slow' and nest:
                # a conversion that asks for the textures of its own
                # scene: the call finds this thread's own mark
                nest.pop()
                nest.append(R.prepare_textures(sc_a, st)['slow'])
            elif name == 'slow':
                started.set()
                gate.wait(30)
                if fail:
                    raise RuntimeError(fail.pop())
            super().__init__(*a, **k)

    class Watched(threading.Event):     # what a waiting render waits on
        def wait(self, timeout=None):
            waits.append(lock.mine())
            waiting.set()
            # (bounded, so that a tree that waits with the lock held
            # fails this test and does not hang it)
            return super().wait(3 if timeout is None else timeout)

    class Mark(real_mark):
        __slots__ = ()

        def __init__(self, px):
            super().__init__(px)
            self.done = Watched()

    def run(sc):
        box = {}

        def body():
            try:
                box['out'] = R.prepare_textures(sc, st)
            except Exception as exc:                            # noqa: BLE001
                box['raised'] = exc
        th = threading.Thread(target=body, daemon=True)
        th.start()
        return th, box

    def let_go():
        gate.set()
        for mark in list(R._TEX_FLIGHT.values()):
            mark.done.set()
        R._TEX_FLIGHT.clear()

    def fresh():
        R.clear_caches()
        for ev in (started, gate, waiting):
            ev.clear()
        del made[:], waits[:], fail[:], nest[:]

    def over(*threads):
        """Whether every render of a scene has returned (a tree that
        leaves one waiting has failed; the rest would only hang on)."""
        for th in threads:
            th.join(8)
        return not any(th.is_alive() for th in threads)

    R.Texture, R._TexFlight, R._TEX_LOCK = Slow, Mark, lock
    try:
        # ---- a render that needs none of the textures in preparation
        fresh()
        ta, box_a = run(sc_a)
        if not check('a cold preparation is under way', started.wait(20)):
            return
        tb, box_b = run(sc_none)
        tc, box_c = run(sc_other)
        tb.join(5)
        tc.join(5)
        check('a render of a scene with no image is not kept waiting by it',
              not tb.is_alive() and 'out' in box_b and ta.is_alive())
        check('... nor is one that prepares another image meanwhile',
              not tc.is_alive() and 'other' in box_c.get('out', ())
              and ta.is_alive() and made.count('other') == 1)
        # ---- one that needs the very image waits, and for that only
        td, box_d = run(sc_both)
        check('a render that needs the image in preparation waits for it',
              waiting.wait(5) and td.is_alive())
        check('... having converted what was its own to convert',
              made.count('quick') == 1 and made.count('slow') == 1,
              f"{made.count('quick')} of quick, {made.count('slow')} of slow")
        gate.set()
        done = over(ta, tb, tc, td)
        check('the image is converted once and both renders are handed '
              'the one texture',
              done and made.count('slow') == 1 and 'out' in box_a
              and 'out' in box_d
              and box_a['out']['slow'] is box_d['out']['slow'],
              f"converted {made.count('slow')} times")
        check('nothing is waited on with the texture lock held',
              bool(waits) and not any(waits), str(waits))
        check('the frame is handed its textures in the order of its images '
              '(the one it waited for is its first)',
              list(box_d.get('out', ()))[:2] == ['slow', 'quick'],
              str(list(box_d.get('out', ()))))
        check('no mark is left standing', not R._TEX_FLIGHT)
        if not done:
            return
        # ---- a conversion that raises wakes its waiter, which converts
        # for itself
        fresh()
        fail.append('the decode failed')
        ta, box_a = run(sc_a)
        started.wait(20)
        td, box_d = run(sc_both)
        waiting.wait(5)
        gate.set()
        done = over(ta, td)
        check('a conversion that raises: its render is given the error',
              isinstance(box_a.get('raised'), RuntimeError)
              and not ta.is_alive(), str(box_a.get('raised')))
        check('... its waiter wakes and converts the image for itself',
              not td.is_alive() and 'slow' in box_d.get('out', ())
              and made.count('slow') == 2,
              f"converted {made.count('slow')} times; "
              f"{box_d.get('raised')}")
        check('... and no mark is left behind', not R._TEX_FLIGHT)
        if not done:
            return
        # ---- ... or is given the same error, when it fails again
        fresh()
        fail.extend(['the decode failed', 'the decode failed'])
        ta, box_a = run(sc_a)
        started.wait(20)
        td, box_d = run(sc_both)
        waiting.wait(5)
        gate.set()
        done = over(ta, td)
        check('a conversion that fails for the waiter too: both renders '
              'are given the error and neither is left waiting',
              done and isinstance(box_a.get('raised'), RuntimeError)
              and isinstance(box_d.get('raised'), RuntimeError)
              and not R._TEX_FLIGHT,
              f"{box_a.get('raised')} / {box_d.get('raised')}")
        if not done:
            return
        te, box_e = run(sc_both)
        check('... and the next frame prepares the image',
              over(te) and 'slow' in box_e.get('out', ()) and abs(float(
                  np.asarray(box_e['out']['slow'].pixels).mean()) - 0.25)
              < 0.01, str(box_e.get('raised')))
        # ---- no render waits on a mark of its own
        fresh()
        gate.set()
        nest.append(None)
        ta, box_a = run(sc_a)
        done = over(ta)
        check('a call made from inside a conversion does not wait for the '
              'conversion it is made from',
              done and 'out' in box_a and not waits,
              f"{box_a.get('raised')} {waits}")
        check('... and both calls are handed the one texture',
              'out' in box_a and bool(nest)
              and nest[0] is box_a['out']['slow'] and not R._TEX_FLIGHT)
    finally:
        let_go()                        # (a tree that left a render waiting)
        R.Texture, R._TexFlight, R._TEX_LOCK = real_tex, real_mark, keep_lock
        R.clear_caches()


# ------------------------------------------- (S) what the review of the round found
#
# 1.93.0 was read again by independent reviewers before it was called
# done. Each test below is one thing they showed with a script, turned
# into the check that would have caught it; each fails on the tree the
# review read.


def _sign_scene(st, at):
    """The demo scene plus a cube whose material the frame pass cannot
    shade (shadeless: the early CPU path), wherever the caller puts it."""
    sc = _scene(st)
    mesh = SB._mesh_concat([
        SB.plane(z=0.0, size=11.0, mat=0, obj=0),
        SB.sphere(centre=(-1.3, 0.2, 1.0), radius=1.0, mat=1, obj=1),
        SB.cube(centre=(1.4, -0.4, 0.9), size=1.8, mat=2, obj=2),
        SB.cube(centre=at, size=1.6, mat=3, obj=3)])
    smooth = np.zeros(mesh.tris.shape[0], bool)
    smooth[mesh.mat_index == 1] = True
    mesh.smooth = smooth
    sc.mesh = mesh
    sc.materials.append(Material(name='Sign', index=3, model='LAMBERT',
                                 diffuse=(1.0, 0.9, 0.1), shadeless=True))
    sc.objects.append(ObjectInfo(name='Sign', index=3, location=at,
                                 matrix_world=np.eye(4, dtype=np.float32)))
    return sc


def test_s1_a_material_without_a_pass_is_never_drawn_black():
    """A material the frame pass cannot shade, out of sight when the
    frame is planned, has no pass on the record. The standard road
    re-plans when it shows and shades that frame on the CPU; the kit
    drew its triangles with no pass at all -- the cleared target's
    black, 9% of the frame in the review's run -- and stayed armed."""
    far = (-12.0, -12.0, 5.0)
    st = _settings()
    sc = _sign_scene(st, (-6.0, -6.0, 1.0))
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        unp = ((rec.meta.get('shade') or {}).get('atlases') or {}).get(
            '__unplanned') or {}
        if not check('out of sight, the material is left unplanned and the '
                     'frame keeps its GPU',
                     bool(R.LAST_GPU_VERDICT.get('engaged'))
                     and [int(k) for k in unp] == [3], str(unp)):
            return
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        if not check('the kit arms, and keeps a box around what has no pass',
                     kit is not None and len(kit.unplanned) == 1, str(why)):
            return
        ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
        check("a view that cannot show it is the hardware's", ok,
              str(info)[:160])
        ok, info = kit.draw(_cam_copy(sc, far), out)
        check("a view that can is handed back, in the planner's own words",
              not ok and "'Sign'" in str(info) and 'shadeless' in str(info)
              and 'inside the view' in str(info), str(info)[:160])
        # (second review) ... and so is a view that holds only a SLICE of
        # it at a frame edge. The one camera above has the whole Sign in
        # the middle of the frame: a kit that asked for the centre of the
        # box passed every check here and drew 158 and 102 pixels of Sign
        # black from these two
        for where, aim in (('beside', (-10.0, -6.0, 1.0)),
                           ('above', (-6.0, -6.0, 4.0))):
            cam = copy.copy(sc.camera)
            cam.matrix_world = look_at_matrix((-6.0, -14.0, 3.0), aim)
            ok, info = kit.draw(cam, out)
            check(f'a view with a slice of it at the frame edge (looking '
                  f'{where} it) is handed back too',
                  not ok and 'inside the view' in str(info),
                  str(info)[:120])
        _std, rec2, facts2 = _frame(sc, st, far, record=True)
        check('the standard road shades that view on the CPU',
              not R.LAST_GPU_VERDICT.get('engaged'))
        got, why2 = RTM.arm(rec2, facts2[0], facts2[1], out, prior=kit)
        check('a kit does not outlive a refine that shaded on the CPU',
              got is None and kit.dead is not None and "'Sign'" in str(why2)
              and RTM.LAST.get('status') == 'refused', str(why2)[:160])
        check('... and that is no verdict on the frame structure',
              not RTM._session()['refused']
              and RTM._session()['dead'] is None)
    # R255 (second review): the box is around what the raster DRAWS. A
    # part switched off by Alpha Clip at a constant alpha is in neither
    # device's G-buffer and not in the kit's batch; a box around it kept
    # the scene from arming, in words about a material that draws nothing
    st = _settings()
    sc = _sign_scene(st, (0.0, 0.0, 2.6))
    sc.materials[3] = dataclasses.replace(
        sc.materials[3], name='Hidden part', alpha_mode='CLIP',
        alpha_clip=0.5, opacity=0.0)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        unp = ((rec.meta.get('shade') or {}).get('atlases') or {}).get(
            '__unplanned') or {}
        sub = rec.meta['raster'].get('subset')
        drawn = int((np.asarray(sc.mesh.mat_index)[sub] == 3).sum()) \
            if sub is not None else -1
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        if check('a part hidden by Alpha Clip, in the middle of the view: '
                 'no raster holds a triangle of it, and the kit arms with '
                 'no box', [int(k) for k in unp] == [3] and drawn == 0
                 and kit is not None and kit.unplanned == [],
                 f'{drawn} drawn, {str(why)[:120]}'):
            ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
            got = np.array(device.read_target(out)) if ok else None
            std, _r, _f = _frame(sc, st, CAM_B)
            check("... and its moving frame is the standard road's",
                  ok and np.array_equal(got[:, :, :3], std[:, :, :3]),
                  str(info)[:120])
            kit.release()
    # ... and the margin of the box test is this frame's own. The vertex
    # snap moves a vertex by up to half a grid step -- 6.5 pixels at a
    # Snap Grid of 13 -- and a tenth of clip space is 4 pixels of an
    # 80-pixel frame: a box wholly past the tenth was snapped back
    # inside, and the material drawn black (6 pixels here)
    far = (-12.0, -12.0, 5.0)
    st = _settings(vertex_snap=True, vertex_snap_grid=13.0)
    sc = _sign_scene(st, (-6.0, -6.0, 1.0))
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if check('a snapped frame arms, with its own margin',
                 kit is not None and len(kit.unplanned) == 1
                 and kit.margin[0] > 0.1, str(why)):
            yaw = np.radians(36.16)
            aim = tuple(float(v) for v in np.float64(far) + 10.0 * np.float64(
                [np.cos(yaw + np.pi / 4), np.sin(yaw + np.pi / 4), -0.35]))
            cam = copy.copy(sc.camera)
            cam.matrix_world = look_at_matrix(far, aim)
            keep = sc.camera
            sc.camera = cam
            _v, _p, vp, _e = R.view_setup(sc, st, W, H)
            sc.camera = keep
            box = kit.unplanned[0][1]
            check('a view whose box is past the tenth and within the snap',
                  not RTM._box_in_view(box, vp)
                  and RTM._box_in_view(box, vp, kit.margin))
            ok, info = kit.draw(cam, out)
            check('... is handed back', not ok
                  and 'inside the view' in str(info), str(info)[:140])
            kit.release()
    check('the margin is the tenth, or the snap, the shift and a pixel',
          RTM._view_margin({'snap': 0.0, 'shift': 0.0}, 80, 60) == (0.1, 0.1)
          and RTM._view_margin({'snap': 16.0, 'shift': 0.5}, 80, 60)
          == (2.0 * 9.5 / 80, 2.0 * 9.5 / 60)
          and RTM._view_margin({'snap': 16.0, 'shift': 0.0}, 1920, 1080)
          == (0.1, 0.1))
    # hidden, but inside the view (under the floor): the frame keeps its
    # GPU, and a kit armed there would end on the first step of an orbit
    st = _settings()
    sc = _sign_scene(st, (0.0, 0.0, -1.2))
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        engaged = bool(R.LAST_GPU_VERDICT.get('engaged'))
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('hidden inside the view: the refine keeps its GPU, no kit is '
              'armed, and the reason names the material',
              engaged and kit is None and 'inside the view' in str(why)
              and "'Sign'" in str(why), f'engaged={engaged} {str(why)[:140]}')
        check('... before anything was sent to the driver',
              dev.mesh['draws'] == [] and dev.mesh['batches'] == 0)
        if kit is not None:
            kit.release()


def test_s2_the_order_texture_lives_to_the_frames_readback():
    """Painter's algorithm uploads a polygon-order texture per frame.
    It was held by a local of the geometry pass alone, so its last
    reference died when that pass returned -- QUEUED, on a recording
    backend -- and before the frame's only readback."""
    import gc
    import weakref
    st = _settings(depth_sort='PAINTERS', painters_key='NEAREST')
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check("a Painter's frame arms",
                     kit is not None and kit.raster['painters'] is not None,
                     str(why)):
            return
        real = (device.upload, device.draw_mesh, device.draw_many)
        log, tags, held = [], {}, []
        # (second review) a number that never repeats: this was
        # len(tags), and a texture born at a dead one's address took the
        # dead one's number -- the check below then failed at random
        # (5 of 60 runs) for no reason in the code it tests
        number = itertools.count()

        def upload(img):
            tex = real[0](img)
            tag = next(number)
            tags[id(tex)] = tag
            weakref.finalize(tex, lambda t=tag: log.append(('died', t)))
            if held and held[0] is True:
                held.append((tag, tex))
            return tex

        def draw_mesh(shader, batch, uni, samplers, target, state=None):
            log.append(('mesh', tuple(tags.get(id(v))
                                      for v in samplers.values())))
            return real[1](shader, batch, uni, samplers, target, state)

        def draw_many(draws, read=None, read_region=None):
            if held and held[0] is True:
                raise RuntimeError('the driver lost the frame')
            got = real[2](draws, read=read, read_region=read_region)
            log.append(('read',))
            return got

        device.upload, device.draw_mesh, device.draw_many = (
            upload, draw_mesh, draw_many)
        gc.disable()          # reference counts alone, as on the main thread
        try:
            ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
            order = next((e[1][0] for e in log if e[0] == 'mesh' and e[1]),
                         None)
            check('the geometry pass samples a texture uploaded for this '
                  'frame', ok and order is not None, str(info)[:160])
            first_read = log.index(('read',)) if ('read',) in log else -1
            died = log.index(('died', order)) if ('died', order) in log \
                else -1
            check("it outlives the frame's readback",
                  first_read >= 0 and died > first_read,
                  f'died at {died}, the read returned at {first_read}')
            # a frame that stops after its mesh pass was queued makes no
            # readback at all: what that pass samples is buried, not freed
            held.append(True)
            del log[:]
            grave = len(device._SCREEN_GRAVE)
            read0 = len(device._GRAVEYARD)
            ok, info = kit.draw(_cam_copy(sc, CAM_C), out)
            sampled = next((e[1][0] for e in log if e[0] == 'mesh'
                            and e[1]), None)
            mine = [tex for tag, tex in held[1:] if tag == sampled]
            buried = [o for _t, o in device._SCREEN_GRAVE[grave:]]
            check('a frame that fails after its mesh pass parks the '
                  'texture that pass sampled on the screen clock',
                  not ok and len(mine) == 1
                  and any(mine[0] is b for b in buried)
                  and len(device._GRAVEYARD) == read0
                  and ('died', sampled) not in log,
                  f'{len(mine)} sampled, {len(buried)} parked')
            del device._SCREEN_GRAVE[grave:]
        finally:
            gc.enable()
            device.upload, device.draw_mesh, device.draw_many = real
        kit.release()


def _plates(st, hidden):
    """The demo scene with two faces of the box wearing Alpha Clip
    materials of their own, one of them absent (a constant alpha under
    the threshold). WHICH triangles are drawn differs between the two
    states; their count and every 17th of them do not."""
    sc = _scene(st)
    box = sc.materials[2]

    def mk(name, idx, col, gone):
        return dataclasses.replace(
            box, name=name, index=idx, diffuse=col, alpha_mode='CLIP',
            alpha_clip=0.5, opacity=0.0 if gone else 1.0)
    sc.materials = list(sc.materials) + [
        mk('Plate A', 3, (0.95, 0.85, 0.10), hidden == 'A'),
        mk('Plate B', 4, (0.10, 0.90, 0.20), hidden == 'B')]
    mi = np.array(sc.mesh.mat_index).copy()
    mi[[774, 775]] = 3
    mi[[780, 781]] = 4
    sc.mesh.mat_index = mi
    return sc


def test_s3_the_batch_and_the_gbuffer_cache_know_which_triangles():
    """Two cache keys described the drawn triangles by their count and a
    strided sum: the kit's triangle batch (new in 1.93.0) and the CPU
    road's G-buffer cache (older). An edit that hides one small piece
    and shows another kept both keys."""
    st = _settings()
    sc1, sc2 = _plates(st, 'A'), _plates(st, 'B')
    o1, _s1 = R._split_by_alpha(sc1, sc1.mesh, st.copy())
    o2, _s2 = R._split_by_alpha(sc2, sc2.mesh, st.copy())

    def old(o):
        return int(o.size), int(o[::17].astype(np.int64).sum())

    if not check('two states: the same count, the same strided sum, other '
                 'triangles', old(o1) == old(o2)
                 and not np.array_equal(o1, o2), f'{old(o1)} {old(o2)}'):
        return
    with fakedevice.installed():
        kit1, why1, _out1, _r1 = _armed(sc1, st)
        kit2, why2, out2, _r2 = _armed(sc2, st)
        if check('each state arms', kit1 is not None and kit2 is not None,
                 f'{why1} / {why2}'):
            check('the second state is given a batch of its own',
                  kit2.progs['ids'][1] is not kit1.progs['ids'][1])
            ok, info = kit2.draw(_cam_copy(sc2, CAM_B), out2)
            got = np.array(device.read_target(out2)) if ok else None
            std, _rec, _f = _frame(sc2, st, CAM_B)
            share = RTM._differ_share(got[:, :, :3], std[:, :, :3]) \
                if ok else 1.0
            check("... and its motion frame is the standard road's there",
                  ok and share == 0.0, f'{share * 100:.2f}% of pixels differ')
        for k in (kit1, kit2):
            if k is not None:
                k.release()
    # the CPU road: one camera, state 1 then state 2
    stc = _settings()
    stc.render_device = 'CPU'

    def frame(sc):
        sc.camera.matrix_world = look_at_matrix(CAM_A, AIM)
        return np.array(R.render(sc, stc.copy()))

    R._GBUF_CACHE.clear()
    cold = frame(_plates(stc, 'B'))
    R._GBUF_CACHE.clear()
    one = frame(_plates(stc, 'A'))
    two = frame(_plates(stc, 'B'))
    R._GBUF_CACHE.clear()
    check('Device: CPU, a still camera: the second state is not served the '
          "first one's G-buffer", np.array_equal(two, cold)
          and not np.array_equal(two, one),
          f'{int((np.abs(two - cold).max(axis=2) > 0.03).sum())} pixels '
          'from a cold frame')
    # ... and the punch-through pass's memo described ITS triangles the
    # same way (their count and a strided sum, every 257th)
    a = np.arange(0, 600, dtype=np.int32)
    b = a.copy()
    b[1], b[2] = 7000, 7001           # between the stride's samples
    check('two punch-through sets of one size that share the strided sum '
          'are two fingerprints',
          int(a[::257].astype(np.int64).sum())
          == int(b[::257].astype(np.int64).sum())
          and R._clip_fingerprint(sc1, a, {})
          != R._clip_fingerprint(sc1, b, {}))


def test_s4_a_busy_main_thread_is_nobodys_verdict():
    """Every device door crosses to the main thread and gives up after a
    wait (a save, an undo, a modal operator held it). During arming that
    was caught as an ordinary failure and REMEMBERED: for the frame
    structure, or -- at the batch door -- for the whole session."""
    def timeout(what):
        return marshal.MarshalTimeout(
            f'{what}: the main thread did not pick the GPU burst up in time')

    for label, nth in (('the trial of the orientation', 1),
                       ('the replay of the trial', 2)):
        st = _settings()
        sc = _scene(st)
        with fakedevice.installed():
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            out = device.Target(W, H)
            real_main = device._main
            calls = [0]

            def busy(what, fn, _n=nth, _c=calls, _real=real_main):
                if what == 'a real-time frame':
                    _c[0] += 1
                    if _c[0] == _n:
                        raise timeout(what)
                return _real(what, fn)

            device._main = busy
            try:
                kit, why = RTM.arm(rec, facts[0], facts[1], out)
            finally:
                device._main = real_main
            sess = RTM._session()
            check(f'{label} is not picked up: no kit, and the reason says '
                  'the main thread was busy',
                  kit is None and calls[0] >= nth and 'MarshalTimeout'
                  in str(why), str(why)[:140])
            check(f'{label}: nothing is remembered',
                  not sess['refused'] and sess['dead'] is None
                  and sess['misses'] == 0 and RTM.enabled(st))
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            check(f'{label}: the next refine arms', kit is not None, str(why))
            if kit is not None:
                kit.release()
    # the batch door: this one ended the road for the session
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        real_batch = device.mesh_batch

        def busy_batch(*a, **k):
            raise timeout('a mesh batch')

        device.mesh_batch = busy_batch
        try:
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            device.mesh_batch = real_batch
        check('the batch door is not picked up: no kit, the road stays open',
              kit is None and 'busy' in str(why)
              and RTM._session()['dead'] is None and RTM.enabled(st),
              str(why)[:140])
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('... and the next refine arms', kit is not None, str(why))
        if kit is None:
            return
        # the audit: nothing was compared, so nothing is concluded
        ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
        _ref, rec2, facts2 = _frame(sc, st, CAM_B, record=True)
        real_main = device._main

        def busy_main(what, fn, _real=real_main):
            if what == 'a real-time frame':
                raise timeout(what)
            return _real(what, fn)

        device._main = busy_main
        try:
            got, why = RTM.arm(rec2, facts2[0], facts2[1], out, prior=kit)
        finally:
            device._main = real_main
        sess = RTM._session()
        check('an audit that is not picked up concludes nothing: the kit '
              'stays, and the audit is still owed',
              ok and got is kit and kit.dead is None
              and kit.audits_left == RTM.AUDITS and not sess['refused']
              and kit.sig in sess['trusted'], str(why)[:140])
        kit.release()
    # R255 (second review): two more places a crossing can go unanswered,
    # which no row above reached. A TARGET door, after earlier targets
    # were made: the half-built kit gives them back by the road
    # everything of a kit goes, never to whichever thread's collector
    st = _settings(crt=True, crt_scanlines=0.5)   # a post chain: targets
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        real_target = device.Target
        made = []

        def target(w, h, *a, **k):
            if len(made) == 2:
                raise timeout('an offscreen target')
            made.append(real_target(w, h, *a, **k))
            return made[-1]

        device.Target = target
        try:
            kit, why = RTM.build(rec, facts[0], facts[1])
        finally:
            device.Target = real_target
        check('a target door is not picked up after two were made: no kit, '
              'the main thread named', kit is None and 'busy' in str(why),
              str(why)[:140])
        check('... and both targets were handed back',
              len(made) == 2 and all(t.freed for t in made),
              f'{sum(1 for t in made if t.freed)} of {len(made)}')
    # ... and the trial's SECOND measure. A first replay over the step
    # budget is measured again warm; when that crossing is not answered,
    # the cold measure alone must not become a verdict on the scene's size
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        out = device.Target(W, H)
        real_main = device._main
        calls = [0]

        def third(what, fn, _c=calls, _real=real_main):
            if what == 'a real-time frame':
                _c[0] += 1
                if _c[0] == 3:
                    raise timeout(what)
            return _real(what, fn)

        device._main = third
        budget = RTM.STEP_BUDGET_MS
        RTM.STEP_BUDGET_MS = -1.0          # the first replay is "over"
        try:
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            RTM.STEP_BUDGET_MS = budget
            device._main = real_main
        sess = RTM._session()
        check('the second measure of the trial is not picked up: no kit, '
              'and no verdict on the scene\'s size',
              kit is None and calls[0] == 3 and not sess['heavy']
              and not sess['refused'] and sess['dead'] is None,
              f'{calls[0]} crossings, heavy {list(sess["heavy"].values())}')
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('... and the next refine arms', kit is not None, str(why))
        if kit is not None:
            kit.release()


def test_s5_back_on_the_parked_view_the_screen_is_its_refine():
    """The view comes back to exactly where its refine is parked (a
    numpad view toggled away and back, an orbit undone) while the last
    picture drawn was a hardware frame of another view. Nothing starts
    -- the parked frame is this view's -- and the screen kept the OTHER
    view's picture, at rest, until something else changed."""
    fake_gpu = NS(types=NS(Buffer=lambda kind, n, data: ('buf', n),
                           GPUTexture=lambda size, format, data: NS(
                               size=size, free=lambda: None)))

    def hardware(vp):
        tex = vp.texture(fake_gpu)
        return tex is vp._rt_tex and tex is not None

    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        if not check('armed', vp._rt_kit is not None):
            return
        refine = vp.frame
        _move(vp, eng, sc, CAM_B)
        ok = vp._rt_step(vp.slices.pop())
        check('a move away is drawn by the hardware', ok and hardware(vp))
        r = _move(vp, eng, sc, CAM_A)
        check('back where the refine is parked: nothing starts',
              r is False and not vp.slices and not vp.busy
              and vp.frame is refine)
        check('... and the screen is given that refine, not the other view',
              not hardware(vp) and vp.texture(fake_gpu) is vp._tex)
        # ... and to the other view again, inside the motion window: its
        # hardware frame is still in the target, and is the picture
        r = _move(vp, eng, sc, CAM_B)
        check('the other view again, while moving: its own hardware frame, '
              'and no new slice', r is False and not vp.slices
              and hardware(vp))
        _move(vp, eng, sc, CAM_A)
        now[0] += 1.0
        check('at rest on the parked view it stays the refine, and still '
              'nothing starts', vp.kick(eng) is False and not vp.busy
              and not hardware(vp))
        # a worker busy with another view's refine: kick() is not asked,
        # and the screen is still this view's
        with vp.lock:
            vp.busy = True
        _move(vp, eng, sc, CAM_B)
        _move(vp, eng, sc, CAM_A)
        check('while a worker is busy elsewhere the screen is still the '
              "wanted view's parked refine", not hardware(vp))
        with vp.lock:
            vp.busy = False
        # a parked DRAFT of the wanted view: it beats a hardware frame of
        # another view, and gives way to one of this very view (the same
        # view at the full size)
        key_a = vp.wanted[0]
        with vp.lock:
            vp.done_key = (key_a, vp.version, True)
            vp._rt_show, vp._rt_key = True, ('elsewhere', vp.version)
        check('a parked draft of this view beats a hardware frame of '
              'another', not hardware(vp))
        with vp.lock:
            vp._rt_key = (key_a, vp.version)
        check('... and gives way to a hardware frame of this very view',
              hardware(vp))
        # a frame parked before an edit is still this view's picture
        with vp.lock:
            vp.done_key = (key_a, vp.version - 1, False)
            vp._rt_key = ('elsewhere', vp.version)
        check("a frame from before an edit still beats another view's "
              'hardware frame', not hardware(vp))
        with vp.lock:
            vp._rt_show = False
        _wait(vp)


def test_s6_a_move_does_not_make_the_next_refine_a_first_frame():
    """After a hardware frame the black guard has no neighbour to compare
    the next refine with. Forgetting the previous measure altogether made
    that refine a 'very first GPU frame': a view that is rightly black
    was shaded twice, on the GPU and again on the CPU, at every rest."""
    import contextlib
    import io

    def vcam(sc, aim):
        c = copy.copy(sc.camera)
        c.matrix_world = look_at_matrix(CAM_A, aim)
        view, proj, _v, _e = R.camera_matrices(c, W, H)
        return Camera(matrix_world=np.linalg.inv(view).astype(np.float32),
                      projection=proj.astype(np.float32), type='PERSP')

    with fakedevice.installed():
        st = _settings()
        sc = _scene(st)
        sc.world.color = (0.0, 0.0, 0.0)
        sc.world.sky_blend = False
        sc.world.horizon = sc.world.zenith = (0.0, 0.0, 0.0)
        now = [100.0]
        vp = _VP(clock=lambda: now[0])
        eng = _Eng()
        vp.set_scene(sc, st)
        vp.want(_vcam(sc, CAM_A), W, H)
        vp.kick(eng)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        if not check('a black world, the view on the objects: armed',
                     vp._rt_kit is not None, str(RTM.LAST)):
            return
        said = io.StringIO()
        hits = []
        for aim in ((30.0, -40.0, 60.0), (-30.0, -40.0, 60.0)):
            g0 = vp.guard_count
            with contextlib.redirect_stdout(said):
                vp.want(vcam(sc, aim), W, H)
                vp.kick(eng)
                drew = bool(vp.slices) and vp._rt_step(vp.slices.pop())
                now[0] += 1.0
                vp.kick(eng)
                _wait(vp)
            blk = float((np.asarray(vp.frame)[..., :3].max(axis=2)
                         <= 1.0 / 255.0).mean())
            hits.append((drew, blk, vp.guard_count - g0, vp.last_engaged))
        check('the view turns to the empty backdrop, drawn by the hardware, '
              'and rests on a black frame',
              all(d and b >= 0.97 for d, b, _g, _e in hits), str(hits))
        check('the refine there is shaded once, on the GPU, and raises no '
              'alarm', all(g == 0 and e == 'GPU' for _d, _b, g, e in hits)
              and 're-shaded' not in said.getvalue(), str(hits))
        check('... and the kit is still the one that was armed (an empty '
              'view refuses nothing)', vp._rt_kit is not None)
        _wait(vp)


def _hair_object():
    """Hair curves as Blender hands them over: a 5 x 5 lawn of upright
    three-point strands."""
    class _Data:
        def __init__(self, arr, field):
            self.arr, self.field = np.asarray(arr, np.float32), field

        def __len__(self):
            return len(self.arr)

        def foreach_get(self, name, out):
            out[:] = self.arr.reshape(-1)

    class _Offsets:
        def __init__(self, offs):
            self.offs = np.asarray(offs, np.int32)

        def foreach_get(self, name, out):
            out[:] = self.offs

    pts, offs = [], [0]
    for i in range(5):
        for j in range(5):
            x, y = (i - 2) * 0.3, (j - 2) * 0.3
            pts += [(x, y, 0.0), (x, y, 0.5), (x, y, 1.0)]
            offs.append(len(pts))
    pts = np.asarray(pts, np.float32)
    attrs = {'position': NS(data=_Data(pts, 'vector')),
             'radius': NS(data=_Data(np.full(len(pts), 0.08, np.float32),
                                     'value'))}
    data = NS(attributes=NS(get=attrs.get), curves=[None] * (len(offs) - 1),
              curve_offset_data=_Offsets(offs))
    return NS(name='Hair', type='CURVES', data=data, color=(1, 1, 1, 1),
              pass_index=0, visible_camera=True, visible_shadow=True,
              is_holdout=False, matrix_world=np.eye(4, dtype=np.float32),
              material_slots=[], particle_systems=None, session_uid=77,
              halcyon=None)


def _camera_object(pos):
    data = NS(lens=35.0, sensor_width=36.0, sensor_height=24.0,
              sensor_fit='AUTO', type='PERSP', clip_start=0.1,
              clip_end=200.0, ortho_scale=6.0, shift_x=0.0, shift_y=0.0,
              dof=NS(use_dof=False, focus_distance=8.0, focus_object=None,
                     aperture_fstop=2.8))
    return NS(name='Camera', type='CAMERA', data=data, session_uid=5,
              matrix_world=np.asarray(look_at_matrix(pos, (0.0, 0.0, 0.5)),
                                      np.float32), halcyon=None)


def test_s7_hair_keeps_a_camera_move_an_export():
    """Every strand is exported as a ribbon TURNED TO THE SCENE CAMERA,
    so a scene with hair does not export the same whichever way its
    camera points. The flag looked at materials only: under Lock Camera
    to View the ribbons kept facing where the camera had been."""
    from . import test_r254_viewport as V
    props, EN, EX, _compat, PVm = V._mods()
    cam_ob = _camera_object((0.0, -3.2, 0.8))
    objs = [V._mesh_object('A', 21), _hair_object(), V._lamp_object()]
    space = NS(hidden=set())

    def dg(updates=()):
        d = V._depsgraph(props, objs, list(updates), space=space)
        d.scene.camera = cam_ob
        return d

    vp = PVm.Viewport()
    V._view_update(EN, vp, dg(), space)
    if not check('a scene with hair exports, and says it holds a camera',
                 vp.scene is not None
                 and getattr(vp.scene, 'camera_bound', None) is True):
        return
    v0, verts0 = vp.version, np.array(vp.scene.mesh.verts)
    calls = []
    real = EX.export_scene

    def counting(*a_, **k_):
        calls.append(1)
        return real(*a_, **k_)

    EX.export_scene = counting
    try:
        cam_ob.matrix_world = np.asarray(
            look_at_matrix((3.2, 0.0, 0.8), (0.0, 0.0, 0.5)), np.float32)
        move = [V._Up(V._id('Object', type='CAMERA'), xform=True),
                V._Up(V._id('Scene'))]
        V._view_update(EN, vp, dg(move), space)
        check('a quarter turn of the camera exports again', calls == [1]
              and vp.version == v0 + 1, f'{len(calls)} exports')
        verts1 = np.array(vp.scene.mesh.verts)
        check('... because the ribbons turned with it',
              verts1.shape == verts0.shape
              and float(np.abs(verts1 - verts0).max()) > 0.01,
              f'{float(np.abs(verts1 - verts0).max()):.4f} scene units')
        # the ACTIVE camera switched (a marker cut, Scene.camera
        # reassigned): a bare Scene update, which no version of the
        # classifier counts -- the export itself says what eye it was
        # built for
        del calls[:]
        V._view_update(EN, vp, dg([V._Up(V._id('Scene'))]), space)
        check('a bare Scene update with the same camera exports nothing',
              calls == [])
        cam_ob = _camera_object((0.0, 3.2, 0.8))
        V._view_update(EN, vp, dg([V._Up(V._id('Scene'))]), space)
        verts2 = np.array(vp.scene.mesh.verts)
        check('the scene switched to another camera exports again, and '
              'the ribbons face the new one', calls == [1]
              and float(np.abs(verts2 - verts1).max()) > 0.01,
              f'{len(calls)} exports')
    finally:
        EX.export_scene = real
    # without hair the flag is as it was (test_m1 holds the rest)
    vp2 = PVm.Viewport()
    objs = [objs[0], objs[2]]
    V._view_update(EN, vp2, dg(), space)
    check('the same scene without the hair is camera-free',
          vp2.scene is not None
          and getattr(vp2.scene, 'camera_bound', None) is False)


def test_s8_a_frame_step_moves_the_parked_clock():
    """The frame number and the scene time are written at export, and an
    update that exports nothing left them where they were: a fly-through
    (the camera keyframed, nothing else -- no export since 1.93.0) played
    and rested on the clock of its first frame. So did a frame step in a
    scene with no keyframe at all, before this round."""
    from . import test_r254_viewport as V
    props, EN, EX, _compat, PVm = V._mods()
    cam_ob = V._id('Object', type='CAMERA')
    objs = [V._mesh_object('A', 21), V._lamp_object()]
    space = NS(hidden=set())
    vp = PVm.Viewport()
    V._view_update(EN, vp, V._depsgraph(props, objs, space=space, frame=1),
                   space)
    if not check('the first view_update exports frame 1',
                 vp.scene is not None and vp.scene.frame == 1):
        return
    v0, sc0 = vp.version, vp.scene
    calls = []
    real = EX.export_scene

    def counting(*a_, **k_):
        calls.append(1)
        return real(*a_, **k_)

    EX.export_scene = counting
    try:
        camera_step = [V._Up(cam_ob, xform=True), V._Up(V._id('Scene'))]
        d13 = V._depsgraph(props, objs, camera_step, space=space, frame=13)
        V._view_update(EN, vp, d13, space)
        check('a frame step carried by the camera alone: no export, the '
              'clock moves, the meshes are shared',
              calls == [] and vp.scene is not sc0 and vp.scene.frame == 13
              and vp.scene.time == EX.scene_time(d13.scene)
              and vp.scene.mesh is sc0.mesh
              and vp.scene.materials is sc0.materials,
              f'{len(calls)} exports, frame {vp.scene.frame}')
        check('... under a new scene version (a real-time kit recorded at '
              'the old time is retired)', vp.version == v0 + 1)
        sc13 = vp.scene
        V._view_update(EN, vp, V._depsgraph(props, objs, camera_step,
                                            space=space, frame=13), space)
        check('the same frame, the camera orbiting: nothing at all',
              calls == [] and vp.scene is sc13 and vp.version == v0 + 1)
        V._view_update(EN, vp, V._depsgraph(props, objs,
                                            [V._Up(V._id('Scene'))],
                                            space=space, frame=14), space)
        check('a frame step with no keyframe at all moves it too',
              calls == [] and vp.scene.frame == 14 and vp.version == v0 + 2)
        # what Blender lists for a keyframed datablock on a frame step
        # (R254 measured [Action, Object, PointLight] for a lamp): the
        # Action carries no flag at all
        V._view_update(EN, vp, V._depsgraph(props, objs, [
            V._Up(V._id('Action')), V._Up(cam_ob, xform=True)],
            space=space, frame=15), space)
        check("... and so does one carried by the camera's Action",
              calls == [] and vp.scene.frame == 15 and vp.version == v0 + 3)
        # (second review) the clock is frame, rate and time -- every step
        # above moves the frame NUMBER, so a comparison of that alone
        # passed, and left a subframe or a changed frame rate stale
        t15 = vp.scene.time
        d = V._depsgraph(props, objs, [V._Up(V._id('Scene'))], space=space,
                         frame=15)
        d.scene.frame_subframe = 0.5
        V._view_update(EN, vp, d, space)
        check('a subframe at the same frame number moves it',
              calls == [] and vp.version == v0 + 4
              and vp.scene.time == EX.scene_time(d.scene)
              and vp.scene.time != t15,
              f'{vp.scene.time} against {EX.scene_time(d.scene)}')
        t155 = vp.scene.time
        d = V._depsgraph(props, objs, [V._Up(V._id('Scene'))], space=space,
                         frame=15)
        d.scene.frame_subframe = 0.5
        d.scene.render.fps = max(int(d.scene.render.fps) * 2, 2)
        V._view_update(EN, vp, d, space)
        check('... and so does another frame rate',
              calls == [] and vp.version == v0 + 5
              and vp.scene.time == EX.scene_time(d.scene)
              and vp.scene.time != t155,
              f'{vp.scene.time} against {EX.scene_time(d.scene)}')
    finally:
        EX.export_scene = real
    same = V._depsgraph(props, objs, space=space, frame=15)
    same.scene.frame_subframe = 0.5
    same.scene.render.fps = d.scene.render.fps
    check('the clock is asked the way export_scene asks it',
          EX.export_clock_into(vp.scene, same) is None
          and EX.export_clock_into(vp.scene, V._depsgraph(
              props, objs, space=space, frame=16)).frame == 16)


def test_s9_an_orthographic_view_keeps_what_lies_past_its_far_plane():
    """The fragment stage wrote the ndc depth HALVED, which stays under
    the cleared 1.0 up to ndc z = 3. A perspective view never gets
    there; an orthographic one does at twice its far distance, and the
    surface was then written AT the cleared depth and lost. The scale is
    the frame's own now, and the suite's stand-in loses what the
    hardware would lose."""
    st = _settings()
    bits = int(st.depth_precision)
    src = _fragment_as_a_program()

    def ortho(clip_end):
        sc = _scene(st)
        sc.camera.type = 'ORTHO'
        sc.camera.ortho_scale = 9.0
        sc.camera.clip_end = clip_end
        sc.camera.matrix_world = look_at_matrix(CAM_A, AIM)
        return sc

    sc = _scene(st)
    sc.camera.matrix_world = look_at_matrix(CAM_A, AIM)
    _v, _p, vp, _e = R.view_setup(sc, st, W, H)
    check('a perspective view: a half, as it always was',
          RTM.depth_scale(RTM._mesh_box(sc.mesh), vp) == 0.5
          and RTM.depth_scale(None, vp) == 0.5)
    lost_any = 0
    for far in (200.0, 6.0, 4.5, 3.0):
        sc = ortho(far)
        _v, _p, vp, _e = R.view_setup(sc, st, W, H)
        gb = raster.GBuffer(W, H)
        raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H,
                         depth_bits=bits, gbuf=gb)
        zn = gb.zndc[gb.tri >= 0].astype(np.float32)
        n = int(zn.shape[0])
        zs = RTM.depth_scale(RTM._mesh_box(sc.mesh), vp)
        uni = {'hal_zw': np.stack([zn, np.ones_like(zn)], 1),
               'hal_b': np.tile(np.float32([0.3, 0.3, 0.4]), (n, 1)),
               'hal_tid': np.zeros(n, np.float32),
               'hal_zq': RTM.zq_steps(bits)}
        got = _run(src, dict(uni, hal_zs=zs), n)[:, 0]
        half = _run(src, dict(uni, hal_zs=0.5), n)[:, 0]
        lost = int((half >= 1.0).sum())
        lost_any += lost
        check(f'Clip End {far:g}: every pixel the CPU covers is written '
              'under the cleared depth',
              n > 500 and bool((got < 1.0).all()) and 0.0 < zs <= 0.5
              and float(np.frexp(zs)[0]) == 0.5,
              f'scale {zs:g}, ndc z to {float(zn.max()):.2f}; a fixed half '
              f'loses {lost} of {n}')
        check(f"Clip End {far:g}: ... on the CPU's own steps, in its order "
              'and with its ties',
              np.array_equal(got, _depth_written(zn, bits, zs))
              and np.array_equal(
                  np.unique(got, return_inverse=True)[1],
                  np.unique(_depth_written(zn, bits, 1.0, clamp=False),
                            return_inverse=True)[1]))
    check('the views above do hold surfaces a fixed half would have lost',
          lost_any > 0, f'{lost_any} pixels')
    # R255 (second review): the stage ROUNDS to the z-buffer's steps
    # before it scales, and half a step is 0.033 of the depth at 4 bits.
    # The ceiling alone (0.1 %) left the farthest pixels of a 4-bit
    # orthographic frame at exactly the cleared depth
    far_box = np.float64([[x, y, z, 1.0] for x in (-1, 1) for y in (-1, 1)
                          for z in (0.0, 2.98)])
    eye4 = np.eye(4)
    check('the scale leaves room for the half step the rounding adds',
          RTM.depth_scale(far_box, eye4) == 0.5
          and RTM.depth_scale(far_box, eye4, RTM.zq_steps(24)) == 0.5
          and RTM.depth_scale(far_box, eye4, RTM.zq_steps(4)) == 0.25,
          f'{RTM.depth_scale(far_box, eye4, RTM.zq_steps(4))}')
    st4 = _settings(depth_precision=4)
    lost4 = 0
    for far in (8.94, 8.96, 8.98, 9.0, 9.02):
        sc = _scene(st4)
        sc.camera.type = 'ORTHO'
        sc.camera.ortho_scale = 14.0
        sc.camera.clip_end = far
        sc.camera.matrix_world = look_at_matrix((7.0, -7.0, 3.0),
                                                (0.0, 0.0, 0.0))
        _v, _p, vp, _e = R.view_setup(sc, st4, W, H)
        gb = raster.GBuffer(W, H)
        raster.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H,
                         depth_bits=4, gbuf=gb)
        zn = gb.zndc[gb.tri >= 0].astype(np.float32)
        n = int(zn.shape[0])
        box = RTM._mesh_box(sc.mesh)
        uni = {'hal_zw': np.stack([zn, np.ones_like(zn)], 1),
               'hal_b': np.tile(np.float32([0.3, 0.3, 0.4]), (n, 1)),
               'hal_tid': np.zeros(n, np.float32),
               'hal_zq': RTM.zq_steps(4)}
        new = _run(src, dict(uni, hal_zs=RTM.depth_scale(
            box, vp, RTM.zq_steps(4))), n)[:, 0]
        old = _run(src, dict(uni, hal_zs=RTM.depth_scale(box, vp)), n)[:, 0]
        lost4 += int((old >= 1.0).sum())
        check(f'a 4-bit z-buffer, Clip End {far:g}: nothing the CPU covers '
              'is written at the cleared depth',
              n > 300 and bool((new < 1.0).all()),
              f'{int((new >= 1.0).sum())} of {n}')
    check('... where the ceiling alone left some there', lost4 > 0,
          f'{lost4} pixels over the five views')
    # ---- through the kit, on the stand-in that now loses what the
    # hardware would
    sc = ortho(4.5)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if check('an orthographic view with a short Clip End arms',
                 kit is not None, str(why)):
            ok, info = kit.draw(_cam_copy(sc, CAM_B), out)
            got = np.array(device.read_target(out)) if ok else None
            std, _rec, _f = _frame(sc, st, CAM_B)
            share = RTM._differ_share(got[:, :, :3], std[:, :, :3]) \
                if ok else 1.0
            check("... and its motion frame is the standard road's",
                  ok and share == 0.0, f'{share * 100:.2f}% of pixels differ')
            # (second review) the scale is asked PER FRAME. Both cameras
            # above need the same one, so a scale kept from arming passed;
            # from three times the distance it lost every covered pixel
            back = tuple(float(v) for v in np.float64(AIM) + 3.0 * (
                np.float64(CAM_A) - np.float64(AIM)))
            ok, info = kit.draw(_cam_copy(sc, back), out)
            got = np.array(device.read_target(out)) if ok else None
            std, _rec, _f = _frame(sc, st, back)
            share = RTM._differ_share(got[:, :, :3], std[:, :, :3]) \
                if ok else 1.0
            scales = []
            keep_cam = sc.camera
            for pos in (CAM_B, back):
                sc.camera = _cam_copy(sc, pos)
                _v, _p, vp_x, _e = R.view_setup(sc, st, W, H)
                scales.append(RTM.depth_scale(kit.box, vp_x))
            sc.camera = keep_cam
            check('... and from three times the distance too, where the '
                  'frame needs another scale',
                  ok and share == 0.0 and scales[1] < scales[0],
                  f'{share * 100:.2f}% of pixels differ, scales {scales}')
            kit.release()
    real = RTM.depth_scale
    RTM.depth_scale = lambda box, vp, steps=0.0: 0.5
    try:
        with fakedevice.installed():
            kit, why, out, _ref = _armed(sc, st)
            check('the stand-in sees the hole a fixed half leaves: the '
                  'trial refuses', kit is None
                  and 'G-buffer differs' in str(why), str(why)[:140])
            if kit is not None:
                kit.release()
    finally:
        RTM.depth_scale = real


def test_s10_a_hidden_pass_the_driver_refuses_leaves_the_frame_its_gpu():
    """A recorded refine draws the pass of every planned material, on
    screen or not. One such pass the driver will not compile refused the
    whole frame, so every refine at rest of that scene went to the CPU
    -- where the same view, unrecorded, keeps its GPU."""
    from ..gpu import shade as GS
    eye, aim = (-1.3, -4.2, 1.6), (-1.3, 0.2, 1.0)    # the floor and the ball
    st = _settings(transparency='NONE')
    sc = _scene(st)
    sc.camera.lens = 70.0
    GS._PLAN_CACHE.clear()
    GS._HIDDEN_REFUSED.clear()
    try:
        with fakedevice.installed():
            _o, rec0, _f0 = _frame(sc, st, eye, record=True, aim=aim)
            srcs = {int(p[0]): p[2] for p in rec0.meta['shade']['passes']}
            if not check('the Box is out of this view, and a recorded '
                         'refine carries its pass all the same', 2 in srcs):
                return
            real = device.compile_dynamic

            def compile_dynamic(name, fragment, spec):
                if fragment == srcs[2]:
                    return None, (f'{name}: 0(212) : error C1503: undefined '
                                  'variable')
                return real(name, fragment, spec)

            device.compile_dynamic = compile_dynamic
            try:
                plain, _r, _f1 = _frame(sc, st, eye, aim=aim)
                plain_gpu = bool(R.LAST_GPU_VERDICT.get('engaged'))
                got, rec, facts = _frame(sc, st, eye, record=True, aim=aim)
                rec_gpu = bool(R.LAST_GPU_VERDICT.get('engaged'))
            finally:
                device.compile_dynamic = real
            check('a driver that rejects the hidden pass: unrecorded, the '
                  'view keeps its GPU', plain_gpu)
            check('... and recorded it keeps it too', rec_gpu,
                  str(R.LAST_GPU_VERDICT.get('why'))[:140])
            check('... the same bits', np.array_equal(got, plain))
            out = device.Target(W, H)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            check('no kit is built from that record, and the reason names '
                  'the material', kit is None and 'out of view' in str(why)
                  and "'Box'" in str(why), str(why)[:170])
            check('... a verdict on nothing but this frame',
                  RTM._session()['dead'] is None
                  and not RTM._session()['refused'])
            if kit is not None:
                kit.release()
            # the plan is remembered: the next rest does not fail first
            asked = []

            def counting(name, fragment, spec):
                if fragment == srcs[2]:
                    asked.append(name)
                    return None, f'{name}: error C1503'
                return real(name, fragment, spec)

            device.compile_dynamic = counting
            try:
                again, rec2, facts2 = _frame(sc, st, eye, record=True,
                                             aim=aim)
                again_gpu = bool(R.LAST_GPU_VERDICT.get('engaged'))
            finally:
                device.compile_dynamic = real
            check('the next recorded refine of that plan does not offer '
                  'the driver the refused pass again',
                  asked == [] and again_gpu and np.array_equal(again, plain)
                  and "'Box'" in str(rec2.meta.get('hidden_refused')),
                  f'{len(asked)} compiles')
    finally:
        GS._PLAN_CACHE.clear()
        GS._HIDDEN_REFUSED.clear()


def test_s11_the_frame_record_listens_to_its_own_thread_only():
    """The doors a record wraps are fenced by the pipeline lock; what a
    frame SAYS about itself was not. core/render marks the raster facts
    of every render on every thread, and a render that holds no lock (a
    material thumbnail, a second viewport shading on the CPU while the
    driver is busy) runs exactly while a refine is being recorded: its
    mark replaced the recording viewport's."""
    with fakedevice.installed():
        rec = device.record_begin()
        try:
            device.mark('raster', {'width': W})
            tex = device.upload(np.zeros((2, 2, 4), np.float32))
            device.note(tex, 'ids', 'mine')
            seen = {}

            def other():
                seen['recording'] = device.recording()
                device.mark('raster', {'width': 1})
                device.mark('shade', 'theirs')
                device.note(tex, 'vlight', 'theirs')

            th = threading.Thread(target=other)
            th.start()
            th.join()
            check("another thread's render is not the one being recorded, "
                  'and leaves no word on the record',
                  seen.get('recording') is False
                  and rec.meta == {'raster': {'width': W}}
                  and rec.note_of(tex) == ('ids', 'mine'), str(rec.meta))
            check('the thread that opened the record is',
                  device.recording() is True)
        finally:
            device.record_end()
        check('with no record open, nobody is', device.recording() is False)
    # ---- the case: a CPU frame of another size, on another thread, while
    # a refine is on its way to the screen
    st = _settings()
    sc = _scene(st)
    other_scene = _scene(_settings())

    def cpu_frame():
        s2 = st.copy()
        s2.render_device = 'CPU'
        s2._viewport = True
        s2.resolution_x, s2.resolution_y = W // 2, H // 2
        other_scene.camera.matrix_world = look_at_matrix(CAM_C, AIM)
        R.render(other_scene, s2)

    def meanwhile():
        th = threading.Thread(target=cpu_frame)
        th.start()
        th.join()

    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True,
                                  meanwhile=meanwhile)
        ra = rec.meta.get('raster') or {}
        check("the record keeps the recording frame's own raster facts",
              (int(ra.get('width', 0)), int(ra.get('height', 0))) == (W, H),
              f"{ra.get('width')} x {ra.get('height')}")
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('... and the kit arms from them', kit is not None, str(why))
        if kit is not None:
            kit.release()


def test_s12_the_corner_light_is_the_moving_cameras_own():
    """A vertex- or face-rate material's corner light was kept for the
    kit's whole life when it came out the same at the resting camera and
    at ONE camera 0.37 rad away. Two-Sided Lighting turns a normal that
    faces away from the eye, and a highlight is zero from the dark side
    of its lobe: both are the same at two nearby eyes and another thing
    from the far side. Twenty of the twenty-five vertex- and face-rate
    presets that arm on this scene replayed the resting side's light.

    R255 (after the readings). The fix for that relit every corner for
    every frame. A material whose light reads no eye but for the flip is
    now baked once for each side of the normal and chosen per corner
    (test_t1 holds the choice to the light, byte for byte, test_t2 the
    verdict to its names). This holds the FRAME: at every camera below --
    beside, behind, above, under the floor -- a moving frame is the frame
    at rest there to the bit, whichever of the two roads each material
    took, and each corner-light texture the kit uploads is the one the
    standard road uploads at that camera."""
    def matte(sc):
        for m in sc.materials:
            m.specular_level = 0.0
            m.model = 'LAMBERT'
        for lamp in sc.lights:
            if lamp.name == 'Fill':
                lamp.position = (-3.5, 3.0, 3.0)        # behind the Box

    def phong(sc):
        box = sc.materials[2]
        box.model = 'PHONG'
        box.specular_level = 1.0
        box.glossiness = 18.0

    def combine(sc):
        for m in sc.materials:
            m.specular_level = 0.0
            m.model = 'N64_COMBINE'

    def mapped(sc):
        matte(sc)
        _t1_normal_map(sc)

    around = (('beside', (6.4, 5.2, 3.6)), ('behind', (-5.2, 6.4, 3.6)),
              ('the far side, high', (-2.21, 3.7, 5.6)),
              ('straight above', (0.3, 0.2, 9.0)),
              ('under the floor', (0.0, -0.3, -4.0)))
    # (label, prep, settings, the materials whose light is CHOSEN,
    #  whether Two-Sided Lighting turns anything)
    looks = [(f'{rate} rate, matte, Two-Sided Lighting', matte,
              dict(shading_rate=rate), {0, 1, 2})
             for rate in ('VERTEX', 'FACE')]
    looks += [(f'{rate} rate, the demo materials', lambda sc: None,
               dict(shading_rate=rate), {0})
              for rate in ('VERTEX', 'FACE')]
    looks += [
        ('VERTEX rate, a Phong box, Two-Sided Lighting off', phong,
         dict(shading_rate='VERTEX', two_sided_lighting=False), {0}),
        ('FACE rate, matte, Two-Sided Lighting off', matte,
         dict(shading_rate='FACE', two_sided_lighting=False), {0, 1, 2}),
        ('VERTEX rate, matte, under fog', matte,
         dict(shading_rate='VERTEX', fog=True), set()),
        ('VERTEX rate, the N64 combine at Specular Level 0', combine,
         dict(shading_rate='VERTEX'), {0, 1, 2}),
        ('VERTEX rate, matte, a normal map on the Ball', mapped,
         dict(shading_rate='VERTEX'), {0, 1, 2}),
    ]
    for label, prep, kw, chosen in looks:
        st = _settings(**kw)
        sc = _scene(st)
        prep(sc)
        with fakedevice.installed(), _corner_spies() as spy:
            kit, why, out, _ref = _armed(sc, st)
            if not check(f'{label}: arms', kit is not None, str(why)):
                continue
            check(f'{label}: the corner light of '
                  + (f'{len(chosen)} of 3 materials is chosen per corner, '
                     'the rest lit again' if chosen else
                     'every material is lit again for each camera'),
                  set(kit.vsides) == chosen
                  and set(kit.vrelit) == {0, 1, 2} - chosen,
                  f'{sorted(kit.vsides)} {kit.vrelit}')
            for name, pos in around:
                spy.clear()
                ok, info = kit.draw(_cam_copy(sc, pos), out)
                got = np.array(device.read_target(out)) if ok else None
                mine = dict(spy.images)
                roads = (sorted(spy.chosen), sorted(spy.relit))
                spy.clear()
                std, _r, _f = _frame(sc, st, pos)
                theirs = dict(spy.images)
                same = ok and np.array_equal(got[:, :, :3], std[:, :, :3])
                check(f'{label}: from {name} the corners are lit as the '
                      'frame at rest lights them', same,
                      '' if same else str(info)[:120] if not ok else
                      f'{RTM._differ_share(got, std) * 100:.1f}% of pixels '
                      'differ')
                # (a frame at rest lights the materials it can SEE: from
                # under the floor, the Floor alone. The kit makes all
                # three, and each one the frame made is compared)
                check(f'{label}: from {name} every corner-light texture '
                      'the frame at rest made is the one the kit made, '
                      'byte for byte -- chosen or relit',
                      ok and sorted(mine) == [0, 1, 2] and len(theirs) > 0
                      and all(_same_bytes(mine[m], theirs[m])
                              for m in theirs)
                      and roads == (sorted(chosen),
                                    sorted({0, 1, 2} - chosen)),
                      f'{roads} against {sorted(theirs)}')
            kit.release()


def test_t4_the_bake_is_used_under_the_verdict_and_nowhere_else():
    """The frame-level statement of what the verdict is for: silenced, the
    kit bakes a highlight and replays the resting side's light from the
    far side -- the defect the first reading found, back again."""
    from ..gpu import shade as GS
    far = (-5.2, 6.4, 3.6)
    for rate in ('VERTEX', 'FACE'):
        st = _settings(shading_rate=rate)
        sc = _scene(st)
        with fakedevice.installed():
            std, _r, _f = _frame(sc, st, far)
        # ---- as it stands: the two highlights are lit again
        with fakedevice.installed():
            kit, why, out, _ref = _armed(sc, st)
            ok = kit is not None and kit.draw(_cam_copy(sc, far), out)[0]
            got = np.array(device.read_target(out)) if ok else None
            check(f'{rate} rate, the demo materials: from the far side the '
                  'moving frame is the frame at rest',
                  ok and np.array_equal(got[:, :, :3], std[:, :, :3])
                  and sorted(kit.vsides) == [0], str(why))
            if kit is not None:
                kit.release()
        # ---- the verdict silenced: all three are baked, and the frame
        #      from the far side is another picture
        with fakedevice.installed(), _silenced():
            kit, why, out, _ref = _armed(sc, st)
            ok = kit is not None and kit.draw(_cam_copy(sc, far), out)[0]
            got = np.array(device.read_target(out)) if ok else None
            share = RTM._differ_share(got, std) if ok else 0.0
            check(f'{rate} rate: with the verdict silenced the kit bakes '
                  'the highlights too, and the far side is drawn with the '
                  'resting side\'s light', ok and sorted(kit.vsides)
                  == [0, 1, 2] and share > 0.01,
                  f'{share * 100:.1f}% of pixels differ; {why}')
            if kit is not None:
                kit.release()
        # ---- a planner that refuses everything: the road 1.93.0 had
        real = GS._vlight_sides
        with fakedevice.installed():
            GS._vlight_sides = lambda job, spec, *_a: (None,
                                                       'nobody asked')
            try:
                kit, why, out, _ref = _armed(sc, st)
                ok = kit is not None and kit.draw(_cam_copy(sc, far),
                                                  out)[0]
                got = np.array(device.read_target(out)) if ok else None
            finally:
                GS._vlight_sides = real
            check(f'{rate} rate: a planner that refuses every material '
                  'leaves the kit the relight, and the same frame',
                  ok and not kit.vsides and sorted(kit.vrelit) == [0, 1, 2]
                  and set(kit.vrelit.values()) == {'nobody asked'}
                  and np.array_equal(got[:, :, :3], std[:, :, :3]),
                  str(why))
            if kit is not None:
                kit.release()


def test_s13_a_state_refused_whatever_the_view_is_recorded_once():
    """A recorded refine draws the pass of every planned material, on
    screen or not: the next camera may look at any of them. A frame the
    road refuses for what its scene state IS -- a transparent film here
    -- was recorded again at every rest and paid those passes each time
    for the same answer."""
    away, look = (-3.0, 0.2, 2.4), (-9.0, 0.2, -1.0)

    def rests(n, film_off_at=None, **kw):
        out = []
        with fakedevice.installed() as dev:
            st = _settings(**kw)
            sc = _scene(st)
            now = [100.0]
            vp = _VP(clock=lambda: now[0])
            eng = _Eng()
            vp.set_scene(sc, st)
            for i in range(n):
                if i == film_off_at:
                    st = st.copy()
                    st.film_transparent = False
                    vp.set_settings(st)        # a setting changed
                vp.want(_vcam(sc, (away[0] + 0.01 * i, away[1], away[2]),
                              aim=look), W, H)
                vp.kick(eng)
                _wait(vp)                      # the draft
                now[0] += 1.0
                d0 = dev.calls['draws']
                vp.kick(eng)
                _wait(vp)                      # the refine at rest
                out.append((dev.calls['draws'] - d0, vp._rt_kit is not None,
                            RTM.status(st), vp.done_key[2]))
            frame = np.array(vp.frame)
            _wait(vp)
        return out, frame

    on, f_on = rests(3, film_transparent=True)
    off, f_off = rests(3, film_transparent=True, viewport_realtime=False)
    check('the first rest is recorded: every planned pass is drawn, and '
          'the frame is refused by name',
          on[0][0] > off[0][0] and not on[0][1]
          and 'a transparent film' in on[0][2], f'{on[0]} against {off[0]}')
    check('the rests that follow are not: they draw what the switch off '
          'draws', [r[0] for r in on[1:]] == [r[0] for r in off[1:]]
          and not any(r[3] for r in on), f'{on} against {off}')
    check('... and the panel still names the reason',
          all('a transparent film' in r[2] for r in on[1:]), on[2][2])
    check('the picture is the same either way, bit for bit',
          np.array_equal(f_on, f_off))
    back, _f = rests(3, film_off_at=2, film_transparent=True)
    check('a setting changed: that refine is recorded again, and arms',
          back[1][0] == on[1][0] and not back[1][1]
          and back[2][0] > back[1][0] and back[2][1], str(back))
    # what a view can change is asked again: a view with nothing in it
    # refuses, and the next rest, on the scene, arms
    with fakedevice.installed():
        st = _settings()
        sc = _scene(st)
        now = [100.0]
        vp = _VP(clock=lambda: now[0])
        eng = _Eng()
        vp.set_scene(sc, st)
        vp.want(_vcam(sc, CAM_A, aim=(30.0, -40.0, 60.0)), W, H)
        vp.kick(eng)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check("a refusal that is about this view is no standing one",
              vp._rt_kit is None and vp._rt_stand is None
              and 'nothing in view' in RTM.status(st), RTM.status(st)[:120])
        _move(vp, eng, sc, CAM_A)
        _wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        _wait(vp)
        check('... and the next rest, on the scene, arms',
              vp._rt_kit is not None, RTM.status(st)[:120])
        _wait(vp)
    # the marked refusals are the ones that read settings and materials
    # alone
    st = _settings(film_transparent=True)
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        check('a transparent film is a standing refusal',
              kit is None and RTM.standing(why) and not RTM.standing(
                  'a material with no GPU pass is inside the view'),
              str(why))
    st = _settings(gpu_shading=False)
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        check('... and so is GPU Shading switched off',
              kit is None and RTM.standing(why)
              and 'GPU Shading is switched off' in str(why), str(why))
    # (second review) ... and the rest of them. The film was the one
    # state tried: with every other mark taken off, a PlayStation preset
    # or a scene with glass paid its hidden passes at every rest again
    # and all of this passed

    def glass(sc):
        sc.materials[1].opacity = 0.5
        sc.materials[1].alpha_mode = 'BLEND'

    for label, words, prep, kw in (
            ('Near Clip: Reject', 'Near Clip: Reject', None,
             dict(near_clip_mode='REJECT')),
            ('a see-through material', 'see-through surfaces', glass,
             dict(transparency='SORTED')),
            ('Screen Door transparency', 'Screen Door', glass,
             dict(transparency='STIPPLE')),
            ('N64 coverage', 'N64 coverage', None,
             dict(n64_coverage_aa=True, aa_mode='NONE', aa_samples=1)),
            ('fog from the backdrop', 'fog coloured from the backdrop', None,
             dict(fog=True, fog_color_source='BACKDROP')),
            ('a raised near-clip margin', 'a raised near-clip margin', None,
             dict(clip_near_epsilon=0.5))):
        st = _settings(**kw)
        sc = _scene(st)
        if prep is not None:
            prep(sc)
        with fakedevice.installed():
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            kit, why = RTM.build(rec, facts[0], facts[1])
            check(f'{label} is a standing refusal',
                  kit is None and RTM.standing(why) and words in str(why),
                  str(why)[:120])
            if kit is not None:
                kit.release()
    # ... and a rest that is not recorded SAYS the standing reason again:
    # a render region drawn and removed had left its own words in the
    # panel over a whole-region rest
    with fakedevice.installed():
        st = _settings(film_transparent=True)
        sc = _scene(st)
        now = [100.0]
        vp = _VP(clock=lambda: now[0])
        eng = _Eng()
        vp.set_scene(sc, st)
        said = []
        for pos, rect in ((CAM_A, None),
                          (CAM_B, (0.25, 0.25, 0.75, 0.75, False)),
                          (CAM_C, None)):
            vp.want(_vcam(sc, pos), W, H, rect=rect)
            vp.kick(eng)
            _wait(vp)
            now[0] += 1.0
            vp.kick(eng)
            _wait(vp)
            said.append(RTM.status(st))
        check('a region drawn and removed: the panel names the region, '
              'then the standing reason again',
              'a transparent film' in said[0] and 'a render region' in said[1]
              and 'a transparent film' in said[2], str(said)[:200])
        _wait(vp)


def test_s14_a_view_the_kit_declines_is_no_verdict_on_the_structure():
    """A kit declines a view that could show a material it has no pass
    for. That is a word about the VIEW. Met at an audit -- a rest on such
    a view after a move whose last slice could not draw -- it was filed
    as "the replay failed" and remembered for the frame structure: real
    time off for the scene until Blender restarted, also from the views
    it had armed at."""
    hidden_view = (6.5, -4.5, 3.6)
    st = _settings()
    sc = _sign_scene(st, (-4.4, -4.4, -1.2))       # under the floor
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check('armed where the hidden material is out of the view, '
                     'one box kept', kit is not None
                     and len(kit.unplanned) == 1, str(why)):
            return
        ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
        _std, rec2, facts2 = _frame(sc, st, hidden_view, record=True)
        check('a rest on a view that holds the box: hidden under the floor, '
              'the refine keeps its GPU',
              ok and bool(R.LAST_GPU_VERDICT.get('engaged'))
              and kit.audits_left > 0 and kit.frames > 0)
        # the audit alone, as it would meet this view
        got = RTM.audit(kit, rec2, out)
        check('the audit says the kit declined, and remembers nothing',
              isinstance(got, RTM._Declined) and 'inside the view' in got
              and kit.declined and not RTM._session()['refused']
              and kit.sig in RTM._session()['trusted'], str(got)[:140])
        # ... and arm(), which asks the kit's boxes before any audit
        got, why2 = RTM.arm(rec2, facts2[0], facts2[1], out, prior=kit)
        check('arm() retires the kit by the view\'s name',
              got is None and kit.dead is not None
              and 'inside the view' in str(why2) and "'Sign'" in str(why2)
              and RTM.LAST.get('status') == 'refused', str(why2)[:140])
        check('... no structure is refused, and the road stays open',
              not RTM._session()['refused']
              and RTM._session()['dead'] is None and RTM.enabled(st))
        _std, rec3, facts3 = _frame(sc, st, CAM_A, record=True)
        again, why3 = RTM.arm(rec3, facts3[0], facts3[1], out)
        check('back where it armed before, it arms again',
              again is not None, str(why3)[:140])
        if again is not None:
            again.release()


def test_s15_an_abandoned_frame_parks_what_the_sky_step_uploaded():
    """A frame that ends without its readback parks its own uploads on
    the screen clock: nothing proved the draws that sample them ran. The
    table of those uploads held the order texture, the atlases and the
    corner lights -- not what the SKY step uploads for itself each frame
    (its parameters), which died with the frame's locals."""
    import gc
    import weakref
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        kit, why, out, _ref = _armed(sc, st)
        if not check('the default look arms, with a sky step',
                     kit is not None
                     and any(s.kind == 'sky' for s in kit.steps), str(why)):
            return
        real = (device.upload, device.draw_many)
        number = itertools.count()
        made, dead, fail = [], [], [False]

        def upload(img):
            tex = real[0](img)
            tag = next(number)
            made.append((tag, tex))
            weakref.finalize(tex, lambda t=tag: dead.append(t))
            return tex

        def draw_many(draws, read=None, read_region=None):
            if fail[0]:
                raise RuntimeError('the driver lost the frame at the '
                                   'readback')
            return real[1](draws, read=read, read_region=read_region)

        device.upload, device.draw_many = upload, draw_many
        gc.disable()
        try:
            ok, _info = kit.draw(_cam_copy(sc, CAM_B), out)
            n_good = len(made)
            check('a moving frame uploads for its sky step',
                  ok and n_good >= 1, f'{n_good} uploads')
            del made[:]
            fail[0] = True
            grave = len(device._SCREEN_GRAVE)
            ok, info = kit.draw(_cam_copy(sc, CAM_C), out)
            mine = [tag for tag, _t in made]
            texs = [t for _tag, t in made]
            del made[:]                # the test's own references
            parked = []
            for _tick, obj in device._SCREEN_GRAVE[grave:]:
                parked += list(obj) if isinstance(obj, (tuple, list)) \
                    else [obj]
            held = [any(t is o for o in parked) for t in texs]
            del texs
            check('the frame that failed at its readback parked every '
                  'texture it had uploaded',
                  not ok and len(mine) >= 1 and all(held)
                  and not [t for t in mine if t in dead],
                  f'{sum(held)} of {len(mine)} parked, '
                  f'{len([t for t in mine if t in dead])} already destroyed')
            del device._SCREEN_GRAVE[grave:]
        finally:
            gc.enable()
            device.upload, device.draw_many = real
        kit.release()


def test_s16_a_busy_main_thread_in_a_recorded_frame_is_not_a_refused_pass():
    """A recorded refine whose first attempt fails while it carries
    hidden passes is drawn once more with the passes on screen. The
    memo of plans whose hidden passes the driver refuses took whatever
    that first attempt had said: one G-buffer upload the main thread did
    not pick up in time was stored as "a material out of view has no
    pass", and every later rest of the scene built no kit."""
    from ..gpu import shade as GS
    eye, aim = (-1.3, -4.2, 1.6), (-1.3, 0.2, 1.0)    # the Box out of view
    st = _settings(transparency='NONE')
    sc = _scene(st)
    sc.camera.lens = 70.0
    GS._PLAN_CACHE.clear()
    GS._HIDDEN_REFUSED.clear()
    try:
        with fakedevice.installed():
            plain, _r, _f = _frame(sc, st, eye, aim=aim)
            real_upload = device.upload
            calls = [0]

            def busy_once(image):
                calls[0] += 1
                if calls[0] == 1:
                    raise marshal.MarshalTimeout(
                        f'a texture upload: {marshal.TIMEOUT_WORDS} in time')
                return real_upload(image)

            device.upload = busy_once
            try:
                got, rec, facts = _frame(sc, st, eye, record=True, aim=aim)
            finally:
                device.upload = real_upload
            check('the first attempt met a busy main thread, the frame was '
                  'drawn again and is the GPU\'s, the same bits',
                  calls[0] > 1 and bool(R.LAST_GPU_VERDICT.get('engaged'))
                  and np.array_equal(got, plain) and bool(
                      rec.meta.get('redrawn')),
                  str(rec.meta.get('redrawn'))[:120])
            check('nothing is remembered against the plan',
                  not GS._HIDDEN_REFUSED and not rec.meta.get(
                      'hidden_refused'), str(GS._HIDDEN_REFUSED)[:120])
            out = device.Target(W, H)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            check('no kit from two attempts\' events, and the main thread '
                  'is named', kit is None
                  and 'the main thread was busy' in str(why)
                  and not RTM._session()['refused']
                  and RTM._session()['dead'] is None, str(why)[:140])
            _g, rec2, facts2 = _frame(sc, st, eye, record=True, aim=aim)
            kit, why = RTM.arm(rec2, facts2[0], facts2[1], out)
            if not check('the next rest arms', kit is not None, str(why)):
                return
            # ... and an armed kit is kept through such a rest
            device.upload = busy_once
            calls[0] = 0
            try:
                _g, rec3, facts3 = _frame(sc, st, eye, record=True, aim=aim)
            finally:
                device.upload = real_upload
            got, why = RTM.arm(rec3, facts3[0], facts3[1], out, prior=kit)
            check('a kit that was armed stays armed through one',
                  got is kit and kit.dead is None
                  and bool(rec3.meta.get('redrawn')), str(why)[:140])
            kit.release()
    finally:
        GS._PLAN_CACHE.clear()
        GS._HIDDEN_REFUSED.clear()


def _busy_driver():
    """Another render holds the pipeline until `go` is set: (go, thread)."""
    held, go = threading.Event(), threading.Event()

    def other():
        with marshal.PIPELINE:
            held.set()
            go.wait(120)

    th = threading.Thread(target=other, daemon=True)
    th.start()
    held.wait(10)
    return go, th


def test_s17_a_view_that_comes_back_is_given_its_own_newest_frame():
    """Second review, of the fix itself. kick() says the hardware frame
    again when the view comes back to it inside the motion window, so a
    frame of ANOTHER view that parked meanwhile goes by without ever
    being asked for. Three things hung on that and no test held one:

    * the line itself -- without it the screen is the other view's draft
      (the whole module passed with the line deleted);
    * the same return at REST: a worker was still busy inside the window,
      so the first kick is the one that starts the refine, and the screen
      kept the other view's draft for as long as that refine took;
    * the parked texture's key. It was the frame's ADDRESS, sound only
      while every parked frame was uploaded before the next one parked.
      With one going by, the frame behind the key is garbage and the next
      refine can be given its address: in 3 of 67 such round trips the
      screen was handed the texture of a frame that no longer existed,
      at rest, 2,283 of 4,800 pixels off. Here every frame is given ONE
      address (preview's own `id`), so a key that reads it cannot pass."""
    def buffer(kind, n, data):
        return np.array(data, np.float32, copy=True)

    fake_gpu = NS(types=NS(Buffer=buffer,
                           GPUTexture=lambda size, format, data: NS(
                               size=size, data=data, free=lambda: None)))

    def hardware(vp):
        tex = vp.texture(fake_gpu)
        return tex is not None and tex is vp._rt_tex

    def parked(vp):
        """The screen is given a texture made from the PARKED frame."""
        tex = vp.texture(fake_gpu)
        if tex is None or tex is vp._rt_tex:
            return False
        got = np.asarray(tex.data).reshape(tex.size[1], tex.size[0], 4)
        return got.shape == vp.frame.shape and np.array_equal(got, vp.frame)

    gate = threading.Event()
    gate.set()
    real = PV.core_render

    def gated(scene, settings, progress=None, **kw):
        gate.wait(120)
        return real.render(scene, settings, progress=progress, **kw)

    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        if not check('armed', vp._rt_kit is not None):
            return
        PV.id = lambda obj: 0            # every frame at one "address"
        PV.core_render = NS(render=gated, region_pixels=real.region_pixels)
        try:
            check('at rest the screen is the parked refine', parked(vp))
            _move(vp, eng, sc, CAM_B)
            ok = vp._rt_step(vp.slices.pop())
            check('a move is drawn by the hardware', ok and hardware(vp))
            # the next view while another render holds the driver: the
            # slice cannot take the pipeline, the standard road drafts
            # the view and the kit is kept
            go, th = _busy_driver()
            _move(vp, eng, sc, CAM_C)
            r = vp._rt_step(vp.slices.pop())
            go.set()
            th.join(10)
            _wait(vp)
            check('a view the slice could not draw is drafted by the '
                  'standard road, the kit kept',
                  r is False and vp._rt_kit is not None
                  and vp.done_key[2] and not vp._rt_show,
                  f'{r} draft={vp.done_key[2]} {vp._rt_show}')
            r = _move(vp, eng, sc, CAM_B)
            check('back on the view the hardware drew, inside the motion '
                  'window: its frame is the picture again, and no new '
                  'slice', r is False and not vp.slices and hardware(vp))
            now[0] += 1.0
            vp.kick(eng)
            _wait(vp)
            check('at rest its refine parks, and the screen is given THAT '
                  "frame's bytes: the draft that went by was never "
                  'uploaded, and no frame is known by its address',
                  not vp.done_key[2] and parked(vp))
            # ---- the same return with a worker still busy inside the
            # motion window: the first kick that runs is at rest
            if not check('armed again', vp._rt_kit is not None,
                         str(RTM.LAST)):
                return
            _move(vp, eng, sc, CAM_A)
            ok = vp._rt_step(vp.slices.pop())
            check('another move, drawn by the hardware',
                  ok and hardware(vp))
            go, th = _busy_driver()
            gate.clear()                 # the draft of the next view hangs
            _move(vp, eng, sc, CAM_C)
            vp._rt_step(vp.slices.pop())
            r = _move(vp, eng, sc, CAM_A)
            check('back while that draft is still rendering: kick is not '
                  'asked, and the screen is still this view',
                  r is False and vp.busy and hardware(vp))
            now[0] += 1.0                # ... and it outlives the window
            go.set()
            th.join(10)
            gate.set()
            _wait(vp)
            key_a = vp.wanted[0]
            check("the other view's draft parked while this view's "
                  'hardware frame sits in the target',
                  vp.done_key[2] and vp.done_key[0] != key_a
                  and vp._rt_key == (key_a, vp.version),
                  f'{vp.done_key[2]} {vp._rt_key == (key_a, vp.version)}')
            gate.clear()                 # hold the refine, to look
            r = vp.kick(eng)
            check('at rest the refine starts, and until it parks the '
                  'screen is the hardware frame of this very view',
                  r is True and vp.busy and hardware(vp))
            gate.set()
            _wait(vp)
            check('... then its parked refine',
                  not vp.done_key[2] and vp.done_key[0] == key_a
                  and parked(vp))
        finally:
            gate.set()
            PV.core_render = real
            del PV.id
            _wait(vp)


def test_s18_the_black_guard_compares_again_after_a_move():
    """Second review, of the fix itself. The fix replaced 'forget the
    previous measure' by a flag that ONE parked frame consumes (the
    refine after the move is not compared; test_s6). Nothing held that
    the next frame IS: with both resets removed the flag stays up for
    the rest of the session after the first hardware frame, the jump
    test is dead, and all 70 tests passed. The black frame here is of
    ANOTHER view, so only the jump can catch it (the tile comparison is
    of the same view)."""
    import contextlib
    import io

    def black_frame_after(cpu_refine):
        """A move drawn by the hardware and the refine that ends it
        (on the CPU when `cpu_refine`: the driver was busy), then an
        edit, another view, and a GPU frame that comes back black."""
        with fakedevice.installed():
            vp, eng, sc, st, now = _session()
            if not check('armed', vp._rt_kit is not None):
                return None
            _move(vp, eng, sc, CAM_B)
            drew = vp._rt_step(vp.slices.pop())
            flagged = vp._black_moved
            now[0] += 1.0
            said = io.StringIO()
            go = th = None
            if cpu_refine:
                go, th = _busy_driver()
            try:
                with contextlib.redirect_stdout(said):
                    vp.kick(eng)
                    _wait(vp)
            finally:
                if go is not None:
                    go.set()
                    th.join(10)
            refine = (vp.last_engaged, vp.guard_count, vp._black_moved)
            real = PV.core_render
            calls = []

            def black_once(scene, settings, progress=None, **kw):
                calls.append(str(settings.render_device))
                if len(calls) == 1 and calls[0] == 'GPU':
                    return np.zeros((settings.resolution_y,
                                     settings.resolution_x, 4), np.float32)
                return real.render(scene, settings, progress=progress, **kw)

            st2 = st.copy()
            st2._viewport = True
            st2.spot_cone_density = 1.5
            vp.set_settings(st2)             # an edit: the kit is stale
            vp.want(_vcam(sc, CAM_C), W, H)  # ... and another view
            PV.core_render = NS(render=black_once,
                                region_pixels=real.region_pixels)
            try:
                with contextlib.redirect_stdout(said):
                    vp.kick(eng)
                    _wait(vp)
            finally:
                PV.core_render = real
            blk = float((np.asarray(vp.frame)[..., :3].max(axis=2)
                         <= 1.0 / 255.0).mean())
            out = dict(drew=drew, flagged=flagged, refine=refine,
                       calls=calls, guard=vp.guard_count,
                       engaged=vp.last_engaged, black=blk,
                       line='re-shaded' in said.getvalue())
            _wait(vp)
            return out

    got = black_frame_after(False)
    if got is not None:
        check('a move by the hardware raises the flag, and its refine on '
              'the GPU takes it down without an alarm',
              got['drew'] and got['flagged']
              and got['refine'] == ('GPU', 0, False), str(got))
        check('the next GPU frame, black and of another view, is caught: '
              're-shaded on the CPU, counted, and said',
              got['calls'][:1] == ['GPU'] and got['guard'] == 1
              and got['engaged'] == 'CPU (guard)' and got['black'] < 0.9
              and got['line'], str(got))
    got = black_frame_after(True)
    if got is not None:
        check('... and a refine the CPU shaded (the driver was busy) '
              'takes the flag down too',
              got['drew'] and got['flagged']
              and got['refine'][0] == 'CPU' and got['refine'][2] is False,
              str(got))
        check('the black GPU frame after it is caught the same way',
              got['calls'][:1] == ['GPU'] and got['guard'] == 1
              and got['engaged'] == 'CPU (guard)' and got['black'] < 0.9,
              str(got))


# R255 (second review): the fixes of the first review were read again by
# independent reviewers. Each test from here on is one thing they showed
# with a script against that fix, or against code older than the round
# that the fix had left as it was.


def _sock(name, kind, default, link=None):
    return {'name': name, 'type': kind, 'default': default, 'link': link}


def _cutout_scene(st, alpha_from, nodes, leaf=None, w=160, h=120):
    """The demo scene with the box wearing an Alpha Clip material whose
    Principled Alpha is linked to `alpha_from` (a [node, output] pair of
    `nodes`); `leaf`, when given, is the pixel array of the image
    'leaf'."""
    from ..core.scene import ImageBuffer
    sc = demo_scene(st)
    if leaf is not None:
        sc.images['leaf'] = ImageBuffer(name='leaf', pixels=leaf,
                                        colorspace='Non-Color')
    graph = dict(nodes)
    graph['bsdf'] = {
        'id': 'bsdf', 'bl_idname': 'ShaderNodeBsdfPrincipled', 'props': {},
        'inputs': [_sock('Base Color', 'RGBA', [0.2, 0.8, 0.3, 1.0]),
                   _sock('Metallic', 'VALUE', 0.0),
                   _sock('Roughness', 'VALUE', 0.5),
                   _sock('IOR', 'VALUE', 1.45),
                   _sock('Alpha', 'VALUE', 1.0, alpha_from),
                   _sock('Normal', 'VECTOR', [0, 0, 0])],
        'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}
    graph['out'] = {
        'id': 'out', 'bl_idname': 'ShaderNodeOutputMaterial', 'props': {},
        'inputs': [_sock('Surface', 'SHADER', None, ['bsdf', 0])],
        'outputs': []}
    m = sc.materials[2]
    m.graph = {'output': 'out', 'nodes': graph}
    m.has_alpha = True
    m.alpha_mode = 'CLIP'
    m.alpha_clip = 0.5
    PV.shape_settings(st, w, h)
    st.resolution_x, st.resolution_y = w, h
    return sc


def _image_node(nid='tex'):
    return {'id': nid, 'bl_idname': 'ShaderNodeTexImage',
            'props': {'image': 'leaf', 'interpolation': 'Closest'},
            'inputs': [_sock('Vector', 'VECTOR', [0, 0, 0])],
            'outputs': [{'name': 'Color', 'type': 'RGBA'},
                        {'name': 'Alpha', 'type': 'VALUE'}]}


def _ramp_leaf(rising):
    """A 64 x 64 image whose alpha is a ramp across u."""
    a = np.zeros((64, 64, 4), np.float32)
    a[:, :, :3] = (0.2, 0.8, 0.3)
    u = (np.arange(64) + 0.5) / 64.0
    a[:, :, 3] = (u if rising else 1.0 - u)[None, :]
    return a


def test_s19_the_punch_through_memo_knows_what_its_resolve_reads():
    """The punch-through memo (R212) replays an unchanged frame's
    resolve. Its key held the punch-through triangles, the alpha chains
    by their nodes (an image by its NAME) and each material's own clip
    threshold -- so with a still camera a repainted alpha texture, a
    changed Alpha Threshold or texture setting, an edit inside a node
    group of the chain, a changed Object Info value and a Coded Shader's
    edited source were all served the cut-out from before the change
    (3,273 and 1,572 of 19,200 px for the first two), at rest in the
    viewport and on a repeated F12.
    Older than the round; the first fix rewrote the function and left
    this."""
    import gc
    import weakref
    from ..core import mathx as MX
    from ..core.scene import ImageBuffer

    def settings():
        st = RenderSettings()
        st.threads = 1
        st.render_device = 'CPU'
        st.shadows = False
        return st

    def frame(sc, st, cold=False):
        if cold:
            R.clear_caches()
            R._GBUF_CACHE.clear()
            R._CLIP_CACHE.clear()
            del MX._EXTENT_MEMO[:]
        img = np.array(R.render(sc, st.copy()))
        return img, R.LAST_CLIP.get('cache'), R.LAST_CLIP.get('promoted')

    def changed(label, sc, st, change):
        """Frame 1 from cold, the change, frame 2 with a still camera:
        the memo must miss and the frame be the cold frame's bits."""
        one, _c, n1 = frame(sc, st, cold=True)
        change()
        two, memo, n2 = frame(sc, st)
        cold, _c, n_cold = frame(sc, st, cold=True)
        check(f'{label}: the memo is not the answer, and the frame is the '
              'cold frame to the bit',
              memo == 'MISS' and np.array_equal(two, cold)
              and not np.array_equal(two, one),
              f'memo {memo}; promoted {n1} before, {n2} after, {n_cold} '
              f'cold; {int((two != cold).any(axis=2).sum())} px from cold')

    try:
        # ---- nothing changed: the memo answers (what it is for)
        st = settings()
        sc = _cutout_scene(st, ['tex', 1], {'tex': _image_node()},
                           _ramp_leaf(True))
        one, _c, _n = frame(sc, st, cold=True)
        two, memo, _n = frame(sc, st)
        check('an unchanged frame is replayed from the memo, bit for bit',
              memo == 'HIT' and np.array_equal(one, two), str(memo))
        # ... through the tie, which is asked on every hit
        real = R._clip_tied
        R._clip_tied = lambda _hit, _named: False
        try:
            _img, memo, _n = frame(sc, st)
        finally:
            R._clip_tied = real
        check("... and only while the entry's textures are the frame's own",
              memo == 'MISS', str(memo))
        # ---- the alpha texture repainted: a new array under the name
        changed('the alpha texture repainted', sc, st,
                lambda: sc.images.__setitem__('leaf', ImageBuffer(
                    name='leaf', pixels=_ramp_leaf(False),
                    colorspace='Non-Color')))
        # ---- the global Alpha Threshold
        st = settings()
        st.alpha_threshold = 0.0
        sc = _cutout_scene(st, ['tex', 1], {'tex': _image_node()},
                           _ramp_leaf(True))
        changed('Alpha Threshold 0.0 -> 0.8', sc, st,
                lambda: setattr(st, 'alpha_threshold', 0.8))
        # ---- a texture setting that changes the prepared texture
        st = settings()
        yy, xx = np.mgrid[0:64, 0:64]
        fine = _ramp_leaf(True)
        fine[:, :, 3] = ((xx + yy) % 2).astype(np.float32)
        sc = _cutout_scene(st, ['tex', 1], {'tex': _image_node()}, fine)
        sc.materials[2].alpha_clip = 0.75
        changed('Texture Size Limit 0 -> 8', sc, st,
                lambda: setattr(st, 'tex_max_size', 8))
        # ---- a dial every texture sample reads from the settings
        st = settings()
        st.tex_filter = 'BILINEAR'
        smooth = _image_node()
        smooth['props']['interpolation'] = 'Linear'
        sc = _cutout_scene(st, ['tex', 1], {'tex': smooth}, _ramp_leaf(True))
        changed('Texel Fraction float -> 4 bits', sc, st,
                lambda: setattr(st, 'tex_frac_bits', 'BITS_4'))
        # ---- an edit INSIDE a node group of the chain
        st = settings()
        inner = {'nodes': {
            'm': {'id': 'grp/m', 'bl_idname': 'ShaderNodeMath',
                  'props': {'operation': 'ADD'},
                  'inputs': [_sock('Value', 'VALUE', 0.9),
                             _sock('Value', 'VALUE', 0.0)],
                  'outputs': [{'name': 'Value', 'type': 'VALUE'}]},
            'go': {'id': 'grp/go', 'bl_idname': 'NodeGroupOutput',
                   'props': {},
                   'inputs': [_sock('Alpha', 'VALUE', 0.0, ['m', 0])],
                   'outputs': []}},
            'output': None, 'group_output': 'go'}
        grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
               'inputs': [], 'outputs': [{'name': 'Alpha', 'type': 'VALUE'}],
               'group': inner}
        sc = _cutout_scene(st, ['grp', 0], {'grp': grp})
        changed('a value inside a node group of the chain 0.9 -> 0.1',
                sc, st, lambda: inner['nodes']['m']['inputs'][0].__setitem__(
                    'default', 0.1))
        # ---- an image sampled inside a group, repainted
        st = settings()
        inner = {'nodes': {
            'tex': _image_node('grp/tex'),
            'go': {'id': 'grp/go', 'bl_idname': 'NodeGroupOutput',
                   'props': {},
                   'inputs': [_sock('Alpha', 'VALUE', 0.0, ['tex', 1])],
                   'outputs': []}},
            'output': None, 'group_output': 'go'}
        grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
               'inputs': [], 'outputs': [{'name': 'Alpha', 'type': 'VALUE'}],
               'group': inner}
        sc = _cutout_scene(st, ['grp', 0], {'grp': grp}, _ramp_leaf(True))
        changed('an alpha texture sampled inside a node group, repainted',
                sc, st, lambda: sc.images.__setitem__('leaf', ImageBuffer(
                    name='leaf', pixels=_ramp_leaf(False),
                    colorspace='Non-Color')))
        # ---- an Object Info value the chain reads
        st = settings()
        info = {'id': 'oi', 'bl_idname': 'ShaderNodeObjectInfo', 'props': {},
                'inputs': [],
                'outputs': [{'name': 'Location', 'type': 'VECTOR'},
                            {'name': 'Color', 'type': 'RGBA'},
                            {'name': 'Alpha', 'type': 'VALUE'},
                            {'name': 'Object Index', 'type': 'VALUE'},
                            {'name': 'Material Index', 'type': 'VALUE'},
                            {'name': 'Random', 'type': 'VALUE'}]}
        sc = _cutout_scene(st, ['oi', 2], {'oi': info})

        def fade():
            sc.objects = [dataclasses.replace(o, color=(1.0, 1.0, 1.0, 0.1))
                          if o.name == 'Box' else o for o in sc.objects]
        changed("the object's colour alpha 1.0 -> 0.1, read through Object "
                'Info', sc, st, fade)
        # ---- a Coded Shader of the chain, its source edited (the
        # program is the material's, not a property of the node)
        st = settings()

        class Program:                  # what a compiled program is asked
            uniforms = ()
            interp = None
            lang = 'GLSL'

            def __init__(self, alpha):
                self.alpha = alpha
                self.source = f'float alpha() {{ return {alpha}; }}'

            def run(self, _uniforms, _inputs, n, ctx=None):
                return ({'Alpha': np.full(n, self.alpha, np.float32)},
                        np.zeros(n, bool))

        code = {'id': 'code', 'bl_idname': 'HALCYON_CodeNode',
                'props': {'language': 'GLSL', 'as_surface': False},
                'inputs': [],
                'outputs': [{'name': 'Alpha', 'type': 'VALUE',
                             'key': 'Alpha'}]}
        sc = _cutout_scene(st, ['code', 0], {'code': code})
        sc.materials[2].programs = {'code': Program(0.9)}
        changed("a Coded Shader of the chain, its source edited", sc, st,
                lambda: setattr(sc.materials[2], 'programs',
                                {'code': Program(0.1)}))
        # ---- the entry is tied to its textures and keeps none alive
        st = settings()
        sc = _cutout_scene(st, ['tex', 1], {'tex': _image_node()},
                           _ramp_leaf(True))
        frame(sc, st, cold=True)
        old = weakref.ref(R.prepare_textures(sc, st)['leaf'])
        sc.images['leaf'] = ImageBuffer(name='leaf', pixels=_ramp_leaf(False),
                                        colorspace='Non-Color')
        t2 = R.prepare_textures(sc, st)['leaf']
        gc.collect()
        check('a memo entry does not keep the texture it was resolved '
              'with alive', old() is None and bool(R._CLIP_CACHE))
        tie = R._clip_tie(t2)
        check('... and answers for the very textures it was resolved with, '
              'for no others and for none that died',
              R._clip_tied({'tex': (tie,)}, (('leaf', t2),))
              and not R._clip_tied({'tex': (tie,)}, (('leaf', object()),))
              and not R._clip_tied({'tex': (tie,)}, ())
              and not R._clip_tied({'tex': (old,)}, (('leaf', t2),))
              and R._clip_tied({'tex': (None,)}, (('leaf', None),))
              and not R._clip_tied({'tex': (None,)}, (('leaf', t2),)))
    finally:
        R.clear_caches()
        R._GBUF_CACHE.clear()
        R._CLIP_CACHE.clear()


def _far(a, b):
    """How many pixels of two frames differ by more than 0.03, and the
    largest difference."""
    d = np.abs(np.asarray(a, np.float64)[..., :3]
               - np.asarray(b, np.float64)[..., :3]).max(axis=2)
    return int((d > 0.03).sum()), float(d.max())


def test_s20_a_repainted_texture_is_uploaded_again():
    """Device: GPU drew a repainted texture from the upload made before
    the stroke. The driver's upload cache answers a key it knows with
    the texture it holds, and the key of an image, of its mip atlas and
    of its summed-area atlas was (name, size, the SUM OF EVERY 13TH ROW,
    the prep tag): 5 of a 64-pixel texture's rows. A stroke between the
    sampled rows kept the key (341 of 4,800 px against the CPU device,
    which showed it). Older than the round; the first fix digested three
    other keys exactly and left these."""
    from ..core import mathx as MX
    from ..core.scene import ImageBuffer
    from ..core.texture import Texture
    for label, kind, kw in (
            ('an image', 'img', {}),
            ('its mip atlas', 'mipatlas', {'tex_mipmap': True,
                                           'tex_filter': 'TRILINEAR'}),
            ('its summed-area atlas', 'satatlas',
             {'tex_filter': 'SUMMED_AREA'})):
        st = _settings(**kw)
        sc = _scene(st)                 # the floor wears the 64 x 64 checker
        stc = st.copy()
        stc.render_device = 'CPU'
        px0 = sc.images['checker'].pixels
        px1 = px0.copy()
        px1[14:26, :, :] = (1.0, 0.0, 0.0, 1.0)     # rows 14..25: no 13th row
        if not check(f'{label}: the stroke lies between the rows the key '
                     'summed', round(float(px0[::13].sum()), 3)
                     == round(float(px1[::13].sum()), 3)
                     and not np.array_equal(px0, px1)):
            continue
        keys, digested = [], []
        real_digest = MX.content_digest
        R.clear_caches()
        with fakedevice.installed():
            real_up = device.upload_cached

            def up(key, build, stamp=None):
                if isinstance(key, tuple) and key[:1] == (kind,):
                    keys.append(key)
                return real_up(key, build, stamp)

            def counting(a):
                digested.append(a)
                return real_digest(a)

            device.upload_cached = up
            MX.content_digest = counting
            try:
                g1 = np.array(_frame(sc, st, CAM_A)[0])
                on = bool(R.LAST_GPU_VERDICT.get('engaged'))
                c1 = np.array(_frame(sc, stc, CAM_A)[0])
                tex = R.prepare_textures(sc, st)['checker']
                _frame(sc, st, CAM_A)   # the same texture, a second frame
                n_digests = sum(1 for a in digested if a is tex.pixels)
                sc.images['checker'] = ImageBuffer(name='checker', pixels=px1)
                g2 = np.array(_frame(sc, st, CAM_A)[0])
                on = on and bool(R.LAST_GPU_VERDICT.get('engaged'))
                c2 = np.array(_frame(sc, stc, CAM_A)[0])
            finally:
                device.upload_cached = real_up
                MX.content_digest = real_digest
        n1, w1 = _far(g1, c1)
        n2, w2 = _far(g2, c2)
        shown, _w = _far(c2, c1)
        check(f'{label}: the GPU frame is the CPU frame, and the stroke '
              'shows on the CPU device', on and bool(keys) and n1 == 0
              and shown > 100, f'{len(keys)} uploads asked for; {n1} px '
              f'apart (worst {w1:.4f}); the stroke moves {shown} px')
        check(f'{label}: after the stroke the GPU frame is the CPU frame '
              'again, as near as it was before', n2 == 0 and w2 <= w1 + 1e-6,
              f'{n2} of {W * H} px apart (worst {w2:.4f}, before the '
              f'stroke {w1:.4f})')
        check(f'{label}: the two generations are two keys',
              len(set(keys)) == 2, f'{len(set(keys))} keys')
        check(f'{label}: the digest is taken once for a prepared texture, '
              'not once a frame', n_digests == 1,
              f'{n_digests} passes over its pixels in 2 frames')
    R.clear_caches()
    # ---- the memo answers for the array it read, and for no other
    a = np.full((8, 8, 4), 0.25, np.float32)
    b = np.full((8, 8, 4), 0.75, np.float32)
    tex = Texture(a, name='t', colorspace='Non-Color')
    d_a = MX.held_digest(tex, tex.pixels)
    tex.pixels = b
    d_b = MX.held_digest(tex, tex.pixels)
    check('a texture whose pixels are another array is digested again',
          d_a == MX.content_digest(a) and d_b == MX.content_digest(b)
          and d_a != d_b)

    class Bare:                         # a holder that takes no attribute
        __slots__ = ()
    check('a holder that cannot remember is digested every time, and '
          'right', MX.held_digest(Bare(), a) == d_a
          and MX.held_digest(Bare(), b) == d_b)


def test_s21_the_other_keys_that_read_every_few_rows():
    """The row-stride idiom of the driver's texture key stood in four
    more places, each shown with a repaint between its samples: the
    anime ramp bake's signature (the sum of every 13th row: rows 0 and
    13 of a 16-row ramp), the Mode 7 map's key and the sky image's
    upload key (adlers of rows 0, 7, 14, ... and 3, 14, 25, ...), and
    the upload key of a cookie whose lamp cannot hold the preparation's
    own key (the sum of every 7th texel)."""
    from ..core import lights as LI
    from ..core import mathx as MX
    from ..core import nodeeval as NE
    from ..core import sky as SKY
    from ..core.scene import ImageBuffer, Light
    from ..core.texture import Texture
    from ..gpu import shade as GS
    from ..gpu import sky as GSKY

    # ---- the anime Shadow Ramp bake
    ramp = np.zeros((16, 256, 4), np.float32)
    ramp[:, :, :3] = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :,
                                                                 None]
    ramp[:, :, 3] = 1.0
    graph = {'output': 'out', 'nodes': {
        't': {'id': 't', 'bl_idname': 'ShaderNodeTexImage',
              'props': {'image': 'ramp', 'interpolation': 'Closest'},
              'inputs': [_sock('Vector', 'VECTOR', [0, 0, 0])],
              'outputs': [{'name': 'Color', 'type': 'RGBA'},
                          {'name': 'Alpha', 'type': 'VALUE'}]},
        'anime': {'id': 'anime', 'bl_idname': 'HALCYON_AnimeShaderNode',
                  'props': {},
                  'inputs': [_sock('Shadow Ramp', 'RGBA', [1, 1, 1, 1],
                                   ['t', 0])],
                  'outputs': [{'name': 'Surface', 'type': 'SHADER'}]}}}
    tex1 = Texture(ramp, name='ramp', colorspace='Non-Color')
    digested = []
    real_digest = MX.content_digest

    def counting(a):
        digested.append(a)
        return real_digest(a)

    MX.content_digest = counting
    try:
        first = NE.bake_anime_ramp(graph, {'ramp': tex1})
        again = NE.bake_anime_ramp(graph, {'ramp': tex1})
        again = NE.bake_anime_ramp(graph, {'ramp': tex1}) and again
    finally:
        MX.content_digest = real_digest
    lut1 = first['lut'].copy()
    ramp2 = ramp.copy()
    ramp2[5:9, :, :3] = 1.0 - ramp2[5:9, :, :3]     # rows 5..8: not 0, not 13
    tex2 = Texture(ramp2, name='ramp', colorspace='Non-Color')
    lut2 = NE.bake_anime_ramp(graph, {'ramp': tex2})['lut'].copy()
    graph.pop('__anime_ramp_lut', None)
    cold = NE.bake_anime_ramp(graph, {'ramp': tex2})['lut']
    check('a ramp image repainted between its 13th rows is baked again',
          round(float(ramp[::13].sum()), 3)
          == round(float(ramp2[::13].sum()), 3)
          and np.array_equal(lut2, cold) and not np.array_equal(lut2, lut1),
          f'{int((lut2 != cold).any(axis=2).sum())} of '
          f'{cold.shape[0] * cold.shape[1]} LUT texels from a cold bake')
    check('... the same ramp is the same bake, and its pixels are read '
          'once for the three', again is first
          and sum(1 for a in digested if a is tex1.pixels) == 1,
          f'{sum(1 for a in digested if a is tex1.pixels)} passes')

    # ---- the Mode 7 map
    rng = np.random.default_rng(4)
    gpx = rng.random((64, 64, 4)).astype(np.float32)
    world = NS(ground_image=ImageBuffer(name='map', pixels=gpx,
                                        colorspace='Linear'))
    k1 = SKY.mode7_key(world)
    gpx2 = gpx.copy()
    gpx2[4:7] = 1.0 - gpx2[4:7]         # rows 4..6: in neither ::7 nor 3::11
    world2 = NS(ground_image=ImageBuffer(name='map', pixels=gpx2,
                                         colorspace='Linear'))
    check('a Mode 7 map repainted between the rows its key read is '
          'another key', k1 == SKY.mode7_key(world)
          and k1[:4] == SKY.mode7_key(world2)[:4]
          and k1 != SKY.mode7_key(world2))

    # ---- the sky image's upload, and the cookie of a lamp that cannot
    # remember
    def frames(sc, st, repaint, aim=None):
        """(GPU, CPU) before the repaint and after it, and whether the
        GPU shaded both of its own."""
        stc = st.copy()
        stc.render_device = 'CPU'
        GS._PLAN_CACHE.clear()
        R.clear_caches()
        with fakedevice.installed():
            g1 = np.array(_frame(sc, st, CAM_A, aim=aim)[0])
            on = bool(R.LAST_GPU_VERDICT.get('engaged'))
            c1 = np.array(_frame(sc, stc, CAM_A, aim=aim)[0])
            repaint()
            g2 = np.array(_frame(sc, st, CAM_A, aim=aim)[0])
            on = on and bool(R.LAST_GPU_VERDICT.get('engaged'))
            c2 = np.array(_frame(sc, stc, CAM_A, aim=aim)[0])
        return g1, c1, g2, c2, on

    def verdict(label, g1, c1, g2, c2, on):
        n1, w1 = _far(g1, c1)
        n2, w2 = _far(g2, c2)
        shown, _w = _far(c2, c1)
        check(f'{label}: the GPU frame is the CPU frame before the repaint '
              'and after it', on and n1 == 0 and shown > 100 and n2 == 0
              and w2 <= w1 + 1e-6,
              f'{n1} px apart before, {n2} of {W * H} after (worst '
              f'{w2:.4f}); the repaint moves {shown} px on the CPU')

    st = _settings()
    sc = _scene(st)
    env = np.zeros((32, 64, 4), np.float32)
    env[:, :, 0] = np.linspace(0.1, 0.9, 64, dtype=np.float32)[None, :]
    env[:, :, 2] = np.linspace(0.9, 0.1, 32, dtype=np.float32)[:, None]
    env[:, :, 3] = 1.0
    sc.world.mode = 'HDRI'
    sc.world.strength = 1.0

    def set_env(px):
        sc.world.env_image = ImageBuffer(name='sky', pixels=px,
                                         colorspace='Linear')
        sc.images['sky'] = sc.world.env_image

    def env_key():
        view, _proj, vp, eye = R.camera_matrices(sc.camera, W, H)
        plan, _why = GSKY.plan(sc, st, W, H, vp, eye,
                               R.prepare_textures(sc, st))
        return None if plan is None else plan.get('env_key')

    set_env(env)
    env2 = env.copy()
    env2[15:21, :, :3] = (1.0, 0.0, 0.0)    # rows 15..20: in neither set
    e1 = env_key()
    level = (0.0, 6.0, 3.6)             # a level look: the horizon rows
    got = frames(sc, st, lambda: set_env(env2), aim=level)
    e2 = env_key()
    check('a sky image repainted between the rows its key read is '
          'another upload key', e1 is not None and e2 is not None
          and e1[:6] == e2[:6] and e1 != e2)
    verdict('the sky image', *got)

    class Refusing(Light):
        """A lamp that takes no attribute beyond its own fields (a scene
        class of somebody's own; the exporter's Light takes them)."""

        def __setattr__(self, k, v):
            if k.startswith('_cookie'):
                raise AttributeError(k)
            object.__setattr__(self, k, v)

    st = _settings()
    sc = _scene(st)
    lamp = copy.copy(sc.lights[0])
    lamp.__class__ = Refusing
    sc.lights[0] = lamp
    slide = np.ones((64, 64, 4), np.float32)
    slide[::8] = 0.2                    # a blind
    slide2 = slide.copy()
    between = np.ones((64, 64), bool)
    between[::7, ::7] = False
    slide2[between] = 0.05              # every texel the sum did not read
    lamp.cookie = ImageBuffer(name='blind', pixels=slide,
                              colorspace='Non-Color')
    lamp.cookie_strength = 1.0
    got = frames(sc, st, lambda: setattr(lamp, 'cookie', ImageBuffer(
        name='blind', pixels=slide2, colorspace='Non-Color')))
    check('the lamp holds no preparation key, and the repaint keeps the '
          'sum of every 7th texel',
          not isinstance(getattr(lamp, '_cookie_prep', None), tuple)
          and LI.cookie_pixels(lamp) is not None
          and float(slide[::7, ::7].sum()) == float(slide2[::7, ::7].sum()))
    verdict('the cookie of a lamp that cannot remember', *got)
    GS._PLAN_CACHE.clear()
    R.clear_caches()


# ---------------------------------------------------------------------- main



# ----------------------------------------- (T) the corner light, for any eye
#
# R255 (after the readings). A vertex- or face-rate material's corner light
# was lit again for every moving frame because nothing in the tree could say
# that a light reads no eye. Something can now: core/render.corner_light_eye
# and corner_batch_eye read it from the frame, the node graph and the gates
# the light loop itself takes at every corner, and under that verdict the
# light is made once for each side of the normal and chosen per corner
# (corner_light_sides). The tests below hold the two halves apart:
#
#     t1   under the verdict, the choice IS the light a frame at that camera
#          computes -- every byte of it, for every model, lamp and shadow the
#          verdict lets through, from cameras all round the scene
#     t2   everything else is refused by name, and each name is one that
#          matters: with the verdict silenced, the choice is another light
#     t3   the node tables are held to the evaluator's own source
#     t4   a kit bakes under the verdict and nowhere else
#
# (s12 holds the moving FRAME to the standard road's at the same cameras, n5
# the bookkeeping of arming and its budgets.)

#: cameras all round the demo scene: the resting side, the far side, above,
#: under the floor looking up, inside the Box, level with the floor
CAMS_ROUND = (('the resting camera', CAM_A), ('a step away', CAM_B),
              ('beside', CAM_SIDE), ('the far side', CAM_FAR),
              ('the far side, high', (-2.21, 3.7, 5.6)),
              ('straight above', (0.3, 0.2, 9.0)),
              ('under the floor', (0.0, -0.3, -4.0)),
              ('inside the Box', (1.4, -0.4, 0.9)),
              ('level with the floor', (-6.0, -6.0, 0.3)))


def _cams_seeded(n, seed=255):
    """`n` more cameras, anywhere in a box round the scene."""
    rng = np.random.default_rng(seed)
    return tuple((f'a seeded camera {i}',
                  tuple(float(v) for v in rng.uniform((-8, -8, -3),
                                                      (8, 8, 9))))
                 for i in range(n))


def _corner_rig(sc, st):
    """A function `at(pos) -> ShadeJob` for the scene: jobs at any camera
    over what a frame of this scene leaves behind -- the lamps' shadow maps
    baked, a BVH where render() would build one, the frame's textures."""
    sc.settings = st
    need = st.raytrace or st.ambient_occlusion or \
        getattr(st, 'radiosity', False) or \
        (st.shadows and st.ray_shadows and st.shadow_default == 'RAY') or \
        R._per_light_ray_shadows(sc, st) or \
        R._volume_occlusion_wanted(sc, st)
    bvh = R._cached_bvh(sc, sc.mesh) if need else None
    R._build_shadows(sc, st, sc.mesh, traced=bvh is not None)
    tex = R.prepare_textures(sc, st)

    def at(pos, aim=None):
        sc.camera = copy.copy(sc.camera)
        sc.camera.matrix_world = look_at_matrix(pos,
                                                AIM if aim is None else aim)
        view, _p, vp, eye = R.view_setup(sc, st, W, H)
        job = R.ShadeJob(sc, st, tex, bvh, view, eye, W, H)
        job.vp = vp
        job.ss = 1
        job.region = None
        return job
    return at


def _corner_rate(sc, st, mi):
    """The rate the frame shades material `mi` at, as the planner names
    it (gpu/shade._probe_material's own two tables)."""
    from ..core import combine as CB
    mat = sc.materials[mi]
    model = R.material_model(mat, st)
    return str(CB.rate_for_model(model, st, mat)
               or R.RATE_FOR_MODEL.get(model, st.shading_rate))


def _matte(sc, model='LAMBERT', level=0.0):
    for m in sc.materials:
        m.model = model
        m.specular_level = level


def _lamp(sc, name):
    return next(l for l in sc.lights if l.name == name)


def _add_lamp(sc, **kw):
    from ..core.scene import Light
    sc.lights.append(Light(**kw))


def _t1_models():
    """One look per model the verdict lets through: every material of the
    demo scene in it, at Specular Level 0 where the model has a highlight.
    (Wireframe is on the list and in no look: its rate is the pixel's.)"""
    rows = []
    for name in sorted(R.CORNER_EYELESS_MODELS | R.CORNER_HIGHLIGHT_MODELS):
        if R.RATE_FOR_MODEL.get(name) == 'PIXEL':
            continue
        level = 0.9 if name in R.CORNER_EYELESS_MODELS else 0.0
        rows.append((f'{name}' + ('' if level else ' at Specular Level 0'),
                     lambda sc, n=name, lv=level: _matte(sc, n, lv), {}))
    return rows


def _t1_plot(sc):
    _matte(sc, 'SUPERFX_PLOT')


def _t1_hemi(sc):
    _matte(sc)
    for m in sc.materials:
        m.specular_level = 0.8            # Lambert has no highlight ...
    _add_lamp(sc, type='HEMI', name='Dome', direction=(0.2, -0.3, -1.0),
              color=(0.5, 0.6, 0.9), energy=1.5, affect_specular=False)


def _t1_hemi_dark(sc):
    _matte(sc, 'PHONG')
    _add_lamp(sc, type='HEMI', name='Dome', direction=(0.2, -0.3, -1.0),
              color=(0.5, 0.6, 0.9), energy=1.5)


def _t1_spot_area(sc):
    _matte(sc)
    _add_lamp(sc, type='SPOT', name='Spot', position=(-3.0, -4.0, 5.0),
              direction=(0.45, 0.6, -0.66), energy=900.0, spot_size=0.9,
              shadow='MAP', shadow_bias=0.03)
    _add_lamp(sc, type='AREA', name='Panel', position=(0.0, 3.0, 4.0),
              direction=(0.0, -0.6, -0.8), energy=400.0,
              area_size=(2.0, 1.0), area_x=(1.0, 0.0, 0.0),
              area_y=(0.0, 0.8, -0.6), shadow='NONE')


def _t1_flags(sc):
    _matte(sc)
    _lamp(sc, 'Fill').negative = True
    _add_lamp(sc, type='POINT', name='Dark', position=(-3.5, 3.0, 3.0),
              energy=500.0, only_shadow=True, shadow='MAP', shadow_bias=0.03)
    _add_lamp(sc, type='POINT', name='Linked', position=(4.0, 4.0, 2.0),
              energy=400.0, shadow='NONE', exclude_objects=[1],
              exclude_mode='EXCLUDE')


def _t1_soft_map(sc):
    _matte(sc)
    _lamp(sc, 'Fill').radius = 0.4
    _lamp(sc, 'Fill').shadow_softness = 3.0
    _lamp(sc, 'Key').radius = 0.03


def _t1_ray_hard(sc):
    _matte(sc)
    for lamp in sc.lights:
        lamp.shadow = 'RAY'
        lamp.radius = 0.0
    _lamp(sc, 'Fill').radius = 0.5        # a sized lamp at ONE ray is hard
    _lamp(sc, 'Fill').shadow_samples = 1


def _t1_three_lamps(sc):
    _matte(sc)
    _add_lamp(sc, type='POINT', name='Third', position=(-4.0, -3.0, 2.0),
              color=(1.0, 0.3, 0.2), energy=700.0, shadow='NONE')


def _t1_principled(sc):
    from . import test_r255_principled as PT
    sc.materials[1].graph = PT._lone(PT._principled(
        base=(0.8, 0.3, 0.2, 1.0), Specular_IOR_Level=0.0))
    sc.materials[2].graph = PT._lone(PT._principled(
        base=(0.2, 0.4, 0.9, 1.0), Specular_IOR_Level=0.0, tex=True),
        PT._IMAGE)
    for m in sc.materials:
        m.model = 'PHONG'


def _master_node(nid='hal', model='GOURAUD', **socks):
    """A Halcyon Shader the way the exporter writes one, at Specular
    Level 0; `socks` sets a socket by its name (a LIST value links it)."""
    from . import test_r255_principled as PT
    node = PT._master(nid, (0.7, 0.6, 0.3, 1.0))
    node['props'] = {'model': model}
    have = {s['name']: s for s in node['inputs']}
    have['Specular Level']['default'] = 0.0
    for name, v in socks.items():
        name = name.replace('_', ' ')
        sock = have.get(name)
        if sock is None:
            sock = PT._sk(name, 'RGBA' if isinstance(v, tuple) else 'VALUE',
                          None)
            node['inputs'].append(sock)
            have[name] = sock
        if isinstance(v, list):
            sock['link'] = v
        else:
            sock['default'] = list(v) if isinstance(v, tuple) else v
    return node


def _t1_master(sc):
    from . import test_r255_principled as PT
    # a texture on the levels: per-corner numbers that no eye moves
    tex = dict(PT._IMAGE)
    bw = {'id': 'bw', 'bl_idname': 'ShaderNodeRGBToBW', 'props': {},
          'inputs': [PT._sk('Color', 'RGBA', [0, 0, 0, 1], ['tex', 0])],
          'outputs': [{'name': 'Val', 'type': 'VALUE'}]}
    sc.materials[0].graph = PT._tree(
        _master_node(model='GOURAUD', Ambient=['bw', 0],
                     Diffuse_Level=['bw', 0]), tex, bw)
    sc.materials[1].graph = PT._tree(_master_node(model='PHONG'))
    sc.materials[2].graph = PT._tree(_master_node(model='FLAT'))


def _t1_normal_map(sc):
    SB.add_normal_mapped_ball(sc)
    node = sc.materials[1].graph['nodes']['hal']
    for sock in node['inputs']:
        if sock['name'] == 'Specular Level':
            sock['default'] = 0.0
    _matte_keep_graph(sc)


def _matte_keep_graph(sc):
    for m in sc.materials:
        m.specular_level = 0.0
        if not m.graph or 'hal' not in m.graph['nodes']:
            m.model = 'LAMBERT'


def _t1_coords(sc):
    """The demo floor's image through a Texture Coordinate node's UV and
    a Mapping node: a node that fills its Camera and Reflection outputs
    too, with neither linked."""
    from . import test_r255_principled as PT
    _matte(sc)
    g = sc.materials[0].graph
    g['nodes']['tc'] = {
        'id': 'tc', 'bl_idname': 'ShaderNodeTexCoord', 'props': {},
        'inputs': [],
        'outputs': [{'name': n, 'type': 'VECTOR'} for n in (
            'Generated', 'Normal', 'UV', 'Object', 'Camera', 'Window',
            'Reflection')]}
    g['nodes']['map'] = {
        'id': 'map', 'bl_idname': 'ShaderNodeMapping',
        'props': {'vector_type': 'POINT'},
        'inputs': [PT._sk('Vector', 'VECTOR', [0, 0, 0], ['tc', 2]),
                   PT._sk('Location', 'VECTOR', [0.1, 0.2, 0.0]),
                   PT._sk('Rotation', 'VECTOR', [0, 0, 0.3]),
                   PT._sk('Scale', 'VECTOR', [2.0, 2.0, 1.0])],
        'outputs': [{'name': 'Vector', 'type': 'VECTOR'}]}
    g['nodes']['tex']['inputs'][0]['link'] = ['map', 0]


def _t1_group(sc):
    """A Diffuse BSDF inside a node group."""
    from . import test_r255_principled as PT
    _matte(sc)
    inner = {'nodes': {
        'd': PT._diffuse('d', (0.3, 0.7, 0.4, 1.0)),
        'go': {'id': 'go', 'bl_idname': 'NodeGroupOutput', 'props': {},
               'inputs': [PT._sk('BSDF', 'SHADER', None, ['d', 0])],
               'outputs': []}},
        'group_output': 'go', 'output': None}
    grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
           'group': inner, 'inputs': [],
           'outputs': [{'name': 'BSDF', 'type': 'SHADER'}]}
    sc.materials[2].graph = PT._out({'grp': grp}, ['grp', 0])


def _t1_one_material(sc):
    _matte(sc)
    sc.mesh.mat_index = None
    sc.materials[:] = sc.materials[:1]
    sc.materials[0].graph = None


def _t1_spare_material(sc):
    """A fourth material that no triangle wears."""
    _matte(sc)
    sc.materials.append(Material(name='Spare', index=3, model='LAMBERT',
                                 specular_level=0.0))


def _t1_ambient_beside(sc):
    _t1_three_lamps(sc)
    _add_lamp(sc, type='AMBIENT', name='Amb', color=(0.2, 0.2, 0.3),
              energy=1.0)


def _t1_colour_no_shadow(sc):
    _matte(sc)
    _lamp(sc, 'Fill').shadow = 'NONE'
    _lamp(sc, 'Fill').shadow_color = (0.2, 0.1, 0.3)


def _t1_wax_unscattered(sc):
    """A BI material node whose Subsurface Scattering panel is on, in a
    scene whose own switch is off: no tree is built, and none is read."""
    _matte(sc)
    wax = _bi_wax(True)
    wax.graph['nodes']['bi']['inputs'][2]['default'] = 0.0       # Spec
    wax.index, wax.name = 1, 'Wax'
    sc.materials[1] = wax


def _t1_hemi_diffuse_only(sc):
    _matte(sc)
    for m in sc.materials:
        m.specular_level = 0.8
    _add_lamp(sc, type='HEMI', name='Dome', direction=(0.2, -0.3, -1.0),
              color=(0.5, 0.6, 0.9), energy=1.5, diffuse_only=True)


def _t1_black_specular(sc):
    _matte(sc, 'PHONG', 0.5)
    for m in sc.materials:
        m.specular = (0.0, 0.0, 0.0)


def _t1_area_phong(sc):
    _t1_spot_area(sc)
    _matte(sc, 'PHONG')


def _t1_shadeless(sc):
    _matte(sc)
    sc.materials[1].shadeless = True


def _t1_constant(sc):
    _matte(sc)
    sc.materials[2].model = 'CONSTANT'


#: looks in which a corner IS lit by which corners are lit with it, under
#: Two-Sided Lighting off: nothing is held, the one bake's batches are the
#: frame's own, and every one of them is baked (t2 refuses each with it on)
T1_ONE_SIDED = [
    ("a lamp's Shadow Colour", '_t2_shadow_colour', {}),
    ("a lamp's Shadow Density of 2", '_t2_density', {}),
    ('a Brilliance of 0', '_t2_brilliance', {}),
    ('the GX diffuse function None', lambda sc: _t2_console(
        2, True, console='GAMECUBE', gc_diffuse_fn='NONE')(sc), {}),
    ('a Model 3 polygon with its sun clamp off', lambda sc: _t2_console(
        2, True, console='MODEL3', m3_sun_clamp=False)(sc), {}),
    ('a Shadows Only material under a forced model', '_t2_shadows_only',
     dict(force_model='GOURAUD', transparency='SORTED')),
    ('a Translucency below zero', '_t2_translucency', {}),
    ('a lamp of endless power', '_t2_endless_lamp', {}),
]


def _t1_one_sided():
    def named(prep):
        return (lambda sc: globals()[prep](sc)) if isinstance(prep, str) \
            else prep
    return [(f'Two-Sided Lighting off, {label}', named(prep),
             dict(kw, two_sided_lighting=False))
            for label, prep, kw in T1_ONE_SIDED]


T1_LOOKS = _t1_models() + _t1_one_sided() + [
    ('a Light Limit by Nearest that drops none, an ambient lamp beside it',
     _t1_ambient_beside, dict(max_lights=3, light_limit_mode='NEAREST')),
    ('a Shadow Colour on a lamp that casts no shadow',
     _t1_colour_no_shadow, {}),
    ('a BI material that scatters, in a scene with Subsurface Scattering '
     'off', _t1_wax_unscattered, dict(sss=False, force_model='GOURAUD')),
    ('a Hemi lamp that is Diffuse Only', _t1_hemi_diffuse_only, {}),
    ('a black Specular colour at Specular Level 0.5', _t1_black_specular,
     {}),
    ('a Spot and an Area lamp over Phong at Specular Level 0',
     _t1_area_phong, {}),
    ('a Shadeless Ball', _t1_shadeless, {}),
    ('a Constant Box', _t1_constant, {}),
    # (a Translucency ABOVE zero: the loop never leaves a lamp out of
    # such a batch for not being faced, so nothing is spared and nothing
    # is refused -- t2 has the one below zero)
    ('a Translucency above zero, a lamp inside the Box',
     lambda sc: (_ball_master(sc, model='TRANSLUCENT', mi=2,
                              Translucency=0.5), _lamp_in_the_box(sc)),
     {}),
    # (the proof of the lamps calls a NaN that was a NaN no difference)
    ('an Ambient level that is no number',
     lambda sc: _ball_master(sc, model='LAMBERT', Ambient=float('nan')),
     {}),
    ('the Super FX plot on a fixed palette', _t1_plot,
     dict(palette_mode='EGA16', palette_size=16)),
    ('a Hemi lamp with no specular lobe', _t1_hemi, {}),
    ('a Hemi lamp over Specular Level 0', _t1_hemi_dark, {}),
    ('a Spot and an Area lamp', _t1_spot_area, {}),
    ('a negative lamp, an Only Shadow lamp, a linked lamp', _t1_flags, {}),
    ('sized lamps on soft shadow maps', _t1_soft_map,
     dict(shadow_samples=4)),
    ('traced shadows of one ray', _t1_ray_hard,
     dict(shadow_default='PER_LIGHT')),
    ('no shadows', _matte, dict(shadows=False)),
    ('Two-Sided Lighting off', _matte, dict(two_sided_lighting=False)),
    ('Normal Source: Face', _matte, dict(normal_source='FACE')),
    ('a light clamp, the highlight in linear', lambda sc: _matte(sc, 'PHONG'),
     dict(light_clamp=0.6, specular_in_gamma=False, clamp_specular=False)),
    ('the axis viewer at Specular Level 0', lambda sc: _matte(sc, 'PHONG'),
     dict(specular_viewer='AXIS')),
    ('a Light Limit that drops a lamp by Brightest', _t1_three_lamps,
     dict(max_lights=2, light_limit_mode='BRIGHTEST')),
    ('a Light Limit that drops a lamp by First', _t1_three_lamps,
     dict(max_lights=1, light_limit_mode='FIRST')),
    ('a Light Limit by Nearest that drops none', _t1_three_lamps,
     dict(max_lights=3, light_limit_mode='NEAREST')),
    ('Principled BSDFs at Specular 0', _t1_principled, {}),
    ('Halcyon Shaders with textured levels', _t1_master, {}),
    ('a normal map on the Ball', _t1_normal_map, {}),
    ('a Texture Coordinate node by its UV', _t1_coords, {}),
    ('a Diffuse BSDF inside a node group', _t1_group, {}),
    ('a mesh of one material', _t1_one_material, {}),
    ('a material no triangle wears', _t1_spare_material, {}),
]


def _same_bytes(a, b):
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def test_t1_a_corner_light_free_of_the_eye_is_two_lights_and_a_choice():
    cams = CAMS_ROUND + _cams_seeded(6)
    turned_somewhere = 0
    for label, prep, kw in T1_LOOKS:
        for rate in ('VERTEX', 'FACE'):
            try:
                st = _settings(shading_rate=rate, **kw)
                sc = _scene(st)
                prep(sc)
                at = _corner_rig(sc, st)
                jobs = [(name, at(pos)) for name, pos in cams]
                job0 = jobs[0][1]
                bad, seen, moved = [], 0, False
                for mi in range(len(sc.materials)):
                    r = _corner_rate(sc, st, mi)
                    if r == 'PIXEL':
                        continue
                    sides, why = R.corner_light_sides(job0, mi, r, st)
                    if sides is None:
                        bad.append(f"'{sc.materials[mi].name}' refused: "
                                   f'{why}')
                        continue
                    seen += 1
                    first = None
                    for name, job in jobs:
                        want = R.vertex_light_corners(job, mi, r, st)
                        got = sides.corners(job.eye)
                        if not _same_bytes(want, got):
                            bad.append(
                                f"'{sc.materials[mi].name}' from {name}: "
                                f'{int(np.any(want != got, axis=1).sum())} '
                                'corners differ')
                        first = want if first is None else first
                        moved = moved or not _same_bytes(want, first)
                check(f'{label}, {rate} rate: the choice per corner is the '
                      'light a frame at that camera computes, byte for '
                      f'byte ({seen} materials, {len(jobs)} cameras)',
                      seen > 0 and not bad, '; '.join(bad[:3]))
                turned_somewhere += bool(moved)
            except Exception:                                   # noqa: BLE001
                check(f'{label}, {rate} rate: runs', False,
                      traceback.format_exc())
    check('... and the cameras do turn normals: in most looks the light '
          'differs from one camera to another (a test that compared one '
          'light with itself would pass everything above)',
          turned_somewhere >= len(T1_LOOKS), f'{turned_somewhere} looks')

    # ---- more samples than one shading batch holds, on one thread and on
    #      four: the bake's batches arrive in the samples' own order
    for threads in (1, 4):
        st = _settings(shading_rate='VERTEX')
        sc = _dense_scene(st)
        _matte(sc)
        st.threads = threads
        at = _corner_rig(sc, st)
        job0 = at(CAM_A)
        sides, why = R.corner_light_sides(job0, 1, 'VERTEX', st)
        n = 0 if sides is None else int(sides.N.shape[0])
        ok = sides is not None and n > R.MIN_CHUNK
        for name, pos in CAMS_ROUND[2:6]:
            job = at(pos)
            ok = ok and _same_bytes(R.vertex_light_corners(job, 1, 'VERTEX',
                                                           st),
                                    sides.corners(job.eye))
        check(f'{n} samples in more than one batch, {threads} thread'
              f"{'s' if threads > 1 else ''}: the same", ok, str(why))

    # ---- the flip the choice makes is the flip the frame makes, and the
    #      loop's second statement of it turns nothing
    rng = np.random.default_rng(7)
    N = raster_unit(rng.normal(size=(4096, 3)).astype(np.float32))
    V = raster_unit(rng.normal(size=(4096, 3)).astype(np.float32))
    N[:64] = V[:64] * np.float32(1e-20)             # dots at and round zero
    from ..core import mathx as MX
    once = np.where((MX.dot(N, V) < 0.0)[:, None], -N, N)
    check('a normal turned toward the eye is never turned a second time '
          '(light_surface states the flip twice)',
          not bool((MX.dot(once, V) < 0.0).any())
          and bool((MX.dot(N, V) < 0.0).any()))


def raster_unit(a):
    from ..core import mathx as MX
    return np.asarray(MX.normalize(a), np.float32)


# ---- t2: every refusal, by its name, and that the name is one that matters


class _silenced:
    """The verdict with nothing to say: corner_light_sides then bakes
    whatever it is handed, which is how a row below shows what its
    refusal is keeping out of the picture. The frame's and the batches'
    gates answer None, the watch keeps every batch whatever material and
    scatter tree it came with, and no lamp is proven: the loop takes its
    whole-batch shortcuts as a frame does. `proof=True` leaves the proof
    of the lamps standing, alone."""

    def __init__(self, proof=False):
        self.proof = proof

    def __enter__(self):
        self.saved = (R.corner_light_eye, R.corner_batch_eye,
                      R._LampProof, R._CornerWatch)
        R.corner_light_eye = lambda *a, **k: None
        R.corner_batch_eye = lambda *a, **k: None
        if not self.proof:
            R._LampProof = lambda *_a: None

        class Quiet(self.saved[3]):
            def __call__(self, surf, model, ctx, mat, sss):
                if not R._batch_unlit(surf, model):
                    self.lit = True
                self.mat = mat
                self._keep(ctx, mat)
        R._CornerWatch = Quiet
        return self

    def __exit__(self, *exc):
        (R.corner_light_eye, R.corner_batch_eye, R._LampProof,
         R._CornerWatch) = self.saved


def _node(nid, idn, ins=(), outs=('Value',), **props):
    from . import test_r255_principled as PT
    return {'id': nid, 'bl_idname': idn, 'props': dict(props),
            'inputs': [PT._sk(*i) for i in ins],
            'outputs': [{'name': o, 'type': 'VALUE'} for o in outs]}


def _ball_master(sc, *nodes, model='GOURAUD', mi=1, **socks):
    """The Ball (or material `mi`) in a Halcyon Shader at Specular Level 0
    (`socks` sets or links a socket), every other material matte."""
    from . import test_r255_principled as PT
    _matte(sc)
    sc.materials[mi].graph = PT._tree(_master_node(model=model, **socks),
                                      *nodes)
    sc.materials[mi].model = model


def _lamp_in_the_box(sc):
    """A lamp INSIDE the Box: no face of it faces the lamp by its normal
    as it stands, every face does by its normal turned. From outside, the
    faces toward the camera stand and the far ones are turned, so the two
    kinds are lit together -- which is where a lamp the light loop skips
    for one batch and keeps for another shows."""
    _add_lamp(sc, type='POINT', name='Inside', position=(1.4, -0.4, 0.9),
              color=(1.0, 0.8, 0.5), energy=300.0, shadow='NONE')


def _t2_nearest(sc):
    _matte(sc)
    _add_lamp(sc, type='POINT', name='Third', position=(-4.0, -3.0, 2.0),
              color=(1.0, 0.3, 0.2), energy=700.0, shadow='NONE')
    _add_lamp(sc, type='POINT', name='Fourth', position=(-3.5, 4.0, 3.0),
              color=(0.2, 1.0, 0.3), energy=700.0, shadow='NONE')


def _t2_soft_ray(sc):
    _matte(sc)
    lamp = _lamp(sc, 'Fill')
    lamp.shadow, lamp.radius, lamp.shadow_samples = 'RAY', 0.5, 4


def _t2_shadow_colour(sc):
    _matte(sc)
    _lamp(sc, 'Key').shadow_color = (0.2, 0.1, 0.3)


def _t2_env_hole(sc):
    _matte(sc)
    sc.materials[1].blend_mode = 'ENV_HOLE'


def _t2_sss(sc):
    _matte(sc)
    sc.materials[1] = _bi_wax(True)


_LW = ('lw', 'ShaderNodeLayerWeight',
       (('Blend', 'VALUE', 0.5), ('Normal', 'VECTOR', [0, 0, 0])),
       ('Fresnel', 'Facing'))
_TC = ('tc', 'ShaderNodeTexCoord', (),
       ('Generated', 'Normal', 'UV', 'Object', 'Camera', 'Window',
        'Reflection'))
_GEO = ('geo', 'ShaderNodeNewGeometry', (),
        ('Position', 'Normal', 'Tangent', 'True Normal', 'Incoming',
         'Parametric', 'Backfacing', 'Pointiness', 'Random Per Island'))


def _t2_layer_weight(sc):
    _ball_master(sc, _node(*_LW), Ambient=['lw', 1])


def _t2_reflection_coords(sc):
    _ball_master(sc, _node(*_TC), Ambient=['tc', 6])


def _t2_camera_coords(sc):
    _ball_master(sc, _node(*_TC), Diffuse_Level=['tc', 4])


def _t2_incoming(sc):
    _ball_master(sc, _node(*_GEO), Ambient=['geo', 4])


def _t2_camera_data(sc):
    _ball_master(sc, _node('cam', 'ShaderNodeCameraData', (),
                           ('View Vector', 'View Z Depth', 'View Distance')),
                 Diffuse_Level=['cam', 2])


def _t2_to_camera(sc):
    _ball_master(
        sc, _node(*_GEO),
        _node('vt', 'ShaderNodeVectorTransform',
              (('Vector', 'VECTOR', [0, 0, 0], ['geo', 1]),), ('Vector',),
              vector_type='NORMAL', convert_from='WORLD',
              convert_to='CAMERA'),
        Ambient=['vt', 0])


def _t2_wire_pixels(sc):
    # a width that a face centre of the Ball is inside from the resting
    # camera and outside from closer (at a VERTEX the distance to the
    # nearest edge is zero: the wire covers it at any width). Lambert:
    # a Gouraud master is lit at its vertices whatever the scene's rate
    _ball_master(sc, _node('wire', 'ShaderNodeWireframe',
                           (('Size', 'VALUE', 0.2),), ('Fac',),
                           use_pixel_size=True),
                 model='LAMBERT', Ambient=['wire', 0])


def _t2_in_a_group(sc):
    from . import test_r255_principled as PT
    inner = {'nodes': {
        'lw': _node(*_LW),
        'go': {'id': 'go', 'bl_idname': 'NodeGroupOutput', 'props': {},
               'inputs': [PT._sk('Value', 'VALUE', 0.0, ['lw', 1])],
               'outputs': []}},
        'group_output': 'go', 'output': None}
    grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
           'group': inner, 'inputs': [],
           'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    _ball_master(sc, grp, Ambient=['grp', 0])


def _t2_unknown_node(sc):
    _ball_master(sc, _node('new', 'ShaderNodeFromNextYear',
                           (('Value', 'VALUE', 0.4),)),
                 Ambient=['new', 0])


def _t2_highlight(sc):
    _matte(sc)
    sc.materials[1].model = 'PHONG'
    sc.materials[1].specular_level = 0.9


def _t2_gloss(sc):
    _matte(sc, 'PHONG')
    sc.materials[1].glossiness = -2.0


def _t2_model(name):
    def prep(sc):
        _matte(sc)
        sc.materials[1].model = name
        sc.materials[1].specular_level = 0.6
    return prep


def _t2_hemi(sc):
    _matte(sc)
    sc.materials[1].specular_level = 0.8
    _add_lamp(sc, type='HEMI', name='Dome', direction=(0.2, -0.3, -1.0),
              color=(0.5, 0.6, 0.9), energy=1.5)


def _t2_console(mi=1, inside=False, **props):
    def prep(sc):
        from . import test_r252_console as CT
        from . import test_r255_principled as PT
        _matte(sc)
        sc.materials[mi].graph = CT.console_graph(
            dict(props), [PT._sk('Specular Level', 'VALUE', 0.0)])
        if inside:
            _lamp_in_the_box(sc)
    return prep


def _t2_brilliance(sc):
    _ball_master(sc, mi=2, Brilliance=0.0)
    _lamp_in_the_box(sc)


def _t2_shadows_only(sc):
    """A BI material node with Shadows Only on the Box, under a forced
    model (the node's own BI matrix is refused for its view term)."""
    _matte(sc)
    wax = _bi_wax(False)
    node = wax.graph['nodes']['bi']
    node['props']['shadow_only'] = True
    node['inputs'][2]['default'] = 0.0               # Spec
    wax.index, wax.name = 2, 'Catcher'
    sc.materials[2] = wax
    _lamp_in_the_box(sc)


def _t2_density(sc):
    _matte(sc)
    _lamp(sc, 'Key').shadow_density = 2.0


def _t2_translucency(sc):
    _ball_master(sc, model='TRANSLUCENT', mi=2, Translucency=-0.5)
    _lamp_in_the_box(sc)


def _t2_endless_lamp(sc):
    _matte(sc)
    _lamp_in_the_box(sc)
    _lamp(sc, 'Inside').energy = float('inf')


def _t2_sss_elsewhere(sc):
    """The Floor scatters, and every material carries the index the
    exporter left on all of them through 1.92: 0. shade_batch found a
    scatter tree by that index then, so the Ball and the Box were lit
    through the Floor's; it reads the tree by the place it shades at."""
    _matte(sc)
    wax = _bi_wax(True)
    wax.name = 'Wax'
    sc.materials[0] = wax
    for m in sc.materials:
        m.index = 0


def _sss_prepared(job, sc, st):
    """What render() does for every frame before a pixel shades."""
    R._sss_prepare(sc, st, job, job.view, W, H)


def _t2_huge_specular(sc):
    _matte(sc, 'PHONG')
    sc.materials[1].specular = (1e30, 1e30, 1e30)


def _t2_huge_multi(sc):
    _matte(sc, 'MULTI_LAYER')
    sc.materials[1].specular = (3e38, 3e38, 3e38)
    sc.materials[1].glossiness = 2.0


def _t2_shadeless_view(sc):
    """A Shadeless Ball whose colour is a Layer Weight: no lamp, no fog --
    and the eye, through its graph."""
    _ball_master(sc, _node(*_LW), model='LAMBERT', Ambient=['lw', 1],
                 Diffuse_Level=['lw', 1])
    sc.materials[1].shadeless = True


def _t2_density_below(sc):
    _matte(sc)
    _lamp(sc, 'Key').shadow_density = -0.5


def _t2_no_index(sc):
    """A mesh that carries no material index shades every triangle with
    material 0, whichever material is asked about."""
    _matte(sc)
    sc.mesh.mat_index = None
    sc.materials[0].graph = __import__(
        'halcyon.tests.test_r255_principled',
        fromlist=['_tree'])._tree(
            _master_node(model='LAMBERT', Ambient=['lw', 1]), _node(*_LW))
    sc.materials[0].model = 'LAMBERT'


def _t2_last_index(sc):
    """Triangles whose index is -1 shade with the LAST material (the
    frame's own list lookup), here the Box."""
    _ball_master(sc, _node(*_LW), model='LAMBERT', mi=2, Ambient=['lw', 1])
    idx = np.asarray(sc.mesh.mat_index)
    sc.mesh.mat_index = np.where(idx == 2, -1, idx).astype(np.int32)


T2_ROWS = [
    # ---- the frame
    ('fog', _matte, dict(fog=True), 'fog (a corner is fogged', True),
    ('radiosity', _matte, dict(radiosity=True), 'radiosity (', True),
    ('ambient occlusion', _matte, dict(ambient_occlusion=True),
     'ambient occlusion (', True),
    ('a Light Limit that drops a lamp by Nearest', _t2_nearest,
     dict(max_lights=2, light_limit_mode='NEAREST'),
     'Light Limit 2 by Nearest', True),
    ('a traced shadow of four rays', _t2_soft_ray,
     dict(shadow_default='PER_LIGHT'), "the soft traced shadow of 'Fill'",
     True),
    ("a lamp's Shadow Colour", _t2_shadow_colour, {},
     "the Shadow Colour of 'Key'", True),
    ('an Env hole', _t2_env_hole, {}, 'an Env hole', True),
    ('BI subsurface scattering', _t2_sss, {}, 'subsurface scattering',
     None),
    # ---- the node graph
    ('a Layer Weight node on the Ambient level', _t2_layer_weight, {},
     'its node graph holds a Layer Weight node', True),
    ("a Texture Coordinate node's Reflection output",
     _t2_reflection_coords, {},
     "a Texture Coordinate node's Reflection output", True),
    ("a Texture Coordinate node's Camera output", _t2_camera_coords, {},
     "a Texture Coordinate node's Camera output", True),
    ("a Geometry node's Incoming output", _t2_incoming, {},
     "a Geometry node's Incoming output", True),
    ('a Camera Data node', _t2_camera_data, {}, 'a Camera Data node',
     True),
    ('a Vector Transform to Camera space', _t2_to_camera, {},
     'a Vector Transform node to or from Camera space', True),
    ('a Wireframe node in Pixel Size', _t2_wire_pixels, {},
     'a Wireframe node in Pixel Size', 'FACE'),
    ('a Layer Weight node inside a node group', _t2_in_a_group, {},
     'a Layer Weight node inside a node group', True),
    ('a node type nobody has listed', _t2_unknown_node, {},
     'a ShaderNodeFromNextYear node, which is not on the list', None),
    ('a Shadeless material whose colour is a Layer Weight',
     _t2_shadeless_view, {}, 'its node graph holds a Layer Weight node',
     True),
    # ---- the surface
    ('a Phong highlight at Specular Level 0.9', _t2_highlight, {},
     "the PHONG model's highlight", True),
    ('a Glossiness below zero', _t2_gloss, {}, "the PHONG model's highlight",
     True),
    ('the Oren-Nayar model', _t2_model('OREN_NAYAR'), {},
     "the OREN_NAYAR shading model's view term", True),
    ('the Minnaert model', _t2_model('MINNAERT'), {},
     "the MINNAERT shading model's view term", True),
    ('the Cook-Torrance model', _t2_model('COOK_TORRANCE'), {},
     "the COOK_TORRANCE shading model's view term", True),
    ('the Anime cel shading', _t2_model('ANIME'), {},
     'the ANIME cel shading', True),
    ('the Mega Drive shadow / highlight class', _t2_model('MEGA_DRIVE_SH'),
     {}, "the MEGA_DRIVE_SH shading model's view term", None),
    ("a Hemi lamp's highlight", _t2_hemi, {}, "a Hemi lamp's highlight",
     True),
    ('sheen', lambda sc: _ball_master(sc, Sheen=0.8), {}, 'sheen (', True),
    # (the layer is scaled by the Specular Level: Lambert keeps one and
    # draws no highlight with it)
    ('a Fresnel layer', lambda sc: _ball_master(
        sc, model='LAMBERT', Specular_Level=0.5, Fresnel=0.8), {},
     'a Fresnel layer', True),
    ('a rim light', lambda sc: _ball_master(sc, Rim_Amount=0.8), {},
     'a rim light', True),
    ('a matcap', lambda sc: _ball_master(
        sc, Matcap=(0.9, 0.4, 0.1, 1.0), Matcap_Blend=0.5), {},
     'a matcap', None),
    ('a reflection of the world', lambda sc: _ball_master(sc, Reflection=0.6),
     dict(env_reflection=True), 'a reflection (', True),
    ('an Edge Opacity', lambda sc: _ball_master(sc, Edge_Opacity=0.2),
     dict(transparency='SORTED'), 'an Edge Opacity', True),
    # ---- a corner that is lit by which corners are lit with it (the Box,
    #      with a lamp inside it)
    ('a Brilliance of 0', _t2_brilliance, {}, 'a Brilliance of 0 or less',
     True, 2),
    ('the GX diffuse function None', _t2_console(
        2, True, console='GAMECUBE', gc_diffuse_fn='NONE'), {},
     'the GX diffuse function Sign or None', True, 2),
    ('the GX diffuse function Sign', _t2_console(
        2, True, console='GAMECUBE', gc_diffuse_fn='SIGN'), {},
     'the GX diffuse function Sign or None', True, 2),
    ('a Model 3 polygon with its sun clamp off', _t2_console(
        2, True, console='MODEL3', m3_sun_clamp=False), {},
     'a Model 3 polygon with its sun clamp off', True, 2),
    ('a Shadows Only material under a forced model', _t2_shadows_only,
     dict(force_model='GOURAUD', transparency='SORTED'),
     'a Shadows Only material', True, 2),
    ("a lamp's Shadow Density of 2", _t2_density, {},
     "the Shadow Density of 'Key', 2", 'FACE'),
    # (outside 0 .. 1 at either end, as the line says: below 0 a shadow
    # is brighter than the light, which is nothing the loop leaves out
    # -- refused for being where nobody has looked)
    ("a lamp's Shadow Density below 0", _t2_density_below, {},
     "the Shadow Density of 'Key', -0.5", None),
    # (these two have no name of their own: the proof of the lamps
    # refuses them by the lamp)
    ('a Translucency below zero', _t2_translucency, {},
     'on a corner that faces away from it', True, 2),
    ('a lamp of endless power', _t2_endless_lamp, {},
     "the light of 'Inside' on a corner that faces away from it", True, 2),
    # ---- a highlight that Specular Level 0 does not take out: zero
    #      times an overflow is no number, and an overflow follows the eye
    ('a Specular colour of 1e30 at Specular Level 0, lit in linear',
     _t2_huge_specular, dict(specular_in_gamma=False),
     "the PHONG model's highlight", True),
    ('a Multi-Layer Specular colour of 3e38 at Specular Level 0',
     _t2_huge_multi, {}, "the MULTI_LAYER model's highlight", True),
    # (a black Specular colour takes the highlight out the moment it is
    # multiplied in -- when what it multiplies is a number. It is no
    # number only from where the lobe points over a grazing light, which
    # no camera of the round stands in: the gates below show the two eyes)
    ('a black Specular colour under a Soften of 3e38',
     lambda sc: _ball_master(sc, model='MULTI_LAYER', Specular_Level=0.5,
                             Specular_Color=(0.0, 0.0, 0.0, 1.0),
                             Soften=3e38),
     {}, "the MULTI_LAYER model's highlight", None),
    # (no proof beside it: a traced reflection shades the points its rays
    # hit, and a bake that lights other points than its own is refused
    # with the verdict silenced too)
    ('a traced reflection', lambda sc: _ball_master(sc, Reflection=0.6),
     dict(raytrace=True, env_reflection=False), 'a reflection (', None),
    # ---- the material the frame shades with is the one that is read
    ('a mesh with no material index, asked about material 1',
     _t2_no_index, {}, 'its node graph holds a Layer Weight node', True),
    ('triangles of index -1, which shade with the last material',
     _t2_last_index, {}, 'its node graph holds a Layer Weight node', True,
     -1),
]


def _frame_corners(job, sc, st):
    """Every material's corner light, in the order a frame makes them:
    {material: light} (a frame's lights share the job's random stream)."""
    out = {}
    for mi in range(len(sc.materials)):
        r = _corner_rate(sc, st, mi)
        if r != 'PIXEL':
            out[mi] = R.vertex_light_corners(job, mi, r, st)
    return out


def test_t2_the_verdict_names_what_else_follows_the_eye():
    cams = CAMS_ROUND + _cams_seeded(4) + (
        ('close above the Ball', (-1.3, 0.2, 2.6)),)
    for row in T2_ROWS:
        label, prep, kw, expect, matters = row[:5]
        mi = row[5] if len(row) > 5 else 1
        hook = row[6] if len(row) > 6 else None
        for rate in ('VERTEX', 'FACE'):
            try:
                st = _settings(shading_rate=rate, **kw)
                sc = _scene(st)
                prep(sc)
                rig = _corner_rig(sc, st)

                def at(pos, rig=rig, hook=hook, sc=sc, st=st):
                    job = rig(pos)
                    if hook is not None:
                        hook(job, sc, st)
                    return job
                job0 = at(CAM_A)
                # (a material index the list does not hold by that
                # number is shaded by the frame's own rule)
                slot = mi if 0 <= mi < len(sc.materials) else \
                    len(sc.materials) + mi
                r = _corner_rate(sc, st, slot)
                sides, why = R.corner_light_sides(job0, mi, r, st)
                check(f'{label}, {rate} rate: refused, by name',
                      sides is None and expect in str(why), str(why))
                if matters is None or matters not in (True, rate):
                    continue
                # what the refusal keeps out: every material baked as
                # a kit would bake them, one job, in the frame's order
                with _silenced(), np.errstate(all='ignore'):
                    job0 = at(CAM_A)
                    baked = R.corner_light_sides(job0, mi, r, st)[0]
                    apart = 0
                    for _name, pos in cams:
                        job = at(pos)
                        want = R.vertex_light_corners(job, mi, r, st) \
                            if mi != slot or sc.mesh.mat_index is None \
                            else _frame_corners(job, sc, st)[mi]
                        apart += not _same_bytes(
                            want, baked.corners(job.eye))
                check(f'{label}, {rate} rate: ... and rightly -- with the '
                      'verdict silenced, the choice is another light than '
                      'the frame computes', apart > 0,
                      f'from {apart} of {len(cams)} cameras')
            except Exception:                                   # noqa: BLE001
                check(f'{label}, {rate} rate: runs', False,
                      traceback.format_exc())

    # ---- what is NOT refused, beside what is: a node that reads the view
    #      and feeds nothing, the outputs of the same nodes that do not
    def stray(sc):
        _ball_master(sc, _node(*_LW))                 # wired to nothing

    def by_normal(sc):
        _ball_master(sc, _node(*_TC), _node(*_GEO), Ambient=['tc', 1],
                     Diffuse_Level=['geo', 6])        # Normal, Backfacing

    def to_object(sc):
        _ball_master(
            sc, _node(*_GEO),
            _node('vt', 'ShaderNodeVectorTransform',
                  (('Vector', 'VECTOR', [0, 0, 0], ['geo', 1]),),
                  ('Vector',), vector_type='NORMAL', convert_from='WORLD',
                  convert_to='OBJECT'),
            Ambient=['vt', 0])

    def wire_world(sc):
        _ball_master(sc, _node('wire', 'ShaderNodeWireframe',
                               (('Size', 'VALUE', 0.05),), ('Fac',),
                               use_pixel_size=False),
                     Ambient=['wire', 0])

    for label, prep in (
            ('a Layer Weight node that feeds nothing', stray),
            ("a Texture Coordinate node's Normal and a Geometry node's "
             'Backfacing', by_normal),
            ('a Vector Transform to Object space', to_object),
            ('a Wireframe node in world units', wire_world),
            ('a Console node with fixed shading and a highlight',
             _t2_console(console='MODEL3', m3_type='FIXED')),
            ('a GameCube node with the diffuse function Clamp',
             _t2_console(console='GAMECUBE'))):
        st = _settings(shading_rate='VERTEX')
        sc = _scene(st)
        prep(sc)
        at = _corner_rig(sc, st)
        r = _corner_rate(sc, st, 1)
        sides, why = R.corner_light_sides(at(CAM_A), 1, r, st)
        ok = sides is not None
        for _name, pos in cams:
            job = at(pos)
            ok = ok and _same_bytes(R.vertex_light_corners(job, 1, r, st),
                                    sides.corners(job.eye))
        check(f'{label}: not refused, and the choice is the light', ok,
              str(why))

    # ---- a scatter tree is its own material's, and no other's. (The
    #      light loop found a tree by the material's `index`, which the
    #      exporter left at 0 for every material: in Blender the Ball was
    #      lit through the tree of whatever stood first, and this verdict
    #      refused the Ball by the Floor's name. The loop reads the tree
    #      filed under the place it shades at now -- shade_batch's `mi` --
    #      and the verdict reads the material's own panel.)
    for rate in ('VERTEX', 'FACE'):
        st = _settings(shading_rate=rate)
        sc = _scene(st)
        _t2_sss_elsewhere(sc)
        rig = _corner_rig(sc, st)

        def at(pos, rig=rig, sc=sc, st=st):
            job = rig(pos)
            _sss_prepared(job, sc, st)      # as render() does, each frame
            return job
        job0 = at(CAM_A)
        sides0, why0 = R.corner_light_sides(job0, 0,
                                            _corner_rate(sc, st, 0), st)
        check(f'the Floor scatters and every index is 0, {rate} rate: one '
              "tree, under the Floor's place, and the Floor is refused by "
              'its own panel',
              sorted(job0.sss_trees) == [0] and sides0 is None
              and 'subsurface scattering (' in str(why0),
              f'{sorted(job0.sss_trees)} {why0}')
        r = _corner_rate(sc, st, 1)
        sides, why = R.corner_light_sides(at(CAM_A), 1, r, st)
        ok = sides is not None
        for _name, pos in cams:
            job = at(pos)
            ok = ok and _same_bytes(R.vertex_light_corners(job, 1, r, st),
                                    sides.corners(job.eye))
        check(f"... {rate} rate: the Ball reads no tree -- not refused, "
              "and the choice is the light the frame computes with the "
              "Floor's tree in the job", ok, str(why))

    # ---- the gates one by one, on a surface made by hand: each is the
    #      light loop's own test at the loop's own threshold
    from ..core import shading as SH

    def gate(model='LAMBERT', lamps=(), st=None, **fields):
        surf = SH.Surface(8)
        for k, v in fields.items():
            cur = getattr(surf, k, None)
            if isinstance(cur, np.ndarray):
                cur = cur.copy()
                cur[3] = v                         # ONE corner of the batch
                setattr(surf, k, cur)
            else:
                setattr(surf, k, v)
        return R.corner_batch_eye(NS(lights=list(lamps)), surf, model,
                                  st or _settings())

    hemi = NS(type='HEMI', affect_specular=True, diffuse_only=False)
    ramp = lambda inp: NS(ramp_dif={'input': inp}, ramp_spec=None,
                          light_group=None)
    sramp = lambda inp: NS(ramp_dif=None, ramp_spec={'input': inp},
                           light_group=None)
    one_side = _settings(two_sided_lighting=False)
    area = lambda **kw: NS(**dict(dict(
        type='AREA', affect_specular=True, diffuse_only=False,
        position=(0.0, 0.0, 4.0), direction=(0.0, 0.0, -1.0),
        area_size=(2.0, 1.0), area_x=(1.0, 0.0, 0.0),
        area_y=(0.0, 1.0, 0.0), area_shape='RECTANGLE', decay_end=25.0,
        area_gamma=1.0), **kw))
    rays = _settings(raytrace=True)
    no_env = _settings(env_reflection=False)
    for label, got, expect in (
            ('a surface with nothing on it', gate(), None),
            ('sheen at the loop\'s threshold', gate(sheen=1e-4), None),
            ('sheen above it', gate(sheen=1.1e-4), 'sheen'),
            ('a Fresnel layer', gate(fresnel=0.01), 'a Fresnel layer'),
            ('a rim light', gate(rim=0.01), 'a rim light'),
            ('a matcap', gate(matcap_blend=0.01), 'a matcap'),
            ('a ramp by Normal', gate(bi=ramp('NORMAL')),
             'a ramp by Normal'),
            ('a ramp by Shader', gate(bi=ramp('SHADER')), None),
            ('a mirror Fresnel', gate(bi_mir_fresnel=0.2),
             'a mirror Fresnel'),
            ('a transparency Fresnel', gate(bi_transp_fresnel=0.2),
             'a transparency Fresnel'),
            ('an Edge Opacity', gate(edge_opacity=0.5), 'an Edge Opacity'),
            ('Reflection where the world is reflected', gate(reflect=0.5),
             'a reflection'),
            ('Reflection where nothing reflects',
             gate(reflect=0.5, st=no_env), None),
            ('Reflection under ray tracing', gate(reflect=0.5, st=rays),
             'a reflection'),
            ('Reflection under ray tracing alone',
             gate(reflect=0.5, st=_settings(raytrace=True,
                                            env_reflection=False)),
             'a reflection'),
            ('a specular ramp by Normal', gate(bi=sramp('NORMAL')),
             'a ramp by Normal'),
            ('a specular ramp by Result under Lambert',
             gate(bi=sramp('RESULT')), None),
            ('an Opacity below 1 under ray tracing',
             gate(opacity=0.5, st=rays), 'a traced refraction'),
            ('an Opacity below 1 without it', gate(opacity=0.5), None),
            ('Lambert with a highlight nobody draws',
             gate(specular_level=0.9), None),
            ('... under a Hemi lamp', gate(specular_level=0.9, lamps=[hemi]),
             "a Hemi lamp's highlight"),
            ('... a Hemi lamp with no specular lobe',
             gate(specular_level=0.9, lamps=[NS(
                 type='HEMI', affect_specular=False, diffuse_only=False)]),
             None),
            ('... a Hemi lamp that is Diffuse Only',
             gate(specular_level=0.9, lamps=[NS(
                 type='HEMI', affect_specular=True, diffuse_only=True)]),
             None),
            ('Phong at Specular Level 0 at seven corners of eight',
             gate('PHONG', specular_level=0.3),
             "the PHONG model's highlight"),
            ('Phong at Specular Level 0',
             (lambda: (lambda s: R.corner_batch_eye(
                 NS(lights=[]), s, 'PHONG', _settings()))(
                     _dark_surface()))(), None),
            ('Phong at Specular Level 0 and a Glossiness past the bound',
             _dark_gate(glossiness=R.CORNER_GLOSS_MAX * 2.0),
             "the PHONG model's highlight"),
            ('... a Specular colour that is no number',
             _dark_gate(specular_nan=True), "the PHONG model's highlight"),
            ('... a Specular colour that takes the product of the '
             'factors past its bound',
             _dark_gate(specular=R.CORNER_CHAIN_MAX / 32.0),
             "the PHONG model's highlight"),
            ('... a Specular colour that keeps it just under',
             _dark_gate(specular=R.CORNER_CHAIN_MAX / 128.0), None),
            ('... a POV metallic that takes it past',
             _dark_gate(pov_metallic=R.CORNER_CHAIN_MAX / 64.0),
             "the PHONG model's highlight"),
            ('... a POV metallic that keeps it under',
             _dark_gate(pov_metallic=R.CORNER_CHAIN_MAX / 512.0), None),
            ('... a Soften and a Specular colour that take it past '
             'together, each within its own',
             _dark_gate(soften=R.CORNER_VALUE_MAX,
                        specular=R.CORNER_CHAIN_MAX / 64000.0),
             "the PHONG model's highlight"),
            ('... a Soften past the bound',
             _dark_gate(soften=R.CORNER_VALUE_MAX * 2.0),
             "the PHONG model's highlight"),
            ('... a Soften that is no number',
             _dark_gate(soften=float('nan')), "the PHONG model's highlight"),
            ('... a POV metallic that is no number',
             _dark_gate(pov_metallic=float('nan')),
             "the PHONG model's highlight"),
            ('... a Specular Level that is no number',
             _dark_gate(specular_level=float('nan')),
             "the PHONG model's highlight"),
            ('... a specular ramp by Shader (a blend with poles)',
             _dark_gate(bi=sramp('SHADER')), "the PHONG model's highlight"),
            ('... a specular ramp by Result',
             _dark_gate(bi=sramp('RESULT')), None),
            ('... under an Area lamp of an ordinary size',
             _dark_gate(lamps=[area()]), None),
            ('... under an Area lamp whose form factor has no bound to '
             'speak of (a Gamma of 12)',
             _dark_gate(lamps=[area(area_gamma=12.0)]),
             "the PHONG model's highlight"),
            ('... under that Area lamp when it is Diffuse Only',
             _dark_gate(lamps=[area(area_gamma=12.0, diffuse_only=True)]),
             None),
            ('Phong at Specular Level 0.5 and a black Specular colour',
             _dark_gate(black=True, level=0.5), None),
            ('... a black Specular colour and a Soften past the bound',
             _dark_gate(black=True, level=0.5,
                        soften=R.CORNER_VALUE_MAX * 2.0),
             "the PHONG model's highlight"),
            ('... a black Specular colour and a Soften that is no number',
             _dark_gate(black=True, level=0.5, soften=float('nan')),
             "the PHONG model's highlight"),
            ('... a black Specular colour and a Specular LEVEL of any '
             'size (it multiplies a zero that is already there)',
             _dark_gate(black=True, level=1e30), None),
            ('... a black Specular colour under a specular ramp by Shader',
             _dark_gate(black=True, level=0.5, bi=sramp('SHADER')), None),
            ('a DS toon material rides the DS light unit',
             _dark_gate(model='DS_TOON'), None),
            ('the GX diffuse function Sign',
             _dark_gate(model='GX_LIGHT', gx_diff_fn=1.0),
             'the GX diffuse function'),
            ('the sun clamp off', gate('SEGA_MODEL3', sun_clamp=0.0),
             'sun clamp off'),
            ('a Brilliance of 0', gate(brilliance=0.0), 'a Brilliance'),
            ('a Shadows Only surface', gate(shadows_only=1.0),
             'a Shadows Only material'),
            ('a Diffuse Level that is no number',
             gate(diffuse_level=float('nan')), 'a Brilliance'),
            # (nothing is held when nothing turns: the batches are the
            # frame's own, and these four are not asked)
            ('Two-Sided Lighting off: the GX diffuse function Sign',
             _dark_gate(model='GX_LIGHT', gx_diff_fn=1.0, st=one_side),
             None),
            ('Two-Sided Lighting off: the sun clamp off',
             gate('SEGA_MODEL3', sun_clamp=0.0, st=one_side), None),
            ('Two-Sided Lighting off: a Brilliance of 0',
             gate(brilliance=0.0, st=one_side), None),
            ('Two-Sided Lighting off: a Shadows Only surface',
             gate(shadows_only=1.0, st=one_side), None),
            ('Two-Sided Lighting off: a highlight is still a highlight',
             gate('PHONG', specular_level=0.3, st=one_side),
             "the PHONG model's highlight"),
            ('the Cartoon Shader', gate('CARTOON'), 'the CARTOON cel'),
            ('a model nobody listed', gate('WARD'),
             "the WARD shading model's view term")):
        check(f'the gate: {label}',
              (got is None) if expect is None
              else (got is not None and expect in got), str(got))

    # ---- why a black Specular colour asks for a Soften of an ordinary
    #      size: the highlight it multiplies, at one point under a
    #      grazing lamp, from where the lobe points and from beside it
    surf = SH.Surface(2)
    surf.specular[:] = 0.0
    surf.soften[:] = 3e38
    surf.glossiness[:] = 0.25
    Nn = np.tile(np.float32([0.0, 0.0, 1.0]), (2, 1))
    Ll = raster_unit(np.tile(np.float32([1.0, 0.0, 0.01]), (2, 1)))
    Vv = raster_unit(np.float32([[-1.0, 0.0, 0.01], [1.0, 0.0, 0.01]]))
    with np.errstate(all='ignore'):
        _dif, spec = SH.evaluate('MULTI_LAYER', surf, Nn, Ll, Vv)
    check('the gate: a black Specular colour under a Soften of 3e38 is no '
          'number from where the lobe points and zero from beside it (so '
          'a Soften is asked to be of an ordinary size)',
          bool(np.isnan(spec[0]).all()) and not np.any(spec[1] != 0.0),
          str(spec))
    surf = SH.Surface(8)
    surf.fixed_shade[:] = 1.0
    surf.specular_level[:] = 0.9
    surf.sheen[:] = 0.5
    check('the gate: fixed shading leaves the loop before a lamp is read, '
          'whatever the model and its highlight',
          R.corner_batch_eye(NS(lights=[]), surf, 'COOK_TORRANCE',
                             _settings()) is None)
    surf.reflect[:] = 0.5
    check('... and is still asked what shade_batch does after the loop',
          'a reflection' in str(R.corner_batch_eye(
              NS(lights=[]), surf, 'COOK_TORRANCE', _settings())))
    surf = SH.Surface(8)
    surf.fixed_shade[:4] = 1.0
    surf.specular_level[:] = 0.9
    check('... a batch that is only partly fixed is lit, and is asked',
          "the PHONG model's highlight" in str(R.corner_batch_eye(
              NS(lights=[]), surf, 'PHONG', _settings())))


def _dark_surface(level=0.0, black=False, **fields):
    from ..core import shading as SH
    surf = SH.Surface(8)
    surf.specular_level[:] = level
    if black:
        surf.specular[:] = 0.0
    for k, v in fields.items():
        cur = getattr(surf, k, None)
        if isinstance(cur, np.ndarray):
            cur = cur.copy()
            cur[3] = v
            setattr(surf, k, cur)
        else:
            setattr(surf, k, v)
    return surf


def _dark_gate(model='PHONG', specular_nan=False, lamps=(), st=None,
               **fields):
    surf = _dark_surface(**fields)
    if specular_nan:
        surf.specular[3, 1] = np.float32('nan')
    return R.corner_batch_eye(NS(lights=list(lamps)), surf, model,
                              st or _settings())


# ---- t3: the node tables, held to the evaluator

#: what a ShadeContext derives from the camera, by attribute: the tables
#: of core/nodeeval call a node eye-free when its evaluator reads none
EYE_ATTRS = ('I', 'depth', 'camera_pos', 'view_matrix', 'tri_lod',
             'wire_fields', 'cel_field', 'radiosity_field', 'job', 'scene',
             'bvh', 'backdrop', 'spot_fog', 'camera', 'eye')
#: what it carries of the SCREEN: absent at a corner whatever the camera
SCREEN_ATTRS = ('px', 'py', 'spx', 'spy', 'width', 'height', 'duv', 'dvv',
                'bump_fields', 'backfacing', 'is_camera_ray', 'ray_depth')
#: the eye-free nodes whose source does name one of those, and the gate
#: it stands behind: each is run below at a corner, under tripwires
GATED = {
    'ShaderNodeTexImage': 'its level road sits behind the footprint gate '
                          '(c.duv is None where there is no pixel)',
    'ShaderNodeBump': 'it returns the normal it was given where c.px is '
                      'None',
    'HALCYON_DitherNode': 'its threshold is zero where c.px is None',
    'HALCYON_MaxCoordsNode': 'its screen coordinates are filled only '
                             'where c.px is not None',
    'HALCYON_ImagineRoughnessNode': 'it returns the normal it was given '
                                    'where c.px is None',
}
#: node types with no row in any table: graph_eye refuses them for
#: having none. The first group names itself unsupported when evaluated
#: (a material that holds one has no pass on the card); the rest cast
#: rays or shade through another context and were left unread
UNLISTED = {
    'ShaderNodeBevel', 'ShaderNodeLightFalloff', 'ShaderNodeVolumeAbsorption',
    'ShaderNodeVolumeScatter', 'ShaderNodeVolumePrincipled',
    'HALCYON_VolumeNode', 'HALCYON_HaloNode', 'ShaderNodeVolumeCoefficients',
    'ShaderNodeVolumeInfo', 'ShaderNodeTexPointDensity',
    'ShaderNodeParticleInfo', 'ShaderNodePointInfo', 'ShaderNodeBsdfRayPortal',
    'ShaderNodeScript', 'ShaderNodeOutputAOV',
    'ShaderNodeAmbientOcclusion', 'HALCYON_LightMeterNode',
    'HALCYON_BlurNode',
}
GRAPH_EYE_OWN = {'ShaderNodeGroup', 'ShaderNodeVectorTransform',
                 'ShaderNodeWireframe'}


def _evaluator_reads(NE):
    """{function name: the eye / screen attributes its source reads, its
    helpers' included}: every function of core/nodeeval, read as text.

    An attribute read is `<name>.<attr>` or getattr(<name>, '<attr>') on
    anything (`ev.depth` is the evaluator's own recursion counter, and a
    texture's width is no screen's); a context handed to a function of
    another module counts as everything, by the function's name."""
    import inspect
    funcs = {n: f for n, f in vars(NE).items()
             if inspect.isfunction(f) and f.__module__ == NE.__name__}

    def text(f):
        src = inspect.getsource(f)
        src = re.sub(r'"""(?:.|\n)*?"""', '', src)
        return re.sub(r'#.*', '', src)

    src = {n: text(f) for n, f in funcs.items()}
    own = {}
    for n, t in src.items():
        got = set()
        for a in EYE_ATTRS + SCREEN_ATTRS:
            for m in re.finditer(r'(\w+)\.' + a + r'\b(?!\s*=[^=])', t):
                base = m.group(1)
                if a == 'depth' and base in ('ev', 'self'):
                    continue
                if a in ('width', 'height') and base in ('tex', 'img', 'lut'):
                    continue
                got.add(a)
            if re.search(r"getattr\(\s*\w+\s*,\s*'" + a + r"'", t):
                got.add(a)
        ctx_names = {'ctx'} | set(re.findall(
            r'(\w+)\s*=\s*ev\.ctx\b(?!\.)', t))
        for m in re.finditer(r'\b([A-Za-z_][\w.]*)\(([^()]*)\)', t):
            fn, args = m.group(1), m.group(2)
            if fn.split('.')[0] in funcs or fn in ('getattr', 'hasattr',
                                                   'isinstance', 'setattr'):
                continue
            for a in re.split(r'\s*,\s*', args):
                if a.strip() in ctx_names or a.strip() == 'ev.ctx':
                    got.add(f'the context handed to {fn}')
        own[n] = got
    calls = {n: {m for m in funcs if m != n
                 and re.search(r'\b' + re.escape(m) + r'\b', t)}
             for n, t in src.items()}

    def closure(n, seen):
        if n in seen:
            return set()
        seen.add(n)
        out = set(own[n])
        for m in calls[n]:
            out |= closure(m, seen)
        return out
    return {n: closure(n, set()) for n in funcs}, funcs


def _tripwired(NE, ctx):
    """`ctx` again as a context that keeps a list of the eye attributes
    read from it (`.read`), and still answers them."""
    wires = ('I', 'depth', 'camera_pos', 'view_matrix', 'tri_lod',
             'wire_fields', 'cel_field', 'radiosity_field', 'job', 'scene',
             'bvh', 'backdrop', 'spot_fog')

    def wire(name):
        def get(self):
            self.__dict__.setdefault('read', []).append(name)
            return self.__dict__.get('_w_' + name)

        def put(self, v):
            self.__dict__['_w_' + name] = v
        return property(get, put)
    cls = type('Tripwired', (NE.ShadeContext,), {w: wire(w) for w in wires})
    out = cls(ctx.n)
    for k, v in ctx.__dict__.items():
        setattr(out, k, v)
    out.__dict__['read'] = []
    return out


def test_t3_the_node_tables_are_held_to_the_evaluator():
    from ..core import nodeeval as NE
    from . import test_r255_principled as PT
    free, outs, readers = NE.EYE_FREE_NODES, NE.EYE_OUTPUTS, NE.EYE_READERS
    tables = [set(free), set(outs), set(readers), GRAPH_EYE_OWN, UNLISTED]
    every = set(NE.DISPATCH)
    named = set().union(*tables)
    check('every node type the evaluator knows is in a table, or is refused '
          'for having no row: a new node cannot arrive unread',
          every <= named, ', '.join(sorted(every - named)))
    check('... in ONE of them', sum(len(t) for t in tables) == len(named),
          ', '.join(sorted(n for n in named
                           if sum(n in t for t in tables) > 1)))
    check('... and the tables name no node the evaluator does not know',
          named <= every, ', '.join(sorted(named - every)))
    check(f'the eye-free list is most of the shelf ({len(free)} of '
          f'{len(every)} node types)', len(free) >= 200)

    # ---- (1) read from the source: no eye-free evaluator names the eye
    reads, funcs = _evaluator_reads(NE)
    eye, screen = set(EYE_ATTRS), set(SCREEN_ATTRS)
    bad, gated_seen = [], set()
    for idn in sorted(free):
        fn = NE.DISPATCH[idn]
        name = getattr(fn, '__name__', '')
        if idn == 'NodeMuted':
            # the one entry that is no named function: the evaluator's
            # own pass-through of an input, whatever the node was
            import inspect
            line = inspect.getsource(fn)
            if 'lambda ev, node: ev.fallback(node)' not in line:
                bad.append(f'NodeMuted is no longer the fallback: {line}')
            continue
        if name not in funcs:
            bad.append(f'{idn}: its evaluator is no function of nodeeval')
            continue
        got = reads[name]
        if idn in GATED:
            gated_seen.add(idn)
            continue
        if got:
            bad.append(f'{idn} ({name}) reads {sorted(got)}')
    check('no evaluator of an eye-free node, nor any helper it names, '
          'reads an attribute a context derives from the camera or the '
          'screen', not bad, '; '.join(bad[:4]))
    check('... but for the five that ask the screen behind a gate, which '
          'are run at a corner below', gated_seen == set(GATED)
          and all(reads[NE.DISPATCH[i].__name__] for i in GATED),
          str(sorted(set(GATED) ^ gated_seen)))
    quiet = [i for i in sorted(readers) if not (
        reads.get(getattr(NE.DISPATCH[i], '__name__', ''), set()) & eye
        or any(str(r).startswith('the context handed')
               for r in reads.get(getattr(NE.DISPATCH[i], '__name__', ''),
                                  ())))]
    check('every node listed as a reader does read the eye, or hands its '
          'context on (a row refuses a material: it must be true)',
          not quiet, ', '.join(quiet))
    for idn, (_label, names) in sorted(outs.items()):
        got = reads[NE.DISPATCH[idn].__name__]
        check(f'{idn} is in the by-output table because its evaluator '
              'does read the eye', bool(got & eye), str(sorted(got)))

    # ---- (2) run at a corner under tripwires
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    at = _corner_rig(sc, st)
    job = at(CAM_A)
    tri = np.nonzero(np.asarray(sc.mesh.mat_index) == 1)[0][:64]
    bary = np.zeros((tri.size, 3), np.float32)
    bary[np.arange(tri.size), np.arange(tri.size) % 3] = 1.0
    corner = job.context(tri, bary)                  # no pixel: a corner
    ran, tripped, raised = 0, [], 0
    for idn in sorted(free):
        ctx = _tripwired(NE, corner)
        ev = NE.GraphEvaluator({'nodes': {}}, ctx, job.textures)
        node = {'id': 't', 'bl_idname': idn, 'props': {}, 'inputs': [],
                'outputs': []}
        try:
            with np.errstate(all='ignore'):
                NE.DISPATCH[idn](ev, node)
            ran += 1
        except Exception:                                       # noqa: BLE001
            raised += 1
        if ctx.read:
            tripped.append(f'{idn}: {sorted(set(ctx.read))}')
    check('evaluated bare at a corner, no eye-free node touches a '
          'tripwire', not tripped, '; '.join(tripped[:4]))
    check(f'... and that ran the evaluators themselves ({ran} of '
          f'{len(free)}; {raised} want sockets a bare node has not)',
          ran >= len(free) - 12)

    def run(node, ctx, images=None, extra=()):
        nodes = {node['id']: node}
        for e in extra:
            nodes[e['id']] = e
        ev = NE.GraphEvaluator({'nodes': nodes}, ctx,
                               job.textures if images is None else images)
        with np.errstate(all='ignore'):
            return NE.DISPATCH[node['bl_idname']](ev, node)

    # the five behind a gate: silent at a corner, and the wire does trip
    # where there IS a pixel (so the silence above is the gate's)
    px = np.arange(tri.size, dtype=np.int64) % W
    py = np.arange(tri.size, dtype=np.int64) % H
    st_lod = _settings(shading_rate='VERTEX', tex_filter='TRILINEAR',
                       tex_lod_source='TRIANGLE')
    job_lod = _corner_rig(_scene(st_lod), st_lod)(CAM_A)
    tex_node = dict(PT._IMAGE)
    for label, j in (('at a corner', None), ('at a pixel', (px, py))):
        base = job_lod.context(tri, bary) if j is None else \
            job_lod.context(tri, bary, j[0], j[1])
        ctx = _tripwired(NE, base)
        run(tex_node, ctx, images=job_lod.textures)
        check(f'the Image Texture node under a mip filter, {label}: '
              + ('reads nothing of the eye' if j is None
                 else 'does read it (the depth of its level road), so '
                 'the silence at a corner is the footprint gate\'s'),
              (not ctx.read) if j is None else bool(ctx.read),
              str(sorted(set(ctx.read))))
    hgt = _node('h', 'ShaderNodeValue', (), ('Value',), value=0.3)
    bump = _node('b', 'ShaderNodeBump',
                 (('Strength', 'VALUE', 1.0), ('Distance', 'VALUE', 1.0),
                  ('Height', 'VALUE', 0.0, ['h', 0]),
                  ('Normal', 'VECTOR', [0, 0, 0])), ('Normal',))
    ctx = _tripwired(NE, corner)
    got = run(bump, ctx, extra=(hgt,))
    check('the Bump node at a corner hands back the normal it was given '
          'and reads nothing of the eye',
          not ctx.read and _same_bytes(np.asarray(got['Normal']),
                                       np.asarray(corner.N)),
          str(ctx.read))
    for idn in ('HALCYON_DitherNode', 'HALCYON_MaxCoordsNode',
                'HALCYON_ImagineRoughnessNode'):
        ctx = _tripwired(NE, corner)
        run({'id': 't', 'bl_idname': idn, 'props': {}, 'inputs': [],
             'outputs': []}, ctx)
        check(f'{idn} at a corner reads nothing of the eye', not ctx.read,
              str(ctx.read))

    # ---- (3) the by-output table, output by output, at two cameras
    far = at(CAM_FAR).context(tri, bary)
    near = at(CAM_A).context(tri, bary)
    for idn, (_label, names) in sorted(outs.items()):
        node = {'id': 't', 'bl_idname': idn, 'props': {}, 'inputs': [],
                'outputs': []}
        a, b = run(node, near), run(node, far)
        moved = {k for k in a if a[k] is not None and not _same_bytes(
            np.asarray(a[k], np.float32), np.asarray(b[k], np.float32))}
        check(f'{idn}: the outputs that follow the camera are the ones '
              f"the table names ({', '.join(sorted(names))})",
              moved == set(names), str(sorted(moved)))

    # ---- (4) the walk itself
    def master(**socks):
        return _master_node(**socks)

    lw = _node(*_LW)
    tc = _node(*_TC)
    g = PT._tree(master(), lw)
    check('a node that reads the eye and feeds nothing is no reason: the '
          'evaluator follows links', NE.graph_eye(g) is None)
    g = PT._tree(master(Ambient=['lw', 1]), lw)
    check('... wired in, it is', 'a Layer Weight node' in str(NE.graph_eye(g)))
    g = PT._tree(master(Ambient=['tc', 2]), tc)
    check("a Texture Coordinate node by its UV is none",
          NE.graph_eye(g) is None)
    tc2 = _node(*_TC)
    tc2['outputs'][6] = {'name': 'Mirror', 'identifier': 'Reflection',
                         'type': 'VECTOR'}
    g = PT._tree(master(Ambient=['tc', 6]), tc2)
    check('an output is known by its identifier too',
          "Reflection output" in str(NE.graph_eye(g)))
    g = PT._tree(master(Ambient=['tc', 9]), tc)
    check('a link to an output the node does not list is refused, not '
          'guessed', 'does not name' in str(NE.graph_eye(g)))
    grp = {'id': 'grp', 'bl_idname': 'ShaderNodeGroup', 'props': {},
           'inputs': [], 'outputs': [{'name': 'Value', 'type': 'VALUE'}]}
    g = PT._tree(master(Ambient=['grp', 0]), grp)
    check('a group node with no tree is the evaluator\'s pass-through',
          NE.graph_eye(g) is None)
    check('no graph, no reason', NE.graph_eye(None) is None
          and NE.graph_eye({'nodes': {}, 'output': 'out'}) is None)


# ---- t5: random scenes. The two generators the verdict was hunted with
#      (21,000 and 30,000 scenes in the write-up's run: no corner light
#      under the verdict was another light from any camera). The suite
#      runs a seeded slice of each; T5_SEEDS says how many

T5_SEEDS = 120

_T5_SOCKETS = {
    'Ambient': (0.0, 0.5, 1.0), 'Anisotropic Rotation': (0.0, 0.3),
    'Anisotropy': (0.0, 0.5), 'Backface Mix': (0.0, 0.6),
    'Brilliance': (1.0, 1.0, 2.0, 0.5), 'Bump Strength': (1.0, 0.4),
    'Crand': (0.0, 0.3), 'Diffuse Level': (1.0, 0.0, 1.6),
    'Edge Opacity': (1.0, 1.0, 1.0, 0.3), 'Fog Bank': (0.0, 0.4),
    'Fog Bias': (0.0, 0.2), 'Fog Burn-Through': (0.0, 0.5),
    'Fresnel': (0.0, 0.0, 0.0, 0.7), 'Fresnel Power': (3.0, 1.0),
    'Glossiness': (0.0, 1.0, 40.0, 300.0), 'IOR': (1.45, 1.0),
    'Matcap Blend': (0.0, 0.0, 0.0, 0.5), 'Metallic (POV)': (0.0, 0.6),
    'Metalness': (0.0, 0.7), 'Opacity': (1.0, 1.0, 0.4),
    'Reflection': (0.0, 0.0, 0.0, 0.5), 'Refraction Amount': (1.0, 0.3),
    'Rim Amount': (0.0, 0.0, 0.0, 0.6), 'Rim Power': (3.0, 1.0),
    'Roughness': (0.3, 0.0, 1.0), 'Sheen': (0.0, 0.0, 0.0, 0.7),
    'Sheen Roughness': (0.3, 0.9), 'Soften': (0.0, 0.5),
    'Specular Level': (0.0, 0.0, 0.0, 0.6), 'Specular Level 2': (0.0, 0.4),
    'Toon Size': (0.5, 0.2), 'Toon Smooth': (0.05, 0.3),
    'Translucency': (0.0, 0.0, 0.5), 'Vertex Color Mix': (0.0, 0.5),
    'Glossiness 2': (25.0, 5.0), 'Anisotropy 2': (0.0, 0.4)}
_T5_COLOURS = {
    'Backface Color': ((0, 0, 0, 1), (0.8, 0.2, 0.1, 1)),
    'Fresnel Color': ((1, 1, 1, 1), (0.2, 0.5, 1, 1)),
    'Matcap': ((0, 0, 0, 1), (0.9, 0.5, 0.1, 1)),
    'Reflection Color': ((1, 1, 1, 1), (0.5, 0.9, 0.5, 1)),
    'Rim Light': ((1, 1, 1, 1), (1, 0.4, 0.2, 1)),
    'Self-Illumination': ((0, 0, 0, 1), (0.3, 0.1, 0, 1)),
    'Sheen Color': ((1, 1, 1, 1), (0.6, 0.6, 1, 1)),
    'Specular Color': ((1, 1, 1, 1), (0, 0, 0, 1), (0.9, 0.7, 0.2, 1)),
    'Specular Color 2': ((0.9, 0.9, 0.9, 1), (0, 0, 0, 1)),
    'Translucent Color': ((0, 0, 0, 1), (0.4, 0.2, 0.1, 1))}


def _t5_lamp(rng, i):
    from ..core.scene import Light
    kind = str(rng.choice(['POINT', 'SUN', 'SPOT', 'AREA', 'HEMI'],
                          p=[0.35, 0.2, 0.2, 0.15, 0.1]))
    d = rng.normal(size=3)
    d[2] = -abs(d[2]) - 0.2
    d = d / np.linalg.norm(d)
    kw = dict(
        type=kind, name=f'L{i}',
        position=tuple(float(v) for v in rng.uniform((-5, -5, 0.2),
                                                     (5, 5, 6))),
        direction=tuple(float(v) for v in d),
        color=tuple(float(v) for v in rng.uniform(0.1, 1.0, 3)),
        energy=float(rng.choice([0.0, 1.0, 4.0]))
        if kind in ('SUN', 'HEMI')
        else float(rng.choice([0.0, 2.0, 6.0, 300.0, 900.0])),
        shadow=str(rng.choice(['MAP', 'RAY', 'NONE'], p=[0.5, 0.3, 0.2])),
        radius=float(rng.choice([0.0, 0.0, 0.05, 0.4])),
        shadow_samples=int(rng.choice([0, 1, 1, 4])),
        shadow_softness=float(rng.choice([1.0, 1.0, 3.0])),
        shadow_density=float(rng.choice([1.0, 1.0, 0.6])),
        shadow_bias=float(rng.choice([0.0, 0.02, 0.05])),
        shadow_color=(0.2, 0.1, 0.3) if rng.random() < 0.1 else (0, 0, 0),
        negative=bool(rng.random() < 0.15),
        only_shadow=bool(rng.random() < 0.1),
        diffuse_only=bool(rng.random() < 0.1),
        specular_only=bool(rng.random() < 0.05),
        affect_diffuse=bool(rng.random() > 0.05),
        affect_specular=bool(rng.random() > 0.2))
    if kind == 'SPOT':
        kw.update(spot_size=float(rng.uniform(0.3, 1.5)),
                  spot_blend=float(rng.uniform(0, 0.5)))
    if kind == 'AREA':
        ax = np.cross(d, [0.0, 0.3, 1.0])
        ax = ax / np.linalg.norm(ax)
        kw.update(area_size=(float(rng.uniform(0.3, 2.5)),
                             float(rng.uniform(0.3, 2.5))),
                  area_shape=str(rng.choice(['SQUARE', 'DISK'])),
                  area_x=tuple(float(v) for v in ax),
                  area_y=tuple(float(v) for v in np.cross(d, ax)))
    if rng.random() < 0.12:
        kw.update(exclude_objects=[int(rng.integers(0, 3))],
                  exclude_mode=str(rng.choice(['EXCLUDE', 'ONLY'])))
    if rng.random() < 0.1:
        kw.update(decay=str(rng.choice(['NONE', 'INVERSE',
                                        'INVERSE_SQUARE'])))
    return Light(**kw)


def _t5_plain(seed):
    """(scene, settings): plain materials in the models the verdict lets
    through, one to four random lamps, random light settings."""
    rng = np.random.default_rng(seed)
    models = sorted(m for m in (R.CORNER_EYELESS_MODELS
                                | R.CORNER_HIGHLIGHT_MODELS)
                    if R.RATE_FOR_MODEL.get(m) != 'PIXEL')
    st = _settings(
        shading_rate=str(rng.choice(['VERTEX', 'FACE'])),
        shadows=bool(rng.random() > 0.1),
        shadow_default=str(rng.choice(['MAP', 'PER_LIGHT', 'RAY'],
                                      p=[0.4, 0.4, 0.2])),
        ray_shadows=bool(rng.random() > 0.15),
        shadow_samples=int(rng.choice([1, 4, 8])),
        shadow_softness=float(rng.choice([1.0, 2.5])),
        light_clamp=float(rng.choice([0.0, 0.0, 0.5])),
        clamp_specular=bool(rng.random() > 0.3),
        specular_in_gamma=bool(rng.random() > 0.3),
        normal_source=str(rng.choice(['AUTO', 'FACE'], p=[0.8, 0.2])),
        two_sided_lighting=bool(rng.random() > 0.15),
        max_lights=int(rng.choice([0, 8, 2, 1])),
        light_limit_mode=str(rng.choice(['BRIGHTEST', 'FIRST', 'NEAREST'],
                                        p=[0.45, 0.35, 0.2])),
        specular_viewer=str(rng.choice(['PIXEL', 'AXIS'], p=[0.8, 0.2])),
        env_reflection=bool(rng.random() > 0.5))
    sc = _scene(st)
    for m in sc.materials:
        m.model = str(rng.choice(models))
        m.specular_level = float(rng.choice(
            [0.0, 0.7] if m.model in R.CORNER_EYELESS_MODELS
            else [0.0, 0.0, 0.0, 0.6]))
        m.specular = tuple(float(v) for v in rng.choice(
            [[1, 1, 1], [0, 0, 0], [0.9, 0.5, 0.2]]))
        m.glossiness = float(rng.choice([0.0, 1.0, 18.0, 48.0, 300.0]))
        m.ambient_level = float(rng.choice([0.0, 0.6, 1.0]))
        m.diffuse_level = float(rng.choice([0.0, 1.0, 1.0, 1.7]))
        m.emission = tuple(float(v) for v in rng.choice(
            [[0, 0, 0], [0.2, 0.1, 0.0]]))
        m.emission_level = float(rng.choice([0.0, 1.0]))
        m.opacity = float(rng.choice([1.0, 1.0, 0.5]))
        if rng.random() < 0.5:
            m.graph = None
    sc.lights[:] = [_t5_lamp(rng, i) for i in range(int(rng.integers(1, 5)))]
    return sc, st, rng


def _t5_nodes(seed):
    """(scene, settings): every material a Halcyon Shader with random
    sockets and menus, or a Console Emulation Shader with random
    properties; sometimes a Hemi lamp, a lamp inside the Box, an Area
    lamp."""
    from ..core import console as CON
    from ..core import shading as SH
    from . import test_r252_console as CT
    from . import test_r255_principled as PT
    rng = np.random.default_rng(seed)
    st = _settings(
        shading_rate=str(rng.choice(['VERTEX', 'FACE'])),
        two_sided_lighting=bool(rng.random() > 0.15),
        env_reflection=bool(rng.random() > 0.5),
        raytrace=bool(rng.random() < 0.15),
        transparency=str(rng.choice(['NONE', 'SORTED', 'STIPPLE'])),
        specular_in_gamma=bool(rng.random() > 0.3),
        specular_viewer=str(rng.choice(['PIXEL', 'AXIS'], p=[0.8, 0.2])),
        normal_source=str(rng.choice(['AUTO', 'FACE'], p=[0.8, 0.2])),
        alpha_threshold=float(rng.choice([0.0, 0.0, 0.5])),
        light_clamp=float(rng.choice([0.0, 0.0, 0.5])))
    sc = _scene(st)
    _matte(sc)
    models = [m[0] for m in SH.MODEL_ITEMS if not m[0].startswith('BI_')]
    for m in sc.materials:
        if rng.random() < 0.6:
            socks = {k.replace(' ', '_'): float(v[int(rng.integers(len(v)))])
                     for k, v in _T5_SOCKETS.items() if rng.random() < 0.35}
            socks.update({k.replace(' ', '_'):
                          tuple(v[int(rng.integers(len(v)))])
                          for k, v in _T5_COLOURS.items()
                          if rng.random() < 0.25})
            node = _master_node(model=str(rng.choice(models)), **socks)
            node['props'].update(
                toon_steps=int(rng.choice([2, 3])),
                faceted=bool(rng.random() < 0.15),
                fresnel_blend=str(rng.choice(['ADD', 'MIX'])),
                rim_blend=str(rng.choice(['ADD', 'MULTIPLY'])),
                matcap_mode=str(rng.choice(['MIX', 'ADD'])))
            m.graph = PT._tree(node)
        else:
            props = {prop: (str(rng.choice([it[0] for it in items]))
                            if rng.random() < 0.7 else default)
                     for prop, items, default in CON.ENUM_PROPS}
            for prop, kind, _default in CON.SCALAR_PROPS:
                props[prop] = bool(rng.random() < 0.5) if kind == 'BOOL' \
                    else float(rng.choice([1.0, 1.0, 2.2])) \
                    if kind == 'FLOAT' else int(rng.choice([2, 3]))
            m.graph = CT.console_graph(props, [
                PT._sk('Specular Level', 'VALUE',
                       float(rng.choice([0.0, 0.0, 0.0, 0.7]))),
                PT._sk('Glossiness', 'VALUE',
                       float(rng.choice([1.0, 16.0, 48.0]))),
                PT._sk('Vertex Color Mix', 'VALUE',
                       float(rng.choice([0.0, 0.5]))),
                PT._sk('Night Blend', 'VALUE',
                       float(rng.choice([0.0, 0.5])))])
    if rng.random() < 0.3:
        _add_lamp(sc, type='HEMI', name='Dome', direction=(0.2, -0.3, -1.0),
                  energy=1.5, affect_specular=bool(rng.random() < 0.5))
    if rng.random() < 0.3:
        _lamp_in_the_box(sc)
    if rng.random() < 0.3:
        _add_lamp(sc, type='AREA', name='Panel', position=(0.0, 3.0, 4.0),
                  direction=(0.0, -0.6, -0.8), energy=400.0,
                  area_size=(2.0, 1.0), area_x=(1, 0, 0),
                  area_y=(0, 0.8, -0.6), shadow='NONE')
    return sc, st, rng


def _t5_run(make, seeds):
    """(corner lights under the verdict, the ones that were another light
    from some camera, refusals by name, scenes that raised)."""
    sided, bad, refused, raised = 0, [], {}, []
    for seed in seeds:
        try:
            with np.errstate(all='ignore'):
                sc, st, rng = make(seed)
                at = _corner_rig(sc, st)
                cams = [CAM_A] + [tuple(float(v) for v in rng.uniform(
                    (-8, -8, -3), (8, 8, 9))) for _ in range(4)]
                jobs = [at(pos) for pos in cams]
                for mi in range(len(sc.materials)):
                    r = _corner_rate(sc, st, mi)
                    if r == 'PIXEL':
                        continue
                    sides, why = R.corner_light_sides(jobs[0], mi, r, st)
                    if sides is None:
                        key = str(why).split(' (')[0]
                        refused[key] = refused.get(key, 0) + 1
                        continue
                    sided += 1
                    for k, job in enumerate(jobs):
                        if not _same_bytes(
                                R.vertex_light_corners(job, mi, r, st),
                                sides.corners(job.eye)):
                            bad.append(f'seed {seed}, material {mi}, '
                                       f'camera {k}')
        except Exception:                                       # noqa: BLE001
            raised.append(f'seed {seed}: '
                          + traceback.format_exc().splitlines()[-1][:120])
    return sided, bad, refused, raised


def test_t5_random_scenes_under_the_verdict_are_the_light():
    for label, make in (('plain materials under random lamps', _t5_plain),
                        ('Halcyon Shaders and Console nodes with random '
                         'sockets', _t5_nodes)):
        sided, bad, refused, raised = _t5_run(make, range(T5_SEEDS))
        check(f'{T5_SEEDS} scenes of {label}: every corner light the '
              'verdict lets through is the light a frame computes, from '
              f'five cameras ({sided} lights)',
              not bad and not raised and sided >= T5_SEEDS,
              '; '.join((bad + raised)[:3]))
        check(f'... and it does refuse there ({sum(refused.values())} '
              f'lights, by {len(refused)} names): the generator reaches '
              'both sides of the verdict',
              len(refused) >= 5, ', '.join(sorted(refused)[:6]))


# ---- t6: a corner is lit by itself


def _t6_colour_from_below(sc):
    """A Point lamp under the floor with a Shadow Colour: the Ball and
    the Box stand wholly in the floor's shadow of it, every batch of
    theirs -- so the light loop's third shortcut would leave the lamp
    out of each, and its coloured shadow with it."""
    _matte(sc)
    _add_lamp(sc, type='POINT', name='Below', position=(0.2, 0.1, -3.0),
              color=(1.0, 0.9, 0.8), energy=900.0, shadow='MAP',
              shadow_bias=0.03, shadow_color=(0.3, 0.2, 0.4))


def _t6_endless_area(sc):
    """An Area lamp of endless power BELOW the floor, shining down: the
    floor is behind its plane."""
    _matte(sc)
    _add_lamp(sc, type='AREA', name='Panel', position=(0.0, 0.0, -2.0),
              direction=(0.0, 0.0, -1.0), energy=float('inf'),
              area_size=(2.0, 1.0), area_x=(1.0, 0.0, 0.0),
              area_y=(0.0, 1.0, 0.0), shadow='NONE')


def _tangent_cameras(sc, mi, count, seed=3):
    """Cameras each IN the tangent plane of a vertex of material `mi`:
    where the two-sided flip's dot product is a rounding from zero."""
    rng = np.random.default_rng(seed)
    mesh = sc.mesh
    vs = np.unique(mesh.tris[np.asarray(mesh.mat_index) == mi].reshape(-1))
    cams = []
    for v in rng.choice(vs, size=count, replace=False):
        P = mesh.verts[v].astype(np.float64)
        Nn = mesh.normals[v].astype(np.float64)
        t = np.cross(Nn, rng.normal(size=3))
        t /= np.linalg.norm(t)
        cams.append(tuple(float(x) for x in P + t * rng.uniform(3.0, 6.0)))
    return cams


def test_t6_a_corner_is_lit_by_itself_and_by_nothing_beside_it():
    from ..core import lights as LI
    from ..core import mathx as MX
    cams = CAMS_ROUND + _cams_seeded(4)

    # ---- the matrix product under every shadow lookup: a point alone is
    #      projected as it is among others
    rng = np.random.default_rng(11)
    lone = among = 0
    for _trial in range(40):
        vp = (rng.normal(size=(4, 4))
              * 10.0 ** rng.uniform(-2, 2, (4, 4))).astype(np.float32)
        ph = np.ones((100, 4), np.float32)
        ph[:, :3] = rng.normal(size=(100, 3)) \
            * 10.0 ** rng.uniform(-2, 2, (100, 3))
        full = MX.rows_matmul(ph, vp.T)
        for i in range(100):
            lone += not _same_bytes(MX.rows_matmul(ph[i:i + 1], vp.T),
                                    full[i:i + 1])
        pick = np.flatnonzero(rng.random(100) < 0.3)
        among += not _same_bytes(MX.rows_matmul(ph[pick], vp.T), full[pick])
    check('4,000 points projected alone are the points projected among a '
          'hundred, bit for bit; so are 40 picked sets of them',
          lone == 0 and among == 0, f'{lone} lone, {among} sets apart')
    check('this NumPy passes the probe asked at import (a row of a product '
          'is its own from two rows up)',
          MX.ROWS_PURE is True and MX._rows_probe() is True)

    def off_alone(a, m):
        out = a @ m
        return out * np.float32(1.0 + 1e-6) if a.shape[0] == 1 else out

    def off_at_five(a, m):
        out = (a @ m).copy()
        if a.shape[0] > 8:
            out[5] *= np.float32(1.0 + 1e-6)
        return out
    check('... and the probe tells a product that rounds a lone row its own '
          'way, and one that rounds a row by its place among others',
          MX._rows_probe(off_alone) is False
          and MX._rows_probe(off_at_five) is False)
    plain = MX._rows_probe(lambda a, m: a @ m)
    print(f'       (this NumPy\'s own product of ONE row is '
          f"{'the' if plain else 'NOT the'} row's product among others)")

    # ---- a sized lamp's soft mapped shadow, point by point: each read
    #      alone is the one read among the others (the lookup hands the
    #      map only the points that READ it, so the count that reads
    #      together is the camera's doing under the two-sided flip)
    st = _settings(shading_rate='FACE', shadow_samples=4)
    sc = _scene(st)
    _matte(sc)
    key = _lamp(sc, 'Key')
    key.radius = 0.12
    _corner_rig(sc, st)
    gx, gy = np.meshgrid(np.linspace(-5, 2, 71), np.linspace(-2, 4.5, 66))
    P = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.05)],
                 1).astype(np.float32)
    N = np.tile(np.float32([0, 0, 1]), (P.shape[0], 1))
    L, _rad, dist = LI.sample(key, P, st)
    vis = LI.visibility(key, P, N, L, dist, st, None, None)
    pen = np.flatnonzero((vis > 0.05) & (vis < 0.95))
    apart = 0
    for i in pen:
        one = LI.visibility(key, P[i:i + 1], N[i:i + 1], L[i:i + 1],
                            dist[i:i + 1], st, None, None)
        apart += not _same_bytes(one, vis[i:i + 1])
    check(f'{pen.size} points in the penumbra of a sized Sun: each one\'s '
          'shadow read alone is its shadow read with the rest',
          pen.size > 100 and apart == 0, f'{apart} apart')
    box = _lamp(sc, 'Fill')
    Lb, _radb, distb = LI.sample(box, P, st)
    visb = LI.visibility(box, P, N, Lb, distb, st, None, None)
    apart = sum(not _same_bytes(
        LI.visibility(box, P[i:i + 1], N[i:i + 1], Lb[i:i + 1],
                      distb[i:i + 1], st, None, None), visb[i:i + 1])
        for i in range(0, P.shape[0], 7))
    check('... and a Point lamp\'s cube map, every seventh point alone',
          apart == 0, f'{apart} apart')
    # (a hard lookup floors its taps, so a projection one unit off in the
    # last place moves almost none of them: that BOTH lookups go through
    # the row-pure product is shown by a product that hands a lone row
    # back as no number -- a point read alone then falls outside its map)
    real_rows = MX.rows_matmul

    def poisoned(a, m):
        out = real_rows(a, m)
        return out * np.float32('nan') if a.shape[0] == 1 else out
    dark_b = np.flatnonzero(visb < 0.5)
    dark_k = np.flatnonzero(vis < 0.05)
    try:
        MX.rows_matmul = poisoned
        lone_b = [float(LI.visibility(box, P[i:i + 1], N[i:i + 1],
                                      Lb[i:i + 1], distb[i:i + 1], st, None,
                                      None)[0]) for i in dark_b[:5]]
        lone_k = [float(LI.visibility(key, P[i:i + 1], N[i:i + 1],
                                      L[i:i + 1], dist[i:i + 1], st, None,
                                      None)[0]) for i in dark_k[:5]]
        many_b = LI.visibility(box, P, N, Lb, distb, st, None, None)
    finally:
        MX.rows_matmul = real_rows
    check('the hard lookup and the soft one both project through '
          'mathx.rows_matmul (a product that returns a lone row as no '
          'number puts a shadowed point alone outside its map, and '
          'leaves a batch alone)',
          len(lone_b) == 5 and len(lone_k) == 5
          and all(v == 1.0 for v in lone_b + lone_k)
          and _same_bytes(many_b, visb), f'{lone_b} {lone_k}')

    # ---- on a NumPy that fails the probe, a mapped shadow is refused by
    #      name -- and nothing else is
    try:
        MX.ROWS_PURE = False
        for label, prep, kw, expect in (
                ('a mapped shadow', _matte, {},
                 "the mapped shadow of 'Key' on this NumPy"),
                ('no shadows', _matte, dict(shadows=False), None),
                ('traced shadows of one ray', _t1_ray_hard,
                 dict(shadow_default='PER_LIGHT'), None),
                ('a mapped shadow, Two-Sided Lighting off', _matte,
                 dict(two_sided_lighting=False), None)):
            st = _settings(shading_rate='VERTEX', **kw)
            sc = _scene(st)
            prep(sc)
            sides, why = R.corner_light_sides(_corner_rig(sc, st)(CAM_A),
                                              1, 'VERTEX', st)
            check(f'were this NumPy\'s product not row-pure: {label} is '
                  + ('refused, by name' if expect else 'still baked'),
                  (sides is None and expect in str(why)) if expect
                  else sides is not None, str(why))
    finally:
        MX.ROWS_PURE = True

    # ---- the flip is asked of the arrays the loop held: a mesh kept in
    #      float64 is turned in float64
    for dtype in (np.float32, np.float64):
        st = _settings(shading_rate='VERTEX')
        sc = _scene(st)
        _matte(sc)
        for lamp in sc.lights:
            lamp.shadow = 'NONE'
        sc.mesh.verts = sc.mesh.verts.astype(dtype)
        sc.mesh.normals = sc.mesh.normals.astype(dtype)
        sc.mesh.face_normals = sc.mesh.face_normals.astype(dtype)
        at = _corner_rig(sc, st)
        sides, why = R.corner_light_sides(at(CAM_A), 1, 'VERTEX', st)
        apart = 0
        for pos in _tangent_cameras(sc, 1, 40):
            job = at(pos)
            apart += not _same_bytes(
                R.vertex_light_corners(job, 1, 'VERTEX', st),
                sides.corners(job.eye))
        check(f'a mesh kept in {np.dtype(dtype).name}: from 40 cameras '
              'each in the tangent plane of one of its vertices, the '
              'choice is the light',
              sides is not None and apart == 0
              and sides.N.dtype == sides.P.dtype == np.dtype(dtype),
              f'{apart} cameras apart; {why}')

    # ---- nothing turns where no batch reaches a lamp: one bake
    made = []
    real = R._corner_light

    def counted(job, mi, rate, st_):
        made.append(mi)
        return real(job, mi, rate, st_)
    for label, prep, kw, mi, bakes in (
            ('a Shadeless Ball', _t1_shadeless, {}, 1, 1),
            ('a Shadeless Ball in fog', _t1_shadeless, dict(fog=True), 1, 1),
            ('a Constant Box', _t1_constant, {}, 2, 1),
            ('a fixed-shaded Model 3 Ball',
             _t2_console(console='MODEL3', m3_type='FIXED'), {}, 1, 1),
            ('a Lambert Ball', _matte, {}, 1, 2),
            ('a Lambert Ball, Two-Sided Lighting off', _matte,
             dict(two_sided_lighting=False), 1, 1)):
        st = _settings(shading_rate='VERTEX', **kw)
        sc = _scene(st)
        prep(sc)
        at = _corner_rig(sc, st)
        del made[:]
        try:
            R._corner_light = counted
            sides, why = R.corner_light_sides(at(CAM_A), mi, 'VERTEX', st)
        finally:
            R._corner_light = real
        ok = sides is not None and len(made) == bakes \
            and (sides.back is None) == (bakes == 1)
        for _name, pos in cams:
            job = at(pos)
            ok = ok and _same_bytes(
                R.vertex_light_corners(job, mi, 'VERTEX', st),
                sides.corners(job.eye))
        check(f"{label}: {bakes} bake{'s' if bakes > 1 else ''}, and the "
              'light of every camera', ok, f'{len(made)} bakes; {why}')
    st = _settings(shading_rate='VERTEX', fog=True)
    sc = _scene(st)
    _t1_shadeless(sc)
    sides, why = R.corner_light_sides(_corner_rig(sc, st)(CAM_A), 0,
                                      'VERTEX', st)
    check('... while the lit Floor beside it is refused for the fog',
          sides is None and 'fog (' in str(why), str(why))

    # ---- radiosity and ambient occlusion draw their rays where there is
    #      a BVH to trace: a job without one lights neither, and is baked
    for name in ('radiosity', 'ambient_occlusion'):
        st = _settings(shading_rate='VERTEX', **{name: True})
        sc = _scene(st)
        _matte(sc)
        rig = _corner_rig(sc, st)

        def at(pos, rig=rig):
            job = rig(pos)
            job.bvh = None
            return job
        sides, why = R.corner_light_sides(at(CAM_A), 1, 'VERTEX', st)
        ok = sides is not None
        for _name, pos in cams:
            job = at(pos)
            ok = ok and _same_bytes(
                R.vertex_light_corners(job, 1, 'VERTEX', st),
                sides.corners(job.eye))
        check(f'{name} with nothing to trace against: baked, and the '
              'light of every camera', ok, str(why))

    # ---- the proof of the lamps stands by itself: with every NAME
    #      silenced, a lamp whose share of a spared corner is not nothing
    #      is still refused, by the lamp
    for label, prep, kw, mi, expect in (
            ("a lamp's Shadow Colour", _t2_shadow_colour, {}, 1,
             "the light of 'Key' on a corner in its full shadow"),
            ("a lamp's Shadow Density of 2", _t2_density, {}, 1,
             "the light of 'Key' on a corner in its full shadow"),
            ('a Brilliance of 0', _t2_brilliance, {}, 2,
             'on a corner that faces away from it'),
            ('the GX diffuse function None', _t2_console(
                2, True, console='GAMECUBE', gc_diffuse_fn='NONE'), {}, 2,
             'on a corner that faces away from it'),
            ('a Model 3 polygon with its sun clamp off', _t2_console(
                2, True, console='MODEL3', m3_sun_clamp=False), {}, 2,
             'on a corner that faces away from it'),
            ('a Shadows Only material under a forced model',
             _t2_shadows_only,
             dict(force_model='GOURAUD', transparency='SORTED'), 2,
             'a side channel of the light loop'),
            # (an Area lamp never takes the first shortcut; behind its
            # plane a corner has no term of it, and zero times endless
            # power is no number)
            ('an Area lamp of endless power', _t6_endless_area, {}, 0,
             "the light of 'Panel' on a corner that has no term of its "
             'light to shadow'),
            # (every batch of the Ball is wholly in this lamp's shadow)
            ('a Shadow Colour on a lamp below the floor',
             _t6_colour_from_below, {}, 1,
             "the light of 'Below' on a corner in its full shadow"),
            # (a carrying model keeps its diffuse and its specular sums
            # apart from the light: the proof reads all three)
            ('a Brilliance of 0 under the PS2 highlight model',
             lambda sc: (_ball_master(sc, mi=2, model='PS2_HIGHLIGHT',
                                      Brilliance=0.0),
                         _lamp_in_the_box(sc)), {}, 2,
             'on a corner that faces away from it')):
        for rate in ('VERTEX', 'FACE'):
            st = _settings(shading_rate=rate, **kw)
            sc = _scene(st)
            prep(sc)
            at = _corner_rig(sc, st)
            r = _corner_rate(sc, st, mi)
            with _silenced(proof=True), np.errstate(all='ignore'):
                sides, why = R.corner_light_sides(at(CAM_A), mi, r, st)
            check(f'{label}, {rate} rate: with every name silenced the '
                  'proof of the lamps refuses it',
                  sides is None and expect in str(why), str(why))

    # ---- the third shortcut by itself: EVERY batch wholly in a lamp's
    #      shadow (played by a visibility of nothing at all), so the loop
    #      would leave that lamp out of each of them -- and its coloured
    #      shadow with it. The proof lights them all the same, and sees it
    real_vis = LI.visibility
    for rate in ('VERTEX', 'FACE'):
        st = _settings(shading_rate=rate)
        sc = _scene(st)
        _t2_shadow_colour(sc)
        at = _corner_rig(sc, st)
        try:
            LI.visibility = lambda light, P_, *a, **k: np.zeros(
                P_.shape[0], np.float32)
            with _silenced(proof=True), np.errstate(all='ignore'):
                sides, why = R.corner_light_sides(at(CAM_A), 1, rate, st)
        finally:
            LI.visibility = real_vis
        check(f'a Shadow Colour over batches that are each WHOLLY in the '
              f'shadow, {rate} rate: the proof of the lamps refuses it',
              sides is None
              and "the light of 'Key' on a corner in its full shadow"
              in str(why), str(why))

    # ---- the proof by its own numbers: what counts as "nothing"
    def proven(before, after, spared, k=0, more=None):
        proof = R._LampProof()
        out = np.array(before, np.float32).reshape(-1, 1)
        proof.lamp(NS(name='Lamp', type='POINT'), out, more, None)
        proof.spare(k, np.array(spared, bool))
        out[:] = np.array(after, np.float32).reshape(-1, 1)
        if more is not None:
            more += 1.0
        try:
            proof.lamp(None, out, more, None)
        except R.CornerLightRefused as exc:
            return str(exc)
        return None
    nan, inf = float('nan'), float('inf')
    for label, got, refused in (
            ('a spared corner the lamp left as it was',
             proven([1.5, 2.0], [1.5, 7.0], [True, False]), False),
            ('a spared corner the lamp added to',
             proven([1.5, 2.0], [1.6, 2.0], [True, False]), True),
            ('a corner that was no number and still is',
             proven([nan, 2.0], [nan, 2.0], [True, True]), False),
            ('a corner that has become no number',
             proven([0.0, 2.0], [nan, 2.0], [True, False]), True),
            ('a zero that has changed its sign',
             proven([-0.0, 2.0], [0.0, 2.0], [True, False]), True),
            ('a corner that has become endless',
             proven([1.0, 2.0], [inf, 2.0], [True, False]), True),
            ('a lamp that spared nothing',
             proven([1.0, 2.0], [5.0, 6.0], [False, False]), False),
            ('a second sum of the loop that moved at a spared corner',
             proven([1.0, 2.0], [1.0, 2.0], [True, True],
                    more=np.zeros((2, 1), np.float32)), True)):
        check(f'the proof: {label} is '
              + ('refused' if refused else 'nothing'),
              (got is not None) == refused, str(got))
    check('the proof names the lamp and which shortcut would have spared '
          'the corner',
          "the light of 'Lamp' on a corner that faces away from it"
          in str(proven([1.0], [2.0], [True], 0))
          and 'that has no term of its light to shadow'
          in str(proven([1.0], [2.0], [True], 1))
          and 'in its full shadow' in str(proven([1.0], [2.0], [True], 2)))

    # ---- a bake that runs out of time is no verdict on the material:
    #      it raises, and leaves the job as it found it
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _matte(sc)
    job = _corner_rig(sc, st)(CAM_A)
    try:
        got = R.corner_light_sides(job, 1, 'VERTEX', st, deadline=0.0)
    except R.CornerBakeStopped:
        got = 'stopped'
    check('a bake whose time is up is stopped, not refused, and the job '
          'holds no side, no watch and no proof after it',
          got == 'stopped' and getattr(job, 'light_side', 0) is None
          and getattr(job, 'corner_watch', 0) is None
          and getattr(job, 'light_proof', 0) is None, str(got))

    # ---- the watch refuses by itself what the frame's verdict reads
    #      first: a batch that comes with a scatter tree's sample, and a
    #      batch shaded with another material than the one that was read.
    #      (The Ball scatters, and its batches read the tree filed under
    #      its own place. This stood on the Ball reading the FLOOR's tree
    #      by an index of 0, which the light loop no longer does:
    #      docs-dev/r255/material-place.md.)
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    _t2_sss(sc)
    rig = _corner_rig(sc, st)
    job = rig(CAM_A)
    _sss_prepared(job, sc, st)
    real_eye = R.corner_light_eye
    try:
        R.corner_light_eye = lambda *a, **k: None
        sides, why = R.corner_light_sides(job, 1, 'VERTEX', st)
    finally:
        R.corner_light_eye = real_eye
    check('with the frame\'s verdict silenced, a batch that arrives with '
          'a scatter tree\'s sample is refused where it arrives',
          sides is None and 'subsurface scattering' in str(why), str(why))
    watch = R._CornerWatch(job, st, sc.materials[1])
    ctx = NS(N=np.float32([[0, 0, 2]]), P=np.float32([[1, 2, 3]]), n=1)
    try:
        watch._keep(ctx, sc.materials[2])
        said = None
    except R.CornerLightRefused as exc:
        said = str(exc)
    watch._keep(ctx, sc.materials[1])
    check('a batch shaded with another material than the one that was '
          'read is refused; its own is kept, normal made unit and point',
          said is not None and 'another material' in said
          and len(watch.N) == 1 and _same_bytes(
              watch.N[0], np.float32([[0, 0, 1]]))
          and _same_bytes(watch.P[0], ctx.P), str(said))

    # ---- and it costs an ordinary light nothing but the time: the bake
    #      under the proof is the bake without it, byte for byte
    for label, prep, kw in (T1_LOOKS[0], T1_LOOKS[-1]) + tuple(
            row for row in T1_LOOKS if row[0] in (
                'a negative lamp, an Only Shadow lamp, a linked lamp',
                'sized lamps on soft shadow maps',
                'a Spot and an Area lamp',
                'Halcyon Shaders with textured levels')):
        st = _settings(shading_rate='VERTEX', **kw)
        sc = _scene(st)
        prep(sc)
        at = _corner_rig(sc, st)
        same = n = 0
        for mi in range(len(sc.materials)):
            r = _corner_rate(sc, st, mi)
            if r == 'PIXEL':
                continue
            proven, _w = R.corner_light_sides(at(CAM_A), mi, r, st)
            saved = R._LampProof
            try:
                R._LampProof = lambda *_a: None
                plain, _w2 = R.corner_light_sides(at(CAM_A), mi, r, st)
            finally:
                R._LampProof = saved
            if proven is None or plain is None:
                continue
            n += 1
            same += _same_bytes(proven.front, plain.front) and (
                (proven.back is None and plain.back is None)
                or _same_bytes(proven.back, plain.back))
        check(f'{label}: the two bakes made under the proof are the two '
              f'made with the loop\'s shortcuts taken ({n} materials)',
              n > 0 and same == n, f'{same} of {n}')


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the rendered viewport navigates in real time')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    RTM.SLOW_FRAME_MS = 1e12
    RTM.STEP_BUDGET_MS = 1e12
    RTM.SETTLE_BUDGET_MS = 1e12
    try:
        for name, fn in tests:
            print(f'\n{name}')
            try:
                fn()
            except Exception:                                   # noqa: BLE001
                check(f'{name} ran', False, traceback.format_exc())
    finally:
        RTM.SLOW_FRAME_MS = SLOW_FRAME_MS_REAL
        RTM.STEP_BUDGET_MS = STEP_BUDGET_MS_REAL
        RTM.SETTLE_BUDGET_MS = SETTLE_BUDGET_MS_REAL
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R255 real-time tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
