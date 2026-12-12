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

    python -m halcyon.tests.test_r255_realtime
"""
import copy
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
from .scenebuild import demo_scene, look_at_matrix
from .. import preview as PV
from ..core import post
from ..core import raster
from ..core import render as R
from ..core.scene import Camera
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


def _frame(sc, st, pos, record=False, border=None):
    """One viewport refine by the standard road, the way the worker runs
    it: (picture, record or None, (frame facts, chain facts))."""
    sc.camera.matrix_world = look_at_matrix(pos, AIM)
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


def _vcam(sc, pos):
    """A camera as the viewport hands it over: the view's own matrices."""
    c = copy.copy(sc.camera)
    c.matrix_world = look_at_matrix(pos, AIM)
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


def test_c1_the_replay_is_the_standard_road_at_another_camera():
    for label, kw in MATRIX:
        try:
            st = _settings(**kw)
            sc = _scene(st)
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


# ---------------------------------------------------- (D) refusals, by name


def _refusal(label, expect, prep=None, border=None, **kw):
    try:
        st = _settings(**kw)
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


def test_d1_frames_the_hardware_cannot_redraw_say_why():
    def glass(sc, _st):
        sc.materials[1].opacity = 0.5

    _refusal('a see-through material', 'see-through surfaces', prep=glass)
    _refusal('a transparent film', 'a transparent film',
             film_transparent=True)
    # (Near Clip: Reject was named here until R257 drew it: see
    # test_r257_realtime's (A))
    _refusal('N64 coverage anti-aliasing', 'N64 coverage anti-aliasing',
             n64_coverage_aa=True)
    # (a console depth encoding was named here until R257 drew it: see
    # test_r257_realtime's (D))
    _refusal('jittered sample positions', 'jittered sample positions',
             aa_sample_pattern='JITTER')
    _refusal('a render region', 'a render region',
             border=(0.25, 0.25, 0.75, 0.75))
    # a stage that runs on the CPU and shapes the look: an error
    # diffusion dither sends the display transform there, and the
    # chain's own name for that stage is the reason
    _refusal('an error diffusion dither', 'FLOYD error-diffusion dither',
             color_depth='8', dither='FLOYD')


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
            share = RTM._differ_share(got, std)
            check('its moving frame is the standard road\'s at that camera, '
                  'on the locked palette', ok and share <= RTM.TRIAL_SHARE,
                  f'{share * 100.0:.2f}% of pixels differ')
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
        check('the black guard has no neighbour across a real-time move',
              vp._black_prev is None and vp._black_key is None)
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
    # ---- a border: the kit stays, the border frames take the standard road
    with fakedevice.installed():
        vp, eng, sc, st, now = _session()
        kit = vp._rt_kit
        if check('armed', kit is not None):
            rect = (0.25, 0.25, 0.75, 0.75, False)
            vp.want(_vcam(sc, CAM_B), W, H, rect=rect)
            r = vp.kick(eng)
            check('a render border in motion is a draft',
                  r is True and vp._inflight_draft and not vp.slices)
            _wait(vp)
            now[0] += 1.0
            vp.kick(eng)
            _wait(vp)
            check('a border refine neither arms nor drops the kit',
                  vp._rt_kit is kit and kit.dead is None)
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
        check(f'{w}x{h}: sampled, the fraction holds',
              abs(a[0] - b[0]) < 0.01, f'{a[0]:.4f} vs {b[0]:.4f}')
        check(f'{w}x{h}: ... and a tile is still 24 picture pixels',
              b[1] is not None and b[1].shape == a[1].shape
              and float(np.abs(a[1] - b[1]).max()) < 0.2
              and np.array_equal(a[1] > 0.9, b[1] > 0.9)
              and np.array_equal(a[1] < 0.5, b[1] < 0.5))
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
    src = open(os.path.join(HERE, 'export.py'), encoding='utf-8').read()
    check('the Object Projection export marks a camera it picked',
          "out['object_is_camera'] = True" in src
          and 'sc.camera_bound = _camera_bound(' in src, str(node.name))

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
        vp.scene.camera_bound = True
        V._view_update(EN, vp, V._depsgraph(props, objs, [
            V._Up(cam_ob, xform=True)], space=space), space)
        check('with a camera-bound material the camera move exports',
              calls == [1] and vp.version == v0 + 2)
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
        check(f'{label}: ... never past the far plane (the CPU has none)',
              bool((got[:, 2] <= got[:, 3] + 1e-6)[front].all()))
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


def test_l2_the_fragment_depth_is_the_z_buffers_own_rounding():
    frag_head = '''uniform vec2 hal_zw;
uniform vec3 hal_b;
uniform float hal_tid;
uniform float hal_zq;
''' + ''.join(f'uniform float {nm};\n' for nm in RTM.ZENC_FLOATS) + '''out vec4 Color;
'''
    _n, _v, frag, _s = RTM.mesh_program(False, False)
    src = frag_head + frag.replace('void main()\n{', '''void main()
{
    float gl_FragDepth;''', 1).rstrip().rstrip('}') + \
        '    Color = vec4(gl_FragDepth, Color.w, Color.x, Color.z);\n}\n'
    rng = np.random.default_rng(9)
    n = 2000
    z = (rng.random(n) * 2.4 - 1.2).astype(np.float32)   # past both planes
    w = (rng.random(n) * 9.0 + 0.5).astype(np.float32)
    bx = rng.random(n).astype(np.float32) * 0.5
    by = rng.random(n).astype(np.float32) * 0.5
    for bits in (8, 16, 24, 32):
        uni = {'hal_zw': np.stack([z * w, w], 1),
               'hal_b': np.stack([bx, by, 1.0 - bx - by], 1),
               'hal_tid': np.arange(n, dtype=np.float32) + 0.2,
               'hal_zq': RTM.zq_steps(bits)}
        # LINEAR: the encodings (R257) are test_r257_realtime's (D)
        uni.update({nm: 0.0 for nm in RTM.ZENC_FLOATS})
        try:
            got = _run(src, uni, n)
        except Exception:                                       # noqa: BLE001
            check(f'{bits} bits: the fragment stage compiles and runs',
                  False, traceback.format_exc())
            continue
        zn = (z * w) / w
        want = raster.quantize_depth(zn, bits)
        want01 = np.clip((np.asarray(want, np.float32) * 0.5 + 0.5) * 0.5,
                         0.0, 1.0)
        err = float(np.abs(got[:, 0] - want01).max())
        tol = 1e-6 if bits >= 24 else 0.6 / RTM.zq_steps(bits)
        check(f'{bits} bits: the depth written is quantize_depth\'s, halved',
              err <= tol, f'{err:.2e}')
        if bits < 24:
            steps = RTM.zq_steps(bits)
            q = got[:, 0] * 2.0 * steps
            inside = (zn > -1.0) & (zn < 1.0)
            check(f'{bits} bits: ... on the buffer\'s own grid',
                  float(np.abs(q - np.round(q))[inside].max()) < 2e-2)
        check(f'{bits} bits: ... ordered as the surfaces are',
              bool((np.diff(got[np.argsort(zn), 0]) >= -1e-7).all()))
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
                pcs = sum(4 * {'floats': 1, 'vec2': 2, 'vec3': 3,
                               'vec4': 4}[k] * len(spec.get(k, ()))
                          for k in ('floats', 'vec2', 'vec3', 'vec4'))
                check(f'{name}: its push constants fit the 128 bytes every '
                      'backend guarantees', pcs <= 128, f'{pcs} bytes')
        # (R257 added the z-buffer pair that drops triangles per frame:
        # test_r257_realtime's a4 holds all six)
        check('the fake knows the four by name',
              {'HAL_RT_IDS', 'HAL_RT_IDS_P', 'HAL_RT_LIN',
               'HAL_RT_LIN_P'} <= set(RTM.MESH_PROGRAMS)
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
                # R257: a pass with a sampler declares the location-0
                # guard (device.LOC0_GUARD) AHEAD of its own push
                # constants, and both stages read it first thing
                guard = [('INT', device.LOC0_GUARD)] \
                    if spec['samplers'] else []
                check(f'{name}: every push constant and sampler declared '
                      'once, the location-0 guard first when it samples',
                      info.constants[:len(guard)] == guard
                      and sorted(info.constants[len(guard):])
                      == sorted(want_pc)
                      and [n for _s, n in info.samplers]
                      == list(spec['samplers'])
                      and all((device.LOC0_GUARD in src) == bool(guard)
                              for src in (info.vsrc, info.fsrc)),
                      str(info.constants))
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
                device._draw_mesh_impl(
                    shader, batch, uni, samplers, target,
                    {'cull': 'BACK', 'front_cw': True,
                     'clear': (0.0, 0.0, 0.0, -1.0)})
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
            for i in range(device.MESH_BATCH_MAX + 2):
                device.mesh_batch(
                    shader, ('l5', 'evict', i),
                    lambda: {'pos': np.zeros((3, 3), np.float32),
                             'hal_tc': np.zeros((3, 2), np.float32)})
            check('at most %d batches are held; an evicted one waits out '
                  'the SCREEN clock, never a readback'
                  % device.MESH_BATCH_MAX,
                  len(held) == device.MESH_BATCH_MAX
                  and len(device._SCREEN_GRAVE) > grave)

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
    away = (64.0, 96.0, 48.0)
    with fakedevice.installed() as dev:
        dev.mesh_quirk = lambda pix: pix[::-1]
        # the camera far off, the scene a speck
        ref, rec, facts = _frame(sc, st, away, record=True)
        ids = [p for _t, k, p in rec.notes.values() if k == 'ids'][0]
        geo = int(np.count_nonzero(np.asarray(ids)[:, :, 3] >= 0.0))
        check('the scene covers less than the proof needs',
              geo < RTM.COVER_MIN_PX, f'{geo} pixels')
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


def test_n5_the_corner_light_probe_is_bounded_and_borrows_the_refine():
    from ..gpu import shade as GS
    real = GS._vlight_image
    calls = []

    def spy(job, spec):
        calls.append(int(spec['mat']))
        return real(job, spec)

    # ---- the refine's own images are the probe's 'before'
    st = _settings(shading_rate='VERTEX')
    sc = _scene(st)
    with fakedevice.installed():
        GS._vlight_image = spy
        try:
            ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            n_ref = len(calls)
            kept = RTM._recorded_vlight(rec)
            check('a recorded refine leaves its corner-light images on the '
                  'record', n_ref >= 1 and len(kept) == n_ref
                  and all(isinstance(v, np.ndarray) for v in kept.values()),
                  f'{n_ref} materials, {len(kept)} kept')
            kit, why = RTM.build(rec, facts[0], facts[1])
            n_probe = len(calls) - n_ref
            check('the probe runs the corner lighting ONCE a material',
                  kit is not None and n_probe == n_ref,
                  f'{why} {n_probe} runs for {n_ref} materials')
            if kit is not None:
                kit.release()
            # an unrecorded frame keeps nothing
            del calls[:]
            _frame(sc, st, CAM_A)
        finally:
            GS._vlight_image = real
    keep = GS.VLIGHT_KEEP_BYTES
    with fakedevice.installed():
        try:
            GS.VLIGHT_KEEP_BYTES = 0
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
        finally:
            GS.VLIGHT_KEEP_BYTES = keep
        check('past the byte bound the record keeps none (and the probe '
              'recomputes)', RTM._recorded_vlight(rec) == {})
        kit, why = RTM.build(rec, facts[0], facts[1])
        check('... and the kit builds all the same', kit is not None,
              str(why))
        if kit is not None:
            kit.release()
    # ---- a camera-following corner light past the step budget stops
    #      the probe at the first material that proves it
    budget = RTM.STEP_BUDGET_MS
    with fakedevice.installed() as dev:
        GS._vlight_image = spy
        del calls[:]
        try:
            _ref, rec, facts = _frame(sc, st, CAM_A, record=True)
            n_ref = len(calls)
            RTM.STEP_BUDGET_MS = -1.0
            kit, why = RTM.build(rec, facts[0], facts[1])
        finally:
            RTM.STEP_BUDGET_MS = budget
            GS._vlight_image = real
        sess = RTM._session()
        tris = int(sc.mesh.tris.shape[0])
        dyn = len(calls) - n_ref
        check('a corner light that follows the camera past the budget is '
              'refused by name',
              kit is None and 'follows the camera' in str(why)
              and f'{tris} triangles' in str(why), str(why))
        check('... at the first material that proved it', 1 <= dyn < n_ref
              or n_ref == 1, f'{dyn} probe runs of {n_ref} materials')
        check('... as a verdict on the scene\'s size',
              len(sess['heavy']) == 1 and not sess['refused']
              and next(iter(sess['heavy'].values()))[0] == tris
              and sess['dead'] is None)
        check('... with nothing left on the driver',
              dev.mesh['draws'] == [])
    # ---- the whole probe has a time limit of its own
    limit = RTM.SETTLE_BUDGET_MS
    st = _settings(shading_rate='FACE')
    sc = _scene(st)
    with fakedevice.installed():
        try:
            RTM.SETTLE_BUDGET_MS = -1.0
            kit, why, _out, _ref = _armed(sc, st)
        finally:
            RTM.SETTLE_BUDGET_MS = limit
        check('a probe past its time limit stops and names itself',
              kit is None and 'asking whether the corner light follows the '
              'camera' in str(why) and len(RTM._session()['heavy']) == 1,
              str(why))
        kit2, why2, _o2, _r2 = _armed(sc, st)
        check('... and with the limit back, the same scene is still '
              'refused from memory (same size)', kit2 is None and why2 == why)
    check('the probe\'s limit is a fraction of a second',
          100.0 <= limit <= 1000.0, f'{limit} ms')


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
            try:
                vp.want(_vcam(sc, CAM_B), W, H)
                vp.kick(eng, standard=True)
                time.sleep(0.05)          # the worker is at the pipeline
            finally:
                go.set()
                th.join(10)
            _wait(vp)
            vp.complain = real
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


# ---------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R255: the rendered viewport navigates in real time')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    RTM.SLOW_FRAME_MS = 1e12
    try:
        for name, fn in tests:
            print(f'\n{name}')
            try:
                fn()
            except Exception:                                   # noqa: BLE001
                check(f'{name} ran', False, traceback.format_exc())
    finally:
        RTM.SLOW_FRAME_MS = SLOW_FRAME_MS_REAL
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
