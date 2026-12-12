"""R257: the real-time road on a real driver, and what it arms.

R255 (1.93.0) gave the rendered viewport its real-time road and could
not run it on a driver. This round ran it on one -- Blender 5.3.1 on
Mesa's llvmpipe, OpenGL 4.5 core -- every preset of the library in
turn, and fixed what the driver and the presets found. Each test below
fails on the tree before this round:

    (A) Near Clip: Reject      and the ordering table's polygon size
                               limit draw on the hardware: the triangles
                               they drop are the camera raster's own
                               decisions, made per frame by its own
                               functions, so the PlayStation looks arm
    (B) what a frame proves    every share the trial and the audit take
                               is taken over the whole frame AND over
                               the pixels that show geometry: Blender's
                               startup cube arms, and a small object
                               drawn wrong is caught
    (C) half-way cases         the hardware rounds a vertex on the snap
                               grid, and a depth on the z-buffer's
                               steps, half to even -- as numpy.round,
                               core/raster's rule, does
    (D) the depth encodings    N64, GameCube, W-buffer and Voodoo
                               depth: the pass compares each encoding's
                               code, as the fill does, so the Xbox and
                               3dfx looks arm
    (E) NOISE at a bit depth   is the level snap on the CPU, bit for bit;
                               the QUANT stage draws it, and the frame
                               stays on the GPU
    (F) the clamp at one       sample is the RESOLVE stage's clamp
        sample                 variant at one tap: the frame stays on
                               the GPU, and LightWave's look arms

    python -m halcyon.tests.test_r257_realtime
"""
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from .scenebuild import look_at_matrix
from .. import preview as PV
from ..core import post
from ..core import raster
from ..core import render as R
from ..gpu import device
from ..gpu import frame as FR
from ..gpu import realtime as RTM
from ..shaders.compiler import try_compile
from .test_r255_realtime import (AIM, CAM_A, CAM_B, H, W, _armed,
                                 _cam_copy, _frame, _scene, _settings)

FAILS = []
SLOW_FRAME_MS_REAL = RTM.SLOW_FRAME_MS
#: the ordering table's limit, as core/render builds it at one sample
LIMIT = (1023, 511)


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


def _sized(st, w, h):
    """The demo scene at another frame size."""
    from .scenebuild import demo_scene
    sc = demo_scene(st)
    PV.shape_settings(st, w, h)
    st.resolution_x, st.resolution_y = w, h
    return sc


def _frame_at(sc, st, pos, aim, w, h, record=False):
    """_frame of the R255 suite at any size and aim: (picture, record,
    facts)."""
    sc.camera.matrix_world = look_at_matrix(pos, aim)
    s2 = st.copy()
    s2._viewport = True
    s2._keep_gpu_frame = True
    post.LAST_CHAIN.clear()
    rec = device.record_begin() if record else None
    facts = None
    try:
        img = R.render(sc, s2)
        out = post.process(img, s2, frame=0, target_size=(w, h))
        facts = (dict(FR.LAST), dict(post.LAST_CHAIN))
    finally:
        if record:
            device.record_end()
        FR.release(s2)
    return out, rec, facts


def _cam_at(sc, pos, aim):
    import copy
    cam = copy.copy(sc.camera)
    cam.matrix_world = look_at_matrix(pos, aim)
    return cam


def _spy_drops(kit):
    """Count what the kit's per-frame drops mark, frame by frame."""
    seen = []
    real = kit._drops

    def spy(job):
        d = real(job)
        seen.append(int(np.count_nonzero(d)))
        return d

    kit._drops = spy
    return seen


def _differ_px(a, b):
    d = np.abs(np.asarray(a, np.float32)[:, :, :3]
               - np.asarray(b, np.float32)[:, :, :3]).max(axis=2)
    return int(np.count_nonzero(d > 0.0))


# ------------------------------------- (A) Reject and the size limit, drawn


def _soup(view, rng, n):
    """World-space triangles of every kind the drops are about: in front
    of the eye and behind it, across the near plane, beside the frustum
    past both guard bands, and from a speck to a field."""
    inv = np.linalg.inv(np.asarray(view, np.float64))
    d = rng.uniform(-3.0, 30.0, n)
    spread = rng.choice([0.4, 1.0, 3.0, 6.0], n)
    cx = rng.uniform(-1.0, 1.0, n) * np.maximum(np.abs(d), 0.5) * spread
    cy = rng.uniform(-1.0, 1.0, n) * np.maximum(np.abs(d), 0.5) * spread
    size = np.exp(rng.uniform(np.log(0.01), np.log(60.0), n))
    cam = np.stack([cx, cy, -d], 1)[:, None, :] \
        + rng.standard_normal((n, 3, 3)) * size[:, None, None]
    ph = np.concatenate([cam.reshape(-1, 3), np.ones((n * 3, 1))], 1)
    world = (ph @ inv.T)[:, :3].astype(np.float32)
    tris = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    return world, tris


def test_a1_the_drops_are_the_camera_rasters_own():
    """frame_drops, triangle for triangle, against what
    core/raster.build_screen_tris emits with the options and without
    them: every triangle that draws anything is dropped exactly when the
    camera raster drops it, under every snap and pixel centre."""
    st = _settings()
    sc = _scene(st)
    w, h = 320, 240
    view, _proj, vp, _eye = R.view_setup(sc, st, w, h)
    vp = np.asarray(vp, np.float32)
    rng = np.random.default_rng(257)
    verts, tris = _soup(view, rng, 4000)
    clip = raster.clip_positions(verts, vp)
    n = tris.shape[0]
    seen = {'rejected': 0, 'limited': 0, 'limited after a clip': 0,
            'spared by the clip': 0}
    for snap, shift in ((0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (2.0, 0.5)):
        for reject, limit in ((True, None), (False, LIMIT), (True, LIMIT)):
            label = (f'snap {snap:g}, shift {shift:g}, '
                     f'{"Reject" if reject else "Clip"}'
                     f'{", the size limit" if limit else ""}')
            drop = RTM.frame_drops(verts, tris, vp, w, h, snap=snap,
                                   shift=shift, reject=reject,
                                   size_limit=limit)
            *_r, s_all = raster.build_screen_tris(
                clip, tris, w, h, snap=snap, pixel_shift=shift)
            *_r, s_opt = raster.build_screen_tris(
                clip, tris, w, h, snap=snap, pixel_shift=shift,
                reject=reject, size_limit=limit)
            draws = np.zeros(n, bool)
            draws[s_all] = True
            kept = np.zeros(n, bool)
            kept[s_opt] = True
            check(f'{label}: a triangle that draws is dropped exactly when '
                  'the camera raster drops it',
                  np.array_equal(drop & draws, draws & ~kept),
                  f'{int((drop & draws).sum())} dropped, '
                  f'{int((draws & ~kept).sum())} by the raster')
            check(f'{label}: ... and nothing the raster keeps is marked',
                  not (drop & kept).any())
            rej = raster.reject_mask(clip, tris) if reject \
                else np.zeros(n, bool)
            seen['rejected'] += int((rej & draws).sum())
            if limit is None:
                continue
            cp = clip[tris]
            G = raster.GUARD_BAND
            cut = (((cp[:, :, 2] + cp[:, :, 3]) < 1e-5)
                   | (G * cp[:, :, 3] - np.abs(cp[:, :, 0]) < 0)
                   | (G * cp[:, :, 3] - np.abs(cp[:, :, 1]) < 0)).any(1)
            lim = drop & draws & ~rej
            seen['limited'] += int((lim & ~cut).sum())
            seen['limited after a clip'] += int((lim & cut).sum())
            # the case a vertex stage cannot see: the corners' own box
            # is past the limit, the polygon the guard clip left is not
            front = (cp[:, :, 3] > 1e-3).all(1)
            scr, _iw, _z = raster._clip_to_screen(
                clip, w, h, snap=snap, pixel_shift=shift)
            sx, sy = scr[:, 0][tris], scr[:, 1][tris]
            corners_big = ((sx.max(1) - sx.min(1) > limit[0])
                           | (sy.max(1) - sy.min(1) > limit[1]))
            seen['spared by the clip'] += int(
                (kept & ~rej & cut & front & corners_big).sum())
    for kind, count in seen.items():
        check(f'the soup holds triangles {kind}', count > 0, str(count))
    check('no options, no drops, no work',
          not RTM.frame_drops(verts, tris, vp, w, h).any())


REJECT_LOOKS = [
    ('Near Clip: Reject on the z-buffer', {'near_clip_mode': 'REJECT'},
     'HAL_RT_IDS_D'),
    ("Reject under the ordering table, affine and snapped (the PS1's "
     'raster)',
     {'near_clip_mode': 'REJECT', 'depth_sort': 'PAINTERS',
      'painters_key': 'ORDERING_TABLE', 'ot_length': 4096, 'ot_far': 40.0,
      'tex_perspective': False, 'vertex_snap': True,
      'vertex_snap_grid': 1.0, 'subpixel_precision': 'INTEGER'},
     'HAL_RT_IDS_P'),
]
#: cameras that put the floor across the near plane and the guard band
REJECT_CAMS = [CAM_B, (1.0, -3.0, 0.6), (0.5, -2.0, 0.35), (2.6, -1.2, 0.5)]


def test_a2_a_rejecting_frame_replays_the_frame_at_rest():
    for label, kw, prog in REJECT_LOOKS:
        try:
            st = _settings(**kw)
            sc = _scene(st)
            with fakedevice.installed():
                kit, why, out, _ref = _armed(sc, st)
                if not check(f'{label}: the refine arms a kit',
                             kit is not None, str(why)):
                    continue
                check(f'{label}: ... drawn by {prog}',
                      kit.progs['ids'][0].name == prog
                      and kit.raster['reject'],
                      kit.progs['ids'][0].name)
                seen = _spy_drops(kit)
                shown = 0
                for cam in REJECT_CAMS:
                    ok, info = kit.draw(_cam_copy(sc, cam), out)
                    got = device.read_target(out) if ok else None
                    ref, _r, _f = _frame(sc, st, cam)
                    check(f'{label} at {cam}: the moving frame is the frame '
                          'at rest there',
                          ok and np.array_equal(got[:, :, :3],
                                                ref[:, :, :3]),
                          (f'{_differ_px(got, ref)} px differ' if ok
                           else str(info)[:200]))
                    st_clip = st.copy()
                    st_clip.near_clip_mode = 'CLIP'
                    plain, _r, _f = _frame(sc, st_clip, cam)
                    shown += int(_differ_px(ref, plain) > 0)
                check(f'{label}: the cameras drop triangles, frame by frame',
                      len(seen) == len(REJECT_CAMS) and min(seen) > 0,
                      str(seen))
                check(f'{label}: ... and the drops show (the same frames '
                      'under Clip are other pictures)', shown >= 2,
                      f'{shown} of {len(REJECT_CAMS)}')
                kit.release()
        except Exception:                                       # noqa: BLE001
            check(f'{label}: runs', False, traceback.format_exc())


def test_a3_the_ordering_tables_size_limit_replays():
    """C004 can only drop a polygon at a frame taller than 127 lines (the
    guard clip keeps any polygon inside four frame heights): at 160 x 144
    a camera beside the box drops the face nearest it, as the PS1's GPU
    did."""
    w, h = 160, 144
    aim = (0.0, 0.0, 0.0)
    try:
        st = _settings(depth_sort='PAINTERS', painters_key='ORDERING_TABLE',
                       ot_length=4096, ot_far=40.0)
        sc = _sized(st, w, h)
        with fakedevice.installed():
            _ref, rec, facts = _frame_at(sc, st, (3.2, -3.4, 1.6), aim, w,
                                         h, record=True)
            out = device.Target(w, h)
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
            if not check('the ordering table arms a kit', kit is not None,
                         str(why)):
                return
            check('... with the size limit, and nothing rejected',
                  kit.raster['size_limit'] == (1023.0, 511.0)
                  and not kit.raster['reject'] and kit.raster['drops'],
                  str(kit.raster['size_limit']))
            seen = _spy_drops(kit)
            cam = (2.0, -2.0, 0.6)
            ok, info = kit.draw(_cam_at(sc, cam, aim), out)
            got = device.read_target(out) if ok else None
            ref, _r, _f = _frame_at(sc, st, cam, aim, w, h)
            check('beside the box: the moving frame is the frame at rest',
                  ok and np.array_equal(got[:, :, :3], ref[:, :, :3]),
                  f'{_differ_px(got, ref)} px differ' if ok
                  else str(info)[:200])
            check('... with a polygon dropped by the limit',
                  seen and seen[-1] > 0, str(seen))
            view, _p, vp, _e = R.view_setup(sc, st, w, h)
            m = sc.mesh
            gb1, gb2 = raster.GBuffer(w, h), raster.GBuffer(w, h)
            raster.rasterize(m.verts, m.tris, vp, w, h, gbuf=gb1,
                             opts=raster.RasterOpts(size_limit=LIMIT))
            raster.rasterize(m.verts, m.tris, vp, w, h, gbuf=gb2,
                             opts=raster.RasterOpts())
            moved = int(np.count_nonzero(gb1.tri != gb2.tri))
            check('... that the picture shows', moved > 1000, f'{moved} px')
            kit.release()
    except Exception:                                           # noqa: BLE001
        check('the size limit: runs', False, traceback.format_exc())


def test_a4_the_programs_pass_the_drivers_rules():
    import re
    with fakedevice.installed() as dev:
        for name, (lin, painters, drops) in sorted(
                RTM.MESH_PROGRAMS.items()):
            n2, vert, frag, spec = RTM.mesh_program(lin, painters, drops)
            sh, err = device.compile_mesh(n2, vert, frag, spec)
            check(f'{name}: every name used is declared, and read',
                  n2 == name and sh is not None, str(err))
            check(f'{name}: no declarations in the text',
                  not re.search(r'^\s*(uniform|in|out|layout)\b',
                                vert + frag, re.M))
            pcs = sum(4 * {'floats': 1, 'vec2': 2, 'vec3': 3,
                           'vec4': 4}[k] * len(spec.get(k, ()))
                      for k in ('floats', 'vec2', 'vec3', 'vec4'))
            check(f'{name}: push constants within 128 bytes', pcs <= 128,
                  f'{pcs} bytes')
        check('six programs: a painter\'s pass folds its drops into its '
              'order texture',
              sorted(RTM.MESH_PROGRAMS) == [
                  'HAL_RT_IDS', 'HAL_RT_IDS_D', 'HAL_RT_IDS_P',
                  'HAL_RT_LIN', 'HAL_RT_LIN_D', 'HAL_RT_LIN_P']
              and RTM.mesh_program(False, True, True)[0] == 'HAL_RT_IDS_P'
              and len(dev.mesh['compiles']) == 6)
    # the vertex stage itself: a kept triangle lands where core/raster
    # puts it, a dropped one leaves the clip volume whole
    _n, vert, _f, _s = RTM.mesh_program(False, False, True)
    body = vert.replace('void main()\n{', '''void main()
{
    vec3 hal_b;
    float hal_tid;
    vec2 hal_zw;
    vec4 gl_Position;''', 1)
    src = '''uniform vec3 pos;
uniform vec2 hal_tc;
uniform vec4 hal_m0;
uniform vec4 hal_m1;
uniform vec4 hal_m2;
uniform vec4 hal_m3;
uniform vec4 hal_view;
uniform float hal_yflip;
uniform float hal_kside;
uniform sampler2D hal_keep;
out vec4 Color;
''' + body.rstrip().rstrip('}') + '    Color = gl_Position;\n}\n'
    prog, err = try_compile(src, 'GLSL')
    if not check('the dropping vertex stage compiles', prog is not None,
                 str(err)):
        return
    st = _settings()
    sc = _scene(st)
    _v, _p, vp, _e = R.view_setup(sc, st, W, H)
    vp = np.asarray(vp, np.float32)
    rng = np.random.default_rng(3)
    ntri = 30
    pos = (rng.standard_normal((ntri * 3, 3)) * 1.5
           + np.array([0.0, 0.0, 1.0])).astype(np.float32)
    keep = (np.arange(ntri) % 3 != 1).astype(np.float32)
    tex, side = RTM._square(keep, 0.0)
    n = ntri * 3
    uni = {'pos': pos,
           'hal_tc': np.stack([np.arange(n) // 3, np.arange(n) % 3],
                              1).astype(np.float32),
           'hal_m0': np.tile(vp[0], (n, 1)), 'hal_m1': np.tile(vp[1], (n, 1)),
           'hal_m2': np.tile(vp[2], (n, 1)), 'hal_m3': np.tile(vp[3], (n, 1)),
           'hal_view': np.tile(np.array([W, H, 0.0, 0.0], np.float32),
                               (n, 1)),
           'hal_yflip': np.full(n, 1.0, np.float32),
           'hal_kside': np.full(n, float(side), np.float32),
           'hal_keep': types.SimpleNamespace(width=side, height=side,
                                             pixels=tex)}
    outs, _d = prog.run(uni, {}, n)
    got = np.asarray(outs['Color'], np.float32).reshape(n, 4)
    gone = np.repeat(keep < 0.5, 3)
    check('a dropped triangle leaves the clip volume, all three corners',
          bool((got[gone] == np.array([2.0, 2.0, 2.0, 1.0])).all()))
    clip = raster.clip_positions(pos, vp)
    want = clip.copy()
    want[:, 2] = np.minimum(want[:, 2], want[:, 3])
    check('a kept one is the clip position, as the z-buffer pass writes it',
          float(np.abs(got[~gone] - want[~gone]).max()) < 1e-4,
          f'{float(np.abs(got[~gone] - want[~gone]).max()):.2e}')


# --------------------------------------------------- (B) what a frame proves


#: the demo scene from six times CAM_A's distance: about 4% of an
#: 80 x 60 frame shows geometry -- the startup cube's share of a
#: rendered viewport, which 1.93.0 never tried
FAR = tuple(np.asarray(AIM) + (np.asarray(CAM_A) - np.asarray(AIM)) * 6.0)


def _geo_of(rec):
    for _t, kind, payload in rec.notes.values():
        if kind == 'ids' and payload is not None:
            return np.asarray(payload)[:, :, 3] >= 0.0
    return None


def test_b1_a_small_subject_arms_in_a_fresh_session():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, FAR, record=True)
        geo = _geo_of(rec)
        share = float(geo.mean())
        check('the subject is a small part of the frame, more than the '
              'least that can prove anything',
              share < 0.05 and int(geo.sum()) >= RTM.COVER_MIN_PX,
              f'{share * 100.0:.1f}%, {int(geo.sum())} px')
        check('no orientation is known yet', RTM._session()['flip'] is None)
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('it arms (1.93.0 waited for 5% of the frame)', kit is not None,
              str(why))
        check('... and the orientation is learned from it',
              RTM._session()['flip'] == (False, 1.0),
              str(RTM._session()['flip']))
        if kit is not None:
            near = tuple(np.asarray(AIM)
                         + (np.asarray(CAM_B) - np.asarray(AIM)) * 6.0)
            ok, _i = kit.draw(_cam_copy(sc, near), out)
            got = device.read_target(out) if ok else None
            ref, _r, _f = _frame(sc, st, near)
            check('... and replays the frame at rest',
                  ok and np.array_equal(got[:, :, :3], ref[:, :, :3]))
            kit.release()


def test_b2_a_small_subject_drawn_wrong_is_caught():
    """A third of the subject's pixels on the wrong triangle is under 2%
    of this frame: the whole-frame share alone passed it."""
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed() as dev:
        _ref, rec, facts = _frame(sc, st, FAR, record=True)
        geo = _geo_of(rec)

        def quirk(pix):
            pix = np.array(pix, np.float32)
            cov = np.argwhere(pix[:, :, 3] >= 0.0)[::3]
            pix[cov[:, 0], cov[:, 1], 3] += 1.0
            return pix

        dev.mesh_quirk = quirk
        wrong = len(np.argwhere(geo)[::3])
        check('the wrong pixels are under the whole-frame share',
              wrong / float(W * H) < RTM.IDS_SHARE,
              f'{wrong} px, {wrong / float(W * H) * 100.0:.2f}%')
        out = device.Target(W, H)
        kit, why = RTM.arm(rec, facts[0], facts[1], out)
        check('refused, naming the share of what shows geometry',
              kit is None and 'of those that show geometry' in str(why),
              str(why)[:160])
        check('... a verdict on the structure, not the session',
              RTM._session()['dead'] is None)
        if kit is not None:
            kit.release()


def test_b3_a_small_subject_shaded_wrong_is_caught():
    st = _settings()
    sc = _scene(st)
    with fakedevice.installed():
        _ref, rec, facts = _frame(sc, st, FAR, record=True)
        geo = _geo_of(rec)
        spots = np.argwhere(geo)[::4]
        real = device.draw_many

        def spoiled(draws, read=None, read_region=None):
            got = real(draws, read=read, read_region=read_region)
            if read is not None and read_region is None and \
                    got is not None and got.shape[:2] == geo.shape:
                got = np.array(got, np.float32)
                got[spots[:, 0], spots[:, 1], :3] += 0.5
            return got

        out = device.Target(W, H)
        device.draw_many = spoiled
        try:
            kit, why = RTM.arm(rec, facts[0], facts[1], out)
        finally:
            device.draw_many = real
        check('the spoiled pixels are under the whole-frame share',
              len(spots) / float(W * H) < RTM.TRIAL_SHARE,
              f'{len(spots)} px')
        check('refused, naming the share of what shows geometry',
              kit is None and 'replayed shading' in str(why)
              and 'of the pixels that show geometry' in str(why),
              str(why)[:160])
        if kit is not None:
            kit.release()


# ------------------------------------------------------- (C) half-way cases


def _vertex_program():
    _n, vert, _f, _s = RTM.mesh_program(False, False)
    body = vert.replace('void main()\n{', '''void main()
{
    vec3 hal_b;
    float hal_tid;
    vec2 hal_zw;
    vec4 gl_Position;''', 1)
    src = '''uniform vec3 pos;
uniform vec2 hal_tc;
uniform vec4 hal_m0;
uniform vec4 hal_m1;
uniform vec4 hal_m2;
uniform vec4 hal_m3;
uniform vec4 hal_view;
uniform float hal_yflip;
out vec4 Color;
''' + body.rstrip().rstrip('}') + '    Color = gl_Position;\n}\n'
    prog, err = try_compile(src, 'GLSL')
    if prog is None:
        raise AssertionError(err)
    return prog


def test_c1_a_vertex_half_way_between_grid_points_rounds_to_even():
    """A corner exactly half-way between two points of the snap grid goes
    where numpy.round sends it (core/raster's snap): to the even one.
    1.93.0 rounded half up -- one pixel apart on every such corner. (The
    lone pixels the driver sweeps show are not these: they are ties on
    an edge two triangles share, docs-dev/r257/realtime.md section 2.)"""
    prog = _vertex_program()
    w, h = 64, 32
    eye = np.eye(4, dtype=np.float32)
    for snap in (1.0, 0.5, 2.0):
        # clip x such that (x * 0.5 + 0.5) * 64 = (j + 0.5) * snap,
        # exactly: every corner half-way between two grid points
        js = np.arange(0, int(60 / snap), dtype=np.float32)
        n = js.size
        x = ((js + np.float32(0.5)) * np.float32(snap) / np.float32(32.0)
             - np.float32(1.0)).astype(np.float32)
        y = (np.float32(snap) * np.float32(7.5) / np.float32(16.0)
             - np.float32(1.0)) * np.ones(n, np.float32)
        pos = np.stack([x, y, np.zeros(n, np.float32)],
                       1).astype(np.float32)
        uni = {'pos': pos,
               'hal_tc': np.zeros((n, 2), np.float32),
               'hal_m0': np.tile(eye[0], (n, 1)),
               'hal_m1': np.tile(eye[1], (n, 1)),
               'hal_m2': np.tile(eye[2], (n, 1)),
               'hal_m3': np.tile(eye[3], (n, 1)),
               'hal_view': np.tile(np.array([w, h, snap, 0.0], np.float32),
                                   (n, 1)),
               'hal_yflip': np.full(n, 1.0, np.float32)}
        outs, _d = prog.run(uni, {}, n)
        got = np.asarray(outs['Color'], np.float32).reshape(n, 4)
        sx = (got[:, 0] / got[:, 3] * 0.5 + 0.5) * w
        sy = (got[:, 1] / got[:, 3] * 0.5 + 0.5) * h
        _c, screen, _iw, _z = raster.project(pos, eye, w, h, snap=snap)
        raw = (x * np.float32(0.5) + np.float32(0.5)) * np.float32(w)
        q = raw / np.float32(snap)
        ties = q - np.floor(q) == 0.5
        up = np.floor(q + np.float32(0.5)) * np.float32(snap)
        check(f'snap {snap:g}: the corners sit half-way, and half of them '
              'round differently up and to even',
              ties.all() and int((up != screen[:, 0]).sum()) >= n // 3,
              f'{int(ties.sum())} ties, '
              f'{int((up != screen[:, 0]).sum())} differ')
        check(f'snap {snap:g}: the hardware puts every one where '
              'core/raster does',
              np.array_equal(sx, screen[:, 0])
              and np.array_equal(sy, screen[:, 1]),
              f'{int((sx != screen[:, 0]).sum())} x, '
              f'{int((sy != screen[:, 1]).sum())} y apart')


def test_c2_a_depth_half_way_between_steps_rounds_to_even():
    _n, _v, frag, _s = RTM.mesh_program(False, False)
    src = '''uniform vec2 hal_zw;
uniform vec3 hal_b;
uniform float hal_tid;
uniform float hal_zq;
''' + ''.join(f'uniform float {nm};\n' for nm in RTM.ZENC_FLOATS) + '''out vec4 Color;
''' + frag.replace('void main()\n{', '''void main()
{
    float gl_FragDepth;''', 1).rstrip().rstrip('}') + \
        '    Color = vec4(gl_FragDepth, 0.0, 0.0, 0.0);\n}\n'
    prog, err = try_compile(src, 'GLSL')
    if not check('the fragment stage compiles', prog is not None, str(err)):
        return
    for bits in (8, 12, 16):
        steps = np.float32(RTM.zq_steps(bits))
        # depths whose float32 product with the step count lands exactly
        # half-way, on an EVEN step below: where the two rules part
        k = np.arange(0, int(steps) - 1, 2, dtype=np.float64)
        d = ((k + 0.5) / float(steps)).astype(np.float32)
        z = (d * np.float32(2.0) - np.float32(1.0)).astype(np.float32)
        back = z * np.float32(0.5) + np.float32(0.5)
        prod = back * steps
        tie = (prod - np.floor(prod) == 0.5) & (back == d)
        z = z[tie]
        n = int(z.size)
        if not check(f'{bits} bits: depths half-way between two steps '
                     'exist in float32', n > 4, str(n)):
            continue
        uni = {'hal_zw': np.stack([z, np.ones(n, np.float32)], 1),
               'hal_b': np.zeros((n, 3), np.float32),
               'hal_tid': np.zeros(n, np.float32),
               'hal_zq': np.full(n, float(steps), np.float32)}
        uni.update({nm: np.zeros(n, np.float32) for nm in RTM.ZENC_FLOATS})
        outs, _d = prog.run(uni, {}, n)
        got = np.asarray(outs['Color'], np.float32).reshape(n, 4)[:, 0]
        want = np.asarray(raster.quantize_depth(z, bits), np.float32)
        want01 = np.clip((want * np.float32(0.5) + np.float32(0.5))
                         * np.float32(0.5), 0.0, 1.0)
        up = (np.floor((z * np.float32(0.5) + np.float32(0.5)) * steps
                       + np.float32(0.5)) / steps * np.float32(0.5))
        check(f'{bits} bits: the depth written is quantize_depth\'s at '
              'every half-way depth',
              np.array_equal(got, want01.astype(np.float32)),
              f'{int((got != want01).sum())} of {n} apart')
        check(f'{bits} bits: ... where rounding half up writes another',
              bool((up != want01).all()))


# ---------------------------------------------- (D) the depth encodings


ENCODINGS = ('N64_FLOAT18', 'GC_14E2', 'GC_13E3', 'GC_12E4', 'W_FIXED',
             'VOODOO_W16')


def _frag_program():
    """The z-buffer pass's fragment stage through the front-end, every
    input a uniform; Color.x is what it set gl_FragDepth to."""
    _n, _v, frag, _s = RTM.mesh_program(False, False)
    src = '''uniform vec2 hal_zw;
uniform vec3 hal_b;
uniform float hal_tid;
uniform float hal_zq;
''' + ''.join(f'uniform float {nm};\n' for nm in RTM.ZENC_FLOATS) \
        + 'out vec4 Color;\n' + frag.replace('void main()\n{', '''void main()
{
    float gl_FragDepth;''', 1).rstrip().rstrip('}') + \
        '    Color = vec4(gl_FragDepth, 0.0, 0.0, 0.0);\n}\n'
    prog, err = try_compile(src, 'GLSL')
    if prog is None:
        raise AssertionError(err)
    return prog


def _wparams(near, far):
    A = (far + near) / (far - near)
    B = -2.0 * far * near / (far - near)
    return raster.WParams(near=np.float32(near), far=np.float32(far),
                          A=np.float32(A), B=np.float32(B), is_ortho=False)


def test_d1_the_pass_writes_each_encodings_code():
    """Run by the front-end, the fragment stage writes the code times the
    scale for every encoding, where the code is core/raster.encode_depth's
    of the same NDC z and 1/w -- bit for bit, from the near plane out
    past the far one. The code is the kernel road's own GLSL, cut from
    gpu/craster's text."""
    try:
        prog = _frag_program()
    except Exception:                                           # noqa: BLE001
        check('the fragment stage compiles with the encodings', False,
              traceback.format_exc())
        return
    src = RTM._zkey_source()
    check("the encoders are the kernel road's own text",
          'float hal_zkey(' in src and src in RTM.mesh_program(
              False, False)[2] and src in RTM.mesh_program(
              True, False, True)[2])
    check("... and no painter's pass carries them",
          'hal_zkey' not in RTM.mesh_program(False, True)[2])
    rng = np.random.default_rng(57)
    n = 4000
    near, far = 0.1, 100.0
    wp = _wparams(near, far)
    weye = np.exp(rng.uniform(np.log(near * 0.9), np.log(far * 1.3),
                              n)).astype(np.float32)
    zndc = (float(wp.A) + float(wp.B) / weye.astype(np.float64)).astype(
        np.float32)
    zc = (zndc * weye).astype(np.float32)
    zz = (zc / weye).astype(np.float32)
    iw = (np.float32(1.0) / weye).astype(np.float32)
    zero = np.zeros(n, np.float32)
    for enc in ENCODINGS:
        for bits in ((16, 24) if enc == 'W_FIXED' else (24,)):
            opts = raster.RasterOpts(enc=enc, wparams=wp)
            u = raster.encoding_uniforms(opts, bits)
            scale = RTM.zk_scale(enc, bits)
            uni = {'hal_zw': np.stack([zc, weye], 1),
                   'hal_b': np.zeros((n, 3), np.float32), 'hal_tid': zero,
                   'hal_zq': np.full(n, RTM.zq_steps(bits), np.float32),
                   'hal_zkscale': np.full(n, scale, np.float32)}
            for k in ('hal_zenc', 'hal_wnear', 'hal_wrange', 'hal_wsteps'):
                uni[k] = np.full(n, float(u[k]), np.float32)
            try:
                outs, _d = prog.run(uni, {}, n)
            except Exception:                                   # noqa: BLE001
                check(f'{enc} at {bits} bits: runs', False,
                      traceback.format_exc())
                continue
            got = np.asarray(outs['Color'], np.float32).reshape(n, 4)[:, 0]
            key, _dec = raster.encode_depth(zz, iw, opts, bits)
            want = np.clip(np.asarray(key, np.float32) * np.float32(scale),
                           np.float32(0.0), np.float32(1.0))
            check(f"{enc} at {bits} bits: the depth written is the fill's "
                  f'code x 2^{int(round(np.log2(scale)))}',
                  np.array_equal(got, want),
                  f'{int((got != want).sum())} of {n} apart')
            codes = np.unique(np.asarray(key, np.float32))
            check(f'{enc} at {bits} bits: ... over {codes.size} distinct '
                  'codes, every one below the clear',
                  codes.size > 50 and bool((got < 0.5).all()))


def test_d2_a_frame_under_each_encoding_replays_the_frame_at_rest():
    for enc in ENCODINGS:
        try:
            st = _settings(depth_encoding=enc)
            sc = _scene(st)
            with fakedevice.installed():
                kit, why, out, _ref = _armed(sc, st)
                if not check(f'{enc}: the refine arms a kit',
                             kit is not None, str(why)):
                    continue
                check(f'{enc}: ... with its encoding on record',
                      kit.raster['enc'] == enc, kit.raster['enc'])
                seen = []
                real = device.draw_mesh

                def spy(shader, batch, uniforms, *a, **k):
                    seen.append(dict(uniforms))
                    return real(shader, batch, uniforms, *a, **k)

                device.draw_mesh = spy
                try:
                    for cam in REJECT_CAMS[:3]:
                        ok, info = kit.draw(_cam_copy(sc, cam), out)
                        got = device.read_target(out) if ok else None
                        ref, _r, _f = _frame(sc, st, cam)
                        check(f'{enc} at {cam}: the moving frame is the '
                              'frame at rest there',
                              ok and np.array_equal(got[:, :, :3],
                                                    ref[:, :, :3]),
                              (f'{_differ_px(got, ref)} px differ' if ok
                               else str(info)[:200]))
                finally:
                    device.draw_mesh = real
                want = float(raster.DEPTH_ENCODINGS.index(enc))
                check(f'{enc}: every pass named its encoding to the driver',
                      len(seen) == 3 and all(
                          u['hal_zenc'] == want for u in seen),
                      str([u.get('hal_zenc') for u in seen]))
                kit.release()
        except Exception:                                       # noqa: BLE001
            check(f'{enc}: runs', False, traceback.format_exc())


def test_d3_the_scale_keeps_codes_apart_and_below_the_clear():
    """A code is written at a power of two: exact in float32 and below
    0.5 for every encoding; where every code fits 23 bits the scale is
    2^-24, and a 24-bit unorm depth buffer (round(d * (2^24 - 1))) keeps
    each code apart and below the clear's 2^24 - 1."""
    full = 2 ** 24 - 1
    for enc, bits, top in (('N64_FLOAT18', 24, 2 ** 18 - 1),
                           ('VOODOO_W16', 24, 65535),
                           ('W_FIXED', 16, 2 ** 16 - 1),
                           ('W_FIXED', 23, 2 ** 23 - 1),
                           ('W_FIXED', 24, full), ('GC_14E2', 24, full)):
        s = RTM.zk_scale(enc, bits)
        k = np.unique(np.concatenate([
            np.arange(0, min(top, 70000) + 1),
            np.random.default_rng(bits).integers(0, top + 1, 200000),
            [top - 1, top]])).astype(np.float32)
        d = k * np.float32(s)
        exact = bool(np.array_equal((d.astype(np.float64) / s), k))
        check(f'{enc} at {bits} bits: every code x {s:.3g} is exact and '
              'below 0.5', exact and bool((d < 0.5).all()))
        if top < 2 ** 23:
            u24 = np.round(d.astype(np.float64) * full)
            check(f'{enc} at {bits} bits: ... and stays apart in a 24-bit '
                  'unorm buffer, below its clear',
                  bool((np.diff(u24) > 0).all()) and u24.max() < full)


def test_d4_an_orthographic_camera_takes_linear_as_the_render_does():
    """core/render gives an orthographic camera LINEAR depth under a W
    encoding (w is 1 everywhere): a motion frame does the same."""
    import copy
    st = _settings(depth_encoding='W_FIXED')
    sc = _scene(st)
    kit = RTM.Kit()
    kit.raster = {'enc': 'W_FIXED', 'depth_bits': 24}
    cam = copy.copy(sc.camera)
    view, proj, _vp, _e = R.view_setup(sc, st, W, H)
    persp = kit._zenc(types.SimpleNamespace(camera=cam), proj)
    check('a perspective camera: W_FIXED with its own near and range',
          persp['hal_zenc'] == float(raster.DEPTH_ENCODINGS.index(
              'W_FIXED')) and persp['hal_wnear'] > 0.0
          and persp['hal_wrange'] > 0.0, str(persp))
    cam.type = 'ORTHO'
    flat = kit._zenc(types.SimpleNamespace(camera=cam), proj)
    check('an orthographic camera: LINEAR', flat['hal_zenc'] == 0.0,
          str(flat))
    kit.raster = {'enc': 'VOODOO_W16', 'depth_bits': 24}
    check('... VOODOO_W16 (a W encoding too): LINEAR',
          kit._zenc(types.SimpleNamespace(camera=cam), proj)['hal_zenc']
          == 0.0)
    kit.raster = {'enc': 'N64_FLOAT18', 'depth_bits': 24}
    check("... and a z encoding is the camera's either way",
          kit._zenc(types.SimpleNamespace(camera=cam), proj)['hal_zenc']
          == float(raster.DEPTH_ENCODINGS.index('N64_FLOAT18')))


def test_d5_a_coarse_w_buffer_replays_its_own_ties():
    """W_FIXED at 10 bits draws another picture than LINEAR at 10 bits
    (where the cube meets the floor the two buffers tie different
    fragments): the moving frames are W_FIXED's, pixel for pixel."""
    cams = [(4.1, -7.0, 3.0), (8.0, -14.0, 6.0), (1.0, -3.0, 0.6)]
    try:
        st = _settings(depth_encoding='W_FIXED', depth_precision=10)
        sc = _scene(st)
        lin = _settings(depth_encoding='LINEAR', depth_precision=10)
        sl = _scene(lin)
        with fakedevice.installed():
            kit, why, out, _ref = _armed(sc, st)
            if not check('W_FIXED at 10 bits: the refine arms a kit',
                         kit is not None, str(why)):
                return
            apart = []
            for cam in cams:
                ok, info = kit.draw(_cam_copy(sc, cam), out)
                got = device.read_target(out) if ok else None
                ref, _r, _f = _frame(sc, st, cam)
                other, _r, _f = _frame(sl, lin, cam)
                check(f'W_FIXED at 10 bits at {cam}: the moving frame is '
                      'the frame at rest there',
                      ok and np.array_equal(got[:, :, :3], ref[:, :, :3]),
                      (f'{_differ_px(got, ref)} px differ' if ok
                       else str(info)[:200]))
                apart.append(_differ_px(ref, other))
            check('... and LINEAR at 10 bits is another picture at every '
                  'one of them', min(apart) > 0, str(apart))
            kit.release()
    except Exception:                                           # noqa: BLE001
        check('W_FIXED at 10 bits: runs', False, traceback.format_exc())


# -------------------------------- (E) NOISE at a bit depth is the level snap


def test_e1_noise_at_a_bit_depth_is_the_level_snap_on_both_devices():
    """The CPU's NOISE at a bit depth is DI.ordered_bits with no threshold
    map: the level snap, bit for bit. The QUANT stage draws it, so the
    frame stays on the GPU; the palette road's NOISE is a seeded stream
    and is still refused by name."""
    from ..core import palette as PA
    from ..gpu import chain
    rng = np.random.default_rng(257)
    img = (rng.random((29, 41, 3), dtype=np.float32) * np.float32(1.25)
           - np.float32(0.1))
    for depth, bits in sorted(post.DEPTH_BITS.items()):
        st = _settings(color_depth=depth, dither='NOISE',
                       dither_strength=0.7)
        got = post.reduce_depth(img.copy(), st, seed=11)
        want = PA.snap_bits(img.copy(), *bits)
        road = chain.quant_refusal(st)
        if depth == '8':
            # '8' is the palette road: DI.noise_dither, refused by name
            check("NOISE at '8' (the palette road) is still refused by "
                  'name', 'NOISE dither' in str(road), str(road))
            continue
        check(f'NOISE at {depth} bits: the CPU draws the level snap, bit '
              'for bit', got.dtype == want.dtype and np.array_equal(
                  got.view(np.uint32), want.view(np.uint32)))
        check(f'NOISE at {depth} bits: the colour depth stays on the GPU',
              road is None, str(road))


def test_e2_a_noise_frame_arms_and_replays_the_frame_at_rest():
    try:
        st = _settings(color_depth='16', dither='NOISE', dither_strength=0.7)
        sc = _scene(st)
        with fakedevice.installed():
            kit, why, out, _ref = _armed(sc, st)
            if not check('NOISE at 16 bits: the refine arms a kit',
                         kit is not None, str(why)):
                return
            for cam in REJECT_CAMS[:2]:
                ok, info = kit.draw(_cam_copy(sc, cam), out)
                got = device.read_target(out) if ok else None
                ref, _r, _f = _frame(sc, st, cam)
                check(f'NOISE at 16 bits at {cam}: the moving frame is the '
                      'frame at rest there',
                      ok and np.array_equal(got[:, :, :3], ref[:, :, :3]),
                      (f'{_differ_px(got, ref)} px differ' if ok
                       else str(info)[:200]))
            kit.release()
    except Exception:                                           # noqa: BLE001
        check('NOISE at 16 bits: runs', False, traceback.format_exc())


# ------------------------------------- (F) the sample clamp at one sample


def test_f1_the_clamp_at_one_sample_stays_on_the_gpu_and_arms():
    """C094's clamp at one sample (LightWave's Limit Dynamic Range,
    LIGHTWAVE_56) released the resident frame and clipped on the CPU,
    so the frame could not arm. It is the RESOLVE stage's clamp variant
    at one tap now: min(rgb, 1), the frame kept on the GPU."""
    try:
        st = _settings(aa_clamp_samples=True, global_ambient=(1.0, 1.0, 1.0),
                       global_ambient_level=3.0)
        sc = _scene(st)
        with fakedevice.installed():
            ref, _rec, facts = _frame(sc, st, CAM_B)
            fr = facts[0] if facts else {}
            check('at rest the clamp drew on the resident frame (RESOLVE_C '
                  'at one sample) and nothing released it',
                  (fr.get('resolve') or {}).get('variant') == 'RESOLVE_C'
                  and (fr.get('resolve') or {}).get('ss') == 1
                  and not fr.get('left_gpu'),
                  f"{fr.get('resolve')} {fr.get('left_gpu')!r}")
            st_c = st.copy()
            st_c.render_device = 'CPU'
            cpu, _r, _f = _frame(_scene(st_c), st_c, CAM_B)
            check('... and the picture is the CPU device\'s (within the '
                  'shading twin\'s rounding), clipped at 1.0',
                  float(np.abs(ref[:, :, :3] - cpu[:, :, :3]).max()) <= 6e-6
                  and float(np.asarray(ref)[:, :, :3].max()) <= 1.0,
                  f"{float(np.abs(ref[:, :, :3] - cpu[:, :, :3]).max())}")
            kit, why, out, _ref = _armed(sc, st)
            if not check('the clamped frame arms a kit', kit is not None,
                         str(why)):
                return
            for cam in REJECT_CAMS[:2]:
                ok, info = kit.draw(_cam_copy(sc, cam), out)
                got = device.read_target(out) if ok else None
                want, _r, _f = _frame(sc, st, cam)
                check(f'the clamped frame at {cam}: the moving frame is the '
                      'frame at rest there',
                      ok and np.array_equal(got[:, :, :3], want[:, :, :3]),
                      (f'{_differ_px(got, want)} px differ' if ok
                       else str(info)[:200]))
            kit.release()
    except Exception:                                           # noqa: BLE001
        check('the clamp at one sample: runs', False, traceback.format_exc())


# -------------------------------------------------------------------- main


def main():
    utf8_console()
    fakebpy.install()
    print('R257: the real-time road on a real driver, and what it arms')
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
    print(f'all {len(tests)} R257 real-time tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
