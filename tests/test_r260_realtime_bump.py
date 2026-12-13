"""R260: a frame with a Bump the CPU evaluates navigates in real time;
its moving frames draw the material without the bump, by name.

A pool, one of three scenes a user sent in, still kept the real-time
viewport off once its traced reflections were left out of moving frames
(1.96): 'a bump height evaluated on the CPU'. Its water's normal runs
through a Bump whose height is a Noise texture, and the Noise family
rides a sin-fract hash a driver's float32 sine decorrelates
(gpu/emit.REFUSED), so the CPU evaluates the height over the frame
(gpu/shade._cpu_height_image) and the shading reads that image. Nothing
a moving camera can replay. Now a motion frame binds a zero image in its
place -- the Bump's neighbour differences are then 0, the normal the
surface's own -- and the panel names it like the bounces; the trial and
the audits replay with the heights the CPU evaluated at their own
camera, which the upload's note now carries.

    (A) the record: a refine's CPU height upload is noted 'cpu_height'
        with the material's name, its id, its sampler and the image
    (B) the frame arms: the kit names "the bump on '<material>'" as left
        out and the panel says so
    (C) the moving frame IS the standard road's frame with the Bump's
        Strength at 0, at another camera, bit for bit -- and not the
        frame at rest with the bump
    (D) the trial replays the frame at rest with the record's own
        heights: without them it would have refused the kit
    (E) the audits replay with the heights the audited refine evaluated:
        they pass, and without those heights an audit refuses
    (F) a Bump the GPU carries (an image height: its pre-pass draws on
        the GPU at every camera) is not left out, and the frame at rest
        is the frame it was, bit for bit
    (G) the view comes back to the very view a frame parked for (a
        numpad view) after motion frames drew elsewhere: the screen shows
        the parked frame, not the last motion frame -- moving or at rest,
        and when the slice itself drew the parked view without the bump

    python -m halcyon.tests.test_r260_realtime_bump
"""
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_realtime as T
from .featurematrix import _sk, region_bump_scene
from .scenebuild import add_normal_mapped_ball
from ..gpu import device
from ..gpu import realtime as RTM

FAILS = []
W, H = T.W, T.H
BUMP_NAME = None                    # the ball's material name, at setup


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def _noise_bump(sc, strength=0.8):
    """The demo ball under a Bump whose height is a Noise texture: the
    pool's water's chain (Noise -> Bump -> Normal), which the GPU's
    emitter refuses and the CPU evaluates into the height pre-pass."""
    add_normal_mapped_ball(sc)
    g = sc.materials[1].graph
    g['nodes']['noise'] = {
        'id': 'noise', 'bl_idname': 'ShaderNodeTexNoise',
        'props': {'noise_dimensions': '3D', 'noise_type': 'FBM',
                  'normalize': True},
        'inputs': [_sk('Vector', 'VECTOR', [0, 0, 0]),
                   _sk('Scale', 'VALUE', 6.0),
                   _sk('Detail', 'VALUE', 2.0),
                   _sk('Roughness', 'VALUE', 0.5),
                   _sk('Lacunarity', 'VALUE', 2.0),
                   _sk('Distortion', 'VALUE', 0.0)],
        'outputs': [{'name': 'Fac', 'type': 'VALUE'},
                    {'name': 'Color', 'type': 'RGBA'}]}
    g['nodes']['bump'] = {
        'id': 'bump', 'bl_idname': 'ShaderNodeBump',
        'props': {'invert': False},
        'inputs': [_sk('Strength', 'VALUE', float(strength)),
                   _sk('Distance', 'VALUE', 0.6),
                   _sk('Height', 'VALUE', 0.5, ['noise', 0]),
                   _sk('Normal', 'VECTOR', [0, 0, 0])],
        'outputs': [{'name': 'Normal', 'type': 'VECTOR'}]}
    for s in g['nodes']['hal']['inputs']:
        if s['name'] == 'Normal':
            s['link'] = ['bump', 0]
        if s['name'] == 'Diffuse Color':
            s['link'] = None
            s['default'] = [0.8, 0.3, 0.2, 1.0]
    return sc


def _setup(strength=0.8, **kw):
    st = T._settings(**kw)
    sc = T._scene(st)
    _noise_bump(sc, strength)
    return sc, st


def _name(sc):
    return str(getattr(sc.materials[1], 'name', '') or '')


def _heights(rec):
    return [p for (_t, k, p) in rec.notes.values() if k == 'cpu_height']


def _differ(a, b):
    d = np.abs(np.asarray(a)[:, :, :3] - np.asarray(b)[:, :, :3])
    return int((d.max(axis=2) > 0).sum())


# --------------------------------------------------------------- (A) record


def test_a_the_record():
    sc, st = _setup()
    with fakedevice.installed():
        _pic, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
    got = _heights(rec)
    check('one CPU height upload, noted', len(got) == 1, str(len(got)))
    if not got:
        return
    p = got[0]
    ok = isinstance(p, tuple) and len(p) == 4
    check("the note says the material, its id, its sampler and the image",
          ok and p[0] == _name(sc) and p[1] == 1
          and str(p[2]).startswith('hal_bump')
          and isinstance(p[3], np.ndarray) and p[3].shape == (H, W, 4),
          str(p[:3]) if ok else repr(p))
    if ok:
        keep = p[3][:, :, 3] > 0.5
        check('the image holds the Noise heights over the ball',
              keep.sum() > 50 and float(np.ptp(p[3][:, :, 0][keep])) > 0.05,
              f'{int(keep.sum())} px, spread '
              f'{float(np.ptp(p[3][:, :, 0][keep])) if keep.any() else 0:.3f}')


# -------------------------------------------------------- (B)(C) arm, move


def test_b_c_the_frame_arms_and_moves_without_the_bump():
    sc, st = _setup()
    bump = f"the bump on '{_name(sc)}'"
    with fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('a frame with a CPU bump arms', kit is not None,
                     str(why)):
            return
        try:
            check('the kit names the bump as left out',
                  kit.skipped == (bump,), str(kit.skipped))
            text = RTM.status(st)
            check('the panel says it',
                  f'moving frames leave out {bump}' in text, text)
            check('the record\'s heights were dropped after the trial',
                  kit.rest_heights is None)
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            check('a moving frame draws', ok, str(info))
            sc0, st0 = _setup(strength=0.0)
            plain_b, _r, _f = T._frame(sc0, st0, T.CAM_B)
            check('the moving frame is the frame with the Bump\'s Strength '
                  'at 0, bit for bit',
                  ok and np.array_equal(got[:, :, :3], plain_b[:, :, :3]),
                  f'{_differ(got, plain_b)} px apart' if ok else str(info))
            ref_b, _r2, _f2 = T._frame(sc, st, T.CAM_B)
            n = _differ(got, ref_b) if ok else 0
            check('... and not the frame at rest there, with the bump',
                  ok and n > 20, f'{n} px apart')
            check('the zero image is the kit\'s, made once',
                  kit.flat is not None)
            flat = kit.flat
            ok2, _i2 = kit.draw(T._cam_copy(sc, T.CAM_C), out)
            check('... and reused by the next moving frame',
                  ok2 and kit.flat is flat)
        finally:
            kit.release()
        check('released with the kit', kit.flat is None)


# ----------------------------------------------------------------- (D) trial


def test_d_the_trial_replays_with_the_records_heights():
    sc, st = _setup()
    with fakedevice.installed():
        _pic, rec, facts = T._frame(sc, st, T.CAM_A, record=True)
        kit, why = RTM.build(rec, facts[0], facts[1])
        if not check('built', kit is not None, str(why)):
            return
        out = device.Target(W, H)
        try:
            check('the kit holds the record\'s heights for its trial',
                  kit.rest_heights is not None
                  and len(kit.rest_heights) == 1)
            kit.rest_heights = None
            why = RTM.trial(kit, out)
            check('(vacuity) without them, the trial refuses the kit',
                  why is not None and 'replayed shading' in str(why),
                  str(why))
        finally:
            kit.release()
    with fakedevice.installed():
        kit, why, _out, _ref = T._armed(sc, st)
        check('with them, the same frame arms', kit is not None, str(why))
        if kit is not None:
            kit.release()


# ---------------------------------------------------------------- (E) audits


def test_e_the_audits_replay_with_the_refines_heights():
    sc, st = _setup()
    with fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        try:
            for i, pos in enumerate((T.CAM_B, T.CAM_C)):
                ok, _info = kit.draw(T._cam_copy(sc, pos), out)
                _r2, rec, facts = T._frame(sc, st, pos, record=True)
                got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
                check(f'audit {i + 1}: the replay at the refine\'s camera, '
                      'with its heights, is the burst it read back',
                      ok and got is kit and why is None
                      and kit.audits_left == RTM.AUDITS - 1 - i,
                      f'{why} left {kit.audits_left}')
        finally:
            kit.release()
    with fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('armed again', kit is not None, str(why)):
            return
        try:
            ok, _info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            _r2, rec, facts = T._frame(sc, st, T.CAM_B, record=True)
            for k, (tex, kind, _p) in list(rec.notes.items()):
                if kind == 'cpu_height':
                    rec.notes[k] = (tex, kind, None)
            got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
            check('(vacuity) an audit without the refine\'s heights '
                  'refuses', got is None and why is not None
                  and 'replayed frame' in str(why), str(why))
        finally:
            kit.release()


# --------------------------------------------- (F) a bump the GPU carries


def test_f_a_bump_the_gpu_carries_is_not_left_out():
    st = T._settings()
    sc = region_bump_scene(st)
    T.PV.shape_settings(st, W, H)
    st.resolution_x, st.resolution_y = W, H
    with fakedevice.installed():
        _pic, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
        check('an image height: no CPU height upload', not _heights(rec))
        kit, why, out, _ref = T._armed(sc, st)
        if not check('it arms', kit is not None, str(why)):
            return
        try:
            check('nothing is left out', kit.skipped == (),
                  str(kit.skipped))
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            check('the moving frame is the standard road\'s, bump and all',
                  ok and np.array_equal(got[:, :, :3], ref_b[:, :, :3]),
                  f'{_differ(got, ref_b)} px apart' if ok else str(info))
        finally:
            kit.release()
    sc, st = _setup()
    with fakedevice.installed():
        a, _r, _f = T._frame(sc, st, T.CAM_A, record=True)
        b, _r2, _f2 = T._frame(sc, st, T.CAM_A)
    check('the frame at rest is the frame it was (recorded or not), bit '
          'for bit', np.array_equal(a, b), f'{_differ(a, b)} px apart')


# ------------------------------------------------- (G) back to the parked view


def _screen(vp):
    """What the next redraw blits: the picture texture() hands over, as
    pixels (a parked frame goes through a stand-in for Blender's upload)."""
    from types import SimpleNamespace as NS
    fake_gpu = NS(types=NS(
        Buffer=lambda kind, n, data: np.asarray(data, np.float32),
        GPUTexture=lambda size, format, data: NS(size=size, data=data,
                                                 free=lambda: None)))
    tex = vp.texture(fake_gpu)
    if tex is vp._rt_tex:
        return np.array(tex.pixels)[:, :, :3]
    w, h = tex.size
    return np.asarray(tex.data, np.float32).reshape(h, w, 4)[:, :, :3]


def test_g_back_at_the_parked_view_the_screen_shows_the_parked_frame():
    sc, st = _setup()
    with fakedevice.installed():
        now = [100.0]
        vp = T._VP(clock=lambda: now[0])
        eng = T._Eng()
        vp.set_scene(sc, st)
        vp.want(T._vcam(sc, T.CAM_A), W, H)
        vp.kick(eng)
        T._wait(vp)
        now[0] += 1.0
        vp.kick(eng)
        T._wait(vp)
        kit = vp._rt_kit
        if not check('armed at rest on a full frame of CAM_A',
                     kit is not None and vp.done_key is not None
                     and vp.done_key[2] is False):
            return
        rest_a = np.array(vp.frame)[:, :, :3]
        try:
            T._move(vp, eng, sc, T.CAM_B)
            ok = vp._rt_step(vp.slices.pop())
            check('a slice draws CAM_B and the screen shows it',
                  ok is True and vp._rt_show
                  and _differ(_screen(vp), rest_a) > 0)
            now[0] += 0.05
            r = T._move(vp, eng, sc, T.CAM_A)
            got = _screen(vp)
            check('back at CAM_A while moving: no slice, and the screen '
                  'shows the parked frame of CAM_A, bit for bit',
                  r is False and not vp.slices and not vp._rt_show
                  and np.array_equal(got, rest_a),
                  f'{_differ(got, rest_a)} px apart')
            now[0] += 1.0
            r = vp.kick(eng)
            got = _screen(vp)
            check('at rest: nothing kicks, the parked frame stays',
                  r is False and not vp.busy
                  and np.array_equal(got, rest_a),
                  f'{_differ(got, rest_a)} px apart')
            # the slice itself draws the parked view: the view came back
            # before the slice scheduled for CAM_B ran
            now[0] += 0.05
            T._move(vp, eng, sc, T.CAM_B)
            check('a move to CAM_B schedules a slice, though the motion '
                  'target still holds CAM_B (it is not on screen)',
                  len(vp.slices) == 1 and vp._rt_pending)
            vp.want(T._vcam(sc, T.CAM_A), W, H)
            ok = vp._rt_step(vp.slices.pop())
            moving_a = np.array(vp._rt_tex.pixels)[:, :, :3]
            check('the slice drew CAM_A without the bump (so a screen '
                  'that kept it would be wrong)',
                  ok is True and _differ(moving_a, rest_a) > 0,
                  f'{_differ(moving_a, rest_a)} px apart')
            r = vp.kick(eng)
            got = _screen(vp)
            check('the next redraw shows the parked frame of CAM_A, with '
                  'the bump, bit for bit',
                  r is False and not vp._rt_show
                  and np.array_equal(got, rest_a),
                  f'{_differ(got, rest_a)} px apart')
        finally:
            vp._rt_drop(vp._rt_kit)
            vp._rt_kit = None


def main():
    utf8_console()
    fakebpy.install()
    print('R260: a frame with a CPU bump navigates in real time')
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
        RTM.SLOW_FRAME_MS = T.SLOW_FRAME_MS_REAL
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R260 real-time bump tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
