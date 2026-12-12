"""R258: a frame with traced reflections navigates in real time; its
motion frames leave the bounces out, by name.

Three scenes a user sent in -- a pool, a lake under a Bryce sky, a glass
machine -- each kept the real-time viewport off, and two of them for the
same first reason: 'ray-traced reflections'. The ray sweep composites the
bounces on the CPU (gpu/shade._run_sweeps) between two GPU halves of the
frame, so the frame left the GPU after it: the ink, the resolve and the
post chain ran on the CPU and nothing after the shading could be
replayed. Now the sweep runs outside the record (device.record_hold), the
composited frame goes back onto the GPU through one noted upload and one
copy draw (shade._frame_back_up, stages.FRAME_UP), and the frame stays
resident for everything after it -- in an F12 as in a refine. A motion
frame replays the burst and continues from the burst's own target: the
picture without the bounces, named in the panel as glow is.

    (A) the record's hold: nothing inside device.record_hold reaches the
        open record -- no event, no slot, no note; the record's doors are
        back after it, the module's own with no record open; holds nest;
        a record closed inside one stays closed
    (B) a reflective refine arms: the kit names 'traced reflections' as
        left out and the panel says so
    (C) the moving frame IS the standard road's frame with the reflections
        off (ray_reflection off) at another camera, bit for bit, and not
        the frame at rest with them
    (D) the frame at rest is the frame this road drew before, bit for bit,
        in the viewport and in an F12 with a supersample, a glow and an
        outline -- but resident now: the shading is 'kept' and the chain
        starts from the render's own target
    (E) the sweep's draws never reach the record: no draw binds a
        per-frame upload, the first readback is the burst's, the frame's
        way back up is the one 'frame_up' note
    (F) a frame that cannot go back up draws as before, and the kit
        refuses it by name: 'ray-traced reflections'
    (G) refractions are named on their own and left out the same way
    (H) the kit passes the audits of the refines that follow its motion
    (I) the copy pass is a stage like every other: an interface, a grade,
        valid GLSL, and the copy is exact; its upload outlives the queued
        copy (the device's graveyard); the self test measures it
    (J) a frame render() takes off the GPU right after the shading (see-
        through layers on the CPU, a render region) is not copied up

    python -m halcyon.tests.test_r258_realtime_bounces
"""
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_realtime as T
from ..core import post
from ..core import render as R
from ..gpu import device
from ..gpu import frame as FR
from ..gpu import realtime as RTM
from ..gpu import rtrace as RT
from ..gpu import shade as GS
from ..gpu import stages as STG

FAILS = []
W, H = T.W, T.H


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def _cpu_twin(bvh, org, dirs, tmax=1e30):
    """rtrace.intersect_frame without a driver: the kernel IS
    bvh.intersect (gpu/rtrace's own contract), and the fake device's
    compute door has the depth kernel only."""
    return bvh.intersect(org, dirs, tmax), None


def _mirror(sc, _st):
    sc.materials[1].reflect_level = 0.6


def _glass(sc, _st):
    sc.materials[1].opacity = 0.5


def _differ(a, b):
    d = np.abs(np.asarray(a)[:, :, :3] - np.asarray(b)[:, :, :3])
    return int((d.max(axis=2) > 0).sum())


def _setup(prep=_mirror, **kw):
    st = T._settings(raytrace=True, ray_depth=1, **kw)
    sc = T._scene(st)
    prep(sc, st)
    return sc, st


class _NoWayUp:
    """shade._frame_back_up refusing, as a driver that rejects the copy
    would: the road this round replaced."""

    def __enter__(self):
        self.real = GS._frame_back_up
        GS._frame_back_up = lambda *a: (None, None, 'refused for the test')
        return self

    def __exit__(self, *exc):
        GS._frame_back_up = self.real
        return False


# ------------------------------------------------------- (A) the record's hold


def test_a_the_hold():
    with fakedevice.installed():
        plain = {n: getattr(device, n) for n in device.RECORD_NAMES}
        with device.record_hold():
            check('no record open: the hold changes no door',
                  all(getattr(device, n) is plain[n]
                      for n in device.RECORD_NAMES) and not device.held())
        rec = device.record_begin()
        try:
            wrapped = {n: getattr(device, n) for n in device.RECORD_NAMES}
            t0 = device.Target(8, 8)
            sh, _e = device.compile_stage('FRAME_UP', STG.FRAME_UP)
            img = np.zeros((8, 8, 4), np.float32)
            n_ev, n_slots, n_notes = len(rec.events), len(rec.slots), \
                len(rec.notes)
            with device.record_hold():
                check('inside: the module\'s own doors, the record still '
                      'open', all(getattr(device, n) is plain[n]
                                  for n in device.RECORD_NAMES)
                      and device.recording() and device.held())
                tex = device.upload(img)
                device.note(tex, 'frame_up')
                t1 = device.Target(8, 8)
                device.draw_many([(sh, {'resolution': (8.0, 8.0)},
                                   {'source': tex}, t1, 'NONE', False,
                                   None)], read=t1)
                with device.record_hold():
                    check('holds nest', device.held())
                check('... and the outer one still holds', device.held())
                t1.free()
            check('nothing inside reached the record: no event, no slot, '
                  'no note',
                  (len(rec.events), len(rec.slots), len(rec.notes))
                  == (n_ev, n_slots, n_notes))
            check('after it: the record\'s doors again',
                  all(getattr(device, n) is wrapped[n]
                      for n in device.RECORD_NAMES) and not device.held())
            device.draw_many([(sh, {'resolution': (8.0, 8.0)},
                               {'source': device.upload(img)}, t0,
                               'NONE', False, None)])
            check('... which record again',
                  len(rec.events) == n_ev + 1)
            with device.record_hold():
                device.record_end()
            check('a record closed inside a hold stays closed: every door '
                  'is the module\'s own',
                  not device.recording() and not device.held()
                  and all(getattr(device, n) is plain[n]
                          for n in device.RECORD_NAMES))
            t0.free()
        finally:
            device.record_end()
        rec2 = device.record_begin()
        try:
            tex = device.upload(np.zeros((4, 4, 4), np.float32))
            device.note(tex, 'ids')
            check('... and the next record takes notes again (the hold '
                  'count rode the closed one)',
                  rec2.note_of(tex)[0] == 'ids' and not device.held())
        finally:
            device.record_end()


# ------------------------------------------------------------- (B) (C) arming


def test_b_c_a_reflective_frame_arms_and_moves_without_them():
    sc, st = _setup()
    with fakedevice.installed():
        kit, why, out, ref_a = T._armed(sc, st)
        if not check('a frame with traced reflections arms',
                     kit is not None, str(why)):
            return
        try:
            check("the kit names 'traced reflections' as left out",
                  kit.skipped == ('traced reflections',)
                  and RTM.LAST['skipped'] == ('traced reflections',),
                  str(kit.skipped))
            check('the panel says so',
                  'leave out traced reflections' in RTM.status(st),
                  RTM.status(st))
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            ref_b, _r, _f = T._frame(sc, st, T.CAM_B)
            sc2, st2 = _setup(ray_reflection=False)
            plain_b, _r2, _f2 = T._frame(sc2, st2, T.CAM_B)
            check('the moving frame is the standard road\'s frame with the '
                  'reflections off, bit for bit',
                  ok and np.array_equal(got[:, :, :3], plain_b[:, :, :3]),
                  f'{_differ(got, plain_b)} px apart' if ok else str(info))
            n = _differ(got, ref_b) if ok else 0
            check('... and not the frame at rest there, which has them',
                  ok and n > 0, f'{n} px apart')
            check('... opaque', ok and bool((got[:, :, 3] == 1.0).all()))
        finally:
            kit.release()


# ------------------------------------------------------- (D) the frame at rest


def _f12(sc, st, pos):
    """An F12 by the standard road (no viewport shaping): the picture at
    output size and the frame's facts."""
    sc.camera.matrix_world = T.look_at_matrix(pos, T.AIM)
    s2 = st.copy()
    s2._keep_gpu_frame = True
    post.LAST_CHAIN.clear()
    try:
        img = R.render(sc, s2)
        out = post.process(img, s2, frame=0, target_size=(W, H))
        return out, (dict(FR.LAST), dict(post.LAST_CHAIN))
    finally:
        FR.release(s2)


def test_d_the_frame_at_rest_is_the_frame_it_was():
    sc, st = _setup()
    with fakedevice.installed():
        plain, _r, facts = T._frame(sc, st, T.CAM_A)
        rec_pic, _rec, _f = T._frame(sc, st, T.CAM_A, record=True)
        check('the viewport: a recorded refine is the unrecorded one',
              np.array_equal(plain, rec_pic))
        with _NoWayUp():
            before, _r2, facts_b = T._frame(sc, st, T.CAM_A)
        check('the viewport: the picture the road drew before this round, '
              'bit for bit', np.array_equal(plain, before),
              f'{_differ(plain, before)} px apart')
        check('... resident now: the shading kept, the chain from the '
              "render's own target",
              'shade' in (facts[0].get('kept') or ())
              and not facts[0].get('left_gpu')
              and bool(facts[1].get('resident')),
              f'{facts[0]} {facts[1].get("resident")}')
        check('... where before the frame left the GPU after the sweep',
              not facts_b[0].get('kept')
              and not facts_b[1].get('resident'),
              f'{facts_b[0]} {facts_b[1].get("resident")}')
        check('the shading says it went back up',
              GS.LAST_TIMINGS.get('resident') is not None)
    looks = (('a 2x supersample', dict(aa_mode='SUPERSAMPLE',
                                       aa_samples=4)),
             ('a glow', dict(glow=True)),
             ('an outline', dict(outline=True)))
    for label, kw in looks:
        try:
            st3 = T._settings(raytrace=True, ray_depth=1, **kw)
        except AttributeError as exc:
            check(f'F12 with {label}: the setting exists', False, str(exc))
            continue
        sc3 = T.demo_scene(st3)
        st3.resolution_x, st3.resolution_y = W, H
        _mirror(sc3, st3)
        with fakedevice.installed():
            new, f_new = _f12(sc3, st3, T.CAM_A)
            kept = GS.LAST_TIMINGS.get('resident')
            with _NoWayUp():
                old, f_old = _f12(sc3, st3, T.CAM_A)
        check(f'F12 with {label}: the picture it was, bit for bit',
              np.array_equal(new, old), f'{_differ(new, old)} px apart')
        check(f'F12 with {label}: the shading stayed on the GPU',
              bool(kept) and 'shade' in (f_new[0].get('kept') or ()),
              str(f_new[0]))


# --------------------------------------------------------- (E) the record


def test_e_the_sweep_is_not_in_the_record():
    sc, st = _setup()
    with fakedevice.installed():
        _pic, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
        # a per-frame upload with no note is what _build refuses ('is
        # uploaded from the CPU every frame'): the sweep's ray buffers
        # were exactly that. The G-buffer's own ('ids') and the frame's
        # way back up ('frame_up') are noted, and replayed
        sky = (rec.meta.get('shade') or {}).get('sky_shader')
        uploads = [k for e in rec.events
                   if e[0] == 'draw' and e[1] is not sky
                   for k, (tex, sym) in e[3].items()
                   if sym[0] == 'upload' and rec.note_of(tex)[0] is None]
        check('no recorded draw binds a per-frame upload the record cannot '
              'name', not uploads, str(uploads[:3]))
        ups = [k for (_t, k, _p) in rec.notes.values() if k == 'frame_up']
        check('the way back up is one noted upload', len(ups) == 1,
              str(ups))
        reads = [e for e in rec.events if e[0] == 'read']
        sh = rec.meta.get('shade') or {}
        n_before = 0
        for e in rec.events:
            if e[0] == 'read':
                break
            n_before += 1
        check('the first readback is the burst\'s (no sweep read before '
              'it), and the shading says the frame stayed',
              reads and n_before >= 1 and sh.get('resident')
              and sh.get('motion_skips') == ('traced reflections',),
              f'{len(reads)} reads, {sh.get("motion_skips")}')


# ----------------------------------------------------- (F) no way back up


def test_f_a_frame_that_cannot_go_back_up_is_refused_by_name():
    sc, st = _setup()
    with fakedevice.installed():
        with _NoWayUp():
            kit, why, _out, _ref = T._armed(sc, st)
        check("refused by name: 'ray-traced reflections'",
              kit is None and 'ray-traced reflections' in str(why),
              str(why))
        check('the panel says it',
              RTM.status(st).startswith('this frame navigates on drafts')
              and 'ray-traced reflections' in RTM.status(st),
              RTM.status(st))
        if kit is not None:
            kit.release()


# --------------------------------------------------------- (G) refractions


def test_g_refractions_are_named_on_their_own():
    sc, st = _setup(prep=_glass, transparency='NONE')
    with fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('a refractive frame arms', kit is not None, str(why)):
            return
        try:
            check("the kit names 'traced refractions'",
                  kit.skipped == ('traced refractions',), str(kit.skipped))
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            sc2, st2 = _setup(prep=_glass, transparency='NONE',
                              ray_refraction=False)
            plain_b, _r, _f = T._frame(sc2, st2, T.CAM_B)
            check('the moving frame is the frame with the refractions off',
                  ok and np.array_equal(got[:, :, :3], plain_b[:, :, :3]),
                  f'{_differ(got, plain_b)} px apart' if ok else str(info))
        finally:
            kit.release()
    sc, st = _setup(prep=lambda s, t: (_mirror(s, t), setattr(
        s.materials[2], 'opacity', 0.5)), transparency='NONE')
    with fakedevice.installed():
        kit, why, _out, _ref = T._armed(sc, st)
        check('both at once: both named, reflections first',
              kit is not None
              and kit.skipped == ('traced reflections',
                                  'traced refractions'),
              str(getattr(kit, 'skipped', why)))
        if kit is not None:
            kit.release()


# -------------------------------------------------------------- (H) audits


def test_h_the_kit_passes_its_audits():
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
                check(f'audit {i + 1}: the replay at rest is the burst the '
                      'refine read back',
                      ok and got is kit and why is None
                      and kit.audits_left == RTM.AUDITS - 1 - i,
                      f'{why} left {kit.audits_left}')
        finally:
            kit.release()


# ------------------------------------------------------------ (I) the copy


def test_i_the_copy_pass():
    from ..shaders.compiler import try_compile
    check('FRAME_UP has an interface and an EXACT grade',
          STG.INTERFACE.get('FRAME_UP') == {'samplers': ['source'],
                                            'vec2': ['resolution']}
          and STG.VALIDATION.get('FRAME_UP') == ('EXACT', 0.0))
    prog, err = try_compile(STG.FRAME_UP, 'GLSL')
    check('... valid GLSL', prog is not None, str(err))
    rng = np.random.default_rng(4)
    img = (rng.random((H, W, 4)) * 4.0 - 1.0).astype(np.float32)
    img[3, 5] = (np.inf, -np.inf, 0.0, 1.0)
    with fakedevice.installed():
        sh, err = device.compile_stage('FRAME_UP', STG.FRAME_UP)
        tex = device.upload(img)
        t = device.Target(W, H)
        try:
            device.draw_many([(sh, {'resolution': (float(W), float(H))},
                               {'source': tex}, t, 'NONE', False, None)])
            got = device.read_target(t)
        finally:
            t.free()
    check('the copy is the array, bit for bit (infinities included)',
          np.array_equal(got, img))
    out = np.ascontiguousarray(img[:, :, :3])
    with fakedevice.installed():
        tgt, rgba, why = GS._frame_back_up(out, img, W, H)
        try:
            back = device.read_target(tgt) if tgt is not None else None
        finally:
            if tgt is not None:
                tgt.free()
    check('_frame_back_up: the composite\'s rgb, the burst\'s alpha, held '
          'by the target byte for byte',
          why == '' and back is not None and np.array_equal(back, rgba)
          and np.array_equal(rgba[:, :, :3], out)
          and np.array_equal(rgba[:, :, 3], img[:, :, 3]), str(why))
    # (review) the copy is queued, not drawn, when _frame_back_up returns:
    # its upload must outlive the queue -- parked in the device's
    # graveyard until a readback proves the copy ran, never dropped at
    # the return (Vulkan destroys the image under the queued barrier)
    import weakref
    with fakedevice.installed():
        n0 = len(device._GRAVEYARD)
        seen = []
        real_up = device.upload

        def spy(arr, *a, **k):
            t = real_up(arr, *a, **k)
            seen.append(weakref.ref(t))
            return t

        device.upload = spy
        try:
            tgt, _rgba, why = GS._frame_back_up(out, img, W, H)
        finally:
            device.upload = real_up
        try:
            alive = [r() for r in seen]
            check('_frame_back_up parks its upload in the graveyard (alive '
                  'past the return)',
                  why == '' and len(alive) == 1 and alive[0] is not None
                  and any(e[2] is alive[0]
                          for e in device._GRAVEYARD[n0:]),
                  f'{len(seen)} uploads, {len(device._GRAVEYARD) - n0} '
                  'buried')
        finally:
            if tgt is not None:
                tgt.free()
    # (review) the self test measures the copy's EXACT grade on the
    # user's own driver, against the identity
    import importlib
    SELF = importlib.import_module(__package__.rsplit('.tests', 1)[0]
                                   + '.selftest')
    lines_out = []
    with fakedevice.installed():
        SELF.gpu_stages(lines_out)
    lines = {str(ln).split()[0]: str(ln) for ln in lines_out
             if str(ln).strip()}
    ln = lines.get('FRAME_UP', '')
    check('Run Self Test measures FRAME_UP against its CPU reference '
          '(through the fake device: max diff 0.00000)',
          ' ok ' in ln and '0.00000' in ln
          and 'no CPU reference' not in ln and 'FAILED' not in ln,
          ln.strip())


# ------------------------------------------- (J) frames that leave anyway


def test_j_no_copy_for_a_frame_that_leaves_the_gpu_anyway():
    """(review) a frame render() takes off the GPU right after the
    shading -- see-through layers composited on the CPU, a render region
    -- does not pay the upload and the copy for nothing; its picture is
    the one it was."""
    def glass_too(sc, st):
        _mirror(sc, st)
        sc.materials[2].opacity = 0.5

    sc, st = _setup(prep=glass_too, transparency='SORTED')
    with fakedevice.installed():
        new, _f = _f12(sc, st, T.CAM_A)
        reup = 'reup_ms' in GS.LAST_TIMINGS
        with _NoWayUp():
            old, _f2 = _f12(sc, st, T.CAM_A)
    check('see-through layers on the CPU: no copy back up',
          not reup, str(GS.LAST_TIMINGS.get('reup_ms')))
    check('... the picture it was, bit for bit', np.array_equal(new, old),
          f'{_differ(new, old)} px apart')
    sc, st = _setup()
    st.use_border = True
    (st.border_min_x, st.border_min_y,
     st.border_max_x, st.border_max_y) = (0.2, 0.2, 0.8, 0.8)
    with fakedevice.installed():
        new, _f = _f12(sc, st, T.CAM_A)
        reup = 'reup_ms' in GS.LAST_TIMINGS
        with _NoWayUp():
            old, _f2 = _f12(sc, st, T.CAM_A)
    check('a render region: no copy back up', not reup,
          str(GS.LAST_TIMINGS.get('reup_ms')))
    check('... the picture it was, bit for bit', np.array_equal(new, old),
          f'{_differ(new, old)} px apart')
    sc, st = _setup()
    with fakedevice.installed():
        _new, _f = _f12(sc, st, T.CAM_A)
    check('(vacuity) an opaque mirror frame does go back up',
          'reup_ms' in GS.LAST_TIMINGS)


def main():
    utf8_console()
    fakebpy.install()
    print('R258: a frame with traced reflections navigates in real time')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    real_trace = RT.intersect_frame
    RT.intersect_frame = _cpu_twin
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
        RT.intersect_frame = real_trace
    print()
    if FAILS:
        print(f'{len(FAILS)} FAILED:')
        for f in FAILS:
            print(f'  - {f}')
        return 1
    print(f'all {len(tests)} R258 real-time bounce tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
