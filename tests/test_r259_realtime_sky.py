"""R259: a frame under a sky the CPU draws navigates in real time; its
moving frames draw that sky from a map baked once per world.

A lake under a Bryce sky, one of three scenes a user sent in, kept the
real-time viewport off for its first reason: 'the sky draws on the CPU
(the Bryce Sky Lab is evaluated on the CPU)'. The GPU's sky pass has no
Bryce, painted, starfield or physical sky, so the CPU composited the sky
after the shading and the frame left the GPU with it: the ink, the
resolve and the post chain ran on the CPU, and nothing after the shading
could be replayed. Each of the four is a function of the view direction
alone (Bryce's clouds too, at their defaults), so a recorded refine now
puts the composited frame back up (render._sky_frame_up: one noted
upload, one exact copy), the frame stays resident for everything after
it, and the kit bakes the world over the whole sphere once: moving frames
draw the sky through the GPU's own HDRI pass from that map. The frame at
rest still evaluates the sky per pixel, as before, and the panel says the
moving frames draw it from a baked map.

    (A) the bake: its texel centres are the HDRI lookup's own (the exact
        inverse of env_equirect_uv); each texel is the world's own sky
        (render.world_color) there; an arm under the same world reuses
        the map, an edited world or another time bakes anew; the map's
        upload is cached under its key, the map is never hashed
    (B) a Bryce frame arms: the kit says what it approximates, the panel
        says so, nothing is left out
    (C) the moving frame IS the standard road's frame under an HDRI world
        holding the very map, bit for bit; its surfaces are the frame at
        rest's; its sky is the sky drawn per pixel on the CPU there, but
        for the map's sampling (the sun in view: a map turned by 2
        degrees would fail it)
    (D) the frame at rest is the frame it was, bit for bit -- the
        viewport's, resident now, and an F12's, which never goes up
    (E) the record: the frame's way back up is one 'frame_up' note naming
        the sky, nothing else uploads per frame, the shading's mark says
        what the CPU drew
    (F) skies a bake cannot stand in for are refused by name, and their
        frames are not copied up for nothing: Bryce clouds that slide
        past the camera, a cloud deck measured from the ground, an
        infinite ground plane
    (G) with traced reflections as well: the reflections are left out and
        the sky is baked, both named, and the moving frame is the frame
        with the reflections off under the map
    (H) a frame the CPU edited otherwise (fog composited on the CPU) does
        not go up, and the panel names that edit, not the sky
    (I) the kit passes the audits of the refines that follow its motion
    (J) (review of 1.96.0) a refusal names what holds the frame: the
        traced bounces are left out of moving frames, so a mirror under
        the CPU's fog is refused for the fog; a glass-only frame that
        cannot go back up is refused for its refractions, and says why
        its copy was not made
    (K) (review of 1.96.0) a frame render() takes off the GPU right after
        the shading -- an edge smooth, an adaptive second pass, a debug
        pass -- is not copied up for nothing, and its picture is the one
        it was

    python -m halcyon.tests.test_r259_realtime_sky
"""
import contextlib
import copy
import sys
import traceback

import numpy as np

from . import utf8_console
from . import fakebpy
from . import fakedevice
from . import test_r255_realtime as T
from ..core import render as R
from ..core.texture import env_equirect_uv
from ..gpu import device
from ..gpu import realtime as RTM
from ..gpu import rtrace as RT
from ..gpu import shade as GS
from ..gpu import sky as GSKY

FAILS = []
W, H = T.W, T.H
BAKE = (512, 256)          # the map's size in this test (the field's 2048)


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


@contextlib.contextmanager
def _bake_size(w=BAKE[0], h=BAKE[1]):
    old = (RTM.SKY_BAKE_W, RTM.SKY_BAKE_H)
    RTM.SKY_BAKE_W, RTM.SKY_BAKE_H = int(w), int(h)
    RTM._SKY_BAKES.clear()
    try:
        yield
    finally:
        RTM.SKY_BAKE_W, RTM.SKY_BAKE_H = old
        RTM._SKY_BAKES.clear()


def _bryce(sc, _st, **kw):
    world = copy.copy(sc.world)
    world.mode = 'BRYCE'
    for k, v in kw.items():
        if not hasattr(world, k):
            raise AttributeError(f'no world field called {k}')
        setattr(world, k, v)
    sc.world = world


def _setup(world_kw=None, prep=None, **kw):
    st = T._settings(**kw)
    sc = T._scene(st)
    _bryce(sc, st, **(world_kw or {}))
    if prep is not None:
        prep(sc, st)
    return sc, st


def _mirror(sc, _st):
    sc.materials[1].reflect_level = 0.6


def _cpu_twin(bvh, org, dirs, tmax=1e30):
    return bvh.intersect(org, dirs, tmax), None


@contextlib.contextmanager
def _rays_on_cpu():
    """rtrace.intersect_frame without a driver (the fake device's compute
    door has the depth kernel only): the kernel IS bvh.intersect."""
    real = RT.intersect_frame
    RT.intersect_frame = _cpu_twin
    try:
        yield
    finally:
        RT.intersect_frame = real


@contextlib.contextmanager
def _under_the_map(sc, bake):
    """The scene under an HDRI world holding the kit's map: the standard
    road then draws the GPU sky pass from the very texture the moving
    frames draw from (prepare_textures hands it over as 'world_env')."""
    world0 = sc.world
    real = R.prepare_textures

    def with_map(scene, settings):
        out = dict(real(scene, settings))
        out.update(bake.textures)
        return out

    sc.world = bake.world
    R.prepare_textures = with_map
    try:
        yield
    finally:
        R.prepare_textures = real
        sc.world = world0


@contextlib.contextmanager
def _no_way_up():
    real = R._sky_frame_up
    R._sky_frame_up = lambda *a, **k: None
    try:
        yield
    finally:
        R._sky_frame_up = real


def _differ(a, b):
    d = np.abs(np.asarray(a)[:, :, :3] - np.asarray(b)[:, :, :3])
    return int((d.max(axis=2) > 0).sum())


def _sky_mask(sc, st, pos):
    """The pixels no surface covers at `pos` (the raster's ids)."""
    _pic, rec, _f = T._frame(sc, st, pos, record=True)
    ids = None
    for _tex, kind, payload in rec.notes.values():
        if kind == 'ids' and payload is not None:
            ids = np.asarray(payload)
    if ids is None:
        return None
    # gpu/gbuffer.pack_ids: the triangle id rides the alpha channel
    return ids.reshape(ids.shape[0], ids.shape[1], -1)[:, :, 3] < 0


# ------------------------------------------------------------- (A) the bake


def test_a_the_bake():
    sc, st = _setup()
    with _bake_size():
        Wb, Hb = BAKE
        d = RTM._equirect_dirs(Wb, Hb)
        u, v = env_equirect_uv(d.astype(np.float64))
        iu = (np.arange(Wb) + 0.5) / Wb
        jv = (np.arange(Hb) + 0.5) / Hb
        du = np.abs(u.reshape(Hb, Wb) - iu[None, :]).max()
        dv = np.abs(v.reshape(Hb, Wb) - jv[:, None]).max()
        check('the texel centres are the HDRI lookup\'s own (u, v)',
              du < 1e-5 and dv < 1e-5, f'du {du:.2e} dv {dv:.2e}')
        check('... unit directions',
              np.abs(np.linalg.norm(d, axis=1) - 1.0).max() < 1e-5)
        eye = np.asarray(T.CAM_A, np.float32)
        bake, why = RTM.bake_sky(sc, st, eye, {})
        if not check('a Bryce world bakes', bake is not None, str(why)):
            return
        check('... the map is the size asked, opaque, finite',
              bake.pixels.shape == (Hb, Wb, 4)
              and bool((bake.pixels[:, :, 3] == 1.0).all())
              and bool(np.isfinite(bake.pixels).all()),
              str(bake.pixels.shape))
        # (one band at this size: the bake's own single call)
        want = np.asarray(R.world_color(sc, st, d, {}, d.shape[0],
                                        eye=eye), np.float32)
        got = bake.pixels[:, :, :3].reshape(-1, 3)
        check('each texel is the world\'s own sky there (world_color), '
              'bit for bit', np.array_equal(got, want),
              f'max {np.abs(got - want).max():.3g}')
        check('... a sky with something in it',
              float(np.ptp(bake.pixels[:, :, :3])) > 0.05)
        again, _w = RTM.bake_sky(sc, st, eye, {})
        check('an arm under the same world reuses the map', again is bake)
        far, _w = RTM.bake_sky(sc, st, eye + np.float32(3.0), {})
        check('... from another eye too (the default Bryce clouds are '
              'linked to the view and the deck is fixed)', far is bake)
        sc.world = copy.copy(sc.world)
        sc.world.sun_elevation = float(sc.world.sun_elevation) + 7.0
        moved, _w = RTM.bake_sky(sc, st, eye, {})
        check('an edited world bakes anew',
              moved is not None and moved is not bake
              and not np.array_equal(moved.pixels, bake.pixels))
        sc.time = float(getattr(sc, 'time', 0.0) or 0.0) + 1.5
        later, _w = RTM.bake_sky(sc, st, eye, {})
        check('... another time too', later is not None and later is not
              moved)
        check('the maps kept are bounded',
              len(RTM._SKY_BAKES) <= RTM.SKY_BAKES_KEPT,
              str(len(RTM._SKY_BAKES)))
        p, why = GSKY.plan(RTM._SkyScene(sc, later.world), st, W, H,
                           np.eye(4, dtype=np.float32),
                           np.zeros(3, np.float32), later.textures)
        check('the HDRI pass draws the map, its upload kept under the '
              'bake\'s key', p is not None and p['env'] is
              later.textures['world_env']
              and p['env_key'][:2] == ('sky_env', 'baked'),
              str(why if p is None else p['env_key']))
        tex = later.textures['world_env']
        check('... the key is the bake\'s own (no hash of the map per '
              'frame)', p is not None and p['env_key'] ==
              ('sky_env', 'baked') + tuple(tex.bake_key)
              and tex.bake_key[1:] == (BAKE[0], BAKE[1]),
              str(None if p is None else p['env_key']))


# ---------------------------------------------- (B)(C) arm and move with it


def test_b_c_a_bryce_frame_arms_and_moves_under_the_map():
    sc, st = _setup()
    with _bake_size(), fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('a frame under a Bryce sky arms', kit is not None,
                     str(why)):
            return
        try:
            check('the kit says what it approximates and leaves nothing '
                  'out', kit.approx == ('the sky from a baked map',)
                  and kit.skipped == ()
                  and RTM.LAST.get('approx') == kit.approx,
                  f'{kit.approx} {kit.skipped}')
            text = RTM.status(st)
            check('the panel says so',
                  'moving frames draw the sky from a baked map' in text
                  and 'leave out' not in text, text)
            check('the kit holds the map',
                  kit.sky_bake is not None
                  and kit.sky_bake.pixels.shape == (BAKE[1], BAKE[0], 4))
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            with _under_the_map(sc, kit.sky_bake):
                ref_b, _r, facts_b = T._frame(sc, st, T.CAM_B)
            check('the reference draws its sky on the GPU from the map',
                  not GS.LAST_TIMINGS.get('sky_why'),
                  str(GS.LAST_TIMINGS.get('sky_why')))
            check('the moving frame IS the standard road\'s frame under '
                  'the map, bit for bit',
                  ok and np.array_equal(got, ref_b),
                  f'{_differ(got, ref_b)} px apart' if ok else str(info))
            cpu_b, _r2, _f2 = T._frame(sc, st, T.CAM_B)
            sky = _sky_mask(sc, st, T.CAM_B)
            if ok and sky is not None:
                d = np.abs(got[:, :, :3] - cpu_b[:, :, :3]).max(axis=2)
                core = ~sky
                for ax in (0, 1):
                    for sh in (-1, 1):
                        core &= ~np.roll(sky, sh, axis=ax)
                check('the surfaces away from the sky\'s edge are the frame '
                      'at rest\'s', int(core.sum()) > 500
                      and np.array_equal(got[core][:, :3],
                                         cpu_b[core][:, :3]),
                      f'{int((d[core] > 0).sum())} of {int(core.sum())} '
                      'apart')
            check('... opaque', ok and bool((got[:, :, 3] == 1.0).all()))
        finally:
            kit.release()


def test_c_the_map_is_the_sky_in_view():
    """The bake's fidelity where a wrong map would show: the sun low in
    the moving camera's view, no clouds (Bryce's cloud deck carries
    detail finer than a pixel at this size, which a map of any size
    smooths: the moving frame's clouds are softer, by design). Measured
    at this test's map: the right one 0.001 apart on average and 99% of
    the sky within 0.004 (the disc's rim apart); a map turned 2 degrees
    0.011 and 0.057; mirrored 0.075 and 0.26."""
    sc, st = _setup(world_kw=dict(clouds=False, stratus=False,
                                  sun_rotation=2.11, sun_elevation=0.08))
    with _bake_size(), fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('a cloudless Bryce frame arms', kit is not None,
                     str(why)):
            return
        try:
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            cpu_b, _r, _f = T._frame(sc, st, T.CAM_B)
            sky = _sky_mask(sc, st, T.CAM_B)
            if not check('the sky is in view', ok and sky is not None
                         and int(sky.sum()) > 500, str(info)):
                return
            d = np.abs(got[:, :, :3] - cpu_b[:, :, :3]).max(axis=2)[sky]
            sun = np.abs(cpu_b[:, :, :3] - np.median(
                cpu_b[sky][:, :3], axis=0)).max(axis=2)[sky]
            check('the sun is in view (a map turned or mirrored would '
                  'show)', float(sun.max()) > 0.2, f'{float(sun.max()):.3f}')
            check('the moving frame\'s sky is the sky drawn per pixel on '
                  'the CPU, but for the map\'s own sampling',
                  float(d.mean()) < 0.004
                  and float(np.percentile(d, 99)) < 0.01,
                  f'{d.size} px: mean {float(d.mean()):.5f}, p99 '
                  f'{float(np.percentile(d, 99)):.5f}, max '
                  f'{float(d.max()):.3f}')
        finally:
            kit.release()


# ------------------------------------------------------- (D) the frame at rest


def _f12(sc, st, pos):
    from ..core import post
    from ..gpu import frame as FR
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
    with _bake_size(), fakedevice.installed():
        plain, _r, facts_p = T._frame(sc, st, T.CAM_A)
        rec_pic, _rec, facts = T._frame(sc, st, T.CAM_A, record=True)
        with _no_way_up():
            before, _r2, facts_b = T._frame(sc, st, T.CAM_A, record=True)
        check('the viewport: a recorded refine is the unrecorded one, '
              'bit for bit', np.array_equal(plain, rec_pic),
              f'{_differ(plain, rec_pic)} px apart')
        check('... and the picture the road drew before this round',
              np.array_equal(before, rec_pic),
              f'{_differ(before, rec_pic)} px apart')
        check('... resident now: the shading kept, the chain from the '
              "render's own target",
              'shade' in (facts[0].get('kept') or ())
              and not facts[0].get('left_gpu')
              and bool(facts[1].get('resident')),
              f'{facts[0]} {facts[1].get("resident")}')
        check('... where before the frame left the GPU with the sky',
              not facts_b[1].get('resident'),
              f'{facts_b[0]} {facts_b[1].get("resident")}')
        check('an unrecorded refine never goes up',
              not facts_p[1].get('resident'), str(facts_p[0]))
        new, f_new = _f12(sc, st, T.CAM_A)
        with _no_way_up():
            old, _f_old = _f12(sc, st, T.CAM_A)
        check('F12: the picture it was, bit for bit',
              np.array_equal(new, old), f'{_differ(new, old)} px apart')
        check('F12: no copy up (no record is open)',
              'shade' not in (f_new[0].get('kept') or ()),
              str(f_new[0]))


# --------------------------------------------------------- (E) the record


def test_e_the_record():
    sc, st = _setup()
    with _bake_size(), fakedevice.installed():
        _pic, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
        ups = [p for (_t, k, p) in rec.notes.values()
               if k == 'frame_up' and p is not None]
        check("the way back up is one noted upload, named 'sky'",
              ups == ['sky'], str(ups))
        uploads = [k for e in rec.events if e[0] == 'draw'
                   for k, (tex, sym) in e[3].items()
                   if sym[0] == 'upload' and rec.note_of(tex)[0] is None]
        check('no recorded draw binds a per-frame upload the record cannot '
              'name', not uploads, str(uploads[:3]))
        sh = rec.meta.get('shade') or {}
        check('the shading\'s mark: resident, the CPU\'s sky named',
              sh.get('resident') is True
              and 'Bryce' in str(sh.get('motion_sky'))
              and sh.get('sky_up_ok') is True
              and sh.get('sky_shader') is None,
              f"{sh.get('resident')} {sh.get('motion_sky')!r}")
        reads = [i for i, e in enumerate(rec.events) if e[0] == 'read']
        copy_at = [i for i, e in enumerate(rec.events)
                   if e[0] == 'draw' and any(
                       rec.note_of(tex) == ('frame_up', 'sky')
                       for (tex, _s) in e[3].values())]
        check('the copy draws after the burst\'s readback',
              len(copy_at) == 1 and reads and reads[0] < copy_at[0],
              f'reads {reads[:3]} copy {copy_at}')


# ------------------------------------------------------- (F) refused by name


def test_f_skies_a_bake_cannot_stand_in_for():
    cases = (
        ('clouds that slide past the camera',
         dict(clouds=True, link_clouds_to_view=False),
         'Link Clouds to View is off'),
        ('a cloud deck measured from the ground',
         dict(clouds=True, fixed_cloud_plane=False),
         'Fixed Cloud Plane is off'),
        ('an infinite ground plane', dict(ground_plane=True),
         'infinite ground plane'),
    )
    for label, kw, said in cases:
        sc, st = _setup(world_kw=kw)
        with _bake_size(), fakedevice.installed():
            kit, why, _out, _ref = T._armed(sc, st)
            check(f'{label}: refused by name',
                  kit is None and said in str(why)
                  and 'the sky draws on the CPU' in str(why), str(why))
            check(f'{label}: the panel says it',
                  said in RTM.status(st), RTM.status(st))
            _pic, rec, _f = T._frame(sc, st, T.CAM_A, record=True)
            ups = [p for (_t, k, p) in rec.notes.values()
                   if k == 'frame_up' and p == 'sky']
            check(f'{label}: no copy up for nothing', not ups, str(ups))
            check(f'{label}: no map baked', not RTM._SKY_BAKES)
            if kit is not None:
                kit.release()


# ------------------------------------------------- (G) with traced bounces


def test_g_with_traced_reflections():
    sc, st = _setup(prep=_mirror, raytrace=True, ray_depth=1)
    with _bake_size(), _rays_on_cpu(), fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('a reflective frame under a Bryce sky arms',
                     kit is not None, str(why)):
            return
        try:
            check('the reflections are left out and the sky is baked, '
                  'both named', kit.skipped == ('traced reflections',)
                  and kit.approx == ('the sky from a baked map',),
                  f'{kit.skipped} {kit.approx}')
            text = RTM.status(st)
            check('the panel says both',
                  'leave out traced reflections' in text
                  and 'draw the sky from a baked map' in text, text)
            ok, info = kit.draw(T._cam_copy(sc, T.CAM_B), out)
            got = device.read_target(out) if ok else None
            sc2, st2 = _setup(prep=_mirror, raytrace=True, ray_depth=1,
                              ray_reflection=False)
            with _under_the_map(sc2, kit.sky_bake):
                plain_b, _r, _f = T._frame(sc2, st2, T.CAM_B)
            check('the moving frame is the frame with the reflections off '
                  'under the map, bit for bit',
                  ok and np.array_equal(got, plain_b),
                  f'{_differ(got, plain_b)} px apart' if ok else str(info))
            ref_b, _r3, _f3 = T._frame(sc, st, T.CAM_B)
            n = _differ(got, ref_b) if ok else 0
            check('... and not the frame at rest there', ok and n > 0,
                  f'{n} px apart')
        finally:
            kit.release()


# ----------------------------------------- (H) a frame the CPU edited else


def test_h_a_frame_the_cpu_edited_otherwise():
    sc, st = _setup(fog=True)
    old = GS.FOG_ON_GPU
    GS.FOG_ON_GPU = False
    try:
        with _bake_size(), fakedevice.installed():
            _pic, rec, facts = T._frame(sc, st, T.CAM_A, record=True)
            sh = rec.meta.get('shade') or {}
            fog_cpu = any((b or {}).get('fog_cpu')
                          for _m, _n, _s, b in sh.get('passes') or ())
            check('the fog composites on the CPU (the module switch)',
                  fog_cpu)
            ups = [p for (_t, k, p) in rec.notes.values()
                   if k == 'frame_up' and p == 'sky']
            check('the frame does not go up', not ups
                  and not sh.get('resident') and not sh.get('sky_up_ok'),
                  f'{ups} {sh.get("resident")}')
            kit, why, _out, _ref = T._armed(sc, st)
            check('refused, naming the fog and not the sky',
                  kit is None and 'fog composited on the CPU' in str(why),
                  str(why))
            if kit is not None:
                kit.release()
    finally:
        GS.FOG_ON_GPU = old


# -------------------------------------------------------------- (I) audits


def test_i_the_kit_passes_its_audits():
    sc, st = _setup()
    with _bake_size(), fakedevice.installed():
        kit, why, out, _ref = T._armed(sc, st)
        if not check('armed', kit is not None, str(why)):
            return
        try:
            n0 = len(RTM._SKY_BAKES)
            for i, pos in enumerate((T.CAM_B, T.CAM_C)):
                ok, _info = kit.draw(T._cam_copy(sc, pos), out)
                _r2, rec, facts = T._frame(sc, st, pos, record=True)
                got, why = RTM.arm(rec, facts[0], facts[1], out, prior=kit)
                check(f'audit {i + 1}: the replay at rest is the burst the '
                      'refine read back',
                      ok and got is kit and why is None
                      and kit.audits_left == RTM.AUDITS - 1 - i,
                      f'{why} left {kit.audits_left}')
            check('the audits baked nothing new',
                  len(RTM._SKY_BAKES) == n0, str(len(RTM._SKY_BAKES)))
        finally:
            kit.release()


# ------------------------------------ (J) the refusal names what holds it


@contextlib.contextmanager
def _no_copy_up():
    """shade._frame_back_up refusing, as a driver that rejects the copy
    would (R258's test F does the same)."""
    real = GS._frame_back_up
    GS._frame_back_up = lambda *a: (None, None, 'refused for the test')
    try:
        yield
    finally:
        GS._frame_back_up = real


def _plain_world(prep, **kw):
    st = T._settings(raytrace=True, ray_depth=1, **kw)
    sc = T._scene(st)
    prep(sc, st)
    return sc, st


def _glass(sc, _st):
    sc.materials[1].opacity = 0.5


def test_j_the_refusal_names_what_holds_the_frame():
    sc, st = _plain_world(_mirror, fog=True)
    with _rays_on_cpu(), fakedevice.installed():
        _pic, rec, _facts = T._frame(sc, st, T.CAM_A, record=True)
        sh = rec.meta.get('shade') or {}
        check("a mirror's fog lands after the readback (fog_cpu), with "
              'the module switch on',
              GS.FOG_ON_GPU and any(
                  (b or {}).get('fog_cpu')
                  for _m, _n, _s, b in sh.get('passes') or ()))
        kit, why, _out, _ref = T._armed(sc, st)
        check('a mirror under the fog: refused for the fog, not for the '
              'reflections',
              kit is None and 'fog composited on the CPU' in str(why)
              and 'reflections' not in str(why), str(why))
        text = RTM.status(st)
        check('the panel says it',
              text.startswith('this frame navigates on drafts')
              and 'fog composited on the CPU' in text, text)
        if kit is not None:
            kit.release()
    sc, st = _plain_world(_glass, transparency='NONE')
    with _rays_on_cpu(), fakedevice.installed(), _no_copy_up():
        kit, why, _out, _ref = T._armed(sc, st)
        check('glass alone that cannot go back up: refused for its '
              'refractions, with the reason its copy was not made',
              kit is None and 'ray-traced refractions' in str(why)
              and 'reflections' not in str(why)
              and 'refused for the test' in str(why), str(why))
        if kit is not None:
            kit.release()
    sc, st = _plain_world(lambda s, t: (_mirror(s, t), setattr(
        s.materials[2], 'opacity', 0.5)), transparency='NONE')
    with _rays_on_cpu(), fakedevice.installed(), _no_copy_up():
        kit, why, _out, _ref = T._armed(sc, st)
        check('a mirror and glass: both named',
              kit is None
              and 'ray-traced reflections and refractions' in str(why),
              str(why))
        if kit is not None:
            kit.release()


# ------------------------------------------ (K) frames that leave anyway


def test_k_no_copy_for_a_frame_that_leaves_the_gpu_anyway():
    cases = (('an edge smooth', dict(aa_mode='EDGE')),
             ('an adaptive second pass', dict(aa_mode='ADAPTIVE',
                                              aa_samples=2)),
             ('a debug pass', dict(debug_pass='NORMAL')))
    for label, kw in cases:
        sc, st = _plain_world(_mirror)
        # after the scene: its viewport shaping (preview.shape_settings)
        # sets the anti-aliasing an F12 would not have
        for k, v in kw.items():
            setattr(st, k, v)
        # the frame's own shading, read where render() takes it off the
        # GPU: the adaptive pass's refines are frames of their own (each
        # an ordinary frame, aa NONE, that may go up for its ink and its
        # resolve); the timings at the end would be the last refine's
        at_exit = []
        real_ar = R._adaptive_refine

        def adaptive_spy(*a, **k):
            at_exit.append(dict(GS.LAST_TIMINGS))
            return real_ar(*a, **k)

        R._adaptive_refine = adaptive_spy
        try:
            with _rays_on_cpu(), fakedevice.installed():
                new, _f = _f12(sc, st, T.CAM_A)
                timings = at_exit[0] if at_exit else dict(GS.LAST_TIMINGS)
                with _no_copy_up():
                    old, _f2 = _f12(sc, st, T.CAM_A)
        finally:
            R._adaptive_refine = real_ar
        if kw.get('aa_mode') == 'ADAPTIVE':
            check('(vacuity) the second pass ran', len(at_exit) == 2,
                  str(len(at_exit)))
        check(f'{label}: no copy back up', 'reup_ms' not in timings,
              str(timings.get('reup_ms')))
        check(f'... the picture it was, bit for bit',
              np.array_equal(new, old), f'{_differ(new, old)} px apart')
    sc, st = _plain_world(_mirror)
    with _rays_on_cpu(), fakedevice.installed():
        _new, _f = _f12(sc, st, T.CAM_A)
    check('(vacuity) the same mirror frame without them does go back up',
          'reup_ms' in GS.LAST_TIMINGS)


def main():
    utf8_console()
    fakebpy.install()
    print('R259: a frame under a CPU sky navigates in real time')
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    # the fake device draws in Python: no frame of it is 'fast', and the
    # road's slow verdict is the driver tests' business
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
    print(f'all {len(tests)} R259 real-time sky tests passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
