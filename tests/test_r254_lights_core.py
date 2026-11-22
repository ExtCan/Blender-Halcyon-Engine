"""R254, the second review's lamp-list findings.

    (1) the Light Limit measures the mesh once per vertex array, not once
        per selection: the bounds are remembered on the mesh against the
        array they were read from, the camera is read fresh, Nearest
        reads the camera alone, and the lamps chosen are the same objects
        in the same order as before (random scenes, every mode)
    (2) the light shafts ask for the frame's lamps once per call
    (3) the infinite Ground Plane reads a lamp's contribution flags as
        the mesh lying on it does: Negative, Only Shadow (its shadow
        falls on the plane), Specular Only, Diffuse off -- on the CPU,
        on the GPU device (the CPU draws the ground there, by name) and
        in the rendered viewport -- and a frame without such a lamp is
        the frame it was, bit for bit
    (4) the World Light is on the lamp list before the F12 reads the
        list: the worker pool's parent keeps its light shafts, and the
        Light Limit report names the lamp the World Light displaces
    (5) the Lighting panel's 'Last render: N of M lamps not lit' note is
        drawn for the scene that was rendered and no other
    (6) an Area lamp whose axes are None renders under Shadow Maps
    (7) a lamp's export takes each matrix column length once

Every check fails on the tree this package forked from and passes now,
or pins something that must NOT have moved.

    python -m halcyon.tests.test_r254_lights_core
"""
import sys
import traceback
import types

import numpy as np

from . import utf8_console
from .test_render import base_settings
from .scenebuild import cube, plane, _mesh_concat, look_at_matrix
from ..core import lights as LI
from ..core import raster as CRg
from ..core import render as R
from ..core.scene import Camera, Light, Material, ObjectInfo, Scene, World
from ..gpu import shade as GSH

FAILS = []
f32 = np.float32
W, H = 64, 48


def check(name, cond, extra=''):
    ok = bool(cond)
    print(f'  {"ok  " if ok else "FAIL"} {name}  {extra}' if extra
          else f'  {"ok  " if ok else "FAIL"} {name}')
    if not ok:
        FAILS.append(name)
    return ok


def note(text):
    print(f'  note {text}')


# ------------------------------------------------------------------ the rig


def _settings(**kw):
    st = base_settings(W, H, shadow_default='PER_LIGHT',
                       global_ambient=(0.0, 0.0, 0.0))
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _lamp(kind='POINT', **kw):
    base = dict(type=kind, name='L', position=(0.0, 0.0, 3.0),
                direction=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0),
                energy=40.0, shadow='NONE')
    if kind == 'SPOT':
        base.update(spot_size=1.2, spot_blend=0.15)
    base.update(kw)
    return Light(**base)


def _ring(n, **kw):
    """n Point lamps on a ring over the floor, each a little stronger
    than the one before (no two rank alike)."""
    out = []
    for i in range(n):
        a = 2.0 * np.pi * i / max(n, 1)
        out.append(_lamp(name=f'P{i}', energy=30.0 + 7.0 * i,
                         position=(4.0 * float(np.cos(a)),
                                   4.0 * float(np.sin(a)), 2.5), **kw))
    return out


def _scene(lights, st, floor=12.0, world=None, parts=None):
    mats = [Material(name=f'M{i}', index=i, model='LAMBERT',
                     diffuse=(0.8, 0.8, 0.8), specular_level=0.0,
                     ambient_level=0.0) for i in range(3)]
    parts = parts or [plane(z=0.0, size=floor, mat=0, obj=0)]
    mesh = _mesh_concat(parts)
    mesh.smooth = np.zeros(mesh.tris.shape[0], bool)
    nobj = max(int(p[5]) for p in parts) + 1
    objs = [ObjectInfo(name=f'O{i}', index=i, location=(0, 0, 0),
                       matrix_world=np.eye(4, dtype=f32))
            for i in range(nobj)]
    cam = Camera(matrix_world=look_at_matrix((0.0, -9.0, 7.0),
                                             (0.0, 0.0, 0.0)),
                 lens=35.0, sensor=36.0, clip_start=0.1, clip_end=200.0)
    sc = Scene(mesh=mesh, materials=mats, objects=objs, lights=list(lights),
               camera=cam,
               world=world or World(color=(0.0, 0.0, 0.0),
                                    ambient=(0.0, 0.0, 0.0)),
               settings=st)
    sc.images = {}
    return sc


def _render(sc, st):
    LI.clear_shadow_cache()
    return np.asarray(R.render(sc, st))


def _plan(sc, st):
    """One GPU plan of the scene (ShadeJob + plan_frame), as a frame on
    the GPU device makes it."""
    view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
    g = CRg.GBuffer(W, H)
    CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                  depth_bits=st.depth_precision)
    job = R.ShadeJob(sc, st, R.prepare_textures(sc, st), None, view, eye,
                     W, H)
    return GSH.plan_frame(job, g)


class _Spy:
    """Count the calls of LI.<name> and keep what each returned."""

    def __init__(self, name):
        self.name = name
        self.got = []

    def __enter__(self):
        self.orig = getattr(LI, self.name)

        def spy(*a, **k):
            out = self.orig(*a, **k)
            self.got.append(out)
            return out
        setattr(LI, self.name, spy)
        return self

    def __exit__(self, *exc):
        setattr(LI, self.name, self.orig)
        return False


# ------------------------------------ the selection as the fork point made it


def _ref_reference(scene):
    """limit_reference as it stood before this package: every vertex read
    on every call, with the axis-0 reductions."""
    pts, guard, eye = None, 0.0, None
    verts = getattr(getattr(scene, 'mesh', None), 'verts', None)
    if verts is not None and len(verts):
        v = np.asarray(verts, np.float32)
        lo = v.min(axis=0).astype(np.float64)
        hi = v.max(axis=0).astype(np.float64)
        t = np.array([0.0, 0.5, 1.0])
        g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)
        pts = (lo[None, :] + g * (hi - lo)[None, :]).astype(np.float32)
        guard = max(0.05 * float(np.linalg.norm(hi - lo)), 1e-3)
        eye = (lo + hi) * 0.5
    mw = getattr(getattr(scene, 'camera', None), 'matrix_world', None)
    if mw is not None:
        eye = np.asarray(mw, np.float64)[:3, 3]
    return pts, guard, eye


def _ref_frame_lights(scene, settings):
    """frame_lights / select_lights as they stood before this package."""
    active = [l for l in (getattr(scene, 'lights', None) or [])
              if not LI.is_ambient_lamp(l)]
    limit = int(settings.max_lights)
    if limit <= 0 or len(active) <= limit:
        return active
    kept = [l for l in active if getattr(l, 'world_light', False)]
    if kept:
        active = [l for l in active if not getattr(l, 'world_light', False)]
        limit = max(limit - len(kept), 0)
        if limit == 0:
            return kept
    if settings.light_limit_mode == 'FIRST':
        return active[:limit] + kept
    pts, guard, eye = _ref_reference(scene)
    nearest = settings.light_limit_mode == 'NEAREST'
    if (eye is None) if nearest else (pts is None):
        key = [float(l.energy) * float(np.mean(l.color)) for l in active]
        order = np.argsort(key)[::-1]
        return [active[i] for i in order[:limit]] + kept
    if nearest:
        e = np.asarray(eye, np.float64)
        key = [0.0 if l.type in ('SUN', 'HEMI') else
               float(np.linalg.norm(np.asarray(l.position, np.float64) - e))
               for l in active]
        order = np.argsort(np.asarray(key, np.float64), kind='stable')
    else:
        key = [LI.limit_strength(l, pts, guard, settings) for l in active]
        order = np.argsort(-np.asarray(key, np.float64), kind='stable')
    return [active[i] for i in sorted(int(i) for i in order[:limit])] + kept


def _random_scene(rng):
    """A scene as the selection reads one: lamps of every kind and flag,
    a mesh or none, a camera or none (namespaces: nothing renders it)."""
    kinds = ('POINT', 'POINT', 'SPOT', 'SUN', 'HEMI', 'AREA', 'AMBIENT')
    lights = []
    for i in range(int(rng.integers(0, 22))):
        kind = kinds[int(rng.integers(0, len(kinds)))]
        lt = _lamp(kind, name=f'{kind}{i}',
                   position=tuple(float(v) for v in rng.uniform(-9, 9, 3)),
                   direction=tuple(float(v) for v in rng.normal(size=3)),
                   color=tuple(float(v) for v in rng.uniform(0.0, 1.0, 3)),
                   energy=float(rng.choice([0.0, 0.5, 3.0, 40.0, 40.0,
                                            900.0, -60.0])))
        lt.decay = str(rng.choice(['INVERSE_SQUARE', 'INVERSE', 'NONE',
                                   'CUSTOM', 'BI_LINEAR']))
        lt.decay_end = float(rng.uniform(1.0, 30.0))
        if kind == 'AREA':
            lt.area_size = (float(rng.uniform(0.2, 3.0)),
                            float(rng.uniform(0.2, 3.0)))
        if rng.random() < 0.1:
            lt.ambient_only = True
        if rng.random() < 0.15:
            lt.negative = True
        lights.append(lt)
    if lights and rng.random() < 0.3:
        wl = _lamp('SUN', name='World Light', energy=float(rng.uniform(0, 3)))
        wl.world_light = True
        lights.append(wl)
    mesh = None
    pick = rng.random()
    if pick < 0.75:
        n = int(rng.integers(1, 400))
        v = (rng.normal(size=(n, 3)) * rng.uniform(0.01, 30.0, 3)
             + rng.uniform(-20, 20, 3)).astype(f32)
        if rng.random() < 0.2:
            v = v.astype(np.float64)          # not the float32 the mesh holds
        if rng.random() < 0.2:
            v = np.asfortranarray(v)          # not C-contiguous
        mesh = types.SimpleNamespace(verts=v)
    elif pick < 0.85:
        mesh = types.SimpleNamespace(verts=np.zeros((0, 3), f32))
    cam = None
    if rng.random() < 0.7:
        mw = np.eye(4)
        mw[:3, 3] = rng.uniform(-15, 15, 3)
        cam = types.SimpleNamespace(matrix_world=mw)
    return types.SimpleNamespace(lights=lights, mesh=mesh, camera=cam)


def _same(a, b):
    return len(a) == len(b) and all(x is y for x, y in zip(a, b))


# ----------------------------------- 1. the Light Limit measures the mesh once


def test_a_the_same_lamps_in_the_same_order():
    """The lamps the limit keeps are the fork point's, object for object
    and in its order, on random scenes under every mode -- first asked,
    asked again (the remembered bounds), after the camera moved, after
    the mesh was replaced by a new array, and after an edit in place
    followed by the frame's forget."""
    rng = np.random.default_rng(254)
    bad, bound, by_mode = [], 0, {}
    steps = 0
    # a tree that remembers nothing has nothing to forget (this test is a
    # pin: it passes on the fork point too)
    forget = getattr(LI, 'forget_limit_reference', lambda scene: None)
    for case in range(600):
        sc = _random_scene(rng)
        mode = ('BRIGHTEST', 'NEAREST', 'FIRST')[case % 3]
        st = types.SimpleNamespace(
            max_lights=int(rng.choice([0, 1, 2, 4, 8, 8, 8, 12])),
            light_limit_mode=mode, light_falloff_default='INVERSE_SQUARE')
        for step in ('first', 'again', 'camera', 'new array', 'in place'):
            if step == 'camera' and sc.camera is not None:
                mw = np.array(sc.camera.matrix_world)
                mw[:3, 3] += rng.uniform(-6, 6, 3)
                sc.camera.matrix_world = mw
            if step == 'new array' and sc.mesh is not None \
                    and len(sc.mesh.verts):
                sc.mesh.verts = (np.asarray(sc.mesh.verts) * 1.7
                                 + 3.0).astype(sc.mesh.verts.dtype)
            if step == 'in place' and sc.mesh is not None \
                    and len(sc.mesh.verts):
                sc.mesh.verts[:] = sc.mesh.verts * 0.3 - 5.0
                forget(sc)
            want = _ref_frame_lights(sc, st)
            got = LI.frame_lights(sc, st)
            steps += 1
            if not _same(got, want):
                bad.append(f'case {case} {mode} {step}')
        n_act = sum(1 for l in sc.lights if not LI.is_ambient_lamp(l))
        if 0 < st.max_lights < n_act:
            bound += 1
            by_mode[mode] = by_mode.get(mode, 0) + 1
    check('600 random scenes x 5 states, every mode: frame_lights keeps '
          'the same lamp objects in the same order as the selection before '
          'this package', not bad,
          f'{len(bad)} differ of {steps}' + (f' ({bad[0]})' if bad else '')
          + f'; the limit bound in {bound} scenes {by_mode}')
    check('...and the sample exercises a binding limit under every mode',
          all(by_mode.get(m, 0) >= 40
              for m in ('BRIGHTEST', 'NEAREST', 'FIRST')), str(by_mode))
    # the reference itself, value for value
    bad = []
    for case in range(200):
        sc = _random_scene(rng)
        a, b = LI.limit_reference(sc), _ref_reference(sc)
        same = (a[0] is None) == (b[0] is None) and a[1] == b[1] \
            and (a[2] is None) == (b[2] is None)
        if same and a[0] is not None:
            same = np.array_equal(a[0], b[0]) and a[0].dtype == b[0].dtype
        if same and a[2] is not None:
            same = np.array_equal(np.asarray(a[2]), np.asarray(b[2]))
        if not same:
            bad.append(case)
    check('limit_reference returns the grid, the guard and the eye it '
          'always did, bit for bit (bounds per column against the axis-0 '
          'reduction; float64 and Fortran-ordered vertex arrays included)',
          not bad, f'{len(bad)} of 200 differ')


def test_b_the_mesh_is_measured_once_per_vertex_array():
    """What the limit reads of the mesh is remembered against the vertex
    ARRAY: asked twice it is the same grid object (it was rebuilt from
    every vertex on every call); a new array is measured on sight; an
    array edited in place is measured again after the frame's forget;
    the camera is read on every call."""
    st = _settings()
    sc = _scene(_ring(11), st)
    p1, g1, e1 = LI.limit_reference(sc)
    p2, g2, e2 = LI.limit_reference(sc)
    check('asked twice, the grid is ONE object (the mesh was measured '
          'once)', p1 is p2 and g1 == g2,
          'a new grid per call' if p1 is not p2 else '')
    lo, hi = sc.mesh.verts.min(axis=0), sc.mesh.verts.max(axis=0)
    check('...and it is the grid on the bounds, with the 5% guard',
          p1.shape == (27, 3) and np.array_equal(p1[0], lo)
          and np.array_equal(p1[26], hi)
          and abs(g1 - 0.05 * float(np.linalg.norm(
              hi.astype(np.float64) - lo.astype(np.float64)))) < 1e-9)
    check('the remembered grid cannot be written to (it is shared by '
          'every selection of the frame)', not p1.flags.writeable)
    # the camera is not remembered
    sc.camera.matrix_world = look_at_matrix((5.0, 2.0, 11.0), (0, 0, 0))
    p3, _g, e3 = LI.limit_reference(sc)
    check('a moved camera is read at once: the eye follows, the grid is '
          'still the one object',
          p3 is p1 and np.allclose(e3, (5.0, 2.0, 11.0))
          and not np.allclose(e1, e3))
    # a new array is measured on sight
    sc.mesh.verts = sc.mesh.verts * f32(2.0)
    p4 = LI.limit_reference(sc)[0]
    check('a NEW vertex array is measured on sight, with no call in '
          'between', p4 is not p1 and np.array_equal(p4[26], hi * 2.0),
          f'corner {p4[26]} want {hi * 2.0}')
    # an edit in place: the next frame's forget measures it again
    sc.mesh.verts[:] = sc.mesh.verts * f32(0.25)
    stale = LI.limit_reference(sc)[0]
    LI.forget_limit_reference(sc)
    p5 = LI.limit_reference(sc)[0]
    check('an array edited IN PLACE is measured again after '
          'forget_limit_reference',
          stale is p4 and np.array_equal(p5[26], hi * 0.5),
          f'corner {p5[26]} want {hi * 0.5}')
    sc.mesh.verts[:] = sc.mesh.verts * f32(3.0)
    _render(sc, _settings())
    p6 = LI.limit_reference(sc)[0]
    check('...and render() forgets once per frame, so a frame never ranks '
          'on the bounds of an earlier one',
          np.array_equal(p6[26], hi * 1.5), f'corner {p6[26]}')
    # a scene without a camera: the middle of the bounds, from the memo
    sc.camera = None
    p7, _g, e7 = LI.limit_reference(sc)
    check('without a camera the eye is the middle of the bounds',
          np.allclose(e7, (np.asarray(p7[0], np.float64)
                           + np.asarray(p7[26], np.float64)) * 0.5))
    check('LI.limit_eye is that eye, and the camera when there is one',
          np.array_equal(LI.limit_eye(sc), e7)
          and np.allclose(LI.limit_eye(_scene(_ring(2), st)),
                          (0.0, -9.0, 7.0)))


def test_c_a_frame_measures_once_and_nearest_never():
    """The selections of one frame -- the CPU light loop, the BVH
    decision, the ground, the shafts and flares, the GPU plan and its
    texel repack on a plan-cache hit -- share one measurement of the
    mesh. Under Nearest with a camera no vertex is read at all. At or
    under the limit nothing is measured (as before)."""
    st = _settings(light_limit_mode='BRIGHTEST')
    sc = _scene(_ring(11), st)
    _render(sc, st)                                   # warm every cache
    with _Spy('limit_reference') as spy:
        R.render(sc, st)
        n_cpu = len(spy.got)
        grids = {id(g[0]) for g in spy.got}
        check('an over-limit CPU frame under Brightest asks for the '
              'reference and gets ONE grid: the mesh is measured once a '
              'frame, however many selections it makes',
              n_cpu >= 1 and len(grids) == 1,
              f'{n_cpu} calls, {len(grids)} grids measured')
        GSH._PLAN_CACHE.clear()
        st_g = _settings(light_limit_mode='BRIGHTEST', render_device='GPU')
        p, why, _a = _plan(sc, st_g)
        _plan(sc, st_g)                               # the plan-cache hit
        grids_g = {id(g[0]) for g in spy.got}
        check('...and the GPU plan of that scene, cold and on a '
              'plan-cache hit, measures nothing more',
              p is not None and len(spy.got) > n_cpu and grids_g == grids,
              f'{len(spy.got) - n_cpu} calls, '
              f'{len(grids_g) - len(grids)} more grids; plan '
              f'{"ok" if p is not None else why}')
    st_n = _settings(light_limit_mode='NEAREST')
    sc_n = _scene(_ring(11), st_n)
    _render(sc_n, st_n)
    with _Spy('limit_reference') as spy:
        R.render(sc_n, st_n)
        _plan(sc_n, _settings(light_limit_mode='NEAREST',
                              render_device='GPU'))
        check('under Nearest a scene with a camera never has its mesh '
              'measured: the eye is the camera\'s',
              not spy.got and getattr(sc_n.mesh, '_limit_ref', None) is None,
              f'{len(spy.got)} limit_reference calls')
    got = [l.name for l in LI.frame_lights(sc_n, st_n)]
    eye = np.asarray(sc_n.camera.matrix_world, np.float64)[:3, 3]
    d = [float(np.linalg.norm(np.asarray(l.position, np.float64) - eye))
         for l in sc_n.lights]
    near = sorted(np.argsort(d, kind='stable')[:8])
    want = [sc_n.lights[i].name for i in near]
    check('...and keeps the eight lamps nearest the camera, in scene '
          'order', got == want, f'{got}')
    for mode in ('BRIGHTEST', 'NEAREST', 'FIRST'):
        st8 = _settings(light_limit_mode=mode)
        sc8 = _scene(_ring(8), st8)
        with _Spy('limit_reference') as spy, _Spy('limit_eye') as spy_e:
            R.render(sc8, st8)
            check(f'eight lamps at the factory limit of 8 ({mode}): '
                  'nothing is measured and nothing is remembered',
                  not spy.got and not spy_e.got
                  and getattr(sc8.mesh, '_limit_ref', None) is None)


# ------------------------------------------- 2. one selection per shafts call


def test_d_the_shafts_ask_for_the_lamps_once():
    """shaft_sources asked for the frame's lamps once per volumetric
    lamp, and under a binding limit each answer measured the scene: the
    loop was quadratic in the lamp count. One selection per call, and
    none when no lamp is a candidate."""
    st = _settings(light_limit_mode='BRIGHTEST')
    lamps = _ring(40)
    for l in lamps:
        l.volumetric = 0.5
    sc = _scene(lamps, st)
    _view, _p, vp, _eye = R.camera_matrices(sc.camera, W, H)
    with _Spy('frame_lights') as spy:
        src = R.shaft_sources(sc, st, vp)
        check('forty volumetric lamps over Light Limit 8: shaft_sources '
              'makes ONE selection', len(spy.got) == 1,
              f'{len(spy.got)} frame_lights calls')
    kept = LI.frame_lights(sc, st)
    check('...and the sources are the lit lamps\' (eight of the forty)',
          len(src) == len(kept) == 8, f'{len(src)} sources')
    for l in lamps:
        l.volumetric = 0.0
    with _Spy('frame_lights') as spy:
        src0 = R.shaft_sources(sc, st, vp)
        check('with no volumetric lamp it makes no selection at all',
              not spy.got and src0 == [], f'{len(spy.got)} calls')


# ------------------------------------- 3. the Ground Plane reads the flags

#: the ground rig's frame: a camera straight above the origin, a grey
#: mesh half-floor over x > 0 and the grey Ground Plane showing at
#: x < 0, every lamp ON the x = 0 plane -- so a pixel right of centre
#: (mesh) and its mirror left of centre (ground) receive the same light
GW, GH = 160, 120


def _half_floor():
    V, N, UV, T, m, o = plane(z=0.0, size=1.0, mat=0, obj=0)
    V = V.copy()
    V[:, 0] = np.where(V[:, 0] < 0, 0.0, 6.0)
    V[:, 1] = np.where(V[:, 1] < 0, -5.0, 5.0)
    return (V, N, UV, T, m, o)


def _ground_world():
    w = World(color=(0.0, 0.0, 0.0), ambient=(0.0, 0.0, 0.0))
    w.ground_plane = True
    w.ground_mode = 'SOLID'
    w.ground_height = 0.0
    w.ground_color = (0.8, 0.8, 0.8)
    w.ground_color2 = (0.8, 0.8, 0.8)
    w.ground_lighting = 1.0
    w.ground_fade = 0.0
    return w


def _ground_settings(mode='MAP', **kw):
    st = base_settings(GW, GH, shadow_default=mode, shadow_samples=1,
                       global_ambient=(0.0, 0.0, 0.0))
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _key(mode='MAP'):
    return Light(type='SUN', name='Key', position=(0.0, 0.0, 10.0),
                 direction=(0.0, 0.3, -1.0), color=(1.0, 1.0, 1.0),
                 energy=1.5, shadow=mode, radius=0.0)


def _second(kind='SPOT', mode='MAP', **kw):
    """The lamp under test, straight above the caster."""
    if kind == 'SPOT':
        lt = Light(type='SPOT', name='Second', position=(0.0, -1.0, 5.0),
                   direction=(0.0, 0.0, -1.0), color=(1.0, 0.9, 0.8),
                   energy=500.0, shadow=mode, radius=0.0)
        lt.spot_size = 1.5
    else:
        lt = Light(type='AREA', name='Second', position=(0.0, -1.0, 5.0),
                   direction=(0.0, 0.0, -1.0), color=(1.0, 0.9, 0.8),
                   energy=0.5, shadow=mode)
        lt.area_size = (1.0, 1.0)
        lt.area_x = (1.0, 0.0, 0.0)
        lt.area_y = (0.0, 1.0, 0.0)
    for k, v in kw.items():
        setattr(lt, k, v)
    return lt


def _ground_scene(lights, st):
    sc = _scene(lights, st, world=_ground_world(),
                parts=[_half_floor(),
                       cube(centre=(0.0, -1.0, 1.5), size=1.0, mat=1, obj=1)])
    sc.camera = Camera(matrix_world=look_at_matrix((0.0, 0.0, 14.0),
                                                   (0.0, 0.0, 0.0)),
                       lens=35.0, sensor=36.0, clip_start=0.1,
                       clip_end=500.0)
    return sc


def _ground_frame(lights, st):
    return _render(_ground_scene(lights, st), st)[..., :3].astype(np.float64)


def _windows(img):
    """(mesh open, ground open, mesh in the second lamp's shadow of the
    cube, ground in it): mirrored windows of the frame's mean."""
    g = np.asarray(img).mean(axis=2)
    cy, cx = GH // 2, GW // 2
    return (float(g[cy - 15:cy - 11, cx + 13:cx + 18].mean()),
            float(g[cy - 15:cy - 11, cx - 18:cx - 13].mean()),
            float(g[cy - 13:cy - 9, cx + 7:cx + 9].mean()),
            float(g[cy - 13:cy - 9, cx - 9:cx - 7].mean()))


def _old_ground_light(scene, st, bvh, lts):
    """_make_ground_light as it stood before this package: every lamp
    added with a plus sign, no flag read."""
    amb = LI.ambient_light(scene, st)
    inv_pi = np.float32(1.0 / np.pi)

    def fn(P):
        n = P.shape[0]
        P = np.asarray(P, np.float32)
        up = np.zeros((n, 3), np.float32)
        up[:, 2] = 1.0
        acc = np.broadcast_to(amb[None, :].astype(np.float32),
                              (n, 3)).copy()
        spx = np.floor(P[:, 0].astype(np.float64) * 64.0).astype(np.int64)
        spy = np.floor(P[:, 1].astype(np.float64) * 64.0).astype(np.int64)
        for li, light in enumerate(lts):
            try:
                L, rad, dist = LI.sample(light, P, st)
                if light.type == 'HEMI':
                    ndl = np.clip(0.5 + 0.5 * L[:, 2], 0.0, 1.0)
                elif light.type == 'AREA':
                    ndl = np.clip(np.asarray(
                        LI.area_inp(light, P, up), np.float32), 0.0, None)
                else:
                    ndl = np.clip(L[:, 2], 0.0, 1.0)
                face = ndl > 0.0
                if not face.any():
                    continue
                if light.type != 'HEMI' and LI.lamp_is_dark(light):
                    continue
                vis = LI.visibility(light, P, up, L, dist, st, bvh,
                                    sample_xy=(spx, spy, li), mask=face)
                acc += rad * (ndl * vis * inv_pi)[:, None]
            except Exception:                                   # noqa: BLE001
                continue
        return acc
    return fn


def test_e_the_ground_plane_reads_the_contribution_flags():
    """Mesh and ground side by side under the same lamp: the two windows
    move together under every contribution flag, under Shadow Maps and
    Ray Traced shadows. The ground used to take every lamp as a plain
    one."""
    tol = 2e-3
    for mode in ('MAP', 'RAY'):
        st = _ground_settings(mode)
        base = _windows(_ground_frame([_key(mode)], st))
        check(f'{mode}: under the key Sun alone the grey mesh and the grey '
              'ground beside it are one grey',
              abs(base[0] - base[1]) < tol and abs(base[2] - base[3]) < tol
              and base[0] > 0.2,
              f'mesh {base[0]:.4f} ground {base[1]:.4f}')
        rows = {}
        for kind, label, kw in (
                ('SPOT', 'plain', {}),
                ('SPOT', 'Negative', dict(negative=True)),
                ('SPOT', 'Only Shadow', dict(only_shadow=True)),
                ('SPOT', 'Specular Only', dict(specular_only=True)),
                ('SPOT', 'Diffuse off', dict(affect_diffuse=False)),
                ('SPOT', 'Diffuse Only', dict(diffuse_only=True)),
                ('SPOT', 'Negative + Only Shadow',
                 dict(negative=True, only_shadow=True)),
                ('AREA', 'plain', {}),
                ('AREA', 'Negative', dict(negative=True)),
                ('AREA', 'Only Shadow', dict(only_shadow=True))):
            v = _windows(_ground_frame(
                [_key(mode), _second(kind, mode, **kw)], st))
            rows[(kind, label)] = d = [v[i] - base[i] for i in range(4)]
            check(f'{mode}: + {kind} {label}: the ground moves as the mesh '
                  'does, in the open and in the lamp\'s shadow of the cube',
                  abs(d[0] - d[1]) < tol and abs(d[2] - d[3]) < tol,
                  f'open: mesh {d[0]:+.4f} ground {d[1]:+.4f}   shadow: '
                  f'mesh {d[2]:+.4f} ground {d[3]:+.4f}')
        for kind in ('SPOT', 'AREA'):
            pl, ng, os_ = (rows[(kind, 'plain')], rows[(kind, 'Negative')],
                           rows[(kind, 'Only Shadow')])
            check(f'{mode}: a Negative {kind} takes from the ground what '
                  'the plain lamp gives it', pl[1] > 0.1
                  and abs(ng[1] + pl[1]) < tol,
                  f'plain {pl[1]:+.4f} negative {ng[1]:+.4f}')
            check(f'{mode}: an Only Shadow {kind} adds nothing to the open '
                  'ground and its shadow FALLS on the ground',
                  abs(os_[1]) < tol and os_[3] < -0.1,
                  f'open {os_[1]:+.4f} in its shadow {os_[3]:+.4f}')
        for label in ('Specular Only', 'Diffuse off'):
            d = rows[('SPOT', label)]
            check(f'{mode}: a {label} lamp gives the ground no light',
                  abs(d[1]) < tol and abs(d[3]) < tol,
                  f'{d[1]:+.4f} {d[3]:+.4f}')
        d = rows[('SPOT', 'Negative + Only Shadow')]
        check(f'{mode}: Negative + Only Shadow gives light back where the '
              'shadow falls, as on the mesh', d[3] > 0.1 and abs(d[1]) < tol,
              f'{d[3]:+.4f}')
        check(f'{mode}: Diffuse Only lights the ground like the plain lamp',
              abs(rows[('SPOT', 'Diffuse Only')][1]
                  - rows[('SPOT', 'plain')][1]) < 1e-6)
    # the lamp's Shadow Colour on an Only Shadow lamp: what gets through
    st = _ground_settings('MAP')
    base = _windows(_ground_frame([_key()], st))
    v = _windows(_ground_frame(
        [_key(), _second('SPOT', only_shadow=True,
                         shadow_color=(0.5, 0.25, 0.0))], st))
    full = _windows(_ground_frame(
        [_key(), _second('SPOT', only_shadow=True)], st))
    check('an Only Shadow lamp\'s Shadow Colour lets that much through on '
          'the ground too (the mesh loop\'s (1 - vis) * (1 - colour))',
          abs((v[2] - base[2]) - (v[3] - base[3])) < tol
          and (full[3] - base[3]) < (v[3] - base[3]) < -0.05,
          f'mesh {v[2] - base[2]:+.4f} ground {v[3] - base[3]:+.4f} '
          f'(black shadow {full[3] - base[3]:+.4f})')


def test_f_a_floor_whose_only_lamp_gives_no_diffuse_goes_dark():
    """The no-callback test is made on the frame's lamps, whatever their
    flags: when the scene's only lamp is Specular Only (or Only Shadow)
    the ground is as dark as the mesh, not the self-lit flat look a
    scene without lamps keeps."""
    st = _ground_settings('MAP')
    plain = _windows(_ground_frame([_second('SPOT')], st))
    flat = _windows(_ground_frame([], st))
    check('a scene without lamps keeps the self-lit ground (the old look), '
          'and a plain lamp lights it like the mesh',
          abs(flat[1] - 0.8) < 1e-6 and abs(plain[0] - plain[1]) < 2e-3
          and plain[1] > 0.1, f'no lamp {flat[1]:.4f}, plain {plain[1]:.4f}')
    for label, kw in (('Specular Only', dict(specular_only=True)),
                      ('Diffuse off', dict(affect_diffuse=False)),
                      ('Only Shadow', dict(only_shadow=True))):
        v = _windows(_ground_frame([_second('SPOT', **kw)], st))
        check(f'the only lamp is {label}: the open ground is as dark as '
              'the mesh beside it (it showed the plain lamp\'s light)',
              abs(v[0] - v[1]) < 2e-3 and v[1] < 0.5 * plain[1],
              f'mesh {v[0]:.4f} ground {v[1]:.4f}')
        if label == 'Only Shadow':
            check('...and in its shadow the ground goes below zero with '
                  'the mesh (no floor, as for every Negative term)',
                  abs(v[2] - v[3]) < 2e-3 and v[3] < -0.1,
                  f'mesh {v[2]:.4f} ground {v[3]:.4f}')


def _plain_lamps(mode):
    return [_key(mode),
            _second('SPOT', mode, radius=0.3),
            _second('AREA', mode, position=(0.0, 2.0, 4.0)),
            Light(type='POINT', name='Bulb', position=(0.0, 3.0, 2.0),
                  color=(0.6, 0.8, 1.0), energy=120.0, shadow=mode,
                  radius=0.2),
            Light(type='HEMI', name='Hemi', direction=(0.1, 0.0, -1.0),
                  color=(0.3, 0.3, 0.4), energy=0.4, shadow='NONE')]


def test_g_frames_without_a_flag_lamp_are_bitwise():
    """Default neutrality: where no lamp carries a contribution flag the
    ground's callback runs the statements it ran -- the frame equals,
    bit for bit, the one rendered through the callback as it stood
    before this package (kept above), for every lamp kind, hard and soft
    shadows, both shadow methods."""
    worst = []
    for mode in ('MAP', 'RAY'):
        for samples in (1, 4):
            st = _ground_settings(mode, shadow_samples=samples)
            new = _render(_ground_scene(_plain_lamps(mode), st), st)
            real = R._make_ground_light
            R._make_ground_light = _old_ground_light
            try:
                old = _render(_ground_scene(_plain_lamps(mode), st), st)
            finally:
                R._make_ground_light = real
            if not np.array_equal(new, old):
                worst.append(f'{mode} x{samples}: '
                             f'{float(np.abs(new - old).max()):.3e}')
    check('five plain lamps (Sun, sized Spot, Area, sized Point, Hemi) on '
          'a Ground Plane, Shadow Maps and Ray Traced at 1 and 4 Samples: '
          'the frame is bitwise the fork point\'s', not worst,
          '; '.join(worst))
    # a lamp the ground skips keeps its place in the list: the lamps
    # after it keep their soft-shadow pattern on the ground
    st = _ground_settings('RAY', shadow_samples=4)
    soft = _second('SPOT', 'RAY', radius=0.6)
    a = _ground_frame([_key('RAY'),
                       _second('AREA', 'RAY', specular_only=True), soft], st)
    b = _ground_frame([_key('RAY'),
                       _second('AREA', 'RAY', energy=0.0), soft], st)
    left = np.s_[:, :GW // 2 - 12]                   # ground pixels only
    check('a Specular Only lamp ahead of a soft lamp does not renumber '
          'it: the ground under the soft lamp is bitwise the frame where '
          'that first lamp is merely dark',
          np.array_equal(a[left], b[left]) and float(a[left].std()) > 0.01,
          f'max |d| {float(np.abs(a[left] - b[left]).max()):.3e}')


def test_h_the_gpu_device_draws_the_ground_on_the_cpu_by_name():
    """The Ground Plane's light has no GLSL twin: the GPU sky pass
    refuses an analytic ground by name and the CPU draws it after the
    shading, through the same callback -- so the flags hold on the GPU
    device too."""
    from . import fakedevice
    from ..gpu import sky as GSKY
    st = _ground_settings('MAP')
    lights = [_key(), _second('SPOT', negative=True)]
    cpu = _render(_ground_scene(lights, st), st)
    st_g = _ground_settings('MAP', render_device='GPU')
    sc_g = _ground_scene(lights, st_g)
    why = GSKY.refusal(sc_g, st_g)
    check('the GPU sky pass refuses the Ground Plane by name',
          why == 'the infinite ground plane is lit and traced on the CPU',
          str(why))
    LI.clear_shadow_cache()
    R._GBUF_CACHE.clear()
    GSH._PLAN_CACHE.clear()
    with fakedevice.installed():
        gpu = np.asarray(R.render(sc_g, st_g))
    engaged = R.LAST_GPU_VERDICT.get('engaged') is True
    left = np.s_[:, :GW // 2 - 12, :3]               # ground pixels only
    right = np.s_[:, GW // 2 + 12:, :3]              # the mesh half-floor
    d_m = float(np.abs(gpu[right] - cpu[right]).max())
    check('a GPU-device frame with a Negative lamp over a Ground Plane: '
          'the device shades the mesh (within the deferred bar) and the '
          'ground is the CPU\'s, bit for bit',
          engaged and np.array_equal(gpu[left], cpu[left]) and d_m < 6e-3,
          f'engaged {engaged}, ground max |d| '
          f'{float(np.abs(gpu[left] - cpu[left]).max()):.3e}, mesh {d_m:.2e}')
    v = _windows(gpu[..., :3].astype(np.float64))
    b = _windows(_ground_frame([_key()], st))
    check('...and on it the Negative lamp darkens the ground as it '
          'darkens the mesh', (v[1] - b[1]) < -0.1
          and abs((v[0] - b[0]) - (v[1] - b[1])) < 6e-3,
          f'mesh {v[0] - b[0]:+.4f} ground {v[1] - b[1]:+.4f}')


def test_hb_the_rendered_viewport_follows():
    """The rendered viewport draws the Ground Plane through the same
    callback: its refine of the rig answers the flags as F12 does."""
    from ..preview import Viewport, shape_settings

    def refine(lights):
        st = _ground_settings('MAP')
        st.preview_scale = 1
        sc = _ground_scene(lights, st)
        shape_settings(st, GW, GH)
        view, proj, _v, _e = R.camera_matrices(sc.camera, GW, GH)
        cam = Camera(matrix_world=np.linalg.inv(view).astype(f32),
                     projection=proj.astype(f32), type='PERSP')
        vp = Viewport()
        vp.set_scene(sc, st)
        vp.abort = False
        LI.clear_shadow_cache()
        vp._render(None, sc, st, cam, GW, GH, vp._key(cam, GW, GH, None),
                   vp.version, False, None)
        return None if vp.frame is None else _windows(
            np.asarray(vp.frame)[..., :3].astype(np.float64))

    base = refine([_key()])
    neg = refine([_key(), _second('SPOT', negative=True)])
    spec = refine([_key(), _second('SPOT', specular_only=True)])
    check('the viewport parks a refine of the ground rig',
          None not in (base, neg, spec))
    if None in (base, neg, spec):
        return
    check('in the rendered viewport a Negative lamp darkens the Ground '
          'Plane as it darkens the mesh beside it',
          neg[0] < base[0] - 0.05 and neg[1] < base[1] - 0.05
          and abs((neg[0] - base[0]) - (neg[1] - base[1])) < 0.02,
          f'mesh {neg[0] - base[0]:+.4f} ground {neg[1] - base[1]:+.4f}')
    check('...and a Specular Only lamp leaves both as the key lit them',
          abs(spec[0] - base[0]) < 0.02 and abs(spec[1] - base[1]) < 0.02,
          f'mesh {spec[0] - base[0]:+.4f} ground {spec[1] - base[1]:+.4f}')


# ------------- 4. the World Light is on the lamp list before the list is read


def _wl_scene(n_lamps, st, shafts=0.8, world_light=True):
    """A physical sky with its sun low ahead of the camera, World Light
    on, `n_lamps` Point lamps in a row and four pillars."""
    lights = [Light(type='POINT', name=f'Bulb{i}',
                    position=(-5.0 + 1.5 * i, 0.0, 3.0),
                    direction=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0),
                    energy=300.0 + 10.0 * i, shadow='MAP', radius=0.0)
              for i in range(n_lamps)]
    world = World(mode='PHYSICAL', sun_elevation=0.25, sun_rotation=1.5708,
                  world_light=world_light, world_light_shafts=shafts,
                  world_light_strength=1.0)
    parts = [plane(z=0.0, size=24.0, mat=0, obj=0)] + [
        cube(centre=(-4.5 + 3.0 * k, 3.0, 2.0), size=1.0, mat=1, obj=1)
        for k in range(4)]
    sc = _scene(lights, st, world=world, parts=parts)
    sc.camera = Camera(matrix_world=look_at_matrix((0.0, -10.0, 1.6),
                                                   (0.0, 0.0, 2.6)),
                       lens=35.0, sensor=36.0, clip_start=0.1,
                       clip_end=500.0)
    return sc


def _same_sources(a, b):
    return a is not None and b is not None and len(a) == len(b) and all(
        abs(x[0][0] - y[0][0]) < 1e-6 and abs(x[0][1] - y[0][1]) < 1e-6
        and x[1] == y[1] for x, y in zip(a, b))


def test_i_a_pooled_frame_keeps_the_world_lights_shafts():
    """The worker pool's parent derives the light shafts' anchors from
    ITS scene's lamps, and the World Light joins a lamp list inside
    render() -- in the workers' copy. The parent had it only when its
    prebake ran: a frame under a scene key the pool already holds came
    back without the World Light's shafts."""
    from ..core import parallel as P
    st = _settings(shadow_default='MAP')
    st.resolution_x, st.resolution_y = 320, 240
    sc = _wl_scene(0, st)
    ref = _render(sc, st)
    want = list(getattr(sc, 'last_shafts', None) or [])
    check('in-process, the World Light is the frame\'s shaft source',
          len(want) == 1 and want[0][1] == 0.8
          and [l.name for l in sc.lights] == ['World Light'], str(want))
    got = []
    try:
        for _ in range(2):
            fresh = _wl_scene(0, st)         # as each F12 exports one
            img, err = P.render_parallel(fresh, st, workers=2,
                                         scene_key='lights-core')
            if img is None:
                break
            got.append((getattr(fresh, 'last_shafts', None),
                        [l.name for l in fresh.lights], np.asarray(img)))
    finally:
        P.shutdown()
    if len(got) < 2:
        note(f'the worker pool is unavailable here ({err}): the pooled '
             'shaft sources were not exercised')
        return
    for label, (src, names, img) in zip(
            ('the first frame of a scene key',
             'a second frame under the same key (the pool keeps its scene '
             'and skips the prebake)'), got):
        check(f'pooled, {label}: the parent hands the post chain the World '
              'Light\'s shaft source, as the in-process frame does',
              _same_sources(src, want) and names == ['World Light'],
              f'lamps {names} sources {src}')
        check('...and its pixels before post are the in-process frame\'s',
              float(np.abs(img - ref).max()) < 1e-5,
              f'max |d| {float(np.abs(img - ref).max()):.2e}')


def test_j_the_limit_report_sees_the_world_light():
    """engine.py took the Light Limit report on the exported lamp list
    before the World Light had joined it: eight lamps at the factory
    limit of 8 plus a World Light leave one lamp unlit, and the report
    counted eight lamps and said nothing."""
    import inspect
    from . import fakeblender as FB
    _props, engine = FB.install()
    join = getattr(engine, '_join_world_light', None)
    report = getattr(engine, '_light_limit_report', None)
    check('engine.py has the two steps of the F12\'s lamp-list report (the '
          'World Light joins the list, then the report is taken and '
          'stamped)', join is not None and report is not None)

    def f12_report(sc, st, bscene):
        """What the F12 does between the export and the render."""
        if join is not None:
            join(sc, st)
        if report is not None:
            return report(sc, st, bscene)
        return LI.limit_report(sc, st, remember=True)      # the fork point

    bscene = types.SimpleNamespace(session_uid=41, name='Scene')
    st = _settings(shadow_default='MAP')
    saved = dict(LI.LAST_LIMIT_REPORT)
    try:
        LI.LAST_LIMIT_REPORT.clear()
        sc = _wl_scene(8, st, shafts=0.0)
        line = f12_report(sc, st, bscene)
        mem = dict(LI.LAST_LIMIT_REPORT)
        full = _render(sc, st)
        lit = [l.name for l in LI.frame_lights(sc, st)]
        dark = _wl_scene(8, st, shafts=0.0)
        dark.lights[0].energy = 0.0
        same = np.array_equal(_render(dark, st), full)
        check('eight lamps and a World Light at Light Limit 8: the frame '
              'lights seven lamps and the World Light (Bulb0 adds no '
              'pixel)', lit == [f'Bulb{i}' for i in range(1, 8)]
              + ['World Light'] and same, str(lit))
        check('...and the F12\'s report names the unlit lamp, counts the '
              'eight lamps and says the World Light holds a slot',
              bool(line) and '1 of 8 lamps are not lit (Bulb0)' in line
              and 'the World Light holds one of the 8 slots' in line,
              str(line))
        check('...remembered for the Lighting panel, with the scene it '
              'describes',
              mem == {'unlit': ['Bulb0'], 'total': 8, 'max_lights': 8,
                      'mode': 'BRIGHTEST', 'world_light': 1, 'scene': 41},
              str(mem))
        # without a World Light the eight lamps are all lit: no report
        LI.LAST_LIMIT_REPORT.update(unlit=['x'], total=1)
        sc_off = _wl_scene(8, st, shafts=0.0, world_light=False)
        line_off = f12_report(sc_off, st, bscene)
        check('without the World Light the eight lamps are all lit: no '
              'line, and nothing stays remembered (no stamp in an empty '
              'report)', line_off is None and LI.LAST_LIMIT_REPORT == {},
              f'{line_off!r} {LI.LAST_LIMIT_REPORT}')
        # a scene without session_uid is stamped with its name
        f12_report(_wl_scene(8, st, shafts=0.0), st,
                   types.SimpleNamespace(name='Shot 3'))
        check('a scene object without session_uid is stamped by its name',
              LI.LAST_LIMIT_REPORT.get('scene') == 'Shot 3')
        # the bpy-free report itself stays the report and nothing else
        LI.limit_report(_scene(_ring(10), st), st, remember=True)
        check('core/lights.limit_report does not stamp: its dict is the '
              'report (names, count, limit, mode)',
              sorted(LI.LAST_LIMIT_REPORT) == ['max_lights', 'mode', 'total',
                                               'unlit']
              and LI.LAST_LIMIT_REPORT['total'] == 10,
              str(LI.LAST_LIMIT_REPORT))
    finally:
        LI.LAST_LIMIT_REPORT.clear()
        LI.LAST_LIMIT_REPORT.update(saved)
    src = inspect.getsource(engine.HalcyonRenderEngine._render_body)
    a, b, c = (src.find('_join_world_light('),
               src.find('_light_limit_report('), src.find('render_parallel('))
    check('in the F12 the World Light joins the list before the report is '
          'taken and before the worker pool\'s parent reads the lamps',
          0 <= a < b < c, f'{a} {b} {c}')


class _Layout:
    """A recording layout: the label texts."""

    def __init__(self, rec):
        self.rec = rec
        self.active = True
        self.use_property_split = False

    def prop(self, data, name, **kw):
        pass

    def column(self, **kw):
        return _Layout(self.rec)

    row = column
    box = column

    def separator(self, **kw):
        pass

    def label(self, **kw):
        self.rec.append(str(kw.get('text', '')))

    def operator(self, idn, **kw):
        return types.SimpleNamespace(scope=None)


def test_k_the_limit_note_belongs_to_the_scene_that_was_rendered():
    """Render > Lighting drew 'Last render: N of M lamps not lit' with
    the lamp names in every scene and every file whose Light Limit and
    Mode matched the rendered one's. The F12 stamps the report with the
    scene's session_uid and the panel draws it for that scene only."""
    from . import fakebpy
    fakebpy.install()
    from .. import ui as UI
    hs = types.SimpleNamespace(max_lights=8, light_limit_mode='BRIGHTEST',
                               light_falloff_default='INVERSE_SQUARE',
                               global_ambient=(0, 0, 0),
                               global_ambient_level=1.0, sss=False,
                               auto_fix_appended_lamps=True)

    def lighting(**scene):
        rec = []
        panel = UI.HALCYON_PT_lighting()
        panel.layout = _Layout(rec)
        UI.HALCYON_PT_lighting.draw(panel, types.SimpleNamespace(
            engine=UI.ENGINE,
            scene=types.SimpleNamespace(halcyon=hs, **scene)))
        return rec

    note_ = ['Last render: 2 of 10 lamps not lit', 'P7, P8']
    saved = dict(LI.LAST_LIMIT_REPORT)
    try:
        LI.LAST_LIMIT_REPORT.clear()
        LI.LAST_LIMIT_REPORT.update(unlit=['P7', 'P8'], total=10,
                                    max_lights=8, mode='BRIGHTEST', scene=7)
        other = lighting(session_uid=8, name='Scene')
        check('a report stamped for another scene (the one rendered was 7, '
              'this is 8) draws no note', other == [], str(other))
        check('...nor in a scene object that only has a name',
              lighting(name='Scene') == [])
        LI.LAST_LIMIT_REPORT['scene'] = 8
        check('the scene that was rendered draws its note',
              lighting(session_uid=8, name='Scene') == note_)
        hs.max_lights = 12
        check('...until its limit is no longer the one that render used',
              lighting(session_uid=8, name='Scene') == [])
        hs.max_lights = 8
        LI.LAST_LIMIT_REPORT['scene'] = 'Shot 3'
        check('a report stamped with a scene name is drawn for the scene '
              'of that name and no other',
              lighting(name='Shot 3') == note_
              and lighting(name='Shot 4') == [])
        del LI.LAST_LIMIT_REPORT['scene']
        check('a report without a stamp is still drawn (a script\'s own '
              'limit_report(remember=True))',
              lighting(session_uid=8, name='Scene') == note_
              and lighting() == note_)
        LI.LAST_LIMIT_REPORT.update(unlit=['Bulb0'], total=8, world_light=1,
                                    scene=8)
        check('when the World Light holds a slot the note says so',
              lighting(session_uid=8) == [
                  'Last render: 1 of 8 lamps not lit', 'Bulb0',
                  'The World Light holds one slot'],
              str(lighting(session_uid=8)))
    finally:
        LI.LAST_LIMIT_REPORT.clear()
        LI.LAST_LIMIT_REPORT.update(saved)


# ----------------------- 5. an Area lamp with its axes left None, Shadow Maps


def _area_scene(st, **kw):
    lt = Light(type='AREA', name='A', position=(1.5, -1.0, 4.0),
               direction=(0.0, 0.0, -1.0), color=(1.0, 1.0, 1.0),
               energy=3.0, shadow='MAP')
    lt.area_size = (1.2, 0.6)
    for k, v in kw.items():
        setattr(lt, k, v)
    return _scene([lt], st, parts=[
        plane(z=0.0, size=12.0, mat=0, obj=0),
        cube(centre=(0.5, 0.0, 1.0), size=1.2, mat=1, obj=1)])


def _try_render(sc, st):
    try:
        return _render(sc, st), ''
    except Exception as exc:                                    # noqa: BLE001
        return None, f'{type(exc).__name__}: {exc}'


def test_l_an_area_lamp_with_no_axes_renders_under_shadow_maps():
    """A hand-built Area lamp whose area_x / area_y are None (the
    lighting code reads them as the default axes) raised in the sized
    shadow lookup at more than one Sample: softmap.lamp_shape built the
    rectangle from None. It renders as the default axes do."""
    from ..core import softmap as SM
    plain = Light(type='AREA', area_size=(1.2, 0.6))
    bare = Light(type='AREA', area_size=(1.2, 0.6))
    bare.area_x = bare.area_y = None
    a, b = SM.lamp_shape(plain), SM.lamp_shape(bare)
    check('lamp_shape reads None axes as the default axes (1, 0, 0) and '
          '(0, 1, 0), as lights.area_corners does',
          a['kind'] == b['kind'] == 'RECT'
          and np.shape(b['E1']) == (3,) and np.array_equal(a['E1'], b['E1'])
          and np.array_equal(a['E2'], b['E2']), f"{b['E1']} {b['E2']}")
    one = Light(type='AREA', area_size=(1.2,))
    try:
        c = SM.lamp_shape(one)
        d = SM.lamp_shape(Light(type='AREA', area_size=(1.2, 1.2)))
        ok = np.array_equal(c['E1'], d['E1']) and np.array_equal(c['E2'],
                                                                 d['E2'])
    except Exception:                                           # noqa: BLE001
        ok = False
    check('...and a one-element Size as a square (lights.area_lit_sides)',
          ok)
    for samples in (4, 1):
        st = _settings(shadow_default='MAP', shadow_samples=samples)
        ref, _why = _try_render(_area_scene(st), st)
        got, why = _try_render(_area_scene(st, area_x=None, area_y=None), st)
        check(f'Shadow Maps, Samples {samples}: the frame of a lamp with '
              'None axes renders, bitwise the default axes\' frame',
              got is not None and np.array_equal(got, ref)
              and float(ref[..., :3].std()) > 0.01, why)
    st = _settings(shadow_default='MAP', shadow_samples=4)
    sc = _area_scene(st, area_x=None, area_y=None)
    LI.clear_shadow_cache()
    cpu = np.asarray(R.render(sc, st))[..., :3]
    st_g = _settings(shadow_default='MAP', shadow_samples=4,
                     render_device='GPU')
    try:
        view, _p, vp, eye = R.camera_matrices(sc.camera, W, H)
        g = CRg.GBuffer(W, H)
        CRg.rasterize(sc.mesh.verts, sc.mesh.tris, vp, W, H, gbuf=g,
                      depth_bits=st_g.depth_precision)
        job = R.ShadeJob(sc, st_g, R.prepare_textures(sc, st_g), None, view,
                         eye, W, H)
        GSH._PLAN_CACHE.clear()
        p, why, atl = GSH.plan_frame(job, g)
        sim = None if p is None else GSH.simulate(job, g, p, atl)[0]
    except Exception as exc:                                    # noqa: BLE001
        sim, why = None, f'{type(exc).__name__}: {exc}'
    cov = g.mask() if sim is not None else None
    d = float(np.abs(np.asarray(sim)[cov][:, :3] - cpu[cov]).max()) \
        if sim is not None else float('nan')
    check('...and its GPU twin plans and matches the CPU within the '
          'deferred bar', sim is not None and d < 6e-3,
          f'max |CPU - GPU| {d:.2e}' if sim is not None else str(why))


# --------------------------------- 6. a lamp's export reads its matrix once


class _Count:
    """Count the calls of numpy's norm and cross while a block runs."""

    def __enter__(self):
        self.norm = self.cross = 0
        self._n, self._c = np.linalg.norm, np.cross

        def norm(*a, **k):
            self.norm += 1
            return self._n(*a, **k)

        def cross(*a, **k):
            self.cross += 1
            return self._c(*a, **k)
        np.linalg.norm, np.cross = norm, cross
        return self

    def __exit__(self, *exc):
        np.linalg.norm, np.cross = self._n, self._c
        return False


def test_m_export_light_takes_each_column_length_once():
    """export_light asked numpy for the length of the same matrix
    columns up to six times per Area lamp and five per Spot, and ran
    np.cross on two 3-vectors for the mirrored-lamp test: an Area lamp
    exported 2.4 times slower than before the light round, on the path
    that runs once per lamp per slider tick. Each length is taken once
    and the cross by component; every exported value is the same."""
    from .test_r254_native import _export, _matrix
    from .. import export as EX
    want = {'AREA': (2, 0), 'SPOT': (3, 0), 'POINT': (2, 0), 'SUN': (2, 0)}
    for scale in ((1.0, 1.0, 1.0), (2.0, 0.5, 1.5)):
        m = _matrix(scale)
        for kind, (n_norm, n_cross) in want.items():
            _export(kind, matrix=m)            # imports, outside the count
            with _Count() as c:
                _export(kind, matrix=m)
            check(f'{kind} at scale {scale}: export_light takes at most '
                  f'{n_norm} column lengths and no np.cross',
                  c.norm <= n_norm and c.cross <= n_cross,
                  f'{c.norm} np.linalg.norm, {c.cross} np.cross')
    flip = getattr(EX, '_face_flipped', None)
    check('export has the mirrored-face test by component', flip is not None)
    rng = np.random.default_rng(11)
    bad = n_flip = 0
    for i in range(4000):
        m = _matrix(scale=tuple(float(v) for v in rng.uniform(0.2, 3.0, 3)
                                * rng.choice([-1.0, 1.0], 3)),
                    pos=tuple(float(v) for v in rng.uniform(-5, 5, 3)),
                    aim=tuple(float(v) for v in rng.uniform(-1, 1, 3)))
        ax = tuple(m[:3, 0] / max(float(np.linalg.norm(m[:3, 0])), 1e-9))
        ay = tuple(m[:3, 1] / max(float(np.linalg.norm(m[:3, 1])), 1e-9))
        ref = float(np.dot(np.cross(np.asarray(ax, f32), np.asarray(ay, f32)),
                           m[:3, 2])) < 0.0
        n_flip += ref
        if flip is not None and flip(ax, ay, m) != ref:
            bad += 1
    check('...and it answers as dot(cross(area_x, area_y), Z) < 0 did, on '
          '4000 random lamp matrices (mirrored along any axes)',
          flip is not None and bad == 0 and 1000 < n_flip < 3000,
          f'{bad} differ, {n_flip} mirrored')
    # the values: against the formulas, and against the helpers called on
    # their own (which take their own lengths)
    for scale in ((1.0, 1.0, 1.0), (2.0, 0.5, 1.5), (-1.5, 1.0, 0.7)):
        m = _matrix(scale)
        nx, ny = (float(np.linalg.norm(m[:3, 0])),
                  float(np.linalg.norm(m[:3, 1])))
        la = _export('AREA', scale=scale, size=0.8, size_y=0.3,
                     shape='RECTANGLE')
        scaled = abs(nx - 1.0) > 1e-5 or abs(ny - 1.0) > 1e-5
        size = (0.8 * nx, 0.3 * ny) if scaled else (0.8, 0.3)
        check(f'an Area lamp at scale {scale}: Size, axes and the slide\'s '
              'frame are the values the matrix gives',
              la.area_size == size
              and la.frame_x == tuple(m[:3, 0] / max(nx, 1e-9))
              and la.frame_y == tuple(m[:3, 1] / max(ny, 1e-9))
              and la.area_x == (tuple(m[:3, 0] / max(nx, 1e-9)) if scaled
                                else tuple(m[:3, 0])),
              f'{la.area_size}')
        sp = _export('SPOT', scale=scale)
        alone = Light(type='SPOT', spot_size=float(np.radians(45.0)),
                      spot_blend=0.15)
        EX.spot_scale_fold(alone, m)
        check(f'a Spot at scale {scale}: the cone folded inside '
              'export_light is the cone spot_scale_fold gives on its own',
              (sp.spot_size, sp.spot_blend, sp.spot_scale)
              == (alone.spot_size, alone.spot_blend, alone.spot_scale),
              f'{sp.spot_size} {sp.spot_scale}')
        lamp = types.SimpleNamespace(type='AREA', shape='ELLIPSE', size=0.8,
                                     size_y=0.3)
        check(f'bke_light_area at scale {scale} is the face the matrix '
              'gives', EX.bke_light_area(lamp, m)
              == (0.8 * nx) * (0.3 * ny) * (np.pi / 4.0))


def main():
    utf8_console()
    FAILS.clear()
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()
            FAILS.append(f'{t.__name__} raised')
    print()
    if FAILS:
        print(f'{len(FAILS)} failure(s): ' + ', '.join(FAILS))
        return 1
    print('all R254 lights-core checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
