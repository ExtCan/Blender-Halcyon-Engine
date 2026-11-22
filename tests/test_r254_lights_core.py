"""R254, the second review's lamp-list findings.

    (1) the Light Limit measures the mesh once per vertex array, not once
        per selection: the bounds are remembered on the mesh against the
        array they were read from, the camera is read fresh, Nearest
        reads the camera alone, and the lamps chosen are the same objects
        in the same order as before (random scenes, every mode)
    (2) the light shafts ask for the frame's lamps once per call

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
from .scenebuild import plane, _mesh_concat, look_at_matrix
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
                LI.forget_limit_reference(sc)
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
    want = [sc_n.lights[i].name for i in sorted(np.argsort(d, kind='stable')[:8])]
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
